// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#if !defined(_WIN32)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#endif

#include "loom/serve/server/model_registration.h"

#include <stdlib.h>
#include <string.h>

#if !defined(IREE_PLATFORM_WINDOWS)
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif  // !IREE_PLATFORM_WINDOWS

#include "iree/base/internal/path.h"
#include "iree/base/threading/mutex.h"
#include "loom/model/card.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/program/package.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/program/sources.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/wake.h"
#include "loom/serve/service/finite/http.h"
#include "loom/serve/service/image/model.h"
#include "loom/serve/service/image/service.h"
#include "loom/serve/service/recognition/model.h"
#include "loom/serve/service/recognition/service.h"
#include "loom/serve/service/speech/model.h"
#include "loom/serve/service/speech/service.h"
#include "loom/serve/service/speech/voice_load.h"
#include "loom/serve/service/text/cache_policy.h"
#include "loom/serve/service/text/service.h"
#include "loom/service/finite/component.h"
#include "loom/service/finite/decision/protocol.h"
#include "loom/service/finite/embedding/protocol.h"
#include "loom/service/finite/model.h"
#include "loom/service/finite/registration.h"
#include "loom/service/finite/service.h"
#include "loom/util/digest.h"
#include "loomc/iree.h"
#include "loomc/source.h"
#include "loomc/task.h"

#if defined(IREE_PLATFORM_WINDOWS)
#include "loom/compat/posix_win32.h"
#endif

static loom_serve_registration_parameters_t
loom_serve_registration_prepared_parameters(
    loom_runtime_residency_snapshot_t parameters) {
  return (loom_serve_registration_parameters_t){
      .phase = "ready",
      .prepared = true,
      .deactivatable = parameters.elastic,
      .parameters = parameters};
}

static iree_status_t loom_serve_model_finite_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_service_finite_service_t* service = NULL;
  iree_status_t status = loom_service_finite_registration_prepare(
      self,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVICE_FINITE_LOAD_FLAG_CANCEL
          : 0,
      out_complete, &service, out_report);
  if (iree_status_is_ok(status) && *out_complete) {
    *out_service = loom_serve_finite_http_interface(service);
  }
  return status;
}

static iree_status_t loom_serve_model_finite_retire(void* self,
                                                    bool* out_complete) {
  return loom_service_finite_registration_retire(self, out_complete);
}

static void loom_serve_model_finite_destroy(void* self) {
  loom_service_finite_registration_free(self);
}

static loom_serve_registration_parameters_t loom_serve_model_finite_parameters(
    void* self, loom_serve_model_component_t component) {
  return loom_serve_registration_prepared_parameters(
      loom_service_finite_registration_parameters(self));
}

static void loom_serve_model_finite_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_service_finite_registration_set_pinned(self, pinned);
}

static iree_status_t loom_serve_model_finite_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  return loom_service_finite_registration_deactivate(self, out_complete);
}

static iree_status_t loom_serve_model_finite_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  return loom_service_finite_registration_activate(self, flags, out_phase);
}

static iree_status_t loom_serve_finite_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  const loom_service_finite_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options,
      .specialization_cache = configuration->specialization_cache};
  const loom_service_finite_registration_options_t service_options = {
      .protocol = configuration->kind == LOOM_SERVICE_KIND_EMBEDDING
                      ? loom_service_embedding_protocol()
                      : loom_service_decision_protocol(),
      .name = configuration->name,
      .capacity = configuration->pending_requests,
      .variant_capacity = configuration->variant_capacity,
      .heartbeat_interval = options->heartbeat_interval,
      .stream = stream};
  loom_service_finite_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(loom_service_finite_registration_allocate(
      loom_runtime_device_group_at(options->device_group,
                                   configuration->device_index),
      loom_runtime_device_group_pool_at(options->device_group,
                                        configuration->pool_index),
      &model_options, &service_options, observer, host_allocator,
      &registration));
  *out_registration = (loom_serve_registration_t){
      .self = registration,
      .prepare = loom_serve_model_finite_prepare,
      .retire = loom_serve_model_finite_retire,
      .parameters = loom_serve_model_finite_parameters,
      .set_pinned = loom_serve_model_finite_set_pinned,
      .activate = loom_serve_model_finite_activate,
      .deactivate = loom_serve_model_finite_deactivate,
      .destroy = loom_serve_model_finite_destroy};
  return iree_ok_status();
}

typedef struct loom_serve_image_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_image_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_image_model_t* model;
  // Owned HTTP service, destroyed after CPU and external borrowers retire.
  loom_serve_image_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_image_registration_t;

static iree_status_t loom_serve_image_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_image_registration_t* registration = self;
  iree_status_t status = loom_serve_image_load_advance(
      registration->load,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVE_IMAGE_LOAD_FLAG_CANCEL
          : 0,
      out_complete);
  if (!*out_complete) {
    return status;
  }
  *out_report = *loom_serve_image_load_report(registration->load);
  if (iree_status_is_ok(status)) {
    registration->model = loom_serve_image_load_take_model(registration->load);
    status = loom_serve_image_load_free(registration->load);
    if (iree_status_is_ok(status)) {
      registration->load = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_model_configuration_t* configuration =
        registration->configuration;
    const loom_serve_image_service_options_t service_options = {
        .name = configuration->name,
        .width = configuration->image.width,
        .height = configuration->image.height,
        .pending_capacity = configuration->pending_requests,
        .variant_capacity = configuration->variant_capacity,
        .heartbeat_interval = registration->options->heartbeat_interval};
    status = loom_serve_image_service_allocate(
        loom_runtime_device_host(registration->device),
        loom_serve_image_model_generator(registration->model), &service_options,
        registration->stream, registration->host_allocator,
        &registration->service);
  }
  if (iree_status_is_ok(status)) {
    *out_service = loom_serve_image_service_interface(registration->service);
  }
  return status;
}

static iree_status_t loom_serve_image_registration_retire(void* self,
                                                          bool* out_complete) {
  loom_serve_image_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_image_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_image_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_image_model_retire(registration->model,
                                  registration->observer.wake,
                                  registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_image_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_image_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_image_registration_destroy(void* self) {
  loom_serve_image_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_image_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_image_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_serve_image_model_parameters(registration->model));
}

static void loom_serve_image_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_image_registration_t* registration = self;
  loom_serve_image_model_set_pinned(registration->model, pinned);
}

static iree_status_t loom_serve_image_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_image_registration_t* registration = self;
  return loom_serve_image_model_deactivate(registration->model, out_complete);
}

static iree_status_t loom_serve_image_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_image_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_image_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_image_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_image_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_image_model_options_t model_options = {
      .sources = configuration->sources,
      .checkpoint_directory = configuration->image.checkpoint,
      .adapter_path = configuration->image.adapter,
      .options = configuration->options,
      .height = configuration->image.height,
      .width = configuration->image.width,
      .text_tokens = configuration->image.text_tokens,
      .command_quantum = configuration->image.command_quantum,
      .specialization_cache = configuration->specialization_cache};
  iree_status_t status = loom_serve_image_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_image_registration_prepare,
        .retire = loom_serve_image_registration_retire,
        .parameters = loom_serve_image_registration_parameters,
        .set_pinned = loom_serve_image_registration_set_pinned,
        .activate = loom_serve_image_registration_activate,
        .deactivate = loom_serve_image_registration_deactivate,
        .destroy = loom_serve_image_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_speech_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_speech_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_speech_model_t* model;
  // Owned HTTP service, destroyed after CPU and external borrowers retire.
  loom_serve_speech_service_t* service;
  // Original card recordings, joined before publication or retirement.
  loom_serve_speech_voice_load_t* voices;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_speech_registration_t;

static iree_status_t loom_serve_speech_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_speech_registration_t* registration = self;
  const bool cancel =
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL);
  *out_complete = false;
  iree_status_t status = iree_ok_status();
  if (registration->load) {
    bool loaded = false;
    status = loom_serve_speech_load_advance(
        registration->load, cancel ? LOOM_SERVE_SPEECH_LOAD_FLAG_CANCEL : 0,
        &loaded);
    if (!loaded) {
      return status;
    }
    *out_report = *loom_serve_speech_load_report(registration->load);
    if (iree_status_is_ok(status)) {
      registration->model =
          loom_serve_speech_load_take_model(registration->load);
      status = loom_serve_speech_load_free(registration->load);
      if (iree_status_is_ok(status)) {
        registration->load = NULL;
      }
    }
    if (iree_status_is_ok(status)) {
      const loom_serve_model_configuration_t* configuration =
          registration->configuration;
      const loom_serve_speech_service_options_t service_options = {
          .name = configuration->name,
          .pending_capacity = configuration->pending_requests,
          .heartbeat_interval = registration->options->heartbeat_interval};
      status = loom_serve_speech_service_allocate(
          loom_runtime_device_host(registration->device),
          loom_serve_speech_model_generator(registration->model),
          &service_options, registration->stream, registration->host_allocator,
          &registration->service);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_speech_voice_load_allocate(
          loom_runtime_device_host(registration->device),
          &registration->configuration->sources, registration->service,
          registration->observer, registration->host_allocator,
          &registration->voices);
    }
    if (!iree_status_is_ok(status)) {
      *out_complete = true;
      return status;
    }
  }
  status = loom_serve_speech_voice_load_advance(registration->voices, cancel,
                                                out_complete);
  if (*out_complete) {
    loom_serve_speech_voice_load_free(registration->voices);
    registration->voices = NULL;
    if (iree_status_is_ok(status)) {
      *out_service = loom_serve_speech_service_interface(registration->service);
    }
  }
  return status;
}

static iree_status_t loom_serve_speech_registration_retire(void* self,
                                                           bool* out_complete) {
  loom_serve_speech_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_speech_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_speech_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_speech_model_retire(registration->model,
                                   registration->observer.wake,
                                   registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_speech_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_speech_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_speech_registration_destroy(void* self) {
  loom_serve_speech_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_speech_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_speech_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_speech_model_residency(registration->model)));
}

static void loom_serve_speech_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_speech_registration_t* registration = self;
  loom_runtime_residency_set_pinned(
      loom_serve_speech_model_residency(registration->model), pinned);
}

static iree_status_t loom_serve_speech_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_speech_registration_t* registration = self;
  return loom_runtime_residency_deactivate(
      loom_serve_speech_model_residency(registration->model), out_complete);
}

static iree_status_t loom_serve_speech_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_speech_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_speech_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_speech_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_speech_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_speech_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options};
  iree_status_t status = loom_serve_speech_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_speech_registration_prepare,
        .retire = loom_serve_speech_registration_retire,
        .parameters = loom_serve_speech_registration_parameters,
        .set_pinned = loom_serve_speech_registration_set_pinned,
        .activate = loom_serve_speech_registration_activate,
        .deactivate = loom_serve_speech_registration_deactivate,
        .destroy = loom_serve_speech_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_recognition_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_recognition_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_recognition_model_t* model;
  // Owned native/HTTP service, destroyed after CPU and external borrowers
  // retire.
  loom_serve_recognition_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_recognition_registration_t;

static iree_status_t loom_serve_recognition_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_recognition_registration_t* registration = self;
  iree_status_t status = loom_serve_recognition_load_advance(
      registration->load,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVE_RECOGNITION_LOAD_FLAG_CANCEL
          : 0,
      out_complete);
  if (!*out_complete) {
    return status;
  }
  *out_report = *loom_serve_recognition_load_report(registration->load);
  if (iree_status_is_ok(status)) {
    registration->model =
        loom_serve_recognition_load_take_model(registration->load);
    status = loom_serve_recognition_load_free(registration->load);
    if (iree_status_is_ok(status)) {
      registration->load = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_model_configuration_t* configuration =
        registration->configuration;
    const loom_serve_recognition_service_options_t service_options = {
        .name = configuration->name,
        .kind = configuration->kind,
        .pending_capacity = configuration->pending_requests,
        .request_limit = 64 * 1024,
        .document_limit = 1024 * 1024,
        .decode_frames = 4096,
        .conversion_limit = 8 * 1024 * 1024};
    status = loom_serve_recognition_service_allocate(
        loom_runtime_device_host(registration->device),
        loom_serve_recognition_model_generator(registration->model),
        &service_options, registration->stream, registration->host_allocator,
        &registration->service);
  }
  if (iree_status_is_ok(status)) {
    *out_service =
        loom_serve_recognition_service_interface(registration->service);
  }
  return status;
}

static iree_status_t loom_serve_recognition_registration_retire(
    void* self, bool* out_complete) {
  loom_serve_recognition_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_recognition_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_recognition_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_recognition_model_retire(registration->model,
                                        registration->observer.wake,
                                        registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_recognition_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_recognition_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_recognition_registration_destroy(void* self) {
  loom_serve_recognition_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_recognition_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_recognition_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_recognition_model_residency(registration->model)));
}

static void loom_serve_recognition_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_recognition_registration_t* registration = self;
  loom_runtime_residency_set_pinned(
      loom_serve_recognition_model_residency(registration->model), pinned);
}

static iree_status_t loom_serve_recognition_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_recognition_registration_t* registration = self;
  return loom_runtime_residency_deactivate(
      loom_serve_recognition_model_residency(registration->model),
      out_complete);
}

static iree_status_t loom_serve_recognition_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_recognition_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_recognition_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_recognition_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_recognition_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_recognition_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options};
  iree_status_t status = loom_serve_recognition_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_recognition_registration_prepare,
        .retire = loom_serve_recognition_registration_retire,
        .parameters = loom_serve_recognition_registration_parameters,
        .set_pinned = loom_serve_recognition_registration_set_pinned,
        .activate = loom_serve_recognition_registration_activate,
        .deactivate = loom_serve_recognition_registration_deactivate,
        .destroy = loom_serve_recognition_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_text_prefix_disk_load_t {
  // Intrusive worker task submitted to the shared host preparation sink.
  loomc_task_t task;
  // Allocation policy for this worker operation and its pre-opened store.
  iree_allocator_t host_allocator;
  // Shared host preparation intent retained through task completion.
  loom_runtime_host_t* host;
  // Borrowed immutable declaration alive until registration retirement.
  const loom_serve_model_configuration_t* configuration;
  // Borrowed prepared text model alive until registration retirement.
  loom_serve_text_model_t* model;
  // Copied resolved persistent prefix cache options (directory view borrowed).
  loom_serve_text_prefix_disk_options_t options;
  // Nonblocking serialized-owner wake callback.
  loom_runtime_wake_callback_t observer;
  // Synchronizes completion publication between worker and owner.
  iree_slim_mutex_t mutex;
  // Set true by execute() before release() publishes completion.
  bool executed;
  // Set true by the task's final release after status and store are written.
  bool complete;
  // Worker result consumed by the serialized owner once complete is true.
  iree_status_t status;
  // Owned pre-opened disk store transferred to text service on success.
  loom_serve_text_prefix_disk_store_t* store;
} loom_serve_text_prefix_disk_load_t;

static iree_host_size_t loom_serve_text_registration_prefix_disk_expected_bytes(
    void* user_data, uint32_t position) {
  return loom_serve_text_model_snapshot_bytes(
      (const loom_serve_text_model_t*)user_data, position);
}

static void loom_serve_text_prefix_disk_load_execute(
    loomc_task_t* task, loomc_host_size_t worker_ordinal) {
  (void)worker_ordinal;
  loom_serve_text_prefix_disk_load_t* load =
      (loom_serve_text_prefix_disk_load_t*)task;
  load->executed = true;
  uint8_t storage_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES];
  uint8_t model_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES];
  loom_serve_text_model_storage_fingerprint(load->model, storage_fingerprint);
  iree_status_t status = loom_serve_text_compute_model_fingerprint(
      storage_fingerprint, load->configuration,
      loom_serve_text_model_preparation(load->model), load->host_allocator,
      model_fingerprint);
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_prefix_disk_store_create(
        &load->options, model_fingerprint,
        loom_serve_text_registration_prefix_disk_expected_bytes, load->model,
        load->host_allocator, &load->store);
  }
  load->status = status;
}

static void loom_serve_text_prefix_disk_load_release(loomc_task_t* task) {
  loom_serve_text_prefix_disk_load_t* load =
      (loom_serve_text_prefix_disk_load_t*)task;
  if (!load->executed && iree_status_is_ok(load->status)) {
    load->status = iree_make_status(
        IREE_STATUS_CANCELLED,
        "prefix disk cache preparation aborted before execution");
  }
  iree_slim_mutex_lock(&load->mutex);
  load->complete = true;
  if (load->observer.wake) {
    load->observer.wake(load->observer.user_data);
  }
  iree_slim_mutex_unlock(&load->mutex);
}

static const loomc_task_vtable_t text_prefix_disk_load_vtable = {
    .execute = loom_serve_text_prefix_disk_load_execute,
    .destroy = loom_serve_text_prefix_disk_load_release,
};

typedef struct loom_serve_text_registration_t {
  // Allocator owning this registration and its load operation.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Immutable declaration retained by the stable registry slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback; no destruction occurs on its calling thread.
  loom_runtime_wake_callback_t observer;
  // Registration-wide history retained beyond service retirement.
  loom_runtime_telemetry_stream_t* stream;
  // Owned preparation operation, transferred on every terminal outcome.
  loom_serve_text_load_t* load;
  // Saved compilation report while prefix_disk_load finishes off-thread.
  loom_runtime_compilation_report_t report;
  // Optional worker operation computing model_fingerprint and scanning disk.
  loom_serve_text_prefix_disk_load_t* prefix_disk_load;
  // Partial or prepared model retained through actual consumer retirement.
  loom_serve_text_model_t* model;
  // Owned dormant/on-demand image model, independent of text residency.
  loom_service_finite_component_t* image;
  // Service borrowing model state until all protocol claims are resolved.
  loom_serve_text_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have relinquished views with an ownership wake installed.
  bool retiring;
} loom_serve_text_registration_t;

static iree_status_t loom_serve_text_prefix_disk_load_start(
    loom_serve_text_registration_t* registration,
    const loom_serve_text_prefix_disk_options_t* prefix_disk,
    loom_serve_text_prefix_disk_load_t** out_load) {
  *out_load = NULL;
  loom_serve_text_prefix_disk_load_t* disk_load = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      registration->host_allocator, sizeof(*disk_load), (void**)&disk_load));
  loomc_task_initialize(&text_prefix_disk_load_vtable, &disk_load->task);
  disk_load->host_allocator = registration->host_allocator;
  disk_load->host = loom_runtime_device_host(registration->device);
  disk_load->configuration = registration->configuration;
  disk_load->model = registration->model;
  disk_load->options = *prefix_disk;
  disk_load->observer = registration->observer;
  iree_slim_mutex_initialize(&disk_load->mutex);
  loom_runtime_host_preparation_begin(disk_load->host);
  iree_status_t status = iree_status_from_loomc(loomc_task_sink_submit(
      loom_runtime_host_preparation_sink(disk_load->host), &disk_load->task));
  if (iree_status_is_ok(status)) {
    *out_load = disk_load;
  } else {
    loom_runtime_host_preparation_end(disk_load->host);
    iree_slim_mutex_deinitialize(&disk_load->mutex);
    iree_allocator_free(registration->host_allocator, disk_load);
  }
  return status;
}

static iree_status_t loom_serve_text_registration_finalize_service(
    loom_serve_text_registration_t* registration,
    loom_serve_text_prefix_disk_store_t* preopened_store,
    loom_serve_service_t* out_service) {
  const loom_serve_model_configuration_t* configuration =
      registration->configuration;
  const loom_serve_text_configuration_t* text = &configuration->text;
  const loom_serve_text_cache_selection_t cache =
      loom_serve_text_model_cache_selection(registration->model);
  const loom_serve_text_service_options_t options = {
      .name = configuration->name,
      .image = registration->image,
      .row_count = text->rows,
      .max_sessions = text->max_sessions,
      .variant_capacity = configuration->variant_capacity,
      .chunk_size = text->prefill_capacity,
      .default_max_tokens = text->max_tokens,
      .pending_capacity = configuration->pending_requests,
      .session_cache_capacity = cache.session_capacity,
      .prefix_cache_capacity = cache.prefix_capacity,
      .admission_overtakes = text->admission_overtakes,
      .heartbeat_interval = registration->options->heartbeat_interval,
      .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
      .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
      .continuation_epochs = text->continuation_epochs,
      .preopened_prefix_disk_store = preopened_store};
  iree_status_t status = loom_serve_text_service_allocate(
      registration->model, &options, registration->stream,
      registration->host_allocator, &registration->service);
  if (iree_status_is_ok(status)) {
    *out_service = loom_serve_text_service_interface(registration->service);
  } else {
    loom_serve_text_prefix_disk_store_destroy(preopened_store);
  }
  return status;
}

static iree_status_t loom_serve_text_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_text_registration_t* registration = self;
  const bool cancel =
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL);
  if (registration->load) {
    loom_serve_text_load_flags_t load_flags = 0;
    if (cancel) {
      load_flags |= LOOM_SERVE_TEXT_LOAD_FLAG_CANCEL;
    }
    if (iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_DEMAND)) {
      load_flags |= LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND;
    }
    bool loaded = false;
    iree_status_t status =
        loom_serve_text_load_advance(registration->load, load_flags, &loaded);
    if (!loaded) {
      *out_complete = false;
      return status;
    }
    registration->report = *loom_serve_text_load_report(registration->load);
    *out_report = registration->report;
    registration->model = loom_serve_text_load_take_model(registration->load);
    loom_serve_text_load_free(registration->load);
    registration->load = NULL;
    if (!iree_status_is_ok(status)) {
      *out_complete = true;
      return status;
    }
    const loom_serve_model_configuration_t* configuration =
        registration->configuration;
    const loom_serve_text_cache_selection_t cache =
        loom_serve_text_model_cache_selection(registration->model);
    const loom_serve_text_prefix_disk_options_t prefix_disk =
        loom_serve_text_merge_prefix_disk_options(
            &registration->options->prefix_disk, &configuration->text);
    if (prefix_disk.directory.size && cache.prefix_capacity &&
        configuration->kind != LOOM_SERVICE_KIND_SEQUENCE) {
      if (cancel) {
        *out_complete = true;
        return iree_make_status(IREE_STATUS_CANCELLED, "model load cancelled");
      }
      status = loom_serve_text_prefix_disk_load_start(
          registration, &prefix_disk, &registration->prefix_disk_load);
      if (!iree_status_is_ok(status)) {
        *out_complete = true;
        return status;
      }
      *out_complete = false;
      return iree_ok_status();
    }
    *out_complete = true;
    return loom_serve_text_registration_finalize_service(registration, NULL,
                                                         out_service);
  }
  if (registration->prefix_disk_load) {
    loom_serve_text_prefix_disk_load_t* disk_load =
        registration->prefix_disk_load;
    iree_slim_mutex_lock(&disk_load->mutex);
    const bool complete = disk_load->complete;
    iree_slim_mutex_unlock(&disk_load->mutex);
    if (!complete) {
      *out_complete = false;
      return iree_ok_status();
    }
    *out_complete = true;
    *out_report = registration->report;
    iree_status_t status = disk_load->status;
    loom_serve_text_prefix_disk_store_t* store = disk_load->store;
    disk_load->store = NULL;
    loom_runtime_host_t* host = disk_load->host;
    iree_slim_mutex_deinitialize(&disk_load->mutex);
    iree_allocator_free(disk_load->host_allocator, disk_load);
    registration->prefix_disk_load = NULL;
    loom_runtime_host_preparation_end(host);
    if (cancel) {
      loom_serve_text_prefix_disk_store_destroy(store);
      if (iree_status_is_ok(status)) {
        return iree_make_status(IREE_STATUS_CANCELLED, "model load cancelled");
      }
      return status;
    }
    if (!iree_status_is_ok(status)) {
      loom_serve_text_prefix_disk_store_destroy(store);
      return status;
    }
    return loom_serve_text_registration_finalize_service(registration, store,
                                                         out_service);
  }
  *out_complete = true;
  return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                          "text registration has no active preparation");
}

static iree_status_t loom_serve_text_registration_retire(void* self,
                                                         bool* out_complete) {
  loom_serve_text_registration_t* registration = self;
  *out_complete = true;
  loom_serve_text_service_free(registration->service, IREE_STATUS_OK);
  registration->service = NULL;
  // Join one retirement domain before arming the other so a terminal cleanup
  // error leaves no outstanding callback on the retained registration.
  IREE_RETURN_IF_ERROR(
      loom_service_finite_component_retire(registration->image, out_complete));
  if (!*out_complete) {
    return iree_ok_status();
  }
  loom_service_finite_component_free(registration->image);
  registration->image = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_text_model_retire(registration->model,
                                 registration->observer.wake,
                                 registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_text_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_text_registration_destroy(void* self) {
  loom_serve_text_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_text_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    static const char* const phases[] = {"declared", "preparing", "ready",
                                         "failed",   "releasing", "retired"};
    loom_serve_registration_parameters_t state = {
        .phase =
            phases[loom_service_finite_component_phase(registration->image)],
        .deactivatable = true,
        .status = loom_service_finite_component_status(registration->image),
        .compilation =
            loom_service_finite_component_report(registration->image),
        .preparation_duration_ns =
            loom_service_finite_component_preparation_duration_ns(
                registration->image)};
    state.prepared = loom_service_finite_component_parameters(
        registration->image, &state.parameters);
    return state;
  }
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_text_model_residency(registration->model)));
}

static void loom_serve_text_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    loom_service_finite_component_set_pinned(registration->image, pinned);
  } else {
    loom_runtime_residency_set_pinned(
        loom_serve_text_model_residency(registration->model), pinned);
  }
}

static iree_status_t loom_serve_text_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    *out_complete = false;
    if (loom_service_finite_component_is_pending(registration->image)) {
      return iree_ok_status();
    }
    loom_serve_text_service_release_projector(registration->service);
    return loom_service_finite_component_trim(registration->image,
                                              out_complete);
  }
  return loom_serve_text_model_deactivate(registration->model, out_complete);
}

static iree_status_t loom_serve_text_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  loom_serve_text_registration_t* registration = self;
  *out_component_status = iree_ok_status();
  *out_phase = LOOM_RUNTIME_ACTIVATION_COMPLETE;
  loom_runtime_residency_t* residency = NULL;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE &&
      !registration->activation) {
    if (iree_any_bit_set(flags, LOOM_RUNTIME_ACTIVATION_FLAG_CANCEL)) {
      return iree_ok_status();
    }
    loom_service_finite_model_t* model = NULL;
    *out_component_status =
        loom_service_finite_component_prepare(registration->image, &model);
    if (!iree_status_is_ok(*out_component_status)) {
      return iree_ok_status();
    }
    if (!model) {
      *out_phase = LOOM_RUNTIME_ACTIVATION_WAITING;
      return iree_ok_status();
    }
    residency = loom_service_finite_model_residency(model);
  } else if (component == LOOM_SERVE_MODEL_COMPONENT_PRIMARY) {
    residency = loom_serve_text_model_residency(registration->model);
  }
  // An accepted image activation already owns its residency borrow. Joining
  // cancellation must not reenter component preparation during removal.
  return loom_runtime_activation_poll(
      &registration->activation, residency,
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_text_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  const loom_serve_text_configuration_t* text = &configuration->text;
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  loom_runtime_memory_pool_t* memory_pool = loom_runtime_pool_memory(pool);
  const uint64_t cache_limit_bytes =
      memory_pool ? loom_runtime_memory_pool_limit(memory_pool) : 0;
  loom_serve_text_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_text_options_t model_options = {
      .mode = configuration->kind == LOOM_SERVICE_KIND_SEQUENCE
                  ? LOOM_SERVE_TEXT_MODE_ENCODE
                  : LOOM_SERVE_TEXT_MODE_GENERATE,
      .sources = configuration->sources,
      .prefill_capacity = text->prefill_capacity,
      .context_capacity = text->context_capacity,
      .pool_capacity = memory_pool ? 0 : text->context_capacity,
      .cache_limit_bytes = cache_limit_bytes,
      .span_capacity = text->max_sessions ? iree_min(text->max_sessions,
                                                     text->prefill_capacity)
                                          : text->prefill_capacity,
      .draft_depth = text->draft_depth,
      .kernel_sanitizer = {.type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS,
                           .structure_size = sizeof(loomc_sanitizer_options_t)},
      .weights_path = text->weights,
      .tokenizer_path = text->tokenizer,
      .row_count = text->rows,
      .checkpoint_capacity = text->checkpoint_capacity,
      .cache = {.target_bytes =
                    text->cache_target_bytes == IREE_HOST_SIZE_MAX
                        ? loom_serve_text_cache_default_target(
                              memory_pool
                                  ? loom_runtime_memory_pool_limit(memory_pool)
                                  : 0)
                        : text->cache_target_bytes,
                .session_capacity = text->session_cache_capacity,
                .prefix_capacity = text->prefix_cache_capacity},
      .options = configuration->options};
  iree_status_t status = iree_ok_status();
  if (text->image.contract || text->image.prepare.size) {
    loom_service_finite_model_options_t image_options = {
        .sources = configuration->sources,
        .asset_directory = text->image.assets,
        .options = text->image.options,
        .specialization_cache = text->image.specialization_cache};
    image_options.sources.component = text->image.contract;
    image_options.sources.prepare = text->image.prepare;
    image_options.sources.control = text->image.control;
    status = loom_service_finite_component_allocate(
        registration->device, pool, &image_options, observer, host_allocator,
        &registration->image);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_load_allocate(
        registration->device, pool, &model_options, observer.wake,
        observer.user_data, host_allocator, &registration->load);
  }
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_text_registration_prepare,
        .retire = loom_serve_text_registration_retire,
        .parameters = loom_serve_text_registration_parameters,
        .set_pinned = loom_serve_text_registration_set_pinned,
        .activate = loom_serve_text_registration_activate,
        .deactivate = loom_serve_text_registration_deactivate,
        .destroy = loom_serve_text_registration_destroy};
  } else {
    loom_service_finite_component_free(registration->image);
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

static iree_status_t loom_serve_model_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  static iree_status_t (*const create[])(
      void*, const loom_serve_model_configuration_t*,
      loom_runtime_wake_callback_t, loom_runtime_telemetry_stream_t*,
      iree_allocator_t, loom_serve_registration_t*) = {
      [LOOM_SERVICE_KIND_TEXT] = loom_serve_text_registration_create,
      [LOOM_SERVICE_KIND_SEQUENCE] = loom_serve_text_registration_create,
      [LOOM_SERVICE_KIND_IMAGE] = loom_serve_image_registration_create,
      [LOOM_SERVICE_KIND_EMBEDDING] = loom_serve_finite_registration_create,
      [LOOM_SERVICE_KIND_DECISION] = loom_serve_finite_registration_create,
      [LOOM_SERVICE_KIND_SPEECH] = loom_serve_speech_registration_create,
      [LOOM_SERVICE_KIND_RECOGNITION] =
          loom_serve_recognition_registration_create,
      [LOOM_SERVICE_KIND_ACTIVITY] = loom_serve_recognition_registration_create,
  };
  return create[configuration->kind](self, configuration, observer, stream,
                                     host_allocator, out_registration);
}

static iree_status_t loom_serve_model_registration_query_status(void* self) {
  const loom_serve_model_registration_options_t* options = self;
  const iree_host_size_t pool_count =
      loom_runtime_device_group_pool_count(options->device_group);
  for (iree_host_size_t i = 0; i < pool_count; ++i) {
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(
        loom_runtime_device_group_pool_at(options->device_group, i));
    if (pool) {
      IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_query_status(pool));
    }
  }
  return iree_ok_status();
}

loom_serve_registration_factory_t loom_serve_model_registration_factory(
    const loom_serve_model_registration_options_t* options) {
  return (loom_serve_registration_factory_t){
      .self = (void*)options,
      .kinds =
          (1u << LOOM_SERVICE_KIND_EMBEDDING) |
          (1u << LOOM_SERVICE_KIND_DECISION) | (1u << LOOM_SERVICE_KIND_IMAGE) |
          (1u << LOOM_SERVICE_KIND_SPEECH) |
          (1u << LOOM_SERVICE_KIND_RECOGNITION) |
          (1u << LOOM_SERVICE_KIND_ACTIVITY) |
          (1u << LOOM_SERVICE_KIND_SEQUENCE) | (1u << LOOM_SERVICE_KIND_TEXT),
      .device_names = loom_runtime_device_group_names(options->device_group),
      .pool_count = loom_runtime_device_group_pool_count(options->device_group),
      .pools = loom_runtime_device_group_pool_bindings(options->device_group),
      .resolution_sink =
          loom_runtime_host_compiler_sink(loom_runtime_device_host(
              loom_runtime_device_group_at(options->device_group, 0))),
      .create = loom_serve_model_registration_create,
      .query_status = loom_serve_model_registration_query_status};
}

loom_serve_text_prefix_disk_options_t loom_serve_text_merge_prefix_disk_options(
    const loom_serve_text_prefix_disk_options_t* server_defaults,
    const loom_serve_text_configuration_t* text) {
  loom_serve_text_prefix_disk_options_t merged =
      loom_serve_text_prefix_disk_options_default();
  if (server_defaults &&
      (server_defaults->directory.size || server_defaults->max_bytes ||
       server_defaults->min_tokens || server_defaults->min_delta_tokens ||
       server_defaults->max_pending_writes)) {
    merged = *server_defaults;
    if (merged.max_bytes == 0) {
      merged.max_bytes = LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES;
    }
    if (merged.max_pending_writes == 0) {
      merged.max_pending_writes =
          LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_PENDING_WRITES;
    }
  }
  if (text) {
    if (text->has_prefix_cache_dir) {
      merged.directory = text->prefix_cache_dir;
    }
    if (text->has_prefix_cache_max_bytes) {
      merged.max_bytes = text->prefix_cache_max_bytes;
    }
    if (text->has_prefix_cache_min_tokens) {
      merged.min_tokens = text->prefix_cache_min_tokens;
    }
    if (text->has_prefix_cache_min_delta_tokens) {
      merged.min_delta_tokens = text->prefix_cache_min_delta_tokens;
    }
  }
  return merged;
}

#define LOOM_SERVE_MODEL_FP_WEIGHT_WINDOW_BYTES ((iree_host_size_t)64 * 1024)
#define LOOM_SERVE_MODEL_FP_MAX_DIR_DEPTH 32

static void loom_fp_update_u64(loom_sha256_state_t* hash, uint64_t value) {
  uint8_t encoded[8];
  iree_unaligned_store_le_u64(encoded, value);
  loom_sha256_update(hash, iree_make_const_byte_span(encoded, sizeof(encoded)));
}

static void loom_fp_update_bytes(loom_sha256_state_t* hash, const void* data,
                                 iree_host_size_t size) {
  loom_fp_update_u64(hash, (uint64_t)size);
  if (size > 0) {
    loom_sha256_update(hash, iree_make_const_byte_span(data, size));
  }
}

static void loom_fp_update_sv(loom_sha256_state_t* hash,
                              iree_string_view_t value) {
  loom_fp_update_bytes(hash, value.data, value.size);
}

static iree_status_t loom_fp_update_source_file(
    loom_sha256_state_t* hash, const loom_runtime_sources_t* sources,
    iree_string_view_t locator, bool optional_missing,
    iree_allocator_t host_allocator) {
  if (iree_string_view_is_empty(locator)) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  loomc_source_t* source = NULL;
  iree_status_t status =
      loom_runtime_sources_open(sources, locator, host_allocator, &source);
  if (!iree_status_is_ok(status)) {
    if (optional_missing && iree_status_is_not_found(status)) {
      iree_status_ignore(status);
      loom_fp_update_u64(hash, 2);
      return iree_ok_status();
    }
    return status;
  }
  const loomc_byte_span_t bytes = loomc_source_contents(source);
  loom_fp_update_u64(hash, 1);
  loom_fp_update_bytes(hash, bytes.data, bytes.data_length);
  loomc_source_release(source);
  return iree_ok_status();
}

static int loom_fp_open_nonblock(const char* path) {
  int fd = -1;
  do {
    fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  } while (fd < 0 && errno == EINTR);
  return fd;
}

#if !defined(IREE_PLATFORM_WINDOWS)
static int loom_fp_openat_nonblock(int dir_fd, const char* name) {
  int fd = -1;
  do {
    fd = openat(dir_fd, name, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  } while (fd < 0 && errno == EINTR);
  return fd;
}
#endif  // !IREE_PLATFORM_WINDOWS

static iree_status_t loom_fp_pread_all(int fd, uint64_t offset, void* buffer,
                                       iree_host_size_t length) {
  uint8_t* dst = (uint8_t*)buffer;
  iree_host_size_t remaining = length;
  uint64_t pos = offset;
  while (remaining > 0) {
    const ssize_t n = pread(fd, dst, remaining, (off_t)pos);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return iree_make_status(
          iree_status_code_from_errno(errno),
          "failed to read parameter file for model fingerprint");
    }
    if (n == 0) {
      return iree_make_status(
          IREE_STATUS_DATA_LOSS,
          "unexpected EOF reading parameter file for model fingerprint");
    }
    dst += (iree_host_size_t)n;
    remaining -= (iree_host_size_t)n;
    pos += (uint64_t)n;
  }
  return iree_ok_status();
}

static iree_status_t loom_fp_hash_regular_fd(int fd, uint64_t file_size,
                                             loom_sha256_t* out_head,
                                             loom_sha256_t* out_tail,
                                             iree_allocator_t host_allocator) {
  const iree_host_size_t window =
      file_size < LOOM_SERVE_MODEL_FP_WEIGHT_WINDOW_BYTES
          ? (iree_host_size_t)file_size
          : LOOM_SERVE_MODEL_FP_WEIGHT_WINDOW_BYTES;
  if (window == 0) {
    loom_sha256_compute(iree_const_byte_span_empty(), out_head);
    *out_tail = *out_head;
    return iree_ok_status();
  }
  void* scratch = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, window, &scratch));
  iree_status_t status = loom_fp_pread_all(fd, 0, scratch, window);
  if (iree_status_is_ok(status)) {
    loom_sha256_compute(iree_make_const_byte_span(scratch, window), out_head);
    if (file_size <= LOOM_SERVE_MODEL_FP_WEIGHT_WINDOW_BYTES) {
      *out_tail = *out_head;
    } else {
      status = loom_fp_pread_all(fd, file_size - window, scratch, window);
      if (iree_status_is_ok(status)) {
        loom_sha256_compute(iree_make_const_byte_span(scratch, window),
                            out_tail);
      }
    }
  }
  iree_allocator_free(host_allocator, scratch);
  return status;
}

typedef struct loom_fp_dir_file_t {
  char* rel_path;
  uint64_t file_size;
  loom_sha256_t head_digest;
  loom_sha256_t tail_digest;
} loom_fp_dir_file_t;

typedef struct loom_fp_dir_file_list_t {
  loom_fp_dir_file_t* entries;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_fp_dir_file_list_t;

static void loom_fp_dir_file_list_deinitialize(
    loom_fp_dir_file_list_t* list, iree_allocator_t host_allocator) {
  for (iree_host_size_t i = 0; i < list->count; ++i) {
    iree_allocator_free(host_allocator, list->entries[i].rel_path);
  }
  iree_allocator_free(host_allocator, list->entries);
  memset(list, 0, sizeof(*list));
}

static iree_status_t loom_fp_dir_file_list_push(
    loom_fp_dir_file_list_t* list, char* rel_path, uint64_t file_size,
    const loom_sha256_t* head_digest, const loom_sha256_t* tail_digest,
    iree_allocator_t host_allocator) {
  if (list->count == list->capacity) {
    if (list->capacity > IREE_HOST_SIZE_MAX / 2) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "directory manifest capacity overflow");
    }
    const iree_host_size_t new_capacity =
        list->capacity ? list->capacity * 2 : 16;
    loom_fp_dir_file_t* grown = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        host_allocator, new_capacity, sizeof(*grown), (void**)&grown));
    if (list->count) {
      memcpy(grown, list->entries, list->count * sizeof(*list->entries));
    }
    iree_allocator_free(host_allocator, list->entries);
    list->entries = grown;
    list->capacity = new_capacity;
  }
  list->entries[list->count++] = (loom_fp_dir_file_t){
      .rel_path = rel_path,
      .file_size = file_size,
      .head_digest = *head_digest,
      .tail_digest = *tail_digest,
  };
  return iree_ok_status();
}

static int loom_fp_compare_dir_files(const void* lhs, const void* rhs) {
  const loom_fp_dir_file_t* a = (const loom_fp_dir_file_t*)lhs;
  const loom_fp_dir_file_t* b = (const loom_fp_dir_file_t*)rhs;
  return strcmp(a->rel_path, b->rel_path);
}

static iree_status_t loom_fp_join_rel_path(iree_string_view_t prefix,
                                           const char* name,
                                           iree_allocator_t host_allocator,
                                           char** out_path) {
  *out_path = NULL;
  const iree_host_size_t name_len = strlen(name);
  iree_host_size_t total = 0;
  bool ok = true;
  if (prefix.size > 0) {
    ok = iree_host_size_checked_add(prefix.size, 1, &total) &&
         iree_host_size_checked_add(total, name_len, &total) &&
         iree_host_size_checked_add(total, 1, &total);
  } else {
    ok = iree_host_size_checked_add(name_len, 1, &total);
  }
  if (!ok) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "relative asset path exceeds representable size");
  }
  char* copy = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total, (void**)&copy));
  char* cursor = copy;
  if (prefix.size > 0) {
    memcpy(cursor, prefix.data, prefix.size);
    cursor += prefix.size;
    *cursor++ = '/';
  }
  memcpy(cursor, name, name_len);
  cursor[name_len] = '\0';
  *out_path = copy;
  return iree_ok_status();
}

static void loom_fp_hash_dir_file_list(loom_sha256_state_t* hash,
                                       loom_fp_dir_file_list_t* list) {
  if (list->count > 1) {
    qsort(list->entries, list->count, sizeof(*list->entries),
          loom_fp_compare_dir_files);
  }
  loom_fp_update_u64(hash, 4);
  loom_fp_update_u64(hash, (uint64_t)list->count);
  for (iree_host_size_t i = 0; i < list->count; ++i) {
    const loom_fp_dir_file_t* entry = &list->entries[i];
    loom_fp_update_sv(hash, iree_make_cstring_view(entry->rel_path));
    loom_fp_update_u64(hash, entry->file_size);
    loom_sha256_update(
        hash, iree_make_const_byte_span(entry->head_digest.bytes,
                                        sizeof(entry->head_digest)));
    loom_sha256_update(
        hash, iree_make_const_byte_span(entry->tail_digest.bytes,
                                        sizeof(entry->tail_digest)));
  }
}

#if !defined(IREE_PLATFORM_WINDOWS)
// Consumes |dir_fd| in all outcomes.
static iree_status_t loom_fp_collect_dir_files(
    int dir_fd, iree_string_view_t rel_prefix, uint32_t depth,
    loom_fp_dir_file_list_t* list, iree_allocator_t host_allocator) {
  if (depth > LOOM_SERVE_MODEL_FP_MAX_DIR_DEPTH) {
    close(dir_fd);
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "directory traversal exceeded maximum nesting depth for fingerprint");
  }
  DIR* dir = fdopendir(dir_fd);
  if (!dir) {
    const int saved_errno = errno;
    close(dir_fd);
    return iree_make_status(
        iree_status_code_from_errno(saved_errno),
        "failed to open directory stream for model fingerprint");
  }
  iree_status_t status = iree_ok_status();
  const int underlying_fd = dirfd(dir);
  for (;;) {
    errno = 0;
    struct dirent* entry = readdir(dir);
    if (!entry) {
      if (errno != 0) {
        status = iree_make_status(
            iree_status_code_from_errno(errno),
            "failed to read directory entry for model fingerprint");
      }
      break;
    }
    if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
      continue;
    }
    int child_fd = loom_fp_openat_nonblock(underlying_fd, entry->d_name);
    if (child_fd < 0) {
      status = iree_make_status(
          iree_status_code_from_errno(errno),
          "failed to open directory entry '%s' for model fingerprint",
          entry->d_name);
      break;
    }
    struct stat child_st;
    if (fstat(child_fd, &child_st) != 0) {
      const int saved_errno = errno;
      close(child_fd);
      status = iree_make_status(
          iree_status_code_from_errno(saved_errno),
          "failed to stat directory entry '%s' for model fingerprint",
          entry->d_name);
      break;
    }
    char* child_rel = NULL;
    status = loom_fp_join_rel_path(rel_prefix, entry->d_name, host_allocator,
                                   &child_rel);
    if (!iree_status_is_ok(status)) {
      close(child_fd);
      break;
    }
    if (S_ISREG(child_st.st_mode) && child_st.st_size >= 0) {
      const uint64_t file_size = (uint64_t)child_st.st_size;
      loom_sha256_t head_digest = {{0}};
      loom_sha256_t tail_digest = {{0}};
      status = loom_fp_hash_regular_fd(child_fd, file_size, &head_digest,
                                       &tail_digest, host_allocator);
      close(child_fd);
      if (iree_status_is_ok(status)) {
        status = loom_fp_dir_file_list_push(list, child_rel, file_size,
                                            &head_digest, &tail_digest,
                                            host_allocator);
      }
      if (!iree_status_is_ok(status)) {
        iree_allocator_free(host_allocator, child_rel);
        break;
      }
    } else if (S_ISDIR(child_st.st_mode)) {
      // Transfers child_fd ownership to recursive call.
      status = loom_fp_collect_dir_files(child_fd,
                                         iree_make_cstring_view(child_rel),
                                         depth + 1, list, host_allocator);
      iree_allocator_free(host_allocator, child_rel);
      if (!iree_status_is_ok(status)) {
        break;
      }
    } else {
      close(child_fd);
      iree_allocator_free(host_allocator, child_rel);
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "directory entry '%s' is neither a regular file nor a directory",
          entry->d_name);
      break;
    }
  }
  closedir(dir);
  return status;
}

// Consumes |dir_fd| in all outcomes.
static iree_status_t loom_fp_hash_dir_fd(loom_sha256_state_t* hash, int dir_fd,
                                         iree_allocator_t host_allocator) {
  loom_fp_dir_file_list_t list;
  memset(&list, 0, sizeof(list));
  iree_status_t status = loom_fp_collect_dir_files(
      dir_fd, iree_string_view_empty(), 0, &list, host_allocator);
  if (iree_status_is_ok(status)) {
    loom_fp_hash_dir_file_list(hash, &list);
  }
  loom_fp_dir_file_list_deinitialize(&list, host_allocator);
  return status;
}

static iree_status_t loom_fp_update_fs_path(
    loom_sha256_state_t* hash, iree_string_view_t base_directory,
    iree_string_view_t locator, bool allow_directory, bool optional_missing,
    iree_allocator_t host_allocator) {
  if (iree_string_view_is_empty(locator)) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  char* resolved = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_path_resolve(base_directory, locator,
                                                 host_allocator, &resolved));
  int fd = loom_fp_open_nonblock(resolved);
  if (fd < 0) {
    const int saved_errno = errno;
    if (optional_missing && saved_errno == ENOENT) {
      iree_allocator_free(host_allocator, resolved);
      loom_fp_update_u64(hash, 2);
      return iree_ok_status();
    }
    iree_status_t status = iree_make_status(
        iree_status_code_from_errno(saved_errno),
        "failed to open path '%s' for model fingerprint", resolved);
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  struct stat st;
  if (fstat(fd, &st) != 0) {
    const int saved_errno = errno;
    close(fd);
    iree_status_t status = iree_make_status(
        iree_status_code_from_errno(saved_errno),
        "failed to stat path '%s' for model fingerprint", resolved);
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  if (S_ISREG(st.st_mode) && st.st_size >= 0) {
    const uint64_t file_size = (uint64_t)st.st_size;
    loom_sha256_t head_digest = {{0}};
    loom_sha256_t tail_digest = {{0}};
    iree_status_t status = loom_fp_hash_regular_fd(
        fd, file_size, &head_digest, &tail_digest, host_allocator);
    close(fd);
    if (iree_status_is_ok(status)) {
      iree_string_view_t dirname = iree_string_view_empty();
      iree_string_view_t basename = iree_string_view_empty();
      iree_file_path_split(iree_make_cstring_view(resolved), &dirname,
                           &basename);
      loom_fp_update_u64(hash, 1);
      loom_fp_update_sv(hash, basename);
      loom_fp_update_u64(hash, file_size);
      loom_sha256_update(hash, iree_make_const_byte_span(head_digest.bytes,
                                                         sizeof(head_digest)));
      loom_sha256_update(hash, iree_make_const_byte_span(tail_digest.bytes,
                                                         sizeof(tail_digest)));
    }
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  if (S_ISDIR(st.st_mode) && allow_directory) {
    iree_allocator_free(host_allocator, resolved);
    return loom_fp_hash_dir_fd(hash, fd, host_allocator);
  }
  close(fd);
  iree_status_t status = iree_make_status(
      IREE_STATUS_INVALID_ARGUMENT,
      allow_directory
          ? "path '%s' is neither a regular file nor a directory"
          : "parameter path '%s' is not a regular file",
      resolved);
  iree_allocator_free(host_allocator, resolved);
  return status;
}
#else
static iree_status_t loom_fp_collect_dir_path(
    const char* dir_path, iree_string_view_t rel_prefix, uint32_t depth,
    loom_fp_dir_file_list_t* list, iree_allocator_t host_allocator) {
  if (depth > LOOM_SERVE_MODEL_FP_MAX_DIR_DEPTH) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "directory traversal exceeded maximum nesting depth for fingerprint");
  }
  DIR* dir = opendir(dir_path);
  if (!dir) {
    const int saved_errno = errno;
    return iree_make_status(
        iree_status_code_from_errno(saved_errno),
        "failed to open directory stream for model fingerprint");
  }
  iree_status_t status = iree_ok_status();
  struct dirent* entry = NULL;
  while (iree_status_is_ok(status) && (entry = readdir(dir)) != NULL) {
    if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
      continue;
    }
    char* child_path = NULL;
    status = loom_fp_join_rel_path(iree_make_cstring_view(dir_path),
                                   entry->d_name, host_allocator, &child_path);
    if (!iree_status_is_ok(status)) {
      break;
    }
    struct stat child_st;
    memset(&child_st, 0, sizeof(child_st));
    if (stat(child_path, &child_st) != 0) {
      const int saved_errno = errno;
      iree_allocator_free(host_allocator, child_path);
      status = iree_make_status(
          iree_status_code_from_errno(saved_errno),
          "failed to stat directory entry '%s' for model fingerprint",
          entry->d_name);
      break;
    }
    char* child_rel = NULL;
    status = loom_fp_join_rel_path(rel_prefix, entry->d_name, host_allocator,
                                   &child_rel);
    if (!iree_status_is_ok(status)) {
      iree_allocator_free(host_allocator, child_path);
      break;
    }
    if (S_ISREG(child_st.st_mode) && child_st.st_size >= 0) {
      const uint64_t file_size = (uint64_t)child_st.st_size;
      int child_fd = loom_fp_open_nonblock(child_path);
      iree_allocator_free(host_allocator, child_path);
      if (child_fd < 0) {
        const int saved_errno = errno;
        iree_allocator_free(host_allocator, child_rel);
        status = iree_make_status(
            iree_status_code_from_errno(saved_errno),
            "failed to open directory entry '%s' for model fingerprint",
            entry->d_name);
        break;
      }
      loom_sha256_t head_digest = {{0}};
      loom_sha256_t tail_digest = {{0}};
      status = loom_fp_hash_regular_fd(child_fd, file_size, &head_digest,
                                       &tail_digest, host_allocator);
      close(child_fd);
      if (iree_status_is_ok(status)) {
        status = loom_fp_dir_file_list_push(list, child_rel, file_size,
                                            &head_digest, &tail_digest,
                                            host_allocator);
      }
      if (!iree_status_is_ok(status)) {
        iree_allocator_free(host_allocator, child_rel);
        break;
      }
    } else if (S_ISDIR(child_st.st_mode)) {
      status = loom_fp_collect_dir_path(
          child_path, iree_make_cstring_view(child_rel), depth + 1, list,
          host_allocator);
      iree_allocator_free(host_allocator, child_path);
      iree_allocator_free(host_allocator, child_rel);
      if (!iree_status_is_ok(status)) {
        break;
      }
    } else {
      iree_allocator_free(host_allocator, child_path);
      iree_allocator_free(host_allocator, child_rel);
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "directory entry '%s' is neither a regular file nor a directory",
          entry->d_name);
      break;
    }
  }
  closedir(dir);
  return status;
}

static iree_status_t loom_fp_hash_dir_path(loom_sha256_state_t* hash,
                                           const char* dir_path,
                                           iree_allocator_t host_allocator) {
  loom_fp_dir_file_list_t list;
  memset(&list, 0, sizeof(list));
  iree_status_t status = loom_fp_collect_dir_path(
      dir_path, iree_string_view_empty(), 0, &list, host_allocator);
  if (iree_status_is_ok(status)) {
    loom_fp_hash_dir_file_list(hash, &list);
  }
  loom_fp_dir_file_list_deinitialize(&list, host_allocator);
  return status;
}

static iree_status_t loom_fp_update_fs_path(
    loom_sha256_state_t* hash, iree_string_view_t base_directory,
    iree_string_view_t locator, bool allow_directory, bool optional_missing,
    iree_allocator_t host_allocator) {
  if (iree_string_view_is_empty(locator)) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  char* resolved = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_path_resolve(base_directory, locator,
                                                 host_allocator, &resolved));
  struct stat st;
  memset(&st, 0, sizeof(st));
  if (stat(resolved, &st) != 0) {
    const int saved_errno = errno;
    if (optional_missing && saved_errno == ENOENT) {
      iree_allocator_free(host_allocator, resolved);
      loom_fp_update_u64(hash, 2);
      return iree_ok_status();
    }
    iree_status_t status = iree_make_status(
        iree_status_code_from_errno(saved_errno),
        "failed to open path '%s' for model fingerprint", resolved);
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  if (S_ISREG(st.st_mode) && st.st_size >= 0) {
    int fd = loom_fp_open_nonblock(resolved);
    if (fd < 0) {
      const int saved_errno = errno;
      iree_status_t status = iree_make_status(
          iree_status_code_from_errno(saved_errno),
          "failed to open path '%s' for model fingerprint", resolved);
      iree_allocator_free(host_allocator, resolved);
      return status;
    }
    struct stat st_fd;
    memset(&st_fd, 0, sizeof(st_fd));
    if (fstat(fd, &st_fd) != 0) {
      const int saved_errno = errno;
      close(fd);
      iree_status_t status = iree_make_status(
          iree_status_code_from_errno(saved_errno),
          "failed to stat path '%s' for model fingerprint", resolved);
      iree_allocator_free(host_allocator, resolved);
      return status;
    }
    if (!S_ISREG(st_fd.st_mode) || st_fd.st_size < 0) {
      close(fd);
      iree_status_t status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          allow_directory
              ? "path '%s' is neither a regular file nor a directory"
              : "parameter path '%s' is not a regular file",
          resolved);
      iree_allocator_free(host_allocator, resolved);
      return status;
    }
    const uint64_t file_size = (uint64_t)st_fd.st_size;
    loom_sha256_t head_digest = {{0}};
    loom_sha256_t tail_digest = {{0}};
    iree_status_t status = loom_fp_hash_regular_fd(
        fd, file_size, &head_digest, &tail_digest, host_allocator);
    close(fd);
    if (iree_status_is_ok(status)) {
      iree_string_view_t dirname = iree_string_view_empty();
      iree_string_view_t basename = iree_string_view_empty();
      iree_file_path_split(iree_make_cstring_view(resolved), &dirname,
                           &basename);
      loom_fp_update_u64(hash, 1);
      loom_fp_update_sv(hash, basename);
      loom_fp_update_u64(hash, file_size);
      loom_sha256_update(hash, iree_make_const_byte_span(head_digest.bytes,
                                                         sizeof(head_digest)));
      loom_sha256_update(hash, iree_make_const_byte_span(tail_digest.bytes,
                                                         sizeof(tail_digest)));
    }
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  if (S_ISDIR(st.st_mode) && allow_directory) {
    iree_status_t status =
        loom_fp_hash_dir_path(hash, resolved, host_allocator);
    iree_allocator_free(host_allocator, resolved);
    return status;
  }
  iree_status_t status = iree_make_status(
      IREE_STATUS_INVALID_ARGUMENT,
      allow_directory
          ? "path '%s' is neither a regular file nor a directory"
          : "parameter path '%s' is not a regular file",
      resolved);
  iree_allocator_free(host_allocator, resolved);
  return status;
}
#endif  // !IREE_PLATFORM_WINDOWS


static iree_status_t loom_fp_normalize_package_prefix(
    const loom_runtime_sources_t* sources, iree_string_view_t locator,
    iree_allocator_t host_allocator, iree_string_builder_t* out_prefix) {
  iree_status_t status = iree_string_builder_append_string(
      out_prefix, loom_runtime_package_directory(sources->package));
  const iree_string_view_t parts[2] = {sources->package_directory, locator};
  for (iree_host_size_t p = 0; p < 2 && iree_status_is_ok(status); ++p) {
    iree_string_view_t remaining = parts[p];
    while (remaining.size && iree_status_is_ok(status)) {
      iree_string_view_t component = iree_string_view_empty();
      iree_string_view_split(remaining, '/', &component, &remaining);
      if (component.size == 0 ||
          iree_string_view_equal(component, IREE_SV("."))) {
        continue;
      }
      if (iree_string_view_equal(component, IREE_SV(".."))) {
        if (out_prefix->size == 0) {
          status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "asset locator escapes its package");
        } else {
          --out_prefix->size;
          while (out_prefix->size &&
                 out_prefix->buffer[out_prefix->size - 1] != '/') {
            --out_prefix->size;
          }
          out_prefix->buffer[out_prefix->size] = '\0';
        }
      } else {
        status = iree_string_builder_append_string(out_prefix, component);
        if (iree_status_is_ok(status)) {
          status = iree_string_builder_append_cstring(out_prefix, "/");
        }
      }
    }
  }
  return status;
}

static bool loom_fp_package_member_matches(iree_string_view_t member_id,
                                           iree_string_view_t prefix_no_slash) {
  if (prefix_no_slash.size == 0) {
    return true;
  }
  if (iree_string_view_equal(member_id, prefix_no_slash)) {
    return true;
  }
  return member_id.size > prefix_no_slash.size &&
         memcmp(member_id.data, prefix_no_slash.data, prefix_no_slash.size) ==
             0 &&
         member_id.data[prefix_no_slash.size] == '/';
}

static iree_status_t loom_fp_update_assets_path(
    loom_sha256_state_t* hash, const loom_runtime_sources_t* sources,
    iree_string_view_t locator, bool optional_missing,
    iree_allocator_t host_allocator) {
  if (iree_string_view_is_empty(locator)) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  if (sources->package && !loom_runtime_path_is_absolute(locator)) {
    iree_string_builder_t normalized;
    iree_string_builder_initialize(host_allocator, &normalized);
    iree_status_t status = loom_fp_normalize_package_prefix(
        sources, locator, host_allocator, &normalized);
    if (iree_status_is_ok(status)) {
      iree_string_view_t prefix = iree_string_builder_view(&normalized);
      if (prefix.size > 0 && prefix.data[prefix.size - 1] == '/') {
        --prefix.size;
      }
      const iree_host_size_t file_count =
          loom_runtime_package_file_count(sources->package);
      iree_host_size_t match_count = 0;
      for (iree_host_size_t i = 0; i < file_count; ++i) {
        loomc_source_t* member =
            loom_runtime_package_file_at(sources->package, i);
        const iree_string_view_t id =
            iree_string_view_from_loomc(loomc_source_identifier(member));
        if (loom_fp_package_member_matches(id, prefix)) {
          ++match_count;
        }
      }
      if (match_count > 0) {
        loom_fp_update_u64(hash, 3);
        loom_fp_update_u64(hash, (uint64_t)match_count);
        for (iree_host_size_t i = 0; i < file_count; ++i) {
          loomc_source_t* member =
              loom_runtime_package_file_at(sources->package, i);
          const iree_string_view_t id =
              iree_string_view_from_loomc(loomc_source_identifier(member));
          if (loom_fp_package_member_matches(id, prefix)) {
            const loomc_byte_span_t bytes = loomc_source_contents(member);
            loom_fp_update_sv(hash, id);
            loom_fp_update_bytes(hash, bytes.data, bytes.data_length);
          }
        }
        iree_string_builder_deinitialize(&normalized);
        return iree_ok_status();
      }
    }
    iree_string_builder_deinitialize(&normalized);
    if (!iree_status_is_ok(status)) {
      return status;
    }
    if (sources->base_directory.size > 0) {
      return loom_fp_update_fs_path(hash, sources->base_directory, locator,
                                    /*allow_directory=*/true, optional_missing,
                                    host_allocator);
    }
    if (optional_missing) {
      loom_fp_update_u64(hash, 2);
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "package asset locator '%.*s' matched no members",
                            (int)locator.size, locator.data);
  }
  return loom_fp_update_fs_path(hash, sources->base_directory, locator,
                                /*allow_directory=*/true, optional_missing,
                                host_allocator);
}

typedef struct loom_fp_policy_entry_t {
  iree_string_view_t policy;
  loom_sha256_t digest;
} loom_fp_policy_entry_t;

typedef struct loom_fp_policy_cache_t {
  loom_fp_policy_entry_t* entries;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_fp_policy_cache_t;

static void loom_fp_policy_cache_deinitialize(loom_fp_policy_cache_t* cache,
                                              iree_allocator_t host_allocator) {
  iree_allocator_free(host_allocator, cache->entries);
  memset(cache, 0, sizeof(*cache));
}

static iree_status_t loom_fp_policy_cache_digest(
    loom_fp_policy_cache_t* cache, const loom_runtime_sources_t* sources,
    iree_string_view_t policy, iree_allocator_t host_allocator,
    loom_sha256_t* out_digest) {
  for (iree_host_size_t i = 0; i < cache->count; ++i) {
    if (iree_string_view_equal(cache->entries[i].policy, policy)) {
      *out_digest = cache->entries[i].digest;
      return iree_ok_status();
    }
  }
  loomc_source_t* source = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_sources_open(sources, policy, host_allocator, &source));
  const loomc_byte_span_t bytes = loomc_source_contents(source);
  loom_sha256_t digest = {{0}};
  loom_sha256_compute(iree_make_const_byte_span(bytes.data, bytes.data_length),
                      &digest);
  loomc_source_release(source);
  if (cache->count == cache->capacity) {
    if (cache->capacity > IREE_HOST_SIZE_MAX / 2) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "policy digest cache capacity overflow");
    }
    const iree_host_size_t new_capacity =
        cache->capacity ? cache->capacity * 2 : 8;
    loom_fp_policy_entry_t* grown = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        host_allocator, new_capacity, sizeof(*grown), (void**)&grown));
    if (cache->count) {
      memcpy(grown, cache->entries, cache->count * sizeof(*cache->entries));
    }
    iree_allocator_free(host_allocator, cache->entries);
    cache->entries = grown;
    cache->capacity = new_capacity;
  }
  cache->entries[cache->count++] =
      (loom_fp_policy_entry_t){.policy = policy, .digest = digest};
  *out_digest = digest;
  return iree_ok_status();
}

static iree_status_t loom_fp_update_preparation_parameter(
    loom_sha256_state_t* hash, const loom_runtime_sources_t* sources,
    const loom_runtime_preparation_parameter_t* parameter,
    loom_fp_policy_cache_t* policy_cache, iree_allocator_t host_allocator) {
  loom_fp_update_u64(hash, (uint64_t)parameter->binding);
  loom_fp_update_u64(hash, (uint64_t)parameter->arena);
  loom_fp_update_u64(hash, (uint64_t)parameter->source_count);
  for (uint32_t i = 0; i < parameter->source_count; ++i) {
    loom_fp_update_u64(hash, (uint64_t)parameter->source_ordinals[i]);
  }
  if (iree_string_view_is_empty(parameter->policy)) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  loom_sha256_t digest = {{0}};
  IREE_RETURN_IF_ERROR(loom_fp_policy_cache_digest(
      policy_cache, sources, parameter->policy, host_allocator, &digest));
  loom_fp_update_u64(hash, 1);
  loom_sha256_update(hash,
                     iree_make_const_byte_span(digest.bytes, sizeof(digest)));
  return iree_ok_status();
}

static iree_status_t loom_fp_update_preparation(
    loom_sha256_state_t* hash, const loom_runtime_sources_t* sources,
    const loom_runtime_preparation_t* preparation,
    iree_allocator_t host_allocator) {
  if (!preparation) {
    loom_fp_update_u64(hash, 0);
    return iree_ok_status();
  }
  loom_fp_update_u64(hash, 1);
  const uint32_t source_count =
      loom_runtime_preparation_source_count(preparation);
  loom_fp_update_u64(hash, (uint64_t)source_count);
  for (uint32_t s = 0; s < source_count; ++s) {
    const loom_model_file_list_t files =
        loom_runtime_preparation_source(preparation, s);
    loom_fp_update_u64(hash, (uint64_t)files.count);
    for (iree_host_size_t j = 0; j < files.count; ++j) {
      loom_fp_update_sv(hash, files.values[j].format);
      IREE_RETURN_IF_ERROR(loom_fp_update_fs_path(
          hash, sources->base_directory, files.values[j].path,
          /*allow_directory=*/true, /*optional_missing=*/false,
          host_allocator));
    }
  }
  loom_fp_policy_cache_t policy_cache;
  memset(&policy_cache, 0, sizeof(policy_cache));
  iree_status_t status = iree_ok_status();
  const iree_host_size_t stage_count =
      loom_runtime_preparation_stage_count(preparation);
  loom_fp_update_u64(hash, (uint64_t)stage_count);
  for (iree_host_size_t i = 0; i < stage_count && iree_status_is_ok(status);
       ++i) {
    const loom_runtime_preparation_stage_t* stage =
        loom_runtime_preparation_stage(preparation, i);
    loom_fp_update_sv(hash, stage->root);
    loom_fp_update_u64(hash, (uint64_t)stage->kind);
    loom_fp_update_u64(hash, (uint64_t)stage->tag);
    loom_fp_update_u64(hash, stage->workspace_limit_bytes);
    loom_fp_update_u64(hash, (uint64_t)stage->config.flags);
    loom_fp_update_sv(hash,
                      iree_string_view_from_loomc(stage->config.json_object));
    loom_fp_update_u64(hash, (uint64_t)stage->config.binding_count);
    for (iree_host_size_t k = 0; k < stage->config.binding_count; ++k) {
      const iree_string_view_t key =
          iree_string_view_from_loomc(stage->config.bindings[k].key);
      const iree_string_view_t value =
          iree_string_view_from_loomc(stage->config.bindings[k].value);
      loom_fp_update_sv(hash, key);
      // Dynamic KV pool capacity scales with --memory_bytes / elastic backing,
      // while persisted .loomkv snapshots store canonical logical blocks whose
      // layout is invariant to pool size (captured in storage_fingerprint).
      if (iree_string_view_equal(key, IREE_SV("pool_capacity")) ||
          iree_string_view_ends_with(key, IREE_SV(".pool_capacity"))) {
        loom_fp_update_u64(hash, 0);
      } else {
        loom_fp_update_sv(hash, value);
      }
    }
    loom_fp_update_u64(hash, (uint64_t)stage->parameter_count);
    for (iree_host_size_t p = 0;
         p < stage->parameter_count && iree_status_is_ok(status); ++p) {
      status = loom_fp_update_preparation_parameter(
          hash, sources, &stage->parameters[p], &policy_cache, host_allocator);
    }
  }
  const uint32_t arena_count =
      loom_runtime_preparation_arena_count(preparation);
  loom_fp_update_u64(hash, (uint64_t)arena_count);
  for (uint32_t a = 0; a < arena_count; ++a) {
    loom_fp_update_u64(hash,
                       loom_runtime_preparation_arena_capacity(preparation, a));
  }
  const uint32_t bank_count = loom_runtime_preparation_bank_count(preparation);
  loom_fp_update_u64(hash, (uint64_t)bank_count);
  for (uint32_t b = 0; b < bank_count && iree_status_is_ok(status); ++b) {
    status = loom_fp_update_preparation_parameter(
        hash, sources, loom_runtime_preparation_bank(preparation, b),
        &policy_cache, host_allocator);
  }
  loom_fp_update_sv(hash,
                    loom_runtime_preparation_bind_parameters(preparation));
  loom_fp_update_sv(hash,
                    loom_runtime_preparation_memory_forecast(preparation));
  loom_fp_policy_cache_deinitialize(&policy_cache, host_allocator);
  return status;
}

static iree_status_t loom_fp_update_card_providers(
    loom_sha256_state_t* hash, const loom_runtime_sources_t* sources,
    loom_model_provider_list_t providers, iree_allocator_t host_allocator) {
  loom_fp_update_u64(hash, (uint64_t)providers.count);
  for (iree_host_size_t i = 0; i < providers.count; ++i) {
    const loom_model_provider_t* provider = &providers.values[i];
    IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
        hash, sources, provider->file.path, /*optional_missing=*/false,
        host_allocator));
    loom_fp_update_sv(hash, provider->file.format);
    loom_fp_update_u64(hash, (uint64_t)provider->options.count);
    for (iree_host_size_t j = 0; j < provider->options.count; ++j) {
      loom_fp_update_sv(hash, provider->options.values[j]);
    }
    loom_fp_update_u64(hash, (uint64_t)provider->data.count);
    for (iree_host_size_t j = 0; j < provider->data.count; ++j) {
      IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
          hash, sources, provider->data.values[j].path,
          /*optional_missing=*/false, host_allocator));
      loom_fp_update_sv(hash, provider->data.values[j].format);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_compute_model_fingerprint(
    const uint8_t storage_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES],
    const loom_serve_model_configuration_t* configuration,
    const loom_runtime_preparation_t* preparation,
    iree_allocator_t host_allocator,
    uint8_t out_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES]) {
  if (!storage_fingerprint || !configuration || !out_fingerprint) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model fingerprint inputs must be non-null");
  }
  const loom_serve_text_configuration_t* text = &configuration->text;
  const loom_runtime_sources_t* sources = &configuration->sources;

  loom_sha256_state_t hash;
  loom_sha256_initialize(&hash);

  // 1. Versioned domain separator.
  loom_fp_update_sv(&hash, IREE_SV("loom.text.model_fingerprint.v1"));

  // 2. Storage geometry fingerprint (KV/recurrent/carry layout).
  loom_sha256_update(
      &hash, iree_make_const_byte_span(
                 storage_fingerprint, LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES));

  // 3. Structural text config fields & deployment options JSON.
  loom_fp_update_u64(&hash, (uint64_t)configuration->kind);
  loom_fp_update_u64(&hash, (uint64_t)text->context_capacity);
  loom_fp_update_u64(&hash, (uint64_t)text->draft_depth);
  loom_fp_update_sv(&hash, configuration->options);

  // 4. Direct program & source provider inputs.
  IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
      &hash, sources, sources->prepare, /*optional_missing=*/false,
      host_allocator));
  IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
      &hash, sources, sources->control, /*optional_missing=*/false,
      host_allocator));
  loom_fp_update_u64(&hash, (uint64_t)sources->count);
  for (iree_host_size_t i = 0; i < sources->count; ++i) {
    IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
        &hash, sources, sources->values[i], /*optional_missing=*/false,
        host_allocator));
  }

  // 5. Direct tokenizer file.
  IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
      &hash, sources, text->tokenizer, /*optional_missing=*/false,
      host_allocator));

  // 6. Evaluated primary preparation (actual bound parameter shards, draft
  // weights, weights.loom policies, stage configs, and arena/bank bindings).
  IREE_RETURN_IF_ERROR(
      loom_fp_update_preparation(&hash, sources, preparation, host_allocator));

  // 7. Direct weights / parameter file or directory fallback (when preparation
  // is absent or declared no bound sources).
  if (!preparation || loom_runtime_preparation_source_count(preparation) == 0) {
    IREE_RETURN_IF_ERROR(loom_fp_update_fs_path(
        &hash, sources->base_directory, text->weights,
        /*allow_directory=*/true, /*optional_missing=*/false, host_allocator));
  } else {
    loom_fp_update_u64(&hash, 0);
  }

  // 8. Resolved model card selection (when card-backed).
  if (sources->card) {
    const loom_model_selection_t* selection =
        loom_model_card_selection(sources->card);
    loom_fp_update_u64(&hash, 1);
    loom_fp_update_sv(&hash, selection->kind);
    loom_fp_update_u64(&hash, (uint64_t)selection->version);
    loom_fp_update_sv(&hash, selection->directory);
    loom_fp_update_sv(&hash, selection->config);
    loom_fp_update_sv(&hash, selection->options);
    IREE_RETURN_IF_ERROR(loom_fp_update_card_providers(
        &hash, sources, selection->inputs, host_allocator));
    IREE_RETURN_IF_ERROR(loom_fp_update_card_providers(
        &hash, sources, selection->libraries, host_allocator));
    loom_fp_update_u64(&hash, (uint64_t)selection->tokenizer_count);
    for (iree_host_size_t i = 0; i < selection->tokenizer_count; ++i) {
      const loom_model_tokenizer_t* tok = &selection->tokenizers[i];
      loom_fp_update_sv(&hash, tok->name);
      loom_fp_update_sv(&hash, tok->file.format);
      IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
          &hash, sources, tok->file.path, /*optional_missing=*/false,
          host_allocator));
    }
    loom_fp_update_u64(&hash, (uint64_t)selection->parameter_count);
    for (iree_host_size_t i = 0; i < selection->parameter_count; ++i) {
      const loom_model_parameter_t* param = &selection->parameters[i];
      // Primary bound sources were already strictly verified in section 6 when
      // |preparation| is present; card scopes belonging to lazy optional
      // components (such as "vision") must never block primary text load when
      // absent on disk, while still hashing their bytes whenever present.
      const bool optional_scope =
          preparation != NULL ||
          (selection->component_count > 0 &&
           !iree_string_view_equal(param->scope, IREE_SV("model")) &&
           !iree_string_view_equal(param->scope, IREE_SV("weights")));
      loom_fp_update_sv(&hash, param->scope);
      loom_fp_update_u64(&hash, (uint64_t)param->files.count);
      for (iree_host_size_t j = 0; j < param->files.count; ++j) {
        loom_fp_update_sv(&hash, param->files.values[j].format);
        IREE_RETURN_IF_ERROR(loom_fp_update_fs_path(
            &hash, sources->base_directory, param->files.values[j].path,
            /*allow_directory=*/true, optional_scope, host_allocator));
      }
    }
  } else {
    loom_fp_update_u64(&hash, 0);
  }

  // 9. Optional vision image component. Absent optional files hash an explicit
  // marker so lazy vision components never block primary text registration.
  const bool has_image =
      text->image.contract != NULL || text->image.prepare.size > 0;
  loom_fp_update_u64(&hash, has_image ? 1 : 0);
  if (has_image) {
    loom_fp_update_sv(&hash, text->image.options);
    if (text->image.contract) {
      loom_fp_update_u64(&hash, 1);
      loom_fp_update_sv(&hash, text->image.contract->name);
      loom_fp_update_sv(&hash, text->image.contract->export_prefix);
      loom_fp_update_u64(&hash, (uint64_t)text->image.contract->version);
      loom_fp_update_sv(&hash, text->image.contract->options);
      loom_fp_update_sv(&hash, text->image.contract->execution);
    } else {
      loom_fp_update_u64(&hash, 0);
    }
    IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
        &hash, sources, text->image.prepare, /*optional_missing=*/true,
        host_allocator));
    IREE_RETURN_IF_ERROR(loom_fp_update_source_file(
        &hash, sources, text->image.control, /*optional_missing=*/true,
        host_allocator));
    IREE_RETURN_IF_ERROR(loom_fp_update_assets_path(
        &hash, sources, text->image.assets, /*optional_missing=*/true,
        host_allocator));
  }

  loom_sha256_t digest = {{0}};
  loom_sha256_finalize(&hash, &digest);
  memcpy(out_fingerprint, digest.bytes,
         LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES);
  return iree_ok_status();
}
