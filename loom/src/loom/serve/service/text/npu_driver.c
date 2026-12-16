// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/npu_driver.h"

#include <ctype.h>
#include <errno.h>
#if defined(_WIN32)
#include "loom/compat/pthread_win32.h"
#else
#include <pthread.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#include "loom/compat/pthread_win32.h"
#else
#include <unistd.h>
#endif

#include "loom/runtime/command/program.h"

// Fixed 256-byte-aligned layout of %npu_bridge for capacity T_cap tokens:
//   [0]              MARKER + CTRL  (4096 B: 8-byte timestamp sentinel slots)
//   [ATTN_IN]        [T_cap, 2048] bf16  (T_cap * 4096 B)
//   [ATTN_HI]        [T_cap, 8192] bf16  (T_cap * 16384 B)
//   [GATED_IN]       [T_cap, 4096] bf16  (T_cap * 8192 B)
//   [OUT_HI]         [T_cap, 2048] bf16  (T_cap * 4096 B)
//   [FFN_IN]         [T_cap, 2048] bf16  (T_cap * 4096 B)
//   [SHARED_OUT]     [T_cap, 2048] bf16  (T_cap * 4096 B)
typedef struct loom_npu_bridge_layout_t {
  uint64_t token_capacity;
  uint64_t off_marker;
  uint64_t off_attn_in;
  uint64_t off_attn_hi;
  uint64_t off_gated_in;
  uint64_t off_out_hi;
  uint64_t off_ffn_in;
  uint64_t off_shared_out;
  uint64_t total_bytes;
} loom_npu_bridge_layout_t;

static loom_npu_bridge_layout_t loom_npu_bridge_layout_compute(
    uint64_t token_capacity) {
  loom_npu_bridge_layout_t l = {0};
  l.token_capacity = token_capacity;
  l.off_marker = 0;
  l.off_attn_in = LOOM_NPU_BRIDGE_HEADER_BYTES;
  l.off_attn_hi = l.off_attn_in + token_capacity * 4096ull;
  l.off_gated_in = l.off_attn_hi + token_capacity * 16384ull;
  l.off_out_hi = l.off_gated_in + token_capacity * 8192ull;
  l.off_ffn_in = l.off_out_hi + token_capacity * 4096ull;
  l.off_shared_out = l.off_ffn_in + token_capacity * 4096ull;
  l.total_bytes = l.off_shared_out + token_capacity * 4096ull;
  return l;
}

typedef struct loom_npu_split_segment_t {
  // Recorded GPU command buffer for commands BEFORE this sync point (NULL if
  // empty range).
  iree_hal_command_buffer_t* command_buffer;
  // Sync action to run after submitting command_buffer (LOOM_NPU_SYNC_NONE for
  // the trailing final segment).
  loom_npu_sync_point_t sync_point;
  uint32_t layer;
} loom_npu_split_segment_t;

typedef struct loom_npu_split_stage_t {
  bool valid;
  // Original stage ordinal in model->stages that this split stage replaces.
  uint32_t target_stage_index;
  // Number of rebindable bindings expected by the split stage (excluding
  // transient workspace, including %npu_bridge as the last user binding).
  uint32_t user_binding_count;
  loom_cmd_program_transient_requirement_t transient;
  iree_host_size_t segment_count;
  loom_npu_split_segment_t* segments;
} loom_npu_split_stage_t;

typedef enum loom_npu_plan_op_kind_e {
  LOOM_NPU_PLAN_OP_EXECUTE = 1,
  LOOM_NPU_PLAN_OP_JOIN = 2,
  LOOM_NPU_PLAN_OP_FEEDBACK = 3,
} loom_npu_plan_op_kind_t;

#define LOOM_NPU_PLAN_MAX_OPS 16
#define LOOM_NPU_PLAN_MAX_BINDINGS 8

typedef struct loom_npu_plan_op_t {
  loom_npu_plan_op_kind_t kind;
  union {
    struct {
      uint32_t stage_index;
      uint16_t binding_count;
      iree_hal_command_buffer_t* command_buffer;
      iree_hal_buffer_t* buffers[LOOM_NPU_PLAN_MAX_BINDINGS];
    } execute;
    struct {
      iree_hal_fence_t* fence;
    } join;
    struct {
      uint32_t slot;
      iree_hal_buffer_t* source;
      uint64_t offset;
      uint64_t length;
      iree_byte_span_t destination;
    } feedback;
  } u;
} loom_npu_plan_op_t;

typedef struct loom_npu_plan_t {
  uint32_t token_count;
  uint64_t sequence;
  bool capturing;
  iree_host_size_t op_count;
  loom_npu_plan_op_t ops[LOOM_NPU_PLAN_MAX_OPS];
} loom_npu_plan_t;

typedef struct loom_npu_inflight_op_t {
  bool active;
  loom_npu_op_t op;
  uint32_t layer;
  uint32_t tokens;
  loom_npu_ticket_t ticket;
  uint32_t wait_override_ms;
  iree_hal_buffer_mapping_t in_map;
  iree_hal_buffer_mapping_t out_map;
  bool mapped;
  iree_time_t submit_time;
} loom_npu_inflight_op_t;

struct loom_npu_driver_t {
  iree_allocator_t host_allocator;
  iree_hal_device_t* device;
  iree_hal_device_group_t* group;
  iree_hal_queue_t* dispatch;
  loom_runtime_execution_t* execution;
  iree_host_size_t stage_count;
  // Borrowed model stage bindings (for fallback/warm stages on driver thread).
  const loom_runtime_stage_t* stage_bindings;

  // Configuration.
  loom_npu_mode_t mode;
  uint32_t min_tokens;
  bool force_split_gpu;
  bool trace_timing;
  uint32_t begin_layer;
  uint32_t end_layer;
  uint32_t effective_widths[LOOM_NPU_OP_COUNT];
  uint32_t watchdog_ms;

  // XDNA2 runtime context (owned; NULL when unavailable under auto mode).
  loom_npu_ctx_t* npu_ctx;

  // Qwen4 split stages & bridge buffer (allocated when split IR is present).
  bool has_split_stages;
  loom_npu_bridge_layout_t bridge_layout;
  iree_hal_pool_t* bridge_pool;
  iree_hal_buffer_t* bridge_buffer;
  loom_npu_split_stage_t prefix_stage;
  loom_npu_split_stage_t suffix_stage;

  // Reusable aligned host scratch for CPU mock-fixture driver path (when
  // has_split_stages == false).
  uint16_t* mock_in_buf;
  uint16_t* mock_out_buf;
  size_t mock_in_elems;
  size_t mock_out_elems;

  // Completion frontier semaphore signaled/failed by the worker thread.
  iree_hal_semaphore_t* semaphore;
  uint64_t next_seq;

  // Plan currently being captured on the serialized owner thread.
  loom_npu_plan_t capture_plan;

  // Worker thread & synchronization.
  pthread_t thread;
  bool thread_started;
  pthread_mutex_t mutex;
  pthread_cond_t cond;
  bool shutdown;
  bool has_job;
  bool busy;
  bool retiring_resources;
  // Set when loom_npu_drain_and_poison() returns false (unretirable stuck
  // DMA/worker): active inflight mappings, bridge_buffer, bridge_pool, and
  // mock_{in,out}_buf are quarantined for process lifetime so a detached worker
  // can never access unmapped or freed memory.
  bool quarantined;
  loom_npu_inflight_op_t inflight;
  loom_npu_plan_t active_job;

  // Terminal outcome and diagnostics of the most recent epoch (protected by
  // mutex).
  loom_npu_epoch_outcome_t last_outcome;
  iree_status_t last_status;
  uint64_t last_op_tokens[LOOM_NPU_OP_COUNT];

  // Retirement observer callback (protected by mutex).
  bool retiring;
  void (*retire_wake)(void* user_data);
  void* retire_user_data;

  // Deterministic fault injection configuration (protected by mutex).
  struct {
    loom_npu_fault_point_t point;
    loom_npu_driver_fault_kind_t kind;
    int32_t target_layer;  // -1 = auto select by fault point
    int32_t target_op;     // -1 = auto select by fault point
    uint32_t delay_ms;
    bool armed;
  } fault;
};

static loom_npu_mode_t loom_npu_parse_mode_env(void) {
  const char* mode_env = getenv("LOOM_NPU_OFFLOAD");
  if (!mode_env || !*mode_env) return LOOM_NPU_MODE_OFF;
  const iree_string_view_t view = iree_make_cstring_view(mode_env);
  if (iree_string_view_equal_case(view, IREE_SV("auto"))) {
    return LOOM_NPU_MODE_AUTO;
  }
  if (iree_string_view_equal_case(view, IREE_SV("required"))) {
    return LOOM_NPU_MODE_REQUIRED;
  }
  return LOOM_NPU_MODE_OFF;
}

static uint32_t loom_npu_parse_min_tokens_env(void) {
  const char* min_env = getenv("LOOM_NPU_MIN_TOKENS");
  if (min_env && *min_env && min_env[0] != '-') {
    char* end = NULL;
    const unsigned long long parsed = strtoull(min_env, &end, 10);
    if (end != min_env && *end == '\0' && parsed > 0 && parsed <= INT32_MAX) {
      return (uint32_t)parsed;
    }
  }
  return LOOM_NPU_DEFAULT_MIN_TOKENS;
}

static bool loom_npu_env_bool(const char* name, bool default_value) {
  const char* val = getenv(name);
  if (!val || !*val) return default_value;
  if (strcmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
      strcasecmp(val, "yes") == 0) {
    return true;
  }
  if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
      strcasecmp(val, "no") == 0) {
    return false;
  }
  return default_value;
}

static uint32_t loom_npu_env_u32(const char* name, uint32_t default_value) {
  const char* val = getenv(name);
  if (!val || !*val) return default_value;
  char* end = NULL;
  unsigned long v = strtoul(val, &end, 10);
  if (!end || *end != '\0' || v > UINT32_MAX) return default_value;
  return (uint32_t)v;
}

static int loom_npu_parse_op_name(const char* s, size_t len) {
  if (len == 5 && strncasecmp(s, "gdn_z", 5) == 0) return LOOM_NPU_OP_GDN_Z;
  if (len == 10 && strncasecmp(s, "gdn_out_hi", 10) == 0)
    return LOOM_NPU_OP_GDN_OUT_HI;
  if (len == 8 && strncasecmp(s, "qsa_q_hi", 8) == 0)
    return LOOM_NPU_OP_QSA_Q_HI;
  if (len == 10 && strncasecmp(s, "qsa_out_hi", 10) == 0)
    return LOOM_NPU_OP_QSA_OUT_HI;
  if (len == 10 && strncasecmp(s, "shared_ffn", 10) == 0)
    return LOOM_NPU_OP_SHARED_FFN;
  return -1;
}

static void loom_npu_apply_op_env_filters(uint32_t widths[LOOM_NPU_OP_COUNT]) {
  const char* enable = getenv("LOOM_NPU_ENABLE_OPS");
  if (enable && *enable && strcasecmp(enable, "all") != 0) {
    bool keep[LOOM_NPU_OP_COUNT] = {false};
    const char* p = enable;
    while (*p) {
      while (*p == ',' || *p == ' ') ++p;
      const char* start = p;
      while (*p && *p != ',' && *p != ' ') ++p;
      const int op = loom_npu_parse_op_name(start, (size_t)(p - start));
      if (op >= 0 && op < LOOM_NPU_OP_COUNT) keep[op] = true;
    }
    for (int i = 0; i < LOOM_NPU_OP_COUNT; ++i) {
      if (!keep[i]) widths[i] = 0;
    }
  }
  const char* disable = getenv("LOOM_NPU_DISABLE_OPS");
  if (disable && *disable) {
    if (strcasecmp(disable, "all") == 0) {
      for (int i = 0; i < LOOM_NPU_OP_COUNT; ++i) widths[i] = 0;
      return;
    }
    const char* p = disable;
    while (*p) {
      while (*p == ',' || *p == ' ') ++p;
      const char* start = p;
      while (*p && *p != ',' && *p != ' ') ++p;
      const int op = loom_npu_parse_op_name(start, (size_t)(p - start));
      if (op >= 0 && op < LOOM_NPU_OP_COUNT) widths[op] = 0;
    }
  }
}

static void loom_npu_parse_fault_env(loom_npu_driver_t* driver) {
  const char* spec = getenv("LOOM_NPU_FAULT_INJECT");
  if (!spec || !*spec || strcasecmp(spec, "none") == 0 ||
      strcmp(spec, "0") == 0) {
    return;
  }
  driver->fault.target_layer = -1;
  driver->fault.target_op = -1;
  if (strcasecmp(spec, "kv") == 0 || strcasecmp(spec, "after_kv_append") == 0) {
    driver->fault.point = LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND;
    driver->fault.kind = LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT;
    driver->fault.armed = true;
    return;
  }
  if (strcasecmp(spec, "gdn") == 0 ||
      strcasecmp(spec, "after_gdn_mutation") == 0) {
    driver->fault.point = LOOM_NPU_FAULT_POINT_AFTER_GDN_MUTATION;
    driver->fault.kind = LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT;
    driver->fault.armed = true;
    return;
  }
  if (strcasecmp(spec, "final") == 0 ||
      strcasecmp(spec, "at_final_join") == 0) {
    driver->fault.point = LOOM_NPU_FAULT_POINT_AT_FINAL_JOIN;
    driver->fault.kind = LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT;
    driver->fault.armed = true;
    return;
  }
  if (strcasecmp(spec, "unretirable") == 0 ||
      strcasecmp(spec, "unretirable_npu") == 0) {
    driver->fault.point = LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND;
    driver->fault.kind = LOOM_NPU_FAULT_KIND_UNRETIRABLE_NPU;
    driver->fault.armed = true;
    return;
  }
  if (strcasecmp(spec, "unretirable_gpu") == 0) {
    driver->fault.point = LOOM_NPU_FAULT_POINT_AFTER_GDN_MUTATION;
    driver->fault.kind = LOOM_NPU_FAULT_KIND_UNRETIRABLE_GPU;
    driver->fault.armed = true;
    return;
  }
  // Format: <layer>:<op>:<kind>
  const char* c1 = strchr(spec, ':');
  const char* c2 = c1 ? strchr(c1 + 1, ':') : NULL;
  if (c1 && c2) {
    char* end = NULL;
    long layer = strtol(spec, &end, 10);
    int op = loom_npu_parse_op_name(c1 + 1, (size_t)(c2 - (c1 + 1)));
    const char* kind_s = c2 + 1;
    if (end == c1 && layer >= 0 && layer < 1024 && op >= 0) {
      driver->fault.target_layer = (int32_t)layer;
      driver->fault.target_op = op;
      driver->fault.point = LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND;
      if (strcasecmp(kind_s, "timeout") == 0) {
        driver->fault.kind = LOOM_NPU_FAULT_KIND_RECOVERABLE_TIMEOUT;
      } else if (strcasecmp(kind_s, "stuck") == 0 ||
                 strcasecmp(kind_s, "unretirable") == 0) {
        driver->fault.kind = LOOM_NPU_FAULT_KIND_UNRETIRABLE_NPU;
      } else if (strcasecmp(kind_s, "gpu") == 0) {
        driver->fault.kind = LOOM_NPU_FAULT_KIND_UNRETIRABLE_GPU;
      } else {
        driver->fault.kind = LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT;
      }
      driver->fault.armed = true;
    }
  }
}

// Lightweight scan for `"num_layers": <N>` in the manifest JSON so we pass the
// exact layer range [begin_layer, end_layer) to loom_npu_init().
static uint32_t loom_npu_read_manifest_num_layers(const char* manifest_path,
                                                  uint32_t fallback) {
  if (!manifest_path || !*manifest_path) return fallback;
  FILE* f = fopen(manifest_path, "rb");
  if (!f) return fallback;
  char buf[4096];
  const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
  fclose(f);
  buf[n] = '\0';
  const char* key = strstr(buf, "\"num_layers\"");
  if (!key) return fallback;
  const char* colon = strchr(key, ':');
  if (!colon) return fallback;
  char* end = NULL;
  unsigned long val = strtoul(colon + 1, &end, 10);
  if (!end || val == 0 || val > 1024) return fallback;
  return (uint32_t)val;
}

static bool loom_npu_resolve_manifest_path(iree_string_view_t model_dir,
                                           char* out_path, size_t out_cap) {
  const char* env = getenv("LOOM_NPU_MANIFEST");
  if (env && *env) {
    if (strlen(env) + 1 > out_cap) return false;
    memcpy(out_path, env, strlen(env) + 1);
    return true;
  }
  if (model_dir.size > 0) {
    const int written = snprintf(out_path, out_cap,
                                 "%.*s/parameter/npu-prefill-manifest.json",
                                 (int)model_dir.size, model_dir.data);
    if (written > 0 && (size_t)written < out_cap && _access(out_path, R_OK) == 0) {
      return true;
    }
  }
  out_path[0] = '\0';
  return false;
}

static void loom_npu_plan_clear(loom_npu_plan_t* plan) {
  for (iree_host_size_t i = 0; i < plan->op_count; ++i) {
    loom_npu_plan_op_t* op = &plan->ops[i];
    if (op->kind == LOOM_NPU_PLAN_OP_EXECUTE) {
      iree_hal_command_buffer_release(op->u.execute.command_buffer);
      op->u.execute.command_buffer = NULL;
      for (uint16_t b = 0; b < op->u.execute.binding_count; ++b) {
        iree_hal_buffer_release(op->u.execute.buffers[b]);
        op->u.execute.buffers[b] = NULL;
      }
    } else if (op->kind == LOOM_NPU_PLAN_OP_JOIN) {
      iree_hal_fence_release(op->u.join.fence);
      op->u.join.fence = NULL;
    } else if (op->kind == LOOM_NPU_PLAN_OP_FEEDBACK) {
      iree_hal_buffer_release(op->u.feedback.source);
      op->u.feedback.source = NULL;
    }
  }
  memset(plan, 0, sizeof(*plan));
}

static void loom_npu_split_stage_free(loom_npu_split_stage_t* stage,
                                      iree_allocator_t allocator) {
  if (!stage) return;
  for (iree_host_size_t i = 0; i < stage->segment_count; ++i) {
    iree_hal_command_buffer_release(stage->segments[i].command_buffer);
  }
  iree_allocator_free(allocator, stage->segments);
  memset(stage, 0, sizeof(*stage));
}

static bool loom_npu_stage_has_config_i64(
    const loom_runtime_preparation_stage_t* decl, iree_string_view_t key,
    const char* expected_value) {
  const size_t expected_len = strlen(expected_value);
  for (iree_host_size_t i = 0; i < decl->config.binding_count; ++i) {
    const loomc_config_binding_t* b = &decl->config.bindings[i];
    if (b->key.size == key.size &&
        memcmp(b->key.data, key.data, key.size) == 0 &&
        b->value.size == expected_len &&
        memcmp(b->value.data, expected_value, expected_len) == 0) {
      return true;
    }
  }
  return false;
}

static uint64_t loom_npu_stage_get_config_u64(
    const loom_runtime_preparation_stage_t* decl, iree_string_view_t key,
    uint64_t fallback) {
  for (iree_host_size_t i = 0; i < decl->config.binding_count; ++i) {
    const loomc_config_binding_t* b = &decl->config.bindings[i];
    if (b->key.size == key.size &&
        memcmp(b->key.data, key.data, key.size) == 0 && b->value.size > 0 &&
        b->value.size < 32) {
      char tmp[32];
      memcpy(tmp, b->value.data, b->value.size);
      tmp[b->value.size] = '\0';
      char* end = NULL;
      unsigned long long v = strtoull(tmp, &end, 10);
      if (end && *end == '\0') return (uint64_t)v;
    }
  }
  return fallback;
}

static iree_status_t loom_npu_check_compatible_parameters(
    const loom_cmd_program_t* baseline, const loom_cmd_program_t* candidate) {
  if (baseline->parameter_roots.count != 1 ||
      candidate->parameter_roots.count != 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "NPU split stage requires exactly 1 parameter root");
  }
  const loom_cmd_program_parameter_root_t base_root =
      loom_cmd_program_parameter_root_at(baseline, 0);
  const loom_cmd_program_parameter_root_t cand_root =
      loom_cmd_program_parameter_root_at(candidate, 0);
  if (cand_root.required_byte_length > base_root.required_byte_length ||
      baseline->parameters.count != candidate->parameters.count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "NPU split stage parameter table count/size differs from baseline "
        "(cand=%u base=%u, cand_bytes=%llu base_bytes=%llu)",
        candidate->parameters.count, baseline->parameters.count,
        (unsigned long long)cand_root.required_byte_length,
        (unsigned long long)base_root.required_byte_length);
  }
  for (uint32_t i = 0; i < candidate->parameters.count; ++i) {
    const loom_cmd_program_parameter_t lhs =
        loom_cmd_program_parameter_at(baseline, i);
    const loom_cmd_program_parameter_t rhs =
        loom_cmd_program_parameter_at(candidate, i);
    if (!iree_string_view_equal(lhs.key, rhs.key) ||
        lhs.fixed_buffer_index != rhs.fixed_buffer_index ||
        lhs.byte_offset != rhs.byte_offset ||
        lhs.byte_length != rhs.byte_length) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "NPU split stage parameter %u mismatch: base=%.*s@%llu vs "
          "cand=%.*s@%llu",
          i, (int)lhs.key.size, lhs.key.data,
          (unsigned long long)lhs.byte_offset, (int)rhs.key.size, rhs.key.data,
          (unsigned long long)rhs.byte_offset);
    }
  }
  return iree_ok_status();
}

static bool loom_npu_match_sync_sentinel(const loom_cmd_program_t* prog,
                                         uint32_t bridge_root_index,
                                         loom_cmd_program_command_t cmd,
                                         uint32_t* out_layer,
                                         loom_npu_sync_point_t* out_sync) {
  const loom_cmd_program_command_kind_t base_kind =
      loom_cmd_program_command_kind_base(cmd.kind);
  if (base_kind != LOOM_CMD_PROGRAM_COMMAND_KIND_TIMESTAMP) return false;
  const loom_cmd_program_buffer_ref_t ref = loom_cmd_program_buffer_ref_at(
      prog, cmd.payload.timestamp.target_buffer_ref);
  if (ref.role != LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE ||
      ref.root_index != bridge_root_index ||
      ref.byte_offset >= LOOM_NPU_BRIDGE_HEADER_BYTES ||
      (ref.byte_offset & 7ull) != 0 || ref.byte_length != 8ull) {
    return false;
  }
  const uint32_t slot = (uint32_t)(ref.byte_offset / 8ull);
  const uint32_t sp = slot % LOOM_NPU_SYNC_SLOTS_PER_LAYER;
  if (sp < (uint32_t)LOOM_NPU_SYNC_ATTN_IN_READY ||
      sp > (uint32_t)LOOM_NPU_SYNC_SHARED_OUT_JOIN) {
    return false;
  }
  if (out_layer) *out_layer = slot / LOOM_NPU_SYNC_SLOTS_PER_LAYER;
  if (out_sync) *out_sync = (loom_npu_sync_point_t)sp;
  return true;
}

static iree_status_t loom_npu_compile_and_slice_stage(
    loom_npu_driver_t* driver, loom_runtime_jit_t* jit,
    iree_hal_command_buffer_mode_t command_mode, iree_string_view_t split_root,
    uint32_t target_stage_index,
    const loom_runtime_preparation_stage_t* base_decl,
    const loom_serve_text_stage_t* base_stage,
    loom_npu_split_stage_t* out_stage) {
  memset(out_stage, 0, sizeof(*out_stage));
  // Build augmented config bindings: copy base_decl->config + 8 NPU configs.
  const size_t base_count = base_decl->config.binding_count;
  const size_t extra_count = 8;
  const size_t total_count = base_count + extra_count;
  loomc_config_binding_t* bindings = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      driver->host_allocator, total_count, sizeof(*bindings),
      (void**)&bindings));
  for (size_t i = 0; i < base_count; ++i) {
    bindings[i] = base_decl->config.bindings[i];
  }
  char num_bufs[8][32];
  static const char* kKeys[8] = {
      "flash_next.npu_gdn_z_width",      "flash_next.npu_gdn_out_width",
      "flash_next.npu_qsa_q_width",      "flash_next.npu_qsa_out_width",
      "flash_next.npu_shared_ffn_width", "flash_next.npu_force_split_gpu",
      "flash_next.npu_begin_layer",      "flash_next.npu_end_layer",
  };
  const uint32_t vals[8] = {
      driver->effective_widths[LOOM_NPU_OP_GDN_Z],
      driver->effective_widths[LOOM_NPU_OP_GDN_OUT_HI],
      driver->effective_widths[LOOM_NPU_OP_QSA_Q_HI],
      driver->effective_widths[LOOM_NPU_OP_QSA_OUT_HI],
      driver->effective_widths[LOOM_NPU_OP_SHARED_FFN],
      driver->force_split_gpu ? 1u : 0u,
      driver->begin_layer,
      driver->end_layer,
  };
  for (size_t i = 0; i < extra_count; ++i) {
    snprintf(num_bufs[i], sizeof(num_bufs[i]), "%u", vals[i]);
    bindings[base_count + i] = (loomc_config_binding_t){
        .key = {kKeys[i], strlen(kKeys[i])},
        .value = {num_bufs[i], strlen(num_bufs[i])},
    };
  }
  loomc_config_options_t cfg = {
      .bindings = bindings,
      .binding_count = total_count,
      .json_object = base_decl->config.json_object,
      .flags = base_decl->config.flags,
  };

  loom_runtime_jit_stage_t* compiled = NULL;
  iree_status_t status =
      loom_runtime_jit_compile(jit, split_root, &cfg, &compiled);
  iree_allocator_free(driver->host_allocator, bindings);
  IREE_RETURN_IF_ERROR(status);

  const loom_cmd_program_t* prog = loom_runtime_jit_stage_program(compiled);
  if (!prog) {
    loom_runtime_jit_stage_free(compiled);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "NPU split stage is not a command program");
  }
  status = loom_npu_check_compatible_parameters(base_stage->program, prog);
  if (!iree_status_is_ok(status)) {
    loom_runtime_jit_stage_free(compiled);
    return status;
  }

  // Reserve transient workspace peak on the shared execution workspace.
  const loom_cmd_program_transient_requirement_t transient =
      prog->requirements.transient;
  if (transient.required_byte_length > 0) {
    status = loom_runtime_execution_reserve_workspace(
        driver->execution, transient.required_byte_length,
        transient.minimum_alignment);
    if (!iree_status_is_ok(status)) {
      loom_runtime_jit_stage_free(compiled);
      return status;
    }
  }

  const bool has_ws = transient.required_byte_length != 0;
  const uint32_t user_binding_count =
      prog->requirements.rebindable_binding_count - (has_ws ? 1u : 0u);
  if (user_binding_count == 0) {
    loom_runtime_jit_stage_free(compiled);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "NPU split stage missing %npu_bridge binding");
  }
  const uint32_t bridge_root_index = user_binding_count - 1u;

  // Pass 1: count sentinel TIMESTAMP commands on %npu_bridge header slots.
  const uint32_t cmd_count = prog->commands.count;
  iree_host_size_t sentinel_count = 0;
  for (uint32_t i = 0; i < cmd_count; ++i) {
    const loom_cmd_program_command_t cmd = loom_cmd_program_command_at(prog, i);
    if (loom_npu_match_sync_sentinel(prog, bridge_root_index, cmd, NULL,
                                     NULL)) {
      ++sentinel_count;
    }
  }

  const iree_host_size_t seg_cap = sentinel_count + 1;
  loom_npu_split_segment_t* segments = NULL;
  status = iree_allocator_malloc_array(driver->host_allocator, seg_cap,
                                       sizeof(*segments), (void**)&segments);
  if (!iree_status_is_ok(status)) {
    loom_runtime_jit_stage_free(compiled);
    return status;
  }

  // Pass 2: record each slice between consecutive sentinel TIMESTAMP commands
  // using loom_runtime_jit_stage_record(..., &range, base_stage->fixed_buffers,
  // &cb). The sentinel TIMESTAMP commands themselves are never recorded.
  const iree_hal_queue_family_t* queue_family =
      iree_hal_queue_family(driver->dispatch);
  uint32_t seg_start = 0;
  iree_host_size_t seg_idx = 0;
  for (uint32_t i = 0; i <= cmd_count && iree_status_is_ok(status); ++i) {
    bool is_end = (i == cmd_count);
    bool is_sentinel = false;
    uint32_t sentinel_layer = 0;
    loom_npu_sync_point_t sentinel_sync = LOOM_NPU_SYNC_NONE;
    if (!is_end) {
      const loom_cmd_program_command_t cmd =
          loom_cmd_program_command_at(prog, i);
      is_sentinel = loom_npu_match_sync_sentinel(
          prog, bridge_root_index, cmd, &sentinel_layer, &sentinel_sync);
    }
    if (!is_end && !is_sentinel) continue;

    // Trim any standalone execution barrier at the exact end of [seg_start, i)
    // and ensure range starts/ends cleanly on barrier-wave boundaries.
    uint32_t seg_end = i;
    while (seg_start < seg_end &&
           loom_cmd_program_command_kind_base(
               loom_cmd_program_command_at(prog, seg_start).kind) ==
               LOOM_CMD_PROGRAM_COMMAND_KIND_BARRIER_EXECUTION) {
      ++seg_start;
    }
    while (seg_end > seg_start &&
           loom_cmd_program_command_kind_base(
               loom_cmd_program_command_at(prog, seg_end - 1).kind) ==
               LOOM_CMD_PROGRAM_COMMAND_KIND_BARRIER_EXECUTION) {
      --seg_end;
    }

    iree_hal_command_buffer_t* cb = NULL;
    if (seg_end > seg_start) {
      const loom_cmd_program_command_range_t range = {
          .first_command = seg_start,
          .command_count = seg_end - seg_start,
      };
      status = loom_runtime_jit_stage_record(compiled, queue_family,
                                             command_mode, &range,
                                             base_stage->fixed_buffers, &cb);
    }
    if (iree_status_is_ok(status)) {
      segments[seg_idx].command_buffer = cb;
      if (is_sentinel) {
        segments[seg_idx].layer = sentinel_layer;
        segments[seg_idx].sync_point = sentinel_sync;
      } else {
        segments[seg_idx].layer = 0;
        segments[seg_idx].sync_point = LOOM_NPU_SYNC_NONE;
      }
      ++seg_idx;
      seg_start = i + 1;
    }
  }

  if (iree_status_is_ok(status)) {
    out_stage->valid = true;
    out_stage->target_stage_index = target_stage_index;
    out_stage->user_binding_count = user_binding_count;
    out_stage->transient = transient;
    out_stage->segment_count = seg_idx;
    out_stage->segments = segments;
  } else {
    for (iree_host_size_t k = 0; k < seg_idx; ++k) {
      iree_hal_command_buffer_release(segments[k].command_buffer);
    }
    iree_allocator_free(driver->host_allocator, segments);
  }
  loom_runtime_jit_stage_free(compiled);
  return status;
}

static iree_status_t loom_npu_allocate_bridge_buffer(
    loom_npu_driver_t* driver, uint64_t token_capacity) {
  driver->bridge_layout = loom_npu_bridge_layout_compute(token_capacity);
  const iree_hal_queue_family_t* dispatch =
      loom_runtime_execution_dispatch_family(driver->execution);
  const iree_hal_queue_family_t* transfer =
      loom_runtime_execution_transfer_family(driver->execution);
  const iree_hal_pool_family_access_t families[] = {
      {.family = dispatch,
       .usage = IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER},
      {.family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER},
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = dispatch == transfer ? 1 : 2,
      .families = families,
      .host = {.access =
                   IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               .modes = IREE_HAL_MAPPING_MODE_SCOPED,
               .properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED},
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  options.trace_name = IREE_SV("npu prefill bridge");
  IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(
      driver->group, scope, &options, driver->host_allocator,
      &driver->bridge_pool));
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(driver->bridge_pool, &capabilities);
  if (!iree_all_bits_set(capabilities.memory_type,
                         IREE_HAL_MEMORY_TYPE_HOST_LOCAL)) {
    iree_hal_pool_release(driver->bridge_pool);
    driver->bridge_pool = NULL;
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "NPU prefill bridge requires CPU-cached HOST_LOCAL memory");
  }
  const iree_hal_pool_reservation_request_t req =
      iree_hal_make_pool_reservation_request(driver->bridge_layout.total_bytes,
                                             256);
  IREE_RETURN_IF_ERROR(loom_runtime_execution_alloca_from_pool(
      driver->execution, driver->bridge_pool, 1, &req, &driver->bridge_buffer));
  // Zero the 4 KiB header asynchronously on the execution timeline (zero
  // host waits during load; retired by load->readiness.frontier).
  static const uint8_t kZeroHeader[LOOM_NPU_BRIDGE_HEADER_BYTES] = {0};
  const iree_hal_transfer_region_t region = {
      .row_length = sizeof(kZeroHeader),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload = {.source = kZeroHeader,
                 .target_buffer = driver->bridge_buffer,
                 .region = &region},
  };
  uint64_t completion = 0;
  return loom_runtime_execution_transfer(driver->execution, 1, &upload,
                                         &completion);
}

static bool loom_npu_should_inject_fault(loom_npu_driver_t* driver,
                                         uint32_t layer, loom_npu_op_t op,
                                         loom_npu_driver_fault_kind_t* out_kind) {
  *out_kind = LOOM_NPU_FAULT_KIND_NONE;
  pthread_mutex_lock(&driver->mutex);
  if (!driver->fault.armed || driver->fault.kind == LOOM_NPU_FAULT_KIND_NONE) {
    pthread_mutex_unlock(&driver->mutex);
    return false;
  }
  bool match = false;
  if (driver->fault.target_layer >= 0 && driver->fault.target_op >= 0) {
    match = (layer == (uint32_t)driver->fault.target_layer &&
             (int32_t)op == driver->fault.target_op);
  } else {
    switch (driver->fault.point) {
      case LOOM_NPU_FAULT_POINT_AFTER_KV_APPEND:
        // First QSA layer in slice (layer % 4 == 3), QSA_Q_HI or QSA_OUT_HI.
        match = ((layer % 4u) == 3u &&
                 (op == LOOM_NPU_OP_QSA_Q_HI || op == LOOM_NPU_OP_QSA_OUT_HI));
        break;
      case LOOM_NPU_FAULT_POINT_AFTER_GDN_MUTATION:
        // First GDN layer in slice, after GDN state mutation (GDN_OUT_HI or
        // SHARED_FFN fallback if GDN_OUT_HI disabled).
        match = ((layer % 4u) != 3u &&
                 (op == LOOM_NPU_OP_GDN_OUT_HI ||
                  (driver->effective_widths[LOOM_NPU_OP_GDN_OUT_HI] == 0 &&
                   op == LOOM_NPU_OP_SHARED_FFN)));
        break;
      case LOOM_NPU_FAULT_POINT_AT_FINAL_JOIN:
        // Final layer of the slice.
        match = (layer + 1u == driver->end_layer &&
                 (op == LOOM_NPU_OP_SHARED_FFN || op == LOOM_NPU_OP_QSA_OUT_HI ||
                  op == LOOM_NPU_OP_GDN_OUT_HI));
        break;
      case LOOM_NPU_FAULT_POINT_NONE:
      default:
        match = false;
        break;
    }
  }
  if (match) {
    *out_kind = driver->fault.kind;
    driver->fault.armed = false;  // One-shot so post-fault recovery can run!
  }
  pthread_mutex_unlock(&driver->mutex);
  return match;
}

static iree_status_t loom_npu_arm_xdna_fault(
    loom_npu_driver_t* driver, uint32_t layer, loom_npu_op_t op,
    loom_npu_driver_fault_kind_t kind, uint32_t* out_wait_override_ms,
    bool* out_simulated_gpu_loss) {
  *out_wait_override_ms = 0;
  switch (kind) {
    case LOOM_NPU_FAULT_KIND_RECOVERABLE_XRT:
      if (driver->npu_ctx) {
        loom_npu_inject_fault_for_test(driver->npu_ctx, layer, op,
                                       LOOM_NPU_FAULT_RUNTIME_ERROR);
      }
      return iree_ok_status();
    case LOOM_NPU_FAULT_KIND_RECOVERABLE_TIMEOUT:
      if (driver->npu_ctx) {
        loom_npu_inject_fault_for_test(driver->npu_ctx, layer, op,
                                       LOOM_NPU_FAULT_TIMEOUT_RECOVERABLE);
        // Use a shorter wait timeout than the worker's 200 ms synthetic stall
        // so loom_npu_wait() returns genuine DEADLINE_EXCEEDED while the worker
        // is still active, exercising deferred unmap after drain_and_poison().
        *out_wait_override_ms = 25u;
      }
      return iree_ok_status();
    case LOOM_NPU_FAULT_KIND_UNRETIRABLE_NPU:
      if (driver->npu_ctx) {
        loom_npu_inject_fault_for_test(driver->npu_ctx, layer, op,
                                       LOOM_NPU_FAULT_UNRETIRABLE);
        *out_wait_override_ms = 50u;
      }
      return iree_ok_status();
    case LOOM_NPU_FAULT_KIND_UNRETIRABLE_GPU:
      *out_simulated_gpu_loss = true;
      return iree_make_status(IREE_STATUS_ABORTED,
                              "injected unretirable GPU fence failure");
    case LOOM_NPU_FAULT_KIND_GPU_SUBMIT_ERROR:
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "injected non-NPU GPU submission error");
    case LOOM_NPU_FAULT_KIND_NONE:
    default:
      return iree_ok_status();
  }
}

static void loom_npu_inflight_unmap(loom_npu_inflight_op_t* inflight) {
  if (!inflight->mapped) return;
  iree_status_ignore(iree_hal_buffer_unmap_range(&inflight->in_map));
  iree_status_ignore(iree_hal_buffer_unmap_range(&inflight->out_map));
  inflight->mapped = false;
}

static iree_status_t loom_npu_launch_bridge_op(
    loom_npu_driver_t* driver, loom_npu_op_t op, uint32_t layer,
    uint32_t tokens, uint64_t in_off, uint64_t in_cols, uint64_t out_off,
    uint64_t out_cols, loom_npu_inflight_op_t* inflight,
    bool* out_simulated_gpu_loss, bool* out_fault_from_npu) {
  memset(inflight, 0, sizeof(*inflight));
  if (!driver->npu_ctx || !loom_npu_is_healthy(driver->npu_ctx) ||
      driver->effective_widths[op] == 0 || layer < driver->begin_layer ||
      layer >= driver->end_layer) {
    return iree_ok_status();
  }
  loom_npu_driver_fault_kind_t injected = LOOM_NPU_FAULT_KIND_NONE;
  if (loom_npu_should_inject_fault(driver, layer, op, &injected)) {
    IREE_RETURN_IF_ERROR(loom_npu_arm_xdna_fault(
        driver, layer, op, injected, &inflight->wait_override_ms,
        out_simulated_gpu_loss));
  }
  const uint64_t in_bytes = (uint64_t)tokens * in_cols * sizeof(uint16_t);
  const uint64_t out_bytes = (uint64_t)tokens * out_cols * sizeof(uint16_t);
  IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
      driver->bridge_buffer, IREE_HAL_MAPPING_MODE_SCOPED,
      IREE_HAL_MEMORY_ACCESS_READ, IREE_HAL_BUFFER_MAP_FLAG_NONE, in_off,
      in_bytes, &inflight->in_map));
  iree_status_t status = iree_hal_buffer_map_range(
      driver->bridge_buffer, IREE_HAL_MAPPING_MODE_SCOPED,
      IREE_HAL_MEMORY_ACCESS_WRITE, IREE_HAL_BUFFER_MAP_FLAG_NONE, out_off,
      out_bytes, &inflight->out_map);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(iree_hal_buffer_unmap_range(&inflight->in_map));
    return status;
  }
  inflight->mapped = true;
  inflight->op = op;
  inflight->layer = layer;
  inflight->tokens = tokens;
  inflight->submit_time = iree_time_now();
  status = loom_npu_submit(
      driver->npu_ctx, op, layer, tokens,
      (const uint16_t*)inflight->in_map.contents.data,
      (uint16_t*)inflight->out_map.contents.data, &inflight->ticket);
  if (!iree_status_is_ok(status)) {
    *out_fault_from_npu = true;
    loom_npu_inflight_unmap(inflight);
    return status;
  }
  inflight->active = true;
  return iree_ok_status();
}

static iree_status_t loom_npu_join_inflight_op(
    loom_npu_driver_t* driver, loom_npu_inflight_op_t* inflight,
    uint64_t op_tokens[LOOM_NPU_OP_COUNT], int64_t* io_npu_wait_ns,
    bool* out_fault_from_npu) {
  if (!inflight->active) return iree_ok_status();
  const iree_time_t w0 = iree_time_now();
  const uint32_t timeout = inflight->wait_override_ms
                               ? inflight->wait_override_ms
                               : driver->watchdog_ms;
  iree_status_t status =
      loom_npu_wait(driver->npu_ctx, inflight->ticket, timeout);
  *io_npu_wait_ns += (iree_time_now() - w0);
  inflight->active = false;
  // Per xdna_offload.h: keep mapped pointers valid until either loom_npu_wait()
  // completes (non-DEADLINE_EXCEEDED) or loom_npu_drain_and_poison() returns
  // true. On timeout the XDNA2 worker may still be reading/writing the mapped
  // bridge memory, so defer unmap to loom_npu_driver_run_job()'s fault handler.
  if (iree_status_code(status) != IREE_STATUS_DEADLINE_EXCEEDED) {
    loom_npu_inflight_unmap(inflight);
  }
  if (iree_status_is_ok(status)) {
    op_tokens[inflight->op] += inflight->tokens;
  } else {
    *out_fault_from_npu = true;
  }
  return status;
}

// Direct HAL semaphore waits for the background NPU driver thread.
// NEVER call loom_runtime_execution_wait() or loom_runtime_execution_drain()
// from the background driver thread: on elastic virtual_pool backing, those
// call loom_runtime_virtual_pool_wait/await(), which require exclusive physical
// owner serialization and would race with the service owner thread's
// loom_runtime_device_group_advance() and overwrite its wake observers.
static iree_status_t loom_npu_wait_execution_work(loom_npu_driver_t* driver,
                                                  uint64_t value) {
  if (!value) return iree_ok_status();
  const loom_runtime_execution_frontier_t frontier =
      loom_runtime_execution_frontier(driver->execution);
  if (!frontier.semaphores[0]) return iree_ok_status();
  return iree_hal_semaphore_wait(frontier.semaphores[0], value,
                                 iree_infinite_timeout(),
                                 IREE_ASYNC_WAIT_FLAG_NONE);
}

static iree_status_t loom_npu_wait_execution_all(loom_npu_driver_t* driver,
                                                 iree_timeout_t timeout) {
  const loom_runtime_execution_frontier_t frontier =
      loom_runtime_execution_frontier(driver->execution);
  iree_status_t status = iree_ok_status();
  if (frontier.values[0] > 0 && frontier.semaphores[0]) {
    status = iree_hal_semaphore_wait(frontier.semaphores[0], frontier.values[0],
                                     timeout, IREE_ASYNC_WAIT_FLAG_NONE);
  }
  if (frontier.values[1] > 0 && frontier.semaphores[1]) {
    status = iree_status_join(
        status, iree_hal_semaphore_wait(frontier.semaphores[1],
                                        frontier.values[1], timeout,
                                        IREE_ASYNC_WAIT_FLAG_NONE));
  }
  return status;
}

static iree_status_t loom_npu_execute_split_stage(
    loom_npu_driver_t* driver, const loom_npu_split_stage_t* split,
    uint32_t token_count, uint16_t model_binding_count,
    iree_hal_buffer_t* const* model_buffers,
    uint64_t op_tokens[LOOM_NPU_OP_COUNT], int64_t* io_gpu_wait_ns,
    int64_t* io_npu_wait_ns, loom_npu_inflight_op_t* inflight,
    bool* out_simulated_gpu_loss, bool* out_fault_from_npu) {
  const bool has_ws = split->transient.required_byte_length != 0;
  const uint32_t total_bindings = split->user_binding_count + (has_ws ? 1u : 0u);
  if ((uint32_t)model_binding_count + 1u != split->user_binding_count ||
      total_bindings > 16) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "NPU split stage binding count mismatch (model=%u split_user=%u)",
        model_binding_count, split->user_binding_count);
  }
  iree_hal_buffer_binding_t bindings[16];
  for (uint16_t i = 0; i < model_binding_count; ++i) {
    const uint32_t slot = i + (has_ws && i >= split->transient.binding_index);
    bindings[slot] = (iree_hal_buffer_binding_t){
        model_buffers[i], 0, iree_hal_buffer_byte_length(model_buffers[i])};
  }
  {
    const uint32_t bridge_user_idx = model_binding_count;
    const uint32_t slot =
        bridge_user_idx +
        (has_ws && bridge_user_idx >= split->transient.binding_index);
    bindings[slot] = (iree_hal_buffer_binding_t){
        driver->bridge_buffer, 0, driver->bridge_layout.total_bytes};
  }
  iree_hal_buffer_t* workspace = NULL;
  iree_status_t status = iree_ok_status();
  if (has_ws) {
    const iree_hal_pool_reservation_request_t req = {
        .allocation_size = split->transient.required_byte_length,
        .min_alignment = split->transient.minimum_alignment,
    };
    status = loom_runtime_execution_alloca(driver->execution, 1, &req,
                                           &workspace);
    if (iree_status_is_ok(status)) {
      bindings[split->transient.binding_index] = (iree_hal_buffer_binding_t){
          workspace, 0, split->transient.required_byte_length};
    }
  }
  const iree_hal_buffer_binding_table_t table = {total_bindings, bindings};
  memset(inflight, 0, sizeof(*inflight));
  uint64_t last_work = 0;

  for (iree_host_size_t s = 0;
       s < split->segment_count && iree_status_is_ok(status); ++s) {
    const loom_npu_split_segment_t* seg = &split->segments[s];
    if (seg->command_buffer) {
      status = loom_runtime_execution_execute(
          driver->execution, seg->command_buffer, table, &last_work);
    }
    if (!iree_status_is_ok(status)) break;

    const uint32_t layer = seg->layer;
    const bool is_qsa = (layer % 4u) == 3u;
    switch (seg->sync_point) {
      case LOOM_NPU_SYNC_NONE:
        break;
      case LOOM_NPU_SYNC_ATTN_IN_READY: {
        const loom_npu_op_t op =
            is_qsa ? LOOM_NPU_OP_QSA_Q_HI : LOOM_NPU_OP_GDN_Z;
        const bool need_sync =
            driver->force_split_gpu ||
            (driver->npu_ctx && driver->effective_widths[op] > 0 &&
             layer >= driver->begin_layer && layer < driver->end_layer);
        if (need_sync && last_work > 0) {
          const iree_time_t g0 = iree_time_now();
          status = loom_npu_wait_execution_work(driver, last_work);
          *io_gpu_wait_ns += (iree_time_now() - g0);
        }
        if (iree_status_is_ok(status)) {
          status = loom_npu_launch_bridge_op(
              driver, op, layer, token_count, driver->bridge_layout.off_attn_in,
              2048, driver->bridge_layout.off_attn_hi,
              driver->effective_widths[op], inflight, out_simulated_gpu_loss,
              out_fault_from_npu);
        }
        break;
      }
      case LOOM_NPU_SYNC_ATTN_HI_JOIN:
        status = loom_npu_join_inflight_op(driver, inflight, op_tokens,
                                           io_npu_wait_ns, out_fault_from_npu);
        break;
      case LOOM_NPU_SYNC_GATED_IN_READY: {
        const loom_npu_op_t op =
            is_qsa ? LOOM_NPU_OP_QSA_OUT_HI : LOOM_NPU_OP_GDN_OUT_HI;
        const bool need_sync =
            driver->force_split_gpu ||
            (driver->npu_ctx && driver->effective_widths[op] > 0 &&
             layer >= driver->begin_layer && layer < driver->end_layer);
        if (need_sync && last_work > 0) {
          const iree_time_t g0 = iree_time_now();
          status = loom_npu_wait_execution_work(driver, last_work);
          *io_gpu_wait_ns += (iree_time_now() - g0);
        }
        if (iree_status_is_ok(status)) {
          status = loom_npu_launch_bridge_op(
              driver, op, layer, token_count,
              driver->bridge_layout.off_gated_in, 4096,
              driver->bridge_layout.off_out_hi, driver->effective_widths[op],
              inflight, out_simulated_gpu_loss, out_fault_from_npu);
        }
        break;
      }
      case LOOM_NPU_SYNC_OUT_HI_JOIN:
        status = loom_npu_join_inflight_op(driver, inflight, op_tokens,
                                           io_npu_wait_ns, out_fault_from_npu);
        break;
      case LOOM_NPU_SYNC_FFN_IN_READY: {
        const loom_npu_op_t op = LOOM_NPU_OP_SHARED_FFN;
        const bool need_sync =
            driver->force_split_gpu ||
            (driver->npu_ctx && driver->effective_widths[op] > 0 &&
             layer >= driver->begin_layer && layer < driver->end_layer);
        if (need_sync && last_work > 0) {
          const iree_time_t g0 = iree_time_now();
          status = loom_npu_wait_execution_work(driver, last_work);
          *io_gpu_wait_ns += (iree_time_now() - g0);
        }
        if (iree_status_is_ok(status)) {
          status = loom_npu_launch_bridge_op(
              driver, op, layer, token_count, driver->bridge_layout.off_ffn_in,
              2048, driver->bridge_layout.off_shared_out, 2048, inflight,
              out_simulated_gpu_loss, out_fault_from_npu);
        }
        break;
      }
      case LOOM_NPU_SYNC_SHARED_OUT_JOIN:
        status = loom_npu_join_inflight_op(driver, inflight, op_tokens,
                                           io_npu_wait_ns, out_fault_from_npu);
        break;
    }
  }

  // On normal completion, join any trailing in-flight op. On error, leave
  // inflight->active and inflight->mapped intact so loom_npu_driver_run_job()
  // unmaps ONLY after proving the NPU worker has retired (or quarantines on
  // unretirable device loss).
  if (inflight->active && iree_status_is_ok(status)) {
    status = loom_npu_join_inflight_op(driver, inflight, op_tokens,
                                       io_npu_wait_ns, out_fault_from_npu);
  }

  if (workspace) {
    uint64_t dealloca_val = 0;
    iree_status_t ds = loom_runtime_execution_dealloca(driver->execution,
                                                       workspace, &dealloca_val);
    if (iree_status_is_ok(status)) status = ds;
    else iree_status_ignore(ds);
    iree_hal_buffer_release(workspace);
  }
  return status;
}

static iree_status_t loom_npu_execute_stock_stage(
    loom_npu_driver_t* driver, uint32_t stage_index,
    iree_hal_command_buffer_t* captured_cb, uint16_t binding_count,
    iree_hal_buffer_t* const* raw_buffers) {
  if (stage_index >= driver->stage_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "captured stage %u out of range", stage_index);
  }
  const loom_runtime_stage_t* stage = &driver->stage_bindings[stage_index];
  if (stage->binding_count != binding_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "captured stage %u binding count mismatch",
                            stage_index);
  }
  iree_hal_buffer_binding_t bindings[16];
  const bool has_ws = stage->transient.required_byte_length != 0;
  for (uint16_t i = 0; i < binding_count; ++i) {
    const uint16_t slot = i + (has_ws && i >= stage->transient.binding_index);
    bindings[slot] = (iree_hal_buffer_binding_t){
        raw_buffers[i], 0, iree_hal_buffer_byte_length(raw_buffers[i])};
  }
  iree_hal_buffer_t* workspace = NULL;
  iree_status_t status = iree_ok_status();
  if (has_ws) {
    const iree_hal_pool_reservation_request_t req = {
        .allocation_size = stage->transient.required_byte_length,
        .min_alignment = stage->transient.minimum_alignment,
    };
    status = loom_runtime_execution_alloca(driver->execution, 1, &req,
                                           &workspace);
    if (iree_status_is_ok(status)) {
      bindings[stage->transient.binding_index] = (iree_hal_buffer_binding_t){
          workspace, 0, stage->transient.required_byte_length};
    }
  }
  uint64_t work_val = 0;
  if (iree_status_is_ok(status)) {
    const iree_hal_buffer_binding_table_t table = {binding_count + has_ws,
                                                   bindings};
    if (stage->dispatch) {
      iree_hal_buffer_ref_t scratch[16];
      status = loom_runtime_dispatch_issue(stage->dispatch, driver->execution,
                                           table, scratch, &work_val);
    } else {
      status = loom_runtime_execution_execute(
          driver->execution,
          captured_cb ? captured_cb : stage->command_buffer, table, &work_val);
    }
  }
  if (workspace) {
    uint64_t dealloca_val = 0;
    status = iree_status_join(status, loom_runtime_execution_dealloca(
                                          driver->execution, workspace,
                                          &dealloca_val));
    iree_hal_buffer_release(workspace);
  }
  return status;
}

// Generic/CPU-fixture NPU exercise path: runs real loom_npu_submit/wait over
// [begin_layer, end_layer) on driver->npu_ctx (mock backend) with exact fault
// injection points so CPU tests exercise the complete async driver +
// xdna_offload + recoverable/unretirable abort state machine.
static iree_status_t loom_npu_execute_mock_layers(
    loom_npu_driver_t* driver, uint32_t token_count,
    uint64_t op_tokens[LOOM_NPU_OP_COUNT], bool* out_simulated_gpu_loss,
    bool* out_fault_from_npu) {
  if (!driver->npu_ctx || !loom_npu_is_healthy(driver->npu_ctx)) {
    return iree_ok_status();
  }
  // Wait for the device stage to complete (simulating GPU state/KV mutation
  // already committed before NPU join).
  IREE_RETURN_IF_ERROR(
      loom_npu_wait_execution_all(driver, iree_infinite_timeout()));

  uint32_t delay_ms = 0;
  pthread_mutex_lock(&driver->mutex);
  delay_ms = driver->fault.delay_ms;
  pthread_mutex_unlock(&driver->mutex);
  if (delay_ms > 0) {
    struct timespec ts = {
        .tv_sec = (time_t)(delay_ms / 1000u),
        .tv_nsec = (long)((delay_ms % 1000u) * 1000000ul),
    };
    nanosleep(&ts, NULL);
  }

  const uint32_t run_tokens = token_count > 256 ? 256 : token_count;
  for (uint32_t layer = driver->begin_layer; layer < driver->end_layer;
       ++layer) {
    const bool is_qsa = (layer % 4u) == 3u;
    const loom_npu_op_t ops[3] = {
        is_qsa ? LOOM_NPU_OP_QSA_Q_HI : LOOM_NPU_OP_GDN_Z,
        is_qsa ? LOOM_NPU_OP_QSA_OUT_HI : LOOM_NPU_OP_GDN_OUT_HI,
        LOOM_NPU_OP_SHARED_FFN,
    };
    for (int k = 0; k < 3; ++k) {
      const loom_npu_op_t op = ops[k];
      if (driver->effective_widths[op] == 0) continue;
      uint32_t wait_override_ms = 0;
      loom_npu_driver_fault_kind_t injected = LOOM_NPU_FAULT_KIND_NONE;
      if (loom_npu_should_inject_fault(driver, layer, op, &injected)) {
        IREE_RETURN_IF_ERROR(loom_npu_arm_xdna_fault(
            driver, layer, op, injected, &wait_override_ms,
            out_simulated_gpu_loss));
      }
      loom_npu_ticket_t ticket = 0;
      iree_status_t st = loom_npu_submit(driver->npu_ctx, op, layer, run_tokens,
                                         driver->mock_in_buf,
                                         driver->mock_out_buf, &ticket);
      if (!iree_status_is_ok(st)) {
        *out_fault_from_npu = true;
        return st;
      }
      const uint32_t timeout =
          wait_override_ms ? wait_override_ms : driver->watchdog_ms;
      st = loom_npu_wait(driver->npu_ctx, ticket, timeout);
      if (!iree_status_is_ok(st)) {
        *out_fault_from_npu = true;
        return st;
      }
      op_tokens[op] += token_count;
    }
  }
  return iree_ok_status();
}

static void loom_npu_driver_run_job(loom_npu_driver_t* driver,
                                    loom_npu_plan_t* job) {
  const iree_time_t epoch_t0 = iree_time_now();
  uint64_t op_tokens[LOOM_NPU_OP_COUNT] = {0};
  int64_t gpu_wait_ns = 0;
  int64_t npu_wait_ns = 0;
  bool simulated_gpu_loss = false;
  bool fault_from_npu = false;
  iree_status_t status = iree_ok_status();
  bool mock_ran = false;
  memset(&driver->inflight, 0, sizeof(driver->inflight));

  for (iree_host_size_t op_idx = 0;
       op_idx < job->op_count && iree_status_is_ok(status); ++op_idx) {
    loom_npu_plan_op_t* op = &job->ops[op_idx];
    switch (op->kind) {
      case LOOM_NPU_PLAN_OP_EXECUTE:
        if (driver->has_split_stages && driver->prefix_stage.valid &&
            op->u.execute.stage_index ==
                driver->prefix_stage.target_stage_index) {
          status = loom_npu_execute_split_stage(
              driver, &driver->prefix_stage, job->token_count,
              op->u.execute.binding_count, op->u.execute.buffers, op_tokens,
              &gpu_wait_ns, &npu_wait_ns, &driver->inflight,
              &simulated_gpu_loss, &fault_from_npu);
        } else if (driver->has_split_stages && driver->suffix_stage.valid &&
                   op->u.execute.stage_index ==
                       driver->suffix_stage.target_stage_index) {
          status = loom_npu_execute_split_stage(
              driver, &driver->suffix_stage, job->token_count,
              op->u.execute.binding_count, op->u.execute.buffers, op_tokens,
              &gpu_wait_ns, &npu_wait_ns, &driver->inflight,
              &simulated_gpu_loss, &fault_from_npu);
        } else {
          status = loom_npu_execute_stock_stage(
              driver, op->u.execute.stage_index, op->u.execute.command_buffer,
              op->u.execute.binding_count, op->u.execute.buffers);
          if (iree_status_is_ok(status) && !driver->has_split_stages &&
              !mock_ran) {
            mock_ran = true;
            status = loom_npu_execute_mock_layers(
                driver, job->token_count, op_tokens, &simulated_gpu_loss,
                &fault_from_npu);
          }
        }
        break;
      case LOOM_NPU_PLAN_OP_JOIN:
        if (op->u.join.fence) {
          status = loom_runtime_execution_barrier(
              driver->execution,
              iree_hal_fence_semaphore_list(op->u.join.fence));
        }
        break;
      case LOOM_NPU_PLAN_OP_FEEDBACK: {
        const iree_hal_transfer_region_t region = {
            .row_length = op->u.feedback.length,
            .row_count = 1,
            .slice_count = 1,
        };
        const iree_hal_transfer_operation_t xfer = {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
            .download = {.source_buffer = op->u.feedback.source,
                         .source_offset = op->u.feedback.offset,
                         .target = op->u.feedback.destination.data,
                         .region = &region},
        };
        uint64_t fb_val = 0;
        status = loom_runtime_execution_feedback(driver->execution, 1, &xfer,
                                                 &fb_val);
        break;
      }
    }
  }

  if (iree_status_is_ok(status)) {
    // Wait for all GPU work + feedback download to finish before signaling OK.
    status = loom_npu_wait_execution_all(driver, iree_infinite_timeout());
  }

  if (iree_status_is_ok(status)) {
    const double total_ms = (double)(iree_time_now() - epoch_t0) / 1e6;
    if (driver->trace_timing) {
      fprintf(stderr,
              "{\"event\":\"npu_prefill_epoch\",\"tokens\":%u,"
              "\"total_ms\":%.3f,\"gpu_fence_wait_ms\":%.3f,"
              "\"npu_wait_ms\":%.3f,\"gdn_z_tok\":%llu,\"gdn_out_tok\":%llu,"
              "\"qsa_q_tok\":%llu,\"qsa_out_tok\":%llu,\"shared_tok\":%llu}\n",
              job->token_count, total_ms, (double)gpu_wait_ns / 1e6,
              (double)npu_wait_ns / 1e6,
              (unsigned long long)op_tokens[LOOM_NPU_OP_GDN_Z],
              (unsigned long long)op_tokens[LOOM_NPU_OP_GDN_OUT_HI],
              (unsigned long long)op_tokens[LOOM_NPU_OP_QSA_Q_HI],
              (unsigned long long)op_tokens[LOOM_NPU_OP_QSA_OUT_HI],
              (unsigned long long)op_tokens[LOOM_NPU_OP_SHARED_FFN]);
      fflush(stderr);
    }
    const uint64_t seq = job->sequence;
    loom_npu_plan_clear(job);
    pthread_mutex_lock(&driver->mutex);
    driver->last_outcome = LOOM_NPU_OUTCOME_OK;
    iree_status_ignore(driver->last_status);
    driver->last_status = iree_ok_status();
    for (int i = 0; i < LOOM_NPU_OP_COUNT; ++i) {
      driver->last_op_tokens[i] += op_tokens[i];
    }
    pthread_mutex_unlock(&driver->mutex);
    iree_status_t sig =
        iree_hal_semaphore_signal(driver->semaphore, seq, NULL);
    iree_status_ignore(sig);
    return;
  }

  // Fault path: prove BOTH GPU queue + ALL external join fences (including any
  // join op that itself failed submission) AND any active NPU work have retired
  // before classifying recoverable vs fatal unretirable.
  iree_status_t gpu_drain =
      loom_npu_wait_execution_all(driver, iree_make_timeout_ms(5000));
  for (iree_host_size_t k = 0; k < job->op_count; ++k) {
    if (job->ops[k].kind == LOOM_NPU_PLAN_OP_JOIN &&
        job->ops[k].u.join.fence) {
      iree_status_t fw = iree_hal_fence_wait(job->ops[k].u.join.fence,
                                             iree_make_timeout_ms(5000),
                                             IREE_ASYNC_WAIT_FLAG_NONE);
      gpu_drain = iree_status_join(gpu_drain, fw);
    }
  }
  bool npu_retired = true;
  if (fault_from_npu) {
    // NPU-sourced fault (XRT error or watchdog timeout): drain and poison NPU
    // FIRST, and unmap any deferred inflight bridge mapping ONLY if
    // drain_and_poison() proved the worker has stopped accessing host memory.
    npu_retired =
        driver->npu_ctx ? loom_npu_drain_and_poison(driver->npu_ctx) : true;
    if (npu_retired) {
      loom_npu_inflight_unmap(&driver->inflight);
      driver->inflight.active = false;
    }
  } else if (driver->inflight.active || driver->inflight.mapped) {
    // Non-NPU (GPU) fault while an NPU op was overlapped in flight: wait
    // cleanly for the in-flight op without poisoning a healthy NPU; only call
    // drain_and_poison() if that wait itself times out.
    if (driver->inflight.active && driver->npu_ctx) {
      iree_status_t nw = loom_npu_wait(driver->npu_ctx, driver->inflight.ticket,
                                       driver->watchdog_ms);
      driver->inflight.active = false;
      if (iree_status_code(nw) == IREE_STATUS_DEADLINE_EXCEEDED) {
        iree_status_ignore(nw);
        npu_retired = loom_npu_drain_and_poison(driver->npu_ctx);
        if (npu_retired) {
          loom_npu_inflight_unmap(&driver->inflight);
        }
      } else {
        iree_status_ignore(nw);
        loom_npu_inflight_unmap(&driver->inflight);
      }
    } else {
      loom_npu_inflight_unmap(&driver->inflight);
      driver->inflight.active = false;
    }
  }
  if (!npu_retired) {
    // Unretirable stuck NPU worker/DMA: quarantine active inflight mappings,
    // bridge_buffer, bridge_pool, and mock_{in,out}_buf so retirement and
    // destruction never unmap or free memory a detached worker may access.
    pthread_mutex_lock(&driver->mutex);
    driver->quarantined = true;
    pthread_mutex_unlock(&driver->mutex);
  }
  // Only genuine NPU faults where BOTH GPU and NPU retired cleanly may use the
  // request-scoped recoverable abort path; non-NPU GPU errors remain fatal.
  const bool recoverable = fault_from_npu && iree_status_is_ok(gpu_drain) &&
                           !simulated_gpu_loss && npu_retired;
  const uint64_t seq = job->sequence;
  loom_npu_plan_clear(job);

  if (recoverable) {
    pthread_mutex_lock(&driver->mutex);
    driver->last_outcome = LOOM_NPU_OUTCOME_RECOVERABLE_FAULT;
    iree_status_ignore(driver->last_status);
    driver->last_status = status;
    pthread_mutex_unlock(&driver->mutex);
    // Signal completion frontier OK so service.c wakes cleanly without setting
    // service->stopping = true, then calls loom_serve_text_model_abort_epoch().
    iree_status_t sig = iree_hal_semaphore_signal(driver->semaphore, seq, NULL);
    iree_status_ignore(sig);
  } else {
    iree_status_t fatal = iree_status_join(status, gpu_drain);
    if (iree_status_is_ok(fatal)) {
      fatal = iree_make_status(IREE_STATUS_ABORTED,
                               "unretirable NPU/GPU device loss");
    }
    pthread_mutex_lock(&driver->mutex);
    driver->last_outcome = LOOM_NPU_OUTCOME_FATAL_UNRETIRABLE;
    iree_status_ignore(driver->last_status);
    driver->last_status = iree_status_clone(fatal);
    pthread_mutex_unlock(&driver->mutex);
    // Fail completion frontier so service.c enters standard fatal shutdown
    // WITHOUT releasing the residency pin or reusing row buffers.
    iree_hal_semaphore_fail(driver->semaphore, fatal);
  }
}

static void* loom_npu_driver_thread_main(void* arg) {
  loom_npu_driver_t* driver = (loom_npu_driver_t*)arg;
  for (;;) {
    pthread_mutex_lock(&driver->mutex);
    while (!driver->has_job && !driver->shutdown) {
      pthread_cond_wait(&driver->cond, &driver->mutex);
    }
    if (driver->shutdown && !driver->has_job) {
      pthread_mutex_unlock(&driver->mutex);
      break;
    }
    loom_npu_plan_t job = driver->active_job;
    memset(&driver->active_job, 0, sizeof(driver->active_job));
    driver->has_job = false;
    driver->busy = true;
    pthread_mutex_unlock(&driver->mutex);

    loom_npu_driver_run_job(driver, &job);

    // Release split CBs (and unquarantined bridge_buffer) BEFORE clearing
    // busy/retiring_resources so is_retired() / await_retirement() never
    // return while fixed_buffers[0] or bridge_buffer is still held. Keep
    // driver->mutex held continuously across clearing driver->busy = false
    // when nothing needs retiring so loom_npu_driver_retire() can never race
    // between an unlock and busy = false.
    pthread_mutex_lock(&driver->mutex);
    while (driver->retiring && !driver->has_job &&
           (driver->prefix_stage.valid || driver->suffix_stage.valid ||
            (!driver->quarantined && driver->bridge_buffer != NULL))) {
      iree_hal_buffer_t* retire_bridge = NULL;
      if (!driver->quarantined) {
        retire_bridge = driver->bridge_buffer;
        driver->bridge_buffer = NULL;
      }
      loom_npu_split_stage_t retire_prefix = driver->prefix_stage;
      memset(&driver->prefix_stage, 0, sizeof(driver->prefix_stage));
      loom_npu_split_stage_t retire_suffix = driver->suffix_stage;
      memset(&driver->suffix_stage, 0, sizeof(driver->suffix_stage));
      driver->has_split_stages = false;
      driver->retiring_resources = true;
      pthread_mutex_unlock(&driver->mutex);

      loom_npu_split_stage_free(&retire_prefix, driver->host_allocator);
      loom_npu_split_stage_free(&retire_suffix, driver->host_allocator);
      iree_hal_buffer_release(retire_bridge);

      pthread_mutex_lock(&driver->mutex);
      driver->retiring_resources = false;
    }
    driver->busy = false;
    // Invoke wake under driver->mutex (matching loom_runtime_retirement_release
    // in retirement.c:26-29) before broadcasting cond, so detaching via
    // retire(NULL) or await_retirement() joins any in-flight wake callback
    // before wake_data can be torn down.
    if (driver->retire_wake && !driver->has_job) {
      driver->retire_wake(driver->retire_user_data);
    }
    pthread_cond_broadcast(&driver->cond);
    pthread_mutex_unlock(&driver->mutex);
  }
  return NULL;
}

// Plan-capture interceptor callbacks (run synchronously on serialized owner
// thread during model->control.epoch_step).
static iree_status_t loom_npu_capture_on_execute(
    void* user_data, uint32_t stage_index, uint16_t binding_count,
    iree_hal_buffer_t* const* buffers, bool* out_captured,
    uint64_t* out_value) {
  loom_npu_driver_t* driver = (loom_npu_driver_t*)user_data;
  loom_npu_plan_t* plan = &driver->capture_plan;
  // On Qwen4 PLE models (has_split_stages == true), let flash_next_ple_requests
  // execute immediately so read_indirect can start on the HAL file queue; begin
  // capturing at wide_prefix (or wide_target if no prefix).
  if (!plan->capturing) {
    if (!driver->has_split_stages ||
        (driver->prefix_stage.valid &&
         stage_index == driver->prefix_stage.target_stage_index) ||
        (driver->suffix_stage.valid &&
         stage_index == driver->suffix_stage.target_stage_index)) {
      plan->capturing = true;
    } else {
      *out_captured = false;
      return iree_ok_status();
    }
  }
  if (plan->op_count >= LOOM_NPU_PLAN_MAX_OPS ||
      binding_count > LOOM_NPU_PLAN_MAX_BINDINGS) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "NPU driver captured plan overflow");
  }
  loom_npu_plan_op_t* op = &plan->ops[plan->op_count++];
  op->kind = LOOM_NPU_PLAN_OP_EXECUTE;
  op->u.execute.stage_index = stage_index;
  op->u.execute.binding_count = binding_count;
  op->u.execute.command_buffer = NULL;
  if (stage_index < driver->stage_count &&
      driver->stage_bindings[stage_index].command_buffer) {
    op->u.execute.command_buffer =
        driver->stage_bindings[stage_index].command_buffer;
    iree_hal_command_buffer_retain(op->u.execute.command_buffer);
  }
  for (uint16_t i = 0; i < binding_count; ++i) {
    op->u.execute.buffers[i] = buffers[i];
    iree_hal_buffer_retain(buffers[i]);
  }
  *out_captured = true;
  *out_value = loom_runtime_execution_frontier(driver->execution).values[0];
  return iree_ok_status();
}

static iree_status_t loom_npu_capture_on_join(void* user_data,
                                              iree_hal_fence_t* fence,
                                              bool* out_captured) {
  loom_npu_driver_t* driver = (loom_npu_driver_t*)user_data;
  loom_npu_plan_t* plan = &driver->capture_plan;
  if (!plan->capturing) {
    *out_captured = false;
    return iree_ok_status();
  }
  if (plan->op_count >= LOOM_NPU_PLAN_MAX_OPS) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "NPU driver captured plan overflow on join");
  }
  loom_npu_plan_op_t* op = &plan->ops[plan->op_count++];
  op->kind = LOOM_NPU_PLAN_OP_JOIN;
  op->u.join.fence = fence;
  if (fence) iree_hal_fence_retain(fence);
  *out_captured = true;
  return iree_ok_status();
}

static iree_status_t loom_npu_capture_on_feedback(
    void* user_data, uint32_t slot, iree_hal_buffer_t* source, uint64_t offset,
    uint64_t length, iree_byte_span_t destination, bool* out_captured,
    uint64_t* out_value) {
  loom_npu_driver_t* driver = (loom_npu_driver_t*)user_data;
  loom_npu_plan_t* plan = &driver->capture_plan;
  if (!plan->capturing) {
    *out_captured = false;
    return iree_ok_status();
  }
  if (plan->op_count >= LOOM_NPU_PLAN_MAX_OPS) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "NPU driver captured plan overflow on feedback");
  }
  loom_npu_plan_op_t* op = &plan->ops[plan->op_count++];
  op->kind = LOOM_NPU_PLAN_OP_FEEDBACK;
  op->u.feedback.slot = slot;
  op->u.feedback.source = source;
  iree_hal_buffer_retain(source);
  op->u.feedback.offset = offset;
  op->u.feedback.length = length;
  op->u.feedback.destination = destination;
  *out_captured = true;
  *out_value = loom_runtime_execution_frontier(driver->execution).values[1];
  return iree_ok_status();
}

iree_status_t loom_npu_driver_create(
    const loom_npu_driver_create_params_t* params,
    loom_npu_driver_t** out_driver) {
  *out_driver = NULL;
  const loom_npu_mode_t cfg_mode = loom_npu_parse_mode_env();
  const uint32_t cfg_min_tokens = loom_npu_parse_min_tokens_env();
  const bool force_split = loom_npu_env_bool("LOOM_NPU_FORCE_SPLIT_GPU", false);
  if (cfg_mode == LOOM_NPU_MODE_OFF && !force_split) {
    return iree_ok_status();
  }

  loom_npu_driver_t* driver = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      params->host_allocator, sizeof(*driver), (void**)&driver));
  memset(driver, 0, sizeof(*driver));
  driver->host_allocator = params->host_allocator;
  driver->device = params->device;
  driver->group = params->group;
  driver->dispatch = params->dispatch;
  driver->execution = params->execution;
  driver->stage_count = params->stage_count;
  driver->stage_bindings = params->stage_bindings;
  driver->mode = cfg_mode;
  driver->min_tokens = cfg_min_tokens;
  driver->force_split_gpu = force_split;
  driver->trace_timing = loom_npu_env_bool("LOOM_NPU_TRACE_TIMING", false);
  driver->watchdog_ms = loom_npu_env_u32("LOOM_NPU_TIMEOUT_MS", 5000);
  driver->last_status = iree_ok_status();
  driver->fault.target_layer = -1;
  driver->fault.target_op = -1;
  pthread_mutex_init(&driver->mutex, NULL);
  pthread_cond_init(&driver->cond, NULL);

  loom_npu_parse_fault_env(driver);

  // Create driver completion semaphore.
  iree_status_t status = iree_hal_semaphore_create(
      driver->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &driver->semaphore);

  // Initialize layer range even when LOOM_NPU_FORCE_SPLIT_GPU=1 & mode=OFF.
  driver->begin_layer = loom_npu_env_u32("LOOM_NPU_BEGIN_LAYER", 0);
  driver->end_layer = loom_npu_env_u32("LOOM_NPU_END_LAYER", 40);

  // Initialize XDNA2 offload runtime (if mode != OFF).
  if (iree_status_is_ok(status) && cfg_mode != LOOM_NPU_MODE_OFF) {
    char manifest_path[4096];
    const bool have_manifest = loom_npu_resolve_manifest_path(
        params->model_directory, manifest_path, sizeof(manifest_path));
    if (!have_manifest) {
      if (cfg_mode == LOOM_NPU_MODE_REQUIRED) {
        status = iree_make_status(
            IREE_STATUS_NOT_FOUND,
            "LOOM_NPU_OFFLOAD=required but no npu-prefill-manifest.json found "
            "(set LOOM_NPU_MANIFEST or place under <model_dir>/parameter/)");
      }
    } else {
      const uint32_t manifest_layers =
          loom_npu_read_manifest_num_layers(manifest_path, 40);
      driver->begin_layer = loom_npu_env_u32("LOOM_NPU_BEGIN_LAYER", 0);
      driver->end_layer =
          loom_npu_env_u32("LOOM_NPU_END_LAYER", manifest_layers);
      if (driver->end_layer > manifest_layers) {
        driver->end_layer = manifest_layers;
      }
      uint32_t max_tile = (uint32_t)params->token_capacity;
      max_tile = ((max_tile + 255u) / 256u) * 256u;
      if (max_tile < 256u) max_tile = 256u;
      if (max_tile > 4096u) max_tile = 4096u;

      status = loom_npu_init(manifest_path, driver->begin_layer,
                             driver->end_layer, max_tile, cfg_mode,
                             &driver->npu_ctx);
      if (iree_status_is_ok(status) && driver->npu_ctx) {
        for (int op = 0; op < LOOM_NPU_OP_COUNT; ++op) {
          driver->effective_widths[op] =
              loom_npu_op_width(driver->npu_ctx, (loom_npu_op_t)op);
        }
        loom_npu_apply_op_env_filters(driver->effective_widths);
      }
    }
  }

  // Locate Qwen4 wide_prefix & wide_target stages and compile split IR if
  // present in the model's source catalog.
  if (iree_status_is_ok(status) && params->jit && params->preparation &&
      (driver->npu_ctx != NULL || driver->force_split_gpu)) {
    uint32_t wide_prefix_idx = UINT32_MAX;
    uint32_t wide_target_idx = UINT32_MAX;
    iree_string_view_t wide_target_split_root = iree_string_view_empty();
    for (iree_host_size_t i = 0; i < params->stage_count; ++i) {
      const loom_runtime_preparation_stage_t* decl =
          loom_runtime_preparation_stage(params->preparation, i);
      if (!decl || decl->kind != LOOM_RUNTIME_PREPARATION_STAGE_COMMAND) {
        continue;
      }
      if (!loom_npu_stage_has_config_i64(decl, IREE_SV("flash_next.wide_stage"),
                                         "1")) {
        continue;
      }
      if (iree_string_view_equal(decl->root, IREE_SV("flash_next_ple_prefix"))) {
        wide_prefix_idx = (uint32_t)i;
      } else if (iree_string_view_equal(
                     decl->root, IREE_SV("flash_next_verify_known_suffix"))) {
        wide_target_idx = (uint32_t)i;
        wide_target_split_root = IREE_SV("flash_next_npu_prefill_suffix");
      } else if (iree_string_view_equal(decl->root,
                                        IREE_SV("flash_next_ple_suffix"))) {
        wide_target_idx = (uint32_t)i;
        wide_target_split_root = IREE_SV("flash_next_npu_prefill_ple_suffix");
      }
    }

    if (wide_prefix_idx != UINT32_MAX && wide_target_idx != UINT32_MAX) {
      const loom_runtime_preparation_stage_t* pdecl =
          loom_runtime_preparation_stage(params->preparation, wide_prefix_idx);
      const loom_runtime_preparation_stage_t* tdecl =
          loom_runtime_preparation_stage(params->preparation, wide_target_idx);
      const uint64_t wide_tokens = loom_npu_stage_get_config_u64(
          tdecl, IREE_SV("flash_next.token_count"), params->token_capacity);

      iree_status_t split_status = loom_npu_compile_and_slice_stage(
          driver, params->jit, params->command_mode,
          IREE_SV("flash_next_npu_prefill_prefix"), wide_prefix_idx, pdecl,
          &params->stages[wide_prefix_idx], &driver->prefix_stage);
      if (iree_status_is_ok(split_status)) {
        split_status = loom_npu_compile_and_slice_stage(
            driver, params->jit, params->command_mode, wide_target_split_root,
            wide_target_idx, tdecl, &params->stages[wide_target_idx],
            &driver->suffix_stage);
      }
      if (iree_status_is_ok(split_status)) {
        split_status = loom_npu_allocate_bridge_buffer(driver, wide_tokens);
      }
      if (iree_status_is_ok(split_status)) {
        driver->has_split_stages = true;
      } else {
        loom_npu_split_stage_free(&driver->prefix_stage,
                                  driver->host_allocator);
        loom_npu_split_stage_free(&driver->suffix_stage,
                                  driver->host_allocator);
        if (cfg_mode == LOOM_NPU_MODE_REQUIRED || driver->force_split_gpu) {
          status = split_status;
        } else {
          // Under auto mode without split IR patch, poison/release NPU ctx so
          // auto falls back cleanly to stock GPU!
          fprintf(stderr,
                  "[loom-npu] split IR unavailable under auto mode; falling "
                  "back to monolithic GPU: ");
          iree_status_fprint(stderr, split_status);
          fprintf(stderr, "\n");
          iree_status_free(split_status);
          if (driver->npu_ctx) {
            loom_npu_shutdown(driver->npu_ctx);
            driver->npu_ctx = NULL;
          }
        }
      }
    } else if (driver->npu_ctx) {
      // Non-Qwen4 / CPU fixture model with mock NPU context: allocate aligned
      // scratch buffers for mock op calls.
      driver->mock_in_elems = 256u * 4096u;
      driver->mock_out_elems = 256u * 8192u;
      if (posix_memalign((void**)&driver->mock_in_buf, 256,
                         driver->mock_in_elems * sizeof(uint16_t)) != 0 ||
          posix_memalign((void**)&driver->mock_out_buf, 256,
                         driver->mock_out_elems * sizeof(uint16_t)) != 0) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "failed to allocate mock NPU scratch");
      } else {
        memset(driver->mock_in_buf, 0,
               driver->mock_in_elems * sizeof(uint16_t));
        memset(driver->mock_out_buf, 0,
               driver->mock_out_elems * sizeof(uint16_t));
      }
    }
  }

  // Always allocate small aligned mock scratch when npu_ctx is present so
  // unretirable fault injection tests work cleanly even on split stages.
  if (iree_status_is_ok(status) && driver->npu_ctx && !driver->mock_in_buf) {
    driver->mock_in_elems = 2048u;
    driver->mock_out_elems = 2048u;
    if (posix_memalign((void**)&driver->mock_in_buf, 256,
                       driver->mock_in_elems * sizeof(uint16_t)) == 0 &&
        posix_memalign((void**)&driver->mock_out_buf, 256,
                       driver->mock_out_elems * sizeof(uint16_t)) == 0) {
      memset(driver->mock_in_buf, 0, driver->mock_in_elems * sizeof(uint16_t));
      memset(driver->mock_out_buf, 0,
             driver->mock_out_elems * sizeof(uint16_t));
    }
  }

  // Spawn dedicated async driver worker thread.
  if (iree_status_is_ok(status)) {
    if (pthread_create(&driver->thread, NULL, loom_npu_driver_thread_main,
                       driver) != 0) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "failed to spawn async NPU driver thread");
    } else {
      driver->thread_started = true;
    }
  }

  if (iree_status_is_ok(status)) {
    *out_driver = driver;
  } else {
    loom_npu_driver_destroy(driver);
  }
  return status;
}

void loom_npu_driver_retire(loom_npu_driver_t* driver,
                            void (*wake)(void* user_data), void* user_data) {
  if (!driver) return;
  pthread_mutex_lock(&driver->mutex);
  driver->retiring = true;
  driver->retire_wake = wake;
  driver->retire_user_data = user_data;
  iree_hal_buffer_t* retire_bridge = NULL;
  loom_npu_split_stage_t retire_prefix = {0};
  loom_npu_split_stage_t retire_suffix = {0};
  const bool do_retire =
      !driver->busy && !driver->has_job && !driver->retiring_resources;
  if (do_retire) {
    driver->retiring_resources = true;
    if (!driver->quarantined) {
      retire_bridge = driver->bridge_buffer;
      driver->bridge_buffer = NULL;
    }
    retire_prefix = driver->prefix_stage;
    memset(&driver->prefix_stage, 0, sizeof(driver->prefix_stage));
    retire_suffix = driver->suffix_stage;
    memset(&driver->suffix_stage, 0, sizeof(driver->suffix_stage));
    driver->has_split_stages = false;
  }
  pthread_mutex_unlock(&driver->mutex);
  if (do_retire) {
    loom_npu_split_stage_free(&retire_prefix, driver->host_allocator);
    loom_npu_split_stage_free(&retire_suffix, driver->host_allocator);
    iree_hal_buffer_release(retire_bridge);
    pthread_mutex_lock(&driver->mutex);
    driver->retiring_resources = false;
    pthread_cond_broadcast(&driver->cond);
    pthread_mutex_unlock(&driver->mutex);
  }
}

void loom_npu_driver_await_retirement(loom_npu_driver_t* driver) {
  if (!driver) return;
  pthread_mutex_lock(&driver->mutex);
  driver->retiring = true;
  driver->retire_wake = NULL;
  driver->retire_user_data = NULL;
  while (driver->busy || driver->has_job || driver->retiring_resources) {
    pthread_cond_wait(&driver->cond, &driver->mutex);
  }
  iree_hal_buffer_t* retire_bridge = NULL;
  if (!driver->quarantined) {
    retire_bridge = driver->bridge_buffer;
    driver->bridge_buffer = NULL;
  }
  loom_npu_split_stage_t retire_prefix = driver->prefix_stage;
  memset(&driver->prefix_stage, 0, sizeof(driver->prefix_stage));
  loom_npu_split_stage_t retire_suffix = driver->suffix_stage;
  memset(&driver->suffix_stage, 0, sizeof(driver->suffix_stage));
  driver->has_split_stages = false;
  driver->retiring_resources = true;
  pthread_mutex_unlock(&driver->mutex);
  loom_npu_split_stage_free(&retire_prefix, driver->host_allocator);
  loom_npu_split_stage_free(&retire_suffix, driver->host_allocator);
  iree_hal_buffer_release(retire_bridge);
  pthread_mutex_lock(&driver->mutex);
  driver->retiring_resources = false;
  pthread_cond_broadcast(&driver->cond);
  pthread_mutex_unlock(&driver->mutex);
}

bool loom_npu_driver_is_retired(loom_npu_driver_t* driver) {
  if (!driver) return true;
  pthread_mutex_lock(&driver->mutex);
  const bool retired = !driver->busy && !driver->has_job &&
                       !driver->retiring_resources &&
                       (driver->quarantined || driver->bridge_buffer == NULL) &&
                       !driver->prefix_stage.valid &&
                       !driver->suffix_stage.valid;
  pthread_mutex_unlock(&driver->mutex);
  return retired;
}

void loom_npu_driver_destroy(loom_npu_driver_t* driver) {
  if (!driver) return;
  if (driver->thread_started) {
    pthread_mutex_lock(&driver->mutex);
    driver->shutdown = true;
    driver->retire_wake = NULL;
    driver->retire_user_data = NULL;
    pthread_cond_broadcast(&driver->cond);
    pthread_mutex_unlock(&driver->mutex);
    pthread_join(driver->thread, NULL);
    driver->thread_started = false;
  }
  loom_npu_plan_clear(&driver->capture_plan);
  loom_npu_plan_clear(&driver->active_job);
  loom_npu_split_stage_free(&driver->prefix_stage, driver->host_allocator);
  loom_npu_split_stage_free(&driver->suffix_stage, driver->host_allocator);
  iree_hal_semaphore_release(driver->semaphore);
  if (driver->npu_ctx) {
    loom_npu_shutdown(driver->npu_ctx);
    driver->npu_ctx = NULL;
  }
  if (!driver->quarantined) {
    loom_npu_inflight_unmap(&driver->inflight);
    iree_hal_buffer_release(driver->bridge_buffer);
    iree_hal_pool_release(driver->bridge_pool);
    free(driver->mock_in_buf);
    free(driver->mock_out_buf);
  }
  iree_status_ignore(driver->last_status);
  pthread_cond_destroy(&driver->cond);
  pthread_mutex_destroy(&driver->mutex);
  iree_allocator_free(driver->host_allocator, driver);
}

uint64_t loom_npu_driver_workspace_bytes(const loom_npu_driver_t* driver) {
  if (!driver || !driver->has_split_stages) return 0;
  uint64_t peak = 0;
  if (driver->prefix_stage.valid &&
      driver->prefix_stage.transient.required_byte_length > peak) {
    peak = driver->prefix_stage.transient.required_byte_length;
  }
  if (driver->suffix_stage.valid &&
      driver->suffix_stage.transient.required_byte_length > peak) {
    peak = driver->suffix_stage.transient.required_byte_length;
  }
  return peak;
}

loom_npu_mode_t loom_npu_driver_mode(const loom_npu_driver_t* driver) {
  return driver ? driver->mode : LOOM_NPU_MODE_OFF;
}

uint32_t loom_npu_driver_min_tokens(const loom_npu_driver_t* driver) {
  return driver ? driver->min_tokens : LOOM_NPU_DEFAULT_MIN_TOKENS;
}

bool loom_npu_driver_is_healthy(const loom_npu_driver_t* driver) {
  if (!driver || !driver->npu_ctx) return false;
  return loom_npu_is_healthy(driver->npu_ctx);
}

bool loom_npu_driver_is_quarantined(const loom_npu_driver_t* driver) {
  if (!driver) return false;
  pthread_mutex_lock((pthread_mutex_t*)&driver->mutex);
  const bool q = driver->quarantined;
  pthread_mutex_unlock((pthread_mutex_t*)&driver->mutex);
  return q;
}

bool loom_npu_driver_force_split_gpu(const loom_npu_driver_t* driver) {
  return driver && driver->force_split_gpu;
}

bool loom_npu_driver_can_offload(const loom_npu_driver_t* driver) {
  if (!driver) return false;
  // When an NPU context is active, require live NPU health so post-fault
  // auto-mode requests always fall back cleanly to the monolithic GPU stage
  // even when LOOM_NPU_FORCE_SPLIT_GPU=1 is also set.
  if (driver->npu_ctx) {
    return driver->mode != LOOM_NPU_MODE_OFF &&
           loom_npu_driver_is_healthy(driver);
  }
  // Pure GPU split-CB benchmarking (Gate 2B Step 3): only allow force_split_gpu
  // when NPU offload is OFF (all compiled split widths are 0).
  return driver->mode == LOOM_NPU_MODE_OFF && driver->force_split_gpu &&
         driver->has_split_stages;
}

bool loom_npu_driver_epoch_active(const loom_npu_driver_t* driver) {
  if (!driver) return false;
  pthread_mutex_lock((pthread_mutex_t*)&driver->mutex);
  const bool active =
      driver->busy || driver->has_job ||
      driver->last_outcome != LOOM_NPU_OUTCOME_NONE;
  pthread_mutex_unlock((pthread_mutex_t*)&driver->mutex);
  return active;
}

loom_npu_epoch_outcome_t loom_npu_driver_epoch_outcome(
    const loom_npu_driver_t* driver) {
  if (!driver) return LOOM_NPU_OUTCOME_NONE;
  pthread_mutex_lock((pthread_mutex_t*)&driver->mutex);
  const loom_npu_epoch_outcome_t outcome = driver->last_outcome;
  pthread_mutex_unlock((pthread_mutex_t*)&driver->mutex);
  return outcome;
}

void loom_npu_driver_take_op_tokens(loom_npu_driver_t* driver,
                                    uint64_t out_op_tokens[LOOM_NPU_OP_COUNT]) {
  memset(out_op_tokens, 0, sizeof(uint64_t) * LOOM_NPU_OP_COUNT);
  if (!driver) return;
  pthread_mutex_lock(&driver->mutex);
  for (int i = 0; i < LOOM_NPU_OP_COUNT; ++i) {
    out_op_tokens[i] = driver->last_op_tokens[i];
    driver->last_op_tokens[i] = 0;
  }
  pthread_mutex_unlock(&driver->mutex);
}

iree_status_t loom_npu_driver_consume_outcome(
    loom_npu_driver_t* driver, loom_npu_epoch_outcome_t* out_outcome) {
  if (out_outcome) *out_outcome = LOOM_NPU_OUTCOME_NONE;
  if (!driver) return iree_ok_status();
  pthread_mutex_lock(&driver->mutex);
  if (out_outcome) *out_outcome = driver->last_outcome;
  iree_status_t status = driver->last_status;
  driver->last_status = iree_ok_status();
  if (driver->last_outcome != LOOM_NPU_OUTCOME_FATAL_UNRETIRABLE) {
    driver->last_outcome = LOOM_NPU_OUTCOME_NONE;
  }
  pthread_mutex_unlock(&driver->mutex);
  return status;
}

void loom_npu_driver_begin_capture(
    loom_npu_driver_t* driver, uint32_t token_count,
    loom_runtime_module_interceptor_t* out_interceptor) {
  loom_npu_plan_clear(&driver->capture_plan);
  driver->capture_plan.token_count = token_count;
  driver->capture_plan.capturing = false;
  *out_interceptor = (loom_runtime_module_interceptor_t){
      .user_data = driver,
      .on_execute = loom_npu_capture_on_execute,
      .on_join = loom_npu_capture_on_join,
      .on_feedback = loom_npu_capture_on_feedback,
  };
}

void loom_npu_driver_cancel_capture(loom_npu_driver_t* driver) {
  if (!driver) return;
  loom_npu_plan_clear(&driver->capture_plan);
}

iree_status_t loom_npu_driver_submit_captured(
    loom_npu_driver_t* driver, loom_runtime_execution_frontier_t* out_frontier) {
  if (!driver || driver->capture_plan.op_count == 0) {
    // Nothing was intercepted; return execution frontier directly.
    *out_frontier = loom_runtime_execution_frontier(driver->execution);
    return iree_ok_status();
  }
  pthread_mutex_lock(&driver->mutex);
  if (driver->has_job || driver->busy) {
    pthread_mutex_unlock(&driver->mutex);
    loom_npu_plan_clear(&driver->capture_plan);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "NPU driver already has an in-flight epoch");
  }
  const uint64_t seq = ++driver->next_seq;
  driver->capture_plan.sequence = seq;
  driver->active_job = driver->capture_plan;
  memset(&driver->capture_plan, 0, sizeof(driver->capture_plan));
  driver->last_outcome = LOOM_NPU_OUTCOME_NONE;
  iree_status_ignore(driver->last_status);
  driver->last_status = iree_ok_status();
  driver->has_job = true;
  pthread_cond_signal(&driver->cond);
  pthread_mutex_unlock(&driver->mutex);

  *out_frontier = (loom_runtime_execution_frontier_t){
      .semaphores = {driver->semaphore, driver->semaphore},
      .values = {seq, seq},
  };
  return iree_ok_status();
}

void loom_npu_driver_inject_fault_for_test(loom_npu_driver_t* driver,
                                           loom_npu_fault_point_t point,
                                           loom_npu_driver_fault_kind_t kind,
                                           uint32_t delay_ms) {
  if (!driver) return;
  pthread_mutex_lock(&driver->mutex);
  driver->fault.point = point;
  driver->fault.kind = kind;
  driver->fault.target_layer = -1;
  driver->fault.target_op = -1;
  driver->fault.delay_ms = delay_ms;
  driver->fault.armed = (kind != LOOM_NPU_FAULT_KIND_NONE);
  pthread_mutex_unlock(&driver->mutex);
}

loom_npu_ctx_t* loom_npu_driver_ctx_for_test(loom_npu_driver_t* driver) {
  return driver ? driver->npu_ctx : NULL;
}
