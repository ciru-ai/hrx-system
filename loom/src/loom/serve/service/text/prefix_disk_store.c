// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif  // _GNU_SOURCE

#include "loom/serve/service/text/prefix_disk_store.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/atomics.h"
#include "loom/util/digest.h"

loom_serve_text_prefix_disk_options_t
loom_serve_text_prefix_disk_options_default(void) {
  loom_serve_text_prefix_disk_options_t options = {
      .directory = iree_string_view_empty(),
      .max_bytes = LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES,
      .min_tokens = LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_TOKENS,
      .min_delta_tokens = LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_DELTA_TOKENS,
      .max_pending_writes =
          LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_PENDING_WRITES,
  };
  return options;
}

#if !defined(IREE_PLATFORM_WINDOWS)

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#if defined(_WIN32)
#include "loom/compat/pthread_win32.h"
#else
#include <pthread.h>
#endif
#include <sys/stat.h>
#include <time.h>
#if defined(_WIN32)
#include "loom/compat/pthread_win32.h"
#else
#include <unistd.h>
#endif

#define LOOM_PREFIX_DISK_MAGIC "LOOMKV01"
#define LOOM_PREFIX_DISK_MAGIC_BYTES 8u
#define LOOM_PREFIX_DISK_VERSION 1u
#define LOOM_PREFIX_DISK_FLAG_TAIL_FRONTIER (1u << 0)
#define LOOM_PREFIX_DISK_FLAG_PINNED (1u << 1)
#define LOOM_PREFIX_DISK_VALID_FLAGS \
  (LOOM_PREFIX_DISK_FLAG_TAIL_FRONTIER | LOOM_PREFIX_DISK_FLAG_PINNED)
#define LOOM_PREFIX_DISK_HEADER_BYTES 160u
#define LOOM_PREFIX_DISK_MAX_META_BYTES ((uint64_t)64ull * 1024ull * 1024ull)
#define LOOM_PREFIX_DISK_SUFFIX ".loomkv"
#define LOOM_PREFIX_DISK_SUFFIX_BYTES 7u
#define LOOM_PREFIX_DISK_TMP_PREFIX ".tmp-"
#define LOOM_PREFIX_DISK_TMP_PREFIX_BYTES 5u

typedef struct loom_prefix_disk_entry_t {
  struct loom_prefix_disk_entry_t* prev;
  struct loom_prefix_disk_entry_t* next;
  uint64_t entry_id;
  uint32_t position;
  uint32_t source_position;
  bool tail;
  bool pinned;
  bool removed;
  bool corrupt;
  uint32_t active_reads;
  uint64_t payload_bytes;
  uint64_t file_bytes;
  uint64_t created_ns;
  uint64_t last_used_serial;
  loom_sha256_t payload_sha256;
  uint32_t token_count;
  int32_t* tokens;
  uint32_t media_digest_count;
  uint8_t* media_digests;
} loom_prefix_disk_entry_t;

typedef struct loom_prefix_disk_write_job_t {
  struct loom_prefix_disk_write_job_t* next;
  uint64_t entry_id;
  uint32_t position;
  uint32_t source_position;
  bool tail;
  bool pinned;
  uint64_t supersede_id;
  uint32_t media_digest_count;
  uint8_t* media_digests;
  int32_t* tokens;
  loom_runtime_snapshot_t* snapshot;
  uint64_t payload_bytes;
  uint64_t file_bytes;
} loom_prefix_disk_write_job_t;

struct loom_serve_text_prefix_disk_read_t {
  iree_allocator_t host_allocator;
  pthread_mutex_t mutex;
  iree_atomic_int32_t completed;
  // Protected by |mutex|:
  uint32_t ref_count;
  bool cancelled;
  bool snapshot_taken;
  iree_status_t status;
  loom_runtime_snapshot_t* snapshot;
  uint32_t position;
  uint32_t source_position;
  bool tail;
  bool pinned;
  loom_serve_text_prefix_disk_wake_fn_t wake_fn;
  void* wake_ctx;
};

typedef struct loom_prefix_disk_read_job_t {
  struct loom_prefix_disk_read_job_t* next;
  loom_prefix_disk_entry_t* entry;
  loom_serve_text_prefix_disk_read_t* read;
} loom_prefix_disk_read_job_t;

struct loom_serve_text_prefix_disk_store_t {
  iree_allocator_t host_allocator;
  // Immutable after create():
  char* model_dir;
  iree_host_size_t model_dir_length;
  uint8_t model_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES];
  uint64_t max_bytes;
  iree_host_size_t min_tokens;
  iree_host_size_t min_delta_tokens;
  iree_host_size_t max_pending_writes;
  loom_serve_text_prefix_disk_expected_bytes_fn_t expected_bytes_fn;
  void* expected_bytes_ctx;

  bool sync_initialized;
  bool worker_started;
  pthread_t worker_thread;
  pthread_mutex_t mutex;
  pthread_cond_t work_cv;
  pthread_cond_t idle_cv;

  // Protected by |mutex|:
  bool stopping;
  bool worker_busy;
  bool stored_bytes_saturated;
  uint64_t next_entry_id;
  uint64_t* blocked_entry_ids;
  iree_host_size_t blocked_entry_id_count;
  iree_host_size_t blocked_entry_id_capacity;
  uint64_t tmp_seq;
  uint64_t last_created_ns;
  uint64_t lru_serial;
  iree_host_size_t pending_writes;
  loom_prefix_disk_write_job_t* active_write;
  loom_prefix_disk_read_job_t* read_head;
  loom_prefix_disk_read_job_t* read_tail;
  loom_prefix_disk_write_job_t* write_head;
  loom_prefix_disk_write_job_t* write_tail;
  loom_prefix_disk_entry_t* entries_head;
  loom_prefix_disk_entry_t* entries_tail;
  loom_prefix_disk_entry_t* retired_head;
  loom_prefix_disk_entry_t* retired_tail;
  loom_serve_text_prefix_disk_stats_t stats;
};

//===----------------------------------------------------------------------===//
// Utility helpers
//===----------------------------------------------------------------------===//

static void loom_prefix_disk_format_hex(const uint8_t* bytes,
                                        iree_host_size_t byte_count,
                                        char* out_hex) {
  static const char kHexDigits[16] = "0123456789abcdef";
  for (iree_host_size_t i = 0; i < byte_count; ++i) {
    out_hex[i * 2] = kHexDigits[(bytes[i] >> 4) & 0xfu];
    out_hex[i * 2 + 1] = kHexDigits[bytes[i] & 0xfu];
  }
  out_hex[byte_count * 2] = '\0';
}

static bool loom_prefix_disk_parse_entry_filename(const char* name,
                                                  uint64_t* out_entry_id) {
  const size_t length = strlen(name);
  if (length != 16u + LOOM_PREFIX_DISK_SUFFIX_BYTES) {
    return false;
  }
  if (memcmp(name + 16, LOOM_PREFIX_DISK_SUFFIX,
             LOOM_PREFIX_DISK_SUFFIX_BYTES) != 0) {
    return false;
  }
  uint64_t value = 0;
  for (size_t i = 0; i < 16; ++i) {
    const char c = name[i];
    uint64_t nibble = 0;
    if (c >= '0' && c <= '9') {
      nibble = (uint64_t)(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      nibble = (uint64_t)(c - 'a' + 10);
    } else {
      return false;
    }
    value = (value << 4) | nibble;
  }
  if (value == 0 || value == UINT64_MAX) {
    return false;
  }
  *out_entry_id = value;
  return true;
}

static uint64_t loom_prefix_disk_next_valid_id(uint64_t id) {
  return (id == 0 || id >= UINT64_MAX - 1u) ? 1u : (id + 1u);
}

static bool loom_prefix_disk_entry_id_in_use_locked(
    const loom_serve_text_prefix_disk_store_t* store, uint64_t entry_id) {
  for (iree_host_size_t i = 0; i < store->blocked_entry_id_count; ++i) {
    if (store->blocked_entry_ids[i] == entry_id) return true;
  }
  for (const loom_prefix_disk_entry_t* e = store->entries_head; e;
       e = e->next) {
    if (e->entry_id == entry_id) return true;
  }
  for (const loom_prefix_disk_entry_t* e = store->retired_head; e;
       e = e->next) {
    if (e->entry_id == entry_id) return true;
  }
  if (store->active_write && store->active_write->entry_id == entry_id) {
    return true;
  }
  return false;
}

static uint64_t loom_prefix_disk_allocate_entry_id_locked(
    loom_serve_text_prefix_disk_store_t* store) {
  uint64_t candidate = store->next_entry_id;
  if (candidate == 0 || candidate >= UINT64_MAX) {
    candidate = 1u;
  }
  while (loom_prefix_disk_entry_id_in_use_locked(store, candidate)) {
    candidate = loom_prefix_disk_next_valid_id(candidate);
  }
  store->next_entry_id = loom_prefix_disk_next_valid_id(candidate);
  return candidate;
}

static void loom_prefix_disk_note_seen_entry_id(
    loom_serve_text_prefix_disk_store_t* store, uint64_t entry_id) {
  if (entry_id == 0 || entry_id >= UINT64_MAX - 1u) {
    return;
  }
  if (entry_id >= store->next_entry_id) {
    store->next_entry_id = entry_id + 1u;
  }
}

static iree_status_t loom_prefix_disk_record_blocked_entry_id(
    loom_serve_text_prefix_disk_store_t* store, uint64_t entry_id) {
  if (entry_id == 0 || entry_id >= UINT64_MAX) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < store->blocked_entry_id_count; ++i) {
    if (store->blocked_entry_ids[i] == entry_id) {
      loom_prefix_disk_note_seen_entry_id(store, entry_id);
      return iree_ok_status();
    }
  }
  if (store->blocked_entry_id_count == store->blocked_entry_id_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        store->host_allocator, /*minimum_capacity=*/4, sizeof(uint64_t),
        &store->blocked_entry_id_capacity, (void**)&store->blocked_entry_ids));
  }
  store->blocked_entry_ids[store->blocked_entry_id_count++] = entry_id;
  loom_prefix_disk_note_seen_entry_id(store, entry_id);
  return iree_ok_status();
}

static uint64_t loom_prefix_disk_now_ns(uint64_t* last_ns) {
  struct timespec ts;
  uint64_t ns = 0;
  if (clock_gettime(CLOCK_REALTIME, &ts) == 0 && ts.tv_sec >= 0) {
    const uint64_t sec = (uint64_t)ts.tv_sec;
    const uint64_t nsec = ts.tv_nsec >= 0 ? (uint64_t)ts.tv_nsec : 0u;
    if (sec <= (UINT64_MAX - nsec) / 1000000000ull) {
      ns = sec * 1000000000ull + nsec;
    } else {
      ns = UINT64_MAX;
    }
  }
  if (ns <= *last_ns) {
    ns = (*last_ns < UINT64_MAX) ? (*last_ns + 1u) : UINT64_MAX;
  }
  *last_ns = ns;
  return ns;
}

static int loom_prefix_disk_open_retry(const char* path, int flags,
                                       mode_t mode) {
  for (;;) {
    int fd = open(path, flags, mode);
    if (fd >= 0 || errno != EINTR) {
      return fd;
    }
  }
}

static iree_status_t loom_prefix_disk_alloc_path(
    iree_allocator_t allocator, const char* dir, iree_host_size_t dir_length,
    const char* leaf, char** out_path) {
  *out_path = NULL;
  const iree_host_size_t leaf_length = strlen(leaf);
  const bool need_slash = dir_length > 0 && dir[dir_length - 1] != '/';
  const iree_host_size_t extra = (need_slash ? 1u : 0u) + 1u;
  if (leaf_length > IREE_HOST_SIZE_MAX - extra ||
      dir_length > IREE_HOST_SIZE_MAX - leaf_length - extra) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "prefix cache path length overflow");
  }
  const iree_host_size_t total = dir_length + leaf_length + extra;
  char* path = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(allocator, total, (void**)&path));
  memcpy(path, dir, dir_length);
  iree_host_size_t pos = dir_length;
  if (need_slash) {
    path[pos++] = '/';
  }
  memcpy(path + pos, leaf, leaf_length);
  path[pos + leaf_length] = '\0';
  *out_path = path;
  return iree_ok_status();
}

static iree_status_t loom_prefix_disk_alloc_entry_path(
    const loom_serve_text_prefix_disk_store_t* store, uint64_t entry_id,
    char** out_path) {
  char leaf[32];
  int written = snprintf(leaf, sizeof(leaf), "%016" PRIx64 "%s", entry_id,
                         LOOM_PREFIX_DISK_SUFFIX);
  if (written < 0 || (size_t)written >= sizeof(leaf)) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "failed to format prefix cache entry filename");
  }
  return loom_prefix_disk_alloc_path(store->host_allocator, store->model_dir,
                                     store->model_dir_length, leaf, out_path);
}

static iree_status_t loom_prefix_disk_alloc_tmp_path(
    const loom_serve_text_prefix_disk_store_t* store, uint64_t seq,
    char** out_path) {
  char leaf[64];
  int written = snprintf(leaf, sizeof(leaf), "%s%lu-%" PRIu64 "%s",
                         LOOM_PREFIX_DISK_TMP_PREFIX, (unsigned long)getpid(),
                         seq, LOOM_PREFIX_DISK_SUFFIX);
  if (written < 0 || (size_t)written >= sizeof(leaf)) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "failed to format prefix cache temp filename");
  }
  return loom_prefix_disk_alloc_path(store->host_allocator, store->model_dir,
                                     store->model_dir_length, leaf, out_path);
}

static void loom_prefix_disk_unlink_entry_file(
    const loom_serve_text_prefix_disk_store_t* store, uint64_t entry_id) {
  char* path = NULL;
  iree_status_t status =
      loom_prefix_disk_alloc_entry_path(store, entry_id, &path);
  if (iree_status_is_ok(status)) {
    (void)unlink(path);
    iree_allocator_free(store->host_allocator, path);
  } else {
    iree_status_ignore(status);
  }
}

static int loom_prefix_disk_write_all(int fd, const uint8_t* data,
                                      size_t size) {
  size_t offset = 0;
  while (offset < size) {
    ssize_t written = write(fd, data + offset, size - offset);
    if (written < 0) {
      if (errno == EINTR) continue;
      return errno ? errno : EIO;
    }
    if (written == 0) {
      return EIO;
    }
    offset += (size_t)written;
  }
  return 0;
}

static int loom_prefix_disk_pread_all(int fd, uint8_t* data, size_t size,
                                      off_t file_offset) {
  size_t offset = 0;
  while (offset < size) {
    ssize_t n = pread(fd, data + offset, size - offset,
                      file_offset + (off_t)offset);
    if (n < 0) {
      if (errno == EINTR) continue;
      return errno ? errno : EIO;
    }
    if (n == 0) {
      return EIO;
    }
    offset += (size_t)n;
  }
  return 0;
}

static iree_status_t loom_prefix_disk_mkdir_p(const char* path,
                                              iree_allocator_t allocator) {
  const size_t length = strlen(path);
  if (length == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "prefix cache directory must be non-empty");
  }
  char* mutable_path = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, length + 1, (void**)&mutable_path));
  memcpy(mutable_path, path, length + 1);

  // Strip trailing slashes (except root "/").
  size_t end = length;
  while (end > 1 && mutable_path[end - 1] == '/') {
    mutable_path[--end] = '\0';
  }

  iree_status_t status = iree_ok_status();
  for (size_t i = 1; i <= end; ++i) {
    if (mutable_path[i] != '/' && mutable_path[i] != '\0') {
      continue;
    }
    char saved = mutable_path[i];
    mutable_path[i] = '\0';
    if (mkdir(mutable_path, 0755) != 0) {
      int err = errno;
      struct stat st;
      if (stat(mutable_path, &st) == 0) {
        if (!S_ISDIR(st.st_mode)) {
          status = iree_make_status(
              IREE_STATUS_FAILED_PRECONDITION,
              "prefix cache path component is not a directory");
          break;
        }
      } else {
        status = iree_make_status(iree_status_code_from_errno(err),
                                  "failed to create prefix cache directory");
        break;
      }
    }
    mutable_path[i] = saved;
    while (saved == '/' && i + 1 < end && mutable_path[i + 1] == '/') {
      ++i;
    }
  }
  iree_allocator_free(allocator, mutable_path);
  return status;
}

static bool loom_prefix_disk_compute_file_sizes(
    uint32_t token_count, uint32_t media_digest_count, uint64_t payload_bytes,
    uint64_t* out_meta_bytes, uint64_t* out_file_bytes) {
  if (token_count == 0 || payload_bytes == 0) {
    return false;
  }
  const uint64_t token_bytes = (uint64_t)token_count * 4ull;
  const uint64_t media_bytes =
      (uint64_t)media_digest_count * LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES;
  if (token_bytes > LOOM_PREFIX_DISK_MAX_META_BYTES ||
      media_bytes > LOOM_PREFIX_DISK_MAX_META_BYTES - token_bytes) {
    return false;
  }
  const uint64_t meta_bytes = token_bytes + media_bytes;
  if (payload_bytes >
      UINT64_MAX - (uint64_t)LOOM_PREFIX_DISK_HEADER_BYTES - meta_bytes) {
    return false;
  }
  if (out_meta_bytes) *out_meta_bytes = meta_bytes;
  if (out_file_bytes) {
    *out_file_bytes =
        (uint64_t)LOOM_PREFIX_DISK_HEADER_BYTES + meta_bytes + payload_bytes;
  }
  return true;
}

static bool loom_prefix_disk_media_equal(iree_host_size_t count_a,
                                         const uint8_t* media_a,
                                         iree_host_size_t count_b,
                                         const uint8_t* media_b) {
  if (count_a != count_b) return false;
  if (count_a == 0) return true;
  return memcmp(media_a, media_b,
                count_a * LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES) == 0;
}

static bool loom_prefix_disk_tokens_prefix_equal(iree_host_size_t prefix_count,
                                                 const int32_t* prefix_tokens,
                                                 const int32_t* query_tokens) {
  if (prefix_count == 0) return true;
  return memcmp(prefix_tokens, query_tokens, prefix_count * sizeof(int32_t)) ==
         0;
}

static void loom_prefix_disk_entry_free(iree_allocator_t allocator,
                                        loom_prefix_disk_entry_t* entry) {
  if (!entry) return;
  iree_allocator_free(allocator, entry->tokens);
  iree_allocator_free(allocator, entry->media_digests);
  iree_allocator_free(allocator, entry);
}

static void loom_prefix_disk_write_job_free(
    iree_allocator_t allocator, loom_prefix_disk_write_job_t* job) {
  if (!job) return;
  loom_runtime_snapshot_release(job->snapshot);
  iree_allocator_free(allocator, job->tokens);
  iree_allocator_free(allocator, job->media_digests);
  iree_allocator_free(allocator, job);
}

static void loom_prefix_disk_read_free(
    loom_serve_text_prefix_disk_read_t* read) {
  if (!read) return;
  iree_allocator_t allocator = read->host_allocator;
  loom_runtime_snapshot_release(read->snapshot);
  iree_status_ignore(read->status);
  pthread_mutex_destroy(&read->mutex);
  iree_allocator_free(allocator, read);
}

static void loom_prefix_disk_list_append(loom_prefix_disk_entry_t** head,
                                         loom_prefix_disk_entry_t** tail,
                                         loom_prefix_disk_entry_t* entry) {
  entry->prev = *tail;
  entry->next = NULL;
  if (*tail) {
    (*tail)->next = entry;
  } else {
    *head = entry;
  }
  *tail = entry;
}

static void loom_prefix_disk_list_remove(loom_prefix_disk_entry_t** head,
                                         loom_prefix_disk_entry_t** tail,
                                         loom_prefix_disk_entry_t* entry) {
  if (entry->prev) {
    entry->prev->next = entry->next;
  } else {
    *head = entry->next;
  }
  if (entry->next) {
    entry->next->prev = entry->prev;
  } else {
    *tail = entry->prev;
  }
  entry->prev = NULL;
  entry->next = NULL;
}

static void loom_prefix_disk_add_stored_bytes_locked(
    loom_serve_text_prefix_disk_store_t* store, uint64_t bytes) {
  if (store->stored_bytes_saturated ||
      bytes > UINT64_MAX - store->stats.stored_bytes) {
    store->stats.stored_bytes = UINT64_MAX;
    store->stored_bytes_saturated = true;
  } else {
    store->stats.stored_bytes += bytes;
  }
}

static void loom_prefix_disk_sub_stored_bytes_locked(
    loom_serve_text_prefix_disk_store_t* store, uint64_t bytes) {
  if (store->stored_bytes_saturated) {
    uint64_t total = 0;
    bool saturated = false;
    for (const loom_prefix_disk_entry_t* e = store->entries_head; e;
         e = e->next) {
      if (e->removed) continue;
      if (e->file_bytes > UINT64_MAX - total) {
        total = UINT64_MAX;
        saturated = true;
        break;
      }
      total += e->file_bytes;
    }
    store->stats.stored_bytes = total;
    store->stored_bytes_saturated = saturated;
  } else if (store->stats.stored_bytes >= bytes) {
    store->stats.stored_bytes -= bytes;
  } else {
    store->stats.stored_bytes = 0;
  }
}

// Removes |entry| from the live index, updates stats immediately, and either
// appends it to |retired| (if active_reads > 0) or pushes it onto
// |*to_unlink_head| for immediate unlinking & freeing outside the lock.
static void loom_prefix_disk_retire_live_entry_locked(
    loom_serve_text_prefix_disk_store_t* store, loom_prefix_disk_entry_t* entry,
    loom_prefix_disk_entry_t** to_unlink_head) {
  if (entry->removed) return;
  loom_prefix_disk_list_remove(&store->entries_head, &store->entries_tail,
                               entry);
  entry->removed = true;
  if (store->stats.entry_count > 0) {
    --store->stats.entry_count;
  }
  loom_prefix_disk_sub_stored_bytes_locked(store, entry->file_bytes);
  if (entry->active_reads > 0) {
    loom_prefix_disk_list_append(&store->retired_head, &store->retired_tail,
                                 entry);
  } else {
    entry->next = *to_unlink_head;
    *to_unlink_head = entry;
  }
}

// Evicts oldest entries while stored_bytes > max_bytes, skipping
// |protected_entry|. Prefers unpinned entries (active_reads == 0); only retires
// pinned entries if no unpinned candidates remain so the disk budget is bounded
// while keeping pinned files alive on disk until their reads complete.
static void loom_prefix_disk_evict_locked(
    loom_serve_text_prefix_disk_store_t* store,
    const loom_prefix_disk_entry_t* protected_entry,
    loom_prefix_disk_entry_t** to_unlink_head) {
  while (store->stored_bytes_saturated ||
         store->stats.stored_bytes > store->max_bytes) {
    loom_prefix_disk_entry_t* victim = NULL;
    // Pass 1: oldest non-pinned live entry with no active reads.
    for (loom_prefix_disk_entry_t* e = store->entries_head; e; e = e->next) {
      if (e == protected_entry || e->removed || e->active_reads > 0 ||
          e->pinned) {
        continue;
      }
      if (!victim || e->last_used_serial < victim->last_used_serial) {
        victim = e;
      }
    }
    // Pass 2: oldest pinned live entry with no active reads.
    if (!victim) {
      for (loom_prefix_disk_entry_t* e = store->entries_head; e; e = e->next) {
        if (e == protected_entry || e->removed || e->active_reads > 0) continue;
        if (!victim || e->last_used_serial < victim->last_used_serial) {
          victim = e;
        }
      }
    }
    // Pass 3: oldest non-pinned live entry with active reads (file remains on
    // disk in retired list until active_reads drains to zero).
    if (!victim) {
      for (loom_prefix_disk_entry_t* e = store->entries_head; e; e = e->next) {
        if (e == protected_entry || e->removed || e->pinned) continue;
        if (!victim || e->last_used_serial < victim->last_used_serial) {
          victim = e;
        }
      }
    }
    // Pass 4: fallback to oldest pinned live entry with active reads.
    if (!victim) {
      for (loom_prefix_disk_entry_t* e = store->entries_head; e; e = e->next) {
        if (e == protected_entry || e->removed) continue;
        if (!victim || e->last_used_serial < victim->last_used_serial) {
          victim = e;
        }
      }
    }
    if (!victim) {
      break;
    }
    loom_prefix_disk_retire_live_entry_locked(store, victim, to_unlink_head);
    ++store->stats.evictions;
  }
}

static bool loom_prefix_disk_has_exact_match_locked(
    const loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool include_inflight,
    bool require_pinned) {
  for (const loom_prefix_disk_entry_t* e = store->entries_head; e;
       e = e->next) {
    if (e->removed) continue;
    if (require_pinned && !e->pinned) continue;
    if (e->token_count == token_count &&
        loom_prefix_disk_media_equal(e->media_digest_count, e->media_digests,
                                     media_digest_count, media_digests) &&
        loom_prefix_disk_tokens_prefix_equal(token_count, e->tokens, tokens)) {
      return true;
    }
  }
  if (!include_inflight) return false;
  if (store->active_write) {
    const loom_prefix_disk_write_job_t* j = store->active_write;
    if ((!require_pinned || j->pinned) && j->position == token_count &&
        loom_prefix_disk_media_equal(j->media_digest_count, j->media_digests,
                                     media_digest_count, media_digests) &&
        loom_prefix_disk_tokens_prefix_equal(token_count, j->tokens, tokens)) {
      return true;
    }
  }
  for (const loom_prefix_disk_write_job_t* j = store->write_head; j;
       j = j->next) {
    if ((!require_pinned || j->pinned) && j->position == token_count &&
        loom_prefix_disk_media_equal(j->media_digest_count, j->media_digests,
                                     media_digest_count, media_digests) &&
        loom_prefix_disk_tokens_prefix_equal(token_count, j->tokens, tokens)) {
      return true;
    }
  }
  return false;
}

static void loom_prefix_disk_unlink_and_free_list(
    const loom_serve_text_prefix_disk_store_t* store,
    loom_prefix_disk_entry_t* list_head) {
  while (list_head) {
    loom_prefix_disk_entry_t* next = list_head->next;
    loom_prefix_disk_unlink_entry_file(store, list_head->entry_id);
    loom_prefix_disk_entry_free(store->host_allocator, list_head);
    list_head = next;
  }
}

//===----------------------------------------------------------------------===//
// Startup scan
//===----------------------------------------------------------------------===//

static int loom_prefix_disk_compare_entries_created(const void* lhs,
                                                    const void* rhs) {
  const loom_prefix_disk_entry_t* a =
      *(const loom_prefix_disk_entry_t* const*)lhs;
  const loom_prefix_disk_entry_t* b =
      *(const loom_prefix_disk_entry_t* const*)rhs;
  if (a->created_ns < b->created_ns) return -1;
  if (a->created_ns > b->created_ns) return 1;
  if (a->entry_id < b->entry_id) return -1;
  if (a->entry_id > b->entry_id) return 1;
  return 0;
}

static iree_status_t loom_prefix_disk_probe_writable(
    const loom_serve_text_prefix_disk_store_t* store) {
  static iree_atomic_int64_t g_probe_seq = IREE_ATOMIC_VAR_INIT(0);
  for (int attempt = 0; attempt < 64; ++attempt) {
    const int64_t seq =
        iree_atomic_fetch_add(&g_probe_seq, 1, iree_memory_order_relaxed);
    char leaf[80];
    int written = snprintf(leaf, sizeof(leaf), "%s%lu-%" PRIxPTR "-%" PRId64 "-probe",
                           LOOM_PREFIX_DISK_TMP_PREFIX, (unsigned long)getpid(),
                           (uintptr_t)store, seq);
    if (written < 0 || (size_t)written >= sizeof(leaf)) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "failed to format prefix cache probe filename");
    }
    char* probe_path = NULL;
    IREE_RETURN_IF_ERROR(loom_prefix_disk_alloc_path(
        store->host_allocator, store->model_dir, store->model_dir_length, leaf,
        &probe_path));
    int fd = loom_prefix_disk_open_retry(
        probe_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd >= 0) {
      (void)close(fd);
      (void)unlink(probe_path);
      iree_allocator_free(store->host_allocator, probe_path);
      return iree_ok_status();
    }
    int err = errno;
    iree_allocator_free(store->host_allocator, probe_path);
    if (err == EEXIST) {
      continue;
    }
    return iree_make_status(iree_status_code_from_errno(err),
                            "prefix cache directory is not writable");
  }
  return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                          "failed to allocate unique prefix cache probe file");
}

static iree_status_t loom_prefix_disk_scan_directory(
    loom_serve_text_prefix_disk_store_t* store) {
  DIR* dir = opendir(store->model_dir);
  if (!dir) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "failed to open prefix cache directory");
  }

  iree_status_t fatal_status = iree_ok_status();
  struct dirent* dent = NULL;
  while (iree_status_is_ok(fatal_status) && (dent = readdir(dir)) != NULL) {
    const char* name = dent->d_name;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
      continue;
    }

    // Remove stale temporary files from previous crashed writes.
    if (strncmp(name, LOOM_PREFIX_DISK_TMP_PREFIX,
                LOOM_PREFIX_DISK_TMP_PREFIX_BYTES) == 0) {
      char* tmp_path = NULL;
      fatal_status = loom_prefix_disk_alloc_path(
          store->host_allocator, store->model_dir, store->model_dir_length,
          name, &tmp_path);
      if (iree_status_is_ok(fatal_status)) {
        if (unlink(tmp_path) != 0 && errno != ENOENT) {
          ++store->stats.errors;
        }
        iree_allocator_free(store->host_allocator, tmp_path);
      }
      continue;
    }

    const size_t name_len = strlen(name);
    if (name_len < LOOM_PREFIX_DISK_SUFFIX_BYTES ||
        memcmp(name + name_len - LOOM_PREFIX_DISK_SUFFIX_BYTES,
               LOOM_PREFIX_DISK_SUFFIX, LOOM_PREFIX_DISK_SUFFIX_BYTES) != 0) {
      continue;
    }

    char* full_path = NULL;
    fatal_status = loom_prefix_disk_alloc_path(
        store->host_allocator, store->model_dir, store->model_dir_length, name,
        &full_path);
    if (!iree_status_is_ok(fatal_status)) {
      break;
    }

    uint64_t entry_id = 0;
    if (!loom_prefix_disk_parse_entry_filename(name, &entry_id)) {
      (void)unlink(full_path);
      ++store->stats.errors;
      iree_allocator_free(store->host_allocator, full_path);
      continue;
    }

    int fd = loom_prefix_disk_open_retry(
        full_path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0);
    if (fd < 0) {
      int err = errno;
      if (err == ENOENT) {
        iree_allocator_free(store->host_allocator, full_path);
        continue;
      }
      if (err == ELOOP || err == ENOTDIR || err == ENXIO) {
        if (unlink(full_path) != 0 && errno != ENOENT) {
          fatal_status =
              loom_prefix_disk_record_blocked_entry_id(store, entry_id);
        }
      } else {
        // Preserve file on EISDIR, EACCES, EMFILE, ENFILE, ENOMEM, etc.
        fatal_status =
            loom_prefix_disk_record_blocked_entry_id(store, entry_id);
      }
      ++store->stats.errors;
      iree_allocator_free(store->host_allocator, full_path);
      continue;
    }

    struct stat st;
    memset(&st, 0, sizeof(st));
    if (fstat(fd, &st) != 0) {
      (void)close(fd);
      fatal_status = loom_prefix_disk_record_blocked_entry_id(store, entry_id);
      ++store->stats.errors;
      iree_allocator_free(store->host_allocator, full_path);
      continue;
    }
    bool valid = true;
    uint8_t header[LOOM_PREFIX_DISK_HEADER_BYTES];
    if (!S_ISREG(st.st_mode) ||
        st.st_size < (off_t)LOOM_PREFIX_DISK_HEADER_BYTES) {
      valid = false;
    } else if (loom_prefix_disk_pread_all(
                   fd, header, LOOM_PREFIX_DISK_HEADER_BYTES, 0) != 0) {
      valid = false;
    }

    uint32_t flags = 0;
    uint32_t position = 0;
    uint32_t source_position = 0;
    uint32_t token_count = 0;
    uint32_t media_digest_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t created_ns = 0;
    uint64_t meta_bytes = 0;
    uint64_t file_bytes = 0;
    loom_sha256_t expected_meta_sha;
    loom_sha256_t expected_payload_sha;

    if (valid) {
      const uint32_t version = iree_unaligned_load_le_u32(header + 8);
      flags = iree_unaligned_load_le_u32(header + 12);
      position = iree_unaligned_load_le_u32(header + 16);
      source_position = iree_unaligned_load_le_u32(header + 20);
      token_count = iree_unaligned_load_le_u32(header + 24);
      media_digest_count = iree_unaligned_load_le_u32(header + 28);
      payload_bytes = iree_unaligned_load_le_u64(header + 32);
      created_ns = iree_unaligned_load_le_u64(header + 40);
      memcpy(expected_meta_sha.bytes, header + 96, 32);
      memcpy(expected_payload_sha.bytes, header + 128, 32);

      bool reserved_zero = true;
      for (size_t i = 48; i < 64; ++i) {
        if (header[i] != 0) {
          reserved_zero = false;
          break;
        }
      }

      if (memcmp(header, LOOM_PREFIX_DISK_MAGIC,
                 LOOM_PREFIX_DISK_MAGIC_BYTES) != 0 ||
          version != LOOM_PREFIX_DISK_VERSION ||
          (flags & ~LOOM_PREFIX_DISK_VALID_FLAGS) != 0 ||
          !reserved_zero || position == 0 || token_count != position ||
          memcmp(header + 64, store->model_fingerprint,
                 LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES) != 0 ||
          payload_bytes > IREE_HOST_SIZE_MAX ||
          !loom_prefix_disk_compute_file_sizes(token_count, media_digest_count,
                                               payload_bytes, &meta_bytes,
                                               &file_bytes) ||
          (uint64_t)st.st_size != file_bytes) {
        valid = false;
      } else if (store->expected_bytes_fn) {
        const iree_host_size_t expected =
            store->expected_bytes_fn(store->expected_bytes_ctx, position);
        if (expected == 0 || (uint64_t)expected != payload_bytes) {
          valid = false;
        }
      }
    }

    uint8_t* meta_buf = NULL;
    if (valid) {
      fatal_status = iree_allocator_malloc_uninitialized(
          store->host_allocator, (iree_host_size_t)meta_bytes,
          (void**)&meta_buf);
      if (!iree_status_is_ok(fatal_status)) {
        (void)close(fd);
        iree_allocator_free(store->host_allocator, full_path);
        break;
      }
      if (loom_prefix_disk_pread_all(
              fd, meta_buf, (size_t)meta_bytes,
              (off_t)LOOM_PREFIX_DISK_HEADER_BYTES) != 0) {
        valid = false;
      } else {
        loom_sha256_state_t sha;
        loom_sha256_initialize(&sha);
        loom_sha256_update(&sha, iree_make_const_byte_span(header, 96));
        loom_sha256_update(&sha, iree_make_const_byte_span(
                                     meta_buf, (iree_host_size_t)meta_bytes));
        loom_sha256_t actual_meta_sha;
        loom_sha256_finalize(&sha, &actual_meta_sha);
        if (!loom_sha256_equal(&actual_meta_sha, &expected_meta_sha)) {
          valid = false;
        }
      }
    }

    (void)close(fd);

    if (!valid) {
      iree_allocator_free(store->host_allocator, meta_buf);
      bool blocked = S_ISDIR(st.st_mode);
      if (!blocked && unlink(full_path) != 0 && errno != ENOENT) {
        blocked = true;
      }
      if (blocked) {
        fatal_status =
            loom_prefix_disk_record_blocked_entry_id(store, entry_id);
      }
      ++store->stats.errors;
      iree_allocator_free(store->host_allocator, full_path);
      continue;
    }

    // Immediately evict valid entries that individually exceed max_bytes so
    // they cannot displace smaller valid entries or overflow stored_bytes.
    if (file_bytes > store->max_bytes) {
      iree_allocator_free(store->host_allocator, meta_buf);
      if (unlink(full_path) != 0 && errno != ENOENT) {
        fatal_status =
            loom_prefix_disk_record_blocked_entry_id(store, entry_id);
      }
      ++store->stats.evictions;
      iree_allocator_free(store->host_allocator, full_path);
      continue;
    }

    // Allocate index entry and decode metadata.
    loom_prefix_disk_entry_t* entry = NULL;
    fatal_status = iree_allocator_malloc(store->host_allocator, sizeof(*entry),
                                         (void**)&entry);
    if (iree_status_is_ok(fatal_status)) {
      fatal_status = iree_allocator_malloc_array(store->host_allocator,
                                                 token_count, sizeof(int32_t),
                                                 (void**)&entry->tokens);
    }
    if (iree_status_is_ok(fatal_status) && media_digest_count > 0) {
      fatal_status = iree_allocator_malloc_array(
          store->host_allocator, media_digest_count,
          LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES,
          (void**)&entry->media_digests);
    }
    if (!iree_status_is_ok(fatal_status)) {
      loom_prefix_disk_entry_free(store->host_allocator, entry);
      iree_allocator_free(store->host_allocator, meta_buf);
      iree_allocator_free(store->host_allocator, full_path);
      break;
    }

    for (uint32_t i = 0; i < token_count; ++i) {
      entry->tokens[i] =
          (int32_t)iree_unaligned_load_le_u32(meta_buf + (size_t)i * 4u);
    }
    if (media_digest_count > 0) {
      memcpy(entry->media_digests, meta_buf + (size_t)token_count * 4u,
             (size_t)media_digest_count *
                 LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES);
    }
    iree_allocator_free(store->host_allocator, meta_buf);

    entry->entry_id = entry_id;
    entry->position = position;
    entry->source_position = source_position;
    entry->tail = (flags & LOOM_PREFIX_DISK_FLAG_TAIL_FRONTIER) != 0;
    entry->pinned = (flags & LOOM_PREFIX_DISK_FLAG_PINNED) != 0;
    entry->payload_bytes = payload_bytes;
    entry->file_bytes = file_bytes;
    entry->created_ns = created_ns;
    entry->payload_sha256 = expected_payload_sha;
    entry->token_count = token_count;
    entry->media_digest_count = media_digest_count;

    loom_prefix_disk_note_seen_entry_id(store, entry_id);
    if (created_ns > store->last_created_ns) {
      store->last_created_ns = created_ns;
    }

    // Deduplicate identical (tokens, media_digests): retain newer created_ns
    // (tie-breaking on higher entry_id) and unlink older duplicate.
    loom_prefix_disk_entry_t* existing = NULL;
    for (loom_prefix_disk_entry_t* e = store->entries_head; e; e = e->next) {
      if (e->token_count == entry->token_count &&
          loom_prefix_disk_media_equal(e->media_digest_count, e->media_digests,
                                       entry->media_digest_count,
                                       entry->media_digests) &&
          loom_prefix_disk_tokens_prefix_equal(entry->token_count, e->tokens,
                                               entry->tokens)) {
        existing = e;
        break;
      }
    }

    if (existing) {
      // Prefer pinned over unpinned across crash-recovery duplicates; break
      // ties on newer created_ns, then higher entry_id.
      const bool entry_wins =
          (entry->pinned && !existing->pinned) ||
          (entry->pinned == existing->pinned &&
           ((entry->created_ns > existing->created_ns) ||
            (entry->created_ns == existing->created_ns &&
             entry->entry_id > existing->entry_id)));
      if (entry_wins) {
        loom_prefix_disk_list_remove(&store->entries_head, &store->entries_tail,
                                     existing);
        --store->stats.entry_count;
        loom_prefix_disk_sub_stored_bytes_locked(store, existing->file_bytes);
        loom_prefix_disk_unlink_entry_file(store, existing->entry_id);
        loom_prefix_disk_entry_free(store->host_allocator, existing);

        loom_prefix_disk_list_append(&store->entries_head, &store->entries_tail,
                                     entry);
        ++store->stats.entry_count;
        loom_prefix_disk_add_stored_bytes_locked(store, entry->file_bytes);
      } else {
        if (unlink(full_path) != 0 && errno != ENOENT) {
          fatal_status =
              loom_prefix_disk_record_blocked_entry_id(store, entry_id);
        }
        loom_prefix_disk_entry_free(store->host_allocator, entry);
      }
    } else {
      loom_prefix_disk_list_append(&store->entries_head, &store->entries_tail,
                                   entry);
      ++store->stats.entry_count;
      loom_prefix_disk_add_stored_bytes_locked(store, entry->file_bytes);
    }

    iree_allocator_free(store->host_allocator, full_path);
  }
  closedir(dir);

  if (!iree_status_is_ok(fatal_status)) {
    return fatal_status;
  }

  // Assign initial LRU serials ordered by (created_ns, entry_id) ascending.
  if (store->stats.entry_count > 0) {
    const iree_host_size_t count = (iree_host_size_t)store->stats.entry_count;
    loom_prefix_disk_entry_t** sorted = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        store->host_allocator, count, sizeof(*sorted), (void**)&sorted));
    iree_host_size_t idx = 0;
    for (loom_prefix_disk_entry_t* e = store->entries_head; e && idx < count;
         e = e->next) {
      sorted[idx++] = e;
    }
    qsort(sorted, idx, sizeof(*sorted),
          loom_prefix_disk_compare_entries_created);
    for (iree_host_size_t i = 0; i < idx; ++i) {
      sorted[i]->last_used_serial = ++store->lru_serial;
    }
    iree_allocator_free(store->host_allocator, sorted);
  }

  // Enforce max_bytes on reloaded entries (evicting oldest first).
  loom_prefix_disk_entry_t* to_unlink = NULL;
  loom_prefix_disk_evict_locked(store, /*protected_entry=*/NULL, &to_unlink);
  loom_prefix_disk_unlink_and_free_list(store, to_unlink);

  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Worker I/O execution
//===----------------------------------------------------------------------===//

static void loom_prefix_disk_execute_read(
    loom_serve_text_prefix_disk_store_t* store,
    loom_prefix_disk_read_job_t* rjob, uint64_t entry_id, uint32_t position,
    uint32_t source_position, bool tail, bool pinned, uint64_t payload_bytes,
    uint64_t file_bytes, uint64_t payload_offset,
    loom_sha256_t expected_payload_sha, bool already_corrupt) {
  loom_serve_text_prefix_disk_read_t* read = rjob->read;
  loom_prefix_disk_entry_t* entry = rjob->entry;

  // Fast-path cancellation check before touching the filesystem.
  pthread_mutex_lock(&read->mutex);
  if (read->cancelled) {
    iree_status_ignore(read->status);
    read->status = iree_make_status(IREE_STATUS_CANCELLED,
                                    "prefix disk read cancelled");
    iree_atomic_store(&read->completed, 1, iree_memory_order_release);
    bool free_read = (--read->ref_count == 0);
    pthread_mutex_unlock(&read->mutex);
    if (free_read) {
      loom_prefix_disk_read_free(read);
    }

    loom_prefix_disk_entry_t* to_unlink = NULL;
    pthread_mutex_lock(&store->mutex);
    if (entry->active_reads > 0) {
      --entry->active_reads;
    }
    if (entry->removed && entry->active_reads == 0) {
      loom_prefix_disk_list_remove(&store->retired_head, &store->retired_tail,
                                   entry);
      entry->next = NULL;
      to_unlink = entry;
    }
    pthread_mutex_unlock(&store->mutex);
    loom_prefix_disk_unlink_and_free_list(store, to_unlink);
    iree_allocator_free(store->host_allocator, rjob);
    return;
  }
  pthread_mutex_unlock(&read->mutex);

  // Perform blocking POSIX read + SHA-256 verification without holding locks.
  loom_runtime_snapshot_t* snapshot = NULL;
  iree_status_t io_status = iree_ok_status();
  bool corrupt_file = false;

  if (already_corrupt) {
    corrupt_file = true;
    io_status = iree_make_status(IREE_STATUS_DATA_LOSS,
                                 "prefix cache entry already invalidated");
  } else {
    char* path = NULL;
    io_status = loom_prefix_disk_alloc_entry_path(store, entry_id, &path);
    if (iree_status_is_ok(io_status)) {
      int fd = loom_prefix_disk_open_retry(
          path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0);
      if (fd < 0) {
        int err = errno;
        if (err == ENOENT || err == ELOOP || err == EISDIR || err == ENOTDIR ||
            err == ENXIO) {
          corrupt_file = true;
          io_status = iree_make_status(IREE_STATUS_DATA_LOSS,
                                       "failed to open prefix cache file (%d)",
                                       err);
        } else {
          corrupt_file = false;
          io_status = iree_make_status(
              iree_status_code_from_errno(err),
              "transient error opening prefix cache file (%d)", err);
        }
      } else {
        struct stat st;
        if (fstat(fd, &st) != 0) {
          int err = errno;
          corrupt_file = false;
          io_status = iree_make_status(
              iree_status_code_from_errno(err),
              "failed to stat prefix cache file (%d)", err);
        } else if (!S_ISREG(st.st_mode) || st.st_size < 0 ||
                   (uint64_t)st.st_size != file_bytes) {
          corrupt_file = true;
          io_status = iree_make_status(IREE_STATUS_DATA_LOSS,
                                       "prefix cache file size or type changed");
        } else {
          uint8_t* data = NULL;
          io_status = loom_runtime_snapshot_allocate(
              (iree_host_size_t)payload_bytes, store->host_allocator, &snapshot,
              &data);
          if (iree_status_is_ok(io_status)) {
            int read_err = loom_prefix_disk_pread_all(
                fd, data, (size_t)payload_bytes, (off_t)payload_offset);
            if (read_err != 0) {
              loom_runtime_snapshot_release(snapshot);
              snapshot = NULL;
              corrupt_file = true;
              io_status = iree_make_status(
                  IREE_STATUS_DATA_LOSS,
                  "failed reading prefix cache payload (%d)", read_err);
            } else {
              loom_sha256_t actual_sha;
              loom_sha256_compute(iree_make_const_byte_span(
                                      data, (iree_host_size_t)payload_bytes),
                                  &actual_sha);
              if (!loom_sha256_equal(&actual_sha, &expected_payload_sha)) {
                loom_runtime_snapshot_release(snapshot);
                snapshot = NULL;
                corrupt_file = true;
                io_status =
                    iree_make_status(IREE_STATUS_DATA_LOSS,
                                     "prefix cache payload checksum mismatch");
              }
            }
          }
        }
        (void)close(fd);
      }
      iree_allocator_free(store->host_allocator, path);
    }
  }

  // If disk I/O succeeded, check for mid-I/O cancellation before recording a
  // hit so discarded reads never inflate stats.hits or stats.read_bytes.
  if (iree_status_is_ok(io_status)) {
    pthread_mutex_lock(&read->mutex);
    if (read->cancelled) {
      loom_runtime_snapshot_release(snapshot);
      snapshot = NULL;
      iree_status_ignore(read->status);
      read->status = iree_make_status(IREE_STATUS_CANCELLED,
                                      "prefix disk read cancelled");
      iree_atomic_store(&read->completed, 1, iree_memory_order_release);
      bool free_read = (--read->ref_count == 0);
      pthread_mutex_unlock(&read->mutex);
      if (free_read) {
        loom_prefix_disk_read_free(read);
      }

      loom_prefix_disk_entry_t* to_unlink = NULL;
      pthread_mutex_lock(&store->mutex);
      if (entry->active_reads > 0) {
        --entry->active_reads;
      }
      if (entry->removed && entry->active_reads == 0) {
        loom_prefix_disk_list_remove(&store->retired_head, &store->retired_tail,
                                     entry);
        entry->next = NULL;
        to_unlink = entry;
      }
      pthread_mutex_unlock(&store->mutex);
      loom_prefix_disk_unlink_and_free_list(store, to_unlink);
      iree_allocator_free(store->host_allocator, rjob);
      return;
    }
    pthread_mutex_unlock(&read->mutex);
  }

  // Update index/stats and unpin entry BEFORE waking caller so stats and
  // unlinked corrupt files are immediately observable when wake_fn fires.
  const bool recorded_hit = iree_status_is_ok(io_status);
  loom_prefix_disk_entry_t* to_unlink = NULL;
  pthread_mutex_lock(&store->mutex);
  if (recorded_hit) {
    if (!entry->removed) {
      entry->last_used_serial = ++store->lru_serial;
    }
    ++store->stats.hits;
    store->stats.read_bytes += payload_bytes;
  } else {
    ++store->stats.errors;
    if (corrupt_file) {
      entry->corrupt = true;
      if (!entry->removed) {
        loom_prefix_disk_retire_live_entry_locked(store, entry, &to_unlink);
      }
    }
  }
  if (entry->active_reads > 0) {
    --entry->active_reads;
  }
  if (entry->removed && entry->active_reads == 0 && entry != to_unlink) {
    loom_prefix_disk_list_remove(&store->retired_head, &store->retired_tail,
                                 entry);
    entry->next = to_unlink;
    to_unlink = entry;
  }
  pthread_mutex_unlock(&store->mutex);
  loom_prefix_disk_unlink_and_free_list(store, to_unlink);

  // Deliver result to read handle and notify wake callback under read->mutex.
  bool undo_hit = false;
  pthread_mutex_lock(&read->mutex);
  if (read->cancelled) {
    undo_hit = recorded_hit;
    loom_runtime_snapshot_release(snapshot);
    iree_status_ignore(io_status);
    iree_status_ignore(read->status);
    read->status = iree_make_status(IREE_STATUS_CANCELLED,
                                    "prefix disk read cancelled");
    iree_atomic_store(&read->completed, 1, iree_memory_order_release);
  } else {
    iree_status_ignore(read->status);
    read->status = io_status;
    read->snapshot = snapshot;
    read->position = position;
    read->source_position = source_position;
    read->tail = tail;
    read->pinned = pinned;
    iree_atomic_store(&read->completed, 1, iree_memory_order_release);
    if (read->wake_fn) {
      read->wake_fn(read->wake_ctx);
    }
  }
  bool free_read = (--read->ref_count == 0);
  pthread_mutex_unlock(&read->mutex);
  if (undo_hit) {
    pthread_mutex_lock(&store->mutex);
    if (store->stats.hits > 0) {
      --store->stats.hits;
    }
    if (store->stats.read_bytes >= payload_bytes) {
      store->stats.read_bytes -= payload_bytes;
    } else {
      store->stats.read_bytes = 0;
    }
    pthread_mutex_unlock(&store->mutex);
  }
  if (free_read) {
    loom_prefix_disk_read_free(read);
  }
  iree_allocator_free(store->host_allocator, rjob);
}

static void loom_prefix_disk_execute_write(
    loom_serve_text_prefix_disk_store_t* store,
    loom_prefix_disk_write_job_t* wjob, uint64_t created_ns, uint64_t tmp_seq) {
  bool write_ok = true;
  loom_sha256_t payload_sha;
  memset(&payload_sha, 0, sizeof(payload_sha));

  const iree_const_byte_span_t payload =
      loom_runtime_snapshot_const_data(wjob->snapshot);
  if (payload.data_length != wjob->payload_bytes ||
      (payload.data_length > 0 && !payload.data)) {
    write_ok = false;
  }

  uint8_t* tokens_le = NULL;
  const size_t token_bytes = (size_t)wjob->position * 4u;
  if (write_ok) {
    iree_status_t alloc_status = iree_allocator_malloc_uninitialized(
        store->host_allocator, token_bytes, (void**)&tokens_le);
    if (!iree_status_is_ok(alloc_status)) {
      iree_status_ignore(alloc_status);
      write_ok = false;
    }
  }

  char* tmp_path = NULL;
  char* final_path = NULL;
  if (write_ok) {
    iree_status_t s1 = loom_prefix_disk_alloc_tmp_path(store, tmp_seq,
                                                       &tmp_path);
    iree_status_t s2 =
        iree_status_is_ok(s1)
            ? loom_prefix_disk_alloc_entry_path(store, wjob->entry_id,
                                                &final_path)
            : iree_ok_status();
    if (!iree_status_is_ok(s1) || !iree_status_is_ok(s2)) {
      iree_status_ignore(s1);
      iree_status_ignore(s2);
      write_ok = false;
    }
  }

  if (write_ok) {
    for (uint32_t i = 0; i < wjob->position; ++i) {
      iree_unaligned_store_le_u32(tokens_le + (size_t)i * 4u,
                                  (uint32_t)wjob->tokens[i]);
    }
    uint8_t header[LOOM_PREFIX_DISK_HEADER_BYTES];
    memset(header, 0, sizeof(header));
    memcpy(header, LOOM_PREFIX_DISK_MAGIC, LOOM_PREFIX_DISK_MAGIC_BYTES);
    iree_unaligned_store_le_u32(header + 8, LOOM_PREFIX_DISK_VERSION);
    const uint32_t header_flags =
        (wjob->tail ? LOOM_PREFIX_DISK_FLAG_TAIL_FRONTIER : 0u) |
        (wjob->pinned ? LOOM_PREFIX_DISK_FLAG_PINNED : 0u);
    iree_unaligned_store_le_u32(header + 12, header_flags);
    iree_unaligned_store_le_u32(header + 16, wjob->position);
    iree_unaligned_store_le_u32(header + 20, wjob->source_position);
    iree_unaligned_store_le_u32(header + 24, wjob->position);
    iree_unaligned_store_le_u32(header + 28, wjob->media_digest_count);
    iree_unaligned_store_le_u64(header + 32, wjob->payload_bytes);
    iree_unaligned_store_le_u64(header + 40, created_ns);
    // [48..63] reserved already zeroed.
    memcpy(header + 64, store->model_fingerprint,
           LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES);

    loom_sha256_state_t meta_sha_state;
    loom_sha256_initialize(&meta_sha_state);
    loom_sha256_update(&meta_sha_state, iree_make_const_byte_span(header, 96));
    loom_sha256_update(&meta_sha_state,
                       iree_make_const_byte_span(tokens_le, token_bytes));
    if (wjob->media_digest_count > 0) {
      loom_sha256_update(
          &meta_sha_state,
          iree_make_const_byte_span(
              wjob->media_digests,
              (iree_host_size_t)wjob->media_digest_count *
                  LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES));
    }
    loom_sha256_t meta_sha;
    loom_sha256_finalize(&meta_sha_state, &meta_sha);
    memcpy(header + 96, meta_sha.bytes, 32);

    loom_sha256_compute(payload, &payload_sha);
    memcpy(header + 128, payload_sha.bytes, 32);

    int fd = loom_prefix_disk_open_retry(
        tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) {
      write_ok = false;
    } else {
      if (loom_prefix_disk_write_all(fd, header, sizeof(header)) != 0 ||
          loom_prefix_disk_write_all(fd, tokens_le, token_bytes) != 0 ||
          (wjob->media_digest_count > 0 &&
           loom_prefix_disk_write_all(
               fd, wjob->media_digests,
               (size_t)wjob->media_digest_count *
                   LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES) != 0) ||
          loom_prefix_disk_write_all(fd, payload.data, payload.data_length) !=
              0) {
        write_ok = false;
      }
      if (close(fd) != 0) {
        write_ok = false;
      }
      if (write_ok && rename(tmp_path, final_path) != 0) {
        write_ok = false;
      }
      if (!write_ok) {
        (void)unlink(tmp_path);
      }
    }
  }

  iree_allocator_free(store->host_allocator, tokens_le);
  iree_allocator_free(store->host_allocator, tmp_path);

  loom_prefix_disk_entry_t* new_entry = NULL;
  if (write_ok) {
    iree_status_t alloc_status = iree_allocator_malloc(
        store->host_allocator, sizeof(*new_entry), (void**)&new_entry);
    if (!iree_status_is_ok(alloc_status)) {
      iree_status_ignore(alloc_status);
      if (final_path) (void)unlink(final_path);
      write_ok = false;
    }
  }
  iree_allocator_free(store->host_allocator, final_path);

  loom_prefix_disk_entry_t* to_unlink = NULL;
  pthread_mutex_lock(&store->mutex);
  store->active_write = NULL;
  if (store->pending_writes > 0) {
    --store->pending_writes;
  }

  if (!write_ok) {
    ++store->stats.errors;
  } else if (loom_prefix_disk_has_exact_match_locked(
                 store, wjob->media_digest_count, wjob->media_digests,
                 wjob->position, wjob->tokens, /*include_inflight=*/false,
                 /*require_pinned=*/wjob->pinned)) {
    // Defensive dedup: unlink redundant newly written file.
    new_entry->entry_id = wjob->entry_id;
    new_entry->next = to_unlink;
    to_unlink = new_entry;
    new_entry = NULL;
  } else {
    new_entry->entry_id = wjob->entry_id;
    new_entry->position = wjob->position;
    new_entry->source_position = wjob->source_position;
    new_entry->tail = wjob->tail;
    new_entry->pinned = wjob->pinned;
    new_entry->payload_bytes = wjob->payload_bytes;
    new_entry->file_bytes = wjob->file_bytes;
    new_entry->created_ns = created_ns;
    new_entry->last_used_serial = ++store->lru_serial;
    new_entry->payload_sha256 = payload_sha;
    new_entry->token_count = wjob->position;
    new_entry->tokens = wjob->tokens;
    wjob->tokens = NULL;
    new_entry->media_digest_count = wjob->media_digest_count;
    new_entry->media_digests = wjob->media_digests;
    wjob->media_digests = NULL;

    loom_prefix_disk_list_append(&store->entries_head, &store->entries_tail,
                                 new_entry);
    ++store->stats.entry_count;
    loom_prefix_disk_add_stored_bytes_locked(store, new_entry->file_bytes);
    ++store->stats.writes;
    store->stats.write_bytes += new_entry->payload_bytes;

    // Supersede older unpinned entry AFTER new file is durable and indexed.
    // Never supersede a pinned entry; for pinned writes, only supersede an
    // exact-matching unpinned entry (upgrade) rather than shorter ancestors.
    if (wjob->supersede_id != 0) {
      for (loom_prefix_disk_entry_t* e = store->entries_head; e; e = e->next) {
        if (e != new_entry && !e->removed && !e->pinned &&
            e->entry_id == wjob->supersede_id &&
            (!wjob->pinned ||
             (e->token_count == new_entry->token_count &&
              loom_prefix_disk_media_equal(e->media_digest_count,
                                           e->media_digests,
                                           new_entry->media_digest_count,
                                           new_entry->media_digests) &&
              loom_prefix_disk_tokens_prefix_equal(
                  new_entry->token_count, e->tokens, new_entry->tokens)))) {
          loom_prefix_disk_retire_live_entry_locked(store, e, &to_unlink);
          break;
        }
      }
    }
    if (wjob->tail && !wjob->pinned) {
      // Also retire any shorter unpinned tail ancestor (e.g. an earlier tail
      // write that was still in-flight at plan time and finished before this
      // longer tail write completed).
      for (loom_prefix_disk_entry_t* e = store->entries_head; e;) {
        loom_prefix_disk_entry_t* next = e->next;
        if (e != new_entry && !e->removed && e->tail && !e->pinned &&
            e->token_count < new_entry->token_count &&
            loom_prefix_disk_media_equal(e->media_digest_count,
                                         e->media_digests,
                                         new_entry->media_digest_count,
                                         new_entry->media_digests) &&
            loom_prefix_disk_tokens_prefix_equal(e->token_count, e->tokens,
                                                 new_entry->tokens)) {
          loom_prefix_disk_retire_live_entry_locked(store, e, &to_unlink);
        }
        e = next;
      }
    }
    if (wjob->pinned) {
      // Also retire any unpinned exact-match entry (e.g. an unpinned write
      // that was in-flight at plan time and finished before this pinned write).
      for (loom_prefix_disk_entry_t* e = store->entries_head; e;) {
        loom_prefix_disk_entry_t* next = e->next;
        if (e != new_entry && !e->removed && !e->pinned &&
            e->token_count == new_entry->token_count &&
            loom_prefix_disk_media_equal(e->media_digest_count,
                                         e->media_digests,
                                         new_entry->media_digest_count,
                                         new_entry->media_digests) &&
            loom_prefix_disk_tokens_prefix_equal(
                new_entry->token_count, e->tokens, new_entry->tokens)) {
          loom_prefix_disk_retire_live_entry_locked(store, e, &to_unlink);
        }
        e = next;
      }
    }

    // Enforce max_bytes via LRU eviction without evicting new_entry.
    loom_prefix_disk_evict_locked(store, new_entry, &to_unlink);
  }
  pthread_mutex_unlock(&store->mutex);

  loom_prefix_disk_write_job_free(store->host_allocator, wjob);
  loom_prefix_disk_unlink_and_free_list(store, to_unlink);
}

static void* loom_prefix_disk_worker_main(void* arg) {
  loom_serve_text_prefix_disk_store_t* store =
      (loom_serve_text_prefix_disk_store_t*)arg;
  for (;;) {
    pthread_mutex_lock(&store->mutex);
    while (!store->stopping && !store->read_head && !store->write_head) {
      store->worker_busy = false;
      pthread_cond_broadcast(&store->idle_cv);
      pthread_cond_wait(&store->work_cv, &store->mutex);
    }
    if (store->stopping) {
      store->worker_busy = false;
      pthread_cond_broadcast(&store->idle_cv);
      pthread_mutex_unlock(&store->mutex);
      break;
    }
    store->worker_busy = true;

    // Always service priority read queue before write queue.
    if (store->read_head) {
      loom_prefix_disk_read_job_t* rjob = store->read_head;
      store->read_head = rjob->next;
      if (!store->read_head) store->read_tail = NULL;
      rjob->next = NULL;

      const loom_prefix_disk_entry_t* entry = rjob->entry;
      const uint64_t entry_id = entry->entry_id;
      const uint32_t position = entry->position;
      const uint32_t source_position = entry->source_position;
      const bool tail = entry->tail;
      const bool pinned = entry->pinned;
      const uint64_t payload_bytes = entry->payload_bytes;
      const uint64_t file_bytes = entry->file_bytes;
      const uint64_t payload_offset =
          (uint64_t)LOOM_PREFIX_DISK_HEADER_BYTES +
          (uint64_t)entry->token_count * 4ull +
          (uint64_t)entry->media_digest_count *
              LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES;
      const loom_sha256_t payload_sha = entry->payload_sha256;
      const bool already_corrupt = entry->corrupt;
      pthread_mutex_unlock(&store->mutex);

      loom_prefix_disk_execute_read(store, rjob, entry_id, position,
                                    source_position, tail, pinned,
                                    payload_bytes, file_bytes, payload_offset,
                                    payload_sha, already_corrupt);
      continue;
    }

    if (store->write_head) {
      loom_prefix_disk_write_job_t* wjob = store->write_head;
      store->write_head = wjob->next;
      if (!store->write_head) store->write_tail = NULL;
      wjob->next = NULL;

      wjob->entry_id = loom_prefix_disk_allocate_entry_id_locked(store);
      store->active_write = wjob;
      const uint64_t created_ns =
          loom_prefix_disk_now_ns(&store->last_created_ns);
      const uint64_t tmp_seq = ++store->tmp_seq;
      pthread_mutex_unlock(&store->mutex);

      loom_prefix_disk_execute_write(store, wjob, created_ns, tmp_seq);
      continue;
    }

    pthread_mutex_unlock(&store->mutex);
  }
  return NULL;
}

//===----------------------------------------------------------------------===//
// Public API
//===----------------------------------------------------------------------===//

iree_status_t loom_serve_text_prefix_disk_store_create(
    const loom_serve_text_prefix_disk_options_t* options,
    const uint8_t model_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES],
    loom_serve_text_prefix_disk_expected_bytes_fn_t expected_bytes_fn,
    void* expected_bytes_ctx, iree_allocator_t host_allocator,
    loom_serve_text_prefix_disk_store_t** out_store) {
  if (out_store) *out_store = NULL;
  if (!options || !model_fingerprint || !out_store) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "options, model_fingerprint, and out_store must be non-null");
  }
  if (iree_string_view_is_empty(options->directory) ||
      memchr(options->directory.data, '\0', options->directory.size) != NULL) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "prefix disk store directory must be non-empty without embedded NUL");
  }

  loom_serve_text_prefix_disk_store_t* store = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*store), (void**)&store));
  store->host_allocator = host_allocator;
  memcpy(store->model_fingerprint, model_fingerprint,
         LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES);
  store->max_bytes = options->max_bytes
                         ? options->max_bytes
                         : LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES;
  store->min_tokens = options->min_tokens;
  store->min_delta_tokens = options->min_delta_tokens;
  store->max_pending_writes =
      options->max_pending_writes
          ? options->max_pending_writes
          : LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_PENDING_WRITES;
  store->expected_bytes_fn = expected_bytes_fn;
  store->expected_bytes_ctx = expected_bytes_ctx;
  store->next_entry_id = 1;

  // Build <directory>/<model_fp_hex16>.
  iree_host_size_t root_len = options->directory.size;
  while (root_len > 1 && options->directory.data[root_len - 1] == '/') {
    --root_len;
  }
  char fp_hex[17];
  loom_prefix_disk_format_hex(model_fingerprint, 8, fp_hex);

  iree_status_t status = loom_prefix_disk_alloc_path(
      host_allocator, options->directory.data, root_len, fp_hex,
      &store->model_dir);
  if (iree_status_is_ok(status)) {
    store->model_dir_length = strlen(store->model_dir);
    status = loom_prefix_disk_mkdir_p(store->model_dir, host_allocator);
  }
  if (iree_status_is_ok(status)) {
    status = loom_prefix_disk_probe_writable(store);
  }
  if (iree_status_is_ok(status)) {
    status = loom_prefix_disk_scan_directory(store);
  }
  if (iree_status_is_ok(status)) {
    if (pthread_mutex_init(&store->mutex, NULL) != 0) {
      status = iree_make_status(IREE_STATUS_INTERNAL,
                                "failed to initialize prefix disk store mutex");
    } else if (pthread_cond_init(&store->work_cv, NULL) != 0) {
      pthread_mutex_destroy(&store->mutex);
      status = iree_make_status(
          IREE_STATUS_INTERNAL,
          "failed to initialize prefix disk store work condvar");
    } else if (pthread_cond_init(&store->idle_cv, NULL) != 0) {
      pthread_cond_destroy(&store->work_cv);
      pthread_mutex_destroy(&store->mutex);
      status = iree_make_status(
          IREE_STATUS_INTERNAL,
          "failed to initialize prefix disk store idle condvar");
    } else {
      store->sync_initialized = true;
    }
  }
  if (iree_status_is_ok(status)) {
    int err = pthread_create(&store->worker_thread, NULL,
                             loom_prefix_disk_worker_main, store);
    if (err != 0) {
      status = iree_make_status(iree_status_code_from_errno(err),
                                "failed to create prefix disk worker thread");
    } else {
      store->worker_started = true;
    }
  }

  if (!iree_status_is_ok(status)) {
    loom_serve_text_prefix_disk_store_destroy(store);
    return status;
  }

  *out_store = store;
  return iree_ok_status();
}

void loom_serve_text_prefix_disk_store_destroy(
    loom_serve_text_prefix_disk_store_t* store) {
  if (!store) return;

  if (store->sync_initialized) {
    pthread_mutex_lock(&store->mutex);
    store->stopping = true;
    pthread_cond_broadcast(&store->work_cv);
    pthread_cond_broadcast(&store->idle_cv);
    pthread_mutex_unlock(&store->mutex);
  }

  if (store->worker_started) {
    pthread_join(store->worker_thread, NULL);
    store->worker_started = false;
  }

  // Drain any remaining queued reads cleanly (completing with CANCELLED without
  // invoking wake_fn during teardown).
  while (store->read_head) {
    loom_prefix_disk_read_job_t* rjob = store->read_head;
    store->read_head = rjob->next;
    if (rjob->entry && rjob->entry->active_reads > 0) {
      --rjob->entry->active_reads;
    }
    loom_serve_text_prefix_disk_read_t* read = rjob->read;
    pthread_mutex_lock(&read->mutex);
    if (!iree_atomic_load(&read->completed, iree_memory_order_acquire)) {
      iree_status_ignore(read->status);
      read->status = iree_make_status(IREE_STATUS_CANCELLED,
                                      "prefix disk store destroyed");
      iree_atomic_store(&read->completed, 1, iree_memory_order_release);
    }
    bool free_read = (--read->ref_count == 0);
    pthread_mutex_unlock(&read->mutex);
    if (free_read) {
      loom_prefix_disk_read_free(read);
    }
    iree_allocator_free(store->host_allocator, rjob);
  }
  store->read_tail = NULL;

  // Discard any remaining queued writes.
  while (store->write_head) {
    loom_prefix_disk_write_job_t* wjob = store->write_head;
    store->write_head = wjob->next;
    loom_prefix_disk_write_job_free(store->host_allocator, wjob);
  }
  store->write_tail = NULL;

  // Free live entries in memory (preserving their files on disk).
  while (store->entries_head) {
    loom_prefix_disk_entry_t* entry = store->entries_head;
    store->entries_head = entry->next;
    loom_prefix_disk_entry_free(store->host_allocator, entry);
  }
  store->entries_tail = NULL;

  // Unlink and free retired entries that were already logically removed.
  loom_prefix_disk_unlink_and_free_list(store, store->retired_head);
  store->retired_head = NULL;
  store->retired_tail = NULL;

  if (store->sync_initialized) {
    pthread_cond_destroy(&store->idle_cv);
    pthread_cond_destroy(&store->work_cv);
    pthread_mutex_destroy(&store->mutex);
  }
  iree_allocator_t allocator = store->host_allocator;
  iree_allocator_free(allocator, store->blocked_entry_ids);
  iree_allocator_free(allocator, store->model_dir);
  iree_allocator_free(allocator, store);
}

iree_host_size_t loom_serve_text_prefix_disk_store_min_tokens(
    const loom_serve_text_prefix_disk_store_t* store) {
  return store ? store->min_tokens : 0;
}

iree_host_size_t loom_serve_text_prefix_disk_store_min_delta_tokens(
    const loom_serve_text_prefix_disk_store_t* store) {
  return store ? store->min_delta_tokens : 0;
}

bool loom_serve_text_prefix_disk_store_find(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens,
    loom_serve_text_prefix_disk_match_t* out_match) {
  if (out_match) {
    memset(out_match, 0, sizeof(*out_match));
  }
  if (!store || token_count == 0 || !tokens ||
      (media_digest_count > 0 && !media_digests)) {
    return false;
  }

  pthread_mutex_lock(&store->mutex);
  const loom_prefix_disk_entry_t* best = NULL;
  for (const loom_prefix_disk_entry_t* e = store->entries_head; e;
       e = e->next) {
    if (e->removed) continue;
    if ((iree_host_size_t)e->token_count >= token_count) continue;
    if (!e->pinned && (iree_host_size_t)e->token_count < store->min_tokens) {
      continue;
    }
    if (best && e->token_count <= best->token_count) continue;
    if (!loom_prefix_disk_media_equal(e->media_digest_count, e->media_digests,
                                      media_digest_count, media_digests)) {
      continue;
    }
    if (!loom_prefix_disk_tokens_prefix_equal(e->token_count, e->tokens,
                                              tokens)) {
      continue;
    }
    best = e;
  }

  bool found = false;
  if (best) {
    found = true;
    if (out_match) {
      out_match->found = true;
      out_match->entry_id = best->entry_id;
      out_match->position = best->position;
      out_match->source_position = best->source_position;
      out_match->tail = best->tail;
      out_match->pinned = best->pinned;
    }
  }
  pthread_mutex_unlock(&store->mutex);
  return found;
}

void loom_serve_text_prefix_disk_store_record_miss(
    loom_serve_text_prefix_disk_store_t* store) {
  if (!store) return;
  pthread_mutex_lock(&store->mutex);
  ++store->stats.misses;
  pthread_mutex_unlock(&store->mutex);
}

void loom_serve_text_prefix_disk_store_record_write_dropped(
    loom_serve_text_prefix_disk_store_t* store) {
  if (!store) {
    return;
  }
  pthread_mutex_lock(&store->mutex);
  ++store->stats.writes_dropped;
  pthread_mutex_unlock(&store->mutex);
}

bool loom_serve_text_prefix_disk_store_plan_write_pinned(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail, bool pinned,
    uint64_t* out_supersede_id, bool* out_dropped,
    bool* out_already_persisted) {
  if (out_supersede_id) {
    *out_supersede_id = 0;
  }
  if (out_dropped) {
    *out_dropped = false;
  }
  if (out_already_persisted) {
    *out_already_persisted = false;
  }
  if (!store || token_count == 0 || token_count > UINT32_MAX || !tokens ||
      media_digest_count > UINT32_MAX ||
      (media_digest_count > 0 && !media_digests)) {
    return false;
  }
  const uint64_t token_bytes = (uint64_t)token_count * 4ull;
  const uint64_t media_bytes =
      (uint64_t)media_digest_count * LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES;
  if (token_bytes > LOOM_PREFIX_DISK_MAX_META_BYTES ||
      media_bytes > LOOM_PREFIX_DISK_MAX_META_BYTES - token_bytes) {
    return false;
  }
  bool oversized = false;
  if (store->expected_bytes_fn) {
    const iree_host_size_t expected = store->expected_bytes_fn(
        store->expected_bytes_ctx, (uint32_t)token_count);
    uint64_t total_file_bytes = 0;
    if (expected == 0 ||
        !loom_prefix_disk_compute_file_sizes(
            (uint32_t)token_count, (uint32_t)media_digest_count,
            (uint64_t)expected, NULL, &total_file_bytes)) {
      return false;
    }
    oversized = total_file_bytes > store->max_bytes;
  }

  pthread_mutex_lock(&store->mutex);
  if (store->stopping || (!pinned && token_count < store->min_tokens)) {
    pthread_mutex_unlock(&store->mutex);
    return false;
  }

  // Find longest matching persisted (non-removed) OR in-flight ancestor.
  iree_host_size_t best_count = 0;
  bool best_is_persisted = false;
  bool best_tail = false;
  bool best_pinned = false;
  uint64_t best_entry_id = 0;

  for (const loom_prefix_disk_entry_t* e = store->entries_head; e;
       e = e->next) {
    if (e->removed) continue;
    if ((iree_host_size_t)e->token_count > token_count) continue;
    if ((iree_host_size_t)e->token_count <= best_count) continue;
    if (!loom_prefix_disk_media_equal(e->media_digest_count, e->media_digests,
                                      media_digest_count, media_digests)) {
      continue;
    }
    if (!loom_prefix_disk_tokens_prefix_equal(e->token_count, e->tokens,
                                              tokens)) {
      continue;
    }
    best_count = e->token_count;
    best_is_persisted = true;
    best_tail = e->tail;
    best_pinned = e->pinned;
    best_entry_id = e->entry_id;
  }

  // Also check active_write and queued writes.
  if (store->active_write) {
    const loom_prefix_disk_write_job_t* j = store->active_write;
    if ((iree_host_size_t)j->position <= token_count &&
        ((iree_host_size_t)j->position > best_count ||
         ((iree_host_size_t)j->position == best_count && j->pinned &&
          !best_pinned)) &&
        loom_prefix_disk_media_equal(j->media_digest_count, j->media_digests,
                                     media_digest_count, media_digests) &&
        loom_prefix_disk_tokens_prefix_equal(j->position, j->tokens, tokens)) {
      best_count = j->position;
      best_is_persisted = false;
      best_tail = j->tail;
      best_pinned = j->pinned;
      best_entry_id = 0;
    }
  }
  for (const loom_prefix_disk_write_job_t* j = store->write_head; j;
       j = j->next) {
    if ((iree_host_size_t)j->position <= token_count &&
        ((iree_host_size_t)j->position > best_count ||
         ((iree_host_size_t)j->position == best_count && j->pinned &&
          !best_pinned)) &&
        loom_prefix_disk_media_equal(j->media_digest_count, j->media_digests,
                                     media_digest_count, media_digests) &&
        loom_prefix_disk_tokens_prefix_equal(j->position, j->tokens, tokens)) {
      best_count = j->position;
      best_is_persisted = false;
      best_tail = j->tail;
      best_pinned = j->pinned;
      best_entry_id = 0;
    }
  }

  bool result = true;
  if (best_count == token_count && (!pinned || best_pinned)) {
    if (out_already_persisted) {
      *out_already_persisted = true;
    }
    result = false;
  } else if (!pinned && best_count > 0 &&
             (token_count - best_count) < store->min_delta_tokens) {
    result = false;
  } else if (oversized || store->pending_writes >= store->max_pending_writes) {
    if (out_dropped) {
      *out_dropped = true;
    }
    result = false;
  } else if (pinned && best_count == token_count && best_is_persisted &&
             !best_pinned && out_supersede_id) {
    *out_supersede_id = best_entry_id;
  } else if (tail && !pinned && best_is_persisted && best_tail &&
             !best_pinned && out_supersede_id) {
    *out_supersede_id = best_entry_id;
  }

  pthread_mutex_unlock(&store->mutex);
  return result;
}

bool loom_serve_text_prefix_disk_store_plan_write(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail,
    uint64_t* out_supersede_id, bool* out_dropped) {
  return loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, media_digest_count, media_digests, token_count, tokens, tail,
      /*pinned=*/false, out_supersede_id, out_dropped, NULL);
}

bool loom_serve_text_prefix_disk_store_should_persist(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail,
    uint64_t* out_supersede_id) {
  return loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, media_digest_count, media_digests, token_count, tokens, tail,
      /*pinned=*/false, out_supersede_id, NULL, NULL);
}

bool loom_serve_text_prefix_disk_store_enqueue_write_pinned(
    loom_serve_text_prefix_disk_store_t* store, uint32_t position,
    uint32_t source_position, bool tail, bool pinned, uint64_t supersede_id,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    const int32_t* tokens, loom_runtime_snapshot_t* snapshot) {
  if (!store || position == 0 || !tokens || !snapshot ||
      media_digest_count > UINT32_MAX ||
      (media_digest_count > 0 && !media_digests)) {
    return false;
  }

  const uint64_t payload_bytes =
      (uint64_t)loom_runtime_snapshot_size(snapshot);
  uint64_t total_file_bytes = 0;
  if (!loom_prefix_disk_compute_file_sizes(position,
                                           (uint32_t)media_digest_count,
                                           payload_bytes, NULL,
                                           &total_file_bytes)) {
    return false;
  }
  if (store->expected_bytes_fn) {
    const iree_host_size_t expected =
        store->expected_bytes_fn(store->expected_bytes_ctx, position);
    if (expected == 0 || (uint64_t)expected != payload_bytes) {
      return false;
    }
  }

  // Fast check under lock before allocating copies.
  pthread_mutex_lock(&store->mutex);
  if (store->stopping) {
    pthread_mutex_unlock(&store->mutex);
    return false;
  }
  if (total_file_bytes > store->max_bytes ||
      store->pending_writes >= store->max_pending_writes) {
    ++store->stats.writes_dropped;
    pthread_mutex_unlock(&store->mutex);
    return false;
  }
  if (loom_prefix_disk_has_exact_match_locked(
          store, media_digest_count, media_digests, position, tokens,
          /*include_inflight=*/true, /*require_pinned=*/pinned)) {
    pthread_mutex_unlock(&store->mutex);
    return false;
  }
  pthread_mutex_unlock(&store->mutex);

  // Allocate write job and copies outside the store lock.
  loom_prefix_disk_write_job_t* wjob = NULL;
  iree_status_t status = iree_allocator_malloc(store->host_allocator,
                                               sizeof(*wjob), (void**)&wjob);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_clone(
        store->host_allocator,
        iree_make_const_byte_span(tokens, (iree_host_size_t)position *
                                              sizeof(int32_t)),
        (void**)&wjob->tokens);
  }
  if (iree_status_is_ok(status) && media_digest_count > 0) {
    status = iree_allocator_clone(
        store->host_allocator,
        iree_make_const_byte_span(media_digests,
                                  media_digest_count *
                                      LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES),
        (void**)&wjob->media_digests);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    loom_prefix_disk_write_job_free(store->host_allocator, wjob);
    pthread_mutex_lock(&store->mutex);
    ++store->stats.errors;
    pthread_mutex_unlock(&store->mutex);
    return false;
  }

  wjob->position = position;
  wjob->source_position = source_position;
  wjob->tail = pinned ? false : tail;
  wjob->pinned = pinned;
  wjob->supersede_id = supersede_id;
  wjob->media_digest_count = (uint32_t)media_digest_count;
  wjob->payload_bytes = payload_bytes;
  wjob->file_bytes = total_file_bytes;

  // Re-check queue depth and duplicates under lock before committing enqueue.
  pthread_mutex_lock(&store->mutex);
  if (store->stopping) {
    pthread_mutex_unlock(&store->mutex);
    loom_prefix_disk_write_job_free(store->host_allocator, wjob);
    return false;
  }
  if (store->pending_writes >= store->max_pending_writes) {
    ++store->stats.writes_dropped;
    pthread_mutex_unlock(&store->mutex);
    loom_prefix_disk_write_job_free(store->host_allocator, wjob);
    return false;
  }
  if (loom_prefix_disk_has_exact_match_locked(
          store, media_digest_count, media_digests, position, tokens,
          /*include_inflight=*/true, /*require_pinned=*/pinned)) {
    pthread_mutex_unlock(&store->mutex);
    loom_prefix_disk_write_job_free(store->host_allocator, wjob);
    return false;
  }

  loom_runtime_snapshot_retain(snapshot);
  wjob->snapshot = snapshot;
  if (store->write_tail) {
    store->write_tail->next = wjob;
  } else {
    store->write_head = wjob;
  }
  store->write_tail = wjob;
  ++store->pending_writes;
  pthread_cond_signal(&store->work_cv);
  pthread_mutex_unlock(&store->mutex);
  return true;
}

bool loom_serve_text_prefix_disk_store_enqueue_write(
    loom_serve_text_prefix_disk_store_t* store, uint32_t position,
    uint32_t source_position, bool tail, uint64_t supersede_id,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    const int32_t* tokens, loom_runtime_snapshot_t* snapshot) {
  return loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, position, source_position, tail, /*pinned=*/false, supersede_id,
      media_digest_count, media_digests, tokens, snapshot);
}

iree_status_t loom_serve_text_prefix_disk_store_enqueue_read(
    loom_serve_text_prefix_disk_store_t* store, uint64_t entry_id,
    loom_serve_text_prefix_disk_wake_fn_t wake_fn, void* wake_ctx,
    loom_serve_text_prefix_disk_read_t** out_read) {
  if (out_read) *out_read = NULL;
  if (!store || entry_id == 0 || !out_read) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "store, nonzero entry_id, and out_read must be non-null");
  }

  // Allocate read handle and queue node outside store->mutex.
  loom_serve_text_prefix_disk_read_t* read = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(store->host_allocator,
                                             sizeof(*read), (void**)&read));
  read->host_allocator = store->host_allocator;
  if (pthread_mutex_init(&read->mutex, NULL) != 0) {
    iree_allocator_free(store->host_allocator, read);
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "failed to initialize prefix disk read mutex");
  }
  iree_atomic_store(&read->completed, 0, iree_memory_order_relaxed);
  read->ref_count = 2;  // 1 caller + 1 worker.
  read->status = iree_ok_status();
  read->wake_fn = wake_fn;
  read->wake_ctx = wake_ctx;

  loom_prefix_disk_read_job_t* rjob = NULL;
  iree_status_t status = iree_allocator_malloc(store->host_allocator,
                                               sizeof(*rjob), (void**)&rjob);
  if (!iree_status_is_ok(status)) {
    loom_prefix_disk_read_free(read);
    return status;
  }

  pthread_mutex_lock(&store->mutex);
  if (store->stopping) {
    pthread_mutex_unlock(&store->mutex);
    iree_allocator_free(store->host_allocator, rjob);
    loom_prefix_disk_read_free(read);
    return iree_make_status(IREE_STATUS_CANCELLED,
                            "prefix disk store is stopping");
  }
  loom_prefix_disk_entry_t* found = NULL;
  for (loom_prefix_disk_entry_t* e = store->entries_head; e; e = e->next) {
    if (!e->removed && e->entry_id == entry_id) {
      found = e;
      break;
    }
  }
  if (!found) {
    pthread_mutex_unlock(&store->mutex);
    iree_allocator_free(store->host_allocator, rjob);
    loom_prefix_disk_read_free(read);
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "prefix disk entry %" PRIu64 " not found",
                            entry_id);
  }

  // Pin entry BEFORE releasing store->mutex.
  ++found->active_reads;
  rjob->entry = found;
  rjob->read = read;
  if (store->read_tail) {
    store->read_tail->next = rjob;
  } else {
    store->read_head = rjob;
  }
  store->read_tail = rjob;
  pthread_cond_signal(&store->work_cv);
  pthread_mutex_unlock(&store->mutex);

  *out_read = read;
  return iree_ok_status();
}

bool loom_serve_text_prefix_disk_read_is_complete(
    const loom_serve_text_prefix_disk_read_t* read) {
  if (!read) return false;
  return iree_atomic_load((iree_atomic_int32_t*)&read->completed,
                          iree_memory_order_acquire) != 0;
}

iree_status_t loom_serve_text_prefix_disk_read_take_snapshot_pinned(
    loom_serve_text_prefix_disk_read_t* read,
    loom_runtime_snapshot_t** out_snapshot, uint32_t* out_position,
    uint32_t* out_source_position, bool* out_tail, bool* out_pinned) {
  if (out_snapshot) *out_snapshot = NULL;
  if (out_position) *out_position = 0;
  if (out_source_position) *out_source_position = 0;
  if (out_tail) *out_tail = false;
  if (out_pinned) *out_pinned = false;
  if (!read || !out_snapshot) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "read and out_snapshot must be non-null");
  }

  pthread_mutex_lock(&read->mutex);
  if (iree_atomic_load(&read->completed, iree_memory_order_acquire) == 0) {
    pthread_mutex_unlock(&read->mutex);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "prefix disk read has not completed");
  }
  if (read->snapshot_taken) {
    pthread_mutex_unlock(&read->mutex);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "prefix disk read snapshot already taken");
  }
  read->snapshot_taken = true;
  iree_status_t status = read->status;
  read->status = iree_ok_status();
  loom_runtime_snapshot_t* snapshot = read->snapshot;
  read->snapshot = NULL;
  const uint32_t position = read->position;
  const uint32_t source_position = read->source_position;
  const bool tail = read->tail;
  const bool pinned = read->pinned;
  pthread_mutex_unlock(&read->mutex);

  if (iree_status_is_ok(status)) {
    *out_snapshot = snapshot;
    if (out_position) *out_position = position;
    if (out_source_position) *out_source_position = source_position;
    if (out_tail) *out_tail = tail;
    if (out_pinned) *out_pinned = pinned;
  } else {
    loom_runtime_snapshot_release(snapshot);
  }
  return status;
}

iree_status_t loom_serve_text_prefix_disk_read_take_snapshot(
    loom_serve_text_prefix_disk_read_t* read,
    loom_runtime_snapshot_t** out_snapshot, uint32_t* out_position,
    uint32_t* out_source_position, bool* out_tail) {
  return loom_serve_text_prefix_disk_read_take_snapshot_pinned(
      read, out_snapshot, out_position, out_source_position, out_tail, NULL);
}

void loom_serve_text_prefix_disk_read_cancel_and_release(
    loom_serve_text_prefix_disk_read_t* read) {
  if (!read) return;
  pthread_mutex_lock(&read->mutex);
  read->cancelled = true;
  read->wake_fn = NULL;
  read->wake_ctx = NULL;
  loom_runtime_snapshot_t* snapshot = read->snapshot;
  read->snapshot = NULL;
  iree_status_t status = read->status;
  read->status = iree_ok_status();
  bool free_read = (--read->ref_count == 0);
  pthread_mutex_unlock(&read->mutex);

  loom_runtime_snapshot_release(snapshot);
  iree_status_ignore(status);
  if (free_read) {
    loom_prefix_disk_read_free(read);
  }
}

void loom_serve_text_prefix_disk_store_flush_for_test(
    loom_serve_text_prefix_disk_store_t* store) {
  if (!store) return;
  pthread_mutex_lock(&store->mutex);
  while (!store->stopping &&
         (store->read_head != NULL || store->write_head != NULL ||
          store->worker_busy)) {
    pthread_cond_wait(&store->idle_cv, &store->mutex);
  }
  pthread_mutex_unlock(&store->mutex);
}

void loom_serve_text_prefix_disk_store_stats(
    loom_serve_text_prefix_disk_store_t* store,
    loom_serve_text_prefix_disk_stats_t* out_stats) {
  if (!out_stats) return;
  if (!store) {
    memset(out_stats, 0, sizeof(*out_stats));
    return;
  }
  pthread_mutex_lock(&store->mutex);
  *out_stats = store->stats;
  pthread_mutex_unlock(&store->mutex);
}

#else  // defined(IREE_PLATFORM_WINDOWS)

iree_status_t loom_serve_text_prefix_disk_store_create(
    const loom_serve_text_prefix_disk_options_t* options,
    const uint8_t model_fingerprint[LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES],
    loom_serve_text_prefix_disk_expected_bytes_fn_t expected_bytes_fn,
    void* expected_bytes_ctx, iree_allocator_t host_allocator,
    loom_serve_text_prefix_disk_store_t** out_store) {
  (void)options;
  (void)model_fingerprint;
  (void)expected_bytes_fn;
  (void)expected_bytes_ctx;
  (void)host_allocator;
  if (out_store) *out_store = NULL;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "POSIX prefix disk store is unavailable on Windows");
}

void loom_serve_text_prefix_disk_store_destroy(
    loom_serve_text_prefix_disk_store_t* store) {
  (void)store;
}

iree_host_size_t loom_serve_text_prefix_disk_store_min_tokens(
    const loom_serve_text_prefix_disk_store_t* store) {
  (void)store;
  return 0;
}

iree_host_size_t loom_serve_text_prefix_disk_store_min_delta_tokens(
    const loom_serve_text_prefix_disk_store_t* store) {
  (void)store;
  return 0;
}

bool loom_serve_text_prefix_disk_store_find(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens,
    loom_serve_text_prefix_disk_match_t* out_match) {
  (void)store;
  (void)media_digest_count;
  (void)media_digests;
  (void)token_count;
  (void)tokens;
  if (out_match) memset(out_match, 0, sizeof(*out_match));
  return false;
}

void loom_serve_text_prefix_disk_store_record_miss(
    loom_serve_text_prefix_disk_store_t* store) {
  (void)store;
}

void loom_serve_text_prefix_disk_store_record_write_dropped(
    loom_serve_text_prefix_disk_store_t* store) {
  (void)store;
}

bool loom_serve_text_prefix_disk_store_plan_write_pinned(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail, bool pinned,
    uint64_t* out_supersede_id, bool* out_dropped,
    bool* out_already_persisted) {
  (void)store;
  (void)media_digest_count;
  (void)media_digests;
  (void)token_count;
  (void)tokens;
  (void)tail;
  (void)pinned;
  if (out_supersede_id) {
    *out_supersede_id = 0;
  }
  if (out_dropped) {
    *out_dropped = false;
  }
  if (out_already_persisted) {
    *out_already_persisted = false;
  }
  return false;
}

bool loom_serve_text_prefix_disk_store_plan_write(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail,
    uint64_t* out_supersede_id, bool* out_dropped) {
  return loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, media_digest_count, media_digests, token_count, tokens, tail,
      /*pinned=*/false, out_supersede_id, out_dropped, NULL);
}

bool loom_serve_text_prefix_disk_store_should_persist(
    loom_serve_text_prefix_disk_store_t* store,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    iree_host_size_t token_count, const int32_t* tokens, bool tail,
    uint64_t* out_supersede_id) {
  (void)store;
  (void)media_digest_count;
  (void)media_digests;
  (void)token_count;
  (void)tokens;
  (void)tail;
  if (out_supersede_id) *out_supersede_id = 0;
  return false;
}

bool loom_serve_text_prefix_disk_store_enqueue_write_pinned(
    loom_serve_text_prefix_disk_store_t* store, uint32_t position,
    uint32_t source_position, bool tail, bool pinned, uint64_t supersede_id,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    const int32_t* tokens, loom_runtime_snapshot_t* snapshot) {
  (void)store;
  (void)position;
  (void)source_position;
  (void)tail;
  (void)pinned;
  (void)supersede_id;
  (void)media_digest_count;
  (void)media_digests;
  (void)tokens;
  (void)snapshot;
  return false;
}

bool loom_serve_text_prefix_disk_store_enqueue_write(
    loom_serve_text_prefix_disk_store_t* store, uint32_t position,
    uint32_t source_position, bool tail, uint64_t supersede_id,
    iree_host_size_t media_digest_count, const uint8_t* media_digests,
    const int32_t* tokens, loom_runtime_snapshot_t* snapshot) {
  return loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, position, source_position, tail, /*pinned=*/false, supersede_id,
      media_digest_count, media_digests, tokens, snapshot);
}

iree_status_t loom_serve_text_prefix_disk_store_enqueue_read(
    loom_serve_text_prefix_disk_store_t* store, uint64_t entry_id,
    loom_serve_text_prefix_disk_wake_fn_t wake_fn, void* wake_ctx,
    loom_serve_text_prefix_disk_read_t** out_read) {
  (void)store;
  (void)entry_id;
  (void)wake_fn;
  (void)wake_ctx;
  if (out_read) *out_read = NULL;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "POSIX prefix disk store is unavailable on Windows");
}

bool loom_serve_text_prefix_disk_read_is_complete(
    const loom_serve_text_prefix_disk_read_t* read) {
  (void)read;
  return false;
}

iree_status_t loom_serve_text_prefix_disk_read_take_snapshot_pinned(
    loom_serve_text_prefix_disk_read_t* read,
    loom_runtime_snapshot_t** out_snapshot, uint32_t* out_position,
    uint32_t* out_source_position, bool* out_tail, bool* out_pinned) {
  (void)read;
  if (out_snapshot) *out_snapshot = NULL;
  if (out_position) *out_position = 0;
  if (out_source_position) *out_source_position = 0;
  if (out_tail) *out_tail = false;
  if (out_pinned) *out_pinned = false;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "POSIX prefix disk store is unavailable on Windows");
}

iree_status_t loom_serve_text_prefix_disk_read_take_snapshot(
    loom_serve_text_prefix_disk_read_t* read,
    loom_runtime_snapshot_t** out_snapshot, uint32_t* out_position,
    uint32_t* out_source_position, bool* out_tail) {
  return loom_serve_text_prefix_disk_read_take_snapshot_pinned(
      read, out_snapshot, out_position, out_source_position, out_tail, NULL);
}

void loom_serve_text_prefix_disk_read_cancel_and_release(
    loom_serve_text_prefix_disk_read_t* read) {
  (void)read;
}

void loom_serve_text_prefix_disk_store_flush_for_test(
    loom_serve_text_prefix_disk_store_t* store) {
  (void)store;
}

void loom_serve_text_prefix_disk_store_stats(
    loom_serve_text_prefix_disk_store_t* store,
    loom_serve_text_prefix_disk_stats_t* out_stats) {
  (void)store;
  if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
}

#endif  // !defined(IREE_PLATFORM_WINDOWS)
