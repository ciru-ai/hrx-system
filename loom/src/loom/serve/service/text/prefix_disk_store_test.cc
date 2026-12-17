// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/prefix_disk_store.h"

#if !defined(_WIN32)
#include <dirent.h>
#endif
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "loom/runtime/storage/snapshot.h"
#include "loom/util/digest.h"

#if defined(_WIN32)
#include "loom/compat/posix_win32.h"
#endif

namespace {

using Digest = std::array<uint8_t, LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES>;

constexpr size_t kHeaderBytes = 160;

Digest MakeDigest(uint8_t seed) {
  Digest out{};
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<uint8_t>((seed * 37u + i * 13u + 7u) & 0xffu);
  }
  return out;
}

std::string FingerprintSubdirName(const Digest& fp) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(16);
  for (size_t i = 0; i < 8; ++i) {
    out.push_back(kHex[(fp[i] >> 4) & 0xfu]);
    out.push_back(kHex[fp[i] & 0xfu]);
  }
  return out;
}

std::vector<int32_t> MakeTokens(size_t count, int32_t base = 100) {
  std::vector<int32_t> tokens(count);
  for (size_t i = 0; i < count; ++i) {
    tokens[i] = base + static_cast<int32_t>(i);
  }
  return tokens;
}

loom_runtime_snapshot_t* MakeSnapshot(size_t length, uint8_t seed) {
  loom_runtime_snapshot_t* snapshot = nullptr;
  uint8_t* data = nullptr;
  IREE_EXPECT_OK(loom_runtime_snapshot_allocate(
      length, iree_allocator_system(), &snapshot, &data));
  if (snapshot && data) {
    for (size_t i = 0; i < length; ++i) {
      data[i] = static_cast<uint8_t>((seed * 53u + i * 17u + (i >> 8)) & 0xffu);
    }
  }
  return snapshot;
}

void VerifySnapshot(const loom_runtime_snapshot_t* snapshot,
                    size_t expected_length, uint8_t seed) {
  ASSERT_NE(snapshot, nullptr);
  EXPECT_EQ(loom_runtime_snapshot_size(snapshot), expected_length);
  iree_const_byte_span_t span = loom_runtime_snapshot_const_data(snapshot);
  ASSERT_EQ(span.data_length, expected_length);
  for (size_t i = 0; i < expected_length; ++i) {
    uint8_t expected =
        static_cast<uint8_t>((seed * 53u + i * 17u + (i >> 8)) & 0xffu);
    ASSERT_EQ(span.data[i], expected) << "mismatch at byte " << i;
  }
}

iree_host_size_t ScaledExpectedBytes(void* user_data, uint32_t position) {
  const iree_host_size_t bytes_per_token =
      *static_cast<const iree_host_size_t*>(user_data);
  return static_cast<iree_host_size_t>(position) * bytes_per_token;
}

std::vector<std::string> ListDirectoryEntries(const std::string& dir_path) {
  std::vector<std::string> names;
  DIR* dir = opendir(dir_path.c_str());
  if (!dir) return names;
  while (struct dirent* entry = readdir(dir)) {
    if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
      continue;
    }
    names.emplace_back(entry->d_name);
  }
  closedir(dir);
  std::sort(names.begin(), names.end());
  return names;
}

void RemoveTree(const std::string& path) {
#if defined(_WIN32)
  const DWORD attrs = GetFileAttributesA(path.c_str());
  if (attrs == INVALID_FILE_ATTRIBUTES) return;
  if (attrs & FILE_ATTRIBUTE_DIRECTORY) {
    DIR* dir = opendir(path.c_str());
    if (dir) {
      while (struct dirent* entry = readdir(dir)) {
        if (strcmp(entry->d_name, ".") == 0 ||
            strcmp(entry->d_name, "..") == 0) {
          continue;
        }
        RemoveTree(path + "\\" + entry->d_name);
      }
      closedir(dir);
    }
    SetFileAttributesA(path.c_str(), FILE_ATTRIBUTE_NORMAL);
    RemoveDirectoryA(path.c_str());
  } else {
    SetFileAttributesA(path.c_str(), FILE_ATTRIBUTE_NORMAL);
    DeleteFileA(path.c_str());
  }
#else
  struct stat st {};
  if (lstat(path.c_str(), &st) != 0) return;
  if (S_ISDIR(st.st_mode)) {
    chmod(path.c_str(), 0755);
    DIR* dir = opendir(path.c_str());
    if (dir) {
      while (struct dirent* entry = readdir(dir)) {
        if (strcmp(entry->d_name, ".") == 0 ||
            strcmp(entry->d_name, "..") == 0) {
          continue;
        }
        RemoveTree(path + "/" + entry->d_name);
      }
      closedir(dir);
    }
    rmdir(path.c_str());
  } else {
    unlink(path.c_str());
  }
#endif
}

class TempDir {
 public:
  explicit TempDir(const char* stem)
      : path_(iree::testing::MakeTempFilePath(stem)) {
    EXPECT_EQ(mkdir(path_.c_str(), 0755), 0) << strerror(errno);
  }
  ~TempDir() { RemoveTree(path_); }

  const std::string& path() const { return path_; }
  iree_string_view_t view() const {
    return iree_make_string_view(path_.data(), path_.size());
  }

 private:
  std::string path_;
};

std::vector<uint8_t> ReadWholeFile(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  EXPECT_GE(fd, 0) << path << ": " << strerror(errno);
  if (fd < 0) return {};
  struct stat st {};
  EXPECT_EQ(fstat(fd, &st), 0);
  std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
  size_t off = 0;
  while (off < buf.size()) {
    ssize_t n = pread(fd, buf.data() + off, buf.size() - off,
                      static_cast<off_t>(off));
    EXPECT_GT(n, 0);
    if (n <= 0) break;
    off += static_cast<size_t>(n);
  }
  close(fd);
  return buf;
}

void WriteWholeFile(const std::string& path, const uint8_t* data, size_t size) {
  int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  ASSERT_GE(fd, 0) << path << ": " << strerror(errno);
  size_t off = 0;
  while (off < size) {
    ssize_t n = write(fd, data + off, size - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
  ASSERT_EQ(close(fd), 0);
}

struct WakeLatch {
  std::mutex mutex;
  std::condition_variable cv;
  int count = 0;

  static void Notify(void* user_data) {
    auto* self = static_cast<WakeLatch*>(user_data);
    std::lock_guard<std::mutex> lock(self->mutex);
    ++self->count;
    self->cv.notify_all();
  }

  void WaitForCount(int target) {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&] { return count >= target; });
  }
};

TEST(PrefixDiskStoreTest, RoundTripPersistsAcrossStoreRestart) {
  TempDir dir("prefix_disk_roundtrip");
  const Digest fp = MakeDigest(1);
  const iree_host_size_t bytes_per_token = 64;

  loom_serve_text_prefix_disk_options_t defaults =
      loom_serve_text_prefix_disk_options_default();
  EXPECT_TRUE(iree_string_view_is_empty(defaults.directory));
  EXPECT_EQ(defaults.max_bytes, LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_BYTES);
  EXPECT_EQ(defaults.min_tokens,
            LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_TOKENS);
  EXPECT_EQ(defaults.min_delta_tokens,
            LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MIN_DELTA_TOKENS);
  EXPECT_EQ(defaults.max_pending_writes,
            LOOM_SERVE_TEXT_PREFIX_DISK_DEFAULT_MAX_PENDING_WRITES);

  loom_serve_text_prefix_disk_options_t options = defaults;
  options.directory = dir.view();
  options.max_bytes = 0;           // Defaults to 64 GiB.
  options.max_pending_writes = 0;  // Defaults to 4.
  options.min_tokens = 4;
  options.min_delta_tokens = 2;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), ScaledExpectedBytes,
      const_cast<iree_host_size_t*>(&bytes_per_token), iree_allocator_system(),
      &store));
  ASSERT_NE(store, nullptr);
  EXPECT_EQ(loom_serve_text_prefix_disk_store_min_tokens(store), 4u);
  EXPECT_EQ(loom_serve_text_prefix_disk_store_min_delta_tokens(store), 2u);

  const std::vector<int32_t> tokens = MakeTokens(8, 500);
  const Digest media[2] = {MakeDigest(11), MakeDigest(22)};
  const size_t payload_bytes = 8 * bytes_per_token;
  loom_runtime_snapshot_t* snap = MakeSnapshot(payload_bytes, 42);
  ASSERT_NE(snap, nullptr);

  uint64_t supersede_id = 999;
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_should_persist(
      store, 2, media[0].data(), tokens.size(), tokens.data(), /*tail=*/true,
      &supersede_id));
  EXPECT_EQ(supersede_id, 0u);

  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, /*position=*/8, /*source_position=*/6, /*tail=*/true,
      /*supersede_id=*/0, 2, media[0].data(), tokens.data(), snap));
  loom_runtime_snapshot_release(snap);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  const uint64_t expected_file_bytes =
      kHeaderBytes + 8u * sizeof(int32_t) +
      2u * LOOM_SERVE_TEXT_PREFIX_DISK_DIGEST_BYTES + payload_bytes;
  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.writes, 1u);
  EXPECT_EQ(stats.write_bytes, payload_bytes);
  EXPECT_EQ(stats.writes_dropped, 0u);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_EQ(stats.stored_bytes, expected_file_bytes);
  EXPECT_EQ(stats.errors, 0u);
  EXPECT_EQ(stats.hits, 0u);
  EXPECT_EQ(stats.misses, 0u);

  loom_serve_text_prefix_disk_store_destroy(store);
  store = nullptr;

  // Recreate store against the same directory and verify reload + async read.
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), ScaledExpectedBytes,
      const_cast<iree_host_size_t*>(&bytes_per_token), iree_allocator_system(),
      &store));
  ASSERT_NE(store, nullptr);

  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_EQ(stats.stored_bytes, expected_file_bytes);
  EXPECT_EQ(stats.errors, 0u);
  EXPECT_EQ(stats.hits, 0u);
  EXPECT_EQ(stats.misses, 0u);

  std::vector<int32_t> query = MakeTokens(10, 500);
  loom_serve_text_prefix_disk_match_t match = {};
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(
      store, 2, media[0].data(), query.size(), query.data(), &match));
  EXPECT_TRUE(match.found);
  EXPECT_NE(match.entry_id, 0u);
  EXPECT_EQ(match.position, 8u);
  EXPECT_EQ(match.source_position, 6u);
  EXPECT_TRUE(match.tail);

  // Pure lookup must not touch hit/miss counters.
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.hits, 0u);
  EXPECT_EQ(stats.misses, 0u);

  loom_serve_text_prefix_disk_store_record_miss(store);
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.misses, 1u);

  WakeLatch latch;
  loom_serve_text_prefix_disk_read_t* read = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
      store, match.entry_id, WakeLatch::Notify, &latch, &read));
  ASSERT_NE(read, nullptr);
  latch.WaitForCount(1);
  EXPECT_TRUE(loom_serve_text_prefix_disk_read_is_complete(read));

  loom_runtime_snapshot_t* loaded = nullptr;
  uint32_t loaded_pos = 0;
  uint32_t loaded_source_pos = 0;
  bool loaded_tail = false;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_read_take_snapshot(
      read, &loaded, &loaded_pos, &loaded_source_pos, &loaded_tail));
  EXPECT_EQ(loaded_pos, 8u);
  EXPECT_EQ(loaded_source_pos, 6u);
  EXPECT_TRUE(loaded_tail);
  VerifySnapshot(loaded, payload_bytes, 42);
  loom_runtime_snapshot_release(loaded);

  // Second take must fail cleanly.
  loom_runtime_snapshot_t* second = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_serve_text_prefix_disk_read_take_snapshot(
                            read, &second, nullptr, nullptr, nullptr));
  EXPECT_EQ(second, nullptr);

  loom_serve_text_prefix_disk_read_cancel_and_release(read);

  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.hits, 1u);
  EXPECT_EQ(stats.read_bytes, payload_bytes);
  EXPECT_EQ(stats.misses, 1u);
  EXPECT_EQ(stats.errors, 0u);

  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest, LongestStrictPrefixMatchAndMediaIsolation) {
  TempDir dir("prefix_disk_match");
  const Digest fp = MakeDigest(2);
  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;
  options.max_pending_writes = 8;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::vector<int32_t> base = MakeTokens(16, 100);
  auto persist = [&](uint32_t pos, size_t media_count, const uint8_t* media,
                     uint8_t seed) {
    loom_runtime_snapshot_t* snap = MakeSnapshot(128, seed);
    ASSERT_NE(snap, nullptr);
    EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
        store, pos, pos, /*tail=*/false, 0, media_count, media, base.data(),
        snap));
    loom_runtime_snapshot_release(snap);
  };

  const Digest m1 = MakeDigest(31);
  const Digest m2 = MakeDigest(32);
  const Digest m3 = MakeDigest(33);
  const Digest m12[2] = {m1, m2};
  const Digest m21[2] = {m2, m1};

  persist(4, 0, nullptr, 1);
  persist(8, 0, nullptr, 2);
  persist(12, 0, nullptr, 3);
  persist(8, 1, m1.data(), 4);
  persist(8, 2, m12[0].data(), 5);
  persist(8, 2, m21[0].data(), 6);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_match_t match = {};
  // Exact length 4 is NOT a strict prefix.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 4,
                                                      base.data(), &match));
  EXPECT_FALSE(match.found);

  // Length 5 -> strict prefix 4.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     base.data(), &match));
  EXPECT_EQ(match.position, 4u);

  // Length 8 -> strict prefix 4 (not 8!).
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 8,
                                                     base.data(), &match));
  EXPECT_EQ(match.position, 4u);

  // Length 9 -> strict prefix 8.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 9,
                                                     base.data(), &match));
  EXPECT_EQ(match.position, 8u);

  // Length 16 -> longest strict prefix 12.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 16,
                                                     base.data(), &match));
  EXPECT_EQ(match.position, 12u);

  // Diverged at index 5 -> matches 4 only.
  std::vector<int32_t> diverged = base;
  diverged[5] ^= 0x55;
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(
      store, 0, nullptr, diverged.size(), diverged.data(), &match));
  EXPECT_EQ(match.position, 4u);

  // Diverged at index 0 -> no match.
  diverged[0] ^= 0x55;
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(
      store, 0, nullptr, diverged.size(), diverged.data(), &match));

  // Media isolation: [m1], [m1, m2], [m2, m1] are distinct.
  loom_serve_text_prefix_disk_match_t match_m1 = {};
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(
      store, 1, m1.data(), 16, base.data(), &match_m1));
  EXPECT_EQ(match_m1.position, 8u);

  loom_serve_text_prefix_disk_match_t match_m12 = {};
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(
      store, 2, m12[0].data(), 16, base.data(), &match_m12));
  EXPECT_EQ(match_m12.position, 8u);

  loom_serve_text_prefix_disk_match_t match_m21 = {};
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(
      store, 2, m21[0].data(), 16, base.data(), &match_m21));
  EXPECT_EQ(match_m21.position, 8u);
  EXPECT_NE(match_m12.entry_id, match_m21.entry_id);
  EXPECT_NE(match_m1.entry_id, match_m12.entry_id);

  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(
      store, 1, m3.data(), 16, base.data(), &match));

  loom_serve_text_prefix_disk_store_destroy(store);

  // Reopen with higher min_tokens = 8: length-4 entry must not be matched.
  options.min_tokens = 8;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 6,
                                                      base.data(), &match));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 9,
                                                     base.data(), &match));
  EXPECT_EQ(match.position, 8u);
  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest, ModelFingerprintIsolatesSubdirectories) {
  TempDir dir("prefix_disk_fp");
  const Digest fp_a = MakeDigest(10);
  const Digest fp_b = MakeDigest(20);

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;
  options.max_pending_writes = 8;

  loom_serve_text_prefix_disk_store_t* store_a = nullptr;
  loom_serve_text_prefix_disk_store_t* store_b = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp_a.data(), nullptr, nullptr, iree_allocator_system(),
      &store_a));
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp_b.data(), nullptr, nullptr, iree_allocator_system(),
      &store_b));

  const std::vector<int32_t> tokens = MakeTokens(10, 1);
  loom_runtime_snapshot_t* snap = MakeSnapshot(256, 7);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store_a, 8, 8, /*tail=*/false, 0, 0, nullptr, tokens.data(), snap));
  loom_runtime_snapshot_release(snap);
  loom_serve_text_prefix_disk_store_flush_for_test(store_a);

  std::vector<std::string> subdirs = ListDirectoryEntries(dir.path());
  ASSERT_EQ(subdirs.size(), 2u);
  EXPECT_NE(std::find(subdirs.begin(), subdirs.end(),
                      FingerprintSubdirName(fp_a)),
            subdirs.end());
  EXPECT_NE(std::find(subdirs.begin(), subdirs.end(),
                      FingerprintSubdirName(fp_b)),
            subdirs.end());

  loom_serve_text_prefix_disk_match_t match = {};
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(
      store_a, 0, nullptr, tokens.size(), tokens.data(), &match));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(
      store_b, 0, nullptr, tokens.size(), tokens.data(), &match));

  loom_serve_text_prefix_disk_store_destroy(store_a);
  loom_serve_text_prefix_disk_store_destroy(store_b);

  // Reopen store B -> still sees zero entries; store A's files remain intact.
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp_b.data(), nullptr, nullptr, iree_allocator_system(),
      &store_b));
  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store_b, &stats);
  EXPECT_EQ(stats.entry_count, 0u);
  loom_serve_text_prefix_disk_store_destroy(store_b);

  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp_a.data(), nullptr, nullptr, iree_allocator_system(),
      &store_a));
  loom_serve_text_prefix_disk_store_stats(store_a, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  loom_serve_text_prefix_disk_store_destroy(store_a);
}

TEST(PrefixDiskStoreTest, MinTokensMinDeltaAndTailReplacement) {
  TempDir dir("prefix_disk_tail");
  const Digest fp = MakeDigest(3);
  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 8;
  options.min_delta_tokens = 4;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);
  const std::vector<int32_t> tokens = MakeTokens(24, 10);

  uint64_t supersede_id = 123;
  // Below min_tokens rejected even for tail.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 7, tokens.data(), /*tail=*/false, &supersede_id));
  EXPECT_EQ(supersede_id, 0u);
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 7, tokens.data(), /*tail=*/true, &supersede_id));

  // Persist initial 8-token tail entry.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 8, tokens.data(), /*tail=*/true, &supersede_id));
  EXPECT_EQ(supersede_id, 0u);
  loom_runtime_snapshot_t* snap8 = MakeSnapshot(256, 8);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 8, 8, /*tail=*/true, 0, 0, nullptr, tokens.data(), snap8));
  loom_runtime_snapshot_release(snap8);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_match_t match8 = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 9,
                                                     tokens.data(), &match8));
  const uint64_t id_8 = match8.entry_id;
  ASSERT_EQ(ListDirectoryEntries(model_dir).size(), 1u);

  // Exact duplicate rejected.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 8, tokens.data(), /*tail=*/true, &supersede_id));

  // Small follow-up (< 8 + 4) throttled even for tail=true.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 10, tokens.data(), /*tail=*/false, &supersede_id));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 11, tokens.data(), /*tail=*/true, &supersede_id));

  // Non-tail at 12 is allowed with supersede_id == 0.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 12, tokens.data(), /*tail=*/false, &supersede_id));
  EXPECT_EQ(supersede_id, 0u);

  // Tail at 12 supersedes persisted tail ancestor id_8.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 12, tokens.data(), /*tail=*/true, &supersede_id));
  EXPECT_EQ(supersede_id, id_8);

  loom_runtime_snapshot_t* snap12 = MakeSnapshot(384, 12);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 12, 12, /*tail=*/true, supersede_id, 0, nullptr, tokens.data(),
      snap12));
  loom_runtime_snapshot_release(snap12);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  // Old 8-token tail file must be unlinked and replaced by the 12-token file.
  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_EQ(ListDirectoryEntries(model_dir).size(), 1u);

  loom_serve_text_prefix_disk_read_t* missing_read = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_serve_text_prefix_disk_store_enqueue_read(
                            store, id_8, nullptr, nullptr, &missing_read));
  EXPECT_EQ(missing_read, nullptr);

  loom_serve_text_prefix_disk_match_t match = {};
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 10,
                                                      tokens.data(), &match));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 16,
                                                     tokens.data(), &match));
  EXPECT_EQ(match.position, 12u);

  // Persist a non-tail descendant at 16 -> does NOT supersede 12, and a later
  // tail at 20 sees non-tail ancestor 16 so supersede_id must be 0.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 16, tokens.data(), /*tail=*/false, &supersede_id));
  EXPECT_EQ(supersede_id, 0u);
  loom_runtime_snapshot_t* snap16 = MakeSnapshot(512, 16);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 16, 16, /*tail=*/false, 0, 0, nullptr, tokens.data(), snap16));
  loom_runtime_snapshot_release(snap16);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  EXPECT_TRUE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 20, tokens.data(), /*tail=*/true, &supersede_id));
  EXPECT_EQ(supersede_id, 0u);

  // Verify in-flight ancestor throttling and exact in-flight deduplication:
  // enqueue a large 20-token write and immediately test should_persist for 20
  // and 22 tokens (22 < 20 + 4) before flushing.
  loom_runtime_snapshot_t* snap20 = MakeSnapshot(512u * 1024u, 20);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 20, 20, /*tail=*/true, 0, 0, nullptr, tokens.data(), snap20));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 20, tokens.data(), /*tail=*/true, &supersede_id));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 22, tokens.data(), /*tail=*/true, &supersede_id));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 20, 20, /*tail=*/true, 0, 0, nullptr, tokens.data(), snap20));
  loom_runtime_snapshot_release(snap20);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest, LruEvictionRespectsMaxBytesAndPinnedActiveReads) {
  TempDir dir("prefix_disk_lru");
  const Digest fp = MakeDigest(4);
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);
  // Each 4-token entry with 1024B payload has total file size:
  // 160 + 4*4 + 1024 = 1200 bytes.
  const size_t payload_bytes = 1024;
  const uint64_t entry_file_bytes =
      kHeaderBytes + 4u * sizeof(int32_t) + payload_bytes;

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;
  options.max_pending_writes = 8;
  options.max_bytes = entry_file_bytes * 2 + 64;  // Fits 2 entries, not 3.

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::vector<int32_t> t1 = MakeTokens(5, 1000);
  const std::vector<int32_t> t2 = MakeTokens(5, 2000);
  const std::vector<int32_t> t3 = MakeTokens(5, 3000);

  // Oversized single entry (> max_bytes) dropped cleanly.
  loom_runtime_snapshot_t* oversized =
      MakeSnapshot(options.max_bytes + 128, 99);
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t1.data(), oversized));
  loom_runtime_snapshot_release(oversized);

  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.writes_dropped, 1u);
  EXPECT_EQ(stats.entry_count, 0u);

  // Write E1 and E2 (both fit).
  loom_runtime_snapshot_t* s1 = MakeSnapshot(payload_bytes, 1);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t1.data(), s1));
  loom_runtime_snapshot_release(s1);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_runtime_snapshot_t* s2 = MakeSnapshot(payload_bytes, 2);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t2.data(), s2));
  loom_runtime_snapshot_release(s2);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  // Touch E1 via a read so E2 becomes the LRU victim.
  loom_serve_text_prefix_disk_match_t m1 = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t1.data(), &m1));
  WakeLatch latch;
  loom_serve_text_prefix_disk_read_t* r1 = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
      store, m1.entry_id, WakeLatch::Notify, &latch, &r1));
  latch.WaitForCount(1);
  loom_runtime_snapshot_t* loaded1 = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_read_take_snapshot(
      r1, &loaded1, nullptr, nullptr, nullptr));
  VerifySnapshot(loaded1, payload_bytes, 1);
  loom_runtime_snapshot_release(loaded1);
  loom_serve_text_prefix_disk_read_cancel_and_release(r1);

  // Write E3 -> must evict E2 (oldest LRU), keeping E1 and E3.
  loom_runtime_snapshot_t* s3 = MakeSnapshot(payload_bytes, 3);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t3.data(), s3));
  loom_runtime_snapshot_release(s3);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 2u);
  EXPECT_EQ(stats.stored_bytes, entry_file_bytes * 2);
  EXPECT_EQ(stats.evictions, 1u);
  EXPECT_EQ(ListDirectoryEntries(model_dir).size(), 2u);

  loom_serve_text_prefix_disk_match_t match = {};
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t1.data(), &match));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                      t2.data(), &match));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t3.data(), &match));
  loom_serve_text_prefix_disk_store_destroy(store);

  // Startup reload eviction with tight max_bytes fitting only 1 entry:
  // E1 (older created_ns) evicted, E3 (newer created_ns) retained.
  options.max_bytes = entry_file_bytes + 32;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_EQ(stats.stored_bytes, entry_file_bytes);
  EXPECT_EQ(stats.evictions, 1u);
  EXPECT_EQ(ListDirectoryEntries(model_dir).size(), 1u);
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                      t1.data(), &match));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t3.data(), &match));
  loom_serve_text_prefix_disk_store_destroy(store);

  // Pinned active reads under eviction pressure: max_bytes fits only 1 large
  // entry. Enqueue write of a new branch and immediately enqueue reads of the
  // existing entry; every accepted read must succeed with exact bytes and the
  // retired entry's file must be unlinked once active_reads drains.
  TempDir pin_dir("prefix_disk_pin");
  const size_t big_payload = 256u * 1024u;
  const uint64_t big_file_bytes =
      kHeaderBytes + 4u * sizeof(int32_t) + big_payload;
  options.directory = pin_dir.view();
  options.max_bytes = big_file_bytes + 64;
  options.max_pending_writes = 8;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  std::vector<int32_t> prev_tokens = MakeTokens(5, 10000);
  loom_runtime_snapshot_t* init_snap = MakeSnapshot(big_payload, 1);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, prev_tokens.data(), init_snap));
  loom_runtime_snapshot_release(init_snap);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  for (int iter = 0; iter < 12; ++iter) {
    loom_serve_text_prefix_disk_match_t cur = {};
    ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(
        store, 0, nullptr, 5, prev_tokens.data(), &cur));
    const uint8_t prev_seed = static_cast<uint8_t>(iter + 1);
    const uint8_t next_seed = static_cast<uint8_t>(iter + 2);
    std::vector<int32_t> next_tokens = MakeTokens(5, 10000 + (iter + 1) * 100);

    // Enqueue eviction-triggering write first, then immediately enqueue read of
    // the previous entry so active_reads pins it across potential eviction.
    loom_runtime_snapshot_t* next_snap = MakeSnapshot(big_payload, next_seed);
    ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
        store, 4, 4, false, 0, 0, nullptr, next_tokens.data(), next_snap));
    loom_runtime_snapshot_release(next_snap);

    WakeLatch read_latch;
    loom_serve_text_prefix_disk_read_t* pinned_read = nullptr;
    iree_status_t read_status = loom_serve_text_prefix_disk_store_enqueue_read(
        store, cur.entry_id, WakeLatch::Notify, &read_latch, &pinned_read);
    if (iree_status_is_ok(read_status)) {
      read_latch.WaitForCount(1);
      loom_runtime_snapshot_t* got = nullptr;
      IREE_ASSERT_OK(loom_serve_text_prefix_disk_read_take_snapshot(
          pinned_read, &got, nullptr, nullptr, nullptr));
      VerifySnapshot(got, big_payload, prev_seed);
      loom_runtime_snapshot_release(got);
      loom_serve_text_prefix_disk_read_cancel_and_release(pinned_read);
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, read_status);
    }
    loom_serve_text_prefix_disk_store_flush_for_test(store);
    prev_tokens = std::move(next_tokens);
  }

  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_LE(stats.stored_bytes, options.max_bytes);
  EXPECT_EQ(stats.errors, 0u);
  EXPECT_EQ(ListDirectoryEntries(pin_dir.path() + "/" +
                                 FingerprintSubdirName(fp))
                .size(),
            1u);
  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest,
     CorruptionTruncatedStaleTmpAndPayloadTamperHandledSafely) {
  TempDir dir("prefix_disk_corrupt");
  const Digest fp = MakeDigest(5);
  const iree_host_size_t bytes_per_token = 64;
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;
  options.max_pending_writes = 8;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), ScaledExpectedBytes,
      const_cast<iree_host_size_t*>(&bytes_per_token), iree_allocator_system(),
      &store));

  const std::vector<int32_t> tokens = MakeTokens(6, 77);
  loom_runtime_snapshot_t* snap = MakeSnapshot(4 * bytes_per_token, 77);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, tokens.data(), snap));
  loom_runtime_snapshot_release(snap);
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  loom_serve_text_prefix_disk_store_destroy(store);

  std::vector<std::string> files = ListDirectoryEntries(model_dir);
  ASSERT_EQ(files.size(), 1u);
  const std::string good_file = files[0];
  const std::string good_path = model_dir + "/" + good_file;
  const std::vector<uint8_t> good_bytes = ReadWholeFile(good_path);
  ASSERT_EQ(good_bytes.size(),
            kHeaderBytes + 4u * sizeof(int32_t) + 4u * bytes_per_token);

  // 1. Stale temp file.
  WriteWholeFile(model_dir + "/.tmp-12345-99.loomkv", good_bytes.data(),
                 good_bytes.size());

  // 2. Bad magic.
  {
    auto bad = good_bytes;
    memcpy(bad.data(), "BADMAGIC", 8);
    WriteWholeFile(model_dir + "/0000000000000002.loomkv", bad.data(),
                   bad.size());
  }
  // 3. Wrong version.
  {
    auto bad = good_bytes;
    iree_unaligned_store_le_u32(bad.data() + 8, 2u);
    WriteWholeFile(model_dir + "/0000000000000003.loomkv", bad.data(),
                   bad.size());
  }
  // 4. Unknown flags bit (bit 2, with recomputed valid metadata_sha256 so the
  // unknown-flags check itself rejects the file).
  {
    auto bad = good_bytes;
    iree_unaligned_store_le_u32(bad.data() + 12, 4u);
    loom_sha256_state_t sha;
    loom_sha256_initialize(&sha);
    loom_sha256_update(&sha, iree_make_const_byte_span(bad.data(), 96));
    loom_sha256_update(
        &sha, iree_make_const_byte_span(bad.data() + kHeaderBytes, 16));
    loom_sha256_t meta_digest;
    loom_sha256_finalize(&sha, &meta_digest);
    memcpy(bad.data() + 96, meta_digest.bytes, 32);
    WriteWholeFile(model_dir + "/0000000000000004.loomkv", bad.data(),
                   bad.size());
  }
  // 5. Non-zero reserved byte.
  {
    auto bad = good_bytes;
    bad[50] = 1;
    WriteWholeFile(model_dir + "/0000000000000005.loomkv", bad.data(),
                   bad.size());
  }
  // 6. Wrong model fingerprint.
  {
    auto bad = good_bytes;
    bad[64] ^= 0xff;
    WriteWholeFile(model_dir + "/0000000000000006.loomkv", bad.data(),
                   bad.size());
  }
  // 7. Bad metadata_sha256 (tampered token byte).
  {
    auto bad = good_bytes;
    bad[kHeaderBytes] ^= 0x01;
    WriteWholeFile(model_dir + "/0000000000000007.loomkv", bad.data(),
                   bad.size());
  }
  // 8. Truncated file (header only).
  {
    WriteWholeFile(model_dir + "/0000000000000008.loomkv", good_bytes.data(),
                   kHeaderBytes);
  }
  // 9. Valid header & metadata_sha256, but wrong payload_bytes for
  // expected_bytes_fn (128 instead of 256).
  {
    auto bad = good_bytes;
    const uint64_t wrong_payload = 128;
    bad.resize(kHeaderBytes + 4u * sizeof(int32_t) + wrong_payload);
    iree_unaligned_store_le_u64(bad.data() + 32, wrong_payload);
    loom_sha256_state_t sha;
    loom_sha256_initialize(&sha);
    loom_sha256_update(&sha, iree_make_const_byte_span(bad.data(), 96));
    loom_sha256_update(
        &sha, iree_make_const_byte_span(bad.data() + kHeaderBytes, 16));
    loom_sha256_t meta_digest;
    loom_sha256_finalize(&sha, &meta_digest);
    memcpy(bad.data() + 96, meta_digest.bytes, 32);
    WriteWholeFile(model_dir + "/0000000000000009.loomkv", bad.data(),
                   bad.size());
  }
  // 10. Non-hex filename.
  {
    WriteWholeFile(model_dir + "/not_a_hex_id.loomkv", good_bytes.data(),
                   good_bytes.size());
  }
  // 11. token_count != position.
  {
    auto bad = good_bytes;
    iree_unaligned_store_le_u32(bad.data() + 24, 3u);
    WriteWholeFile(model_dir + "/000000000000000a.loomkv", bad.data(),
                   bad.size());
  }
  // 12. Valid duplicate with older created_ns (must be deduplicated cleanly
  // without incrementing errors, keeping good_file).
  {
    auto dup = good_bytes;
    const uint64_t orig_created = iree_unaligned_load_le_u64(dup.data() + 40);
    ASSERT_GT(orig_created, 1u);
    iree_unaligned_store_le_u64(dup.data() + 40, orig_created - 1u);
    loom_sha256_state_t sha;
    loom_sha256_initialize(&sha);
    loom_sha256_update(&sha, iree_make_const_byte_span(dup.data(), 96));
    loom_sha256_update(
        &sha, iree_make_const_byte_span(dup.data() + kHeaderBytes, 16));
    loom_sha256_t meta_digest;
    loom_sha256_finalize(&sha, &meta_digest);
    memcpy(dup.data() + 96, meta_digest.bytes, 32);
    WriteWholeFile(model_dir + "/000000000000000b.loomkv", dup.data(),
                   dup.size());
  }

  // Reopen: all 10 corrupt files + stale .tmp-* + older duplicate must be
  // removed, and only good_file survives.
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), ScaledExpectedBytes,
      const_cast<iree_host_size_t*>(&bytes_per_token), iree_allocator_system(),
      &store));

  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_EQ(stats.errors, 10u);
  files = ListDirectoryEntries(model_dir);
  ASSERT_EQ(files.size(), 1u);
  EXPECT_EQ(files[0], good_file);

  // Tamper 1 bit in the live entry's payload on disk and read it.
  {
    auto tampered = good_bytes;
    tampered.back() ^= 0x01;
    WriteWholeFile(good_path, tampered.data(), tampered.size());
  }

  loom_serve_text_prefix_disk_match_t match = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(
      store, 0, nullptr, tokens.size(), tokens.data(), &match));

  WakeLatch latch;
  loom_serve_text_prefix_disk_read_t* read = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
      store, match.entry_id, WakeLatch::Notify, &latch, &read));
  latch.WaitForCount(1);

  loom_runtime_snapshot_t* bad_snap = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        loom_serve_text_prefix_disk_read_take_snapshot(
                            read, &bad_snap, nullptr, nullptr, nullptr));
  EXPECT_EQ(bad_snap, nullptr);
  loom_serve_text_prefix_disk_read_cancel_and_release(read);

  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.errors, 11u);
  EXPECT_EQ(stats.entry_count, 0u);
  EXPECT_EQ(stats.stored_bytes, 0u);
  EXPECT_TRUE(ListDirectoryEntries(model_dir).empty());
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(
      store, 0, nullptr, tokens.size(), tokens.data(), &match));

  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest,
     PriorityReadsPreemptPendingWritesAndBoundedWriteQueueDropsCleanly) {
  TempDir dir("prefix_disk_queue");
  const Digest fp = MakeDigest(6);

  // Part A: bounded write queue drops excess writes cleanly without blocking.
  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;
  options.max_pending_writes = 2;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const size_t large_payload = 1024u * 1024u;  // 1 MiB
  // Pre-allocate snapshots and token buffers before enqueueing so the enqueue
  // loop exercises pure queue backpressure without per-iteration fill latency.
  constexpr int kBurstWrites = 16;
  std::vector<std::vector<int32_t>> burst_tokens;
  std::vector<loom_runtime_snapshot_t*> burst_snaps;
  burst_tokens.reserve(kBurstWrites);
  burst_snaps.reserve(kBurstWrites);
  for (int i = 0; i < kBurstWrites; ++i) {
    burst_tokens.push_back(MakeTokens(4, 10000 + i * 10));
    burst_snaps.push_back(
        MakeSnapshot(large_payload, static_cast<uint8_t>(i + 1)));
  }

  uint64_t accepted = 0;
  uint64_t dropped = 0;
  for (int i = 0; i < kBurstWrites; ++i) {
    if (loom_serve_text_prefix_disk_store_enqueue_write(
            store, 4, 4, false, 0, 0, nullptr, burst_tokens[i].data(),
            burst_snaps[i])) {
      ++accepted;
    } else {
      ++dropped;
    }
  }
  for (auto* snap : burst_snaps) {
    loom_runtime_snapshot_release(snap);
  }
  EXPECT_GT(accepted, 0u);
  EXPECT_GT(dropped, 0u);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.writes, accepted);
  EXPECT_EQ(stats.writes_dropped, dropped);
  EXPECT_EQ(stats.entry_count, accepted);
  EXPECT_EQ(stats.errors, 0u);
  loom_serve_text_prefix_disk_store_destroy(store);

  // Part B: priority read preempts pending writes.
  TempDir prio_dir("prefix_disk_prio");
  options.directory = prio_dir.view();
  options.max_pending_writes = 8;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::vector<int32_t> target_tokens = MakeTokens(6, 42);
  const size_t small_payload = 4096;
  loom_runtime_snapshot_t* target_snap = MakeSnapshot(small_payload, 42);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, target_tokens.data(), target_snap));
  loom_runtime_snapshot_release(target_snap);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_match_t match = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(
      store, 0, nullptr, target_tokens.size(), target_tokens.data(), &match));

  // Pre-allocate 6 heavy snapshots (2 MiB each), enqueue them rapidly, then
  // immediately enqueue a priority read and sample store stats synchronously
  // inside wake_fn (before the worker can pop subsequent queued writes).
  const size_t heavy_payload = 2u * 1024u * 1024u;
  constexpr int kHeavyWrites = 6;
  std::vector<std::vector<int32_t>> heavy_tokens;
  std::vector<loom_runtime_snapshot_t*> heavy_snaps;
  heavy_tokens.reserve(kHeavyWrites);
  heavy_snaps.reserve(kHeavyWrites);
  for (int i = 0; i < kHeavyWrites; ++i) {
    heavy_tokens.push_back(MakeTokens(4, 50000 + i * 10));
    heavy_snaps.push_back(
        MakeSnapshot(heavy_payload, static_cast<uint8_t>(i + 10)));
  }

  uint64_t heavy_accepted = 0;
  for (int i = 0; i < kHeavyWrites; ++i) {
    if (loom_serve_text_prefix_disk_store_enqueue_write(
            store, 4, 4, false, 0, 0, nullptr, heavy_tokens[i].data(),
            heavy_snaps[i])) {
      ++heavy_accepted;
    }
  }
  ASSERT_EQ(heavy_accepted, static_cast<uint64_t>(kHeavyWrites));

  struct StatsWake {
    loom_serve_text_prefix_disk_store_t* store;
    loom_serve_text_prefix_disk_stats_t mid_stats{};
    WakeLatch latch;

    static void Notify(void* user_data) {
      auto* self = static_cast<StatsWake*>(user_data);
      loom_serve_text_prefix_disk_store_stats(self->store, &self->mid_stats);
      WakeLatch::Notify(&self->latch);
    }
  } stats_wake{store};

  loom_serve_text_prefix_disk_read_t* read = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
      store, match.entry_id, StatsWake::Notify, &stats_wake, &read));
  for (auto* snap : heavy_snaps) {
    loom_runtime_snapshot_release(snap);
  }
  stats_wake.latch.WaitForCount(1);

  // Read must have preempted pending heavy writes (sampled synchronously in
  // wake_fn before the worker pops any remaining write jobs).
  EXPECT_LT(stats_wake.mid_stats.writes, 1u + heavy_accepted);
  EXPECT_EQ(stats_wake.mid_stats.hits, 1u);
  EXPECT_EQ(stats_wake.mid_stats.read_bytes, small_payload);

  loom_runtime_snapshot_t* loaded = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_read_take_snapshot(
      read, &loaded, nullptr, nullptr, nullptr));
  VerifySnapshot(loaded, small_payload, 42);
  loom_runtime_snapshot_release(loaded);
  loom_serve_text_prefix_disk_read_cancel_and_release(read);

  loom_serve_text_prefix_disk_store_flush_for_test(store);
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.writes, 1u + heavy_accepted);
  EXPECT_EQ(stats.hits, 1u);
  EXPECT_EQ(stats.errors, 0u);
  loom_serve_text_prefix_disk_store_destroy(store);
}

struct CancelGuard {
  std::atomic<bool> cancelled{false};
  std::atomic<int> wake_after_cancel{0};
  std::atomic<int> wakes{0};

  static void Notify(void* user_data) {
    auto* self = static_cast<CancelGuard*>(user_data);
    self->wakes.fetch_add(1, std::memory_order_relaxed);
    if (self->cancelled.load(std::memory_order_acquire)) {
      self->wake_after_cancel.fetch_add(1, std::memory_order_relaxed);
    }
  }
};

TEST(PrefixDiskStoreTest, CancelMidReadAndDestroyUnderConcurrencyAreSafe) {
  TempDir dir("prefix_disk_cancel");
  const Digest fp = MakeDigest(7);
  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;
  options.max_pending_writes = 8;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const size_t payload_bytes = 512u * 1024u;
  std::vector<uint64_t> entry_ids;
  for (int i = 0; i < 4; ++i) {
    std::vector<int32_t> tokens = MakeTokens(5, 1000 + i * 100);
    loom_runtime_snapshot_t* snap =
        MakeSnapshot(payload_bytes, static_cast<uint8_t>(i + 1));
    ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
        store, 4, 4, false, 0, 0, nullptr, tokens.data(), snap));
    loom_runtime_snapshot_release(snap);
  }
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  for (int i = 0; i < 4; ++i) {
    std::vector<int32_t> tokens = MakeTokens(5, 1000 + i * 100);
    loom_serve_text_prefix_disk_match_t match = {};
    ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(
        store, 0, nullptr, 5, tokens.data(), &match));
    entry_ids.push_back(match.entry_id);
  }

  // Enqueue a burst of reads and cancel them mid-flight; verify wake_fn NEVER
  // fires after cancel_and_release returns.
  constexpr int kReads = 24;
  std::vector<CancelGuard> guards(kReads);
  std::vector<loom_serve_text_prefix_disk_read_t*> reads(kReads, nullptr);
  for (int i = 0; i < kReads; ++i) {
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
        store, entry_ids[i % entry_ids.size()], CancelGuard::Notify, &guards[i],
        &reads[i]));
  }
  for (int i = 0; i < kReads; ++i) {
    loom_serve_text_prefix_disk_read_cancel_and_release(reads[i]);
    guards[i].cancelled.store(true, std::memory_order_release);
    reads[i] = nullptr;
  }
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  for (int i = 0; i < kReads; ++i) {
    EXPECT_EQ(guards[i].wake_after_cancel.load(), 0)
        << "wake_fn fired after cancel_and_release for read " << i;
  }

  // Enqueue concurrent writes and reads, then destroy store while in-flight.
  // Keep a couple of read handles alive across store_destroy to verify
  // independent ref-counted lifetime without use-after-free or leaks.
  std::vector<loom_serve_text_prefix_disk_read_t*> survivor_reads;
  CancelGuard survivor_guard;
  for (int i = 0; i < 6; ++i) {
    std::vector<int32_t> tokens = MakeTokens(4, 9000 + i * 10);
    loom_runtime_snapshot_t* snap =
        MakeSnapshot(payload_bytes, static_cast<uint8_t>(i + 50));
    loom_serve_text_prefix_disk_store_enqueue_write(
        store, 4, 4, false, 0, 0, nullptr, tokens.data(), snap);
    loom_runtime_snapshot_release(snap);
  }
  for (int i = 0; i < 4; ++i) {
    loom_serve_text_prefix_disk_read_t* r = nullptr;
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
        store, entry_ids[i], CancelGuard::Notify, &survivor_guard, &r));
    survivor_reads.push_back(r);
  }

  // Destroy store while jobs are in flight.
  loom_serve_text_prefix_disk_store_destroy(store);
  loom_serve_text_prefix_disk_store_destroy(nullptr);
  loom_serve_text_prefix_disk_read_cancel_and_release(nullptr);

  // Inspect and release survivor reads AFTER store destruction: every handle
  // must already be completed and take_snapshot must return either OK (with
  // valid payload) or CANCELLED without touching freed store memory.
  for (size_t i = 0; i < survivor_reads.size(); ++i) {
    auto* r = survivor_reads[i];
    EXPECT_TRUE(loom_serve_text_prefix_disk_read_is_complete(r));
    loom_runtime_snapshot_t* snap = nullptr;
    iree_status_t st = loom_serve_text_prefix_disk_read_take_snapshot(
        r, &snap, nullptr, nullptr, nullptr);
    if (iree_status_is_ok(st)) {
      VerifySnapshot(snap, payload_bytes, static_cast<uint8_t>(i + 1));
      loom_runtime_snapshot_release(snap);
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED, st);
      EXPECT_EQ(snap, nullptr);
    }
    loom_serve_text_prefix_disk_read_cancel_and_release(r);
  }
  survivor_guard.cancelled.store(true, std::memory_order_release);
  EXPECT_EQ(survivor_guard.wake_after_cancel.load(), 0);
}

TEST(PrefixDiskStoreTest, ReadOnlyOrInvalidDirectoryFailsGracefully) {
  const Digest fp = MakeDigest(8);
  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;

  // 1. Empty directory rejected.
  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_prefix_disk_store_create(
                            &options, fp.data(), nullptr, nullptr,
                            iree_allocator_system(), &store));
  EXPECT_EQ(store, nullptr);

  // 2. Directory path pointing to an existing regular file fails cleanly.
  TempDir base("prefix_disk_invalid");
  const std::string reg_file = base.path() + "/not_a_dir";
  const uint8_t byte = 1;
  WriteWholeFile(reg_file, &byte, 1);
  options.directory = iree_make_string_view(reg_file.data(), reg_file.size());
  iree_status_t status = loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store);
  EXPECT_FALSE(iree_status_is_ok(status));
  iree_status_ignore(status);
  EXPECT_EQ(store, nullptr);

#if !defined(_WIN32)
  if (geteuid() != 0) {
    // 3. Unwritable parent directory fails cleanly on create.
    const std::string ro_parent = base.path() + "/ro_parent";
    ASSERT_EQ(mkdir(ro_parent.c_str(), 0755), 0);
    ASSERT_EQ(chmod(ro_parent.c_str(), 0555), 0);
    const std::string sub = ro_parent + "/child";
    options.directory = iree_make_string_view(sub.data(), sub.size());
    status = loom_serve_text_prefix_disk_store_create(
        &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store);
    EXPECT_FALSE(iree_status_is_ok(status));
    iree_status_ignore(status);
    EXPECT_EQ(store, nullptr);
    chmod(ro_parent.c_str(), 0755);

    // 4. Model directory made read-only after create fails write gracefully
    // without crashing or leaking.
    const std::string rw_dir = base.path() + "/rw_then_ro";
    options.directory = iree_make_string_view(rw_dir.data(), rw_dir.size());
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
        &options, fp.data(), nullptr, nullptr, iree_allocator_system(),
        &store));
    const std::string model_dir = rw_dir + "/" + FingerprintSubdirName(fp);
    ASSERT_EQ(chmod(model_dir.c_str(), 0555), 0);

    const std::vector<int32_t> tokens = MakeTokens(4, 1);
    loom_runtime_snapshot_t* snap = MakeSnapshot(128, 3);
    EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
        store, 4, 4, false, 0, 0, nullptr, tokens.data(), snap));
    loom_runtime_snapshot_release(snap);
    loom_serve_text_prefix_disk_store_flush_for_test(store);

    loom_serve_text_prefix_disk_stats_t stats = {};
    loom_serve_text_prefix_disk_store_stats(store, &stats);
    EXPECT_GE(stats.errors, 1u);
    EXPECT_EQ(stats.entry_count, 0u);
    EXPECT_EQ(stats.writes, 0u);

    chmod(model_dir.c_str(), 0755);
    loom_serve_text_prefix_disk_store_destroy(store);

    // 5. Existing read-only ancestor directory with a writable leaf directory
    // succeeds cleanly in mkdir_p (mirrors read-only container root mounts).
    const std::string ro_ancestor = base.path() + "/ro_ancestor";
    const std::string writable_leaf = ro_ancestor + "/writable_cache";
    ASSERT_EQ(mkdir(ro_ancestor.c_str(), 0755), 0);
    ASSERT_EQ(mkdir(writable_leaf.c_str(), 0755), 0);
    ASSERT_EQ(chmod(ro_ancestor.c_str(), 0555), 0);
    options.directory =
        iree_make_string_view(writable_leaf.data(), writable_leaf.size());
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
        &options, fp.data(), nullptr, nullptr, iree_allocator_system(),
        &store));
    ASSERT_NE(store, nullptr);
    loom_serve_text_prefix_disk_store_destroy(store);
    chmod(ro_ancestor.c_str(), 0755);
  }
#endif  // !defined(_WIN32)
}

#if defined(_WIN32)
TEST(PrefixDiskStoreTest, UntrustedFilesystemEntriesHandledSafely) {
  GTEST_SKIP() << "FIFO/symlink untrusted-entry semantics are POSIX-only";
}
#else
TEST(PrefixDiskStoreTest, UntrustedFilesystemEntriesHandledSafely) {
  TempDir dir("prefix_disk_untrusted");
  const Digest fp = MakeDigest(9);
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);
  ASSERT_EQ(mkdir(model_dir.c_str(), 0755), 0);

  // Plant a benign target outside model_dir, a symlink pointing to it, a
  // subdirectory named 0000000000000001.loomkv, and a named pipe (FIFO) named
  // 0000000000000002.loomkv.
  const std::string external_target = dir.path() + "/external_file";
  const uint8_t marker = 0xab;
  WriteWholeFile(external_target, &marker, 1);

  const std::string dir_obstacle = model_dir + "/0000000000000001.loomkv";
  const std::string fifo_obstacle = model_dir + "/0000000000000002.loomkv";
  const std::string symlink_obstacle = model_dir + "/0000000000000003.loomkv";
  ASSERT_EQ(mkdir(dir_obstacle.c_str(), 0755), 0);
  ASSERT_EQ(mkfifo(fifo_obstacle.c_str(), 0644), 0);
  ASSERT_EQ(symlink(external_target.c_str(), symlink_obstacle.c_str()), 0);

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;

  // Startup must not block on the FIFO, must unlink FIFO & symlink (leaving
  // external_target intact), leave dir_obstacle intact, and advance
  // next_entry_id past dir_obstacle so subsequent writes succeed!
  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 0u);
  EXPECT_EQ(stats.errors, 3u);
  struct stat st {};
  EXPECT_EQ(stat(external_target.c_str(), &st), 0);
  EXPECT_NE(lstat(fifo_obstacle.c_str(), &st), 0);
  EXPECT_NE(lstat(symlink_obstacle.c_str(), &st), 0);
  EXPECT_EQ(lstat(dir_obstacle.c_str(), &st), 0);
  EXPECT_TRUE(S_ISDIR(st.st_mode));

  // Write two new entries -> must allocate IDs >= 2 and succeed without EISDIR.
  const std::vector<int32_t> t1 = MakeTokens(5, 100);
  const std::vector<int32_t> t2 = MakeTokens(5, 200);
  loom_runtime_snapshot_t* s1 = MakeSnapshot(128, 1);
  loom_runtime_snapshot_t* s2 = MakeSnapshot(128, 2);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t1.data(), s1));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t2.data(), s2));
  loom_runtime_snapshot_release(s1);
  loom_runtime_snapshot_release(s2);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.writes, 2u);
  EXPECT_EQ(stats.entry_count, 2u);
  EXPECT_EQ(stats.errors, 3u);

  // Runtime hostile replacement: swap entry 1 with a FIFO and entry 2 with a
  // symlink, then enqueue async reads -> neither blocks, both fail DATA_LOSS
  // and unlink the hostile entries cleanly.
  loom_serve_text_prefix_disk_match_t m1 = {};
  loom_serve_text_prefix_disk_match_t m2 = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t1.data(), &m1));
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t2.data(), &m2));
  EXPECT_GE(m1.entry_id, 2u);
  EXPECT_GE(m2.entry_id, 2u);

  char path1[64], path2[64];
  snprintf(path1, sizeof(path1), "%016llx.loomkv",
           static_cast<unsigned long long>(m1.entry_id));
  snprintf(path2, sizeof(path2), "%016llx.loomkv",
           static_cast<unsigned long long>(m2.entry_id));
  const std::string full1 = model_dir + "/" + path1;
  const std::string full2 = model_dir + "/" + path2;
  ASSERT_EQ(unlink(full1.c_str()), 0);
  ASSERT_EQ(mkfifo(full1.c_str(), 0644), 0);
  ASSERT_EQ(unlink(full2.c_str()), 0);
  ASSERT_EQ(symlink(external_target.c_str(), full2.c_str()), 0);

  WakeLatch latch;
  loom_serve_text_prefix_disk_read_t* r1 = nullptr;
  loom_serve_text_prefix_disk_read_t* r2 = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
      store, m1.entry_id, WakeLatch::Notify, &latch, &r1));
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
      store, m2.entry_id, WakeLatch::Notify, &latch, &r2));
  latch.WaitForCount(2);

  loom_runtime_snapshot_t* dummy = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        loom_serve_text_prefix_disk_read_take_snapshot(
                            r1, &dummy, nullptr, nullptr, nullptr));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                        loom_serve_text_prefix_disk_read_take_snapshot(
                            r2, &dummy, nullptr, nullptr, nullptr));
  loom_serve_text_prefix_disk_read_cancel_and_release(r1);
  loom_serve_text_prefix_disk_read_cancel_and_release(r2);

  EXPECT_NE(lstat(full1.c_str(), &st), 0);
  EXPECT_NE(lstat(full2.c_str(), &st), 0);
  EXPECT_EQ(stat(external_target.c_str(), &st), 0);
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 0u);
  EXPECT_EQ(stats.errors, 5u);

  loom_serve_text_prefix_disk_store_destroy(store);
}
#endif  // !defined(_WIN32)

TEST(PrefixDiskStoreTest, EntryIdBoundariesAndWrapAroundAreSafe) {
  TempDir dir("prefix_disk_id_wrap");
  const Digest fp = MakeDigest(10);
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;

  // Create one valid template file, then rename it to fffffffffffffffe.loomkv
  // (UINT64_MAX - 1) and also plant invalid boundary filenames 0 and UINT64_MAX.
  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));
  const std::vector<int32_t> t_max = MakeTokens(5, 10);
  loom_runtime_snapshot_t* s_max = MakeSnapshot(128, 10);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t_max.data(), s_max));
  loom_runtime_snapshot_release(s_max);
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  loom_serve_text_prefix_disk_store_destroy(store);

  auto files = ListDirectoryEntries(model_dir);
  ASSERT_EQ(files.size(), 1u);
  const std::vector<uint8_t> template_bytes =
      ReadWholeFile(model_dir + "/" + files[0]);
  ASSERT_EQ(unlink((model_dir + "/" + files[0]).c_str()), 0);

  WriteWholeFile(model_dir + "/fffffffffffffffe.loomkv", template_bytes.data(),
                 template_bytes.size());
  WriteWholeFile(model_dir + "/0000000000000000.loomkv", template_bytes.data(),
                 template_bytes.size());
  WriteWholeFile(model_dir + "/ffffffffffffffff.loomkv", template_bytes.data(),
                 template_bytes.size());

  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_EQ(stats.errors, 2u);

  loom_serve_text_prefix_disk_match_t m_max = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t_max.data(), &m_max));
  EXPECT_EQ(m_max.entry_id, UINT64_MAX - 1u);

  // Enqueue two new entries -> must safely wrap to valid IDs (1 and 2), never
  // emitting 0 or UINT64_MAX and never colliding with UINT64_MAX - 1.
  const std::vector<int32_t> t1 = MakeTokens(5, 100);
  const std::vector<int32_t> t2 = MakeTokens(5, 200);
  loom_runtime_snapshot_t* s1 = MakeSnapshot(128, 1);
  loom_runtime_snapshot_t* s2 = MakeSnapshot(128, 2);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t1.data(), s1));
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t2.data(), s2));
  loom_runtime_snapshot_release(s1);
  loom_runtime_snapshot_release(s2);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_match_t m1 = {};
  loom_serve_text_prefix_disk_match_t m2 = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t1.data(), &m1));
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t2.data(), &m2));
  EXPECT_NE(m1.entry_id, 0u);
  EXPECT_NE(m1.entry_id, UINT64_MAX);
  EXPECT_NE(m2.entry_id, 0u);
  EXPECT_NE(m2.entry_id, UINT64_MAX);
  EXPECT_NE(m1.entry_id, m_max.entry_id);
  EXPECT_NE(m2.entry_id, m_max.entry_id);
  EXPECT_NE(m1.entry_id, m2.entry_id);
  loom_serve_text_prefix_disk_store_destroy(store);

  // Restart -> all 3 entries reload with zero errors!
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 3u);
  EXPECT_EQ(stats.errors, 0u);
  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest, StartupOversizedFileDoesNotDisplaceValidSmallerEntries) {
  TempDir dir("prefix_disk_startup_oversize");
  const Digest fp = MakeDigest(11);
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);

  const size_t small_payload = 1024;
  const size_t huge_payload = 4096;
  const uint64_t small_file_bytes =
      kHeaderBytes + 4u * sizeof(int32_t) + small_payload;

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;
  options.max_bytes = 1024u * 1024u;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::vector<int32_t> t1 = MakeTokens(5, 1000);
  const std::vector<int32_t> t2 = MakeTokens(5, 2000);
  const std::vector<int32_t> t_huge = MakeTokens(5, 3000);

  // Write two older small entries first, then one newer oversized entry.
  loom_runtime_snapshot_t* s1 = MakeSnapshot(small_payload, 1);
  loom_runtime_snapshot_t* s2 = MakeSnapshot(small_payload, 2);
  loom_runtime_snapshot_t* s_huge = MakeSnapshot(huge_payload, 3);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t1.data(), s1));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t2.data(), s2));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t_huge.data(), s_huge));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  loom_runtime_snapshot_release(s1);
  loom_runtime_snapshot_release(s2);
  loom_runtime_snapshot_release(s_huge);
  loom_serve_text_prefix_disk_store_destroy(store);

  // Reopen with max_bytes fitting both small entries (2400) but NOT huge
  // (4176): the oversized entry must be evicted immediately without displacing
  // either older smaller entry.
  options.max_bytes = small_file_bytes * 2 + 64;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 2u);
  EXPECT_EQ(stats.stored_bytes, small_file_bytes * 2);
  EXPECT_EQ(stats.evictions, 1u);
  EXPECT_EQ(stats.errors, 0u);
  EXPECT_EQ(ListDirectoryEntries(model_dir).size(), 2u);

  loom_serve_text_prefix_disk_match_t match = {};
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t1.data(), &match));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t2.data(), &match));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                      t_huge.data(), &match));
  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest, ZeroThresholdsInvalidArgsAndSupersedeEdgeCases) {
  TempDir dir("prefix_disk_edges");
  const Digest fp = MakeDigest(12);
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);

  // Null-store accessors are safe.
  EXPECT_EQ(loom_serve_text_prefix_disk_store_min_tokens(nullptr), 0u);
  EXPECT_EQ(loom_serve_text_prefix_disk_store_min_delta_tokens(nullptr), 0u);
  loom_serve_text_prefix_disk_store_record_miss(nullptr);
  loom_serve_text_prefix_disk_store_flush_for_test(nullptr);
  loom_serve_text_prefix_disk_stats_t null_stats = {};
  null_stats.hits = 99;
  loom_serve_text_prefix_disk_store_stats(nullptr, &null_stats);
  EXPECT_EQ(null_stats.hits, 0u);
  EXPECT_FALSE(loom_serve_text_prefix_disk_read_is_complete(nullptr));

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 0;
  options.min_delta_tokens = 0;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));
  EXPECT_EQ(loom_serve_text_prefix_disk_store_min_tokens(store), 0u);
  EXPECT_EQ(loom_serve_text_prefix_disk_store_min_delta_tokens(store), 0u);

  const std::vector<int32_t> tokens = MakeTokens(8, 1);
  loom_runtime_snapshot_t* snap = MakeSnapshot(256, 1);

  // Invalid argument boundaries.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 0, tokens.data(), false, nullptr));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 4, nullptr, false, nullptr));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_should_persist(
      store, 1, nullptr, 4, tokens.data(), false, nullptr));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 0,
                                                      tokens.data(), nullptr));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 4,
                                                      nullptr, nullptr));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 1, nullptr, 4,
                                                      tokens.data(), nullptr));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 0, 0, false, 0, 0, nullptr, tokens.data(), snap));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, nullptr, snap));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 1, nullptr, tokens.data(), snap));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, tokens.data(), nullptr));

  loom_serve_text_prefix_disk_read_t* bad_read = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_prefix_disk_store_enqueue_read(
                            store, 0, nullptr, nullptr, &bad_read));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_prefix_disk_read_take_snapshot(
                            nullptr, nullptr, nullptr, nullptr, nullptr));

  // With min_tokens=0 and min_delta_tokens=0, length 1 and length 2 both
  // persist cleanly (and out_supersede_id/out_match may be NULL).
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 1, tokens.data(), /*tail=*/true, nullptr));
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 1, 1, /*tail=*/true, /*supersede_id=*/999999u, 0, nullptr,
      tokens.data(), snap));
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 2,
                                                     tokens.data(), nullptr));
  uint64_t sup_id = 0;
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_should_persist(
      store, 0, nullptr, 2, tokens.data(), /*tail=*/true, &sup_id));
  EXPECT_NE(sup_id, 0u);

  // Supersede an entry while concurrently reading it (pinned active_reads).
  const size_t large_bytes = 256u * 1024u;
  loom_runtime_snapshot_t* snap2 = MakeSnapshot(large_bytes, 2);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 2, 2, /*tail=*/true, sup_id, 0, nullptr, tokens.data(), snap2));
  loom_runtime_snapshot_release(snap2);

  WakeLatch latch;
  loom_serve_text_prefix_disk_read_t* read_old = nullptr;
  iree_status_t st = loom_serve_text_prefix_disk_store_enqueue_read(
      store, sup_id, WakeLatch::Notify, &latch, &read_old);
  if (iree_status_is_ok(st)) {
    latch.WaitForCount(1);
    loom_runtime_snapshot_t* got = nullptr;
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_read_take_snapshot(
        read_old, &got, nullptr, nullptr, nullptr));
    VerifySnapshot(got, 256, 1);
    loom_runtime_snapshot_release(got);
    loom_serve_text_prefix_disk_read_cancel_and_release(read_old);
  } else {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, st);
  }
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  // Only the superseding entry (length 2) must remain on disk.
  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_EQ(stats.errors, 0u);
  EXPECT_EQ(ListDirectoryEntries(model_dir).size(), 1u);

  loom_runtime_snapshot_release(snap);
  loom_serve_text_prefix_disk_store_destroy(store);
}

#if defined(_WIN32)
TEST(PrefixDiskStoreTest, TransientPermissionErrorPreservesHealthyCacheFile) {
  GTEST_SKIP() << "POSIX permission-bit semantics are unavailable on Windows";
}
#else
TEST(PrefixDiskStoreTest, TransientPermissionErrorPreservesHealthyCacheFile) {
  if (geteuid() == 0) {
    GTEST_SKIP() << "EACCES permission test requires non-root euid";
  }

  TempDir dir("prefix_disk_eacces");
  const Digest fp = MakeDigest(13);
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::vector<int32_t> t1 = MakeTokens(6, 100);
  loom_runtime_snapshot_t* s1 = MakeSnapshot(256, 33);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t1.data(), s1));
  loom_runtime_snapshot_release(s1);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_match_t m1 = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 6,
                                                     t1.data(), &m1));
  auto files = ListDirectoryEntries(model_dir);
  ASSERT_EQ(files.size(), 1u);
  const std::string entry_path = model_dir + "/" + files[0];

  // Runtime read EACCES: must return PERMISSION_DENIED, increment errors, and
  // preserve both the index entry and healthy on-disk file!
  ASSERT_EQ(chmod(entry_path.c_str(), 0000), 0);
  {
    WakeLatch latch;
    loom_serve_text_prefix_disk_read_t* r = nullptr;
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
        store, m1.entry_id, WakeLatch::Notify, &latch, &r));
    latch.WaitForCount(1);
    loom_runtime_snapshot_t* dummy = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_PERMISSION_DENIED,
                          loom_serve_text_prefix_disk_read_take_snapshot(
                              r, &dummy, nullptr, nullptr, nullptr));
    EXPECT_EQ(dummy, nullptr);
    loom_serve_text_prefix_disk_read_cancel_and_release(r);
  }
  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 1u);
  EXPECT_EQ(stats.errors, 1u);
  struct stat st {};
  EXPECT_EQ(lstat(entry_path.c_str(), &st), 0);

  // Restoring permissions allows the preserved entry to be read cleanly.
  ASSERT_EQ(chmod(entry_path.c_str(), 0644), 0);
  {
    WakeLatch latch;
    loom_serve_text_prefix_disk_read_t* r = nullptr;
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
        store, m1.entry_id, WakeLatch::Notify, &latch, &r));
    latch.WaitForCount(1);
    loom_runtime_snapshot_t* got = nullptr;
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_read_take_snapshot(
        r, &got, nullptr, nullptr, nullptr));
    VerifySnapshot(got, 256, 33);
    loom_runtime_snapshot_release(got);
    loom_serve_text_prefix_disk_read_cancel_and_release(r);
  }

  // Startup scan EACCES: must preserve the healthy file on disk, increment
  // errors, and record its entry_id as blocked so new writes do not clobber it.
  ASSERT_EQ(chmod(entry_path.c_str(), 0000), 0);
  loom_serve_text_prefix_disk_store_destroy(store);

  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 0u);
  EXPECT_EQ(stats.errors, 1u);
  EXPECT_EQ(lstat(entry_path.c_str(), &st), 0);

  // Write a second entry -> must receive a different entry_id and leave
  // entry_path untouched.
  const std::vector<int32_t> t2 = MakeTokens(6, 200);
  loom_runtime_snapshot_t* s2 = MakeSnapshot(256, 44);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t2.data(), s2));
  loom_runtime_snapshot_release(s2);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_match_t m2 = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 6,
                                                     t2.data(), &m2));
  EXPECT_NE(m2.entry_id, m1.entry_id);
  loom_serve_text_prefix_disk_store_destroy(store);

  // Restore permissions and reopen -> both entries reload cleanly!
  ASSERT_EQ(chmod(entry_path.c_str(), 0644), 0);
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 2u);
  EXPECT_EQ(stats.errors, 0u);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 6,
                                                     t1.data(), &m1));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 6,
                                                     t2.data(), &m2));
  loom_serve_text_prefix_disk_store_destroy(store);
}
#endif  // !defined(_WIN32)

TEST(PrefixDiskStoreTest, WrapAroundSkipsBlockedDirectoryObstacle) {
  TempDir dir("prefix_disk_wrap_blocked");
  const Digest fp = MakeDigest(14);
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;

  // Generate two valid distinct template files.
  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));
  const std::vector<int32_t> t_d = MakeTokens(5, 100);
  const std::vector<int32_t> t_e = MakeTokens(5, 200);
  loom_runtime_snapshot_t* s_d = MakeSnapshot(128, 1);
  loom_runtime_snapshot_t* s_e = MakeSnapshot(128, 2);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t_d.data(), s_d));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t_e.data(), s_e));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  loom_runtime_snapshot_release(s_d);
  loom_runtime_snapshot_release(s_e);
  loom_serve_text_prefix_disk_store_destroy(store);

  auto files = ListDirectoryEntries(model_dir);
  ASSERT_EQ(files.size(), 2u);
  const std::vector<uint8_t> bytes_d =
      ReadWholeFile(model_dir + "/" + files[0]);
  const std::vector<uint8_t> bytes_e =
      ReadWholeFile(model_dir + "/" + files[1]);
  ASSERT_EQ(unlink((model_dir + "/" + files[0]).c_str()), 0);
  ASSERT_EQ(unlink((model_dir + "/" + files[1]).c_str()), 0);

  // Plant an unremovable directory at ID 1 plus valid entries at UINT64_MAX - 2
  // and UINT64_MAX - 1 so next_entry_id lands at UINT64_MAX - 1 and must wrap
  // past both UINT64_MAX - 1 (live) and 1 (blocked directory) to allocate ID 2.
  const std::string dir_1 = model_dir + "/0000000000000001.loomkv";
  ASSERT_EQ(mkdir(dir_1.c_str(), 0755), 0);
  WriteWholeFile(model_dir + "/fffffffffffffffd.loomkv", bytes_d.data(),
                 bytes_d.size());
  WriteWholeFile(model_dir + "/fffffffffffffffe.loomkv", bytes_e.data(),
                 bytes_e.size());

  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 2u);
  EXPECT_EQ(stats.errors, 1u);

  const std::vector<int32_t> t_new = MakeTokens(5, 300);
  loom_runtime_snapshot_t* s_new = MakeSnapshot(128, 3);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, t_new.data(), s_new));
  loom_runtime_snapshot_release(s_new);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  loom_serve_text_prefix_disk_match_t m_new = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t_new.data(), &m_new));
  EXPECT_EQ(m_new.entry_id, 2u);

  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.writes, 1u);
  EXPECT_EQ(stats.entry_count, 3u);
  EXPECT_EQ(stats.errors, 1u);
  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest,
     PlanWriteDistinguishesPolicyRejectionFromCapacityDrop) {
  TempDir dir("prefix_disk_plan_write");
  const Digest fp = MakeDigest(19);
  auto expected_bytes = [](void*, uint32_t position) -> iree_host_size_t {
    return static_cast<iree_host_size_t>(position) * 64u;
  };
  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 4;
  // Fits a 4-token entry (160 + 16 + 256 = 432B) but NOT a 16-token entry
  // (160 + 64 + 1024 = 1248B).
  options.max_bytes = 512;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), expected_bytes, nullptr, iree_allocator_system(),
      &store));

  const std::vector<int32_t> tokens = MakeTokens(16, 42);
  uint64_t supersede_id = 0;
  bool dropped = false;

  // Below min_tokens: policy rejection, NOT a drop.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write(
      store, 0, nullptr, 3, tokens.data(), false, &supersede_id, &dropped));
  EXPECT_FALSE(dropped);

  // Oversized (> max_bytes) policy-eligible entry: flagged as dropped before
  // any snapshot copy/DMA.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write(
      store, 0, nullptr, 16, tokens.data(), false, &supersede_id, &dropped));
  EXPECT_TRUE(dropped);

  // Pure plan_write does not mutate writes_dropped until caller records it.
  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.writes_dropped, 0u);
  loom_serve_text_prefix_disk_store_record_write_dropped(store);
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.writes_dropped, 1u);

  // Fitting 4-token entry succeeds.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_plan_write(
      store, 0, nullptr, 4, tokens.data(), false, &supersede_id, &dropped));
  EXPECT_FALSE(dropped);
  loom_runtime_snapshot_t* snap4 = MakeSnapshot(4 * 64, 1);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write(
      store, 4, 4, false, 0, 0, nullptr, tokens.data(), snap4));
  loom_runtime_snapshot_release(snap4);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  // Duplicate and < min_delta_tokens remain policy rejections (dropped=false).
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write(
      store, 0, nullptr, 4, tokens.data(), false, &supersede_id, &dropped));
  EXPECT_FALSE(dropped);
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write(
      store, 0, nullptr, 6, tokens.data(), false, &supersede_id, &dropped));
  EXPECT_FALSE(dropped);

  loom_serve_text_prefix_disk_store_destroy(store);
}

TEST(PrefixDiskStoreTest,
     PinnedEntriesReloadProtectAgainstSupersedeUpgradeAndEviction) {
  TempDir dir("prefix_disk_pinned");
  const Digest fp = MakeDigest(23);
  const std::string model_dir = dir.path() + "/" + FingerprintSubdirName(fp);
  const size_t payload_bytes = 512;
  const uint64_t entry_file_bytes_4 =
      kHeaderBytes + 4u * sizeof(int32_t) + payload_bytes;

  loom_serve_text_prefix_disk_options_t options =
      loom_serve_text_prefix_disk_options_default();
  options.directory = dir.view();
  options.min_tokens = 12;
  options.min_delta_tokens = 8;
  options.max_pending_writes = 8;
  options.max_bytes = 64u * 1024u;

  loom_serve_text_prefix_disk_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::vector<int32_t> tokens = MakeTokens(24, 100);
  uint64_t supersede_id = 0;
  bool dropped = false;
  bool already_persisted = true;

  // 1. Pinned writes bypass min_tokens and min_delta_tokens; non-matches and
  //    below-min_tokens rejections must never report already_persisted=true.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, 0, nullptr, 4, tokens.data(), /*tail=*/false, /*pinned=*/false,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_FALSE(already_persisted);
  EXPECT_FALSE(dropped);
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, 0, nullptr, 4, tokens.data(), /*tail=*/false, /*pinned=*/true,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_EQ(supersede_id, 0u);
  EXPECT_FALSE(dropped);
  EXPECT_FALSE(already_persisted);

  loom_runtime_snapshot_t* snap4 = MakeSnapshot(payload_bytes, 4);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 4, 4, /*tail=*/true, /*pinned=*/true, 0, 0, nullptr, tokens.data(),
      snap4));
  loom_runtime_snapshot_release(snap4);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  // Second pinned layer at 6 tokens (< 4 + min_delta_tokens=8) also plans and
  // coexists without superseding layer 4.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, 0, nullptr, 6, tokens.data(), /*tail=*/false, /*pinned=*/true,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_EQ(supersede_id, 0u);
  EXPECT_FALSE(already_persisted);
  loom_runtime_snapshot_t* snap6 = MakeSnapshot(payload_bytes, 6);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 6, 6, /*tail=*/false, /*pinned=*/true, 0, 0, nullptr,
      tokens.data(), snap6));
  loom_runtime_snapshot_release(snap6);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  // Exact pinned duplicate rejected by plan_write_pinned with
  // already_persisted=true and dropped=false.
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, 0, nullptr, 4, tokens.data(), /*tail=*/false, /*pinned=*/true,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_TRUE(already_persisted);
  EXPECT_FALSE(dropped);

  // Invalid inputs (token_count=0) must set already_persisted=false.
  already_persisted = true;
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, 0, nullptr, 0, tokens.data(), /*tail=*/false, /*pinned=*/true,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_FALSE(already_persisted);

  // 2. Reload preserves LOOM_PREFIX_DISK_FLAG_PINNED and finds entries below
  // min_tokens.
  loom_serve_text_prefix_disk_store_destroy(store);
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  loom_serve_text_prefix_disk_match_t match4 = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     tokens.data(), &match4));
  EXPECT_EQ(match4.position, 4u);
  EXPECT_TRUE(match4.pinned);
  EXPECT_FALSE(match4.tail);
  const uint64_t pinned_id_4 = match4.entry_id;

  WakeLatch latch;
  loom_serve_text_prefix_disk_read_t* read = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
      store, pinned_id_4, WakeLatch::Notify, &latch, &read));
  latch.WaitForCount(1);
  loom_runtime_snapshot_t* loaded = nullptr;
  uint32_t pos = 0;
  uint32_t src_pos = 0;
  bool tail = true;
  bool pinned = false;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_read_take_snapshot_pinned(
      read, &loaded, &pos, &src_pos, &tail, &pinned));
  EXPECT_EQ(pos, 4u);
  EXPECT_EQ(src_pos, 4u);
  EXPECT_FALSE(tail);
  EXPECT_TRUE(pinned);
  VerifySnapshot(loaded, payload_bytes, 4);
  loom_runtime_snapshot_release(loaded);
  loom_serve_text_prefix_disk_read_cancel_and_release(read);

  // 3. Tail write never supersedes a pinned ancestor — neither via plan_write
  // nor even if a caller passes the pinned entry's id explicitly to
  // enqueue_write.
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, 0, nullptr, 16, tokens.data(), /*tail=*/true, /*pinned=*/false,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_EQ(supersede_id, 0u);
  EXPECT_FALSE(already_persisted);
  loom_runtime_snapshot_t* snap16 = MakeSnapshot(payload_bytes, 16);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 16, 16, /*tail=*/true, /*pinned=*/false, pinned_id_4, 0, nullptr,
      tokens.data(), snap16));
  loom_runtime_snapshot_release(snap16);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  // Pinned entry 4 still survives alongside unpinned entry 16.
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     tokens.data(), &match4));
  EXPECT_EQ(match4.entry_id, pinned_id_4);
  EXPECT_TRUE(match4.pinned);

  // 4. Unpinned-to-pinned upgrade on disk supersedes the old unpinned file.
  loom_serve_text_prefix_disk_match_t match16 = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 17,
                                                     tokens.data(), &match16));
  EXPECT_EQ(match16.position, 16u);
  EXPECT_FALSE(match16.pinned);
  EXPECT_TRUE(match16.tail);
  const uint64_t unpinned_id_16 = match16.entry_id;

  EXPECT_TRUE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, 0, nullptr, 16, tokens.data(), /*tail=*/false, /*pinned=*/true,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_EQ(supersede_id, unpinned_id_16);
  EXPECT_FALSE(dropped);
  EXPECT_FALSE(already_persisted);

  loom_runtime_snapshot_t* snap16_pin = MakeSnapshot(payload_bytes, 16);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 16, 16, /*tail=*/false, /*pinned=*/true, supersede_id, 0, nullptr,
      tokens.data(), snap16_pin));
  loom_runtime_snapshot_release(snap16_pin);
  loom_serve_text_prefix_disk_store_flush_for_test(store);

  // Old unpinned file must be retired; entry 16 is now pinned; total count=3.
  loom_serve_text_prefix_disk_read_t* gone_read = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_serve_text_prefix_disk_store_enqueue_read(
                            store, unpinned_id_16, nullptr, nullptr,
                            &gone_read));
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 17,
                                                     tokens.data(), &match16));
  EXPECT_NE(match16.entry_id, unpinned_id_16);
  EXPECT_TRUE(match16.pinned);
  EXPECT_FALSE(match16.tail);
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      store, 0, nullptr, 16, tokens.data(), /*tail=*/false, /*pinned=*/true,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_TRUE(already_persisted);
  EXPECT_FALSE(dropped);

  // Oversized pinned entry and expected_bytes==0 rejected by plan_write_pinned
  // must set already_persisted=false.
  auto fixed_expected = [](void* ctx, uint32_t) -> iree_host_size_t {
    return *static_cast<const iree_host_size_t*>(ctx);
  };
  TempDir tiny_max_dir("prefix_disk_pin_oversized");
  loom_serve_text_prefix_disk_options_t tiny_opts = options;
  tiny_opts.directory = tiny_max_dir.view();
  tiny_opts.max_bytes = 64;  // Smaller than header + payload.
  loom_serve_text_prefix_disk_store_t* tiny_store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &tiny_opts, fp.data(), +fixed_expected,
      const_cast<iree_host_size_t*>(&payload_bytes), iree_allocator_system(),
      &tiny_store));
  already_persisted = true;
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      tiny_store, 0, nullptr, 4, tokens.data(), /*tail=*/false, /*pinned=*/true,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_TRUE(dropped);
  EXPECT_FALSE(already_persisted);
  loom_serve_text_prefix_disk_store_destroy(tiny_store);

  const iree_host_size_t zero_bytes = 0;
  loom_serve_text_prefix_disk_store_t* zero_store = nullptr;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &tiny_opts, fp.data(), +fixed_expected,
      const_cast<iree_host_size_t*>(&zero_bytes), iree_allocator_system(),
      &zero_store));
  already_persisted = true;
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_plan_write_pinned(
      zero_store, 0, nullptr, 4, tokens.data(), /*tail=*/false, /*pinned=*/true,
      &supersede_id, &dropped, &already_persisted));
  EXPECT_FALSE(dropped);
  EXPECT_FALSE(already_persisted);
  loom_serve_text_prefix_disk_store_destroy(zero_store);
  loom_serve_text_prefix_disk_stats_t stats = {};
  loom_serve_text_prefix_disk_store_stats(store, &stats);
  EXPECT_EQ(stats.entry_count, 3u);
  EXPECT_EQ(ListDirectoryEntries(model_dir).size(), 3u);
  loom_serve_text_prefix_disk_store_destroy(store);

  // 5. Disk LRU eviction prefers unpinned over pinned (Passes 1-2).
  TempDir evict_dir("prefix_disk_pin_evict");
  options.directory = evict_dir.view();
  options.min_tokens = 4;
  options.min_delta_tokens = 1;
  // Fits 2 entries of 4 tokens + 512B payload, not 3.
  options.max_bytes = entry_file_bytes_4 * 2 + 32;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::vector<int32_t> t_pin = MakeTokens(5, 1000);
  const std::vector<int32_t> t_unpin = MakeTokens(5, 2000);
  const std::vector<int32_t> t_new = MakeTokens(5, 3000);
  loom_runtime_snapshot_t* s1 = MakeSnapshot(payload_bytes, 1);
  loom_runtime_snapshot_t* s2 = MakeSnapshot(payload_bytes, 2);
  loom_runtime_snapshot_t* s3 = MakeSnapshot(payload_bytes, 3);
  // Write older pinned entry first, then newer unpinned entry.
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 4, 4, false, /*pinned=*/true, 0, 0, nullptr, t_pin.data(), s1));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 4, 4, false, /*pinned=*/false, 0, 0, nullptr, t_unpin.data(), s2));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  // Third write forces eviction -> newer unpinned entry must be evicted while
  // older pinned entry survives!
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 4, 4, false, /*pinned=*/false, 0, 0, nullptr, t_new.data(), s3));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  loom_runtime_snapshot_release(s1);
  loom_runtime_snapshot_release(s2);
  loom_runtime_snapshot_release(s3);

  loom_serve_text_prefix_disk_match_t m = {};
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t_pin.data(), &m));
  EXPECT_TRUE(m.pinned);
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                      t_unpin.data(), &m));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     t_new.data(), &m));
  loom_serve_text_prefix_disk_store_destroy(store);

  // 6. Pass 3 vs Pass 4 eviction: when ALL entries have active_reads > 0,
  // eviction still prefers retiring the newer unpinned entry over the older
  // pinned entry.
  TempDir active_dir("prefix_disk_pin_active_evict");
  const size_t big_payload = 2u * 1024u * 1024u;
  const uint64_t big_entry_bytes =
      kHeaderBytes + 4u * sizeof(int32_t) + big_payload;
  options.directory = active_dir.view();
  options.max_bytes = big_entry_bytes * 2 + 64;
  IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_create(
      &options, fp.data(), nullptr, nullptr, iree_allocator_system(), &store));

  const std::vector<int32_t> ta = MakeTokens(5, 4000);
  const std::vector<int32_t> tb = MakeTokens(5, 5000);
  const std::vector<int32_t> tc = MakeTokens(5, 6000);
  loom_runtime_snapshot_t* sa = MakeSnapshot(big_payload, 10);
  loom_runtime_snapshot_t* sb = MakeSnapshot(big_payload, 20);
  loom_runtime_snapshot_t* sc = MakeSnapshot(big_payload, 30);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 4, 4, false, /*pinned=*/true, 0, 0, nullptr, ta.data(), sa));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 4, 4, false, /*pinned=*/false, 0, 0, nullptr, tb.data(), sb));
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  loom_runtime_snapshot_release(sa);
  loom_runtime_snapshot_release(sb);

  loom_serve_text_prefix_disk_match_t ma = {};
  loom_serve_text_prefix_disk_match_t mb = {};
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     ta.data(), &ma));
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     tb.data(), &mb));

  // Enqueue the third write first so the worker begins writing outside
  // store->mutex, then immediately enqueue reads on BOTH ta and tb so both
  // entries have active_reads > 0 when execute_write acquires store->mutex and
  // runs Pass 3 eviction (selecting unpinned tb over older pinned ta).
  ASSERT_TRUE(loom_serve_text_prefix_disk_store_enqueue_write_pinned(
      store, 4, 4, false, /*pinned=*/false, 0, 0, nullptr, tc.data(), sc));
  loom_runtime_snapshot_release(sc);
  std::vector<loom_serve_text_prefix_disk_read_t*> reads;
  for (int i = 0; i < 4; ++i) {
    loom_serve_text_prefix_disk_read_t* ra = nullptr;
    IREE_ASSERT_OK(loom_serve_text_prefix_disk_store_enqueue_read(
        store, ma.entry_id, nullptr, nullptr, &ra));
    reads.push_back(ra);
    loom_serve_text_prefix_disk_read_t* rb = nullptr;
    iree_status_t st_b = loom_serve_text_prefix_disk_store_enqueue_read(
        store, mb.entry_id, nullptr, nullptr, &rb);
    if (iree_status_is_ok(st_b)) {
      reads.push_back(rb);
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, st_b);
    }
  }
  loom_serve_text_prefix_disk_store_flush_for_test(store);
  for (auto* r : reads) {
    loom_serve_text_prefix_disk_read_cancel_and_release(r);
  }
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     ta.data(), &ma));
  EXPECT_FALSE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                      tb.data(), &mb));
  EXPECT_TRUE(loom_serve_text_prefix_disk_store_find(store, 0, nullptr, 5,
                                                     tc.data(), &m));
  loom_serve_text_prefix_disk_store_destroy(store);
}

}  // namespace
