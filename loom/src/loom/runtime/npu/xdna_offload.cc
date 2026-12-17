// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/npu/xdna_offload.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#if defined(_WIN32)
#include "loom/compat/pthread_win32.h"
#else
#include <pthread.h>
#endif
#include <sched.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define LOOM_NPU_HAVE_X86_AVX512_DISPATCH 1
#else
#define LOOM_NPU_HAVE_X86_AVX512_DISPATCH 0
#endif

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kExpectedSchemaVersion = 1;
constexpr uint32_t kMaxTileTokensCap = 4096;
constexpr uint32_t kMStep = 256;
constexpr size_t kBfpBlock = 8;
constexpr size_t kBfpBlockBytes = 9;
constexpr size_t kMaxStagingPoolBytes = 128ull * 1024ull * 1024ull;

constexpr uint32_t kG4MinWidth = 256;
constexpr uint32_t kG4MaxWidth = 16384;
constexpr uint32_t kG4WidthMultiple = 256;
constexpr uint32_t kQsaHeadWidth = 512;
constexpr uint32_t kSharedFfnHidden = 512;
constexpr uint32_t kSharedFfnDim = 2048;

constexpr uint32_t kDefaultWatchdogMs = 5000;
constexpr uint32_t kDefaultDrainGraceMs = 250;

// XRT 2.21.0 verified binary constants (Strix Halo amdxdna).
constexpr uint32_t kXclBoFlagsCacheable = 1u << 24;
constexpr uint32_t kXrtBoFlagsHostOnly = 1u << 29;
constexpr int kXclBoSyncToDevice = 0;
constexpr int kXclBoSyncFromDevice = 1;
constexpr uint8_t kXrtAccessModeShared = 1;
constexpr int kErtCmdStateCompleted = 4;
constexpr int kErtCmdStateError = 5;
constexpr int kErtCmdStateAbort = 6;
constexpr int kErtCmdStateNoResponse = 9;
constexpr int kErtCmdStateSkError = 10;
constexpr int kErtCmdStateSkCrashed = 11;

enum WeightSlot : size_t {
  kSlotGdnZ = 0,
  kSlotGdnOutHi = 1,
  kSlotQsaQHi = 2,
  kSlotQsaOutHi = 3,
  kSlotSharedGate = 4,
  kSlotSharedUp = 5,
  kSlotSharedDown = 6,
  kSlotCount = 7,
};

uint32_t ReadEnvUint32(const char* name, uint32_t fallback) {
  const char* val = std::getenv(name);
  if (val == nullptr || val[0] == '\0') return fallback;
  char* end = nullptr;
  unsigned long parsed = std::strtoul(val, &end, 10);
  if (end == val || *end != '\0' ||
      parsed > std::numeric_limits<uint32_t>::max()) {
    return fallback;
  }
  return static_cast<uint32_t>(parsed);
}

// Process-lifetime quarantine sink for unretirable DMA buffers / XRT runtime.
// Intentionally never destroyed so freed host/device memory is never reused
// while an unretirable hardware transfer may still be active.
void QuarantineResource(std::shared_ptr<void> res) {
  if (!res) return;
  static std::mutex* mu = new std::mutex();
  static std::vector<std::shared_ptr<void>>* leaked =
      new std::vector<std::shared_ptr<void>>();
  std::lock_guard<std::mutex> lock(*mu);
  leaked->push_back(std::move(res));
}

// ---------------------------------------------------------------------------
// Minimal zero-exception JSON parser
// ---------------------------------------------------------------------------

struct JsonVal {
  enum class Kind { Null, Bool, Int, Double, String, Array, Object };
  Kind kind = Kind::Null;
  bool b = false;
  int64_t i64 = 0;
  double num = 0.0;
  std::string str;
  std::vector<JsonVal> arr;
  std::map<std::string, JsonVal> obj;

  const JsonVal* Find(const std::string& k) const {
    if (kind != Kind::Object) return nullptr;
    auto it = obj.find(k);
    return (it == obj.end()) ? nullptr : &it->second;
  }

  bool AsInt64(int64_t* out) const {
    if (kind == Kind::Int) {
      *out = i64;
      return true;
    }
    return false;
  }

  bool AsUint64(uint64_t* out) const {
    if (kind == Kind::Int && i64 >= 0) {
      *out = static_cast<uint64_t>(i64);
      return true;
    }
    return false;
  }

  bool AsString(std::string* out) const {
    if (kind != Kind::String) return false;
    *out = str;
    return true;
  }

  bool AsBool(bool* out) const {
    if (kind != Kind::Bool) return false;
    *out = b;
    return true;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}

  bool Parse(JsonVal* out, std::string* err) {
    SkipWs();
    if (!ParseVal(out, err)) return false;
    SkipWs();
    if (i_ != s_.size()) {
      *err = "trailing characters in JSON";
      return false;
    }
    return true;
  }

 private:
  const std::string& s_;
  size_t i_ = 0;

  void SkipWs() {
    while (i_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[i_]))) {
      ++i_;
    }
  }

  bool Eof() const { return i_ >= s_.size(); }

  bool ParseVal(JsonVal* out, std::string* err) {
    SkipWs();
    if (Eof()) {
      *err = "unexpected EOF in JSON";
      return false;
    }
    char c = s_[i_];
    if (c == '{') return ParseObj(out, err);
    if (c == '[') return ParseArr(out, err);
    if (c == '"') {
      out->kind = JsonVal::Kind::String;
      return ParseStr(&out->str, err);
    }
    if (c == 't') {
      if (s_.compare(i_, 4, "true") != 0) {
        *err = "invalid token starting with 't'";
        return false;
      }
      i_ += 4;
      out->kind = JsonVal::Kind::Bool;
      out->b = true;
      return true;
    }
    if (c == 'f') {
      if (s_.compare(i_, 5, "false") != 0) {
        *err = "invalid token starting with 'f'";
        return false;
      }
      i_ += 5;
      out->kind = JsonVal::Kind::Bool;
      out->b = false;
      return true;
    }
    if (c == 'n') {
      if (s_.compare(i_, 4, "null") != 0) {
        *err = "invalid token starting with 'n'";
        return false;
      }
      i_ += 4;
      out->kind = JsonVal::Kind::Null;
      return true;
    }
    return ParseNum(out, err);
  }

  bool ParseStr(std::string* out, std::string* err) {
    if (Eof() || s_[i_] != '"') {
      *err = "expected '\"'";
      return false;
    }
    ++i_;
    out->clear();
    while (!Eof()) {
      char c = s_[i_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (Eof()) {
          *err = "unterminated escape in JSON string";
          return false;
        }
        char e = s_[i_++];
        switch (e) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            if (i_ + 4 > s_.size()) {
              *err = "truncated \\u escape in JSON";
              return false;
            }
            unsigned code = 0;
            for (int k = 0; k < 4; ++k) {
              char hc = s_[i_++];
              code <<= 4;
              if (hc >= '0' && hc <= '9') code |= unsigned(hc - '0');
              else if (hc >= 'a' && hc <= 'f') code |= unsigned(hc - 'a' + 10);
              else if (hc >= 'A' && hc <= 'F') code |= unsigned(hc - 'A' + 10);
              else {
                *err = "invalid hex in \\u escape";
                return false;
              }
            }
            if (code < 0x80u) {
              out->push_back(static_cast<char>(code));
            } else {
              out->push_back('?');
            }
            break;
          }
          default:
            out->push_back(e);
            break;
        }
      } else {
        out->push_back(c);
      }
    }
    *err = "unterminated JSON string";
    return false;
  }

  bool ParseNum(JsonVal* out, std::string* err) {
    size_t start = i_;
    bool is_float = false;
    if (!Eof() && s_[i_] == '-') ++i_;
    if (Eof() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) {
      *err = "invalid JSON number";
      return false;
    }
    while (!Eof() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    if (!Eof() && s_[i_] == '.') {
      is_float = true;
      ++i_;
      if (Eof() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) {
        *err = "invalid fractional JSON number";
        return false;
      }
      while (!Eof() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    if (!Eof() && (s_[i_] == 'e' || s_[i_] == 'E')) {
      is_float = true;
      ++i_;
      if (!Eof() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
      if (Eof() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) {
        *err = "invalid exponent in JSON number";
        return false;
      }
      while (!Eof() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    std::string tok = s_.substr(start, i_ - start);
    if (!is_float) {
      char* end = nullptr;
      errno = 0;
      long long v = std::strtoll(tok.c_str(), &end, 10);
      if (errno == 0 && end == tok.c_str() + tok.size()) {
        out->kind = JsonVal::Kind::Int;
        out->i64 = static_cast<int64_t>(v);
        out->num = static_cast<double>(v);
        return true;
      }
    }
    char* end = nullptr;
    errno = 0;
    double d = std::strtod(tok.c_str(), &end);
    if (errno != 0 || end != tok.c_str() + tok.size()) {
      *err = "number out of range in JSON";
      return false;
    }
    out->kind = JsonVal::Kind::Double;
    out->num = d;
    return true;
  }

  bool ParseArr(JsonVal* out, std::string* err) {
    ++i_;  // '['
    out->kind = JsonVal::Kind::Array;
    out->arr.clear();
    SkipWs();
    if (!Eof() && s_[i_] == ']') {
      ++i_;
      return true;
    }
    while (true) {
      JsonVal elem;
      if (!ParseVal(&elem, err)) return false;
      out->arr.push_back(std::move(elem));
      SkipWs();
      if (Eof()) {
        *err = "unterminated JSON array";
        return false;
      }
      char c = s_[i_++];
      if (c == ']') return true;
      if (c != ',') {
        *err = "expected ',' or ']' in JSON array";
        return false;
      }
    }
  }

  bool ParseObj(JsonVal* out, std::string* err) {
    ++i_;  // '{'
    out->kind = JsonVal::Kind::Object;
    out->obj.clear();
    SkipWs();
    if (!Eof() && s_[i_] == '}') {
      ++i_;
      return true;
    }
    while (true) {
      SkipWs();
      std::string key;
      if (!ParseStr(&key, err)) return false;
      SkipWs();
      if (Eof() || s_[i_] != ':') {
        *err = "expected ':' in JSON object";
        return false;
      }
      ++i_;
      JsonVal val;
      if (!ParseVal(&val, err)) return false;
      out->obj[std::move(key)] = std::move(val);
      SkipWs();
      if (Eof()) {
        *err = "unterminated JSON object";
        return false;
      }
      char c = s_[i_++];
      if (c == '}') return true;
      if (c != ',') {
        *err = "expected ',' or '}' in JSON object";
        return false;
      }
    }
  }
};

bool ParseJsonFile(const fs::path& path, JsonVal* out, std::string* err) {
  std::ifstream f(path);
  if (!f) {
    *err = "cannot open JSON file: " + path.string();
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  if (f.bad()) {
    *err = "failed reading JSON file: " + path.string();
    return false;
  }
  return JsonParser(ss.str()).Parse(out, err);
}

// ---------------------------------------------------------------------------
// Streaming FIPS 180-4 SHA-256 (zero external crypto dependency)
// ---------------------------------------------------------------------------

class Sha256 {
 public:
  void Update(const uint8_t* data, size_t len) {
    total_bytes_ += len;
    size_t off = 0;
    if (buf_len_ > 0) {
      size_t take = std::min(len, size_t(64) - buf_len_);
      std::memcpy(buf_ + buf_len_, data, take);
      buf_len_ += take;
      off += take;
      if (buf_len_ == 64) {
        Compress(buf_);
        buf_len_ = 0;
      }
    }
    while (off + 64 <= len) {
      Compress(data + off);
      off += 64;
    }
    if (off < len) {
      buf_len_ = len - off;
      std::memcpy(buf_, data + off, buf_len_);
    }
  }

  std::string FinalHex() {
    uint64_t bit_len = total_bytes_ * 8u;
    uint8_t pad[128] = {};
    pad[0] = 0x80u;
    size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
    Update(pad, pad_len);
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
      len_be[7 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    Update(len_be, 8);
    char hex[65];
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
      uint32_t v = h_[i];
      for (int j = 0; j < 8; ++j) {
        hex[i * 8 + (7 - j)] = kHex[(v >> (j * 4)) & 0xFu];
      }
    }
    hex[64] = '\0';
    return std::string(hex);
  }

 private:
  static inline uint32_t Rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
  }

  void Compress(const uint8_t blk[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
             (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 =
          Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 =
          Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t s1 = Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = hh + s1 + ch + kK[i] + w[i];
      uint32_t s0 = Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = s0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += hh;
  }

  uint32_t h_[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  uint8_t buf_[64] = {};
  size_t buf_len_ = 0;
  uint64_t total_bytes_ = 0;
};

bool HashFileSha256(const fs::path& path,
                    uint64_t* out_size,
                    std::string* out_hex,
                    std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    *err = "cannot open weights file: " + path.string();
    return false;
  }
  std::vector<uint8_t> chunk(1u << 20);
  Sha256 hasher;
  uint64_t total = 0;
  while (f) {
    f.read(reinterpret_cast<char*>(chunk.data()),
           static_cast<std::streamsize>(chunk.size()));
    std::streamsize n = f.gcount();
    if (n > 0) {
      hasher.Update(chunk.data(), static_cast<size_t>(n));
      total += static_cast<uint64_t>(n);
    }
  }
  if (f.bad()) {
    *err = "I/O error hashing weights file: " + path.string();
    return false;
  }
  *out_size = total;
  *out_hex = hasher.FinalHex();
  return true;
}

// ---------------------------------------------------------------------------
// BF16 / BFP16EBS8 math, C32 weight repacking, and FP32 Shared SiLU(gate)*up
// ---------------------------------------------------------------------------

inline float Bf16ToF32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t F32ToBf16Rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

void DecodeBfp16ToF32(const uint8_t* src, size_t num_elems, float* dst) {
  const size_t nblk = num_elems / kBfpBlock;
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = src + b * kBfpBlockBytes;
    const int exp = static_cast<int>(blk[0]) - 127 - 6;
    const float scale = std::ldexp(1.0f, exp);
    for (size_t j = 0; j < kBfpBlock; ++j) {
      int8_t m = static_cast<int8_t>(blk[1 + j]);
      dst[b * kBfpBlock + j] = static_cast<float>(m) * scale;
    }
  }
}

void SharedSiluMulScalar(const uint16_t* gate,
                         const uint16_t* up,
                         uint16_t* out,
                         size_t n_elems) {
  for (size_t i = 0; i < n_elems; ++i) {
    float g = Bf16ToF32(gate[i]);
    float u = Bf16ToF32(up[i]);
    float e = std::exp(-std::fabs(g));
    float sig = (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    out[i] = F32ToBf16Rne(g * sig * u);
  }
}

#if LOOM_NPU_HAVE_X86_AVX512_DISPATCH
__attribute__((target("avx512f,avx512bw,avx512vl")))
static inline __m512 Avx512ExpNegF32(__m512 neg_abs_x) {
  const __m512 v_min_x = _mm512_set1_ps(-87.33654475f);
  __m512 x = _mm512_max_ps(neg_abs_x, v_min_x);
  const __m512 v_log2e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 v_ln2_hi = _mm512_set1_ps(0.693359375f);
  const __m512 v_ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

  __m512 z = _mm512_roundscale_ps(
      _mm512_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(z, v_ln2_hi, x);
  r = _mm512_fnmadd_ps(z, v_ln2_lo, r);

  const __m512 c6 = _mm512_set1_ps(1.38888889e-3f);
  const __m512 c5 = _mm512_set1_ps(8.33333333e-3f);
  const __m512 c4 = _mm512_set1_ps(4.16666667e-2f);
  const __m512 c3 = _mm512_set1_ps(1.66666667e-1f);
  const __m512 c2 = _mm512_set1_ps(5.00000000e-1f);
  const __m512 c1 = _mm512_set1_ps(1.0f);

  __m512 p = _mm512_fmadd_ps(c6, r, c5);
  p = _mm512_fmadd_ps(p, r, c4);
  p = _mm512_fmadd_ps(p, r, c3);
  p = _mm512_fmadd_ps(p, r, c2);
  p = _mm512_fmadd_ps(p, r, c1);
  p = _mm512_fmadd_ps(p, r, c1);

  __m512i ki = _mm512_cvtps_epi32(z);
  __m512i exp_bits =
      _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
  __m512 pow2k = _mm512_castsi512_ps(exp_bits);
  __m512 res = _mm512_mul_ps(p, pow2k);
  __mmask16 under = _mm512_cmp_ps_mask(neg_abs_x, v_min_x, _CMP_LT_OQ);
  return _mm512_mask_blend_ps(under, res, _mm512_setzero_ps());
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void SharedSiluMulAvx512(const uint16_t* __restrict gate,
                                const uint16_t* __restrict up,
                                uint16_t* __restrict out,
                                size_t n_elems) {
  const __m512 v_one = _mm512_set1_ps(1.0f);
  const __m512 v_zero = _mm512_setzero_ps();
  const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
  const __m512i v_sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  const __m512i v_rne_base = _mm512_set1_epi32(0x7FFF);
  const __m512i v_one_i = _mm512_set1_epi32(1);

  size_t i = 0;
  for (; i + 16 <= n_elems; i += 16) {
    __m256i g16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate + i));
    __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(up + i));
    __m512 gf = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(g16), 16));
    __m512 uf = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));

    __m512i gbits = _mm512_castps_si512(gf);
    __m512 neg_abs_g = _mm512_castsi512_ps(
        _mm512_or_si512(_mm512_and_si512(gbits, v_abs_mask), v_sign_bit));
    __m512 e = Avx512ExpNegF32(neg_abs_g);
    __m512 denom = _mm512_add_ps(v_one, e);
    __mmask16 pos_mask = _mm512_cmp_ps_mask(gf, v_zero, _CMP_GE_OQ);
    __m512 num = _mm512_mask_blend_ps(pos_mask, e, v_one);
    __m512 sig = _mm512_div_ps(num, denom);
    __m512 prod = _mm512_mul_ps(_mm512_mul_ps(gf, sig), uf);

    __m512i pbits = _mm512_castps_si512(prod);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(pbits, 16), v_one_i);
    __m512i rounded = _mm512_srli_epi32(
        _mm512_add_epi32(pbits, _mm512_add_epi32(v_rne_base, lsb)), 16);
    __m256i packed = _mm512_cvtepi32_epi16(rounded);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
  }
  if (i < n_elems) {
    SharedSiluMulScalar(gate + i, up + i, out + i, n_elems - i);
  }
}
#endif

void SharedSiluMulBf16(const uint16_t* gate,
                       const uint16_t* up,
                       uint16_t* out,
                       size_t n_elems) {
#if LOOM_NPU_HAVE_X86_AVX512_DISPATCH
  static const bool kHasAvx512 = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl");
  }();
  if (kHasAvx512) {
    SharedSiluMulAvx512(gate, up, out, n_elems);
    return;
  }
#endif
  SharedSiluMulScalar(gate, up, out, n_elems);
}

// Bit-exact match to `npu/bench/bench_npu_gemm.cpp` (`shuffle_bfp16_tiles` +
// `pack_weights_bfp16_c32` + `pack_weights_bf16_c32`).
void ShuffleBfp16Tiles(const uint8_t* __restrict src,
                       uint8_t* __restrict dst,
                       size_t height,
                       size_t width,
                       size_t tile_h,
                       size_t tile_w) {
  const size_t row_bytes = (width / kBfpBlock) * kBfpBlockBytes;
  const size_t ty_cnt = height / tile_h;
  const size_t tx_cnt = width / tile_w;
  const size_t sy_cnt = tile_h / kBfpBlock;
  const size_t sx_cnt = tile_w / kBfpBlock;
  const size_t tile_row_bytes = sx_cnt * kBfpBlockBytes;

  for (size_t ty = 0; ty < ty_cnt; ++ty) {
    for (size_t tx = 0; tx < tx_cnt; ++tx) {
      size_t out_off = 0;
      for (size_t sy = 0; sy < sy_cnt; ++sy) {
        const size_t base_r = ty * tile_h + sy * kBfpBlock;
        for (size_t sx = 0; sx < sx_cnt; ++sx) {
          const size_t col_byte = (tx * sx_cnt + sx) * kBfpBlockBytes;
          for (size_t i = 0; i < kBfpBlock; ++i) {
            const uint8_t* sptr = src + (base_r + i) * row_bytes + col_byte;
            const size_t dr = ty * tile_h + (out_off / tile_row_bytes);
            const size_t dc = tx * tile_row_bytes + (out_off % tile_row_bytes);
            std::memcpy(dst + dr * row_bytes + dc, sptr, kBfpBlockBytes);
            out_off += kBfpBlockBytes;
          }
        }
      }
    }
  }
}

std::vector<uint8_t> PackWeightsBfp16C32(const uint8_t* raw_nk,
                                         size_t n,
                                         size_t k,
                                         size_t tile_n,
                                         size_t tile_k,
                                         size_t columns) {
  const size_t row_bytes = (k / kBfpBlock) * kBfpBlockBytes;
  const size_t total_bytes = n * row_bytes;
  std::vector<uint8_t> shuffled(total_bytes);
  ShuffleBfp16Tiles(raw_nk, shuffled.data(), n, k, tile_n, tile_k);

  const size_t n_block = columns * tile_n;
  const size_t n_passes = n / n_block;
  const size_t k_tiles = k / tile_k;
  const size_t tile_row_bytes = (tile_k / kBfpBlock) * kBfpBlockBytes;
  const size_t tile_bytes = tile_n * tile_row_bytes;

  std::vector<uint8_t> out(total_bytes);
  for (size_t np = 0; np < n_passes; ++np) {
    for (size_t c = 0; c < columns; ++c) {
      for (size_t kt = 0; kt < k_tiles; ++kt) {
        uint8_t* dst =
            out.data() + ((np * columns + c) * k_tiles + kt) * tile_bytes;
        const size_t base_r = np * n_block + c * tile_n;
        const size_t base_cb = kt * tile_row_bytes;
        for (size_t r = 0; r < tile_n; ++r) {
          std::memcpy(dst + r * tile_row_bytes,
                      shuffled.data() + (base_r + r) * row_bytes + base_cb,
                      tile_row_bytes);
        }
      }
    }
  }
  return out;
}

std::vector<uint8_t> PackWeightsBf16C32(const uint16_t* raw_nk,
                                        size_t n,
                                        size_t k,
                                        size_t tile_n,
                                        size_t tile_k,
                                        size_t columns) {
  const size_t n_block = columns * tile_n;
  const size_t n_passes = n / n_block;
  const size_t k_tiles = k / tile_k;
  const size_t tile_elems = tile_n * tile_k;
  std::vector<uint16_t> out_u16(n * k);
  for (size_t np = 0; np < n_passes; ++np) {
    for (size_t c = 0; c < columns; ++c) {
      for (size_t kt = 0; kt < k_tiles; ++kt) {
        uint16_t* dst =
            out_u16.data() + ((np * columns + c) * k_tiles + kt) * tile_elems;
        const size_t base_r = np * n_block + c * tile_n;
        const size_t base_c = kt * tile_k;
        for (size_t rn = 0; rn < tile_n; ++rn) {
          const uint16_t* src_row = raw_nk + (base_r + rn) * k + base_c;
          for (size_t kk = 0; kk < tile_k; ++kk) {
            dst[kk * tile_n + rn] = src_row[kk];
          }
        }
      }
    }
  }
  std::vector<uint8_t> out_bytes(out_u16.size() * 2);
  std::memcpy(out_bytes.data(), out_u16.data(), out_bytes.size());
  return out_bytes;
}

// ---------------------------------------------------------------------------
// Manifest structures & validation (exact Task 3 schema_version: 1)
// ---------------------------------------------------------------------------

struct WeightEntry {
  uint32_t layer = 0;
  WeightSlot slot = kSlotCount;
  uint64_t offset = 0;
  uint64_t byte_len = 0;
  uint32_t rows = 0;  // N
  uint32_t cols = 0;  // K
  std::string dtype;  // "bfp16ebs8" | "bf16"
};

struct ParsedManifest {
  fs::path manifest_dir;
  fs::path weights_path;
  std::string optional_xclbin_dir;
  uint64_t weights_byte_len = 0;
  std::string weights_sha256;
  uint32_t num_layers = 0;
  // Active output widths per loom_npu_op_t (SHARED_FFN returns 2048 when on).
  std::array<uint32_t, LOOM_NPU_OP_COUNT> op_widths = {};
  uint32_t shared_ffn_hidden = 0;  // 0 or 512 from split_config["shared_ffn"].
  std::array<std::string, LOOM_NPU_OP_COUNT> op_dtypes;
  // Entries strictly filtered to [begin_layer, end_layer), indexed by
  // [layer - begin_layer][WeightSlot].
  std::vector<std::array<bool, kSlotCount>> has_entry;
  std::vector<std::array<WeightEntry, kSlotCount>> layer_entries;
};

bool ValidateG4Width(const char* name,
                     int64_t val,
                     uint32_t full_width,
                     bool require_512,
                     std::string* err) {
  if (val < 0 || static_cast<uint64_t>(val) > full_width) {
    *err = std::string("split_config[") + name + "]=" + std::to_string(val) +
           " out of range [0, " + std::to_string(full_width) + "]";
    return false;
  }
  uint32_t n = static_cast<uint32_t>(val);
  if (n != 0) {
    if (n < kG4MinWidth || n > kG4MaxWidth || (n % kG4WidthMultiple) != 0) {
      *err = std::string("split_config[") + name + "]=" + std::to_string(n) +
             " violates range(256,16384) / multiple_of(256)";
      return false;
    }
    if (require_512 && (n % kQsaHeadWidth) != 0) {
      *err = std::string("split_config[") + name + "]=" + std::to_string(n) +
             " must be a multiple of 512 (whole QSA head pair)";
      return false;
    }
  }
  uint32_t rem = full_width - n;
  if (rem != 0) {
    if (rem < kG4MinWidth || rem > kG4MaxWidth ||
        (rem % kG4WidthMultiple) != 0) {
      *err = std::string("GPU remainder for ") + name + " (" +
             std::to_string(rem) +
             ") violates range(256,16384) / multiple_of(256)";
      return false;
    }
  }
  return true;
}

loom_npu_op_t SlotToOp(WeightSlot slot) {
  switch (slot) {
    case kSlotGdnZ:
      return LOOM_NPU_OP_GDN_Z;
    case kSlotGdnOutHi:
      return LOOM_NPU_OP_GDN_OUT_HI;
    case kSlotQsaQHi:
      return LOOM_NPU_OP_QSA_Q_HI;
    case kSlotQsaOutHi:
      return LOOM_NPU_OP_QSA_OUT_HI;
    case kSlotSharedGate:
    case kSlotSharedUp:
    case kSlotSharedDown:
      return LOOM_NPU_OP_SHARED_FFN;
    default:
      return LOOM_NPU_OP_COUNT;
  }
}

bool MapEntrySlot(const std::string& op,
                  const std::string& subop,
                  WeightSlot* out_slot) {
  if (op == "gdn_z" && subop.empty()) {
    *out_slot = kSlotGdnZ;
    return true;
  }
  if (op == "gdn_out_hi" && subop.empty()) {
    *out_slot = kSlotGdnOutHi;
    return true;
  }
  if (op == "qsa_q_hi" && subop.empty()) {
    *out_slot = kSlotQsaQHi;
    return true;
  }
  if (op == "qsa_out_hi" && subop.empty()) {
    *out_slot = kSlotQsaOutHi;
    return true;
  }
  if (op == "shared_ffn") {
    if (subop == "gate" || subop == "shared_gate") {
      *out_slot = kSlotSharedGate;
      return true;
    }
    if (subop == "up" || subop == "shared_up") {
      *out_slot = kSlotSharedUp;
      return true;
    }
    if (subop == "down" || subop == "shared_down") {
      *out_slot = kSlotSharedDown;
      return true;
    }
  }
  return false;
}

bool ParseAndValidateManifest(const char* manifest_path,
                              uint32_t begin_layer,
                              uint32_t end_layer,
                              uint32_t max_tile_tokens,
                              ParsedManifest* out,
                              std::string* err) {
  if (manifest_path == nullptr || manifest_path[0] == '\0') {
    *err = "manifest_path is null or empty";
    return false;
  }
  if (max_tile_tokens == 0 || max_tile_tokens > kMaxTileTokensCap ||
      (max_tile_tokens % kMStep) != 0) {
    *err = "max_tile_tokens must be in (0, 4096] and a multiple of 256";
    return false;
  }
  if (begin_layer >= end_layer) {
    *err = "begin_layer must be strictly less than end_layer";
    return false;
  }

  fs::path mf_path(manifest_path);
  JsonVal root;
  if (!ParseJsonFile(mf_path, &root, err)) return false;
  if (root.kind != JsonVal::Kind::Object) {
    *err = "manifest root must be a JSON object";
    return false;
  }

  int64_t schema_v = 0;
  const JsonVal* sv = root.Find("schema_version");
  if (!sv || !sv->AsInt64(&schema_v) || schema_v != kExpectedSchemaVersion) {
    *err = "unsupported or missing manifest schema_version (expected 1)";
    return false;
  }

  if (const JsonVal* wl = root.Find("weight_layout")) {
    std::string layout;
    if (!wl->AsString(&layout) || layout != "row_major_nk") {
      *err = "unsupported weight_layout (expected row_major_nk)";
      return false;
    }
  }

  int64_t num_layers_i64 = 0;
  const JsonVal* nl = root.Find("num_layers");
  if (!nl || !nl->AsInt64(&num_layers_i64) || num_layers_i64 <= 0 ||
      num_layers_i64 > 1024) {
    *err = "invalid or missing manifest num_layers";
    return false;
  }
  out->num_layers = static_cast<uint32_t>(num_layers_i64);
  if (end_layer > out->num_layers) {
    *err = "end_layer exceeds manifest num_layers";
    return false;
  }

  std::string weights_file;
  const JsonVal* wf = root.Find("weights_file");
  if (!wf || !wf->AsString(&weights_file) || weights_file.empty()) {
    *err = "missing or empty weights_file";
    return false;
  }
  out->manifest_dir = mf_path.parent_path();
  fs::path wp(weights_file);
  out->weights_path = wp.is_absolute() ? wp : (out->manifest_dir / wp);

  if (const JsonVal* xd = root.Find("xclbin_dir")) {
    std::string s;
    if (!xd->AsString(&s)) {
      *err = "manifest xclbin_dir must be a string";
      return false;
    }
    out->optional_xclbin_dir = std::move(s);
  }

  const JsonVal* wbl = root.Find("weights_byte_len");
  if (!wbl || !wbl->AsUint64(&out->weights_byte_len)) {
    *err = "invalid or missing weights_byte_len";
    return false;
  }

  const JsonVal* wsha = root.Find("weights_sha256");
  if (!wsha || !wsha->AsString(&out->weights_sha256) ||
      out->weights_sha256.size() != 64) {
    *err = "invalid or missing 64-char weights_sha256";
    return false;
  }
  for (char c : out->weights_sha256) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
      *err = "weights_sha256 must be lowercase hex";
      return false;
    }
  }

  // Validate split_config.
  const JsonVal* sc = root.Find("split_config");
  if (!sc || sc->kind != JsonVal::Kind::Object) {
    *err = "missing or invalid split_config";
    return false;
  }
  static constexpr const char* kOpNames[LOOM_NPU_OP_COUNT] = {
      "gdn_z", "gdn_out_hi", "qsa_q_hi", "qsa_out_hi", "shared_ffn",
  };
  for (const auto& [k, _] : sc->obj) {
    bool allowed = (k == "dtypes" || k == "bfp_rounding");
    for (const char* oname : kOpNames) {
      if (k == oname) allowed = true;
    }
    if (!allowed) {
      *err = "unknown key in split_config: " + k;
      return false;
    }
  }

  int64_t n_gdn_z = 0, n_gdn_out = 0, n_qsa_q = 0, n_qsa_out = 0, n_sh = 0;
  auto req_int = [&](const char* k, int64_t* dst) -> bool {
    const JsonVal* v = sc->Find(k);
    if (!v || !v->AsInt64(dst)) {
      *err = std::string("split_config[") + k + "] must be an integer";
      return false;
    }
    return true;
  };
  if (!req_int("gdn_z", &n_gdn_z) || !req_int("gdn_out_hi", &n_gdn_out) ||
      !req_int("qsa_q_hi", &n_qsa_q) || !req_int("qsa_out_hi", &n_qsa_out) ||
      !req_int("shared_ffn", &n_sh)) {
    return false;
  }
  if (!ValidateG4Width("gdn_z", n_gdn_z, 4096, false, err) ||
      !ValidateG4Width("gdn_out_hi", n_gdn_out, 2048, false, err) ||
      !ValidateG4Width("qsa_q_hi", n_qsa_q, 8192, true, err) ||
      !ValidateG4Width("qsa_out_hi", n_qsa_out, 2048, false, err)) {
    return false;
  }
  if (n_sh != 0 && n_sh != static_cast<int64_t>(kSharedFfnHidden)) {
    *err = "split_config[shared_ffn] must be 0 or 512";
    return false;
  }

  out->op_widths[LOOM_NPU_OP_GDN_Z] = static_cast<uint32_t>(n_gdn_z);
  out->op_widths[LOOM_NPU_OP_GDN_OUT_HI] = static_cast<uint32_t>(n_gdn_out);
  out->op_widths[LOOM_NPU_OP_QSA_Q_HI] = static_cast<uint32_t>(n_qsa_q);
  out->op_widths[LOOM_NPU_OP_QSA_OUT_HI] = static_cast<uint32_t>(n_qsa_out);
  out->shared_ffn_hidden = static_cast<uint32_t>(n_sh);
  out->op_widths[LOOM_NPU_OP_SHARED_FFN] = (n_sh == 512) ? kSharedFfnDim : 0u;

  for (size_t i = 0; i < LOOM_NPU_OP_COUNT; ++i) {
    out->op_dtypes[i] = "bfp16ebs8";
  }
  if (const JsonVal* dts = sc->Find("dtypes")) {
    if (dts->kind != JsonVal::Kind::Object) {
      *err = "split_config.dtypes must be an object";
      return false;
    }
    for (const auto& [k, v] : dts->obj) {
      int idx = -1;
      for (int i = 0; i < LOOM_NPU_OP_COUNT; ++i) {
        if (k == kOpNames[i]) idx = i;
      }
      if (idx < 0) {
        *err = "unknown op in split_config.dtypes: " + k;
        return false;
      }
      std::string dt;
      if (!v.AsString(&dt) || (dt != "bfp16ebs8" && dt != "bf16")) {
        *err = "invalid dtype in split_config.dtypes for " + k;
        return false;
      }
      out->op_dtypes[static_cast<size_t>(idx)] = dt;
    }
  }

  // Verify weights file byte length and SHA-256 against actual bytes on disk.
  uint64_t actual_bytes = 0;
  std::string actual_sha;
  if (!HashFileSha256(out->weights_path, &actual_bytes, &actual_sha, err)) {
    return false;
  }
  if (actual_bytes != out->weights_byte_len) {
    *err = "weights_file byte_len mismatch (actual=" +
           std::to_string(actual_bytes) +
           ", manifest=" + std::to_string(out->weights_byte_len) + ")";
    return false;
  }
  if (actual_sha != out->weights_sha256) {
    *err = "weights_sha256 mismatch (actual=" + actual_sha +
           ", manifest=" + out->weights_sha256 + ")";
    return false;
  }

  // Parse entries and index strictly [begin_layer, end_layer).
  const JsonVal* entries_val = root.Find("entries");
  if (!entries_val || entries_val->kind != JsonVal::Kind::Array) {
    *err = "missing or invalid manifest entries array";
    return false;
  }
  const size_t num_slice_layers = static_cast<size_t>(end_layer - begin_layer);
  out->has_entry.assign(num_slice_layers, {});
  out->layer_entries.assign(num_slice_layers, {});

  for (const auto& ev : entries_val->arr) {
    if (ev.kind != JsonVal::Kind::Object) {
      *err = "manifest entry must be an object";
      return false;
    }
    int64_t layer_i = -1, rows_i = 0, cols_i = 0;
    uint64_t offset = 0, byte_len = 0;
    std::string op_s, subop_s, dtype_s;
    const JsonVal* f_layer = ev.Find("layer");
    const JsonVal* f_op = ev.Find("op");
    const JsonVal* f_subop = ev.Find("subop");
    const JsonVal* f_off = ev.Find("offset");
    const JsonVal* f_bl = ev.Find("byte_len");
    const JsonVal* f_rows = ev.Find("rows");
    const JsonVal* f_cols = ev.Find("cols");
    const JsonVal* f_dt = ev.Find("dtype");
    if (!f_layer || !f_layer->AsInt64(&layer_i) || layer_i < 0 ||
        static_cast<uint64_t>(layer_i) >= out->num_layers ||
        !f_op || !f_op->AsString(&op_s) ||
        !f_subop || !f_subop->AsString(&subop_s) ||
        !f_off || !f_off->AsUint64(&offset) ||
        !f_bl || !f_bl->AsUint64(&byte_len) ||
        !f_rows || !f_rows->AsInt64(&rows_i) || rows_i <= 0 ||
        !f_cols || !f_cols->AsInt64(&cols_i) || cols_i <= 0 ||
        !f_dt || !f_dt->AsString(&dtype_s)) {
      *err = "malformed entry in manifest";
      return false;
    }
    if (dtype_s != "bfp16ebs8" && dtype_s != "bf16") {
      *err = "unsupported entry dtype: " + dtype_s;
      return false;
    }
    if (dtype_s == "bfp16ebs8" && (cols_i % 8) != 0) {
      *err = "bfp16ebs8 entry cols must be multiple of 8";
      return false;
    }
    uint64_t expected_bl =
        (dtype_s == "bfp16ebs8")
            ? (static_cast<uint64_t>(rows_i) *
               (static_cast<uint64_t>(cols_i) / kBfpBlock) * kBfpBlockBytes)
            : (static_cast<uint64_t>(rows_i) * static_cast<uint64_t>(cols_i) *
               2u);
    if (byte_len != expected_bl) {
      *err = "entry byte_len does not match (rows, cols, dtype)";
      return false;
    }
    if (offset > out->weights_byte_len ||
        byte_len > out->weights_byte_len - offset) {
      *err = "entry offset + byte_len exceeds weights_byte_len";
      return false;
    }
    WeightSlot slot = kSlotCount;
    if (!MapEntrySlot(op_s, subop_s, &slot)) {
      *err = "unknown entry op/subop: " + op_s + "/" + subop_s;
      return false;
    }

    uint32_t layer = static_cast<uint32_t>(layer_i);
    loom_npu_op_t entry_op = SlotToOp(slot);
    if (out->op_widths[entry_op] == 0) {
      *err = "manifest contains stray entry for disabled op " + op_s +
             " at layer " + std::to_string(layer);
      return false;
    }
    bool entry_is_qsa = (layer % 4) == 3;
    if ((entry_op == LOOM_NPU_OP_GDN_Z || entry_op == LOOM_NPU_OP_GDN_OUT_HI) &&
        entry_is_qsa) {
      *err = "manifest contains GDN op " + op_s + " on QSA layer " +
             std::to_string(layer);
      return false;
    }
    if ((entry_op == LOOM_NPU_OP_QSA_Q_HI ||
         entry_op == LOOM_NPU_OP_QSA_OUT_HI) &&
        !entry_is_qsa) {
      *err = "manifest contains QSA op " + op_s + " on GDN layer " +
             std::to_string(layer);
      return false;
    }
    if (dtype_s != out->op_dtypes[entry_op]) {
      *err = "manifest entry dtype (" + dtype_s +
             ") disagrees with split_config.dtypes (" +
             out->op_dtypes[entry_op] + ") for " + op_s;
      return false;
    }

    if (layer < begin_layer || layer >= end_layer) continue;

    size_t li = static_cast<size_t>(layer - begin_layer);
    if (out->has_entry[li][slot]) {
      *err = "duplicate entry for layer " + std::to_string(layer) + " op " +
             op_s;
      return false;
    }
    out->has_entry[li][slot] = true;
    out->layer_entries[li][slot] = WeightEntry{
        layer,
        slot,
        offset,
        byte_len,
        static_cast<uint32_t>(rows_i),
        static_cast<uint32_t>(cols_i),
        dtype_s,
    };
  }

  // Verify completeness and exact dimensions for every layer in [begin, end).
  auto require_slot = [&](size_t li, uint32_t layer, WeightSlot slot,
                          uint32_t exp_rows, uint32_t exp_cols,
                          const char* name) -> bool {
    if (!out->has_entry[li][slot]) {
      *err = "missing manifest entry for layer " + std::to_string(layer) +
             " " + name;
      return false;
    }
    const auto& e = out->layer_entries[li][slot];
    if (e.rows != exp_rows || e.cols != exp_cols) {
      *err = "shape mismatch for layer " + std::to_string(layer) + " " + name;
      return false;
    }
    if (e.dtype != out->op_dtypes[SlotToOp(slot)]) {
      *err = "dtype mismatch for layer " + std::to_string(layer) + " " + name;
      return false;
    }
    return true;
  };

  for (uint32_t layer = begin_layer; layer < end_layer; ++layer) {
    size_t li = static_cast<size_t>(layer - begin_layer);
    bool is_qsa = (layer % 4) == 3;
    if (!is_qsa) {
      if (out->op_widths[LOOM_NPU_OP_GDN_Z] > 0 &&
          !require_slot(li, layer, kSlotGdnZ,
                        out->op_widths[LOOM_NPU_OP_GDN_Z], 2048, "gdn_z")) {
        return false;
      }
      if (out->op_widths[LOOM_NPU_OP_GDN_OUT_HI] > 0 &&
          !require_slot(li, layer, kSlotGdnOutHi,
                        out->op_widths[LOOM_NPU_OP_GDN_OUT_HI], 4096,
                        "gdn_out_hi")) {
        return false;
      }
    } else {
      if (out->op_widths[LOOM_NPU_OP_QSA_Q_HI] > 0 &&
          !require_slot(li, layer, kSlotQsaQHi,
                        out->op_widths[LOOM_NPU_OP_QSA_Q_HI], 2048,
                        "qsa_q_hi")) {
        return false;
      }
      if (out->op_widths[LOOM_NPU_OP_QSA_OUT_HI] > 0 &&
          !require_slot(li, layer, kSlotQsaOutHi,
                        out->op_widths[LOOM_NPU_OP_QSA_OUT_HI], 4096,
                        "qsa_out_hi")) {
        return false;
      }
    }
    if (out->shared_ffn_hidden == kSharedFfnHidden) {
      if (!require_slot(li, layer, kSlotSharedGate, kSharedFfnHidden,
                        kSharedFfnDim, "shared_ffn.gate") ||
          !require_slot(li, layer, kSlotSharedUp, kSharedFfnHidden,
                        kSharedFfnDim, "shared_ffn.up") ||
          !require_slot(li, layer, kSlotSharedDown, kSharedFfnDim,
                        kSharedFfnHidden, "shared_ffn.down")) {
        return false;
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Row-tiling decomposition (Task 4 Fix Round 1 m_step=256 greedy contract)
// ---------------------------------------------------------------------------

bool DecomposePaddedRows(uint32_t padded_rows,
                         const std::vector<uint32_t>& desc_variants,
                         std::vector<std::pair<uint32_t, size_t>>* out_plan) {
  out_plan->clear();
  uint32_t off = 0;
  uint32_t rem = padded_rows;
  while (rem > 0) {
    bool found = false;
    for (size_t idx = 0; idx < desc_variants.size(); ++idx) {
      if (desc_variants[idx] <= rem) {
        out_plan->emplace_back(off, idx);
        off += desc_variants[idx];
        rem -= desc_variants[idx];
        found = true;
        break;
      }
    }
    if (!found) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Real XRT 2.21.0 Dynamic Loader (zero compile-time XRT headers or linkage)
// ---------------------------------------------------------------------------

#if defined(__linux__) && defined(__x86_64__) && defined(__GLIBCXX__) && \
    _GLIBCXX_USE_CXX11_ABI == 1
#define LOOM_NPU_HAVE_XRT_DLOPEN 1
#else
#define LOOM_NPU_HAVE_XRT_DLOPEN 0
#endif

struct alignas(8) XrtPimpl {
  uint8_t storage[16] = {};
};
struct XrtUuid {
  uint8_t bytes[16] = {};
};

struct XrtApi {
  void* lib = nullptr;
  void (*dev_ctor)(XrtPimpl*, unsigned int) = nullptr;
  void (*dev_dtor)(XrtPimpl*) = nullptr;
  void (*dev_register_xclbin)(XrtUuid* sret,
                              XrtPimpl* self,
                              const XrtPimpl* xb) = nullptr;
  void (*xclbin_ctor_axlf)(XrtPimpl*, const void*) = nullptr;
  void (*hwctx_ctor)(XrtPimpl*,
                     const XrtPimpl* dev,
                     const XrtUuid* uuid,
                     uint8_t mode) = nullptr;
  void (*hwctx_dtor)(XrtPimpl*) = nullptr;
  void (*kernel_ctor)(XrtPimpl*,
                      const XrtPimpl* hwctx,
                      const std::string* name) = nullptr;
  void (*kernel_dtor)(XrtPimpl*) = nullptr;
  int (*kernel_group_id)(const XrtPimpl*, int) = nullptr;
  void (*bo_ctor)(XrtPimpl*,
                  const XrtPimpl* dev,
                  size_t sz,
                  uint32_t flags,
                  uint32_t grp) = nullptr;
  void (*bo_sub_ctor)(XrtPimpl*,
                      const XrtPimpl* parent,
                      size_t sz,
                      size_t off) = nullptr;
  void (*bo_dtor)(XrtPimpl*) = nullptr;
  void* (*bo_map)(XrtPimpl*) = nullptr;
  void (*bo_sync)(XrtPimpl*, int dir, size_t sz, size_t off) = nullptr;
  size_t (*bo_size)(const XrtPimpl*) = nullptr;
  void (*run_ctor)(XrtPimpl*, const XrtPimpl* kernel) = nullptr;
  void (*run_dtor)(XrtPimpl*) = nullptr;
  void (*run_set_arg_scalar)(XrtPimpl*,
                             int idx,
                             const void* val,
                             size_t sz) = nullptr;
  void (*run_set_arg_bo)(XrtPimpl*, int idx, const XrtPimpl* bo) = nullptr;
  void (*run_start)(XrtPimpl*) = nullptr;
  int (*run_wait)(const XrtPimpl*,
                  const std::chrono::milliseconds* timeout) = nullptr;

  bool Load(std::string* err) {
#if !LOOM_NPU_HAVE_XRT_DLOPEN
    *err = "XRT dlopen backend requires Linux x86_64 libstdc++ CXX11 ABI";
    return false;
#else
    std::vector<std::string> candidates;
    if (const char* override_lib = std::getenv("LOOM_NPU_XRT_LIB")) {
      if (override_lib[0] != '\0') candidates.emplace_back(override_lib);
    } else {
      if (const char* xrt_root = std::getenv("XILINX_XRT")) {
        if (xrt_root[0] != '\0') {
          candidates.push_back(std::string(xrt_root) +
                               "/lib/libxrt_coreutil.so.2");
        }
      }
      candidates.emplace_back("libxrt_coreutil.so.2");
    }

    std::string last_dlerr;
    for (const auto& c : candidates) {
      lib = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (lib != nullptr) break;
      const char* de = dlerror();
      last_dlerr = (de != nullptr) ? de : "unknown dlopen error";
    }
    if (lib == nullptr) {
      *err = "failed to dlopen libxrt_coreutil.so.2: " + last_dlerr;
      return false;
    }

    auto sym = [&](auto& fn, const char* name) -> bool {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
          dlsym(lib, name));
      if (!fn) {
        *err = std::string("missing symbol in libxrt_coreutil.so.2: ") + name;
        return false;
      }
      return true;
    };

    if (!sym(dev_ctor, "_ZN3xrt6deviceC1Ej") ||
        !sym(dev_dtor, "_ZN3xrt6deviceD1Ev") ||
        !sym(dev_register_xclbin,
             "_ZN3xrt6device15register_xclbinERKNS_6xclbinE") ||
        !sym(xclbin_ctor_axlf, "_ZN3xrt6xclbinC1EPK4axlf") ||
        !sym(hwctx_ctor,
             "_ZN3xrt10hw_contextC1ERKNS_6deviceERKNS_4uuidENS0_11access_modeE") ||
        !sym(hwctx_dtor, "_ZN3xrt10hw_contextD1Ev") ||
        !sym(kernel_ctor,
             "_ZN3xrt6kernelC1ERKNS_10hw_contextERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE") ||
        !sym(kernel_dtor, "_ZN3xrt6kernelD1Ev") ||
        !sym(kernel_group_id, "_ZNK3xrt6kernel8group_idEi") ||
        !sym(bo_ctor, "_ZN3xrt2boC1ERKNS_6deviceEmNS0_5flagsEj") ||
        !sym(bo_sub_ctor, "_ZN3xrt2boC1ERKS0_mm") ||
        !sym(bo_dtor, "_ZN3xrt2boD1Ev") ||
        !sym(bo_map, "_ZN3xrt2bo3mapEv") ||
        !sym(bo_sync, "_ZN3xrt2bo4syncE18xclBOSyncDirectionmm") ||
        !sym(bo_size, "_ZNK3xrt2bo4sizeEv") ||
        !sym(run_ctor, "_ZN3xrt3runC1ERKNS_6kernelE") ||
        !sym(run_dtor, "_ZN3xrt3runD1Ev") ||
        !sym(run_set_arg_scalar, "_ZN3xrt3run16set_arg_at_indexEiPKvm") ||
        !sym(run_set_arg_bo, "_ZN3xrt3run16set_arg_at_indexEiRKNS_2boE") ||
        !sym(run_start, "_ZN3xrt3run5startEv") ||
        !sym(run_wait,
             "_ZNK3xrt3run4waitERKNSt6chrono8durationIlSt5ratioILl1ELl1000EEEE")) {
      dlclose(lib);
      lib = nullptr;
      return false;
    }
    return true;
#endif
  }

  void Unload() {
#if LOOM_NPU_HAVE_XRT_DLOPEN
    if (lib != nullptr) {
      dlclose(lib);
      lib = nullptr;
    }
#endif
  }
};

struct XrtBo {
  const XrtApi* api = nullptr;
  XrtPimpl handle{};
  void* mapped = nullptr;
  size_t bytes = 0;
  bool valid = false;

  XrtBo() = default;
  XrtBo(const XrtBo&) = delete;
  XrtBo& operator=(const XrtBo&) = delete;
  XrtBo(XrtBo&& o) noexcept
      : api(o.api),
        handle(o.handle),
        mapped(o.mapped),
        bytes(o.bytes),
        valid(o.valid) {
    o.valid = false;
    o.mapped = nullptr;
    o.bytes = 0;
  }
  XrtBo& operator=(XrtBo&& o) noexcept {
    if (this != &o) {
      Reset();
      api = o.api;
      handle = o.handle;
      mapped = o.mapped;
      bytes = o.bytes;
      valid = o.valid;
      o.valid = false;
      o.mapped = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  ~XrtBo() { Reset(); }

  void Reset() {
    if (valid && api != nullptr) {
      try {
        api->bo_dtor(&handle);
      } catch (...) {
      }
      valid = false;
      mapped = nullptr;
      bytes = 0;
    }
  }
};

struct XrtInstVariant {
  uint32_t m_rows = 0;
  uint32_t words = 0;
  XrtBo bo_instr;
};

struct XrtKernelBundle {
  const XrtApi* api = nullptr;
  std::string stem;
  std::string dtype;
  uint32_t k = 0;
  uint32_t n = 0;
  uint32_t tile_k = 64;
  uint32_t tile_n = 64;
  uint32_t m_step = 256;
  uint32_t columns = 8;
  uint32_t opcode = 3;
  int grp_instr = 0;
  int grp_a = 0;
  int grp_b = 0;
  int grp_c = 0;
  XrtPimpl hw_ctx{};
  XrtPimpl kernel{};
  bool hw_ctx_valid = false;
  bool kernel_valid = false;
  std::vector<XrtInstVariant> variants;
  std::vector<uint32_t> variant_m_desc;

  XrtKernelBundle() = default;
  XrtKernelBundle(const XrtKernelBundle&) = delete;
  XrtKernelBundle& operator=(const XrtKernelBundle&) = delete;
  ~XrtKernelBundle() {
    variants.clear();
    if (kernel_valid && api != nullptr) {
      try {
        api->kernel_dtor(&kernel);
      } catch (...) {
      }
      kernel_valid = false;
    }
    if (hw_ctx_valid && api != nullptr) {
      try {
        api->hwctx_dtor(&hw_ctx);
      } catch (...) {
      }
      hw_ctx_valid = false;
    }
  }
};

struct XrtRuntime;

struct StagingPool {
  // Retains XRT runtime lifetime strictly longer than any staging XrtBo.
  std::shared_ptr<XrtRuntime> rt_ref;
  // XRT staging BOs (used in XRT mode).
  std::array<XrtBo, 2> bo_a;
  std::array<XrtBo, 2> bo_c;
  // Host staging buffers (used in mock mode).
  std::array<std::vector<uint16_t>, 2> host_a;
  std::array<std::vector<uint16_t>, 2> host_c;
  size_t a_slot_bytes = 0;
  size_t c_slot_bytes = 0;
};

struct XrtRuntime {
  XrtApi api;
  XrtPimpl device{};
  bool device_valid = false;
  std::map<std::tuple<std::string, uint32_t, uint32_t>,
           std::unique_ptr<XrtKernelBundle>>
      kernels;
  // Resident weight BOs strictly for [begin_layer, end_layer).
  std::vector<std::array<XrtBo, kSlotCount>> weight_bos;
  std::vector<std::array<XrtKernelBundle*, kSlotCount>> slot_kernels;

  XrtRuntime() = default;
  XrtRuntime(const XrtRuntime&) = delete;
  XrtRuntime& operator=(const XrtRuntime&) = delete;
  ~XrtRuntime() {
    weight_bos.clear();
    kernels.clear();
    if (device_valid) {
      try {
        api.dev_dtor(&device);
      } catch (...) {
      }
      device_valid = false;
    }
    api.Unload();
  }
};

struct MockWeight {
  uint32_t rows = 0;  // N
  uint32_t cols = 0;  // K
  std::vector<float> data_nk;
};

struct MockRuntime {
  std::vector<std::array<MockWeight, kSlotCount>> weights;
  std::vector<uint32_t> variant_m_desc = {4096, 2048, 512, 256};
};

bool ReadBinaryFile(const fs::path& p,
                    std::vector<uint8_t>* out,
                    std::string* err) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) {
    *err = "cannot open file: " + p.string();
    return false;
  }
  std::streamoff sz = f.tellg();
  if (sz <= 0) {
    *err = "empty or unreadable file: " + p.string();
    return false;
  }
  f.seekg(0);
  out->resize(static_cast<size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(out->data()), sz) || f.gcount() != sz) {
    *err = "failed reading file: " + p.string();
    return false;
  }
  return true;
}

std::string KernelStem(const std::string& dtype, uint32_t k, uint32_t n) {
  std::string prefix = (dtype == "bfp16ebs8") ? "bfp16" : "bf16";
  return "gemm_" + prefix + "_" + std::to_string(k) + "x" + std::to_string(n) +
         "_c32";
}

bool DiscoverXclbinDir(const ParsedManifest& mf,
                       const std::vector<std::string>& required_stems,
                       fs::path* out_dir,
                       std::string* err) {
  std::vector<fs::path> candidates;
  if (const char* env_dir = std::getenv("LOOM_NPU_XCLBIN_DIR")) {
    if (env_dir[0] != '\0') candidates.emplace_back(env_dir);
  }
  if (!mf.optional_xclbin_dir.empty()) {
    fs::path p(mf.optional_xclbin_dir);
    candidates.push_back(p.is_absolute() ? p : (mf.manifest_dir / p));
  }
  candidates.push_back(mf.manifest_dir / "xclbin");
  candidates.push_back(mf.manifest_dir / ".." / "npu" / "build");
  candidates.push_back(mf.manifest_dir);

  std::string tried;
  for (const auto& dir : candidates) {
    if (!tried.empty()) tried += ", ";
    tried += dir.string();
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) continue;
    bool all_present = true;
    for (const auto& stem : required_stems) {
      if (!fs::is_regular_file(dir / (stem + ".json"), ec)) {
        all_present = false;
        break;
      }
    }
    if (all_present) {
      *out_dir = dir;
      return true;
    }
  }
  *err = "cannot locate compiled xclbin bundle(s); searched: " + tried;
  return false;
}

struct KernelBundleMeta {
  std::string dtype;
  uint32_t k = 0;
  uint32_t n = 0;
  uint32_t tile_k = 0;
  uint32_t tile_n = 0;
  uint32_t m_step = 0;
  uint32_t columns = 0;
  uint32_t opcode = 0;
  std::string xclbin_rel;
  std::string kernel_name_prefix;
  std::vector<std::pair<uint32_t, std::string>> inst_variants;
};

bool ParseAndValidateKernelBundleMeta(const JsonVal& meta,
                                      const std::string& stem,
                                      const std::string& dtype,
                                      uint32_t k,
                                      uint32_t n,
                                      KernelBundleMeta* out,
                                      std::string* err) {
  if (meta.kind != JsonVal::Kind::Object) {
    *err = "kernel bundle JSON root must be an object: " + stem;
    return false;
  }
  std::string meta_dt, meta_io, xb_rel, kname_prefix;
  int64_t mk = 0, mn = 0, tk = 0, tn = 0, ms = 0, cols = 0, opc = -1;
  if (!meta.Find("weight_dtype") ||
      !meta.Find("weight_dtype")->AsString(&meta_dt) ||
      !meta.Find("K") || !meta.Find("K")->AsInt64(&mk) ||
      !meta.Find("N") || !meta.Find("N")->AsInt64(&mn) ||
      !meta.Find("tile_k") || !meta.Find("tile_k")->AsInt64(&tk) ||
      !meta.Find("tile_n") || !meta.Find("tile_n")->AsInt64(&tn) ||
      !meta.Find("m_step") || !meta.Find("m_step")->AsInt64(&ms) ||
      !meta.Find("columns") || !meta.Find("columns")->AsInt64(&cols) ||
      !meta.Find("xrt_opcode") || !meta.Find("xrt_opcode")->AsInt64(&opc) ||
      !meta.Find("xclbin") || !meta.Find("xclbin")->AsString(&xb_rel) ||
      xb_rel.empty() || !meta.Find("xrt_kernel_name") ||
      !meta.Find("xrt_kernel_name")->AsString(&kname_prefix) ||
      kname_prefix.empty()) {
    *err = "malformed kernel bundle JSON: " + stem;
    return false;
  }
  meta_io = "mixed";
  if (const JsonVal* bio = meta.Find("bfp_io")) {
    if (!bio->AsString(&meta_io)) {
      *err = "invalid bfp_io in kernel bundle JSON: " + stem;
      return false;
    }
  }
  if (meta_io == "pure") {
    *err = "pure bfp_io kernel not supported (expected mixed or bf16): " + stem;
    return false;
  }
  if (meta_dt != dtype || mk != static_cast<int64_t>(k) ||
      mn != static_cast<int64_t>(n) || ms != kMStep || cols <= 0 ||
      cols > 1024 || opc < 0 ||
      opc > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    *err = "kernel bundle metadata mismatch for " + stem;
    return false;
  }
  if (tk <= 0 || tn <= 0 || tk > mk || tn > mn ||
      (static_cast<uint64_t>(tk) % kBfpBlock) != 0 ||
      (static_cast<uint64_t>(tn) % kBfpBlock) != 0 ||
      (static_cast<uint64_t>(mk) % static_cast<uint64_t>(tk)) != 0) {
    *err = "invalid tile_k/tile_n dimensions or divisibility in " + stem;
    return false;
  }
  uint64_t n_block = static_cast<uint64_t>(cols) * static_cast<uint64_t>(tn);
  if (n_block == 0 || (static_cast<uint64_t>(mn) % n_block) != 0) {
    *err = "N not divisible by columns * tile_n in " + stem;
    return false;
  }

  const JsonVal* iv = meta.Find("inst_variants");
  if (!iv || iv->kind != JsonVal::Kind::Object || iv->obj.empty()) {
    *err = "missing inst_variants in " + stem + ".json";
    return false;
  }
  out->inst_variants.clear();
  bool has_base_m_step = false;
  for (const auto& [m_str, rel_val] : iv->obj) {
    std::string rel_bin;
    if (!rel_val.AsString(&rel_bin) || rel_bin.empty()) {
      *err = "invalid inst_variant filename in " + stem;
      return false;
    }
    if (m_str.empty()) {
      *err = "empty inst_variant key in " + stem;
      return false;
    }
    for (char ch : m_str) {
      if (!std::isdigit(static_cast<unsigned char>(ch))) {
        *err = "non-digit inst_variant M=" + m_str + " in " + stem;
        return false;
      }
    }
    char* end = nullptr;
    errno = 0;
    unsigned long long m_val = std::strtoull(m_str.c_str(), &end, 10);
    if (errno != 0 || end != m_str.c_str() + m_str.size() || m_val == 0 ||
        m_val > std::numeric_limits<uint32_t>::max() ||
        (m_val % kMStep) != 0) {
      *err = "invalid inst_variant M=" + m_str + " in " + stem;
      return false;
    }
    uint32_t m_u32 = static_cast<uint32_t>(m_val);
    if (m_u32 == kMStep) has_base_m_step = true;
    out->inst_variants.emplace_back(m_u32, std::move(rel_bin));
  }
  if (!has_base_m_step) {
    *err = "kernel bundle " + stem + " missing base m_step=" +
           std::to_string(kMStep) + " inst_variant";
    return false;
  }

  out->dtype = meta_dt;
  out->k = k;
  out->n = n;
  out->tile_k = static_cast<uint32_t>(tk);
  out->tile_n = static_cast<uint32_t>(tn);
  out->m_step = static_cast<uint32_t>(ms);
  out->columns = static_cast<uint32_t>(cols);
  out->opcode = static_cast<uint32_t>(opc);
  out->xclbin_rel = std::move(xb_rel);
  out->kernel_name_prefix = std::move(kname_prefix);
  return true;
}

bool LoadXrtKernelBundle(XrtRuntime* rt,
                         const fs::path& xclbin_dir,
                         const std::string& dtype,
                         uint32_t k,
                         uint32_t n,
                         std::unique_ptr<XrtKernelBundle>* out,
                         std::string* err) {
  std::string stem = KernelStem(dtype, k, n);
  JsonVal meta_json;
  if (!ParseJsonFile(xclbin_dir / (stem + ".json"), &meta_json, err)) {
    return false;
  }
  KernelBundleMeta meta;
  if (!ParseAndValidateKernelBundleMeta(meta_json, stem, dtype, k, n, &meta,
                                        err)) {
    return false;
  }

  auto bundle = std::make_unique<XrtKernelBundle>();
  bundle->api = &rt->api;
  bundle->stem = stem;
  bundle->dtype = meta.dtype;
  bundle->k = meta.k;
  bundle->n = meta.n;
  bundle->tile_k = meta.tile_k;
  bundle->tile_n = meta.tile_n;
  bundle->m_step = meta.m_step;
  bundle->columns = meta.columns;
  bundle->opcode = meta.opcode;

  std::vector<uint8_t> xb_bytes;
  if (!ReadBinaryFile(xclbin_dir / meta.xclbin_rel, &xb_bytes, err)) {
    return false;
  }

  try {
    XrtPimpl xb{};
    rt->api.xclbin_ctor_axlf(&xb, xb_bytes.data());
    XrtUuid uuid{};
    try {
      rt->api.dev_register_xclbin(&uuid, &rt->device, &xb);
    } catch (...) {
      reinterpret_cast<std::shared_ptr<void>*>(&xb)->~shared_ptr();
      throw;
    }
    reinterpret_cast<std::shared_ptr<void>*>(&xb)->~shared_ptr();

    rt->api.hwctx_ctor(&bundle->hw_ctx, &rt->device, &uuid,
                       kXrtAccessModeShared);
    bundle->hw_ctx_valid = true;

    std::string kname = meta.kernel_name_prefix;
    rt->api.kernel_ctor(&bundle->kernel, &bundle->hw_ctx, &kname);
    bundle->kernel_valid = true;

    bundle->grp_instr = rt->api.kernel_group_id(&bundle->kernel, 1);
    bundle->grp_a = rt->api.kernel_group_id(&bundle->kernel, 3);
    bundle->grp_b = rt->api.kernel_group_id(&bundle->kernel, 4);
    bundle->grp_c = rt->api.kernel_group_id(&bundle->kernel, 5);
  } catch (const std::exception& e) {
    *err = "XRT failed loading xclbin " + stem + ": " + e.what();
    return false;
  } catch (...) {
    *err = "XRT threw unknown exception loading xclbin " + stem;
    return false;
  }

  for (const auto& [m_rows, rel_bin] : meta.inst_variants) {
    std::vector<uint8_t> bin_bytes;
    if (!ReadBinaryFile(xclbin_dir / rel_bin, &bin_bytes, err)) return false;
    if (bin_bytes.empty() || (bin_bytes.size() % 4) != 0) {
      *err = "invalid instruction bin size: " + rel_bin;
      return false;
    }
    XrtInstVariant v;
    v.m_rows = m_rows;
    v.words = static_cast<uint32_t>(bin_bytes.size() / 4);
    try {
      v.bo_instr.api = &rt->api;
      rt->api.bo_ctor(&v.bo_instr.handle, &rt->device, bin_bytes.size(),
                      kXclBoFlagsCacheable,
                      static_cast<uint32_t>(bundle->grp_instr));
      v.bo_instr.valid = true;
      v.bo_instr.bytes = bin_bytes.size();
      v.bo_instr.mapped = rt->api.bo_map(&v.bo_instr.handle);
      std::memcpy(v.bo_instr.mapped, bin_bytes.data(), bin_bytes.size());
      rt->api.bo_sync(&v.bo_instr.handle, kXclBoSyncToDevice, bin_bytes.size(),
                      0);
    } catch (const std::exception& e) {
      *err = "XRT failed creating instr BO for " + stem + ": " + e.what();
      return false;
    } catch (...) {
      *err = "XRT threw unknown exception creating instr BO for " + stem;
      return false;
    }
    bundle->variants.push_back(std::move(v));
  }
  std::sort(bundle->variants.begin(), bundle->variants.end(),
            [](const XrtInstVariant& a, const XrtInstVariant& b) {
              return a.m_rows > b.m_rows;
            });
  for (const auto& v : bundle->variants) {
    bundle->variant_m_desc.push_back(v.m_rows);
  }
  *out = std::move(bundle);
  return true;
}

// ---------------------------------------------------------------------------
// Async Context Implementation & Worker Thread
// ---------------------------------------------------------------------------

struct Job {
  uint64_t ticket = 0;
  loom_npu_op_t op = LOOM_NPU_OP_COUNT;
  uint32_t layer = 0;
  uint32_t tokens = 0;
  const uint16_t* input_bf16 = nullptr;
  uint16_t* output_bf16 = nullptr;
  bool done = false;
  bool cancelled = false;
  iree_status_code_t status_code = IREE_STATUS_OK;
  std::string status_msg;
};

struct FaultKey {
  uint32_t layer;
  loom_npu_op_t op;
  bool operator==(const FaultKey& o) const {
    return layer == o.layer && op == o.op;
  }
};

struct FaultKeyHash {
  size_t operator()(const FaultKey& k) const {
    return (static_cast<size_t>(k.layer) << 4) ^ static_cast<size_t>(k.op);
  }
};

struct ContextImpl {
  bool use_mock = false;
  uint32_t begin_layer = 0;
  uint32_t end_layer = 0;
  uint32_t tile_tokens = 4096;
  uint32_t watchdog_ms = kDefaultWatchdogMs;
  uint32_t drain_grace_ms = kDefaultDrainGraceMs;
  std::array<uint32_t, LOOM_NPU_OP_COUNT> op_widths = {};

  std::shared_ptr<XrtRuntime> xrt_rt;
  std::unique_ptr<MockRuntime> mock_rt;
  std::shared_ptr<StagingPool> staging_pool;

  std::atomic<bool> healthy{true};

  std::mutex mu;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  std::condition_variable cv_unretirable;  // Never notified; models stuck DMA.
  bool poisoned = false;
  bool shutting_down = false;
  bool quarantined = false;
  bool worker_busy = false;
  uint64_t next_ticket = 1;
  std::deque<std::shared_ptr<Job>> queue;
  std::unordered_map<uint64_t, std::shared_ptr<Job>> tickets;
  std::unordered_map<FaultKey, loom_npu_fault_kind_t, FaultKeyHash> faults;

  std::thread worker;
};

void PoisonAndCancelQueuedLocked(ContextImpl* impl, const char* msg) {
  impl->healthy.store(false, std::memory_order_release);
  impl->poisoned = true;
  while (!impl->queue.empty()) {
    auto queued = std::move(impl->queue.front());
    impl->queue.pop_front();
    queued->cancelled = true;
    queued->done = true;
    queued->status_code = IREE_STATUS_ABORTED;
    queued->status_msg = msg;
  }
}

bool IsContextAborted(ContextImpl* impl) {
  if (!impl->healthy.load(std::memory_order_acquire)) return true;
  std::lock_guard<std::mutex> lock(impl->mu);
  return impl->poisoned || impl->quarantined;
}

bool RunXrtGemmSlice(ContextImpl* impl,
                     XrtKernelBundle* kern,
                     XrtBo* bo_b,
                     XrtBo* bo_a,
                     XrtBo* bo_c,
                     uint32_t padded_rows,
                     iree_status_code_t* out_code,
                     std::string* out_msg) {
  std::vector<std::pair<uint32_t, size_t>> plan;
  if (!DecomposePaddedRows(padded_rows, kern->variant_m_desc, &plan)) {
    *out_code = IREE_STATUS_INTERNAL;
    *out_msg = "failed decomposing padded_rows=" + std::to_string(padded_rows);
    return false;
  }

  const size_t a_row_bytes = static_cast<size_t>(kern->k) * 2u;
  const size_t c_row_bytes = static_cast<size_t>(kern->n) * 2u;
  XrtApi& api = impl->xrt_rt->api;

  for (const auto& [row_off, vidx] : plan) {
    if (IsContextAborted(impl)) {
      *out_code = IREE_STATUS_ABORTED;
      *out_msg = "NPU context poisoned/quarantined before sub-tile launch";
      return false;
    }
    XrtInstVariant& var = kern->variants[vidx];
    XrtBo sub_a, sub_c;
    XrtPimpl run{};
    bool run_valid = false;
    bool run_started = false;
    try {
      sub_a.api = &api;
      sub_c.api = &api;
      api.bo_sub_ctor(&sub_a.handle, &bo_a->handle,
                      static_cast<size_t>(var.m_rows) * a_row_bytes,
                      static_cast<size_t>(row_off) * a_row_bytes);
      sub_a.valid = true;
      api.bo_sub_ctor(&sub_c.handle, &bo_c->handle,
                      static_cast<size_t>(var.m_rows) * c_row_bytes,
                      static_cast<size_t>(row_off) * c_row_bytes);
      sub_c.valid = true;

      api.run_ctor(&run, &kern->kernel);
      run_valid = true;
      uint32_t opcode = kern->opcode;
      uint32_t words = var.words;
      api.run_set_arg_scalar(&run, 0, &opcode, sizeof(opcode));
      api.run_set_arg_bo(&run, 1, &var.bo_instr.handle);
      api.run_set_arg_scalar(&run, 2, &words, sizeof(words));
      api.run_set_arg_bo(&run, 3, &sub_a.handle);
      api.run_set_arg_bo(&run, 4, &bo_b->handle);
      api.run_set_arg_bo(&run, 5, &sub_c.handle);

      api.run_start(&run);
      run_started = true;
      std::chrono::milliseconds to(impl->watchdog_ms);
      int state = api.run_wait(&run, &to);
      if (state == kErtCmdStateCompleted) {
        api.run_dtor(&run);
        // sub_a / sub_c destructed cleanly AFTER run_wait + run_dtor.
        continue;
      }

      // Non-completed state: distinguish terminal error vs still-in-flight hang.
      bool terminal_err =
          (state == kErtCmdStateError || state == kErtCmdStateAbort ||
           state == kErtCmdStateNoResponse || state == kErtCmdStateSkError ||
           state == kErtCmdStateSkCrashed);
      if (!terminal_err) {
        std::chrono::milliseconds grace(impl->drain_grace_ms);
        int state2 = api.run_wait(&run, &grace);
        if (state2 != kErtCmdStateCompleted && state2 != kErtCmdStateError &&
            state2 != kErtCmdStateAbort) {
          // Hardware run still in-flight past drain grace: quarantine run,
          // sub-BOs, staging pool, and XRT runtime so active DMA cannot touch
          // freed memory, and poison/cancel all remaining queued work.
          QuarantineResource(impl->staging_pool);
          QuarantineResource(impl->xrt_rt);
          sub_a.valid = false;
          sub_c.valid = false;
          {
            std::lock_guard<std::mutex> lock(impl->mu);
            impl->quarantined = true;
            PoisonAndCancelQueuedLocked(
                impl, "NPU context quarantined after unretirable XRT run");
          }
          impl->cv_done.notify_all();
          *out_code = IREE_STATUS_DEADLINE_EXCEEDED;
          *out_msg =
              "XRT run unretirable after timeout/grace (state=" +
              std::to_string(state2) + "); staging BOs quarantined";
          return false;
        }
      }
      api.run_dtor(&run);
      *out_code = terminal_err ? IREE_STATUS_INTERNAL
                               : IREE_STATUS_DEADLINE_EXCEEDED;
      *out_msg = "XRT run failed/timed out (ert_cmd_state=" +
                 std::to_string(state) + ")";
      return false;
    } catch (const std::exception& e) {
      if (run_started) {
        // Exception after run_start before confirmed retirement: quarantine.
        QuarantineResource(impl->staging_pool);
        QuarantineResource(impl->xrt_rt);
        sub_a.valid = false;
        sub_c.valid = false;
        {
          std::lock_guard<std::mutex> lock(impl->mu);
          impl->quarantined = true;
          PoisonAndCancelQueuedLocked(
              impl, "NPU context quarantined after XRT exception");
        }
        impl->cv_done.notify_all();
      } else if (run_valid) {
        try {
          api.run_dtor(&run);
        } catch (...) {
        }
      }
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = std::string("XRT runtime exception: ") + e.what();
      return false;
    } catch (...) {
      if (run_started) {
        QuarantineResource(impl->staging_pool);
        QuarantineResource(impl->xrt_rt);
        sub_a.valid = false;
        sub_c.valid = false;
        {
          std::lock_guard<std::mutex> lock(impl->mu);
          impl->quarantined = true;
          PoisonAndCancelQueuedLocked(
              impl, "NPU context quarantined after unknown XRT exception");
        }
        impl->cv_done.notify_all();
      } else if (run_valid) {
        try {
          api.run_dtor(&run);
        } catch (...) {
        }
      }
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "XRT threw unknown exception during kernel execution";
      return false;
    }
  }
  return true;
}

bool ExecuteXrtSingleGemm(ContextImpl* impl,
                          size_t layer_idx,
                          WeightSlot slot,
                          uint32_t tokens,
                          const uint16_t* input_bf16,
                          uint16_t* output_bf16,
                          iree_status_code_t* out_code,
                          std::string* out_msg) {
  XrtKernelBundle* kern = impl->xrt_rt->slot_kernels[layer_idx][slot];
  XrtBo* bo_b = &impl->xrt_rt->weight_bos[layer_idx][slot];
  XrtApi& api = impl->xrt_rt->api;
  const uint32_t k = kern->k;
  const uint32_t n = kern->n;
  const size_t a_row_bytes = static_cast<size_t>(k) * 2u;
  const size_t c_row_bytes = static_cast<size_t>(n) * 2u;

  uint32_t slice_idx = 0;
  for (uint32_t slice_start = 0; slice_start < tokens;
       slice_start += impl->tile_tokens, ++slice_idx) {
    if (IsContextAborted(impl)) {
      *out_code = IREE_STATUS_ABORTED;
      *out_msg = "NPU context poisoned/quarantined before tile slice";
      return false;
    }
    const uint32_t valid_rows =
        std::min<uint32_t>(impl->tile_tokens, tokens - slice_start);
    const uint32_t padded_rows =
        ((valid_rows + kern->m_step - 1u) / kern->m_step) * kern->m_step;
    const size_t stg = slice_idx & 1u;
    XrtBo& bo_a = impl->staging_pool->bo_a[stg];
    XrtBo& bo_c = impl->staging_pool->bo_c[stg];

    uint8_t* a_dst = static_cast<uint8_t*>(bo_a.mapped);
    std::memcpy(a_dst, input_bf16 + static_cast<size_t>(slice_start) * k,
                static_cast<size_t>(valid_rows) * a_row_bytes);
    if (padded_rows > valid_rows) {
      std::memset(a_dst + static_cast<size_t>(valid_rows) * a_row_bytes, 0,
                  static_cast<size_t>(padded_rows - valid_rows) * a_row_bytes);
    }

    try {
      api.bo_sync(&bo_a.handle, kXclBoSyncToDevice,
                  static_cast<size_t>(padded_rows) * a_row_bytes, 0);
    } catch (const std::exception& e) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = std::string("XRT bo_a sync TO_DEVICE failed: ") + e.what();
      return false;
    } catch (...) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "XRT bo_a sync TO_DEVICE threw unknown exception";
      return false;
    }

    if (!RunXrtGemmSlice(impl, kern, bo_b, &bo_a, &bo_c, padded_rows, out_code,
                         out_msg)) {
      return false;
    }

    try {
      api.bo_sync(&bo_c.handle, kXclBoSyncFromDevice,
                  static_cast<size_t>(padded_rows) * c_row_bytes, 0);
    } catch (const std::exception& e) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = std::string("XRT bo_c sync FROM_DEVICE failed: ") + e.what();
      return false;
    } catch (...) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "XRT bo_c sync FROM_DEVICE threw unknown exception";
      return false;
    }

    // Write back strictly [0 .. valid_rows) rows to caller buffer.
    std::memcpy(output_bf16 + static_cast<size_t>(slice_start) * n, bo_c.mapped,
                static_cast<size_t>(valid_rows) * c_row_bytes);
  }
  return true;
}

bool ExecuteXrtSharedFfn(ContextImpl* impl,
                         size_t layer_idx,
                         uint32_t tokens,
                         const uint16_t* input_bf16,
                         uint16_t* output_bf16,
                         iree_status_code_t* out_code,
                         std::string* out_msg) {
  XrtKernelBundle* k_gate =
      impl->xrt_rt->slot_kernels[layer_idx][kSlotSharedGate];
  XrtKernelBundle* k_up = impl->xrt_rt->slot_kernels[layer_idx][kSlotSharedUp];
  XrtKernelBundle* k_down =
      impl->xrt_rt->slot_kernels[layer_idx][kSlotSharedDown];
  XrtBo* b_gate = &impl->xrt_rt->weight_bos[layer_idx][kSlotSharedGate];
  XrtBo* b_up = &impl->xrt_rt->weight_bos[layer_idx][kSlotSharedUp];
  XrtBo* b_down = &impl->xrt_rt->weight_bos[layer_idx][kSlotSharedDown];
  XrtApi& api = impl->xrt_rt->api;

  XrtBo& bo_a0 = impl->staging_pool->bo_a[0];
  XrtBo& bo_a1 = impl->staging_pool->bo_a[1];
  XrtBo& bo_c0 = impl->staging_pool->bo_c[0];
  XrtBo& bo_c1 = impl->staging_pool->bo_c[1];

  const size_t dim_row_bytes = static_cast<size_t>(kSharedFfnDim) * 2u;
  const size_t hid_row_bytes = static_cast<size_t>(kSharedFfnHidden) * 2u;

  for (uint32_t slice_start = 0; slice_start < tokens;
       slice_start += impl->tile_tokens) {
    if (IsContextAborted(impl)) {
      *out_code = IREE_STATUS_ABORTED;
      *out_msg = "NPU context poisoned/quarantined before shared_ffn slice";
      return false;
    }
    const uint32_t valid_rows =
        std::min<uint32_t>(impl->tile_tokens, tokens - slice_start);
    const uint32_t padded_rows =
        ((valid_rows + kMStep - 1u) / kMStep) * kMStep;

    // Stage input [valid_rows, 2048] + zero pad into bo_a0 and sync once.
    uint8_t* a0_dst = static_cast<uint8_t*>(bo_a0.mapped);
    std::memcpy(a0_dst,
                input_bf16 + static_cast<size_t>(slice_start) * kSharedFfnDim,
                static_cast<size_t>(valid_rows) * dim_row_bytes);
    if (padded_rows > valid_rows) {
      std::memset(a0_dst + static_cast<size_t>(valid_rows) * dim_row_bytes, 0,
                  static_cast<size_t>(padded_rows - valid_rows) *
                      dim_row_bytes);
    }
    try {
      api.bo_sync(&bo_a0.handle, kXclBoSyncToDevice,
                  static_cast<size_t>(padded_rows) * dim_row_bytes, 0);
    } catch (const std::exception& e) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = std::string("XRT shared_ffn bo_a0 sync failed: ") + e.what();
      return false;
    } catch (...) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "XRT shared_ffn bo_a0 sync threw unknown exception";
      return false;
    }

    // Stage 1a: gate -> bo_c0; Stage 1b: up -> bo_c1 (reusing synced bo_a0).
    if (!RunXrtGemmSlice(impl, k_gate, b_gate, &bo_a0, &bo_c0, padded_rows,
                         out_code, out_msg)) {
      return false;
    }
    if (!RunXrtGemmSlice(impl, k_up, b_up, &bo_a0, &bo_c1, padded_rows,
                         out_code, out_msg)) {
      return false;
    }
    try {
      api.bo_sync(&bo_c0.handle, kXclBoSyncFromDevice,
                  static_cast<size_t>(padded_rows) * hid_row_bytes, 0);
      api.bo_sync(&bo_c1.handle, kXclBoSyncFromDevice,
                  static_cast<size_t>(padded_rows) * hid_row_bytes, 0);
    } catch (const std::exception& e) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg =
          std::string("XRT shared_ffn gate/up sync failed: ") + e.what();
      return false;
    } catch (...) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "XRT shared_ffn gate/up sync threw unknown exception";
      return false;
    }

    if (IsContextAborted(impl)) {
      *out_code = IREE_STATUS_ABORTED;
      *out_msg = "NPU context poisoned/quarantined before shared_ffn down";
      return false;
    }

    // CPU Zen 5 AVX-512 (or scalar) FP32 SiLU(gate) * up -> bo_a1.
    uint16_t* mid_dst = static_cast<uint16_t*>(bo_a1.mapped);
    SharedSiluMulBf16(static_cast<const uint16_t*>(bo_c0.mapped),
                      static_cast<const uint16_t*>(bo_c1.mapped), mid_dst,
                      static_cast<size_t>(valid_rows) * kSharedFfnHidden);
    if (padded_rows > valid_rows) {
      std::memset(
          mid_dst + static_cast<size_t>(valid_rows) * kSharedFfnHidden, 0,
          static_cast<size_t>(padded_rows - valid_rows) * hid_row_bytes);
    }
    try {
      api.bo_sync(&bo_a1.handle, kXclBoSyncToDevice,
                  static_cast<size_t>(padded_rows) * hid_row_bytes, 0);
    } catch (const std::exception& e) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = std::string("XRT shared_ffn bo_a1 sync failed: ") + e.what();
      return false;
    } catch (...) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "XRT shared_ffn bo_a1 sync threw unknown exception";
      return false;
    }

    // Stage 2: down (bo_a1 -> bo_c0).
    if (!RunXrtGemmSlice(impl, k_down, b_down, &bo_a1, &bo_c0, padded_rows,
                         out_code, out_msg)) {
      return false;
    }
    try {
      api.bo_sync(&bo_c0.handle, kXclBoSyncFromDevice,
                  static_cast<size_t>(padded_rows) * dim_row_bytes, 0);
    } catch (const std::exception& e) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = std::string("XRT shared_ffn bo_c0 sync failed: ") + e.what();
      return false;
    } catch (...) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "XRT shared_ffn bo_c0 sync threw unknown exception";
      return false;
    }

    std::memcpy(output_bf16 + static_cast<size_t>(slice_start) * kSharedFfnDim,
                bo_c0.mapped,
                static_cast<size_t>(valid_rows) * dim_row_bytes);
  }
  return true;
}

// Deterministic CPU mock GEMM over staged [padded_rows, K] -> [padded_rows, N].
void MockGemmChunk(const uint16_t* a_bf16,
                   const MockWeight& w,
                   uint16_t* c_bf16,
                   uint32_t valid_rows,
                   uint32_t padded_rows) {
  const uint32_t k = w.cols;
  const uint32_t n = w.rows;
  auto compute_rows = [&](uint32_t r0, uint32_t r1) {
    std::vector<float> arow(k);
    for (uint32_t r = r0; r < r1; ++r) {
      const uint16_t* ap = a_bf16 + static_cast<size_t>(r) * k;
      for (uint32_t j = 0; j < k; ++j) arow[j] = Bf16ToF32(ap[j]);
      uint16_t* cp = c_bf16 + static_cast<size_t>(r) * n;
      for (uint32_t col = 0; col < n; ++col) {
        const float* wp = w.data_nk.data() + static_cast<size_t>(col) * k;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint32_t j = 0;
        for (; j + 4 <= k; j += 4) {
          acc0 += arow[j] * wp[j];
          acc1 += arow[j + 1] * wp[j + 1];
          acc2 += arow[j + 2] * wp[j + 2];
          acc3 += arow[j + 3] * wp[j + 3];
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        for (; j < k; ++j) sum += arow[j] * wp[j];
        cp[col] = F32ToBf16Rne(sum);
      }
    }
  };

  if (valid_rows >= 256) {
    const uint32_t nt = std::min<uint32_t>(
        8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (uint32_t t = 0; t < nt; ++t) {
      uint32_t r0 = (valid_rows * t) / nt;
      uint32_t r1 = (valid_rows * (t + 1)) / nt;
      pool.emplace_back([&, r0, r1]() { compute_rows(r0, r1); });
    }
    for (auto& th : pool) th.join();
  } else {
    compute_rows(0, valid_rows);
  }
  // Padded rows in staging C get zeroed (matching A zero-pad); never written
  // back past valid_rows into caller output_bf16.
  if (padded_rows > valid_rows) {
    std::memset(c_bf16 + static_cast<size_t>(valid_rows) * n, 0,
                static_cast<size_t>(padded_rows - valid_rows) * n * 2u);
  }
}

bool ExecuteMockSingleGemm(ContextImpl* impl,
                           size_t layer_idx,
                           WeightSlot slot,
                           uint32_t tokens,
                           const uint16_t* input_bf16,
                           uint16_t* output_bf16,
                           iree_status_code_t* out_code,
                           std::string* out_msg) {
  const MockWeight& w = impl->mock_rt->weights[layer_idx][slot];
  const uint32_t k = w.cols;
  const uint32_t n = w.rows;

  uint32_t slice_idx = 0;
  for (uint32_t slice_start = 0; slice_start < tokens;
       slice_start += impl->tile_tokens, ++slice_idx) {
    if (IsContextAborted(impl)) {
      *out_code = IREE_STATUS_ABORTED;
      *out_msg = "NPU context poisoned/quarantined before mock slice";
      return false;
    }
    const uint32_t valid_rows =
        std::min<uint32_t>(impl->tile_tokens, tokens - slice_start);
    const uint32_t padded_rows =
        ((valid_rows + kMStep - 1u) / kMStep) * kMStep;
    const size_t stg = slice_idx & 1u;
    uint16_t* a_buf = impl->staging_pool->host_a[stg].data();
    uint16_t* c_buf = impl->staging_pool->host_c[stg].data();

    std::memcpy(a_buf, input_bf16 + static_cast<size_t>(slice_start) * k,
                static_cast<size_t>(valid_rows) * k * 2u);
    if (padded_rows > valid_rows) {
      std::memset(a_buf + static_cast<size_t>(valid_rows) * k, 0,
                  static_cast<size_t>(padded_rows - valid_rows) * k * 2u);
    }

    std::vector<std::pair<uint32_t, size_t>> plan;
    if (!DecomposePaddedRows(padded_rows, impl->mock_rt->variant_m_desc,
                             &plan)) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "mock failed decomposing padded_rows";
      return false;
    }
    for (const auto& [row_off, vidx] : plan) {
      uint32_t var_m = impl->mock_rt->variant_m_desc[vidx];
      uint32_t chunk_valid =
          (row_off < valid_rows)
              ? std::min<uint32_t>(var_m, valid_rows - row_off)
              : 0u;
      MockGemmChunk(a_buf + static_cast<size_t>(row_off) * k, w,
                    c_buf + static_cast<size_t>(row_off) * n, chunk_valid,
                    var_m);
    }

    // Write back strictly [0 .. valid_rows) rows.
    std::memcpy(output_bf16 + static_cast<size_t>(slice_start) * n, c_buf,
                static_cast<size_t>(valid_rows) * n * 2u);
  }
  return true;
}

bool ExecuteMockSharedFfn(ContextImpl* impl,
                          size_t layer_idx,
                          uint32_t tokens,
                          const uint16_t* input_bf16,
                          uint16_t* output_bf16,
                          iree_status_code_t* out_code,
                          std::string* out_msg) {
  const MockWeight& w_gate = impl->mock_rt->weights[layer_idx][kSlotSharedGate];
  const MockWeight& w_up = impl->mock_rt->weights[layer_idx][kSlotSharedUp];
  const MockWeight& w_down = impl->mock_rt->weights[layer_idx][kSlotSharedDown];

  uint16_t* a0 = impl->staging_pool->host_a[0].data();
  uint16_t* a1 = impl->staging_pool->host_a[1].data();
  uint16_t* c0 = impl->staging_pool->host_c[0].data();
  uint16_t* c1 = impl->staging_pool->host_c[1].data();

  for (uint32_t slice_start = 0; slice_start < tokens;
       slice_start += impl->tile_tokens) {
    if (IsContextAborted(impl)) {
      *out_code = IREE_STATUS_ABORTED;
      *out_msg = "NPU context poisoned/quarantined before mock shared_ffn slice";
      return false;
    }
    const uint32_t valid_rows =
        std::min<uint32_t>(impl->tile_tokens, tokens - slice_start);
    const uint32_t padded_rows =
        ((valid_rows + kMStep - 1u) / kMStep) * kMStep;

    std::memcpy(a0,
                input_bf16 + static_cast<size_t>(slice_start) * kSharedFfnDim,
                static_cast<size_t>(valid_rows) * kSharedFfnDim * 2u);
    if (padded_rows > valid_rows) {
      std::memset(a0 + static_cast<size_t>(valid_rows) * kSharedFfnDim, 0,
                  static_cast<size_t>(padded_rows - valid_rows) *
                      kSharedFfnDim * 2u);
    }

    std::vector<std::pair<uint32_t, size_t>> plan;
    if (!DecomposePaddedRows(padded_rows, impl->mock_rt->variant_m_desc,
                             &plan)) {
      *out_code = IREE_STATUS_INTERNAL;
      *out_msg = "mock shared_ffn failed decomposing padded_rows";
      return false;
    }
    for (const auto& [row_off, vidx] : plan) {
      uint32_t var_m = impl->mock_rt->variant_m_desc[vidx];
      uint32_t chunk_valid =
          (row_off < valid_rows)
              ? std::min<uint32_t>(var_m, valid_rows - row_off)
              : 0u;
      MockGemmChunk(a0 + static_cast<size_t>(row_off) * kSharedFfnDim, w_gate,
                    c0 + static_cast<size_t>(row_off) * kSharedFfnHidden,
                    chunk_valid, var_m);
      MockGemmChunk(a0 + static_cast<size_t>(row_off) * kSharedFfnDim, w_up,
                    c1 + static_cast<size_t>(row_off) * kSharedFfnHidden,
                    chunk_valid, var_m);
    }

    SharedSiluMulBf16(c0, c1, a1,
                      static_cast<size_t>(valid_rows) * kSharedFfnHidden);
    if (padded_rows > valid_rows) {
      std::memset(a1 + static_cast<size_t>(valid_rows) * kSharedFfnHidden, 0,
                  static_cast<size_t>(padded_rows - valid_rows) *
                      kSharedFfnHidden * 2u);
    }

    for (const auto& [row_off, vidx] : plan) {
      uint32_t var_m = impl->mock_rt->variant_m_desc[vidx];
      uint32_t chunk_valid =
          (row_off < valid_rows)
              ? std::min<uint32_t>(var_m, valid_rows - row_off)
              : 0u;
      MockGemmChunk(a1 + static_cast<size_t>(row_off) * kSharedFfnHidden,
                    w_down, c0 + static_cast<size_t>(row_off) * kSharedFfnDim,
                    chunk_valid, var_m);
    }

    std::memcpy(output_bf16 + static_cast<size_t>(slice_start) * kSharedFfnDim,
                c0, static_cast<size_t>(valid_rows) * kSharedFfnDim * 2u);
  }
  return true;
}

void WorkerLoop(std::shared_ptr<ContextImpl> impl) {
  try {
#if defined(__linux__)
    pthread_setname_np(pthread_self(), "loom-npu");
    if (const char* cpu_env = std::getenv("LOOM_NPU_WORKER_CPU")) {
      if (cpu_env[0] != '\0') {
        char* end = nullptr;
        long cpu_id = std::strtol(cpu_env, &end, 10);
        if (end != cpu_env && *end == '\0' && cpu_id >= 0 &&
            cpu_id < CPU_SETSIZE) {
          cpu_set_t set;
          CPU_ZERO(&set);
          CPU_SET(static_cast<int>(cpu_id), &set);
          (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
      }
    }
#endif

    while (true) {
      std::shared_ptr<Job> job;
      loom_npu_fault_kind_t injected_fault = LOOM_NPU_FAULT_NONE;
      {
        std::unique_lock<std::mutex> lock(impl->mu);
        impl->cv_work.wait(lock, [&]() {
          return !impl->queue.empty() || impl->shutting_down;
        });
        if (impl->queue.empty() && impl->shutting_down) {
          break;
        }
        job = std::move(impl->queue.front());
        impl->queue.pop_front();
        if (impl->poisoned || impl->quarantined ||
            !impl->healthy.load(std::memory_order_acquire) || job->cancelled) {
          job->cancelled = true;
          job->done = true;
          job->status_code = IREE_STATUS_ABORTED;
          job->status_msg = "NPU context poisoned/drained";
          impl->cv_done.notify_all();
          continue;
        }
        impl->worker_busy = true;
        auto fit = impl->faults.find(FaultKey{job->layer, job->op});
        if (fit != impl->faults.end()) {
          injected_fault = fit->second;
          impl->faults.erase(fit);
        }
      }

      iree_status_code_t code = IREE_STATUS_OK;
      std::string msg;

      try {
        if (injected_fault == LOOM_NPU_FAULT_RUNTIME_ERROR) {
          impl->healthy.store(false, std::memory_order_release);
          code = IREE_STATUS_INTERNAL;
          msg = "injected NPU runtime error";
        } else if (injected_fault == LOOM_NPU_FAULT_TIMEOUT_RECOVERABLE) {
          // Wait until poisoned/shutting_down (so drain retires cleanly!) or a
          // bounded synthetic watchdog duration (200 ms).
          std::unique_lock<std::mutex> lock(impl->mu);
          uint32_t wait_ms = std::min<uint32_t>(impl->watchdog_ms, 200u);
          impl->cv_work.wait_for(
              lock, std::chrono::milliseconds(wait_ms),
              [&]() { return impl->poisoned || impl->shutting_down; });
          impl->healthy.store(false, std::memory_order_release);
          code = IREE_STATUS_DEADLINE_EXCEEDED;
          msg = "injected recoverable NPU watchdog timeout";
        } else if (injected_fault == LOOM_NPU_FAULT_UNRETIRABLE) {
          // Simulate a permanently stuck hardware DMA that does NOT retire
          // during drain_and_poison; cancel any already-queued jobs so they
          // cannot execute on quarantined staging BOs, then block forever.
          std::unique_lock<std::mutex> lock(impl->mu);
          PoisonAndCancelQueuedLocked(
              impl.get(), "NPU context poisoned by unretirable fault");
          impl->cv_done.notify_all();
          impl->cv_unretirable.wait(lock, []() { return false; });
          return;
        } else {
          size_t layer_idx = static_cast<size_t>(job->layer - impl->begin_layer);
          bool ok = false;
          if (impl->use_mock) {
            if (job->op == LOOM_NPU_OP_SHARED_FFN) {
              ok = ExecuteMockSharedFfn(impl.get(), layer_idx, job->tokens,
                                        job->input_bf16, job->output_bf16,
                                        &code, &msg);
            } else {
              WeightSlot slot = static_cast<WeightSlot>(job->op);
              ok = ExecuteMockSingleGemm(impl.get(), layer_idx, slot,
                                         job->tokens, job->input_bf16,
                                         job->output_bf16, &code, &msg);
            }
          } else {
            if (job->op == LOOM_NPU_OP_SHARED_FFN) {
              ok = ExecuteXrtSharedFfn(impl.get(), layer_idx, job->tokens,
                                       job->input_bf16, job->output_bf16, &code,
                                       &msg);
            } else {
              WeightSlot slot = static_cast<WeightSlot>(job->op);
              ok = ExecuteXrtSingleGemm(impl.get(), layer_idx, slot,
                                        job->tokens, job->input_bf16,
                                        job->output_bf16, &code, &msg);
            }
          }
          if (!ok) {
            impl->healthy.store(false, std::memory_order_release);
          }
        }
      } catch (const std::exception& e) {
        impl->healthy.store(false, std::memory_order_release);
        code = IREE_STATUS_INTERNAL;
        try {
          msg = std::string("worker exception: ") + e.what();
        } catch (...) {
        }
      } catch (...) {
        impl->healthy.store(false, std::memory_order_release);
        code = IREE_STATUS_INTERNAL;
      }

      {
        std::lock_guard<std::mutex> lock(impl->mu);
        if (code != IREE_STATUS_OK) {
          PoisonAndCancelQueuedLocked(
              impl.get(), "NPU context poisoned after prior failure");
        }
        job->status_code = code;
        job->status_msg = std::move(msg);
        job->done = true;
        impl->worker_busy = false;
      }
      impl->cv_done.notify_all();
    }
  } catch (...) {
    try {
      impl->healthy.store(false, std::memory_order_release);
      std::lock_guard<std::mutex> lock(impl->mu);
      PoisonAndCancelQueuedLocked(impl.get(), "NPU worker terminated on error");
      impl->worker_busy = false;
      impl->cv_done.notify_all();
    } catch (...) {
    }
  }
}

iree_status_t HandleInitFailureCStr(loom_npu_mode_t mode,
                                    iree_status_code_t code,
                                    const char* reason,
                                    loom_npu_ctx_t** out_ctx) noexcept {
  *out_ctx = nullptr;
  const char* msg = (reason != nullptr) ? reason : "unknown NPU init error";
  if (mode == LOOM_NPU_MODE_AUTO) {
    std::fprintf(stderr, "[loom-npu] AUTO fallback to GPU: %s\n", msg);
    return iree_ok_status();
  }
  return iree_make_status(code, "%s", msg);
}

iree_status_t HandleInitFailure(loom_npu_mode_t mode,
                                iree_status_code_t code,
                                const std::string& reason,
                                loom_npu_ctx_t** out_ctx) noexcept {
  return HandleInitFailureCStr(mode, code, reason.c_str(), out_ctx);
}

}  // namespace

struct loom_npu_ctx {
  std::shared_ptr<ContextImpl> impl;
};

extern "C" {

bool loom_npu_validate_kernel_bundle_json_for_test(const char* json_path,
                                                   const char* dtype,
                                                   uint32_t k,
                                                   uint32_t n) {
  try {
    if (json_path == nullptr || dtype == nullptr) return false;
    JsonVal meta_json;
    std::string err;
    if (!ParseJsonFile(fs::path(json_path), &meta_json, &err)) return false;
    KernelBundleMeta meta;
    std::string stem = KernelStem(dtype, k, n);
    return ParseAndValidateKernelBundleMeta(meta_json, stem, dtype, k, n, &meta,
                                            &err);
  } catch (...) {
    return false;
  }
}

iree_status_t loom_npu_init(const char* manifest_path,
                            uint32_t begin_layer,
                            uint32_t end_layer,
                            uint32_t max_tile_tokens,
                            loom_npu_mode_t mode,
                            loom_npu_ctx_t** out_ctx) {
  if (out_ctx == nullptr) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "out_ctx must not be NULL");
  }
  *out_ctx = nullptr;

  if (mode == LOOM_NPU_MODE_OFF) {
    return iree_ok_status();
  }
  if (mode != LOOM_NPU_MODE_AUTO && mode != LOOM_NPU_MODE_REQUIRED) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid loom_npu_mode_t value: %d",
                            static_cast<int>(mode));
  }

  try {
    ParsedManifest mf;
    std::string err;
    if (!ParseAndValidateManifest(manifest_path, begin_layer, end_layer,
                                  max_tile_tokens, &mf, &err)) {
      return HandleInitFailure(mode, IREE_STATUS_INVALID_ARGUMENT, err,
                               out_ctx);
    }

    // Select backend ("xrt" default, "mock" for deterministic CPU tests).
    bool use_mock = false;
    if (const char* backend_env = std::getenv("LOOM_NPU_BACKEND")) {
      std::string b(backend_env);
      if (b == "mock") {
        use_mock = true;
      } else if (b.empty() || b == "xrt") {
        use_mock = false;
      } else {
        return HandleInitFailure(mode, IREE_STATUS_INVALID_ARGUMENT,
                                 "unknown LOOM_NPU_BACKEND: " + b, out_ctx);
      }
    }

    auto impl = std::make_shared<ContextImpl>();
    impl->use_mock = use_mock;
    impl->begin_layer = begin_layer;
    impl->end_layer = end_layer;
    impl->op_widths = mf.op_widths;
    impl->watchdog_ms =
        ReadEnvUint32("LOOM_NPU_TIMEOUT_MS", kDefaultWatchdogMs);
    impl->drain_grace_ms =
        ReadEnvUint32("LOOM_NPU_DRAIN_GRACE_MS", kDefaultDrainGraceMs);

    // Determine peak K and N across enabled slots in [begin_layer, end_layer)
    // and clamp tile_tokens so the 2-slot ping-pong staging pool stays <= 128 MiB.
    uint32_t max_k = 0;
    uint32_t max_n = 0;
    const size_t num_slice_layers = static_cast<size_t>(end_layer - begin_layer);
    for (size_t li = 0; li < num_slice_layers; ++li) {
      for (size_t s = 0; s < kSlotCount; ++s) {
        if (!mf.has_entry[li][s]) continue;
        max_k = std::max(max_k, mf.layer_entries[li][s].cols);
        max_n = std::max(max_n, mf.layer_entries[li][s].rows);
      }
    }

    uint32_t eff_tile_tokens = max_tile_tokens;
    if (max_k > 0 && max_n > 0) {
      const size_t bytes_per_row_pair =
          (static_cast<size_t>(max_k) + static_cast<size_t>(max_n)) * 2u;
      const size_t max_rows_for_budget =
          kMaxStagingPoolBytes / (2u * bytes_per_row_pair);
      uint32_t budget_tile =
          static_cast<uint32_t>((max_rows_for_budget / kMStep) * kMStep);
      if (budget_tile < kMStep) budget_tile = kMStep;
      if (eff_tile_tokens > budget_tile) eff_tile_tokens = budget_tile;
    }
    impl->tile_tokens = eff_tile_tokens;
    impl->staging_pool = std::make_shared<StagingPool>();
    impl->staging_pool->a_slot_bytes =
        static_cast<size_t>(eff_tile_tokens) * max_k * 2u;
    impl->staging_pool->c_slot_bytes =
        static_cast<size_t>(eff_tile_tokens) * max_n * 2u;

    std::ifstream wf(mf.weights_path, std::ios::binary);
    if (!wf) {
      return HandleInitFailure(
          mode, IREE_STATUS_NOT_FOUND,
          "cannot reopen weights file: " + mf.weights_path.string(), out_ctx);
    }

    auto read_entry_raw = [&](const WeightEntry& we,
                              std::vector<uint8_t>* raw) -> bool {
      raw->resize(static_cast<size_t>(we.byte_len));
      wf.seekg(static_cast<std::streamoff>(we.offset));
      if (!wf ||
          !wf.read(reinterpret_cast<char*>(raw->data()),
                   static_cast<std::streamsize>(we.byte_len)) ||
          static_cast<uint64_t>(wf.gcount()) != we.byte_len) {
        err =
            "failed reading weight bytes for layer " + std::to_string(we.layer);
        return false;
      }
      return true;
    };

    if (use_mock) {
      impl->mock_rt = std::make_unique<MockRuntime>();
      impl->mock_rt->weights.resize(num_slice_layers);
      for (size_t li = 0; li < num_slice_layers; ++li) {
        for (size_t s = 0; s < kSlotCount; ++s) {
          if (!mf.has_entry[li][s]) continue;
          const WeightEntry& we = mf.layer_entries[li][s];
          std::vector<uint8_t> raw;
          if (!read_entry_raw(we, &raw)) {
            return HandleInitFailure(mode, IREE_STATUS_DATA_LOSS, err, out_ctx);
          }
          MockWeight mw;
          mw.rows = we.rows;
          mw.cols = we.cols;
          const size_t total = static_cast<size_t>(we.rows) * we.cols;
          mw.data_nk.resize(total);
          if (we.dtype == "bfp16ebs8") {
            DecodeBfp16ToF32(raw.data(), total, mw.data_nk.data());
          } else {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < total; ++i) mw.data_nk[i] = Bf16ToF32(src[i]);
          }
          impl->mock_rt->weights[li][s] = std::move(mw);
        }
      }
      for (size_t stg = 0; stg < 2; ++stg) {
        impl->staging_pool->host_a[stg].assign(
            impl->staging_pool->a_slot_bytes / 2u, 0u);
        impl->staging_pool->host_c[stg].assign(
            impl->staging_pool->c_slot_bytes / 2u, 0u);
      }
    } else {
      auto rt = std::make_shared<XrtRuntime>();
      if (!rt->api.Load(&err)) {
        return HandleInitFailure(mode, IREE_STATUS_UNAVAILABLE, err, out_ctx);
      }
      try {
        rt->api.dev_ctor(&rt->device, 0u);
        rt->device_valid = true;
      } catch (const std::exception& e) {
        return HandleInitFailure(
            mode, IREE_STATUS_UNAVAILABLE,
            std::string("failed to open XRT device 0: ") + e.what(), out_ctx);
      } catch (...) {
        return HandleInitFailure(
            mode, IREE_STATUS_UNAVAILABLE,
            "unknown exception opening XRT device 0", out_ctx);
      }

      // Collect unique (dtype, K, N) kernel bundles needed for [begin, end).
      std::vector<std::tuple<std::string, uint32_t, uint32_t>> needed_keys;
      std::vector<std::string> needed_stems;
      for (size_t li = 0; li < num_slice_layers; ++li) {
        for (size_t s = 0; s < kSlotCount; ++s) {
          if (!mf.has_entry[li][s]) continue;
          const WeightEntry& we = mf.layer_entries[li][s];
          auto key = std::make_tuple(we.dtype, we.cols, we.rows);
          if (std::find(needed_keys.begin(), needed_keys.end(), key) ==
              needed_keys.end()) {
            needed_keys.push_back(key);
            needed_stems.push_back(KernelStem(we.dtype, we.cols, we.rows));
          }
        }
      }

      if (!needed_keys.empty()) {
        fs::path xclbin_dir;
        if (!DiscoverXclbinDir(mf, needed_stems, &xclbin_dir, &err)) {
          return HandleInitFailure(mode, IREE_STATUS_NOT_FOUND, err, out_ctx);
        }
        for (const auto& [dt, k, n] : needed_keys) {
          std::unique_ptr<XrtKernelBundle> kb;
          if (!LoadXrtKernelBundle(rt.get(), xclbin_dir, dt, k, n, &kb, &err)) {
            return HandleInitFailure(mode, IREE_STATUS_UNAVAILABLE, err,
                                     out_ctx);
          }
          rt->kernels[std::make_tuple(dt, k, n)] = std::move(kb);
        }

        // Allocate resident weight BOs strictly for [begin_layer, end_layer).
        rt->weight_bos.resize(num_slice_layers);
        rt->slot_kernels.resize(num_slice_layers);
        for (size_t li = 0; li < num_slice_layers; ++li) {
          rt->slot_kernels[li].fill(nullptr);
          for (size_t s = 0; s < kSlotCount; ++s) {
            if (!mf.has_entry[li][s]) continue;
            const WeightEntry& we = mf.layer_entries[li][s];
            auto kit =
                rt->kernels.find(std::make_tuple(we.dtype, we.cols, we.rows));
            if (kit == rt->kernels.end() || !kit->second) {
              return HandleInitFailure(
                  mode, IREE_STATUS_INTERNAL,
                  "missing loaded kernel bundle for weight entry", out_ctx);
            }
            XrtKernelBundle* kb = kit->second.get();
            if (we.dtype != kb->dtype) {
              return HandleInitFailure(
                  mode, IREE_STATUS_INVALID_ARGUMENT,
                  "weight entry dtype does not match kernel bundle dtype",
                  out_ctx);
            }
            rt->slot_kernels[li][s] = kb;

            std::vector<uint8_t> raw;
            if (!read_entry_raw(we, &raw)) {
              return HandleInitFailure(mode, IREE_STATUS_DATA_LOSS, err,
                                       out_ctx);
            }
            std::vector<uint8_t> packed;
            if (kb->dtype == "bfp16ebs8") {
              packed = PackWeightsBfp16C32(raw.data(), we.rows, we.cols,
                                           kb->tile_n, kb->tile_k, kb->columns);
            } else if (kb->dtype == "bf16") {
              packed = PackWeightsBf16C32(
                  reinterpret_cast<const uint16_t*>(raw.data()), we.rows,
                  we.cols, kb->tile_n, kb->tile_k, kb->columns);
            } else {
              return HandleInitFailure(mode, IREE_STATUS_INVALID_ARGUMENT,
                                       "unsupported kernel dtype: " + kb->dtype,
                                       out_ctx);
            }

            try {
              XrtBo bo;
              bo.api = &rt->api;
              rt->api.bo_ctor(&bo.handle, &rt->device, packed.size(),
                              kXrtBoFlagsHostOnly,
                              static_cast<uint32_t>(kb->grp_b));
              bo.valid = true;
              bo.bytes = packed.size();
              bo.mapped = rt->api.bo_map(&bo.handle);
              std::memcpy(bo.mapped, packed.data(), packed.size());
              rt->api.bo_sync(&bo.handle, kXclBoSyncToDevice, packed.size(), 0);
              rt->weight_bos[li][s] = std::move(bo);
            } catch (const std::exception& e) {
              return HandleInitFailure(
                  mode, IREE_STATUS_RESOURCE_EXHAUSTED,
                  std::string("failed allocating resident weight BO: ") +
                      e.what(),
                  out_ctx);
            } catch (...) {
              return HandleInitFailure(
                  mode, IREE_STATUS_RESOURCE_EXHAUSTED,
                  "unknown exception allocating resident weight BO", out_ctx);
            }
          }
        }

        // Pre-allocate persistent 2-slot ping-pong staging BO pool (<= 128 MiB),
        // shared across all loaded hardware contexts (verified on Ciru NPU2).
        impl->staging_pool->rt_ref = rt;
        XrtKernelBundle* first_kb = rt->kernels.begin()->second.get();
        try {
          for (size_t stg = 0; stg < 2; ++stg) {
            XrtBo& ba = impl->staging_pool->bo_a[stg];
            ba.api = &rt->api;
            rt->api.bo_ctor(&ba.handle, &rt->device,
                            impl->staging_pool->a_slot_bytes,
                            kXrtBoFlagsHostOnly,
                            static_cast<uint32_t>(first_kb->grp_a));
            ba.valid = true;
            ba.bytes = impl->staging_pool->a_slot_bytes;
            ba.mapped = rt->api.bo_map(&ba.handle);
            std::memset(ba.mapped, 0, ba.bytes);
            rt->api.bo_sync(&ba.handle, kXclBoSyncToDevice, ba.bytes, 0);

            XrtBo& bc = impl->staging_pool->bo_c[stg];
            bc.api = &rt->api;
            rt->api.bo_ctor(&bc.handle, &rt->device,
                            impl->staging_pool->c_slot_bytes,
                            kXrtBoFlagsHostOnly,
                            static_cast<uint32_t>(first_kb->grp_c));
            bc.valid = true;
            bc.bytes = impl->staging_pool->c_slot_bytes;
            bc.mapped = rt->api.bo_map(&bc.handle);
            std::memset(bc.mapped, 0, bc.bytes);
            rt->api.bo_sync(&bc.handle, kXclBoSyncToDevice, bc.bytes, 0);
          }
        } catch (const std::exception& e) {
          return HandleInitFailure(
              mode, IREE_STATUS_RESOURCE_EXHAUSTED,
              std::string("failed allocating ping-pong staging BOs: ") +
                  e.what(),
              out_ctx);
        } catch (...) {
          return HandleInitFailure(
              mode, IREE_STATUS_RESOURCE_EXHAUSTED,
              "unknown exception allocating ping-pong staging BOs", out_ctx);
        }
      }
      impl->xrt_rt = std::move(rt);
    }

    // Allocate outer handle before launching worker so thread creation is the
    // final fallible operation.
    auto ctx = std::make_unique<loom_npu_ctx>();
    impl->worker = std::thread(WorkerLoop, impl);
    ctx->impl = std::move(impl);
    *out_ctx = ctx.release();
    return iree_ok_status();
  } catch (const std::bad_alloc&) {
    return HandleInitFailureCStr(mode, IREE_STATUS_RESOURCE_EXHAUSTED,
                                 "out of memory in loom_npu_init", out_ctx);
  } catch (const std::exception& e) {
    return HandleInitFailureCStr(mode, IREE_STATUS_INTERNAL, e.what(), out_ctx);
  } catch (...) {
    return HandleInitFailureCStr(mode, IREE_STATUS_INTERNAL,
                                 "unknown C++ exception in loom_npu_init",
                                 out_ctx);
  }
}

iree_status_t loom_npu_submit(loom_npu_ctx_t* ctx,
                              loom_npu_op_t op,
                              uint32_t layer,
                              uint32_t tokens,
                              const uint16_t* input_bf16,
                              uint16_t* output_bf16,
                              loom_npu_ticket_t* out_ticket) {
  try {
    if (ctx == nullptr || !ctx->impl || out_ticket == nullptr ||
        input_bf16 == nullptr || output_bf16 == nullptr || tokens == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid arguments to loom_npu_submit");
    }
    if (op < 0 || op >= LOOM_NPU_OP_COUNT) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid loom_npu_op_t: %d",
                              static_cast<int>(op));
    }
    auto& impl = *ctx->impl;
    if (layer < impl.begin_layer || layer >= impl.end_layer) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "layer %u outside initialized range [%u, %u)",
                              layer, impl.begin_layer, impl.end_layer);
    }
    if (impl.op_widths[op] == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "op %d is disabled (width=0)",
                              static_cast<int>(op));
    }
    bool is_qsa = (layer % 4) == 3;
    if ((op == LOOM_NPU_OP_GDN_Z || op == LOOM_NPU_OP_GDN_OUT_HI) && is_qsa) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "GDN op %d submitted on QSA layer %u",
                              static_cast<int>(op), layer);
    }
    if ((op == LOOM_NPU_OP_QSA_Q_HI || op == LOOM_NPU_OP_QSA_OUT_HI) &&
        !is_qsa) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "QSA op %d submitted on GDN layer %u",
                              static_cast<int>(op), layer);
    }

    std::lock_guard<std::mutex> lock(impl.mu);
    if (impl.poisoned || impl.quarantined ||
        !impl.healthy.load(std::memory_order_acquire)) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "NPU context is unhealthy or poisoned");
    }

    auto job = std::make_shared<Job>();
    job->ticket = impl.next_ticket++;
    job->op = op;
    job->layer = layer;
    job->tokens = tokens;
    job->input_bf16 = input_bf16;
    job->output_bf16 = output_bf16;

    impl.tickets[job->ticket] = job;
    impl.queue.push_back(job);
    *out_ticket = job->ticket;
    impl.cv_work.notify_one();
    return iree_ok_status();
  } catch (const std::bad_alloc&) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "out of memory in loom_npu_submit");
  } catch (const std::exception& e) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "C++ exception in loom_npu_submit: %s", e.what());
  } catch (...) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "unknown C++ exception in loom_npu_submit");
  }
}

iree_status_t loom_npu_wait(loom_npu_ctx_t* ctx,
                            loom_npu_ticket_t ticket,
                            uint32_t timeout_ms) {
  try {
    if (ctx == nullptr || !ctx->impl || ticket == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid arguments to loom_npu_wait");
    }
    auto& impl = *ctx->impl;
    std::unique_lock<std::mutex> lock(impl.mu);
    auto it = impl.tickets.find(ticket);
    if (it == impl.tickets.end()) {
      return iree_make_status(
          IREE_STATUS_NOT_FOUND,
          "unknown or already completed NPU ticket %" PRIu64, ticket);
    }
    std::shared_ptr<Job> job = it->second;
    bool finished = impl.cv_done.wait_for(
        lock, std::chrono::milliseconds(timeout_ms),
        [&]() { return job->done; });
    if (!finished) {
      PoisonAndCancelQueuedLocked(&impl,
                                  "NPU context poisoned after wait timeout");
      impl.cv_work.notify_all();
      impl.cv_done.notify_all();
      return iree_make_status(IREE_STATUS_DEADLINE_EXCEEDED,
                              "NPU ticket %" PRIu64 " timed out after %u ms",
                              ticket, timeout_ms);
    }

    impl.tickets.erase(ticket);
    if (job->status_code == IREE_STATUS_OK) {
      return iree_ok_status();
    }
    return iree_make_status(job->status_code, "%s", job->status_msg.c_str());
  } catch (const std::bad_alloc&) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "out of memory in loom_npu_wait");
  } catch (const std::exception& e) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "C++ exception in loom_npu_wait: %s", e.what());
  } catch (...) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "unknown C++ exception in loom_npu_wait");
  }
}

bool loom_npu_drain_and_poison(loom_npu_ctx_t* ctx) {
  try {
    if (ctx == nullptr || !ctx->impl) return true;
    auto& impl = *ctx->impl;
    impl.healthy.store(false, std::memory_order_release);

    std::unique_lock<std::mutex> lock(impl.mu);
    PoisonAndCancelQueuedLocked(&impl, "NPU context poisoned/drained");
    impl.cv_work.notify_all();
    impl.cv_done.notify_all();

    if (impl.quarantined) return false;

    bool retired = impl.cv_done.wait_for(
        lock, std::chrono::milliseconds(impl.drain_grace_ms),
        [&]() { return !impl.worker_busy; });
    if (!retired || impl.quarantined) {
      impl.quarantined = true;
      QuarantineResource(impl.staging_pool);
      QuarantineResource(impl.xrt_rt);
      return false;
    }
    return true;
  } catch (...) {
    if (ctx != nullptr && ctx->impl) {
      ctx->impl->healthy.store(false, std::memory_order_release);
    }
    return false;
  }
}

bool loom_npu_is_healthy(const loom_npu_ctx_t* ctx) {
  try {
    return ctx != nullptr && ctx->impl &&
           ctx->impl->healthy.load(std::memory_order_acquire);
  } catch (...) {
    return false;
  }
}

uint32_t loom_npu_op_width(const loom_npu_ctx_t* ctx, loom_npu_op_t op) {
  try {
    if (ctx == nullptr || !ctx->impl) return 0u;
    if (op < 0 || op >= LOOM_NPU_OP_COUNT) return 0u;
    return ctx->impl->op_widths[op];
  } catch (...) {
    return 0u;
  }
}

void loom_npu_shutdown(loom_npu_ctx_t* ctx) {
  try {
    if (ctx == nullptr) return;
    if (ctx->impl) {
      auto& impl = *ctx->impl;
      bool retired = loom_npu_drain_and_poison(ctx);
      bool is_quarantined = false;
      {
        std::lock_guard<std::mutex> lock(impl.mu);
        impl.shutting_down = true;
        is_quarantined = impl.quarantined || !retired;
      }
      impl.cv_work.notify_all();
      if (impl.worker.joinable()) {
        if (is_quarantined) {
          // Worker is stuck inside an unretirable op; detach cleanly. Worker
          // holds its own std::shared_ptr<ContextImpl> so no UAF occurs, and
          // staging BOs / XRT runtime remain quarantined.
          impl.worker.detach();
        } else {
          impl.worker.join();
        }
      }
    }
    delete ctx;
  } catch (...) {
  }
}

void loom_npu_inject_fault_for_test(loom_npu_ctx_t* ctx,
                                    uint32_t layer,
                                    loom_npu_op_t op,
                                    loom_npu_fault_kind_t fault_kind) {
  try {
    if (ctx == nullptr || !ctx->impl) return;
    if (op < 0 || op >= LOOM_NPU_OP_COUNT) return;
    std::lock_guard<std::mutex> lock(ctx->impl->mu);
    FaultKey key{layer, op};
    if (fault_kind == LOOM_NPU_FAULT_NONE) {
      ctx->impl->faults.erase(key);
    } else {
      ctx->impl->faults[key] = fault_kind;
    }
  } catch (...) {
  }
}

}  // extern "C"
