#include "obrussa/ulid.h"
#include <chrono>
#include <cstring>
#include <mutex>
#include <random>

namespace obrussa {
namespace {
constexpr char kCrockford[] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

void encode(uint8_t* dst26, const uint8_t src16[16]) {
  // 128 bits → 26 * 5 bits
  uint8_t out[26];
  int bit = 0;
  for (int i = 0; i < 26; ++i) {
    int v = 0;
    for (int b = 0; b < 5; ++b) {
      int pos = bit + b;
      int byte = pos / 8;
      int off = 7 - (pos % 8);
      if (byte < 16) v = (v << 1) | ((src16[byte] >> off) & 1);
    }
    out[i] = static_cast<uint8_t>(v);
    bit += 5;
  }
  for (int i = 0; i < 26; ++i) dst26[i] = static_cast<uint8_t>(kCrockford[out[i] & 31]);
}
}  // namespace

std::string make_ulid(uint64_t unix_ms, const uint8_t rand80[10]) {
  uint8_t raw[16] = {};
  // 48-bit timestamp big-endian in first 6 bytes
  for (int i = 0; i < 6; ++i) raw[i] = static_cast<uint8_t>((unix_ms >> (8 * (5 - i))) & 0xff);
  for (int i = 0; i < 10; ++i) raw[6 + i] = rand80[i];
  uint8_t chars[26];
  encode(chars, raw);
  return std::string(reinterpret_cast<char*>(chars), 26);
}

// Monotonic within the process (ULID spec): a second id in the same millisecond is the previous
// random part + 1, so id order is creation order. Queue pairing sorts ports by id.
std::string make_ulid() {
  auto ms = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
  static std::mutex mu;
  static uint64_t last_ms = 0;
  static uint8_t last_r[10] = {};
  std::lock_guard<std::mutex> lock(mu);
  uint8_t r[10];
  if (ms <= last_ms) {
    ms = last_ms;
    std::memcpy(r, last_r, sizeof r);
    for (int i = 9; i >= 0 && ++r[i] == 0; --i) {
    }
  } else {
    std::random_device rd;
    for (int i = 0; i < 10; ++i) r[i] = static_cast<uint8_t>(rd() & 0xff);
    r[0] &= 0x7f;  // headroom so +1 never wraps the 80 bits
  }
  last_ms = ms;
  std::memcpy(last_r, r, sizeof r);
  return make_ulid(ms, r);
}

bool is_ulid(std::string_view s) {
  if (s.size() != 26) return false;
  for (char c : s) {
    const char* p = kCrockford;
    bool ok = false;
    for (int i = 0; i < 32; ++i)
      if (p[i] == c) ok = true;
    if (!ok) return false;
  }
  return true;
}

}  // namespace obrussa
