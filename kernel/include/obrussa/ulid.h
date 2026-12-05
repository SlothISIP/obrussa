#pragma once
#include <cstdint>
#include <string>
#include <string_view>

namespace obrussa {

// Crockford ULID, 26 chars. Clock/rng injectable for tests.
std::string make_ulid(uint64_t unix_ms, const uint8_t rand80[10]);
std::string make_ulid();  // wall clock + random_device
bool is_ulid(std::string_view s);

}  // namespace obrussa
