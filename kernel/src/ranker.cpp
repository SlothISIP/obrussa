#include "obrussa/ranker.h"
#include "obrussa/ranker_weights.h"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>

namespace obrussa {

static_assert(rk::kFeatVer == kFeatVer, "ranker_weights.h was exported for another feature version");
static_assert(rk::kDims[0] == kFeatN && rk::kDims[rk::kLayers] == 1, "ranker_weights.h shape");

namespace {
constexpr int kMaxWidth = 64;
constexpr bool widths_fit() {
  for (int l = 0; l <= rk::kLayers; ++l)
    if (rk::kDims[l] < 1 || rk::kDims[l] > kMaxWidth) return false;
  return true;
}
static_assert(widths_fit(), "a ranker layer is wider than kMaxWidth");
}  // namespace

// Affine layers, ReLU between them, one output. The sum runs in input order like rl/ranker.py.
double ranker_score(const double* f) {
  double a[kMaxWidth], b[kMaxWidth];
  int n = rk::kDims[0];
  std::copy(f, f + n, a);
  int w = 0, bi = 0;
  for (int l = 0; l < rk::kLayers; ++l) {
    const int m = rk::kDims[l + 1];
    for (int j = 0; j < m; ++j) {
      double s = rk::kB[bi + j];
      for (int i = 0; i < n; ++i) s += rk::kW[w + j * n + i] * a[i];
      b[j] = l + 1 < rk::kLayers ? std::max(s, 0.0) : s;
    }
    w += m * n;
    bi += m;
    std::copy(b, b + m, a);
    n = m;
  }
  return a[0];
}

double ranker_tau() { return rk::kTau; }

const char* ranker_id() { return rk::kId; }

std::string ranker_id_now() {
  uint64_t h = 1469598103934665603ull;
  auto feed = [&](uint64_t x) {
    for (int i = 0; i < 8; ++i) {
      h ^= (x >> (8 * i)) & 0xffu;
      h *= 1099511628211ull;
    }
  };
  feed(static_cast<uint64_t>(rk::kFeatVer));
  feed(static_cast<uint64_t>(rk::kLayers));
  for (int l = 0; l <= rk::kLayers; ++l) feed(static_cast<uint64_t>(rk::kDims[l]));
  for (double v : rk::kW) feed(std::bit_cast<uint64_t>(v));
  for (double v : rk::kB) feed(std::bit_cast<uint64_t>(v));
  feed(std::bit_cast<uint64_t>(rk::kTau));
  char buf[24];
  std::snprintf(buf, sizeof buf, "rk1-%016llx", static_cast<unsigned long long>(h));
  return buf;
}

}  // namespace obrussa
