#include "obrussa/traynet.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <queue>
#include <unordered_set>

namespace obrussa {

namespace {

uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

// The generator's own stream. Never shared with the corpus generator (gen_scene) or the solver.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(mix64(seed) | 1) {}
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  double range(double a, double b) { return a + (b - a) * uni(); }
  double mm(double a, double b) { return std::round(range(a, b)); }  // 1 mm grid
  int irange(int a, int b) { return a + static_cast<int>(next() % static_cast<uint64_t>(b - a + 1)); }
  bool chance(double p) { return uni() < p; }
  double pick(std::initializer_list<double> v) {
    return *(v.begin() + irange(0, static_cast<int>(v.size()) - 1));
  }
};

struct Fnv {
  uint64_t h = 1469598103934665603ULL;
  void u64(uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= (v >> (8 * i)) & 0xffULL;
      h *= 1099511628211ULL;
    }
  }
  void d(double x) { u64(static_cast<uint64_t>(std::llround(x * 100.0))); }
  void v(Vec3 p) {
    d(p.x);
    d(p.y);
    d(p.z);
  }
};

constexpr double kZ0 = 1200;   // level 0 tray centreline
constexpr double kH = 100;     // tray depth
constexpr double kStand = 30;  // a port stands this far above its cabinet: its 20 mm grid cell stays clear

// A tray on a line. ax 0: along X at (y = f1, z = f2); 1: along Y at (x = f1, z = f2);
// 2: a riser along Z at (x = f1, y = f2), w × w square.
struct Line {
  int ax = 0;
  double f1 = 0, f2 = 0, s0 = 0, s1 = 0, w = 200;
};

Vec3 line_pt(const Line& l, double s) {
  if (l.ax == 0) return {s, l.f1, l.f2};
  if (l.ax == 1) return {l.f1, s, l.f2};
  return {l.f1, l.f2, s};
}

TnBox line_box(const Line& l) {
  TnBox b;
  b.role = kTnTray;
  const double m = 0.5 * (l.s0 + l.s1), L = l.s1 - l.s0;
  b.c = line_pt(l, m);
  if (l.ax == 0) b.size = {L, l.w, kH};
  else if (l.ax == 1) b.size = {l.w, L, kH};
  else b.size = {l.w, l.w, L};
  return b;
}

Aabb aabb_of(const TnBox& b) {
  Aabb a;
  a.expand(b.c - b.size * 0.5);
  a.expand(b.c + b.size * 0.5);
  return a;
}

bool overlap(const Aabb& a, const Aabb& b, double pad) {
  return a.mn.x < b.mx.x + pad && a.mx.x > b.mn.x - pad && a.mn.y < b.mx.y + pad &&
         a.mx.y > b.mn.y - pad && a.mn.z < b.mx.z + pad && a.mx.z > b.mn.z - pad;
}

bool in_range(double v, double a, double b) { return v >= a && v <= b; }

// Where line a crosses line b (same level, or a riser through a tray's centreline): *sa on a.
bool line_cross(const Line& a, const Line& b, double* sa, Vec3* p) {
  if (a.ax == b.ax) return false;
  Vec3 q;
  if (a.ax != 2 && b.ax != 2) {
    if (std::abs(a.f2 - b.f2) > 1e-6) return false;
    const Line& X = a.ax == 0 ? a : b;
    const Line& Y = a.ax == 0 ? b : a;
    if (!in_range(Y.f1, X.s0, X.s1) || !in_range(X.f1, Y.s0, Y.s1)) return false;
    q = {Y.f1, X.f1, X.f2};
  } else {
    const Line& R = a.ax == 2 ? a : b;
    const Line& T = a.ax == 2 ? b : a;
    if (T.ax == 0) {
      if (std::abs(R.f2 - T.f1) > 1e-6 || !in_range(R.f1, T.s0, T.s1) || !in_range(T.f2, R.s0, R.s1))
        return false;
      q = {R.f1, T.f1, T.f2};
    } else {
      if (std::abs(R.f1 - T.f1) > 1e-6 || !in_range(R.f2, T.s0, T.s1) || !in_range(T.f2, R.s0, R.s1))
        return false;
      q = {T.f1, R.f2, T.f2};
    }
  }
  if (p) *p = q;
  if (sa) *sa = a.ax == 0 ? q.x : a.ax == 1 ? q.y : q.z;
  return true;
}

// A new tray may touch another only where their lines cross, 150 mm or more inside both.
bool tray_ok(const Line& n, const std::vector<Line>& L) {
  if (n.s1 - n.s0 < 3.0 * std::max(n.w, kH)) return false;
  const Aabb bn = aabb_of(line_box(n));
  for (auto& l : L) {
    if (!overlap(bn, aabb_of(line_box(l)), 60)) continue;
    double sn = 0, sl = 0;
    if (!line_cross(n, l, &sn, nullptr) || !line_cross(l, n, &sl, nullptr)) return false;
    if (sn - n.s0 < 150 || n.s1 - sn < 150 || sl - l.s0 < 150 || l.s1 - sl < 150) return false;
  }
  return true;
}

// Crossing parameters along line i, with both ends.
std::vector<double> stops_on(const std::vector<Line>& L, size_t i) {
  std::vector<double> st{L[i].s0, L[i].s1};
  for (size_t j = 0; j < L.size(); ++j) {
    double s = 0;
    if (j != i && line_cross(L[i], L[j], &s, nullptr)) st.push_back(s);
  }
  std::sort(st.begin(), st.end());
  return st;
}

double tray_w(Rng& r, bool wide) { return wide ? r.pick({200, 250, 300}) : r.pick({150, 200, 250}); }

std::vector<double> spaced(Rng& r, int n, double lo, double hi) {
  std::vector<double> v{0};
  for (int i = 1; i < n; ++i) v.push_back(v.back() + r.mm(lo, hi));
  return v;
}

// F1: rails along X, rungs along Y, one level. Some rungs span only part of the rails.
void fam_ladder(Rng& r, int n, std::vector<Line>* L) {
  const int nr = std::clamp(static_cast<int>(std::lround(n * 0.4)), 3, n - 3);
  const int nc = n - nr;
  const auto ys = spaced(r, nr, 650, 950), xs = spaced(r, nc, 600, 900);
  for (int j = 0; j < nr; ++j) L->push_back({0, ys[j], kZ0, xs.front() - 450, xs.back() + 450, tray_w(r, true)});
  const int full = r.irange(0, nc - 1);
  for (int i = 0; i < nc; ++i) {
    int j0 = 0, j1 = nr - 1;
    if (i != full && r.chance(0.5)) {
      j0 = r.irange(0, nr - 2);
      j1 = r.irange(j0 + 1, nr - 1);
    }
    L->push_back({1, xs[i], kZ0, ys[j0] - 350, ys[j1] + 350, tray_w(r, false)});
  }
}

// F2: two spines along X joined by links, branches off both, some with a sub-branch at the tip.
void fam_spine(Rng& r, int n, std::vector<Line>* L) {
  const double S = r.mm(750, 1000);
  const int n_link = std::max(2, n / 5);
  const int n_rest = n - 2 - n_link;
  const int n_slot = n_link + (n_rest + 1) / 2 + 3;
  const double len = 700.0 * n_slot + 600;
  L->push_back({0, 0, kZ0, 0, len, tray_w(r, true)});
  L->push_back({0, S, kZ0, 0, len, tray_w(r, true)});
  std::vector<double> slots;
  for (int k = 0; k < n_slot; ++k) slots.push_back(650 + 700.0 * k + r.mm(-80, 80));
  for (size_t k = slots.size(); k > 1; --k)
    std::swap(slots[k - 1], slots[static_cast<size_t>(r.irange(0, static_cast<int>(k) - 1))]);
  size_t si = 0;
  for (int k = 0; k < n_link && si < slots.size(); ++k)
    L->push_back({1, slots[si++], kZ0, -350, S + 350, tray_w(r, false)});
  for (; si < slots.size() && static_cast<int>(L->size()) < n; ++si) {
    const double x = slots[si];
    for (int side = 0; side < 2 && static_cast<int>(L->size()) < n; ++side) {
      if (!r.chance(0.7)) continue;
      const double blen = r.mm(900, 1600);
      const Line b{1, x, kZ0, side == 0 ? -blen : S - 350, side == 0 ? 350 : S + blen, tray_w(r, false)};
      if (!tray_ok(b, *L)) continue;
      L->push_back(b);
      if (static_cast<int>(L->size()) < n && r.chance(0.45)) {
        const double yt = side == 0 ? -blen + 300 : S + blen - 300;
        const Line sb{0, yt, kZ0, x - r.mm(350, 900), x + r.mm(350, 900), tray_w(r, false)};
        if (tray_ok(sb, *L)) L->push_back(sb);
      }
    }
  }
}

// F3: rails along X on level 0, rungs along Y on level 1 above them, a riser on every rail.
void fam_levels(Rng& r, int n, std::vector<Line>* L) {
  int n0 = std::max(3, static_cast<int>(std::lround(0.3 * n)));
  int n1 = n - 2 * n0;
  if (n1 < 3) {
    n0 = std::max(3, (n - 3) / 2);
    n1 = std::max(3, n - 2 * n0);
  }
  const double z1 = kZ0 + r.mm(420, 560);
  const auto ys = spaced(r, n0, 700, 950), xs = spaced(r, n1, 650, 900);
  for (int j = 0; j < n0; ++j) L->push_back({0, ys[j], kZ0, xs.front() - 450, xs.back() + 450, tray_w(r, true)});
  std::vector<std::pair<int, int>> span(static_cast<size_t>(n1), {0, n0 - 1});
  const int full = r.irange(0, n1 - 1);
  for (int i = 0; i < n1; ++i) {
    if (i != full && r.chance(0.3)) {
      span[static_cast<size_t>(i)].first = r.irange(0, n0 - 2);
      span[static_cast<size_t>(i)].second = r.irange(span[static_cast<size_t>(i)].first + 1, n0 - 1);
    }
    L->push_back({1, xs[i], z1, ys[span[static_cast<size_t>(i)].first] - 400,
                  ys[span[static_cast<size_t>(i)].second] + 400, tray_w(r, false)});
  }
  for (int j = 0; j < n0; ++j) {
    std::vector<int> over;
    for (int i = 0; i < n1; ++i)
      if (span[static_cast<size_t>(i)].first <= j && j <= span[static_cast<size_t>(i)].second) over.push_back(i);
    const int i = over[static_cast<size_t>(r.irange(0, static_cast<int>(over.size()) - 1))];
    L->push_back({2, xs[i], ys[j], kZ0 - 200, z1 + 200, 220});
  }
}

// F5: concentric rectangular rings with spokes between them, spurs outside and a chord inside.
void fam_rings(Rng& r, int n, std::vector<Line>* L) {
  const int nring = n >= 24 ? 3 : 2;
  const double a0 = r.mm(650, 850), b0 = r.mm(550, 750), S = r.mm(650, 850);
  std::vector<double> A, B;
  for (int k = 0; k < nring; ++k) {
    const double a = a0 + k * S, b = b0 + k * S, w = tray_w(r, true);
    A.push_back(a);
    B.push_back(b);
    L->push_back({0, -b, kZ0, -a - 300, a + 300, w});
    L->push_back({0, b, kZ0, -a - 300, a + 300, w});
    L->push_back({1, -a, kZ0, -b - 300, b + 300, w});
    L->push_back({1, a, kZ0, -b - 300, b + 300, w});
  }
  {
    const bool xchord = r.chance(0.5);
    const double off = std::round(r.range(-0.4, 0.4) * (xchord ? b0 : a0));
    Line c = xchord ? Line{0, off, kZ0, -a0 - 300, a0 + 300, tray_w(r, false)}
                    : Line{1, off, kZ0, -b0 - 300, b0 + 300, tray_w(r, false)};
    if (tray_ok(c, *L)) L->push_back(c);
  }
  for (int att = 0; att < 400 && static_cast<int>(L->size()) < n; ++att) {
    const int side = r.irange(0, 3);  // 0 top, 1 bottom, 2 right, 3 left
    const bool spoke = nring >= 2 && r.chance(0.6);
    const int k = spoke ? r.irange(0, nring - 2) : nring - 1;
    const double half = side < 2 ? A[static_cast<size_t>(k)] : B[static_cast<size_t>(k)];
    const double t = r.mm(-half + 350, half - 350);
    const double in = side < 2 ? B[static_cast<size_t>(k)] : A[static_cast<size_t>(k)];
    const double out = spoke ? (side < 2 ? B[static_cast<size_t>(k + 1)] : A[static_cast<size_t>(k + 1)]) + 300
                             : in + r.mm(800, 1400);
    const double sgn = side % 2 == 0 ? 1 : -1;
    const double lo = sgn > 0 ? in - 300 : -out, hi = sgn > 0 ? out : -in + 300;
    Line l = side < 2 ? Line{1, t, kZ0, lo, hi, tray_w(r, false)} : Line{0, t, kZ0, lo, hi, tray_w(r, false)};
    if (tray_ok(l, *L)) L->push_back(l);
  }
}

// F6: trays grown one at a time off a random tray, crossing it or parallel beside it.
void fam_irregular(Rng& r, int n, std::vector<Line>* L) {
  L->push_back({0, 0, kZ0, 0, r.mm(1800, 2800), tray_w(r, true)});
  for (int att = 0; att < 800 && static_cast<int>(L->size()) < n; ++att) {
    const Line t = (*L)[static_cast<size_t>(r.irange(0, static_cast<int>(L->size()) - 1))];
    if (t.s1 - t.s0 < 900) continue;
    const double s = r.mm(t.s0 + 350, t.s1 - 350);
    const double w = r.pick({150, 200, 250, 300});
    Line l;
    l.w = w;
    l.f2 = kZ0;
    if (r.chance(0.72)) {
      l.ax = 1 - t.ax;
      l.f1 = s;
      l.s0 = t.f1 - r.mm(500, 1600);
      l.s1 = t.f1 + r.mm(500, 1600);
    } else {
      l.ax = t.ax;
      const double side = r.chance(0.5) ? 1 : -1;
      l.f1 = t.f1 + side * (0.5 * (t.w + w) + r.mm(80, 380));
      const double len = r.mm(1200, 2600);
      l.s0 = std::round(s - r.range(0.2, 0.8) * len);
      l.s1 = l.s0 + len;
    }
    if (tray_ok(l, *L)) L->push_back(l);
  }
}

// Family 4's bulkheads: walls across X between rung columns. A rail passes a wall through an
// opening or is cut by it; every wall has an opening.
void place_walls(Rng& r, const std::vector<Line>& L, int n_wall, std::vector<TnBox>* out) {
  std::vector<double> rx;
  double ylo = 1e18, yhi = -1e18;
  for (auto& l : L) {
    if (l.ax == 1) rx.push_back(l.f1);
    if (l.ax == 0) {
      ylo = std::min(ylo, l.f1 - 0.5 * l.w);
      yhi = std::max(yhi, l.f1 + 0.5 * l.w);
    }
  }
  std::sort(rx.begin(), rx.end());
  std::vector<double> cand;
  for (size_t i = 1; i < rx.size(); ++i)
    if (rx[i] - rx[i - 1] >= 700) cand.push_back(0.5 * (rx[i] + rx[i - 1]));
  for (size_t k = cand.size(); k > 1; --k) std::swap(cand[k - 1], cand[static_cast<size_t>(r.irange(0, static_cast<int>(k) - 1))]);
  const double y0 = ylo - 600, y1 = yhi + 600, zb = kZ0 - 850, zt = kZ0 + 450;
  const double zo0 = kZ0 - 0.5 * kH - 120, zo1 = kZ0 + 0.5 * kH + 120, t = 50;
  for (int k = 0; k < n_wall && k < static_cast<int>(cand.size()); ++k) {
    const double xw = std::round(cand[static_cast<size_t>(k)]);
    std::vector<std::pair<double, double>> open;
    std::vector<const Line*> through;
    for (auto& l : L)
      if (l.ax == 0 && l.s0 < xw - 200 && l.s1 > xw + 200) through.push_back(&l);
    for (auto* l : through)
      if (r.chance(0.5)) open.push_back({l->f1 - 0.5 * l->w - 120, l->f1 + 0.5 * l->w + 120});
    if (open.empty() && !through.empty()) {
      const Line* l = through[static_cast<size_t>(r.irange(0, static_cast<int>(through.size()) - 1))];
      open.push_back({l->f1 - 0.5 * l->w - 120, l->f1 + 0.5 * l->w + 120});
    }
    std::sort(open.begin(), open.end());
    auto piece = [&](double ya, double yb, double za, double zb2) {
      if (yb - ya < 1 || zb2 - za < 1) return;
      TnBox b;
      b.role = kTnWall;
      b.c = {xw, 0.5 * (ya + yb), 0.5 * (za + zb2)};
      b.size = {t, yb - ya, zb2 - za};
      out->push_back(b);
    };
    piece(y0, y1, zb, zo0);
    piece(y0, y1, zo1, zt);
    double y = y0;
    for (auto& o : open) {
      piece(y, o.first, zo0, zo1);
      y = o.second;
    }
    piece(y, y1, zo0, zo1);
  }
}

// Pillars in crossing corners, side intruders and ducts on runs between crossings.
void place_traps(Rng& r, const std::vector<Line>& L, double qp, double qs, double qd,
                 std::vector<TnBox>* out) {
  auto free_of = [&](const TnBox& b) {
    const Aabb a = aabb_of(b);
    for (auto& o : *out)
      if (overlap(a, aabb_of(o), 40)) return false;
    return true;
  };
  for (size_t i = 0; i < L.size(); ++i)
    for (size_t j = i + 1; j < L.size(); ++j) {
      Vec3 p;
      if (L[i].ax == 2 || L[j].ax == 2 || !line_cross(L[i], L[j], nullptr, &p)) continue;
      if (!r.chance(qp)) continue;
      const double sx = r.chance(0.5) ? 1 : -1, sy = r.chance(0.5) ? 1 : -1;
      const double o = r.chance(0.5) ? 45 : 70;
      TnBox b;
      b.role = kTnPillar;
      b.c = {p.x + sx * o, p.y + sy * o, p.z};
      b.size = {40, 40, kH + 300};
      if (free_of(b)) out->push_back(b);
    }
  for (size_t i = 0; i < L.size(); ++i) {
    const Line& l = L[i];
    if (l.ax == 2) continue;
    const auto st = stops_on(L, i);
    for (size_t k = 1; k < st.size(); ++k) {
      const double a = st[k - 1], b = st[k];
      if (b - a < 800) continue;
      const double s = std::round(a + (b - a) * r.range(0.35, 0.65));
      const double u = r.uni();
      TnBox t;
      const Vec3 c = line_pt(l, s);
      if (u < qd) {
        t.role = kTnDuct;
        t.c = c;
        t.size = l.ax == 0 ? Vec3{150, l.w + 300, kH + 300} : Vec3{l.w + 300, 150, kH + 300};
      } else if (u < qd + qs) {
        t.role = kTnSide;
        const double sg = r.chance(0.5) ? 1 : -1;
        const double lat = 0.5 * l.w + 120 + 0.2 * l.w;
        const double off = sg * 0.5 * (0.5 * l.w + 120 - 0.2 * l.w);
        t.c = l.ax == 0 ? Vec3{c.x, c.y + off, c.z} : Vec3{c.x + off, c.y, c.z};
        t.size = l.ax == 0 ? Vec3{220, lat, kH + 120} : Vec3{lat, 220, kH + 120};
      } else {
        continue;
      }
      if (free_of(t)) out->push_back(t);
    }
  }
}

// Cabinets on the lowest level, each under a tray's centreline, away from crossings and ends.
void place_ports(Rng& r, const std::vector<Line>& L, std::vector<TnBox>* boxes, int want,
                 std::vector<TnPort>* ports) {
  double zlo = 1e18;
  for (auto& l : L)
    if (l.ax != 2) zlo = std::min(zlo, l.f2);
  std::vector<size_t> cand;
  std::vector<double> cum;
  double tot = 0;
  for (size_t i = 0; i < L.size(); ++i) {
    if (L[i].ax == 2 || std::abs(L[i].f2 - zlo) > 1e-6 || L[i].s1 - L[i].s0 < 900) continue;
    cand.push_back(i);
    tot += L[i].s1 - L[i].s0;
    cum.push_back(tot);
  }
  if (cand.empty()) return;
  for (int att = 0; att < 400 && static_cast<int>(ports->size()) < want; ++att) {
    const double u = r.uni() * tot;
    const size_t ci = static_cast<size_t>(std::lower_bound(cum.begin(), cum.end(), u) - cum.begin());
    const size_t li = cand[std::min(ci, cand.size() - 1)];
    const Line& l = L[li];
    const double s = r.mm(l.s0 + 350, l.s1 - 350);
    const double h = r.mm(300, 460);
    bool ok = true;
    for (double c : stops_on(L, li))
      if (c > l.s0 + 1e-6 && c < l.s1 - 1e-6 && std::abs(c - s) < 280) ok = false;
    if (!ok) continue;
    const Vec3 q = line_pt(l, s), p{q.x, q.y, q.z - h};
    TnBox cab;
    cab.role = kTnCabinet;
    cab.c = {p.x, p.y, p.z - kStand - 160};
    cab.size = {360, 360, 320};
    const Aabb ca = aabb_of(cab);
    Aabb leg;
    leg.expand(Vec3{p.x - 30, p.y - 30, p.z});
    leg.expand(Vec3{q.x + 30, q.y + 30, q.z});
    for (size_t k = 0; k < boxes->size() && ok; ++k) {
      const TnBox& b = (*boxes)[k];
      const Aabb ba = aabb_of(b);
      if (overlap(ca, ba, 60)) ok = false;
      if (b.role != kTnTray && overlap(leg, ba, 0)) ok = false;
    }
    for (auto& pp : *ports)
      if (std::hypot(pp.p.x - p.x, pp.p.y - p.y) < 500) ok = false;
    if (!ok) continue;
    boxes->push_back(cab);
    ports->push_back({p, {0, 0, 1}, static_cast<int>(li)});
  }
}

struct FamParam {
  double qp, qs, qd;
};
const FamParam kFam[kTnFamilies] = {
    {0.45, 0.15, 0.12},  // 1 ladder
    {0.45, 0.15, 0.10},  // 2 spine
    {0.00, 0.18, 0.12},  // 3 levels (no same-level crossings)
    {0.35, 0.10, 0.08},  // 4 bulkheads
    {0.45, 0.15, 0.10},  // 5 rings
    {0.45, 0.15, 0.10},  // 6 irregular
};

}  // namespace

bool tn_layout(int family, uint64_t seed, int n_tray, TnLayout* out, std::string* err) {
  if (family < 1 || family > kTnFamilies) {
    if (err) *err = "family 1..6";
    return false;
  }
  if (n_tray < 9 || n_tray > 40) {
    if (err) *err = "n_tray 9..40";
    return false;
  }
  for (int attempt = 0; attempt < 8; ++attempt) {
    Rng r(mix64(static_cast<uint64_t>(family) * 0x100000001B3ULL ^ mix64(seed) ^
                (static_cast<uint64_t>(n_tray) << 40) ^ (static_cast<uint64_t>(attempt) << 56)));
    std::vector<Line> L;
    switch (family) {
      case 1: fam_ladder(r, n_tray, &L); break;
      case 2: fam_spine(r, n_tray, &L); break;
      case 3: fam_levels(r, n_tray, &L); break;
      case 4: fam_ladder(r, n_tray, &L); break;
      case 5: fam_rings(r, n_tray, &L); break;
      default: fam_irregular(r, n_tray, &L); break;
    }
    TnLayout lay;
    lay.family = family;
    lay.seed = seed;
    for (auto& l : L) lay.boxes.push_back(line_box(l));
    lay.n_tray = static_cast<int>(L.size());
    std::vector<TnBox> rest;
    if (family == 4) place_walls(r, L, n_tray >= 16 ? 2 : 1, &rest);
    const FamParam& fp = kFam[family - 1];
    place_traps(r, L, fp.qp, fp.qs, fp.qd, &rest);
    lay.boxes.insert(lay.boxes.end(), rest.begin(), rest.end());
    place_ports(r, L, &lay.boxes, 14, &lay.ports);
    if (lay.ports.size() >= 8) {
      *out = std::move(lay);
      return true;
    }
  }
  if (err) *err = "no attempt placed 8 ports";
  return false;
}

uint64_t tn_layout_fp(const TnLayout& L) {
  Fnv f;
  f.u64(static_cast<uint64_t>(L.family));
  f.u64(L.seed);
  f.u64(static_cast<uint64_t>(L.n_tray));
  for (auto& b : L.boxes) {
    f.u64(static_cast<uint64_t>(b.role));
    f.v(b.c);
    f.v(b.size);
  }
  for (auto& p : L.ports) {
    f.v(p.p);
    f.v(p.axis);
    f.u64(static_cast<uint64_t>(p.tray));
  }
  return f.h;
}

namespace {

void seg_closest(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2, Vec3* c1, Vec3* c2) {
  const Vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
  const double a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r);
  double s = 0, t = 0;
  if (a <= 1e-12 && e <= 1e-12) {
  } else if (a <= 1e-12) {
    t = clampd(f / e, 0, 1);
  } else {
    const double c = d1.dot(r);
    if (e <= 1e-12) {
      s = clampd(-c / a, 0, 1);
    } else {
      const double b = d1.dot(d2), den = a * e - b * b;
      s = den > 1e-12 ? clampd((b * f - c * e) / den, 0, 1) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clampd(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clampd((b - c) / a, 0, 1);
      }
    }
  }
  *c1 = p1 + d1 * s;
  *c2 = p2 + d2 * t;
}

bool seg_in_box(Vec3 p0, Vec3 p1, const Aabb& b, double* t0, double* t1) {
  double lo = 0, hi = 1;
  const double P[3] = {p0.x, p0.y, p0.z}, D[3] = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
  const double MN[3] = {b.mn.x, b.mn.y, b.mn.z}, MX[3] = {b.mx.x, b.mx.y, b.mx.z};
  for (int k = 0; k < 3; ++k) {
    if (std::abs(D[k]) < 1e-12) {
      if (P[k] < MN[k] || P[k] > MX[k]) return false;
      continue;
    }
    double ta = (MN[k] - P[k]) / D[k], tb = (MX[k] - P[k]) / D[k];
    if (ta > tb) std::swap(ta, tb);
    lo = std::max(lo, ta);
    hi = std::min(hi, tb);
    if (lo > hi) return false;
  }
  *t0 = lo;
  *t1 = hi;
  return true;
}

// Length of p→q outside both boxes.
double outside_len(Vec3 p, Vec3 q, const Aabb& a, const Aabb& b) {
  const double L = (q - p).length();
  if (L < 1e-12) return 0;
  double a0 = 0, a1 = 0, b0 = 0, b1 = 0;
  const bool ia = seg_in_box(p, q, a, &a0, &a1), ib = seg_in_box(p, q, b, &b0, &b1);
  double in = 0;
  if (ia) in += a1 - a0;
  if (ib) in += b1 - b0;
  if (ia && ib) in -= std::max(0.0, std::min(a1, b1) - std::max(a0, b0));
  return L * std::max(0.0, 1.0 - in);
}

bool box_touch(const Aabb& a, const Aabb& b) { return overlap(a, b, 0.5); }

struct Portal {
  Vec3 p, q;
};

// Portals between centrelines a0→a1 and b0→b1. Parallel lines side by side get the S hop each
// way whose corners are the widest a pure r arc takes across their offset.
std::vector<Portal> portals(Vec3 a0, Vec3 a1, Vec3 b0, Vec3 b1, double R) {
  const Vec3 da = a1 - a0, db = b1 - b0;
  const double la = da.length(), lb = db.length();
  const Vec3 ua = la > 1e-9 ? da / la : Vec3{}, ub = lb > 1e-9 ? db / lb : Vec3{};
  if (la <= 1e-9 || lb <= 1e-9 || ua.cross(ub).length() > 1e-9) {
    Portal P;
    seg_closest(a0, a1, b0, b1, &P.p, &P.q);
    return {P};
  }
  const double tb0 = (b0 - a0).dot(ua), tb1 = (b1 - a0).dot(ua);
  const Vec3 w = (b0 - a0) - ua * tb0;
  const double D = w.length();
  const double blo = std::min(tb0, tb1), bhi = std::max(tb0, tb1);
  const double lo = std::max(0.0, blo), hi = std::min(la, bhi);
  auto on_b = [&](double t) { return a0 + ua * t + w; };
  if (D < 1e-6 || hi <= lo) {
    // Collinear, or parallel without overlap: the facing ends.
    Portal best;
    double bd = 1e300;
    for (Vec3 pa : {a0, a1})
      for (Vec3 pb : {b0, b1}) {
        const double dd = (pb - pa).length2();
        if (dd < bd - 1e-9) {
          bd = dd;
          best = {pa, pb};
        }
      }
    return {best};
  }
  const double alpha = D >= 2 * R ? 0.5 * kPi : 0.98 * std::acos(1.0 - D / (2 * R));
  const double delta = alpha >= 0.5 * kPi - 1e-12 ? 0.0 : D / std::tan(alpha);
  const double m = 0.5 * (lo + hi);
  if (delta < 1e-6) return {{a0 + ua * m, on_b(m)}};
  auto cl_a = [&](double t) { return clampd(t, 0, la); };
  auto cl_b = [&](double t) { return clampd(t, blo, bhi); };
  return {{a0 + ua * cl_a(m - 0.5 * delta), on_b(cl_b(m + 0.5 * delta))},
          {a0 + ua * cl_a(m + 0.5 * delta), on_b(cl_b(m - 0.5 * delta))}};
}

void finish_graph(TnGraph* g) {
  g->adj.assign(g->nodes.size(), {});
  for (size_t e = 0; e < g->edges.size(); ++e) {
    g->adj[static_cast<size_t>(g->edges[e].a)].push_back(static_cast<int>(e));
    g->adj[static_cast<size_t>(g->edges[e].b)].push_back(static_cast<int>(e));
  }
  Fnv f;
  f.u64(static_cast<uint64_t>(g->n_island));
  f.u64(static_cast<uint64_t>(g->nodes.size()));
  for (auto& n : g->nodes) {
    f.v(n.c0);
    f.v(n.c1);
  }
  for (auto& e : g->edges) {
    f.u64(static_cast<uint64_t>(e.a));
    f.u64(static_cast<uint64_t>(e.b));
    f.u64(static_cast<uint64_t>(e.kind));
    f.v(e.pa);
    f.v(e.pb);
  }
  g->fp = f.h;
}

}  // namespace

TnGraph tn_island_graph(const Document& d, const RulePack& pack, const Spec& spec) {
  TnGraph g;
  const auto isl = tray_islands(d, pack, spec);
  std::vector<int> order;
  for (size_t i = 0; i < isl.size(); ++i)
    if (isl[i].long_ax >= 0) order.push_back(static_cast<int>(i));
  auto key = [&](int i) {
    const TrayIsland& t = isl[static_cast<size_t>(i)];
    return std::array<double, 6>{t.c0.x, t.c0.y, t.c0.z, t.c1.x, t.c1.y, t.c1.z};
  };
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    const auto ka = key(a), kb = key(b);
    for (int k = 0; k < 6; ++k) {
      const double x = std::round(ka[static_cast<size_t>(k)] * 1000.0), y = std::round(kb[static_cast<size_t>(k)] * 1000.0);
      if (x != y) return x < y;
    }
    return a < b;
  });
  for (int i : order) {
    const TrayIsland& t = isl[static_cast<size_t>(i)];
    TnNode n;
    n.island = i;
    n.c0 = t.c0;
    n.c1 = t.c1;
    n.box = t.box;
    g.nodes.push_back(n);
  }
  g.n_island = static_cast<int>(g.nodes.size());
  const double span = pack.clip_span(SolverKind::cable);
  const double R = spec.r_min_mm;
  for (int i = 0; i < g.n_island; ++i)
    for (int j = i + 1; j < g.n_island; ++j) {
      const TnNode &A = g.nodes[static_cast<size_t>(i)], &B = g.nodes[static_cast<size_t>(j)];
      const bool touch = box_touch(A.box, B.box);
      for (auto& P : portals(A.c0, A.c1, B.c0, B.c1, R)) {
        TnEdge e;
        e.a = i;
        e.b = j;
        e.pa = P.p;
        e.pb = P.q;
        e.u_est = outside_len(P.p, P.q, A.box, B.box);
        e.kind = touch ? kTnContact : kTnHop;
        if (!touch && (e.u_est > span || (P.q - P.p).length() > span + 2 * R)) continue;
        g.edges.push_back(e);
      }
    }
  finish_graph(&g);
  return g;
}

std::vector<int> tn_port_islands(const TnGraph& g, const RulePack& pack, const Spec& spec, Vec3 p,
                                 Vec3 axis, std::vector<Vec3>* e) {
  std::vector<int> out;
  if (e) e->clear();
  const Vec3 a = axis.normalized();
  const double t0 = 2.0 * spec.od_mm;
  const double t1 = pack.clip_end_mm + pack.clip_span(SolverKind::cable) + spec.r_min_mm;
  for (int i = 0; i < g.n_island; ++i) {
    const TnNode& n = g.nodes[static_cast<size_t>(i)];
    const Vec3 dn = n.c1 - n.c0;
    if (dn.length() > 1e-9 && a.cross(dn.normalized()).length() < 1e-9) continue;
    Vec3 cr, cn;
    seg_closest(p + a * t0, p + a * t1, n.c0, n.c1, &cr, &cn);
    if ((cr - cn).length() > 1.0) continue;
    out.push_back(i);
    if (e) e->push_back(cn);
  }
  return out;
}

TnGraph tn_with_ports(const TnGraph& g0, const RulePack& pack, const Spec& spec, Vec3 pA, Vec3 axA,
                      Vec3 pB, Vec3 axB) {
  TnGraph g = g0;
  g.nodes.resize(static_cast<size_t>(g.n_island));
  g.edges.erase(std::remove_if(g.edges.begin(), g.edges.end(),
                               [&](const TnEdge& e) { return e.b >= g.n_island; }),
                g.edges.end());
  const double stub = 2.0 * spec.od_mm;
  for (int side = 0; side < 2; ++side) {
    const Vec3 p = side == 0 ? pA : pB, ax = (side == 0 ? axA : axB).normalized();
    TnNode n;
    n.c0 = p;
    n.c1 = p + ax * stub;
    n.box.expand(p);
    g.nodes.push_back(n);
    const int id = g.n_island + side;
    std::vector<Vec3> e;
    const auto isl = tn_port_islands(g0, pack, spec, p, ax, &e);
    for (size_t k = 0; k < isl.size(); ++k) {
      TnEdge ed;
      ed.a = isl[k];
      ed.b = id;
      ed.kind = kTnPortEdge;
      ed.pa = ed.pb = e[k];
      ed.u_est = outside_len(n.c1, e[k], g0.nodes[static_cast<size_t>(isl[k])].box, n.box);
      g.edges.push_back(ed);
    }
  }
  finish_graph(&g);
  return g;
}

int tn_island_hops(const TnGraph& g, const std::vector<int>& from, const std::vector<int>& to) {
  std::vector<int> dist(static_cast<size_t>(g.n_island), -1);
  std::deque<int> q;
  for (int i : from)
    if (i >= 0 && i < g.n_island && dist[static_cast<size_t>(i)] < 0) {
      dist[static_cast<size_t>(i)] = 0;
      q.push_back(i);
    }
  while (!q.empty()) {
    const int u = q.front();
    q.pop_front();
    for (int ei : g.adj[static_cast<size_t>(u)]) {
      const TnEdge& E = g.edges[static_cast<size_t>(ei)];
      if (E.kind == kTnPortEdge) continue;
      const int v = E.a == u ? E.b : E.a;
      if (v >= g.n_island || dist[static_cast<size_t>(v)] >= 0) continue;
      dist[static_cast<size_t>(v)] = dist[static_cast<size_t>(u)] + 1;
      q.push_back(v);
    }
  }
  int best = 0;
  for (int j : to)
    if (j >= 0 && j < g.n_island && dist[static_cast<size_t>(j)] >= 0 &&
        (best == 0 || dist[static_cast<size_t>(j)] + 1 < best))
      best = dist[static_cast<size_t>(j)] + 1;
  return best;
}

namespace {

struct PolyOut {
  bool ok = true;
  double len = 0;
  int corners = 0;
};

// The waypoints as fit_line_arc takes them: duplicates (1e-12) and joints under 0.02 rad go,
// every corner needs its pure r_min arc room T = R·tan(α/2), and both end edges keep `keep`
// straight (finish's R3 refit, C-STRAIGHT). complete=false: the last point is not an end yet, so
// its corner is unknown (T = 0) and its edge keeps nothing at that end. open_tail (with complete=false)
// skips that last edge's room check altogether: the next edge can run on straight through the point,
// and then the joint is dropped and the edge grows.
PolyOut eval_poly(const std::vector<Vec3>& raw, double R, double keep, bool complete,
                  std::vector<Vec3>* simp_out = nullptr, bool open_tail = false) {
  PolyOut o;
  std::vector<Vec3> pts;
  for (auto& p : raw)
    if (pts.empty() || (p - pts.back()).length2() > 1e-12) pts.push_back(p);
  if (pts.size() < 2) {
    o.ok = false;
    return o;
  }
  std::vector<Vec3> simp{pts.front()};
  for (size_t i = 1; i + 1 < pts.size(); ++i) {
    const Vec3 u = pts[i] - simp.back(), v = pts[i + 1] - pts[i];
    if (u.length2() < 1e-16 || v.length2() < 1e-16) continue;
    if (std::acos(clampd(u.normalized().dot(v.normalized()), -1, 1)) < 0.02) continue;
    simp.push_back(pts[i]);
  }
  simp.push_back(pts.back());
  const size_t n = simp.size();
  std::vector<double> T(n, 0);
  for (size_t i = 1; i + 1 < n; ++i) {
    const Vec3 u = (simp[i] - simp[i - 1]).normalized(), v = (simp[i + 1] - simp[i]).normalized();
    const double ang = std::acos(clampd(u.dot(v), -1, 1));
    T[i] = ang >= kPi - 1e-9 ? 1e300 : R * std::tan(0.5 * ang);
  }
  for (size_t e = 0; e + 1 < n; ++e) {
    const double L = (simp[e + 1] - simp[e]).length();
    o.len += L;
    if (open_tail && !complete && e + 2 == n) continue;
    double room = 0.999 * L;
    if (e == 0 || (complete && e + 2 == n)) room = std::min(room, L - keep);
    if (T[e] + T[e + 1] > room) o.ok = false;
  }
  o.corners = static_cast<int>(n) - 2;
  if (simp_out) *simp_out = std::move(simp);
  return o;
}

// The points one edge adds to the waypoint polyline. Port A appends only the island portal (the stub
// end is already the previous point). Port B appends the island portal, then its stub end and point.
void append_contrib(const TnGraph& g, int nA, int nB, Vec3 sB, Vec3 pB, int u, int ei, int v,
                    std::vector<Vec3>* raw) {
  const TnEdge& E = g.edges[static_cast<size_t>(ei)];
  const Vec3 pu = E.a == u ? E.pa : E.pb, pv = E.a == v ? E.pa : E.pb;
  if (u == nA) {
    raw->push_back(pv);
    return;
  }
  raw->push_back(pu);
  if (v == nB) {
    raw->push_back(sB);
    raw->push_back(pB);
    return;
  }
  raw->push_back(pv);
}

}  // namespace

std::vector<TnSeq> tn_kshortest(const TnGraph& g, const RulePack& pack, const Spec& spec, int k,
                                int pop_cap, TnKStat* st, bool open_tail) {
  TnKStat local;
  TnKStat& S = st ? *st : local;
  S = TnKStat{};
  std::vector<TnSeq> out;
  const int nA = g.n_island, nB = g.n_island + 1;
  if (static_cast<int>(g.nodes.size()) != nB + 1 || k <= 0) return out;
  const double R = spec.r_min_mm, keep = 2.0 * spec.od_mm - 0.5 * pack.eps_mm;
  const double extra = pack.cable_bend_extra;
  const Vec3 pA = g.nodes[static_cast<size_t>(nA)].c0, sA = g.nodes[static_cast<size_t>(nA)].c1;
  const Vec3 pB = g.nodes[static_cast<size_t>(nB)].c0, sB = g.nodes[static_cast<size_t>(nB)].c1;
  struct St {
    int parent, node, edge;
    double g, f;
  };
  std::vector<St> sts;
  auto chain_of = [&](int si) {
    std::vector<int> c;
    for (int x = si; x >= 0; x = sts[static_cast<size_t>(x)].parent) c.push_back(x);
    std::reverse(c.begin(), c.end());
    return c;
  };
  auto raw_of = [&](const std::vector<int>& chain) {
    std::vector<Vec3> raw{pA, sA};
    for (size_t c = 1; c < chain.size(); ++c) {
      const St& s = sts[static_cast<size_t>(chain[c])];
      append_contrib(g, nA, nB, sB, pB, sts[static_cast<size_t>(s.parent)].node, s.edge, s.node, &raw);
    }
    return raw;
  };
  struct QItem {
    double f;
    int id;
    bool operator<(const QItem& o) const { return f != o.f ? f > o.f : id > o.id; }
  };
  std::priority_queue<QItem> pq;
  sts.push_back({-1, nA, -1, (sA - pA).length(), (sA - pA).length() + (pB - sA).length()});
  pq.push({sts[0].f, 0});
  std::unordered_set<uint64_t> seen;
  while (!pq.empty() && static_cast<int>(out.size()) < k) {
    if (S.pops >= pop_cap) {
      S.cap = true;
      break;
    }
    const QItem it = pq.top();
    pq.pop();
    ++S.pops;
    const St cur = sts[static_cast<size_t>(it.id)];
    const auto chain = chain_of(it.id);
    auto raw = raw_of(chain);
    if (cur.node == nB) {
      std::vector<Vec3> simp;
      const PolyOut po = eval_poly(raw, R, keep, true, &simp);
      Fnv f;
      for (auto& p : simp) f.v(p);
      if (!seen.insert(f.h).second) {
        ++S.dup;
        continue;
      }
      TnSeq q;
      for (int x : chain) {
        q.nodes.push_back(sts[static_cast<size_t>(x)].node);
        if (sts[static_cast<size_t>(x)].edge >= 0) q.edges.push_back(sts[static_cast<size_t>(x)].edge);
      }
      for (auto& p : raw)
        if (q.pts.empty() || (p - q.pts.back()).length2() > 1e-12) q.pts.push_back(p);
      q.cost = po.len + extra * po.corners;
      q.len = po.len;
      q.corners = po.corners;
      out.push_back(std::move(q));
      continue;
    }
    std::vector<char> on_path(g.nodes.size(), 0);
    for (int x : chain) on_path[static_cast<size_t>(sts[static_cast<size_t>(x)].node)] = 1;
    for (int ei : g.adj[static_cast<size_t>(cur.node)]) {
      const TnEdge& E = g.edges[static_cast<size_t>(ei)];
      const int v = E.a == cur.node ? E.b : E.a;
      if (on_path[static_cast<size_t>(v)] || v == nA) continue;
      if (cur.node == nA && E.kind != kTnPortEdge) continue;
      auto child = raw;
      append_contrib(g, nA, nB, sB, pB, cur.node, ei, v, &child);
      const bool done = v == nB;
      const PolyOut po = eval_poly(child, R, keep, done, nullptr, open_tail);
      if (!po.ok) {
        ++S.cut_fit;
        continue;
      }
      const double gv = po.len + extra * po.corners;
      const double f = gv + (done ? 0.0 : (child.back() - pB).length());
      sts.push_back({it.id, v, ei, gv, f});
      pq.push({f, static_cast<int>(sts.size()) - 1});
      ++S.pushed;
    }
  }
  return out;
}

TnSeqOf tn_seq_of(const TnGraph& g, const RulePack& pack, const Spec& spec, const std::vector<int>& edges) {
  TnSeqOf o;
  const int nA = g.n_island, nB = g.n_island + 1;
  const int nN = static_cast<int>(g.nodes.size());
  const int nE = static_cast<int>(g.edges.size());
  auto path = [&] { o.ok = false; o.why = "PATH"; };
  if (nN != nB + 1 || edges.empty()) {
    path();
    return o;
  }
  std::vector<char> seen(static_cast<size_t>(nN), 0);
  std::vector<int> nodes;
  int u = nA;
  seen[static_cast<size_t>(u)] = 1;
  nodes.push_back(u);
  for (int ei : edges) {
    if (ei < 0 || ei >= nE) {
      path();
      return o;
    }
    const TnEdge& E = g.edges[static_cast<size_t>(ei)];
    if (E.a != u && E.b != u) {
      path();
      return o;
    }
    const int v = E.a == u ? E.b : E.a;
    if (v < 0 || v >= nN || seen[static_cast<size_t>(v)]) {
      path();
      return o;
    }
    seen[static_cast<size_t>(v)] = 1;
    nodes.push_back(v);
    u = v;
  }
  if (u != nB) {
    path();
    return o;
  }
  const double R = spec.r_min_mm, keep = 2.0 * spec.od_mm - 0.5 * pack.eps_mm;
  const Vec3 pA = g.nodes[static_cast<size_t>(nA)].c0, sA = g.nodes[static_cast<size_t>(nA)].c1;
  const Vec3 pB = g.nodes[static_cast<size_t>(nB)].c0, sB = g.nodes[static_cast<size_t>(nB)].c1;
  std::vector<Vec3> raw{pA, sA};
  u = nA;
  for (int ei : edges) {
    const TnEdge& E = g.edges[static_cast<size_t>(ei)];
    const int v = E.a == u ? E.b : E.a;
    append_contrib(g, nA, nB, sB, pB, u, ei, v, &raw);
    u = v;
  }
  const PolyOut po = eval_poly(raw, R, keep, true);
  if (!po.ok) {
    o.why = "ROOM";
    return o;
  }
  o.ok = true;
  o.seq.nodes = std::move(nodes);
  o.seq.edges = edges;
  for (auto& p : raw)
    if (o.seq.pts.empty() || (p - o.seq.pts.back()).length2() > 1e-12) o.seq.pts.push_back(p);
  o.seq.len = po.len;
  o.seq.corners = po.corners;
  o.seq.cost = po.len + pack.cable_bend_extra * po.corners;
  return o;
}

namespace {

// The S-bend that moves a cable o off port p's axis an: fillets at k1 and k2, each r_min × 1.01 like
// exit_chain's knees so the fit's r_min fillets sit inside the legs (0.999 of each). false when o is 0
// or wider than two quarter turns.
bool lane_sbend(Vec3 p, Vec3 an, Vec3 o, const Spec& spec, const RulePack& pack, Vec3* k1, Vec3* k2) {
  const double d = o.length();
  const double R = spec.r_min_mm * 1.01;
  const double c = 1.0 - d / (2.0 * R);
  if (!(R > 0) || c <= 0 || d < 1e-9) return false;
  const double th = std::acos(c);
  const double T = R * std::tan(0.5 * th);
  const Vec3 on = o * (1.0 / d);
  *k1 = p + an * (2.0 * spec.od_mm + pack.eps_mm + T);
  *k2 = *k1 + (an * c + on * std::sin(th)) * (2.0 * T);
  return true;
}

// Axis run the S-bend needs before the corner that follows it: 2·OD, both fillets, the straight between
// them, and a 90° corner's fillet.
bool lane_sbend_fits(Vec3 p, Vec3 an, Vec3 o, Vec3 corner, const Spec& spec, const RulePack& pack) {
  const double R = spec.r_min_mm * 1.01;
  const double c = 1.0 - o.length() / (2.0 * R);
  if (!(R > 0) || c <= 0) return false;
  const double T = R * std::tan(0.5 * std::acos(c));
  return (corner - p).dot(an) >= 2.0 * spec.od_mm + pack.eps_mm + 2.0 * T + 2.0 * T * c + R * 1.05 + 5.0;
}

}  // namespace

std::vector<Vec3> tn_lane_pts(const std::vector<Vec3>& in, double shift_mm, const Spec& spec,
                              const RulePack& pack, double rise_mm) {
  if (in.size() < 5 || (shift_mm == 0 && rise_mm == 0)) return in;
  std::vector<Vec3> pts{in[0], in[1]};
  for (size_t k = 2; k + 2 < in.size(); ++k) {
    const Vec3 u = in[k] - pts.back(), v = in[k + 1] - in[k];
    if (u.length2() < 1e-12 || v.length2() < 1e-12) continue;
    if (std::acos(std::max(-1.0, std::min(1.0, u.normalized().dot(v.normalized())))) < 0.01) continue;
    pts.push_back(in[k]);
  }
  pts.push_back(in[in.size() - 2]);
  pts.push_back(in.back());
  const size_t n = pts.size();
  if (n < 5) return in;
  auto dir = [&](size_t k) {
    const Vec3 d = pts[k + 1] - pts[k];
    const double L = d.length();
    return L > 1e-9 ? d * (1.0 / L) : Vec3{0, 0, 0};
  };
  // The horizontal normal to the right of travel; a near-vertical leg has none.
  auto right = [&](Vec3 d, Vec3* out) {
    const Vec3 v{d.y, -d.x, 0};
    const double L = v.length();
    if (L < 0.3) return false;
    *out = v * (1.0 / L);
    return true;
  };
  std::vector<Vec3> sh(n, Vec3{0, 0, 0});
  std::vector<char> set(n, 0);
  set[0] = set[1] = set[n - 2] = set[n - 1] = 1;
  for (size_t k = 2; k + 2 < n; ++k) {
    Vec3 n1, n2;
    const bool a = right(dir(k - 1), &n1), b = right(dir(k), &n2);
    if (a && b) {
      const double c = n1.x * n2.x + n1.y * n2.y;
      sh[k] = (1.0 + c > 0.3 ? (n1 + n2) * (1.0 / (1.0 + c)) : n1) * shift_mm;
      set[k] = 1;
    } else if (a || b) {
      sh[k] = (a ? n1 : n2) * shift_mm;
      set[k] = 1;
    }
  }
  for (size_t k = 2; k + 2 < n; ++k) {
    if (set[k]) continue;
    size_t i = k, j = k;
    while (!set[i]) --i;
    while (!set[j]) ++j;
    double whole = 0, before = 0;
    for (size_t m = i; m < j; ++m) {
      const double L = (pts[m + 1] - pts[m]).length();
      if (m < k) before += L;
      whole += L;
    }
    const double t = whole > 1e-9 ? before / whole : 0.0;
    sh[k] = sh[i] * (1.0 - t) + sh[j] * t;
  }
  // N-1: a layer. Every waypoint the lane moves goes up by rise_mm too. Nothing is added when rise_mm is 0, so that
  // the lane is the lane above to the bit (-0 + 0 is +0).
  if (rise_mm != 0)
    for (size_t k = 2; k + 2 < n; ++k) sh[k] = sh[k] + Vec3{0, 0, rise_mm};
  auto lift = [&](Vec3 p, Vec3 z) { return rise_mm != 0 ? p + z : p; };
  auto across = [](Vec3 s, Vec3 an) { return s - an * s.dot(an); };
  const Vec3 anA = dir(0), anB = dir(n - 2) * -1.0;
  const Vec3 oA = across(sh[2], anA), oB = across(sh[n - 3], anB);
  // The part of the lift along a port's axis is no part of its S-bend: it moves that port's corner along the axis.
  const Vec3 zA = anA * (rise_mm * anA.z), zB = anB * (rise_mm * anB.z);
  Vec3 a1, a2, b1, b2;
  const bool kA = oA.length() > 1e-6 && lane_sbend_fits(pts[0], anA, oA, lift(pts[2], zA), spec, pack) &&
                  lane_sbend(pts[0], anA, oA, spec, pack, &a1, &a2);
  const bool kB = oB.length() > 1e-6 && lane_sbend_fits(pts[n - 1], anB, oB, lift(pts[n - 3], zB), spec, pack) &&
                  lane_sbend(pts[n - 1], anB, oB, spec, pack, &b1, &b2);
  std::vector<Vec3> out{pts[0]};
  if (kA) {
    out.push_back(a1);
    out.push_back(a2);
  } else {
    out.push_back(pts[1]);
  }
  for (size_t k = 2; k + 2 < n; ++k) {
    Vec3 s = sh[k];
    if (k == 2) s = lift(kA ? oA : Vec3{0, 0, 0}, zA);
    if (k + 3 == n) s = lift(kB ? oB : Vec3{0, 0, 0}, zB);
    out.push_back(pts[k] + s);
  }
  if (kB) {
    out.push_back(b2);
    out.push_back(b1);
  } else {
    out.push_back(pts[n - 2]);
  }
  out.push_back(pts[n - 1]);
  return out;
}

std::vector<std::pair<int, int>> tn_pick_pairs(const TnGraph& g,
                                               const std::vector<std::vector<int>>& attach,
                                               uint64_t seed, int want, int min_isl, int max_isl,
                                               const std::function<bool(int, int)>& ok) {
  Rng r(seed ^ 0x5bd1e995ULL);
  std::vector<int> order;
  for (size_t i = 0; i < attach.size(); ++i) order.push_back(static_cast<int>(i));
  for (size_t k = order.size(); k > 1; --k) std::swap(order[k - 1], order[static_cast<size_t>(r.irange(0, static_cast<int>(k) - 1))]);
  std::vector<char> used(attach.size(), 0);
  std::vector<std::pair<int, int>> out;
  // Farther pairs first: a pass at each distance from max_isl down to min_isl.
  for (int m = std::max(min_isl, max_isl); m >= min_isl; --m)
    for (size_t ii = 0; ii < order.size() && static_cast<int>(out.size()) < want; ++ii) {
      const int i = order[ii];
      if (used[static_cast<size_t>(i)] || attach[static_cast<size_t>(i)].empty()) continue;
      for (size_t jj = ii + 1; jj < order.size(); ++jj) {
        const int j = order[jj];
        if (used[static_cast<size_t>(j)] || attach[static_cast<size_t>(j)].empty()) continue;
        if (tn_island_hops(g, attach[static_cast<size_t>(i)], attach[static_cast<size_t>(j)]) < m) continue;
        if (ok && !ok(i, j)) continue;
        used[static_cast<size_t>(i)] = used[static_cast<size_t>(j)] = 1;
        out.push_back({i, j});
        break;
      }
    }
  return out;
}

}  // namespace obrussa
