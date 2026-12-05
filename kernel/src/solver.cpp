#include "obrussa/solver.h"
#include "obrussa/geom.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/occupancy.h"
#include "obrussa/ranker.h"
#include "obrussa/verifier.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <vector>

namespace obrussa {

namespace {
std::atomic<bool> g_cancel{false};
std::atomic<bool> g_has_cancel_file{false};
std::mutex g_cancel_file_mu;
std::string g_cancel_file;
thread_local bool g_solver_probe = false;
}  // namespace

void set_solver_probe(bool on) { g_solver_probe = on; }
bool solver_probe() { return g_solver_probe; }

void request_solver_cancel() { g_cancel.store(true, std::memory_order_release); }
void clear_solver_cancel() { g_cancel.store(false, std::memory_order_release); }
void set_solver_cancel_file(std::string path) {
  std::lock_guard<std::mutex> lock(g_cancel_file_mu);
  g_cancel_file = std::move(path);
  g_has_cancel_file.store(!g_cancel_file.empty(), std::memory_order_release);
}
bool solver_cancelled() {
  if (g_cancel.load(std::memory_order_acquire)) return true;
  if (!g_has_cancel_file.load(std::memory_order_acquire)) return false;
  std::string p;
  {
    std::lock_guard<std::mutex> lock(g_cancel_file_mu);
    p = g_cancel_file;
  }
  if (p.empty()) return false;
  return static_cast<bool>(std::ifstream(p));
}

Vec3 frame_u(Vec3 axis) {
  Vec3 a = axis.normalized();
  Vec3 tmp = std::abs(a.z) < 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
  Vec3 u = a.cross(tmp);
  if (u.length2() < 1e-18) u = {1, 0, 0};
  return u.normalized();
}

// seed rotates backup offsets only. Origin first so free start is seed-invariant.
std::vector<Vec3> port_resample_offsets(Vec3 axis, double step, uint64_t seed) {
  Vec3 u = frame_u(axis);
  Vec3 v = axis.normalized().cross(u).normalized();
  std::vector<Vec3> rest;
  for (int k = 1; k <= 4; ++k) {
    double s = step * k;
    rest.push_back(u * s);
    rest.push_back(u * -s);
    rest.push_back(v * s);
    rest.push_back(v * -s);
  }
  const size_t n = rest.size();
  const size_t rot = n ? static_cast<size_t>(seed % n) : 0;
  std::vector<Vec3> out;
  out.push_back({0, 0, 0});
  for (size_t i = 0; i < n; ++i) out.push_back(rest[(rot + i) % n]);
  return out;
}

namespace {
struct PreferAxis {
  const Instance* inst = nullptr;
  Vec3 size{};
  int long_ax = 0;
  double half = 0;
  double inset = 0;
};

bool prefer_axis_of(const Instance& inst, const SolidBody& body, PreferAxis* out) {
  const double L[3] = {body.box_size.x, body.box_size.y, body.box_size.z};
  int long_ax = 2;
  if (body.cyl_r <= 0) {
    long_ax = 0;
    if (L[1] > L[long_ax]) long_ax = 1;
    if (L[2] > L[long_ax]) long_ax = 2;
  }
  const double L_long = L[long_ax];
  const double L_mid = std::max(L[(long_ax + 1) % 3], L[(long_ax + 2) % 3]);
  if (L_long < 3.0 * L_mid) return false;
  const double half = L_long * 0.5;
  // Inset so brep_contains_point is not asked to vote on the end-cap.
  const double inset = std::min(20.0, L_long * 0.05);
  if (inset >= half) return false;
  out->inst = &inst;
  out->size = body.box_size;
  out->long_ax = long_ax;
  out->half = half;
  out->inset = inset;
  return true;
}

Vec3 prefer_slice_pt(const PreferAxis& ax, Vec3 p) {
  Vec3 q = ax.inst->xform.inverse_apply(p);
  double c[3] = {q.x, q.y, q.z};
  c[ax.long_ax] = clampd(c[ax.long_ax], -ax.half + ax.inset, ax.half - ax.inset);
  for (int i = 0; i < 3; ++i)
    if (i != ax.long_ax) c[i] = 0;
  return ax.inst->xform.apply(Vec3{c[0], c[1], c[2]});
}
}  // namespace

namespace {
// One solid's verdict on a point: -1 the solid does not decide (far, or near and clear), 1 a hit, 0 a miss that ends
// the loop (a near solid with no brep answers by its box alone).
int equip_verdict(const Document& d, const Instance& inst, const Aabb& box, Vec3 p, double rad, double eps) {
  const double aabb_far = segment_aabb_dist(p, p, box) - rad;
  if (aabb_far > eps) return -1;
  auto bit = d.brep.find(inst.body_id);
  const bool has_brep = bit != d.brep.end() && !bit->second.empty();
  if (!has_brep) return aabb_far < -eps ? 1 : 0;
  if (brep_contains_point(d, inst, p)) return 1;
  auto cap = capsule_brep_dist(d, inst, p, p, rad);
  if (cap.timed_out || !cap.ok || cap.surface_mm < -eps) return 1;
  return -1;
}
}  // namespace

bool equip_hits_point(const Document& d, Vec3 p, double rad, double eps) {
  for (auto& kv : d.instances) {
    if (is_prefer_corridor(d, kv.second)) continue;
    Aabb box = instance_aabb(d, kv.second);
    if (!box.valid()) continue;
    const int v = equip_verdict(d, kv.second, box, p, rad, eps);
    if (v >= 0) return v == 1;
  }
  return false;
}

namespace {
int build_equip_node(EquipIndex* ix, int lo, int hi) {
  const int id = static_cast<int>(ix->nodes.size());
  ix->nodes.emplace_back();
  Aabb box;
  Aabb centres;
  for (int i = lo; i < hi; ++i) {
    const Aabb& b = ix->items[static_cast<size_t>(ix->order[static_cast<size_t>(i)])].box;
    box.expand(b);
    centres.expand((b.mn + b.mx) * 0.5);
  }
  ix->nodes[static_cast<size_t>(id)].box = box;
  if (hi - lo <= 4) {
    ix->nodes[static_cast<size_t>(id)].lo = lo;
    ix->nodes[static_cast<size_t>(id)].hi = hi;
    return id;
  }
  const Vec3 ext = centres.size();
  const int ax = ext.x >= ext.y && ext.x >= ext.z ? 0 : (ext.y >= ext.z ? 1 : 2);
  auto key = [&](int item) {
    const Aabb& b = ix->items[static_cast<size_t>(item)].box;
    const Vec3 c = (b.mn + b.mx) * 0.5;
    return ax == 0 ? c.x : (ax == 1 ? c.y : c.z);
  };
  const int mid = (lo + hi) / 2;
  std::nth_element(ix->order.begin() + lo, ix->order.begin() + mid, ix->order.begin() + hi,
                   [&](int x, int y) { return key(x) != key(y) ? key(x) < key(y) : x < y; });
  const int l = build_equip_node(ix, lo, mid);
  const int r = build_equip_node(ix, mid, hi);
  ix->nodes[static_cast<size_t>(id)].left = l;
  ix->nodes[static_cast<size_t>(id)].right = r;
  return id;
}
}  // namespace

EquipIndex make_equip_index(const Document& d) {
  EquipIndex ix;
  for (auto& kv : d.instances) {
    if (is_prefer_corridor(d, kv.second)) continue;
    Aabb box = instance_aabb(d, kv.second);
    if (!box.valid()) continue;
    ix.items.push_back({&kv.second, box});
  }
  ix.order.resize(ix.items.size());
  for (size_t i = 0; i < ix.order.size(); ++i) ix.order[i] = static_cast<int>(i);
  if (!ix.items.empty()) build_equip_node(&ix, 0, static_cast<int>(ix.items.size()));
  return ix;
}

void EquipIndex::near(Vec3 p, double r, std::vector<int>* out) const {
  out->clear();
  if (nodes.empty()) return;
  // The bound is slack by a micrometre: a solid at exactly r is left to the caller's exact test.
  const double reach = r + 1e-6;
  std::vector<int> stack{0};
  while (!stack.empty()) {
    const Node& n = nodes[static_cast<size_t>(stack.back())];
    stack.pop_back();
    if (segment_aabb_dist(p, p, n.box) > reach) continue;
    if (n.left < 0) {
      for (int i = n.lo; i < n.hi; ++i) {
        const int item = order[static_cast<size_t>(i)];
        if (segment_aabb_dist(p, p, items[static_cast<size_t>(item)].box) <= reach) out->push_back(item);
      }
      continue;
    }
    stack.push_back(n.left);
    stack.push_back(n.right);
  }
  std::sort(out->begin(), out->end());
}

bool equip_hits_point(const Document& d, const EquipIndex& ix, Vec3 p, double rad, double eps) {
  thread_local std::vector<int> cand;
  ix.near(p, rad + eps, &cand);
  for (int i : cand) {
    const EquipIndex::Item& it = ix.items[static_cast<size_t>(i)];
    const int v = equip_verdict(d, *it.inst, it.box, p, rad, eps);
    if (v >= 0) return v == 1;
  }
  return false;
}

namespace {
bool slice_has_clear(const PreferAxis& ax, double t, const Document& d, const EquipIndex& ix, double rad, double eps) {
  const double L[3] = {ax.size.x, ax.size.y, ax.size.z};
  const int a1 = (ax.long_ax + 1) % 3, a2 = (ax.long_ax + 2) % 3;
  const double h1 = L[a1] * 0.5, h2 = L[a2] * 0.5;
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      double c[3];
      c[ax.long_ax] = t;
      c[a1] = -h1 + (2.0 * h1) * i / 4.0;
      c[a2] = -h2 + (2.0 * h2) * j / 4.0;
      if (!equip_hits_point(d, ix, ax.inst->xform.apply(Vec3{c[0], c[1], c[2]}), rad, eps)) return true;
    }
  }
  return false;
}

Aabb island_aabb_of(const PreferAxis& ax, double t0, double t1) {
  const double h[3] = {ax.size.x * 0.5, ax.size.y * 0.5, ax.size.z * 0.5};
  double lo[3] = {-h[0], -h[1], -h[2]};
  double hi[3] = {h[0], h[1], h[2]};
  lo[ax.long_ax] = t0;
  hi[ax.long_ax] = t1;
  Aabb box;
  for (int i = 0; i < 8; ++i) {
    Vec3 c{i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]};
    box.expand(ax.inst->xform.apply(c));
  }
  return box;
}

double refine_free_t(const PreferAxis& ax, double t_free, double t_block, const Document& d,
                     const EquipIndex& ix, double rad, double eps) {
  double lo = t_free, hi = t_block;
  for (int k = 0; k < 24; ++k) {
    const double mid = 0.5 * (lo + hi);
    if (slice_has_clear(ax, mid, d, ix, rad, eps)) lo = mid;
    else hi = mid;
  }
  return lo;
}

uint64_t island_doc_fp(const Document& d) {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  mix(d.journal_seq);
  mix(static_cast<uint64_t>(d.instances.size()));
  mix(static_cast<uint64_t>(d.bodies.size()));
  mix(static_cast<uint64_t>(d.corridors.size()));
  for (auto& kv : d.instances) {
    mix(static_cast<uint64_t>(std::hash<std::string>{}(kv.first)));
    const Vec3 t = kv.second.xform.t;
    mix(static_cast<uint64_t>(std::llround(t.x * 20.0)));
    mix(static_cast<uint64_t>(std::llround(t.y * 20.0)));
    mix(static_cast<uint64_t>(std::llround(t.z * 20.0)));
  }
  return h;
}

// The island of axis tray ax over [lo, hi] on its long axis, with its centreline.
TrayIsland axis_island(const PreferAxis& ax, double lo, double hi) {
  TrayIsland t;
  t.inst = ax.inst->id;
  t.long_ax = ax.long_ax;
  t.t0 = lo;
  t.t1 = hi;
  t.box = island_aabb_of(ax, lo, hi);
  const int a1 = (ax.long_ax + 1) % 3, a2 = (ax.long_ax + 2) % 3;
  auto unit = [&](int k) {
    Vec3 e{k == 0 ? 1.0 : 0.0, k == 1 ? 1.0 : 0.0, k == 2 ? 1.0 : 0.0};
    return ax.inst->xform.apply_vec(e).normalized();
  };
  t.o = ax.inst->xform.apply(Vec3{0, 0, 0});
  t.u = unit(ax.long_ax);
  t.v = unit(a1);
  t.w = unit(a2);
  const double L[3] = {ax.size.x, ax.size.y, ax.size.z};
  t.hv = L[a1] * 0.5;
  t.hw = L[a2] * 0.5;
  const double lim0 = -ax.half + ax.inset, lim1 = ax.half - ax.inset;
  const double c_lo = clampd(lo, lim0, lim1), c_hi = clampd(hi, lim0, lim1);
  auto at = [&](double s) {
    double c[3] = {0, 0, 0};
    c[ax.long_ax] = s;
    return ax.inst->xform.apply(Vec3{c[0], c[1], c[2]});
  };
  t.c0 = at(c_lo);
  t.c1 = at(std::max(c_lo, c_hi));
  return t;
}

std::vector<TrayIsland> tray_islands_compute(const Document& d, const RulePack& pack,
                                             const Spec& spec) {
  const double limit = spec.fill_max < 1.0 ? spec.fill_max : pack.tray_fill_max;
  const double need = cable_area(spec);
  const double eps = pack.eps_mm;
  const double rad = spec.od_mm * 0.5;
  std::vector<TrayIsland> out;
  const EquipIndex ix = make_equip_index(d);
  for (auto& kv : d.instances) {
    if (!is_prefer_corridor(d, kv.second)) continue;
    auto bit = d.bodies.find(kv.second.body_id);
    if (bit == d.bodies.end()) continue;
    const double A = tray_area(bit->second);
    if (A <= 0 || need / A > limit + eps) continue;
    Aabb box = instance_aabb(d, kv.second);
    if (!box.valid()) continue;
    PreferAxis ax;
    if (!prefer_axis_of(kv.second, bit->second, &ax)) {
      bool any = false;
      const double h[3] = {bit->second.box_size.x * 0.5, bit->second.box_size.y * 0.5,
                           bit->second.box_size.z * 0.5};
      for (int i = 0; i < 5 && !any; ++i)
        for (int j = 0; j < 5 && !any; ++j)
          for (int k = 0; k < 5 && !any; ++k) {
            Vec3 c{-h[0] + (2.0 * h[0]) * i / 4.0, -h[1] + (2.0 * h[1]) * j / 4.0,
                   -h[2] + (2.0 * h[2]) * k / 4.0};
            if (!equip_hits_point(d, ix, kv.second.xform.apply(c), rad, eps)) any = true;
          }
      if (any) {
        TrayIsland t;
        t.inst = kv.second.id;
        t.box = box;
        out.push_back(std::move(t));
      }
      continue;
    }
    const double t_lo = -ax.half + ax.inset;
    const double t_hi = ax.half - ax.inset;
    const double step = 10.0;
    std::vector<double> ts;
    std::vector<char> free;
    for (double t = t_lo; t <= t_hi + 1e-9; t += step) {
      ts.push_back(t);
      free.push_back(slice_has_clear(ax, t, d, ix, rad, eps) ? 1 : 0);
    }
    if (ts.empty() || t_hi - ts.back() > 1e-6) {
      ts.push_back(t_hi);
      free.push_back(slice_has_clear(ax, t_hi, d, ix, rad, eps) ? 1 : 0);
    }
    const int n = static_cast<int>(ts.size());
    int i = 0;
    while (i < n) {
      if (!free[static_cast<size_t>(i)]) {
        ++i;
        continue;
      }
      int j = i;
      while (j + 1 < n && free[static_cast<size_t>(j + 1)]) ++j;
      double lo = ts[static_cast<size_t>(i)];
      double hi = ts[static_cast<size_t>(j)];
      if (i == 0 && std::abs(ts[0] - t_lo) < 1e-9) lo = -ax.half;
      else if (i > 0)
        lo = refine_free_t(ax, ts[static_cast<size_t>(i)], ts[static_cast<size_t>(i - 1)], d, ix, rad,
                           eps);
      if (j + 1 == n && std::abs(ts.back() - t_hi) < 1e-9) hi = ax.half;
      else if (j + 1 < n)
        hi = refine_free_t(ax, ts[static_cast<size_t>(j)], ts[static_cast<size_t>(j + 1)], d, ix, rad,
                           eps);
      if (hi >= lo) out.push_back(axis_island(ax, lo, hi));
      i = j + 1;
    }
  }
  return out;
}

std::vector<Aabb> clip_support_islands_compute(const Document& d, const RulePack& pack,
                                               const Spec& spec) {
  std::vector<Aabb> out;
  for (auto& t : tray_islands_compute(d, pack, spec)) out.push_back(t.box);
  return out;
}

struct IslandMemo {
  const Document* d = nullptr;
  uint64_t fp = 0;
  std::unordered_map<std::string, std::vector<Aabb>> by_spec;
};
thread_local IslandMemo g_island_memo;
}  // namespace

// Ride the nearest prefer tray along its local centreline. One dip still
// leaves a C-CLIP span; riding the slice does not.
bool prefer_ride(const Document& d, Vec3 a, Vec3 b, Vec3* va, Vec3* vb, double margin_mm,
                 const Instance** tray_inst) {
  const Vec3 mid = (a + b) * 0.5;
  bool hit = false;
  double best = 0;
  Vec3 best_a, best_b;
  PreferAxis best_ax;
  for (auto& kv : d.instances) {
    if (!is_prefer_corridor(d, kv.second)) continue;
    auto bit = d.bodies.find(kv.second.body_id);
    if (bit == d.bodies.end()) continue;
    PreferAxis ax;
    if (!prefer_axis_of(kv.second, bit->second, &ax)) continue;
    const double dist = (prefer_slice_pt(ax, mid) - mid).length2();
    if (!hit || dist < best) {
      best = dist;
      best_a = prefer_slice_pt(ax, a);
      best_b = prefer_slice_pt(ax, b);
      best_ax = ax;
      hit = true;
    }
  }
  if (!hit) return false;
  if (margin_mm != 0 && best_ax.inst) {
    Vec3 al = best_ax.long_ax == 0 ? Vec3{1, 0, 0} : best_ax.long_ax == 1 ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
    Vec3 waxis = best_ax.inst->xform.apply_vec(al).normalized();
    if ((best_b - best_a).dot(waxis) < 0) waxis = waxis * -1;
    best_a = prefer_slice_pt(best_ax, best_a - waxis * margin_mm);
    best_b = prefer_slice_pt(best_ax, best_b + waxis * margin_mm);
  }
  if (tray_inst) *tray_inst = best_ax.inst;
  *va = best_a;
  *vb = best_b;
  return true;
}

std::vector<Aabb> clip_support_islands(const Document& d, const RulePack& pack, const Spec& spec) {
  const uint64_t fp = island_doc_fp(d);
  if (g_island_memo.d != &d || g_island_memo.fp != fp) {
    g_island_memo.d = &d;
    g_island_memo.fp = fp;
    g_island_memo.by_spec.clear();
  }
  auto it = g_island_memo.by_spec.find(spec.id);
  if (it != g_island_memo.by_spec.end()) return it->second;
  auto out = clip_support_islands_compute(d, pack, spec);
  g_island_memo.by_spec[spec.id] = out;
  return out;
}

std::vector<Aabb> clip_support_islands_uncached(const Document& d, const RulePack& pack,
                                                const Spec& spec) {
  return clip_support_islands_compute(d, pack, spec);
}

std::vector<TrayIsland> tray_islands(const Document& d, const RulePack& pack, const Spec& spec) {
  return tray_islands_compute(d, pack, spec);
}

namespace {

using Clock = std::chrono::steady_clock;

bool los(const Occupancy& g, Vec3 a, Vec3 b) {
  double L = (b - a).length();
  int n = std::max(2, static_cast<int>(L / std::max(g.cell * 0.5, 1.0)));
  for (int i = 0; i <= n; ++i) {
    double t = i / static_cast<double>(n);
    Vec3 p = a + (b - a) * t;
    int x, y, z;
    if (!g.world_to_cell(p, &x, &y, &z) || g.is_blocked(x, y, z)) return false;
  }
  return true;
}

int nearest_heading(Vec3 axis) {
  Vec3 u = axis.normalized();
  double v[6] = {u.x, -u.x, u.y, -u.y, u.z, -u.z};
  int b = 0;
  for (int i = 1; i < 6; ++i)
    if (v[i] > v[b]) b = i;
  return b;
}

Vec3 heading_vec(int h) {
  switch (h) {
    case 0: return {1, 0, 0};
    case 1: return {-1, 0, 0};
    case 2: return {0, 1, 0};
    case 3: return {0, -1, 0};
    case 4: return {0, 0, 1};
    default: return {0, 0, -1};
  }
}

// Fewest turns of an axis-parallel path that leaves along heading h0, covers d and arrives along
// heading h1. Each axis with |d| > tol is run once, toward d; a U-turn counts two. A ranker feature,
// not a route: the solver's ortho bridge may do better around obstacles or worse through them.
int ortho_turns(int h0, Vec3 d, int h1, double tol) {
  int legs[3], n = 0;
  const double v[3] = {d.x, d.y, d.z};
  for (int k = 0; k < 3; ++k)
    if (std::abs(v[k]) > tol) legs[n++] = 2 * k + (v[k] < 0 ? 1 : 0);
  auto turn = [](int a, int b) { return a == b ? 0 : a / 2 == b / 2 ? 2 : 1; };
  int best = std::numeric_limits<int>::max();
  do {
    int t = 0, cur = h0;
    for (int i = 0; i < n; ++i) {
      t += turn(cur, legs[i]);
      cur = legs[i];
    }
    best = std::min(best, t + turn(cur, h1));
  } while (std::next_permutation(legs, legs + n));
  return best;
}

// keep_stubs false (a via leg between two waypoints) drops R1: neither end is a port.
std::vector<Vec3> simplify(const Occupancy& g, std::vector<Vec3> pts, const RulePack& pack,
                           const Spec& spec, bool keep_stubs = true) {
  if (pts.size() < 3) return pts;
  const double lim = pack.clip_span(spec.solver) + pack.eps_mm;
  auto hits_cheap = [&](Vec3 a, Vec3 b) {
    double L = (b - a).length();
    int n = std::max(2, static_cast<int>(L / std::max(g.cell * 0.5, 1.0)));
    for (int i = 0; i <= n; ++i) {
      Vec3 p = a + (b - a) * (i / static_cast<double>(n));
      int x, y, z;
      if (g.world_to_cell(p, &x, &y, &z) && g.cost_at(x, y, z) < 1.0) return true;
    }
    return false;
  };
  // R1: a cable leaves its connector along the port axis (C-STRAIGHT). The jump out of
  // pts[0] and the jump into pts.back() may only skip points on the stub's own line.
  auto on_line = [](Vec3 p, Vec3 q, Vec3 x) {
    Vec3 u = q - p, v = x - p;
    const double lu = u.length(), lv = v.length();
    return lu > 1e-12 && lv > 1e-12 && u.dot(v) > 0 && u.cross(v).length() <= 1e-9 * lu * lv;
  };
  const size_t last = pts.size() - 1;
  std::vector<Vec3> out;
  out.push_back(pts.front());
  size_t i = 0;
  while (i + 1 < pts.size()) {
    size_t best = i + 1;
    for (size_t j = pts.size() - 1; j > i + 1; --j) {
      if (keep_stubs && i == 0 && !on_line(pts[0], pts[1], pts[j])) continue;
      if (keep_stubs && j == last && !on_line(pts[last], pts[last - 1], pts[i])) continue;
      if (!los(g, pts[i], pts[j])) continue;
      // NOTE: millicost on the chord, not BRep C-CLIP per jump (that was minutes)
      if ((pts[j] - pts[i]).length() > lim && !hits_cheap(pts[i], pts[j])) continue;
      best = j;
      break;
    }
    out.push_back(pts[best]);
    i = best;
  }
  return out;
}

std::vector<Segment> lines_of(const std::vector<Vec3>& pts) {
  std::vector<Segment> s;
  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    if ((pts[i + 1] - pts[i]).length2() < 1e-12) continue;
    Segment e;
    e.kind = SegmentKind::line;
    e.i = static_cast<int>(s.size());
    e.a = pts[i];
    e.b = pts[i + 1];
    s.push_back(e);
  }
  return s;
}

bool on_segment(Vec3 p, Vec3 a, Vec3 b, double tol) {
  Vec3 ab = b - a;
  double L2 = ab.length2();
  double t = L2 < 1e-18 ? 0.0 : clampd((p - a).dot(ab) / L2, 0, 1);
  return (a + ab * t - p).length2() <= tol * tol;
}

// A port sits on the surface of equipment by definition. The grid is inflated by od/2+ε, so the cell of a legal
// port is blocked too. Within the stub's reach only "cells whose centre can be passed and still pass C-CLASH" are
// freed: surface distance ≥ od/2. Freeing what is inside that (the solid + the od/2 band) lets the solver dig into
// the equipment and die at VERIFY. With no BRep or a failed distance the cell stays blocked (fail-closed).
void carve_port_bubble(Occupancy* g, const Document& d, Vec3 p, double r, double od_mm) {
  if (g->blocked.empty() || r <= 0 || od_mm <= 0) return;
  auto cell_of = [&](double v, double o) { return static_cast<int>(std::floor((v - o) / g->cell)); };
  const int x0 = cell_of(p.x - r, g->origin.x), x1 = cell_of(p.x + r, g->origin.x);
  const int y0 = cell_of(p.y - r, g->origin.y), y1 = cell_of(p.y + r, g->origin.y);
  const int z0 = cell_of(p.z - r, g->origin.z), z1 = cell_of(p.z + r, g->origin.z);
  const double r2 = r * r;
  const double keep = od_mm * 0.5;
  // S-1a: the solids a cell within r of p can come within keep of. A cell is no farther from a box than
  // p is, less r, so a solid farther than r + keep from p passes the test below for every cell. The
  // others stay in the document's order, so the loop evaluates what it always did, and a ship's few
  // thousand solids are measured once, not once per blocked cell.
  std::vector<std::pair<const Instance*, Aabb>> near;
  for (auto& kv : d.instances) {
    if (is_prefer_corridor(d, kv.second)) continue;
    const Aabb b = instance_aabb(d, kv.second);
    if (!b.valid() || segment_aabb_dist(p, p, b) >= r + keep + 1e-6) continue;
    near.emplace_back(&kv.second, b);
  }
  for (int z = std::max(0, z0); z <= std::min(g->nz - 1, z1); ++z)
    for (int y = std::max(0, y0); y <= std::min(g->ny - 1, y1); ++y)
      for (int x = std::max(0, x0); x <= std::min(g->nx - 1, x1); ++x) {
        const size_t k = static_cast<size_t>(g->idx(x, y, z));
        if (!g->blocked[k]) continue;
        const Vec3 c = g->cell_center(x, y, z);
        const double dx = c.x - p.x, dy = c.y - p.y, dz = c.z - p.z;
        if (dx * dx + dy * dy + dz * dz > r2) continue;
        bool keep_blocked = false;
        for (auto& nb : near) {
          const Instance& inst = *nb.first;
          if (segment_aabb_dist(c, c, nb.second) >= keep) continue;
          const auto bit = d.brep.find(inst.body_id);
          const bool has_brep = bit != d.brep.end() && !bit->second.empty();
          if (!has_brep) {
            keep_blocked = true;
            break;
          }
          // NOTE: extrema per blocked cell in Ls (~20 min bench vs ~16); AABB-exact
          // primitive skip if that gap matters.
          auto cap = capsule_brep_dist(d, inst, c, c, keep);
          if (!cap.ok || cap.surface_mm < 0) {
            keep_blocked = true;
            break;
          }
        }
        if (!keep_blocked) g->blocked[k] = 0;
      }
}

struct Node {
  float f, g;
  int s;
  bool operator<(const Node& o) const {
    if (f != o.f) return f > o.f;
    return s > o.s;
  }
};

std::vector<Vec3> astar(const Occupancy& g, Vec3 start, Vec3 goal, bool pipe, int h0, int /*hgoal*/,
                        bool waste, double timeout_s, double cable_extra, double pipe_extra,
                        std::string* code) {
  int sx, sy, sz, gx, gy, gz;
  if (!g.world_to_cell(start, &sx, &sy, &sz)) {
    *code = "START_BLOCKED";
    return {};
  }
  if (!g.world_to_cell(goal, &gx, &gy, &gz)) {
    *code = "GOAL_BLOCKED";
    return {};
  }
  auto unstick = [&](int* x, int* y, int* z) {
    if (!g.is_blocked(*x, *y, *z)) return true;
    for (int dz = -2; dz <= 2; ++dz)
      for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
          int nx = *x + dx, ny = *y + dy, nz = *z + dz;
          if (!g.is_blocked(nx, ny, nz)) {
            *x = nx;
            *y = ny;
            *z = nz;
            return true;
          }
        }
    return false;
  };
  if (!unstick(&sx, &sy, &sz)) {
    *code = "START_BLOCKED";
    return {};
  }
  if (!unstick(&gx, &gy, &gz)) {
    *code = "GOAL_BLOCKED";
    return {};
  }

  const long long ncell = static_cast<long long>(g.nx) * g.ny * g.nz;
  const int nh = pipe ? 6 : 1;
  if (ncell <= 0 || ncell * nh > 2000000000LL) {
    *code = "NO_PATH";
    return {};
  }
  const int nstate = static_cast<int>(ncell * nh);
  const int nxn = g.nx * g.ny;
  auto sid = [&](int x, int y, int z, int h) {
    int c = g.idx(x, y, z);
    return pipe ? c * 6 + h : c;
  };
  auto decode = [&](int s, int* x, int* y, int* z, int* h) {
    if (pipe) {
      *h = s % 6;
      s /= 6;
    } else {
      *h = 0;
    }
    *x = s % g.nx;
    *y = (s / g.nx) % g.ny;
    *z = s / nxn;
  };

  std::vector<float> bestg(static_cast<size_t>(nstate), -1.f);
  std::vector<int> parent(static_cast<size_t>(nstate), -1);
  std::priority_queue<Node> pq;
  const Vec3 gv = g.cell_center(gx, gy, gz);
  // millicost lives in g (cost_at). h=euclid; min_cost hscale blew 8s on prefer-corridor G2-size.
  auto push = [&](int x, int y, int z, int h, double cg, int par, bool hasp) {
    int s = sid(x, y, z, h < 0 ? 0 : h);
    if (s < 0 || s >= nstate) return;
    float fcg = static_cast<float>(cg);
    if (bestg[static_cast<size_t>(s)] >= 0 && fcg >= bestg[static_cast<size_t>(s)]) return;
    bestg[static_cast<size_t>(s)] = fcg;
    parent[static_cast<size_t>(s)] = hasp ? par : -1;
    Vec3 cc = g.cell_center(x, y, z);
    double hcost = pipe ? (std::abs(cc.x - gv.x) + std::abs(cc.y - gv.y) + std::abs(cc.z - gv.z))
                        : (cc - gv).length();
    pq.push(Node{static_cast<float>(cg + hcost), fcg, s});
  };
  int sh = pipe ? h0 : -1;
  push(sx, sy, sz, sh, 0, -1, false);
  auto t0 = Clock::now();
  int expansions = 0;
  int end_s = -1;
  while (!pq.empty()) {
    auto cur = pq.top();
    pq.pop();
    int cs = cur.s;
    if (cs < 0 || cs >= nstate) continue;
    if (bestg[static_cast<size_t>(cs)] >= 0 &&
        cur.g > bestg[static_cast<size_t>(cs)] + 1e-6f)
      continue;
    int cx, cy, cz, ch;
    decode(cs, &cx, &cy, &cz, &ch);
    if (cx == gx && cy == gy && cz == gz) {
      end_s = cs;
      break;
    }
    if (++expansions > occupancy_cell_cap()) {
      *code = "TIMEOUT";
      return {};
    }
    if ((expansions & 255) == 0) {
      if (std::chrono::duration<double>(Clock::now() - t0).count() > timeout_s) {
        *code = "TIMEOUT";
        return {};
      }
    }
    if ((expansions & 4095) == 0 && solver_cancelled()) {
      *code = "TIMEOUT";
      return {};
    }
    auto try_n = [&](int dx, int dy, int dz, int nhd, double extra) {
      int nx = cx + dx, ny = cy + dy, nz = cz + dz;
      if (g.is_blocked(nx, ny, nz)) return;
      if (waste && dz > 0) return;
      double step = g.cell * std::sqrt(static_cast<double>(dx * dx + dy * dy + dz * dz));
      push(nx, ny, nz, nhd, static_cast<double>(cur.g) + step * g.cost_at(nx, ny, nz) + extra, cs,
           true);
    };
    if (!pipe) {
      int pdx = 0, pdy = 0, pdz = 0;
      const bool have_in = parent[static_cast<size_t>(cs)] >= 0;
      if (have_in) {
        int px, py, pz, ph;
        decode(parent[static_cast<size_t>(cs)], &px, &py, &pz, &ph);
        pdx = cx - px;
        pdy = cy - py;
        pdz = cz - pz;
      }
      for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            double extra = 0;
            // NOTE: cable extra 15 if turn>45° (spec κ² ds); per-step any-turn overlapped G1 diversity.
            if (have_in) {
              double il = std::sqrt(double(pdx * pdx + pdy * pdy + pdz * pdz));
              double ol = std::sqrt(double(dx * dx + dy * dy + dz * dz));
              if (il > 0 && ol > 0 &&
                  (pdx * dx + pdy * dy + pdz * dz) < 0.707 * il * ol)
                extra = cable_extra;
            }
            try_n(dx, dy, dz, -1, extra);
          }
    } else {
      const int dir[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
      for (int nhd = 0; nhd < 6; ++nhd) {
        double extra = nhd == ch ? 0 : pipe_extra;
        try_n(dir[nhd][0], dir[nhd][1], dir[nhd][2], nhd, extra);
      }
    }
  }
  if (end_s < 0) {
    *code = "NO_PATH";
    return {};
  }
  std::vector<Vec3> rev;
  int guard = nstate + 1;
  for (int s = end_s; s >= 0 && guard-- > 0; s = parent[static_cast<size_t>(s)]) {
    int x, y, z, h;
    decode(s, &x, &y, &z, &h);
    rev.push_back(g.cell_center(x, y, z));
    if (parent[static_cast<size_t>(s)] < 0) break;
  }
  std::reverse(rev.begin(), rev.end());
  return rev;
}

std::vector<Vec3> grade_waste_pts(std::vector<Vec3> pts, double slope_min) {
  if (pts.size() < 2) return pts;
  const double need = slope_min > 0 ? slope_min : 0.02;
  const double max_s = std::tan(5.0 * kPi / 180.0);
  const double z0 = pts.front().z;
  const double z1 = pts.back().z;
  std::vector<double> h(pts.size(), 0);
  double S = 0;
  for (size_t i = 1; i < pts.size(); ++i) {
    h[i] = std::hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    S += h[i];
  }
  if (S < 1e-9) return pts;
  double rem = z0 - z1;
  // W: past what the horizontal legs can take at 5°, the drop stays in the input's vertical
  // legs (downhill, Δxy = 0) instead of landing in the last leg — the port B stub (C-STRAIGHT).
  // The horizontal legs then run at the minimum grade.
  double vdown = 0;
  for (size_t i = 1; i < pts.size(); ++i)
    if (h[i] < 1e-9 && pts[i].z < pts[i - 1].z) vdown += pts[i - 1].z - pts[i].z;
  if (rem > std::max(need, max_s) * S + 1e-9 && vdown > 1e-9) {
    const double vk = (rem - need * S) / vdown;
    std::vector<Vec3> out{pts.front()};
    Vec3 cur = pts.front();
    for (size_t i = 1; i < pts.size(); ++i) {
      double drop = h[i] >= 1e-9 ? need * h[i]
                    : pts[i].z < pts[i - 1].z ? vk * (pts[i - 1].z - pts[i].z)
                                              : 0;
      if (h[i] < 1e-9 && drop < 1e-9) continue;
      cur = {pts[i].x, pts[i].y, cur.z - drop};
      out.push_back(cur);
    }
    out.back() = pts.back();
    return out;
  }
  std::vector<Vec3> out;
  out.push_back(pts.front());
  Vec3 cur = pts.front();
  double xy_left = S;
  for (size_t i = 1; i < pts.size(); ++i) {
    double hh = h[i];
    xy_left -= hh;
    if (hh < 1e-9) continue;
    double min_d = need * hh;
    double max_d = max_s * hh;
    if (max_d < min_d) max_d = min_d;
    double min_after = need * xy_left;
    double extra = rem - min_d - min_after;
    if (extra < 0) extra = 0;
    double drop = min_d + std::min(extra, max_d - min_d);
    Vec3 nxt{pts[i].x, pts[i].y, cur.z - drop};
    out.push_back(nxt);
    rem -= drop;
    cur = nxt;
  }
  if (std::abs(cur.z - z1) > 1e-6) {
    if (out.size() >= 2) out.back().z = z1;
    else out.push_back({cur.x, cur.y, z1});
    cur.z = z1;
  }
  Vec3 goal = pts.back();
  if ((cur - goal).length2() > 1e-8) out.push_back(goal);
  else out.back() = goal;
  return out;
}

// kneeA and kneeB (port side first) stay as they are. The pull and the pipe bridge start at the last
// knee, so R1 keeps its leg to the exit as the stub. Without knees that is the port itself.
SolveResult finish(const Occupancy& g, const Document& d, const RulePack& pack, Vec3 pA, Vec3 pB,
                   Vec3 mid0, Vec3 mid1, const std::vector<Vec3>& mid, const Spec& spec,
                   SolverKind sk, bool pull, const std::vector<Vec3>& kneeA,
                   const std::vector<Vec3>& kneeB) {
  SolveResult r;
  r.solver = sk;
  auto ortho_bridge = [](Vec3 a, Vec3 b, bool z_first) {
    if (z_first && b.z > a.z) b.z = a.z;
    std::vector<Vec3> p{a};
    Vec3 c = a;
    auto step = [&](double* axis, double t) {
      if (std::abs(t) < 1e-9) return;
      *axis += t;
      p.push_back(c);
    };
    if (z_first) {
      step(&c.z, b.z - c.z);
      step(&c.x, b.x - c.x);
      step(&c.y, b.y - c.y);
    } else {
      step(&c.x, b.x - c.x);
      step(&c.y, b.y - c.y);
      step(&c.z, b.z - c.z);
    }
    if ((p.back() - b).length2() > 1e-12) p.push_back(b);
    return p;
  };
  std::vector<Vec3> raw;
  raw.push_back(kneeA.empty() ? pA : kneeA.back());
  raw.push_back(mid0);
  for (auto& p : mid) raw.push_back(p);
  raw.push_back(mid1);
  raw.push_back(kneeB.empty() ? pB : kneeB.back());
  std::vector<Vec3> pts;
  for (auto& p : raw) {
    if (pts.empty() || (p - pts.back()).length2() > 1e-8) pts.push_back(p);
  }
  if (pull) pts = simplify(g, pts, pack, spec);
  else if (sk == SolverKind::pipe) {
    bool waste = spec.sys == SystemKind::water_waste;
    // Keep port stubs (pA→s0 and s1→pB) as-is for C-STRAIGHT. Bridge only interior joints.
    std::vector<Vec3> bridged;
    for (size_t i = 0; i < pts.size(); ++i) {
      if (bridged.empty()) {
        bridged.push_back(pts[i]);
        continue;
      }
      bool stub = (i == 1) || (i + 1 == pts.size());
      if (stub) {
        bridged.push_back(pts[i]);
        continue;
      }
      auto extra = ortho_bridge(bridged.back(), pts[i], waste);
      for (size_t k = 1; k < extra.size(); ++k) bridged.push_back(extra[k]);
    }
    std::vector<Vec3> m;
    for (auto& p : bridged) {
      if (m.size() >= 2) {
        Vec3 u = m.back() - m[m.size() - 2];
        Vec3 v = p - m.back();
        if (u.cross(v).length2() < 1e-6) {
          m.back() = p;
          continue;
        }
      }
      if (m.empty() || (p - m.back()).length2() > 1e-8) m.push_back(p);
    }
    pts = std::move(m);
  }
  if (!kneeA.empty() || !kneeB.empty()) {
    std::vector<Vec3> full;
    if (!kneeA.empty()) {
      full.push_back(pA);
      full.insert(full.end(), kneeA.begin(), kneeA.end() - 1);
    }
    full.insert(full.end(), pts.begin(), pts.end());
    for (size_t k = kneeB.size(); k > 1; --k) full.push_back(kneeB[k - 2]);
    if (!kneeB.empty()) full.push_back(pB);
    pts = std::move(full);
  }
  if (spec.sys == SystemKind::water_waste) pts = grade_waste_pts(std::move(pts), spec.slope_min);
  if (sk == SolverKind::cable) {
    // R3: a corner whose tangent eats the port stub below 2×OD (C-STRAIGHT) is refit
    // with that much straight kept. A fit that already keeps it is left as it is.
    const double keep = 2.0 * spec.od_mm - 0.5 * pack.eps_mm;
    auto end_short = [&](const std::vector<Segment>& s) {
      auto shrt = [&](const Segment& e) {
        return e.kind != SegmentKind::line || (e.b - e.a).length() < keep;
      };
      return !s.empty() && (shrt(s.front()) || shrt(s.back()));
    };
    if (fit_line_arc(pts, spec.r_min_mm, &r.segs) && end_short(r.segs)) {
      std::vector<Segment> kept;
      if (fit_line_arc(pts, spec.r_min_mm, &kept, keep)) r.segs = std::move(kept);
    }
    if (r.segs.empty()) {
      r.ok = false;
      r.code = "FIT";
      r.detail = "cornu/arc fitting failed";
      r.fit_r = fit_r_max(pts);
      r.segs.clear();
      return r;
    }
  } else {
    r.segs = lines_of(pts);
  }
  r.ok = !r.segs.empty();
  if (!r.ok) r.code = "NO_PATH";
  return r;
}

void forbid_segs(Occupancy& g, const std::vector<Segment>& segs, double radius_mm) {
  if (segs.empty()) return;
  const int rad = radius_mm <= 0 ? 0 : static_cast<int>(std::ceil(radius_mm / g.cell - 1e-12));
  const Vec3 p0 = segs.front().a, p1 = segs.back().b;
  const double keep = 80;  // leave approach/exit so later candidates can still leave the ports
  for (size_t si = 0; si < segs.size(); ++si) {
    auto& s = segs[si];
    double L = (s.b - s.a).length();
    int n = std::max(2, static_cast<int>(L / std::max(g.cell * 0.5, 1.0)));
    for (int i = 0; i <= n; ++i) {
      double t = i / static_cast<double>(n);
      Vec3 p = s.a + (s.b - s.a) * t;
      if ((p - p0).length() < keep || (p - p1).length() < keep) continue;
      int x, y, z;
      if (!g.world_to_cell(p, &x, &y, &z)) continue;
      if (rad <= 0) {
        g.blocked[static_cast<size_t>(g.idx(x, y, z))] = 1;
        continue;
      }
      for (int dz = -rad; dz <= rad; ++dz)
        for (int dy = -rad; dy <= rad; ++dy)
          for (int dx = -rad; dx <= rad; ++dx) {
            int xx = x + dx, yy = y + dy, zz = z + dz;
            if (!g.in(xx, yy, zz)) continue;
            g.blocked[static_cast<size_t>(g.idx(xx, yy, zz))] = 1;
          }
    }
  }
}

void tag_pipe_elbows(SolveResult* fin, double r_min) {
  for (size_t i = 1; i < fin->segs.size(); ++i) {
    Vec3 u = (fin->segs[i - 1].b - fin->segs[i - 1].a).normalized();
    Vec3 v = (fin->segs[i].b - fin->segs[i].a).normalized();
    double c = clampd(u.dot(v), -1, 1);
    double deg = std::acos(c) * 180.0 / kPi;
    if (deg > 10) {
      fin->segs[i].kind = SegmentKind::elbow;
      fin->segs[i].elbow_deg = std::abs(deg - 45) < std::abs(deg - 90) ? 45 : 90;
      fin->segs[i].radius = r_min > 0 ? r_min : fin->segs[i].radius;
    }
  }
}

// An exit the verifier can accept: the run leaves its port along the axis for 2×OD past its first
// fillet (C-STRAIGHT), so an exit off the axis is reached through knees, never a leaning line.
struct ExitChain {
  Vec3 s;                   // where the search starts
  std::vector<Vec3> knees;  // between the port and s, port side first; none on the axis
};

// Knees are laid for r_min × 1.01: the fit keeps its r_min fillets in 0.999 of each leg.
constexpr double kKneeSlack = 0.01;

// The exit for resample offset o. On the axis it is the stub end, as before. A cable reaches o
// through an S-bend of two fillets after 2×OD of axis, then runs on along the axis for the second
// fillet and a 90° turn. A pipe jogs square after 2×OD and keeps the old exit point.
bool exit_chain(const RulePack& pack, const Spec& spec, bool pipe, Vec3 p, Vec3 ax, double Ls,
                Vec3 o, ExitChain* ex) {
  ex->knees.clear();
  ex->s = p + ax * Ls + o;
  const double d = o.length();
  if (d < 1e-9) return true;
  const Vec3 an = ax.normalized(), on = o / d;
  const double keep = 2.0 * spec.od_mm + pack.eps_mm;
  if (pipe) {
    if (Ls <= keep) return false;
    const Vec3 k = p + an * keep;
    ex->knees = {k, k + o};
    return true;
  }
  const double R = spec.r_min_mm * (1.0 + kKneeSlack);
  const double c = 1.0 - d / (2.0 * R);
  if (!(R > 0) || c <= 0) return false;  // wider than two quarter turns
  const double th = std::acos(c);
  const double T = R * std::tan(0.5 * th);
  const Vec3 k1 = p + an * (keep + T);
  const Vec3 k2 = k1 + (an * c + on * std::sin(th)) * (2.0 * T);  // lateral 2T·sin th = d
  ex->knees = {k1, k2};
  ex->s = k2 + an * (T + R);
  return true;
}

bool chain_los(const Occupancy& g, Vec3 p, const ExitChain& ex) {
  Vec3 a = p;
  for (auto& k : ex.knees) {
    if (!los(g, a, k)) return false;
    a = k;
  }
  return los(g, a, ex.s);
}

// One exit aim_exit found. gen = lean index × 2 + length index, the order aim_exit makes them in.
struct AimOpt {
  ExitChain ex;
  int gen = 0;
};

// How far aim_exit leans the leg after the knee back toward the port axis.
constexpr double kAimLeans[] = {0.0, 0.1, 0.2, 0.35, 0.5, 0.7};

double chain_length(Vec3 p, const ExitChain& ex) {
  double L = 0;
  for (auto& k : ex.knees) {
    L += (k - p).length();
    p = k;
  }
  return L + (ex.s - p).length();
}

// The direction the run leaves exit s along: off the last knee, or the port axis without knees.
Vec3 exit_dir(Vec3 p, Vec3 ax, const ExitChain& ex) {
  const Vec3 u = ex.s - (ex.knees.empty() ? p : ex.knees.back());
  return u.length2() > 1e-18 ? u.normalized() : ax.normalized();
}

// The knee is the stub end one r_min out: any turn toward the tray up to 90° fits its fillet with
// 2×OD kept before it. The leg after it holds that fillet and a 90° one where the search turns.
// all, when set, gets every distinct exit that passes; ex is still the one nearest the tray.
bool aim_exit(const Occupancy& g, const RulePack& pack, const Spec& spec, Vec3 p, Vec3 ax,
              Aabb box, ExitChain* ex, std::vector<AimOpt>* all = nullptr) {
  ax = ax.normalized();
  const double R = spec.r_min_mm * (1.0 + kKneeSlack);
  const Vec3 k = p + ax * (2.0 * spec.od_mm + pack.eps_mm + R);
  int kx, ky, kz;
  if (!g.world_to_cell(k, &kx, &ky, &kz) || g.is_blocked(kx, ky, kz) || !los(g, p, k)) return false;
  const Vec3 q{clampd(k.x, box.mn.x, box.mx.x), clampd(k.y, box.mn.y, box.mx.y),
               clampd(k.z, box.mn.z, box.mx.z)};
  const Vec3 w = q - k;
  const double D = w.length();
  if (D < 1e-9) return false;
  const Vec3 wn = w / D;
  bool hit = false;
  double best_dist = 0, best_lean = 0, best_L = 0;
  Vec3 best;
  for (int li = 0; li < 6; ++li) {
    const double lean = kAimLeans[li];
    Vec3 dir = wn * (1.0 - lean) + ax * lean;
    if (dir.length2() < 1e-18) continue;
    dir = dir.normalized();
    if (dir.dot(ax) <= 0) continue;
    const double room = R * std::tan(0.5 * std::acos(clampd(dir.dot(ax), -1, 1))) + R;
    const double dwn = std::max(dir.dot(wn), 0.25);
    const double L_cand[2] = {std::max(room, D), std::max(room, D / dwn)};
    for (int ci = 0; ci < 2; ++ci) {
      const double L = std::min(L_cand[ci], 4.0 * D + room);
      if (L < room) continue;
      const Vec3 cand = k + dir * L;
      int x, y, z;
      if (!g.world_to_cell(cand, &x, &y, &z) || g.is_blocked(x, y, z) || !los(g, k, cand))
        continue;
      if (all && std::none_of(all->begin(), all->end(),
                              [&](const AimOpt& o) { return (o.ex.s - cand).length2() == 0; }))
        all->push_back({ExitChain{cand, {k}}, li * 2 + ci});
      const double dist = segment_aabb_dist(cand, cand, box);
      const bool better =
          !hit || dist < best_dist - 1e-12 ||
          (std::abs(dist - best_dist) <= 1e-12 &&
           (lean < best_lean - 1e-15 || (std::abs(lean - best_lean) <= 1e-15 && L < best_L)));
      if (!better) continue;
      hit = true;
      best_dist = dist;
      best_lean = lean;
      best_L = L;
      best = cand;
    }
  }
  if (!hit) return false;
  ex->s = best;
  ex->knees = {k};
  return true;
}

std::vector<SolveResult> candidates_impl(const Document& d, const RulePack& pack, const Port& a,
                                         const Port& b, const Spec& spec, uint64_t seed,
                                         ExitEnum* en = nullptr, RankOut* rk = nullptr) {
  const bool pipe = spec.solver == SolverKind::pipe || is_pipe_system(spec.sys);
  Vec3 pA = port_world_p(d, a), pB = port_world_p(d, b);
  Vec3 axA = port_world_axis(d, a), axB = port_world_axis(d, b);
  double Ls = std::max(2.0 * spec.od_mm + spec.r_min_mm, 10.0);
  const double step = std::max(spec.od_mm * 2, 8.0);
  auto offsA = port_resample_offsets(axA, step, seed);
  auto offsB = port_resample_offsets(axB, step, seed);
  Aabb ext;
  ext.expand(pA);
  ext.expand(pB);
  for (auto& o : offsA) ext.expand(pA + axA * Ls + o);
  for (auto& o : offsB) ext.expand(pB + axB * Ls + o);
  const double ring = pack.candidate_n * spec.od_mm * 2;
  ext.mn = ext.mn - Vec3{ring, ring, ring};
  ext.mx = ext.mx + Vec3{ring, ring, ring};
  Occupancy g = build_occupancy(d, pack, spec, spec.sys, ext.mn, ext.mx);
  // The stub's reach only. Freeing beyond Ls makes paths through the equipment; the verifier would catch them,
  // but that means the solver works for nothing and then dies at VERIFY, so there is no gain.
  carve_port_bubble(&g, d, pA, Ls, spec.od_mm);
  carve_port_bubble(&g, d, pB, Ls, spec.od_mm);
  const int n = std::max(1, pack.candidate_n);
  const int h0 = nearest_heading(axA);
  const int h1 = nearest_heading(axB);
  const bool waste = spec.sys == SystemKind::water_waste;
  const SolverKind sk = pipe ? SolverKind::pipe : SolverKind::cable;
  std::vector<SolveResult> out;
  auto t0 = Clock::now();
  auto remain = [&]() {
    return pack.solver_timeout_s - std::chrono::duration<double>(Clock::now() - t0).count();
  };
  auto fail = [&](const std::string& code, const std::string& detail = {}) {
    SolveResult r;
    r.solver = sk;
    r.code = code;
    r.detail = detail;
    return r;
  };
  if (solver_cancelled()) {
    out.push_back(fail("TIMEOUT"));
    return out;
  }
  // Lumping the reasons into one START_BLOCKED does not tell "the port is buried in its own body" from "the end of
  // the stub is blocked" or "it is outside the grid". A different cause means a different place to fix.
  // Why offset o gives no exit (chain, oob, blocked, los), or "" with *c filled.
  auto exit_status = [&](Vec3 p, Vec3 ax, Vec3 o, ExitChain* c) -> const char* {
    if (!exit_chain(pack, spec, pipe, p, ax, Ls, o, c)) return "chain";
    int x, y, z;
    if (!g.world_to_cell(c->s, &x, &y, &z)) return "oob";
    if (g.is_blocked(x, y, z)) return "blocked";
    if (!chain_los(g, p, *c)) return "los";
    return "";
  };
  auto pick_exit = [&](Vec3 p, Vec3 ax, const std::vector<Vec3>& offs, ExitChain* ex,
                       const char** why) {
    int n_oob = 0, n_blocked = 0, n_nolos = 0;
    for (auto& o : offs) {
      ExitChain c;
      const std::string st = exit_status(p, ax, o, &c);
      if (st.empty()) {
        *ex = std::move(c);
        return true;
      }
      if (st == "oob") ++n_oob;
      else if (st == "blocked") ++n_blocked;
      else ++n_nolos;
    }
    if (why) {
      int px, py, pz;
      const bool p_in_solid = g.world_to_cell(p, &px, &py, &pz) && g.is_blocked(px, py, pz);
      *why = p_in_solid      ? "IN_SOLID"
             : n_nolos > 0   ? "NO_LOS"
             : n_blocked > 0 ? "STUB_BLOCKED"
                             : "OUT_OF_GRID";
    }
    return false;
  };
  ExitChain exA, exB;
  // code is part of the IPC contract and stays as it is (START_BLOCKED/GOAL_BLOCKED). The reason goes in detail.
  const char* why = "BLOCKED";
  if (!pick_exit(pA, axA, offsA, &exA, &why)) {
    out.push_back(fail("START_BLOCKED", why));
    return out;
  }
  if (!pick_exit(pB, axB, offsB, &exB, &why)) {
    out.push_back(fail("GOAL_BLOCKED", why));
    return out;
  }
  for (int i = 0; i < n; ++i) {
    double left = remain();
    if (left <= 0 || solver_cancelled()) {
      if (out.empty()) out.push_back(fail("TIMEOUT"));
      else if (left <= 0) out.front().time_cut = true;
      break;
    }
    // NOTE: N=3 diversity only while first path still fits 3s p95; 8s is first-path kill.
    if (i > 0 && !out.empty() &&
        std::chrono::duration<double>(Clock::now() - t0).count() > 1.0) {
      out.front().time_cut = true;
      break;
    }
    why = "BLOCKED";
    const bool clear0 = exA.knees.empty() ? los(g, pA, exA.s) : chain_los(g, pA, exA);
    if (!clear0 || !pick_exit(pA, axA, offsA, &exA, &why)) {
      if (out.empty()) out.push_back(fail("START_BLOCKED", why));
      break;
    }
    why = "BLOCKED";
    const bool clear1 = exB.knees.empty() ? los(g, exB.s, pB) : chain_los(g, pB, exB);
    if (!clear1 || !pick_exit(pB, axB, offsB, &exB, &why)) {
      if (out.empty()) out.push_back(fail("GOAL_BLOCKED", why));
      break;
    }
    const ExitChain pick0 = exA, pick1 = exB;
    auto solve_from = [&](const ExitChain& ex0, const ExitChain& ex1, bool aimed_call) -> SolveResult {
      Vec3 s0 = ex0.s, s1 = ex1.s;
      std::vector<Vec3> kA = ex0.knees, kB = ex1.knees;
      const int knees = (kA.empty() ? 0 : 1) | (kB.empty() ? 0 : 2);
      std::string code;
      std::vector<Vec3> mid;
      bool shortcut = false;
      const bool los_mid = los(g, s0, s1);
      const bool ortho_mid = angle_to_xyz_deg(s1 - s0) <= pack.pipe_ortho_deg;
      std::vector<Vec3> trial_pts{pA};
      trial_pts.insert(trial_pts.end(), kA.begin(), kA.end());
      trial_pts.push_back(s0);
      trial_pts.push_back(s1);
      trial_pts.insert(trial_pts.end(), kB.rbegin(), kB.rend());
      trial_pts.push_back(pB);
      const bool clip_ok = clip_unsupported_mm(d, pack, spec, lines_of(trial_pts)) <=
                           pack.clip_span(sk) + pack.eps_mm;
      Vec3 va, vb;
      bool take_via = false;
      const char* via_miss = "miss";
      bool have_via_pts = false;
      if (i != 0) {
        via_miss = "cand";
      } else if (clip_ok) {
        via_miss = "clip_ok";
      } else if (!prefer_ride(d, s0, s1, &va, &vb)) {
        via_miss = "prefer";
      } else {
        have_via_pts = true;
        if ((va - s0).length2() <= 1 || (vb - s1).length2() <= 1) {
          via_miss = "too_close";
        } else if (on_segment(va, s0, s1, 5) || on_segment(vb, s0, s1, 5)) {
          via_miss = "on_segment";
        } else if (!(los(g, s0, va) && los(g, va, vb) && los(g, vb, s1))) {
          via_miss = "los";
        } else {
          take_via = true;
          via_miss = "";
        }
      }
      if (take_via && waste) {
        take_via = false;
        via_miss = "waste";
      }
      if (take_via && pipe) {
        auto man_los = [&](Vec3 a, Vec3 b) {
          Vec3 p = a;
          auto leg = [&](Vec3 q) {
            if ((q - p).length2() < 1e-12) return true;
            bool ok = los(g, p, q);
            p = q;
            return ok;
          };
          return leg({b.x, a.y, a.z}) && leg({b.x, b.y, a.z}) && leg(b);
        };
        if (!man_los(s0, va) || !man_los(va, vb) || !man_los(vb, s1)) {
          take_via = false;
          via_miss = "ortho_los";
        }
      }
      const Vec3 stub0 = s0, stub1 = s1;
      const std::vector<Vec3> knee0 = kA, knee1 = kB;
      if (!pipe) {
        if (take_via) {
          const double Ls2 = 2.0 * spec.od_mm + 2.0 * spec.r_min_mm;
          Vec3 e0 = pA + axA * Ls2, e1 = pB + axB * Ls2;
          Vec3 va2, vb2;
          if (!aimed_call && Ls2 > Ls + 1 && los(g, pA, e0) && los(g, e1, pB) &&
              prefer_ride(d, e0, e1, &va2, &vb2) && los(g, e0, va2) && los(g, va2, vb2) &&
              los(g, vb2, e1)) {
            s0 = e0;
            s1 = e1;
            kA.clear();
            kB.clear();
            va = va2;
            vb = vb2;
          }
          mid = (va - vb).length2() < 1 ? std::vector<Vec3>{va} : std::vector<Vec3>{va, vb};
        } else if (!los_mid || !clip_ok) {
          mid = astar(g, s0, s1, false, -1, -1, false, left, pack.cable_bend_extra,
                      pack.pipe_elbow_extra, &code);
          if (mid.empty()) return fail(code.empty() ? "NO_PATH" : code);
        } else {
          shortcut = true;
        }
      } else {
        if (take_via) {
          mid = (va - vb).length2() < 1 ? std::vector<Vec3>{va} : std::vector<Vec3>{va, vb};
        } else if (!los_mid || !ortho_mid || !clip_ok) {
          mid = astar(g, s0, s1, true, h0, h1, waste, left, pack.cable_bend_extra,
                      pack.pipe_elbow_extra, &code);
          if (mid.empty()) return fail(code.empty() ? "NO_PATH" : code);
        } else {
          shortcut = true;
        }
      }
      bool margin_took = false;
      if (take_via && !pipe) {
        const double Tm = cornu_T(spec.r_min_mm, spec.r_min_mm, kPi / 2);
        const double lim = pack.clip_span(sk) + pack.eps_mm;
        auto clip_of_mid = [&](const std::vector<Vec3>& m) {
          auto rr = finish(g, d, pack, pA, pB, s0, s1, m, spec, sk,
                           !pipe && !take_via && !aimed_call, kA, kB);
          if (!rr.ok || rr.segs.empty()) return 1e300;
          auto proj = [](Vec3 from, Vec3 to, Vec3 ax) {
            Vec3 dir = to - from;
            double L = dir.length();
            return L < 1e-12 ? 0.0 : dir.normalized().dot(ax) * L;
          };
          if (proj(rr.segs.front().a, rr.segs.front().b, axA) + pack.eps_mm < 2.0 * spec.od_mm)
            return 1e300;
          if (proj(rr.segs.back().b, rr.segs.back().a, axB) + pack.eps_mm < 2.0 * spec.od_mm)
            return 1e300;
          return clip_unsupported_mm(d, pack, spec, rr.segs);
        };
        double best_clip = clip_of_mid(mid);
        auto try_margin = [&](double m) {
          Vec3 va_m, vb_m;
          if (Tm <= 0 || !prefer_ride(d, s0, s1, &va_m, &vb_m, m, nullptr) ||
              !los(g, s0, va_m) || !los(g, va_m, vb_m) || !los(g, vb_m, s1))
            return;
          std::vector<Vec3> mid_m =
              (va_m - vb_m).length2() < 1 ? std::vector<Vec3>{va_m} : std::vector<Vec3>{va_m, vb_m};
          const double c = clip_of_mid(mid_m);
          if (c < best_clip) {
            best_clip = c;
            mid = std::move(mid_m);
            va = va_m;
            vb = vb_m;
            margin_took = true;
          }
        };
        if (best_clip > lim) {
          try_margin(Tm);
          try_margin(-Tm);
        }
      }
      const Vec3 stamp_s0 = s0, stamp_s1 = s1, stamp_va = va, stamp_vb = vb;
      auto apply_via_pts = [&](SolveResult& rr) {
        rr.via_pts = have_via_pts;
        if (!have_via_pts) return;
        rr.via_s0 = stamp_s0;
        rr.via_s1 = stamp_s1;
        rr.via_va = stamp_va;
        rr.via_vb = stamp_vb;
      };
      auto r = finish(g, d, pack, pA, pB, s0, s1, mid, spec, sk,
                      !pipe && !take_via && !aimed_call, kA, kB);
      r.knees = (kA.empty() ? 0 : 1) | (kB.empty() ? 0 : 2);
      r.los_shortcut = shortcut;
      r.via_ride = take_via;
      r.via_dip = take_via && (va - vb).length2() < 1;
      r.via_miss = via_miss;
      apply_via_pts(r);
      if (pipe) tag_pipe_elbows(&r, spec.r_min_mm);
      if (!take_via) r.origin = "direct";
      else if (margin_took) r.origin = "margin";
      else r.origin = "ride";
      if (!r.ok && take_via && r.code == "FIT" && !pipe) {
        std::string c0, c1;
        auto m0 = astar(g, s0, va, false, -1, -1, false, left, pack.cable_bend_extra,
                        pack.pipe_elbow_extra, &c0);
        auto m1 = astar(g, vb, s1, false, -1, -1, false, left, pack.cable_bend_extra,
                        pack.pipe_elbow_extra, &c1);
        const bool need0 = (va - s0).length2() > 1;
        const bool need1 = (vb - s1).length2() > 1;
        if ((!need0 || !m0.empty()) && (!need1 || !m1.empty())) {
          std::vector<Vec3> bridged = m0;
          bridged.push_back(va);
          if ((va - vb).length2() >= 1) bridged.push_back(vb);
          bridged.insert(bridged.end(), m1.begin(), m1.end());
          auto rb = finish(g, d, pack, pA, pB, s0, s1, bridged, spec, sk, !aimed_call, kA, kB);
          rb.knees = (kA.empty() ? 0 : 1) | (kB.empty() ? 0 : 2);
          if (rb.ok) {
            rb.los_shortcut = false;
            rb.via_ride = true;
            rb.via_dip = (va - vb).length2() < 1;
            rb.via_miss = "";
            rb.origin = "fit_bridge";
            apply_via_pts(rb);
            return rb;
          }
        }
        s0 = stub0;
        s1 = stub1;
        kA = knee0;
        kB = knee1;
        mid = astar(g, s0, s1, false, -1, -1, false, left, pack.cable_bend_extra,
                    pack.pipe_elbow_extra, &code);
        if (mid.empty()) {
          apply_via_pts(r);
          return r;
        }
        r = finish(g, d, pack, pA, pB, s0, s1, mid, spec, sk, !aimed_call, kA, kB);
        r.knees = knees;
        r.los_shortcut = false;
        r.via_ride = false;
        r.via_dip = false;
        r.via_miss = "fit_retry";
        r.origin = "fit_retry";
        apply_via_pts(r);
      }
      return r;
    };
    // Every exit choice on this grid, in the order RlEnum lists them (docs/orders/rl-env-order.md): each offset
    // of one port with the other port's pick, then the aimed exits one port at a time, then both ends
    // aimed. dup marks port B's pick, which with port A's pick is the default solve itself. The grid
    // and the budget are the default solve's, and nothing is forbidden yet (i == 0).
    struct Choice {
      int side = 0, kind = 0, index = 0;
      const char* st = "";
      ExitChain ex0, ex1;
      bool dup = false;
    };
    const Instance* choice_tray = nullptr;
    int pick_a = -1, pick_b = -1;
    auto list_choices = [&]() {
      std::vector<Choice> cs;
      for (int side = 0; side < 2; ++side) {
        const auto& offs = side ? offsB : offsA;
        int& pick = side ? pick_b : pick_a;
        for (int k = 0; k < static_cast<int>(offs.size()); ++k) {
          Choice c;
          c.side = side;
          c.index = k;
          ExitChain e;
          c.st = side ? exit_status(pB, axB, offs[k], &e) : exit_status(pA, axA, offs[k], &e);
          if (!*c.st) {
            c.ex0 = side ? pick0 : e;
            c.ex1 = side ? e : pick1;
            c.dup = side == 1 && pick < 0;
            if (pick < 0) pick = k;
          }
          cs.push_back(std::move(c));
        }
      }
      Vec3 va_, vb_;
      choice_tray = nullptr;
      if (pipe || !prefer_ride(d, pick0.s, pick1.s, &va_, &vb_, 0, &choice_tray) || !choice_tray) {
        choice_tray = nullptr;
        return cs;
      }
      const Aabb box = instance_aabb(d, *choice_tray);
      std::vector<AimOpt> oa, ob;
      ExitChain as0, as1;
      const bool okA = aim_exit(g, pack, spec, pA, axA, box, &as0, &oa);
      const bool okB = aim_exit(g, pack, spec, pB, axB, box, &as1, &ob);
      for (auto& o : oa) cs.push_back({0, 1, o.gen, "", o.ex, pick1, false});
      for (auto& o : ob) cs.push_back({1, 1, o.gen, "", pick0, o.ex, false});
      if (okA && okB) cs.push_back({2, 2, 0, "", as0, as1, false});
      return cs;
    };
    // The aimed retry replaces the default solve when the default is over the clip span or FIT and
    // the aimed pair leaves less unsupported length.
    auto clip_of = [&](const SolveResult& rr) {
      if (!rr.ok || rr.segs.empty()) return 1e300;
      return clip_unsupported_mm(d, pack, spec, rr.segs);
    };
    auto need_aim_of = [&](const SolveResult& rr) {
      const double lim = pack.clip_span(sk) + pack.eps_mm;
      return (rr.ok && clip_unsupported_mm(d, pack, spec, rr.segs) > lim) ||
             (!rr.ok && rr.code == "FIT");
    };
    // R-2 features (kFeatVer 1, the table in docs/rl-order.md §12.4): scale free and translation invariant,
    // against the default solve r0 on this grid. took = the aimed retry is the current choice.
    const double D = std::max((pB - pA).length(), 1e-9);
    auto geo = [&](const ExitChain& x0, const ExitChain& x1, const Aabb* box, double* o) {
      const Vec3 w = x1.s - x0.s;
      const Vec3 u0 = exit_dir(pA, axA, x0), u1 = exit_dir(pB, axB, x1);
      const double L = w.length(), tol = std::max(spec.od_mm, 1e-9);
      o[0] = L / D;
      o[1] = (std::abs(w.x) + std::abs(w.y) + std::abs(w.z)) / D;
      o[2] = (std::abs(w.x) > tol ? 1 : 0) + (std::abs(w.y) > tol ? 1 : 0) + (std::abs(w.z) > tol ? 1 : 0);
      o[3] = ortho_turns(nearest_heading(u0), w, nearest_heading(u1) ^ 1, tol);
      o[4] = los(g, x0.s, x1.s) ? 1 : 0;
      o[5] = L > 1e-9 ? u0.dot(w) / L : 0;
      o[6] = L > 1e-9 ? -u1.dot(w) / L : 0;
      o[7] = box ? std::min(segment_aabb_dist(x0.s, x0.s, *box), segment_aabb_dist(x1.s, x1.s, *box)) / D
                 : 0;
      o[8] = (chain_length(pA, x0) + chain_length(pB, x1)) / D;
    };
    struct PairFeat {
      std::vector<double> f;
      Aabb box;
      bool tray = false;
      double g0[9] = {};
    };
    auto pair_feats = [&](const SolveResult& r0, bool took) {
      PairFeat p;
      p.f.assign(kFeatN, 0.0);
      p.tray = choice_tray != nullptr;
      if (p.tray) p.box = instance_aabb(d, *choice_tray);
      p.f[0] = pipe ? 1 : 0;
      p.f[1] = p.tray ? 1 : 0;
      p.f[2] = std::log(D / std::max(std::max(spec.r_min_mm, spec.od_mm), 1e-9));
      p.f[3] = r0.ok ? 1 : 0;
      if (r0.ok) {
        p.f[4] = path_bend_count(r0.segs) / 8.0;
        p.f[5] = clampd(path_true_length_mm(r0.segs) / D - 1.0, -1.0, 20.0);
      }
      p.f[6] = r0.origin == "direct" ? 1 : 0;
      p.f[7] = r0.origin == "ride" || r0.origin == "margin" ? 1 : 0;
      p.f[8] = took ? 1 : 0;
      geo(pick0, pick1, p.tray ? &p.box : nullptr, p.g0);
      return p;
    };
    auto choice_feats = [&](const PairFeat& p, const Choice& c) {
      std::vector<double> f = p.f;
      const bool took = p.f[8] == 1.0;
      f[9] = (took ? c.kind == 2 : c.side == 0 && c.kind == 0 && c.index == pick_a) ? 1 : 0;
      f[10 + c.kind] = 1;  // 10 offset, 11 one end aimed, 12 both ends aimed
      f[13] = c.side != 1 ? 1 : 0;
      f[14] = c.side != 0 ? 1 : 0;
      if (c.kind == 0) f[15] = (c.side ? offsB : offsA)[static_cast<size_t>(c.index)].length() / (4.0 * step);
      if (c.kind == 1) {
        f[16] = kAimLeans[c.index / 2];
        f[17] = c.index % 2;
      }
      double g1[9];
      geo(c.ex0, c.ex1, p.tray ? &p.box : nullptr, g1);
      f[18] = g1[0];
      f[19] = g1[0] - p.g0[0];
      f[20] = g1[1];
      f[21] = g1[1] - p.g0[1];
      f[22] = g1[2] / 3;
      f[23] = (g1[2] - p.g0[2]) / 3;
      f[24] = g1[3] / 4;
      f[25] = (g1[3] - p.g0[3]) / 4;
      f[26] = g1[4];
      f[27] = g1[4] - p.g0[4];
      f[28] = g1[5];
      f[29] = g1[6];
      f[30] = g1[7] - p.g0[7];
      f[31] = g1[8] - p.g0[8];
      return f;
    };
    if (en) {
      const auto cs = list_choices();
      en->pick_a = pick_a;
      en->pick_b = pick_b;
      en->tray = choice_tray != nullptr;
      int def_i = -1, both_i = -1;
      for (auto& c : cs) {
        ExitTry t;
        t.side = c.side;
        t.kind = c.kind;
        t.index = c.index;
        if (*c.st) {
          t.status = c.st;
        } else if (c.dup && def_i >= 0) {
          t.res = en->tries[static_cast<size_t>(def_i)].res;
          t.solve_s = en->tries[static_cast<size_t>(def_i)].solve_s;
        } else {
          const auto ts = Clock::now();
          t.res = solve_from(c.ex0, c.ex1, c.kind != 0);
          t.solve_s = std::chrono::duration<double>(Clock::now() - ts).count();
          if (c.side == 0 && c.kind == 0 && c.index == pick_a) def_i = static_cast<int>(en->tries.size());
          if (c.kind == 2) both_i = static_cast<int>(en->tries.size());
        }
        en->tries.push_back(std::move(t));
      }
      if (def_i >= 0) {
        const SolveResult& r0 = en->tries[static_cast<size_t>(def_i)].res;
        const bool took = !pipe && need_aim_of(r0) && both_i >= 0 &&
                          clip_of(en->tries[static_cast<size_t>(both_i)].res) < clip_of(r0);
        const PairFeat pf = pair_feats(r0, took);
        for (size_t j = 0; j < cs.size(); ++j)
          if (!*cs[j].st) en->tries[j].f = choice_feats(pf, cs[j]);
      }
      return out;
    }
    auto r = solve_from(pick0, pick1, false);
    r.aim = "aimed_none";
    SolveResult r0;
    if (rk && i == 0) r0 = r;
    if (!pipe) {
      if (need_aim_of(r)) {
        const Instance* tray = nullptr;
        Vec3 dummy_a, dummy_b;
        ExitChain as0, as1;
        if (prefer_ride(d, pick0.s, pick1.s, &dummy_a, &dummy_b, 0, &tray) && tray &&
            aim_exit(g, pack, spec, pA, axA, instance_aabb(d, *tray), &as0) &&
            aim_exit(g, pack, spec, pB, axB, instance_aabb(d, *tray), &as1)) {
          auto aimed = solve_from(as0, as1, true);
          if (!aimed.origin.empty()) aimed.origin = "aimed:" + aimed.origin;
          if (clip_of(aimed) < clip_of(r)) {
            aimed.aimed_exit = true;
            aimed.aim = "aimed_ok";
            r = std::move(aimed);
          } else {
            r.aim = "aimed_worse";
          }
        }
      }
    }
    if (rk && i == 0) {
      // R-2: score every other exit choice against the current one; solve the top when it wins by
      // tau. Its time is kept out of the 1 s diversity cut.
      const auto tr = Clock::now();
      const auto cs = list_choices();
      const PairFeat pf = pair_feats(r0, r.aimed_exit);
      rk->ran = true;
      std::vector<size_t> src;
      int cur = -1;
      for (size_t j = 0; j < cs.size(); ++j) {
        const Choice& c = cs[j];
        if (*c.st || c.dup) continue;
        RankChoice rc;
        rc.side = c.side;
        rc.kind = c.kind;
        rc.index = c.index;
        rc.f = choice_feats(pf, c);
        rc.current = rc.f[9] == 1.0;
        rc.score = ranker_score(rc.f.data());
        if (rc.current) cur = static_cast<int>(rk->choices.size());
        rk->choices.push_back(std::move(rc));
        src.push_back(j);
      }
      for (int j = 0; j < static_cast<int>(rk->choices.size()); ++j)
        if (j != cur && (rk->top < 0 || rk->choices[static_cast<size_t>(j)].score >
                                            rk->choices[static_cast<size_t>(rk->top)].score))
          rk->top = j;
      if (rk->top >= 0) {
        rk->margin = cur >= 0 ? rk->choices[static_cast<size_t>(rk->top)].score -
                                    rk->choices[static_cast<size_t>(cur)].score
                              : -std::numeric_limits<double>::infinity();
        rk->fired = rk->margin >= ranker_tau();
        if (rk->fired) {
          const Choice& c = cs[src[static_cast<size_t>(rk->top)]];
          rk->res = solve_from(c.ex0, c.ex1, c.kind != 0);
        }
      }
      t0 += Clock::now() - tr;
    }
    if (!r.ok && r.code == "NO_PATH" && !out.empty()) continue;
    if (!r.ok) {
      if (out.empty()) out.push_back(r);
      break;
    }
    out.push_back(r);
    // Sweep-equivalent occupancy: first path solid (od) plus next cable (od) so centerlines
    // cannot hug inside the capsule overlap test (od/2+od/2).
    forbid_segs(g, r.segs, spec.od_mm * 2);
  }
  return out;
}

}  // namespace

bool grid_los(const Occupancy& g, Vec3 a, Vec3 b) { return los(g, a, b); }

std::vector<SolveResult> solve_candidates(const Document& d, const RulePack& pack, const Port& a,
                                          const Port& b, const Spec& spec, uint64_t seed, RankOut* rk) {
  return candidates_impl(d, pack, a, b, spec, seed, nullptr, rk);
}

ExitEnum enumerate_exits(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                         const Spec& spec, uint64_t seed) {
  ExitEnum en;
  auto out = candidates_impl(d, pack, a, b, spec, seed, &en);
  if (en.tries.empty() && !out.empty() && !out.front().ok) {
    en.code = out.front().code;
    if (!out.front().detail.empty()) en.code += ":" + out.front().detail;
  }
  return en;
}

Occupancy via_occupancy(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                        const Spec& spec, bool capsule_runs) {
  const Vec3 pA = port_world_p(d, a), pB = port_world_p(d, b);
  const Vec3 axA = port_world_axis(d, a), axB = port_world_axis(d, b);
  const double Ls = std::max(2.0 * spec.od_mm + spec.r_min_mm, 10.0);
  Aabb ext;
  ext.expand(pA);
  ext.expand(pB);
  ext.expand(pA + axA * Ls);
  ext.expand(pB + axB * Ls);
  const double ring = pack.candidate_n * spec.od_mm * 2;
  ext.mn = ext.mn - Vec3{ring, ring, ring};
  ext.mx = ext.mx + Vec3{ring, ring, ring};
  Occupancy g = build_occupancy(d, pack, spec, spec.sys, ext.mn, ext.mx, {}, false, capsule_runs);
  carve_port_bubble(&g, d, pA, Ls, spec.od_mm);
  carve_port_bubble(&g, d, pB, Ls, spec.od_mm);
  return g;
}

SolveResult solve_via_waypoints(const Occupancy& g, const Document& d, const RulePack& pack,
                                const Spec& spec, const std::vector<Vec3>& pts, ViaStat* st) {
  ViaStat local;
  ViaStat& S = st ? *st : local;
  S = ViaStat{};
  SolveResult bad;
  bad.solver = SolverKind::cable;
  const size_t n = pts.size();
  if (n < 4 || spec.solver == SolverKind::pipe || is_pipe_system(spec.sys)) {
    bad.code = "NO_PATH";
    bad.detail = n < 4 ? "via: fewer than 4 points" : "via: cables only";
    return bad;
  }
  if (!los(g, pts[0], pts[1])) {
    bad.code = "START_BLOCKED";
    bad.detail = "VIA_STUB";
    return bad;
  }
  if (!los(g, pts[n - 2], pts[n - 1])) {
    bad.code = "GOAL_BLOCKED";
    bad.detail = "VIA_STUB";
    return bad;
  }
  std::vector<Vec3> mid;
  for (size_t m = 1; m + 2 < n; ++m) {
    ++S.n_leg;
    const Vec3 a = pts[m], b = pts[m + 1];
    if (!los(g, a, b)) {
      ++S.n_astar;
      std::string code;
      auto path = astar(g, a, b, false, -1, -1, false, pack.solver_timeout_s, pack.cable_bend_extra,
                        pack.pipe_elbow_extra, &code);
      if (path.empty()) {
        S.blocked_leg = static_cast<int>(m);
        S.timeout = code == "TIMEOUT";
        bad.code = "VIA_BLOCKED";
        bad.detail = code.empty() ? "NO_PATH" : code;
        return bad;
      }
      std::vector<Vec3> leg{a};
      leg.insert(leg.end(), path.begin(), path.end());
      leg.push_back(b);
      leg = simplify(g, std::move(leg), pack, spec, false);
      for (size_t k = 1; k + 1 < leg.size(); ++k) mid.push_back(leg[k]);
    }
    if (m + 3 < n) mid.push_back(b);
  }
  SolveResult r = finish(g, d, pack, pts[0], pts[n - 1], pts[1], pts[n - 2], mid, spec,
                         SolverKind::cable, false, {}, {});
  r.origin = "via";
  return r;
}

SolveResult solve_via_waypoints_windowed(const Document& d, const RulePack& pack, const OccIndex& ix,
                                         const Spec& spec, const Port& a, const Port& b,
                                         const std::vector<Vec3>& pts, double margin_mm, bool capsule_runs,
                                         ViaStat* st, ViaWinStat* ws) {
  using Clock = std::chrono::steady_clock;
  ViaStat local;
  ViaStat& S = st ? *st : local;
  S = ViaStat{};
  ViaWinStat wlocal;
  ViaWinStat& W = ws ? *ws : wlocal;
  SolveResult bad;
  bad.solver = SolverKind::cable;
  const size_t n = pts.size();
  if (n < 4 || spec.solver == SolverKind::pipe || is_pipe_system(spec.sys)) {
    bad.code = "NO_PATH";
    bad.detail = n < 4 ? "via: fewer than 4 points" : "via: cables only";
    return bad;
  }
  const Vec3 pA = port_world_p(d, a), pB = port_world_p(d, b);
  const double Ls = std::max(2.0 * spec.od_mm + spec.r_min_mm, 10.0);
  // The grid of one leg: its box and a margin, the bubbles via_occupancy carves at both ports. Line of sight reads
  // only the cells along the leg, so it gets the thin grid (two cells of margin, a long straight leg is a few
  // hundred thousand cells); only a leg A* has to detour gets margin_mm.
  const double thin = 2.0 * pack.cell_mm_max;
  auto leg_grid = [&](Vec3 p, Vec3 q, double margin) {
    const auto t0 = Clock::now();
    Aabb e;
    e.expand(p);
    e.expand(q);
    e.mn = e.mn - Vec3{margin, margin, margin};
    e.mx = e.mx + Vec3{margin, margin, margin};
    Occupancy g = build_occupancy(d, pack, spec, spec.sys, e.mn, e.mx, {}, false, capsule_runs, &ix);
    carve_port_bubble(&g, d, pA, Ls, spec.od_mm);
    carve_port_bubble(&g, d, pB, Ls, spec.od_mm);
    ++W.n_win;
    W.cells_max = std::max(W.cells_max, static_cast<long long>(g.blocked.size()));
    W.t_win += std::chrono::duration<double>(Clock::now() - t0).count();
    return g;
  };
  {
    const Occupancy g = leg_grid(pts[0], pts[1], thin);
    if (!los(g, pts[0], pts[1])) {
      bad.code = "START_BLOCKED";
      bad.detail = "VIA_STUB";
      return bad;
    }
  }
  {
    const Occupancy g = leg_grid(pts[n - 2], pts[n - 1], thin);
    if (!los(g, pts[n - 2], pts[n - 1])) {
      bad.code = "GOAL_BLOCKED";
      bad.detail = "VIA_STUB";
      return bad;
    }
  }
  std::vector<Vec3> mid;
  for (size_t m = 1; m + 2 < n; ++m) {
    ++S.n_leg;
    const Vec3 la = pts[m], lb = pts[m + 1];
    if (!los(leg_grid(la, lb, thin), la, lb)) {
      ++S.n_astar;
      const Occupancy g = leg_grid(la, lb, margin_mm);
      std::string code;
      auto path = astar(g, la, lb, false, -1, -1, false, pack.solver_timeout_s, pack.cable_bend_extra,
                        pack.pipe_elbow_extra, &code);
      if (path.empty()) {
        S.blocked_leg = static_cast<int>(m);
        S.timeout = code == "TIMEOUT";
        bad.code = "VIA_BLOCKED";
        bad.detail = code.empty() ? "NO_PATH" : code;
        return bad;
      }
      std::vector<Vec3> leg{la};
      leg.insert(leg.end(), path.begin(), path.end());
      leg.push_back(lb);
      leg = simplify(g, std::move(leg), pack, spec, false);
      for (size_t k = 1; k + 1 < leg.size(); ++k) mid.push_back(leg[k]);
    }
    if (m + 3 < n) mid.push_back(lb);
  }
  const Occupancy none{};  // finish reads the grid only to pull, and a via path does not
  SolveResult r = finish(none, d, pack, pts[0], pts[n - 1], pts[1], pts[n - 2], mid, spec,
                         SolverKind::cable, false, {}, {});
  r.origin = "via";
  return r;
}

SolveResult solve_cable(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                        const Spec& spec, uint64_t seed) {
  auto v = solve_candidates(d, pack, a, b, spec, seed);
  if (v.empty()) {
    SolveResult r;
    r.solver = SolverKind::cable;
    r.code = "NO_PATH";
    return r;
  }
  return v[0];
}

SolveResult solve_pipe(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                       const Spec& spec, uint64_t seed) {
  auto v = solve_candidates(d, pack, a, b, spec, seed);
  if (v.empty()) {
    SolveResult r;
    r.solver = SolverKind::pipe;
    r.code = "NO_PATH";
    return r;
  }
  return v[0];
}

SolveResult solve_run(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                      const Spec& spec, uint64_t seed) {
  auto v = solve_candidates(d, pack, a, b, spec, seed);
  if (v.empty()) {
    SolveResult r;
    r.code = "NO_PATH";
    return r;
  }
  return v[0];
}

}  // namespace obrussa
