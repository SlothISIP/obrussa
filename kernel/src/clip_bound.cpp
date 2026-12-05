#include "obrussa/clip_bound.h"
#include "obrussa/geom.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/verifier.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace obrussa {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
// C-SEGMENTS lets every joint and both port ends open by kJoinGapMm: chords run that much longer
// than the arc between the same two points.
constexpr double kGapSlack = (kMaxSegs + 1) * kJoinGapMm;

double comp(Vec3 v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }

double pt_box(Vec3 p, const Aabb& b) {
  const Vec3 q{clampd(p.x, b.mn.x, b.mx.x), clampd(p.y, b.mn.y, b.mx.y), clampd(p.z, b.mn.z, b.mx.z)};
  return (p - q).length();
}

double box_sep(const Aabb& a, const Aabb& b) {
  const double dx = std::max(0.0, std::max(a.mn.x - b.mx.x, b.mn.x - a.mx.x));
  const double dy = std::max(0.0, std::max(a.mn.y - b.mx.y, b.mn.y - a.mx.y));
  const double dz = std::max(0.0, std::max(a.mn.z - b.mx.z, b.mn.z - a.mx.z));
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// ---- equipment as C-CLASH sees it ----

// A non-prefer instance whose solid has an exact signed distance.
struct Equip {
  enum Kind { world_box, frame_box, frame_cyl, axis_cyl };
  Kind kind = world_box;
  Aabb box;      // world_box: the solid; else its world AABB
  Xform xf;      // frame_*: box_size / cyl_r centred in this frame
  Vec3 size;     // frame_*
  double r = 0;  // frame_cyl, axis_cyl
  int axis = 2;  // axis_cyl: the world axis through c, over box's range on it
  Vec3 c;
  std::string id;  // the instance
};

double signed_box(const double d[3]) {
  const double m = std::max({d[0], d[1], d[2]});
  if (m <= 0) return m;
  const double x = std::max(d[0], 0.0), y = std::max(d[1], 0.0), z = std::max(d[2], 0.0);
  return std::sqrt(x * x + y * y + z * z);
}

double cyl_sdf(double dr, double dz) {
  if (dr <= 0 && dz <= 0) return std::max(dr, dz);
  return std::hypot(std::max(dr, 0.0), std::max(dz, 0.0));
}

double equip_sdf(const Equip& e, Vec3 w) {
  switch (e.kind) {
    case Equip::world_box: {
      const double d[3] = {std::max(e.box.mn.x - w.x, w.x - e.box.mx.x),
                           std::max(e.box.mn.y - w.y, w.y - e.box.mx.y),
                           std::max(e.box.mn.z - w.z, w.z - e.box.mx.z)};
      return signed_box(d);
    }
    case Equip::axis_cyl: {
      const int k = e.axis, m0 = (k + 1) % 3, m1 = (k + 2) % 3;
      const double dr = std::hypot(comp(w, m0) - comp(e.c, m0), comp(w, m1) - comp(e.c, m1)) - e.r;
      const double dz = std::max(comp(e.box.mn, k) - comp(w, k), comp(w, k) - comp(e.box.mx, k));
      return cyl_sdf(dr, dz);
    }
    case Equip::frame_cyl: {
      const Vec3 q = e.xf.inverse_apply(w);
      return cyl_sdf(std::hypot(q.x, q.y) - e.r, std::abs(q.z) - e.size.z * 0.5);
    }
    case Equip::frame_box:
      break;
  }
  const Vec3 q = e.xf.inverse_apply(w);
  const double d[3] = {std::abs(q.x) - e.size.x * 0.5, std::abs(q.y) - e.size.y * 0.5,
                       std::abs(q.z) - e.size.z * 0.5};
  return signed_box(d);
}

bool has_brep(const Document& d, const Instance& inst) {
  auto it = d.brep.find(inst.body_id);
  return it != d.brep.end() && !it->second.empty();
}

bool permutes_axes(const Xform& xf) {
  for (double v : xf.r)
    if (!(std::abs(v) < 1e-9 || std::abs(std::abs(v) - 1) < 1e-9)) return false;
  return true;
}

// What C-CLASH tests, once per scene: the world AABB without a BRep; a primitive BRep, which is
// the centred box or z-cylinder of box_size / cyl_r (box_brep_local, cyl_brep_local); an imported
// box or axis cylinder read off its faces. Any other solid is skipped: fewer obstacles keep the
// islands a superset and the wrap walls inside the solids.
struct Scene {
  std::vector<Equip> equip;
  std::vector<Aabb> prisms;  // the obstacles that are their world AABB
};

Scene scene_compute(const Document& d) {
  Scene s;
  for (auto& kv : d.instances) {
    const Instance& inst = kv.second;
    if (is_prefer_corridor(d, inst)) continue;
    Equip e;
    e.id = kv.first;
    e.box = instance_aabb(d, inst);
    if (!e.box.valid()) continue;
    bool prism = true;
    if (has_brep(d, inst)) {
      auto b = d.bodies.find(inst.body_id);
      if (b != d.bodies.end() && b->second.origin == BodyOrigin::primitive) {
        e.kind = b->second.cyl_r > 0 ? Equip::frame_cyl : Equip::frame_box;
        e.xf = inst.xform;
        e.size = b->second.box_size;
        e.r = b->second.cyl_r;
        prism = e.kind == Equip::frame_box && permutes_axes(inst.xform);
      } else {
        const AxisSolid a = brep_axis_solid(d, inst);
        if (a.kind == 0 || !a.box.valid()) continue;
        e.box = a.box;
        if (a.kind == 2) {
          e.kind = Equip::axis_cyl;
          e.r = a.r;
          e.axis = a.axis;
          e.c = a.c;
          prism = false;
        }
      }
    }
    s.equip.push_back(e);
    if (prism) s.prisms.push_back(e.box);
  }
  return s;
}

// ---- superset islands ----

std::vector<Aabb> superset_compute(const Document& d, const RulePack& pack, const Spec& spec,
                                   const std::vector<Equip>& equip) {
  const double limit = spec.fill_max < 1.0 ? spec.fill_max : pack.tray_fill_max;
  const double need = cable_area(spec);
  const double eps = pack.eps_mm;
  const double rad = spec.od_mm * 0.5;
  std::vector<const Instance*> trays;
  for (auto& kv : d.instances)
    if (is_prefer_corridor(d, kv.second)) trays.push_back(&kv.second);
  std::sort(trays.begin(), trays.end(),
            [](const Instance* x, const Instance* y) { return x->id < y->id; });
  std::vector<Aabb> out;
  for (const Instance* inst : trays) {
    auto bit = d.bodies.find(inst->body_id);
    if (bit == d.bodies.end()) continue;
    const SolidBody& b = bit->second;
    // C-FILL fails a run that enters a tray it overfills, on the samples C-CLIP counts as support.
    const double A = tray_area(b);
    if (A <= 0 || need / A > limit + eps) continue;
    const Aabb box = instance_aabb(d, *inst);
    if (!box.valid()) continue;
    const double L[3] = {b.box_size.x, b.box_size.y, b.box_size.z};
    int long_ax = 2;
    if (b.cyl_r <= 0) {
      long_ax = 0;
      if (L[1] > L[long_ax]) long_ax = 1;
      if (L[2] > L[long_ax]) long_ax = 2;
    }
    const double L_long = L[long_ax];
    const double L_mid = std::max(L[(long_ax + 1) % 3], L[(long_ax + 2) % 3]);
    if (b.cyl_r > 0 || b.origin != BodyOrigin::primitive || L_long < 3.0 * L_mid) {
      out.push_back(box);
      continue;
    }
    const int a1 = (long_ax + 1) % 3, a2 = (long_ax + 2) % 3;
    const double h1 = L[a1] * 0.5, h2 = L[a2] * 0.5;
    const double half = L_long * 0.5;
    const int n = std::max(1, static_cast<int>(std::ceil(L_long / 5.0)));
    const double step = L_long / n;
    // Every point of a slice's slab lies within delta of a grid point, and distance is 1-Lipschitz.
    const double delta = std::sqrt((step * 0.5) * (step * 0.5) + (h1 / 8.0) * (h1 / 8.0) +
                                   (h2 / 8.0) * (h2 / 8.0));
    const double need_sd = rad - eps - delta;
    std::vector<const Equip*> near;
    for (auto& e : equip)
      if (box_sep(box, e.box) <= std::max(0.0, need_sd)) near.push_back(&e);
    auto free_at = [&](double t) {
      for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) {
          double c[3];
          c[long_ax] = t;
          c[a1] = -h1 + 2 * h1 * i / 8.0;
          c[a2] = -h2 + 2 * h2 * j / 8.0;
          const Vec3 w = inst->xform.apply(Vec3{c[0], c[1], c[2]});
          bool ok = true;
          for (const Equip* e : near) {
            if (equip_sdf(*e, w) < need_sd) {
              ok = false;
              break;
            }
          }
          if (ok) return true;
        }
      }
      return false;
    };
    std::vector<double> ts(static_cast<size_t>(n) + 1);
    std::vector<char> fr(static_cast<size_t>(n) + 1);
    for (int k = 0; k <= n; ++k) {
      ts[static_cast<size_t>(k)] = -half + step * k;
      fr[static_cast<size_t>(k)] = free_at(ts[static_cast<size_t>(k)]) ? 1 : 0;
    }
    for (int k = 0; k <= n;) {
      if (!fr[static_cast<size_t>(k)]) {
        ++k;
        continue;
      }
      int j = k;
      while (j + 1 <= n && fr[static_cast<size_t>(j + 1)]) ++j;
      const double lo = std::max(-half, ts[static_cast<size_t>(k)] - step * 0.5);
      const double hi = std::min(half, ts[static_cast<size_t>(j)] + step * 0.5);
      double lo3[3] = {-L[0] * 0.5, -L[1] * 0.5, -L[2] * 0.5};
      double hi3[3] = {L[0] * 0.5, L[1] * 0.5, L[2] * 0.5};
      lo3[long_ax] = lo;
      hi3[long_ax] = hi;
      Aabb isl;
      for (int m = 0; m < 8; ++m)
        isl.expand(inst->xform.apply(Vec3{m & 1 ? hi3[0] : lo3[0], m & 2 ? hi3[1] : lo3[1],
                                          m & 4 ? hi3[2] : lo3[2]}));
      out.push_back(isl);
      k = j + 1;
    }
  }
  return out;
}

uint64_t fnv(uint64_t h, const void* p, size_t n) {
  const unsigned char* c = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= c[i];
    h *= 1099511628211ULL;
  }
  return h;
}

// What the scene reads: each instance's frame, body shape, BRep and prefer flag (a BRep by its
// size: bodies are not edited in place). Order-free sum, so map iteration order does not matter.
// Runs never enter.
uint64_t scene_fp(const Document& d) {
  uint64_t sum = static_cast<uint64_t>(d.instances.size()) * 0x9E3779B97F4A7C15ULL;
  for (auto& kv : d.instances) {
    const Instance& inst = kv.second;
    uint64_t h = 1469598103934665603ULL;
    h = fnv(h, inst.id.data(), inst.id.size() + 1);
    h = fnv(h, inst.body_id.data(), inst.body_id.size() + 1);
    h = fnv(h, inst.xform.r, sizeof inst.xform.r);
    h = fnv(h, &inst.xform.t, sizeof inst.xform.t);
    auto b = d.bodies.find(inst.body_id);
    if (b != d.bodies.end()) {
      h = fnv(h, &b->second.box_size, sizeof b->second.box_size);
      h = fnv(h, &b->second.cyl_r, sizeof b->second.cyl_r);
      const int o = static_cast<int>(b->second.origin);
      h = fnv(h, &o, sizeof o);
    }
    auto br = d.brep.find(inst.body_id);
    const uint64_t nb = br == d.brep.end() ? 0 : static_cast<uint64_t>(br->second.size());
    h = fnv(h, &nb, sizeof nb);
    const char pref = is_prefer_corridor(d, inst) ? '1' : '0';
    h = fnv(h, &pref, 1);
    sum += h;
  }
  return sum;
}

struct SceneMemo {
  const Document* d = nullptr;
  uint64_t fp = 0;
  Scene scene;
  std::map<std::tuple<double, double, double>, std::vector<Aabb>> islands;  // (od, fill limit, eps)
};
thread_local SceneMemo g_scene_memo;

SceneMemo& scene_memo(const Document& d) {
  const uint64_t fp = scene_fp(d);
  SceneMemo& m = g_scene_memo;
  if (m.d != &d || m.fp != fp) {
    m.d = &d;
    m.fp = fp;
    m.scene = scene_compute(d);
    m.islands.clear();
  }
  return m;
}

// ---- wrap: the shortest detour across the port axis around prisms ----

using P2 = std::array<double, 2>;
using Oct = std::array<P2, 8>;

// Inscribed in the rounded rectangle (the prism grown by r), counter-clockwise.
Oct octagon(P2 lo, P2 hi, double r) {
  const double y0 = lo[0], z0 = lo[1], y1 = hi[0], z1 = hi[1];
  return {P2{y0, z0 - r}, P2{y1, z0 - r}, P2{y1 + r, z0}, P2{y1 + r, z1},
          P2{y1, z1 + r}, P2{y0, z1 + r}, P2{y0 - r, z1}, P2{y0 - r, z0}};
}

bool inside_strict(const Oct& poly, P2 q) {
  for (int i = 0; i < 8; ++i) {
    const P2 a = poly[static_cast<size_t>(i)], b = poly[static_cast<size_t>((i + 1) % 8)];
    const double L = std::hypot(b[0] - a[0], b[1] - a[1]);
    if (L < 1e-12) continue;
    const double cr = (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]);
    if (cr <= 1e-7 * L) return false;
  }
  return true;
}

// Cyrus–Beck against the polygon shrunk by 1e-7: grazing an edge is not blocked.
bool seg_blocked(const Oct& poly, P2 p, P2 q) {
  double t0 = 0, t1 = 1;
  const double d0 = q[0] - p[0], d1 = q[1] - p[1];
  for (int i = 0; i < 8; ++i) {
    const P2 a = poly[static_cast<size_t>(i)], b = poly[static_cast<size_t>((i + 1) % 8)];
    double nx = -(b[1] - a[1]), ny = b[0] - a[0];
    const double L = std::hypot(nx, ny);
    if (L < 1e-12) continue;
    nx /= L;
    ny /= L;
    const double num = (p[0] - a[0]) * nx + (p[1] - a[1]) * ny - 1e-7;
    const double den = d0 * nx + d1 * ny;
    if (std::abs(den) < 1e-15) {
      if (num < 0) return false;
      continue;
    }
    const double t = -num / den;
    if (den > 0) t0 = std::max(t0, t);
    else t1 = std::min(t1, t);
    if (t0 >= t1) return false;
  }
  return t1 - t0 > 1e-9;
}

bool seg_seg(P2 p, P2 q, P2 a, P2 b, P2* x) {
  const double r0 = q[0] - p[0], r1 = q[1] - p[1];
  const double s0 = b[0] - a[0], s1 = b[1] - a[1];
  const double den = r0 * s1 - r1 * s0;
  if (std::abs(den) < 1e-15) return false;
  const double w0 = a[0] - p[0], w1 = a[1] - p[1];
  const double t = (w0 * s1 - w1 * s0) / den;
  const double u = (w0 * r1 - w1 * r0) / den;
  if (t < -1e-12 || t > 1 + 1e-12 || u < -1e-12 || u > 1 + 1e-12) return false;
  *x = P2{p[0] + t * r0, p[1] + t * r1};
  return true;
}

bool free_pt(const std::vector<Oct>& polys, P2 q) {
  for (auto& o : polys)
    if (inside_strict(o, q)) return false;
  return true;
}

// Shortest path from p0 to the rectangle's boundary around the polygons. Interior vertices are
// polygon vertices; the last leg ends at a corner, where an edge enters a polygon, or at the foot
// of a perpendicular from a node.
double shortest_to_rect(P2 p0, P2 lo, P2 hi, const std::vector<Oct>& polys) {
  if (lo[0] <= p0[0] && p0[0] <= hi[0] && lo[1] <= p0[1] && p0[1] <= hi[1]) return 0.0;
  const P2 c00{lo[0], lo[1]}, c10{hi[0], lo[1]}, c11{hi[0], hi[1]}, c01{lo[0], hi[1]};
  const std::array<std::pair<P2, P2>, 4> edges{{{c00, c10}, {c10, c11}, {c11, c01}, {c01, c00}}};
  std::vector<P2> nodes{p0};
  for (auto& o : polys)
    for (auto& v : o)
      if (free_pt(polys, v)) nodes.push_back(v);
  std::vector<P2> tset;
  for (auto& e : edges) {
    tset.push_back(e.first);
    for (auto& o : polys) {
      for (int i = 0; i < 8; ++i) {
        P2 x;
        if (seg_seg(e.first, e.second, o[static_cast<size_t>(i)], o[static_cast<size_t>((i + 1) % 8)],
                    &x))
          tset.push_back(x);
      }
    }
  }
  for (auto& nd : nodes) {
    for (auto& e : edges) {
      const double dx = e.second[0] - e.first[0], dy = e.second[1] - e.first[1];
      const double L2 = dx * dx + dy * dy;
      if (L2 <= 0) continue;
      const double t = ((nd[0] - e.first[0]) * dx + (nd[1] - e.first[1]) * dy) / L2;
      if (0.0 <= t && t <= 1.0) tset.push_back(P2{e.first[0] + t * dx, e.first[1] + t * dy});
    }
  }
  std::vector<P2> allp = nodes;
  const size_t nn = nodes.size();
  for (auto& q : tset)
    if (free_pt(polys, q)) allp.push_back(q);
  if (allp.size() == nn) return kInf;
  std::vector<double> dist(allp.size(), kInf);
  dist[0] = 0;
  using Item = std::pair<double, size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
  pq.push({0.0, 0});
  double best = kInf;
  while (!pq.empty()) {
    const auto [dd, i] = pq.top();
    pq.pop();
    if (dd > dist[i]) continue;
    if (i >= nn) {
      best = std::min(best, dd);
      continue;
    }
    if (dd >= best) break;
    for (size_t j = 1; j < allp.size(); ++j) {
      if (j == i) continue;
      const double nd = dd + std::hypot(allp[i][0] - allp[j][0], allp[i][1] - allp[j][1]);
      if (nd >= dist[j] || nd >= best) continue;
      bool blocked = false;
      for (auto& o : polys) {
        if (seg_blocked(o, allp[i], allp[j])) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;
      dist[j] = nd;
      pq.push({nd, j});
    }
  }
  return best;
}

// Arc length to move D across the axis: sin(heading) ≤ sin(s/R) until the turn is square.
double lateral(double D, double R) {
  if (D <= 0) return 0.0;
  return D <= R ? R * std::acos(std::max(-1.0, 1.0 - D / R)) : D + R * (kPi / 2.0 - 1.0);
}

// A box beside the straight whose far face ends before the path can turn square to it: the path
// must overshoot and come back.
double window_lb(Vec3 p, Vec3 a, double R, double l0, const Aabb& box) {
  const double rho = line_aabb_dist(p, a, box);
  double xmax = -1e300;
  for (int k = 0; k < 8; ++k) {
    const Vec3 c{(k & 1) ? box.mx.x : box.mn.x, (k & 2) ? box.mx.y : box.mn.y,
                 (k & 4) ? box.mx.z : box.mn.z};
    xmax = std::max(xmax, (c - p).dot(a));
  }
  const double u_hi = xmax - l0;
  const double u_hat = rho < R ? std::sqrt(std::max(0.0, rho * (2 * R - rho))) : R;
  if (0 <= u_hi && u_hi < u_hat) return l0 + R * (kPi / 2.0 + std::acos(std::min(1.0, u_hi / R)));
  return 0.0;
}

// A port on a world axis: every point within the budget stays in an axial range; prisms that span
// it are walls across the plane, so the path's shadow in the plane must walk around them.
bool wrap_lb(Vec3 p, Vec3 a, double R, double l0, double r_oct, double budget, const Aabb& target,
             const std::vector<Aabb>& prisms, double* lb, double* D, int* n) {
  int k = 0;
  for (int i = 1; i < 3; ++i)
    if (std::abs(comp(a, i)) > std::abs(comp(a, k))) k = i;
  if (std::abs(std::abs(comp(a, k)) - 1) > 1e-9) return false;
  const double sgn = comp(a, k) > 0 ? 1.0 : -1.0;
  const double u_min = std::min(0.0, 2 * l0 + kPi * R - budget) - 1.0, u_max = budget + 1.0;
  const double w0 = comp(p, k) + sgn * u_min, w1 = comp(p, k) + sgn * u_max;
  const double lo_ax = std::min(w0, w1), hi_ax = std::max(w0, w1);
  const int m0 = k == 0 ? 1 : 0, m1 = k == 2 ? 1 : 2;
  std::vector<Oct> polys;
  if (r_oct > 1e-9) {
    for (auto& b : prisms)
      if (comp(b.mn, k) <= lo_ax && comp(b.mx, k) >= hi_ax)
        polys.push_back(octagon(P2{comp(b.mn, m0), comp(b.mn, m1)}, P2{comp(b.mx, m0), comp(b.mx, m1)},
                                r_oct));
  }
  const P2 p0{comp(p, m0), comp(p, m1)};
  if (!free_pt(polys, p0)) return false;
  *D = shortest_to_rect(p0, P2{comp(target.mn, m0), comp(target.mn, m1)},
                        P2{comp(target.mx, m0), comp(target.mx, m1)}, polys);
  *lb = std::isinf(*D) ? kInf : l0 + lateral(*D, R);
  *n = static_cast<int>(polys.size());
  return true;
}

EndBound end_bound(const RulePack& pack, const Spec& spec, Vec3 p, Vec3 axis,
                   const std::vector<Aabb>& targets, const std::vector<Aabb>& prisms, double budget,
                   std::vector<double>* each = nullptr) {
  axis = axis.normalized();
  const double eps = pack.eps_mm;
  const double R = spec.r_min_mm - eps;         // an arc passes C-BEND at radius + eps ≥ r_min
  const double l0p = 2 * spec.od_mm - eps;      // C-STRAIGHT after its fillet room
  const double Kx = (kMaxSegs - 1) * kJointRad;  // free joints turn the heading this much at most
  const double l0 = l0p - R * Kx;               // ... folded into a shorter straight
  const double sag = spec.r_min_mm * (1 / std::cos(kKinkRad / 2) - 1);  // kink vs its fillet
  const double delta = sag + budget * std::asin(kAxisSin) + l0p * Kx + 1e-6 + 1e-4 +
                       kMaxSegs * kJoinGapMm + kJoinGapMm;
  const double r_oct = spec.od_mm / 2 - eps - delta;
  // The wrap detour is the dear term: a visibility graph over every prism that spans the port's axial range,
  // built per target. It only raises a bound, so a target whose bound is already past the budget stays past it,
  // and when some other target is within the budget it cannot be the nearest. Such targets wait: the wrap is
  // asked for them only when nothing within the budget is left, and then for all of them, so the nearest
  // target, its bound and its term are the same as when every wrap is asked at once. (Their entries of `each`
  // hold the bound before the wrap; they are past the budget either way, which is all clip_unsat reads of them.)
  const size_t base_each = each ? each->size() : 0;
  std::vector<EndBound> ones(targets.size());
  std::vector<char> waits(targets.size(), 0);
  auto wrapped = [&](int i, EndBound* one) {
    Aabb box = targets[static_cast<size_t>(i)];
    box.mn = box.mn - Vec3{delta, delta, delta};
    box.mx = box.mx + Vec3{delta, delta, delta};
    double wl = 0, D = 0;
    int n = 0;
    if (wrap_lb(p, axis, R, l0, r_oct, budget, box, prisms, &wl, &D, &n) && wl > one->lb) {
      one->lb = wl;
      one->term = "wrap";
      one->wrap_d = D;
      one->wrap_n = n;
    }
  };
  EndBound best;
  for (int i = 0; i < static_cast<int>(targets.size()); ++i) {
    Aabb box = targets[static_cast<size_t>(i)];
    box.mn = box.mn - Vec3{delta, delta, delta};
    box.mx = box.mx + Vec3{delta, delta, delta};
    const BendLb base = bend_lower_bound_box(p, axis, R, l0, box);
    EndBound one;
    one.lb = base.lb;
    one.term = base.term;
    one.box = i;
    if (std::strcmp(base.term, "axis") != 0) {
      const double w = window_lb(p, axis, R, l0, box);
      if (w > one.lb) {
        one.lb = w;
        one.term = "window";
      }
      if (one.lb > budget) waits[static_cast<size_t>(i)] = 1;
      else wrapped(i, &one);
    }
    ones[static_cast<size_t>(i)] = one;
    if (each) each->push_back(one.lb);
    if (best.box < 0 || one.lb < best.lb) best = one;
  }
  if (!(best.lb <= budget)) {
    best = EndBound();
    for (int i = 0; i < static_cast<int>(targets.size()); ++i) {
      EndBound& one = ones[static_cast<size_t>(i)];
      if (waits[static_cast<size_t>(i)]) {
        wrapped(i, &one);
        if (each) (*each)[base_each + static_cast<size_t>(i)] = one.lb;
      }
      if (best.box < 0 || one.lb < best.lb) best = one;
    }
  }
  if (std::isinf(best.lb)) best.lb = 1e300;
  return best;
}

// True when an island marked in `to` is reached from one marked in `seen` through islands at most
// `hop` apart.
bool islands_join(const std::vector<Aabb>& isl, std::vector<char> seen, const std::vector<char>& to,
                  double hop) {
  std::vector<int> q;
  for (int i = 0; i < static_cast<int>(isl.size()); ++i)
    if (seen[static_cast<size_t>(i)]) q.push_back(i);
  for (size_t qi = 0; qi < q.size(); ++qi) {
    const int i = q[qi];
    if (to[static_cast<size_t>(i)]) return true;
    for (int j = 0; j < static_cast<int>(isl.size()); ++j) {
      if (seen[static_cast<size_t>(j)]) continue;
      if (box_sep(isl[static_cast<size_t>(i)], isl[static_cast<size_t>(j)]) <= hop) {
        seen[static_cast<size_t>(j)] = 1;
        q.push_back(j);
      }
    }
  }
  return false;
}

}  // namespace

std::vector<Aabb> clip_superset_islands(const Document& d, const RulePack& pack, const Spec& spec) {
  SceneMemo& m = scene_memo(d);
  const double limit = spec.fill_max < 1.0 ? spec.fill_max : pack.tray_fill_max;
  const auto key = std::make_tuple(spec.od_mm, limit, pack.eps_mm);
  auto it = m.islands.find(key);
  if (it != m.islands.end()) return it->second;
  auto out = superset_compute(d, pack, spec, m.scene.equip);
  m.islands[key] = out;
  return out;
}

EndBound clip_end_bound(const Document& d, const RulePack& pack, const Spec& spec, Vec3 p, Vec3 axis,
                        const std::vector<Aabb>& targets) {
  const double budget = pack.clip_span(SolverKind::cable) + pack.clip_end_mm + 2 * pack.eps_mm;
  return end_bound(pack, spec, p, axis, targets, scene_memo(d).scene.prisms, budget);
}

// C-CLIP exempts clip_end + eps at each end and allows span + eps unsupported; support lies in a
// superset island. So the first support is at most budget along the run from its port, and
// consecutive supports at most span + eps apart; chords add kGapSlack. A cable's first support
// lies in an island its end bound reaches within budget, its last in one the other end's bound
// reaches, and hops join the two.
ClipUnsat clip_unsat(const Document& d, const RulePack& pack, const Spec& spec, Vec3 pa, Vec3 axa,
                     Vec3 pb, Vec3 axb) {
  ClipUnsat o;
  const bool pipe = spec.solver == SolverKind::pipe || is_pipe_system(spec.sys);  // as solve_candidates
  const double S = pack.clip_span(pipe ? SolverKind::pipe : SolverKind::cable);
  const double E = pack.clip_end_mm, eps = pack.eps_mm;
  o.budget = S + E + 2 * eps;
  if ((pb - pa).length() <= 2 * E + S + 3 * eps + kGapSlack) return o;
  const std::vector<Aabb> isl = clip_superset_islands(d, pack, spec);
  if (isl.empty()) {
    o.why = "no_usable_tray";
    return o;
  }
  const size_t n = isl.size();
  std::vector<char> start(n, 0), goal(n, 0);
  for (size_t i = 0; i < n; ++i) {
    start[i] = pt_box(pa, isl[i]) <= o.budget + kGapSlack;
    goal[i] = pt_box(pb, isl[i]) <= o.budget + kGapSlack;
  }
  if (std::find(start.begin(), start.end(), 1) == start.end()) {
    o.why = "a_port";
    return o;
  }
  if (std::find(goal.begin(), goal.end(), 1) == goal.end()) {
    o.why = "b_port";
    return o;
  }
  const double hop = S + eps + kGapSlack;
  if (!islands_join(isl, start, goal, hop)) {
    o.why = "tray_gap";
    return o;
  }
  if (pipe) return o;
  const std::vector<Aabb>& prisms = scene_memo(d).scene.prisms;
  std::vector<double> lb_a, lb_b;
  o.a = end_bound(pack, spec, pa, axa, isl, prisms, o.budget, &lb_a);
  o.b = end_bound(pack, spec, pb, axb, isl, prisms, o.budget, &lb_b);
  if (o.a.lb > o.budget) {
    o.why = "bend_a";
  } else if (o.b.lb > o.budget) {
    o.why = "bend_b";
  } else {
    // An island stops being an end only when its bound is past budget, as for bend_a/bend_b: a bound
    // that is not a number proves nothing.
    for (size_t i = 0; i < n; ++i) {
      start[i] = !(lb_a[i] > o.budget);
      goal[i] = !(lb_b[i] > o.budget);
    }
    if (!islands_join(isl, start, goal, hop)) o.why = "bend_gap";
  }
  return o;
}

StubClash stub_clash(const Document& d, const RulePack& pack, const Spec& spec, Vec3 pa, Vec3 axa,
                     Vec3 pb, Vec3 axb) {
  StubClash o;
  const bool pipe = spec.solver == SolverKind::pipe || is_pipe_system(spec.sys);  // as solve_candidates
  const double eps = pack.eps_mm;
  const double L = 2.0 * spec.od_mm - eps;
  // C-STRAIGHT: a pipe stub leans up to pipe_ortho_deg + 1e-6 deg, a cable stub asin(kAxisSin).
  const double lean = pipe ? (pack.pipe_ortho_deg + 1e-6) * kPi / 180.0 : std::asin(kAxisSin);
  o.limit = spec.od_mm * 0.5 - eps;
  // The port end's gap, plus 1e-6 for the axis's unit length and OCCT's distance tolerance.
  o.reach = kJoinGapMm + 1e-6;
  if (!(L > 0) || !(o.limit > 0) || !(lean < 0.5 * kPi)) return o;
  // At arc length s the stub is at s·w, w within lean of the axis: inside the box of axial
  // [s cos lean, s] and lateral ±s sin lean (the port point at s = 0). Every solid here is convex,
  // so its signed distance peaks at a corner; it is 1-Lipschitz, so the gap adds at most reach.
  const std::vector<Equip>& equip = scene_memo(d).scene.equip;
  for (int side = 0; side < 2; ++side) {
    const Vec3 p = side == 0 ? pa : pb;
    const Vec3 u = (side == 0 ? axa : axb).normalized();
    const double ux = std::abs(u.x), uy = std::abs(u.y), uz = std::abs(u.z);
    const Vec3 w0 = (ux <= uy && ux <= uz) ? Vec3{1, 0, 0} : (uy <= uz ? Vec3{0, 1, 0} : Vec3{0, 0, 1});
    const Vec3 e1 = u.cross(w0).normalized(), e2 = u.cross(e1);
    for (const double s : {0.0, L}) {
      std::array<Vec3, 8> corner;
      for (int i = 0; i < 8; ++i) {
        const double ax = (i & 1) ? s : s * std::cos(lean);
        const double b = (i & 2) ? s * std::sin(lean) : -s * std::sin(lean);
        const double c = (i & 4) ? s * std::sin(lean) : -s * std::sin(lean);
        corner[static_cast<size_t>(i)] = p + u * ax + e1 * b + e2 * c;
      }
      const Equip* best = nullptr;
      double best_sd = kInf;
      for (auto& e : equip) {
        double sd = -kInf;
        for (const Vec3& q : corner) sd = std::max(sd, equip_sdf(e, q));
        if (!(sd + o.reach < o.limit)) continue;
        if (!best || sd < best_sd || (sd == best_sd && e.id < best->id)) {
          best = &e;
          best_sd = sd;
        }
      }
      if (best) {
        o.port = side == 0 ? "a" : "b";
        o.at_port = s == 0.0;
        o.inst = best->id;
        o.sd = best_sd;
        return o;
      }
    }
  }
  return o;
}

}  // namespace obrussa
