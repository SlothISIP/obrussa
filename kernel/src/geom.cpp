#include "obrussa/geom.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace obrussa {
namespace {

double cl01(double t) { return clampd(t, 0, 1); }

}  // namespace

double segment_segment_dist(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2) {
  Vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
  double a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r);
  double s, t;
  if (a <= kEpsGeom && e <= kEpsGeom) return (p1 - p2).length();
  if (a <= kEpsGeom) {
    s = 0;
    t = cl01(f / e);
  } else {
    double c = d1.dot(r);
    if (e <= kEpsGeom) {
      t = 0;
      s = cl01(-c / a);
    } else {
      double b = d1.dot(d2);
      double denom = a * e - b * b;
      s = denom != 0 ? cl01((b * f - c * e) / denom) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = cl01(-c / a);
      } else if (t > 1) {
        t = 1;
        s = cl01((b - c) / a);
      }
    }
  }
  Vec3 c1 = p1 + d1 * s, c2 = p2 + d2 * t;
  return (c1 - c2).length();
}

double capsule_surface_dist(Vec3 a0, Vec3 a1, double ra, Vec3 b0, Vec3 b1, double rb) {
  return segment_segment_dist(a0, a1, b0, b1) - ra - rb;
}

double segment_aabb_dist(Vec3 a, Vec3 b, Aabb box) {
  // Closest approach: sample + clamp endpoints into box then to segment.
  auto point_aabb = [&](Vec3 p) {
    Vec3 q{clampd(p.x, box.mn.x, box.mx.x), clampd(p.y, box.mn.y, box.mx.y),
           clampd(p.z, box.mn.z, box.mx.z)};
    return (p - q).length();
  };
  double best = std::min(point_aabb(a), point_aabb(b));
  Vec3 d = b - a;
  int n = 16;
  for (int i = 1; i < n; ++i) {
    double t = i / static_cast<double>(n);
    best = std::min(best, point_aabb(a + d * t));
  }
  return best;
}

bool segment_intersects_aabb(Vec3 a, Vec3 b, Aabb box, double inflate) {
  Aabb e = box;
  e.mn = e.mn - Vec3{inflate, inflate, inflate};
  e.mx = e.mx + Vec3{inflate, inflate, inflate};
  return segment_aabb_dist(a, b, e) <= kEpsGeom;
}

double circumradius(Vec3 a, Vec3 b, Vec3 c) {
  Vec3 ab = b - a, ac = c - a;
  Vec3 n = ab.cross(ac);
  double n2 = n.length2();
  if (n2 < kEpsGeom) return 1e9;  // collinear → infinite R
  double ab2 = ab.length2(), ac2 = ac.length2();
  Vec3 num = (n.cross(ab) * ac2 + ac.cross(n) * ab2) / (2 * n2);
  return num.length();
}

double slope_of(Vec3 a, Vec3 b) {
  double dz = b.z - a.z;
  double h = std::hypot(b.x - a.x, b.y - a.y);
  if (h < 1e-6) return dz < 0 ? 1e9 : (dz > 0 ? -1e9 : 1e9);  // vertical: ok if not up
  return -dz / h;
}

double angle_to_xyz_deg(Vec3 dir) {
  Vec3 u = dir.normalized();
  double ax = std::abs(u.x), ay = std::abs(u.y), az = std::abs(u.z);
  double m = std::max({ax, ay, az});
  if (m < kEpsGeom) return 90;
  Vec3 axis = ax == m ? Vec3{u.x > 0 ? 1.0 : -1.0, 0.0, 0.0}
                      : ay == m ? Vec3{0.0, u.y > 0 ? 1.0 : -1.0, 0.0}
                                : Vec3{0.0, 0.0, u.z > 0 ? 1.0 : -1.0};
  double c = clampd(u.dot(axis), -1, 1);
  return std::acos(c) * 180.0 / kPi;
}

double cell_size_mm(double c_min, double r_min, double od, double lo, double hi) {
  double c = std::min({c_min / 2.0, r_min / 4.0, od / 2.0});
  return clampd(c, lo, hi);
}

void tint_sys(TessMesh* m, SystemKind k) {
  if (m) m->color = system_rgb(k);
}

Vec3 fillet_arc_center(Vec3 p0, Vec3 u_in, Vec3 v_out, double r) {
  Vec3 u = u_in.normalized(), v = v_out.normalized();
  Vec3 n = u.cross(v);
  if (n.length2() < kEpsGeom || r <= 0) return p0;
  return p0 + n.cross(u).normalized() * r;
}

namespace {

void push_seg(std::vector<Segment>* out, SegmentKind k, Vec3 a, Vec3 b, double R, Vec3 c) {
  if ((b - a).length2() < 1e-16) return;
  Segment s;
  s.kind = k;
  s.a = a;
  s.b = b;
  s.radius = R;
  s.arc_center = c;
  s.i = static_cast<int>(out->size());
  out->push_back(s);
}

Vec3 rot_axis(Vec3 v, Vec3 axis, double ang) {
  Vec3 k = axis.normalized();
  double c = std::cos(ang), s = std::sin(ang);
  return v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c));
}

// A Cornu transition (κ = s/A², A² = Lc·R) drawn as an arc spline: kCornuArcs arcs of length
// h = Lc/kCornuArcs, arc k with the clothoid's curvature at its middle, (k+0.5)h/A². Each arc starts
// on the previous arc's end tangent, so the spline is C¹, turns Σκh = Lc/(2R) exactly, and its
// largest curvature is 5/(6R) < 1/R.
constexpr int kCornuArcs = 3;
// Below this a transition is not drawn: the corner is a plain r_min fillet.
constexpr double kCornuMinLc = 0.5;
// A circle part shorter than this (rad) is folded into the transitions (Lc = αR). Its tangent
// would be noise next to the verifier's joint tolerance.
constexpr double kCornuMinCircle = 1e-4;

struct CornuPt {
  double x = 0, y = 0, th = 0;  // local frame: x along the incoming line, y toward the turn
  double kap = 0;               // curvature of the arc that ends here (0 at the start)
};

void cornu_spline(double A, double Lc, CornuPt* p) {
  const double h = Lc / kCornuArcs;
  p[0] = CornuPt{};
  for (int k = 0; k < kCornuArcs; ++k) {
    const double kap = (k + 0.5) * h / (A * A), ph = kap * h;
    const double chord = 2.0 * std::sin(0.5 * ph) / kap, mid = p[k].th + 0.5 * ph;
    p[k + 1] = CornuPt{p[k].x + chord * std::cos(mid), p[k].y + chord * std::sin(mid),
                       p[k].th + ph, kap};
  }
}

// The transition length actually drawn for a corner of angle alpha.
double cornu_Lc(double R, double Lc, double alpha) {
  if (Lc < kCornuMinLc) return 0;
  return alpha - Lc / R < kCornuMinCircle ? alpha * R : Lc;
}

}  // namespace

double cornu_T(double R, double Lc, double alpha) {
  const double half = 0.5 * alpha;
  Lc = cornu_Lc(R, Lc, alpha);
  if (Lc <= 0) return R * std::tan(half);
  CornuPt sp[kCornuArcs + 1];
  cornu_spline(std::sqrt(Lc * R), Lc, sp);
  const CornuPt& e = sp[kCornuArcs];
  const double p = e.y - R * (1.0 - std::cos(e.th));
  return (R + p) * std::tan(half) + e.x - R * std::sin(e.th);
}

namespace {

// Corners below this angle (rad) are left as line–line joints. Their r_min fillet is reserved
// in the fit (T) but not drawn: an arc that short has no usable tangent.
constexpr double kFilletMinRad = 1e-4;

// The spline in the frame (o, x, y). Reversed: from its end back to o.
void emit_cornu_spline(std::vector<Segment>* out, Vec3 o, Vec3 x, Vec3 y, const CornuPt* sp,
                       bool reversed) {
  auto at = [&](double lx, double ly) { return o + x * lx + y * ly; };
  for (int i = 0; i < kCornuArcs; ++i) {
    const int k = reversed ? kCornuArcs - 1 - i : i;
    const CornuPt &p0 = sp[k], &p1 = sp[k + 1];
    const double r = 1.0 / p1.kap;
    const Vec3 c = at(p0.x - std::sin(p0.th) * r, p0.y + std::cos(p0.th) * r);
    const Vec3 a = at(p0.x, p0.y), b = at(p1.x, p1.y);
    if (reversed) push_seg(out, SegmentKind::arc, b, a, r, c);
    else push_seg(out, SegmentKind::arc, a, b, r, c);
  }
}

void emit_cornu_corner(std::vector<Segment>* out, Vec3 pi, Vec3 u, Vec3 v, double R, double Lc,
                       Vec3* cursor) {
  double alpha = std::acos(clampd(u.dot(v), -1, 1));
  Vec3 n = u.cross(v);
  if (n.length2() < kEpsGeom || R <= 0) return;
  n = n.normalized();
  Lc = cornu_Lc(R, Lc, alpha);
  double T = cornu_T(R, Lc, alpha);
  Vec3 ts = pi - u * T;
  Vec3 tsp = pi + v * T;
  if ((*cursor - ts).length2() > 1e-12) push_seg(out, SegmentKind::line, *cursor, ts, 0, {});
  if (Lc <= 0) {
    push_seg(out, SegmentKind::arc, ts, tsp, R, fillet_arc_center(ts, u, v, R));
    *cursor = tsp;
    return;
  }
  CornuPt sp[kCornuArcs + 1];
  cornu_spline(std::sqrt(Lc * R), Lc, sp);
  const CornuPt& e = sp[kCornuArcs];
  const Vec3 yin = n.cross(u).normalized(), yout = n.cross(v).normalized();
  emit_cornu_spline(out, ts, u, yin, sp, false);
  // The circle runs from the entry spline's end to the exit spline's end, both drawn exactly.
  const Vec3 sc = ts + u * e.x + yin * e.y;
  const Vec3 cs = tsp - v * e.x + yout * e.y;
  if (alpha - Lc / R >= kCornuMinCircle) {  // same test as cornu_Lc: not folded
    const Vec3 ctr = ts + u * (e.x - R * std::sin(e.th)) + yin * (e.y + R * std::cos(e.th));
    push_seg(out, SegmentKind::arc, sc, cs, R, ctr);
  }
  emit_cornu_spline(out, tsp, v * -1.0, yout, sp, true);
  *cursor = tsp;
}

}  // namespace

bool fit_line_arc(const std::vector<Vec3>& pts_in, double r_min, std::vector<Segment>* out,
                  double end_reserve) {
  if (!out || r_min <= 0) return false;
  out->clear();
  std::vector<Vec3> pts;
  for (auto& p : pts_in)
    if (pts.empty() || (p - pts.back()).length2() > 1e-12) pts.push_back(p);
  if (pts.size() < 2) return false;
  std::vector<Vec3> simp;
  simp.push_back(pts.front());
  for (size_t i = 1; i + 1 < pts.size(); ++i) {
    Vec3 u = pts[i] - simp.back();
    Vec3 v = pts[i + 1] - pts[i];
    if (u.length2() < 1e-16 || v.length2() < 1e-16) continue;
    double c = clampd(u.normalized().dot(v.normalized()), -1, 1);
    if (std::acos(c) < 0.02) continue;
    simp.push_back(pts[i]);
  }
  simp.push_back(pts.back());
  if (simp.size() < 3) {
    push_seg(out, SegmentKind::line, simp.front(), simp.back(), 0, {});
    return !out->empty();
  }
  const size_t n = simp.size();
  std::vector<double> ang(n, 0), Lc(n, 0), T(n, 0);
  for (size_t i = 1; i + 1 < n; ++i) {
    Vec3 u = (simp[i] - simp[i - 1]).normalized();
    Vec3 v = (simp[i + 1] - simp[i]).normalized();
    ang[i] = std::acos(clampd(u.dot(v), -1, 1));
    if (ang[i] < 0.02) continue;
    Lc[i] = std::min(r_min, ang[i] * r_min);
  }
  // A corner below 0.02 gets no transition (Lc = 0) but its r_min fillet still needs room: the
  // verifier only lets a line–line joint through if that fillet fits.
  auto recompute_T = [&] {
    for (size_t i = 1; i + 1 < n; ++i) T[i] = cornu_T(r_min, Lc[i], ang[i]);
  };
  recompute_T();
  auto room = [&](size_t e, double L) {
    const bool end = e == 0 || e + 2 == n;
    return end && end_reserve > 0 ? std::min(L * 0.999, L - end_reserve) : L * 0.999;
  };
  for (int pass = 0; pass < 16; ++pass) {
    bool overflow = false;
    for (size_t e = 0; e + 1 < n; ++e) {
      double L = (simp[e + 1] - simp[e]).length();
      if (T[e] + T[e + 1] <= room(e, L)) continue;
      overflow = true;
      if (Lc[e] <= 1e-9 && Lc[e + 1] <= 1e-9) {
        out->clear();
        return false;
      }
      Lc[e] *= 0.5;
      Lc[e + 1] *= 0.5;
      if (Lc[e] < 0.5) Lc[e] = 0;
      if (Lc[e + 1] < 0.5) Lc[e + 1] = 0;
    }
    recompute_T();
    if (!overflow) break;
    if (pass == 15) {
      for (size_t i = 0; i < n; ++i) Lc[i] = 0;
      recompute_T();
      for (size_t e = 0; e + 1 < n; ++e) {
        if (T[e] + T[e + 1] > room(e, (simp[e + 1] - simp[e]).length())) {
          out->clear();
          return false;
        }
      }
    }
  }
  Vec3 cursor = simp[0];
  for (size_t i = 1; i + 1 < n; ++i) {
    Vec3 u = (simp[i] - simp[i - 1]).normalized();
    Vec3 v = (simp[i + 1] - simp[i]).normalized();
    if (ang[i] < kFilletMinRad) {
      if ((simp[i] - cursor).length2() > 1e-12)
        push_seg(out, SegmentKind::line, cursor, simp[i], 0, {});
      cursor = simp[i];
      continue;
    }
    emit_cornu_corner(out, simp[i], u, v, r_min, Lc[i], &cursor);
  }
  if ((simp.back() - cursor).length2() > 1e-12)
    push_seg(out, SegmentKind::line, cursor, simp.back(), 0, {});
  return !out->empty();
}

bool fit_pure_arc(const std::vector<Vec3>& pts_in, double r_min, std::vector<Segment>* out) {
  if (!out || r_min <= 0) return false;
  out->clear();
  std::vector<Vec3> pts;
  for (auto& p : pts_in)
    if (pts.empty() || (p - pts.back()).length2() > 1e-12) pts.push_back(p);
  if (pts.size() < 2) return false;
  std::vector<Vec3> simp;
  simp.push_back(pts.front());
  for (size_t i = 1; i + 1 < pts.size(); ++i) {
    Vec3 u = pts[i] - simp.back();
    Vec3 v = pts[i + 1] - pts[i];
    if (u.length2() < 1e-16 || v.length2() < 1e-16) continue;
    double c = clampd(u.normalized().dot(v.normalized()), -1, 1);
    if (std::acos(c) < 0.02) continue;
    simp.push_back(pts[i]);
  }
  simp.push_back(pts.back());
  if (simp.size() < 3) {
    push_seg(out, SegmentKind::line, simp.front(), simp.back(), 0, {});
    return !out->empty();
  }
  const size_t n = simp.size();
  std::vector<double> ang(n, 0), T(n, 0);
  for (size_t i = 1; i + 1 < n; ++i) {
    Vec3 u = (simp[i] - simp[i - 1]).normalized();
    Vec3 v = (simp[i + 1] - simp[i]).normalized();
    ang[i] = std::acos(clampd(u.dot(v), -1, 1));
    T[i] = r_min * std::tan(ang[i] * 0.5);  // below kFilletMinRad: room only, not drawn
  }
  for (size_t e = 0; e + 1 < n; ++e) {
    const double L = (simp[e + 1] - simp[e]).length();
    const double T0 = T[e], T1 = T[e + 1];
    const double def = 0.999 * L - T0 - T1;
    if (def < 0) {
      out->clear();
      return false;
    }
  }
  int expect = 0;
  for (size_t i = 1; i + 1 < n; ++i)
    if (ang[i] >= kFilletMinRad) ++expect;
  Vec3 cursor = simp[0];
  for (size_t i = 1; i + 1 < n; ++i) {
    Vec3 u = (simp[i] - simp[i - 1]).normalized();
    Vec3 v = (simp[i + 1] - simp[i]).normalized();
    if (ang[i] < kFilletMinRad) {
      if ((simp[i] - cursor).length2() > 1e-12)
        push_seg(out, SegmentKind::line, cursor, simp[i], 0, {});
      cursor = simp[i];
      continue;
    }
    emit_cornu_corner(out, simp[i], u, v, r_min, 0, &cursor);
  }
  if ((simp.back() - cursor).length2() > 1e-12)
    push_seg(out, SegmentKind::line, cursor, simp.back(), 0, {});
  int arcs = 0;
  for (auto& s : *out)
    if (s.kind == SegmentKind::arc) ++arcs;
  if (arcs != expect) {
    out->clear();
    return false;
  }
  return !out->empty();
}

TessMesh tess_box(Vec3 size, const Xform& xf, int) {
  Vec3 h = size * 0.5;
  Vec3 p[8];
  for (int i = 0; i < 8; ++i)
    p[i] = xf.apply(Vec3{(i & 1) ? h.x : -h.x, (i & 2) ? h.y : -h.y, (i & 4) ? h.z : -h.z});
  const int faces[6][4] = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1},
                           {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
  TessMesh m;
  auto push = [&](Vec3 a, Vec3 n) {
    m.xyz.push_back(static_cast<float>(a.x));
    m.xyz.push_back(static_cast<float>(a.y));
    m.xyz.push_back(static_cast<float>(a.z));
    m.nrm.push_back(static_cast<float>(n.x));
    m.nrm.push_back(static_cast<float>(n.y));
    m.nrm.push_back(static_cast<float>(n.z));
  };
  for (auto& f : faces) {
    Vec3 n = (p[f[1]] - p[f[0]]).cross(p[f[2]] - p[f[0]]).normalized();
    uint32_t b = static_cast<uint32_t>(m.xyz.size() / 3);
    push(p[f[0]], n);
    push(p[f[1]], n);
    push(p[f[2]], n);
    push(p[f[3]], n);
    m.idx.insert(m.idx.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
  }
  return m;
}

TessMesh tess_cyl(double r, double h, const Xform& xf, int) {
  TessMesh m;
  if (r <= 0 || h <= 0) return m;
  const int n = 16;
  const double z0 = -h * 0.5, z1 = h * 0.5;
  auto push = [&](Vec3 p, Vec3 nrm) {
    m.xyz.push_back(static_cast<float>(p.x));
    m.xyz.push_back(static_cast<float>(p.y));
    m.xyz.push_back(static_cast<float>(p.z));
    m.nrm.push_back(static_cast<float>(nrm.x));
    m.nrm.push_back(static_cast<float>(nrm.y));
    m.nrm.push_back(static_cast<float>(nrm.z));
  };
  for (int i = 0; i < n; ++i) {
    double t0 = 2 * kPi * i / n, t1 = 2 * kPi * (i + 1) / n;
    Vec3 c0{std::cos(t0), std::sin(t0), 0}, c1{std::cos(t1), std::sin(t1), 0};
    Vec3 p00 = xf.apply({r * c0.x, r * c0.y, z0});
    Vec3 p01 = xf.apply({r * c0.x, r * c0.y, z1});
    Vec3 p10 = xf.apply({r * c1.x, r * c1.y, z0});
    Vec3 p11 = xf.apply({r * c1.x, r * c1.y, z1});
    Vec3 ns = xf.apply_vec(c0).normalized();
    Vec3 ne = xf.apply_vec(c1).normalized();
    uint32_t b = static_cast<uint32_t>(m.xyz.size() / 3);
    push(p00, ns);
    push(p01, ns);
    push(p11, ne);
    push(p10, ne);
    m.idx.insert(m.idx.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
  }
  Vec3 nbot = xf.apply_vec({0, 0, -1}).normalized();
  Vec3 ntop = xf.apply_vec({0, 0, 1}).normalized();
  Vec3 bot = xf.apply({0, 0, z0}), top = xf.apply({0, 0, z1});
  for (int i = 0; i < n; ++i) {
    double t0 = 2 * kPi * i / n, t1 = 2 * kPi * (i + 1) / n;
    Vec3 a = xf.apply({r * std::cos(t0), r * std::sin(t0), z0});
    Vec3 b = xf.apply({r * std::cos(t1), r * std::sin(t1), z0});
    uint32_t k = static_cast<uint32_t>(m.xyz.size() / 3);
    push(bot, nbot);
    push(b, nbot);
    push(a, nbot);
    m.idx.insert(m.idx.end(), {k, k + 1, k + 2});
    Vec3 c = xf.apply({r * std::cos(t0), r * std::sin(t0), z1});
    Vec3 d = xf.apply({r * std::cos(t1), r * std::sin(t1), z1});
    k = static_cast<uint32_t>(m.xyz.size() / 3);
    push(top, ntop);
    push(c, ntop);
    push(d, ntop);
    m.idx.insert(m.idx.end(), {k, k + 1, k + 2});
  }
  return m;
}

TessMesh tess_capsule_run(const std::vector<Segment>& segs, double od, int sides) {
  TessMesh m;
  double r = od / 2.0;
  auto ring = [&](Vec3 c, Vec3 dir, std::vector<Vec3>* out) {
    Vec3 u = dir.normalized();
    Vec3 a = std::abs(u.z) < 0.9 ? Vec3{0.0, 0.0, 1.0}.cross(u).normalized()
                                 : Vec3{1.0, 0.0, 0.0}.cross(u).normalized();
    Vec3 b = u.cross(a);
    for (int i = 0; i < sides; ++i) {
      double th = 2 * kPi * i / sides;
      out->push_back(c + a * (r * std::cos(th)) + b * (r * std::sin(th)));
    }
  };
  // Radial normals: the tube shades round instead of flat along its axis.
  auto stitch = [&](const std::vector<Vec3>& a, const std::vector<Vec3>& b, Vec3 ca, Vec3 cb) {
    uint32_t base = static_cast<uint32_t>(m.xyz.size() / 3);
    auto push = [&](Vec3 p, Vec3 c) {
      const Vec3 n = (p - c).normalized();
      m.xyz.push_back(static_cast<float>(p.x));
      m.xyz.push_back(static_cast<float>(p.y));
      m.xyz.push_back(static_cast<float>(p.z));
      m.nrm.push_back(static_cast<float>(n.x));
      m.nrm.push_back(static_cast<float>(n.y));
      m.nrm.push_back(static_cast<float>(n.z));
    };
    for (auto& p : a) push(p, ca);
    for (auto& p : b) push(p, cb);
    int nside = static_cast<int>(a.size());
    for (int i = 0; i < nside; ++i) {
      int j = (i + 1) % nside;
      uint32_t a0 = base + i, a1 = base + j;
      uint32_t b0 = base + nside + i, b1 = base + nside + j;
      m.idx.insert(m.idx.end(), {a0, a1, b1, a0, b1, b0});
    }
  };
  for (auto& s : segs) {
    if ((s.b - s.a).length2() < kEpsGeom) continue;
    std::vector<Vec3> ra, rb;
    ring(s.a, s.b - s.a, &ra);
    ring(s.b, s.b - s.a, &rb);
    stitch(ra, rb, s.a, s.b);
  }
  return m;
}

double path_length_mm(const std::vector<Segment>& segs) {
  double L = 0;
  for (auto& s : segs) L += (s.b - s.a).length();
  return L;
}

namespace {

struct ArcGeom {
  Vec3 c{}, u{}, n{};
  double rho = 0, theta = 0;
};

bool arc_frame(const Segment& s, ArcGeom* g, bool* degenerate) {
  if (s.kind != SegmentKind::arc) {
    if (degenerate) *degenerate = false;
    return false;
  }
  Vec3 u = s.a - s.arc_center;
  Vec3 w = s.b - s.arc_center;
  const double lu = u.length(), lw = w.length();
  const double cross = u.cross(w).length();
  const bool deg = lu < 1e-9 || lw < 1e-9 || cross < 1e-12 * lu * lw ||
                   std::abs(lu - lw) > 1e-6 * std::max(1.0, lu);
  if (degenerate) *degenerate = deg;
  if (deg) return false;
  g->c = s.arc_center;
  g->u = u;
  g->n = u.cross(w).normalized();
  g->rho = lu;
  g->theta = std::atan2(cross, u.dot(w));
  return true;
}

double point_aabb_dist(Vec3 p, Aabb box) {
  Vec3 q{clampd(p.x, box.mn.x, box.mx.x), clampd(p.y, box.mn.y, box.mx.y),
         clampd(p.z, box.mn.z, box.mx.z)};
  return (p - q).length();
}

bool segment_hits_aabb(Vec3 a, Vec3 b, Aabb box, double* t_enter) {
  double t0 = 0, t1 = 1;
  const double av[3] = {a.x, a.y, a.z};
  const double bv[3] = {b.x, b.y, b.z};
  const double mn[3] = {box.mn.x, box.mn.y, box.mn.z};
  const double mx[3] = {box.mx.x, box.mx.y, box.mx.z};
  for (int k = 0; k < 3; ++k) {
    const double d = bv[k] - av[k];
    if (std::abs(d) < 1e-15) {
      if (av[k] < mn[k] || av[k] > mx[k]) return false;
      continue;
    }
    double ta = (mn[k] - av[k]) / d;
    double tb = (mx[k] - av[k]) / d;
    if (ta > tb) std::swap(ta, tb);
    t0 = std::max(t0, ta);
    t1 = std::min(t1, tb);
    if (t0 > t1) return false;
  }
  if (t_enter) *t_enter = t0;
  return true;
}

template <class F>
double golden_min(double lo, double hi, int iters, F f) {
  const double g = (std::sqrt(5.0) - 1.0) / 2.0;
  double x1 = hi - g * (hi - lo);
  double x2 = lo + g * (hi - lo);
  double f1 = f(x1), f2 = f(x2);
  for (int i = 0; i < iters; ++i) {
    if (f1 <= f2) {
      hi = x2;
      x2 = x1;
      f2 = f1;
      x1 = hi - g * (hi - lo);
      f1 = f(x1);
    } else {
      lo = x1;
      x1 = x2;
      f1 = f2;
      x2 = lo + g * (hi - lo);
      f2 = f(x2);
    }
  }
  return std::min(f1, f2);
}

}  // namespace

FitDiag fit_diag(const std::vector<Vec3>& pts_in, double r_min) {
  FitDiag d;
  std::vector<Segment> tmp;
  d.fits = fit_line_arc(pts_in, r_min, &tmp);
  if (r_min <= 0) return d;
  std::vector<Vec3> pts;
  for (auto& p : pts_in)
    if (pts.empty() || (p - pts.back()).length2() > 1e-12) pts.push_back(p);
  if (pts.size() < 2) return d;
  std::vector<Vec3> simp;
  simp.push_back(pts.front());
  for (size_t i = 1; i + 1 < pts.size(); ++i) {
    Vec3 u = pts[i] - simp.back();
    Vec3 v = pts[i + 1] - pts[i];
    if (u.length2() < 1e-16 || v.length2() < 1e-16) continue;
    double c = clampd(u.normalized().dot(v.normalized()), -1, 1);
    if (std::acos(c) < 0.02) continue;
    simp.push_back(pts[i]);
  }
  simp.push_back(pts.back());
  d.n_edge = static_cast<int>(simp.size()) - 1;
  const size_t n = simp.size();
  std::vector<double> ang(n, 0);
  for (size_t i = 1; i + 1 < n; ++i) {
    Vec3 u = (simp[i] - simp[i - 1]).normalized();
    Vec3 v = (simp[i + 1] - simp[i]).normalized();
    ang[i] = std::acos(clampd(u.dot(v), -1, 1));
    if (ang[i] >= 0.02) ++d.n_corner;
  }
  if (n < 3) return d;
  for (size_t e = 0; e + 1 < n; ++e) {
    const double L = (simp[e + 1] - simp[e]).length();
    // A corner below 0.02 still reserves its fillet's room (fit_line_arc, fit_pure_arc).
    auto tang = [&](size_t i) { return r_min * std::tan(ang[i] * 0.5); };
    const double T0 = tang(e), T1 = tang(e + 1);
    const double def = 0.999 * L - T0 - T1;
    if (def < d.deficit) {
      d.deficit = def;
      d.edge = static_cast<int>(e);
      d.L = L;
      d.ang0 = ang[e];
      d.ang1 = ang[e + 1];
      d.T0 = T0;
      d.T1 = T1;
      d.p0 = simp[e];
      d.p1 = simp[e + 1];
    }
  }
  return d;
}

double fit_r_max(const std::vector<Vec3>& pts_in) {
  std::vector<Vec3> pts;
  for (auto& p : pts_in)
    if (pts.empty() || (p - pts.back()).length2() > 1e-12) pts.push_back(p);
  if (pts.size() < 3) return 1e300;
  std::vector<Vec3> simp;
  simp.push_back(pts.front());
  for (size_t i = 1; i + 1 < pts.size(); ++i) {
    Vec3 u = pts[i] - simp.back();
    Vec3 v = pts[i + 1] - pts[i];
    if (u.length2() < 1e-16 || v.length2() < 1e-16) continue;
    double c = clampd(u.normalized().dot(v.normalized()), -1, 1);
    if (std::acos(c) < 0.02) continue;
    simp.push_back(pts[i]);
  }
  simp.push_back(pts.back());
  const size_t n = simp.size();
  if (n < 3) return 1e300;
  std::vector<double> tn(n, 0);
  for (size_t i = 1; i + 1 < n; ++i) {
    Vec3 u = (simp[i] - simp[i - 1]).normalized();
    Vec3 v = (simp[i + 1] - simp[i]).normalized();
    tn[i] = std::tan(std::acos(clampd(u.dot(v), -1, 1)) * 0.5);
  }
  double r = 1e300;
  for (size_t e = 0; e + 1 < n; ++e) {
    const double den = tn[e] + tn[e + 1];
    if (den <= 0) continue;
    r = std::min(r, 0.999 * (simp[e + 1] - simp[e]).length() / den);
  }
  return r;
}

double seg_true_length(const Segment& s, bool* degenerate) {
  ArcGeom g;
  if (arc_frame(s, &g, degenerate)) return g.rho * g.theta;
  return (s.b - s.a).length();
}

Vec3 seg_true_point(const Segment& s, double t) {
  ArcGeom g;
  if (!arc_frame(s, &g, nullptr)) return s.a + (s.b - s.a) * t;
  return g.c + rot_axis(g.u, g.n, t * g.theta);
}

Vec3 seg_true_tangent(const Segment& s, double t) {
  ArcGeom g;
  if (!arc_frame(s, &g, nullptr)) return (s.b - s.a).normalized();
  Vec3 p = g.c + rot_axis(g.u, g.n, t * g.theta);
  return g.n.cross(p - g.c).normalized();
}

double path_true_length_mm(const std::vector<Segment>& segs) {
  double L = 0;
  for (auto& s : segs) L += seg_true_length(s);
  return L;
}

// A run of arcs that turn about one normal is one bend: a Cornu corner is drawn as seven arcs.
int path_bend_count(const std::vector<Segment>& segs) {
  int n = 0;
  bool in_run = false;
  Vec3 run_n{};
  for (size_t i = 0; i < segs.size(); ++i) {
    if (segs[i].kind == SegmentKind::arc) {
      ArcGeom g;
      const bool framed = arc_frame(segs[i], &g, nullptr);
      if (!(framed && in_run && g.n.dot(run_n) > 1.0 - 1e-6)) ++n;
      in_run = framed;
      if (framed) run_n = g.n;
      continue;
    }
    in_run = false;
    if (segs[i].kind == SegmentKind::elbow) {
      ++n;
      continue;
    }
    if (i == 0) continue;
    Vec3 u = segs[i - 1].b - segs[i - 1].a;
    Vec3 v = segs[i].b - segs[i].a;
    double il = u.length(), ol = v.length();
    if (il < 1e-9 || ol < 1e-9) continue;
    if (u.dot(v) < 0.707 * il * ol) ++n;
  }
  return n;
}

double path_score(const std::vector<Segment>& segs, const RulePack& pack) {
  double extra = pack.cable_bend_extra;
  for (auto& s : segs) {
    if (s.kind == SegmentKind::elbow) {
      extra = pack.pipe_elbow_extra;
      break;
    }
  }
  return path_true_length_mm(segs) + extra * path_bend_count(segs);
}

std::vector<Segment> reversed_segs(const std::vector<Segment>& segs) {
  std::vector<Segment> o;
  o.reserve(segs.size());
  for (int i = static_cast<int>(segs.size()) - 1; i >= 0; --i) {
    Segment s = segs[static_cast<size_t>(i)];
    std::swap(s.a, s.b);
    s.i = static_cast<int>(o.size());
    o.push_back(std::move(s));
  }
  return o;
}

double segment_aabb_dist_exact(Vec3 a, Vec3 b, Aabb box) {
  if (segment_hits_aabb(a, b, box, nullptr)) return 0;
  auto f = [&](double t) { return point_aabb_dist(a + (b - a) * t, box); };
  return std::min(golden_min(0.0, 1.0, 100, f), std::min(f(0), f(1)));
}

double seg_true_aabb_dist(const Segment& s, Aabb box) {
  ArcGeom g;
  if (!arc_frame(s, &g, nullptr)) return segment_aabb_dist_exact(s.a, s.b, box);
  int n = 1;
  if (g.rho > 1e-12 && g.theta > 0 && g.rho * (1.0 - std::cos(g.theta * 0.5)) > 0.01) {
    const double half = std::acos(clampd(1.0 - 0.01 / g.rho, -1.0, 1.0));
    if (half > 1e-18) n = std::max(1, static_cast<int>(std::ceil(g.theta / (2.0 * half))));
  }
  double best = 1e300;
  for (int i = 0; i < n; ++i) {
    Vec3 p = seg_true_point(s, i / static_cast<double>(n));
    Vec3 q = seg_true_point(s, (i + 1) / static_cast<double>(n));
    best = std::min(best, segment_aabb_dist_exact(p, q, box));
  }
  return best - 0.01;
}

double line_aabb_dist(Vec3 p, Vec3 dir, Aabb box) {
  if (dir.length2() < 1e-24) return point_aabb_dist(p, box);
  dir = dir.normalized();
  double tmin = 1e300, tmax = -1e300;
  for (int i = 0; i < 8; ++i) {
    Vec3 c{(i & 1) ? box.mx.x : box.mn.x, (i & 2) ? box.mx.y : box.mn.y,
           (i & 4) ? box.mx.z : box.mn.z};
    const double t = (c - p).dot(dir);
    tmin = std::min(tmin, t);
    tmax = std::max(tmax, t);
  }
  const double diag = (box.mx - box.mn).length();
  return golden_min(tmin - diag - 1, tmax + diag + 1, 200,
                     [&](double t) { return point_aabb_dist(p + dir * t, box); });
}

BendLb bend_lower_bound_box(Vec3 p, Vec3 axis, double r_min, double straight_mm, const Aabb& box) {
  axis = axis.normalized();
  const Vec3 q = p + axis * straight_mm;
  double t_enter = 0;
  BendLb o;
  o.box = 0;
  if (segment_hits_aabb(p, q, box, &t_enter)) {
    o.lb = t_enter * straight_mm;
    o.term = "axis";
    return o;
  }
  const double e = point_aabb_dist(q, box);
  const double rho = line_aabb_dist(p, axis, box);
  double f = rho;
  if (r_min > 1e-12) {
    f = rho <= r_min ? r_min * std::acos(clampd(1.0 - rho / r_min, -1.0, 1.0))
                     : rho + r_min * (kPi / 2.0 - 1.0);
  }
  double xmax = -1e300;
  for (int k = 0; k < 8; ++k) {
    Vec3 c{(k & 1) ? box.mx.x : box.mn.x, (k & 2) ? box.mx.y : box.mn.y,
           (k & 4) ? box.mx.z : box.mn.z};
    xmax = std::max(xmax, (c - p).dot(axis));
  }
  const double h = xmax < straight_mm ? kPi * r_min + (straight_mm - xmax) : 0.0;
  const double m = std::max(e, std::max(f, h));
  o.lb = straight_mm + m;
  o.term = m == e ? "euclid" : m == f ? "lateral" : "behind";
  return o;
}

BendLb bend_lower_bound(Vec3 p, Vec3 axis, double r_min, double straight_mm,
                        const std::vector<Aabb>& boxes) {
  BendLb best;
  for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
    const BendLb one = bend_lower_bound_box(p, axis, r_min, straight_mm, boxes[static_cast<size_t>(i)]);
    if (one.lb < best.lb) {
      best = one;
      best.box = i;
    }
  }
  return best;
}

std::vector<std::pair<Vec3, Vec3>> seg_pieces(const Segment& s) {
  std::vector<std::pair<Vec3, Vec3>> ch;
  ArcGeom g;
  if (!arc_frame(s, &g, nullptr)) {
    ch.push_back({s.a, s.b});
    return ch;
  }
  int n = 1;
  if (g.rho > 1e-12 && g.theta > 0 && g.rho * (1.0 - std::cos(g.theta * 0.5)) > kPieceSag) {
    const double half = std::acos(clampd(1.0 - kPieceSag / g.rho, -1.0, 1.0));
    if (half > 1e-18) n = std::max(1, static_cast<int>(std::ceil(g.theta / (2.0 * half))));
  }
  for (int i = 0; i < n; ++i)
    ch.push_back({seg_true_point(s, i / static_cast<double>(n)),
                  seg_true_point(s, (i + 1) / static_cast<double>(n))});
  return ch;
}

double seg_piece_sag(const Segment& s) {
  ArcGeom g;
  return arc_frame(s, &g, nullptr) ? kPieceSag : 0;
}

}  // namespace obrussa
