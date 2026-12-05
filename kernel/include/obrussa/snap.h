#pragma once
#include "obrussa/document.h"
#include <cmath>
#include <string>

namespace obrussa {

struct SnapHit {
  Vec3 p{};
  std::string entity;
  const char* kind = "grid";  // endpoint | axis | face | grid
};

inline Vec3 snap_grid10(Vec3 v) {
  auto r = [](double x) { return std::round(x / 10.0) * 10.0; };
  return {r(v.x), r(v.y), r(v.z)};
}

inline bool snap_hidden_none(const std::string&) { return false; }

// Closest point on triangle ABC (Ericson).
inline Vec3 closest_on_tri(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
  Vec3 ab = b - a, ac = c - a, ap = p - a;
  double d1 = ab.dot(ap), d2 = ac.dot(ap);
  if (d1 <= 0 && d2 <= 0) return a;
  Vec3 bp = p - b;
  double d3 = ab.dot(bp), d4 = ac.dot(bp);
  if (d3 >= 0 && d4 <= d3) return b;
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    double v = d1 / (d1 - d3);
    return a + ab * v;
  }
  Vec3 cp = p - c;
  double d5 = ab.dot(cp), d6 = ac.dot(cp);
  if (d6 >= 0 && d5 <= d6) return c;
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    double w = d2 / (d2 - d6);
    return a + ac * w;
  }
  double va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
    double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return b + (c - b) * w;
  }
  double den = 1.0 / (va + vb + vc);
  return a + ab * (vb * den) + ac * (vc * den);
}

// endpoint/port 15 mm → axis (port / instance XYZ / segment, if closer than grid)
// → face (closest tess triangle, if closer than grid) → 10 mm grid.
// Viewport and SnapQuery share this. on_face is unused; a flag is not a snap.
template <typename IsHidden>
inline SnapHit snap_world(const Document& doc, Vec3 p, [[maybe_unused]] bool on_face,
                          IsHidden is_hidden) {
  constexpr double lim = 15.0;
  double best = lim;
  SnapHit hit;
  hit.p = p;
  auto consider = [&](Vec3 q, const std::string& id) {
    if (is_hidden(id)) return;
    double d = (q - p).length();
    if (d < best) {
      best = d;
      hit.p = q;
      hit.entity = id;
      hit.kind = "endpoint";
    }
  };
  for (auto& kv : doc.ports) consider(port_world_p(doc, kv.second), kv.first);
  for (auto& kv : doc.segments) {
    if (is_hidden(kv.first) || is_hidden(kv.second.run_id)) continue;
    consider(kv.second.a, kv.first);
    consider(kv.second.b, kv.first);
  }
  if (best < lim) return hit;

  const Vec3 grid = snap_grid10(p);
  const double grid_d = (grid - p).length();
  double axis_best = grid_d;
  Vec3 axis_p = p;
  std::string axis_who;
  auto consider_axis = [&](Vec3 o, Vec3 dir, const std::string& id) {
    if (is_hidden(id)) return;
    Vec3 u = dir.normalized();
    if (u.length2() < 1e-12) return;
    Vec3 q = o + u * (p - o).dot(u);
    double d = (q - p).length();
    if (d < axis_best) {
      axis_best = d;
      axis_p = q;
      axis_who = id;
    }
  };
  for (auto& kv : doc.ports)
    consider_axis(port_world_p(doc, kv.second), port_world_axis(doc, kv.second), kv.first);
  for (auto& kv : doc.instances) {
    if (is_hidden(kv.first)) continue;
    const auto& xf = kv.second.xform;
    consider_axis(xf.t, xf.apply_vec({1, 0, 0}), kv.first);
    consider_axis(xf.t, xf.apply_vec({0, 1, 0}), kv.first);
    consider_axis(xf.t, xf.apply_vec({0, 0, 1}), kv.first);
  }
  for (auto& kv : doc.segments) {
    if (is_hidden(kv.first) || is_hidden(kv.second.run_id)) continue;
    consider_axis(kv.second.a, kv.second.b - kv.second.a, kv.first);
  }
  if (axis_best < grid_d) {
    hit.p = axis_p;
    hit.entity = axis_who;
    hit.kind = "axis";
    return hit;
  }

  // NOTE: O(n) tess scan; BVH if hover snap on G10.
  double face_best = grid_d;
  Vec3 face_p = p;
  std::string face_who;
  for (auto& kv : doc.tess) {
    if (is_hidden(kv.first)) continue;
    const auto& m = kv.second;
    if (m.xyz.size() < 9 || m.idx.size() < 3) continue;
    auto vtx = [&](uint32_t i) -> Vec3 {
      size_t o = size_t(i) * 3;
      if (o + 2 >= m.xyz.size()) return {};
      return {m.xyz[o], m.xyz[o + 1], m.xyz[o + 2]};
    };
    for (size_t i = 0; i + 2 < m.idx.size(); i += 3) {
      Vec3 q = closest_on_tri(p, vtx(m.idx[i]), vtx(m.idx[i + 1]), vtx(m.idx[i + 2]));
      double d = (q - p).length();
      if (d < face_best) {
        face_best = d;
        face_p = q;
        face_who = kv.first;
      }
    }
  }
  if (face_best < grid_d) {
    hit.p = face_p;
    hit.entity = face_who;
    hit.kind = "face";
    return hit;
  }

  hit.p = grid;
  hit.entity = "grid";
  hit.kind = "grid";
  return hit;
}

inline SnapHit snap_world(const Document& doc, Vec3 p, bool on_face = false) {
  return snap_world(doc, p, on_face, snap_hidden_none);
}

}  // namespace obrussa
