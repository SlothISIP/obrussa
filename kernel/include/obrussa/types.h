#pragma once
#include "obrussa/vec.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace obrussa {

enum class SystemKind {
  lv_power,
  lv_signal,
  hv,
  water_potable,
  water_waste,
  fuel,
  air,
  other
};

enum class RunStatus { draft, stale, verified, failed };
enum class SegmentKind { line, arc, elbow };
enum class SolverKind { cable, pipe };
enum class BodyOrigin { imported, primitive, sweep };

inline const char* system_name(SystemKind k) {
  switch (k) {
    case SystemKind::lv_power: return "lv_power";
    case SystemKind::lv_signal: return "lv_signal";
    case SystemKind::hv: return "hv";
    case SystemKind::water_potable: return "water_potable";
    case SystemKind::water_waste: return "water_waste";
    case SystemKind::fuel: return "fuel";
    case SystemKind::air: return "air";
    case SystemKind::other: return "other";
  }
  return "other";
}

bool parse_system(std::string_view s, SystemKind* out);
bool parse_status(std::string_view s, RunStatus* out);
const char* status_name(RunStatus s);
const char* seg_kind_name(SegmentKind k);
const char* solver_name(SolverKind k);

inline bool is_pipe_system(SystemKind k) {
  return k == SystemKind::water_potable || k == SystemKind::water_waste ||
         k == SystemKind::fuel || k == SystemKind::air;
}

// Display colour per system, sRGB 0..1. Run tint (tint_sys) and the UI's port dots and legend
// share it, so a port and the run it feeds read as one system.
inline std::array<float, 3> system_rgb(SystemKind k) {
  switch (k) {
    case SystemKind::hv: return {0.9f, 0.2f, 0.2f};
    case SystemKind::fuel: return {0.9f, 0.6f, 0.1f};
    case SystemKind::water_waste: return {0.66f, 0.46f, 0.26f};
    case SystemKind::water_potable: return {0.2f, 0.5f, 0.9f};
    case SystemKind::lv_power: return {0.9f, 0.85f, 0.2f};
    case SystemKind::lv_signal: return {0.3f, 0.8f, 0.4f};
    case SystemKind::air: return {0.45f, 0.85f, 0.9f};
    case SystemKind::other: return {0.65f, 0.5f, 0.75f};
  }
  return {0.65f, 0.5f, 0.75f};
}

// Spec greedy queue: hv → fuel → waste → water → lv_power → lv_signal.
inline int system_route_rank(SystemKind k) {
  switch (k) {
    case SystemKind::hv: return 0;
    case SystemKind::fuel: return 1;
    case SystemKind::water_waste: return 2;
    case SystemKind::water_potable: return 3;
    case SystemKind::lv_power: return 4;
    case SystemKind::lv_signal: return 5;
    case SystemKind::air: return 6;
    default: return 7;
  }
}

struct SolidBody {
  std::string id;
  std::string occ_shape_id;
  BodyOrigin origin = BodyOrigin::primitive;
  int tess_rev = 0;
  Vec3 box_size{1, 1, 1};  // primitive box, or cyl AABB (2r, 2r, h)
  double cyl_r = 0;        // 0 = box; >0 cylinder radius, height = box_size.z
  // Imported bodies only: the instance placement the stored BRep sits at (body_shape_xform). Unset until the
  // body's one instance first moves or the body gets a second instance; a document without it keeps its bytes.
  bool has_brep_at = false;
  Xform brep_at;
};

struct Instance {
  std::string id;
  std::string body_id;
  Xform xform;
  std::string layer = "0";
  bool frozen = false;
  std::string name;  // STEP product/instance name or AddBox "name"; empty = unnamed
  bool has_color = false;
  std::array<float, 3> color{0.7f, 0.7f, 0.75f};  // sRGB 0..1, only when has_color
};

// Control chars break the JSON dump (only \n \r \t escaped); names never need them.
inline std::string clean_name(const std::string& s) {
  std::string o;
  o.reserve(s.size());
  for (unsigned char c : s)
    if (c >= 0x20 && c != 0x7f) o.push_back(static_cast<char>(c));
  return o;
}

struct Spec {
  std::string id;
  double od_mm = 6;
  double id_mm = 0;
  double r_min_mm = 18;  // centerline radius
  double slope_min = 0;
  double fill_max = 1;
  double mass_kg_m = 0;
  SystemKind sys = SystemKind::lv_signal;
  SolverKind solver = SolverKind::cable;
};

struct Port {
  std::string id;
  std::string instance_id;  // empty = world
  Vec3 p_local{};
  Vec3 axis_local{1, 0, 0};
  SystemKind sys = SystemKind::lv_signal;
  std::string spec_id;
  std::string mate;
  std::string name;  // DefinePort "name", e.g. "Generator HV terminal"; empty = unnamed
};

struct Segment {
  std::string id;
  std::string run_id;
  int i = 0;
  SegmentKind kind = SegmentKind::line;
  Vec3 a{}, b{};
  double radius = 0;     // arc R_cl
  double elbow_deg = 0;  // 45 or 90
  Vec3 arc_center{};
};

struct Run {
  std::string id;
  std::string spec_id;
  SystemKind sys = SystemKind::lv_signal;
  std::string a_port;
  std::string b_port;
  RunStatus status = RunStatus::draft;
  std::string rule_pack_id;
  uint64_t seed = 0;
  SolverKind solver = SolverKind::cable;
  std::string redundancy_group;  // empty = no C-SEP
  std::string ranker_id;         // R-2 exit ranker the recommend consulted (ranker.h); empty = none
};

struct Corridor {
  std::string id;
  std::string solid_id;
  bool prefer = true;  // true: tray, trunk or penetration (millicost). false: a C-ZONE forbidden zone.
  double cost_scale = 0.4;
};

struct TessMesh {
  std::vector<float> xyz;
  std::vector<float> nrm;
  std::vector<uint32_t> idx;
  std::string entity_id;
  std::array<float, 3> color{0.7f, 0.7f, 0.75f};
};

struct Aabb {
  Vec3 mn{1e9, 1e9, 1e9};
  Vec3 mx{-1e9, -1e9, -1e9};
  void expand(Vec3 p) {
    mn.x = std::min(mn.x, p.x);
    mn.y = std::min(mn.y, p.y);
    mn.z = std::min(mn.z, p.z);
    mx.x = std::max(mx.x, p.x);
    mx.y = std::max(mx.y, p.y);
    mx.z = std::max(mx.z, p.z);
  }
  void expand(const Aabb& o) {
    expand(o.mn);
    expand(o.mx);
  }
  Vec3 size() const { return mx - mn; }
  bool valid() const { return mx.x >= mn.x; }
};

struct Check {
  std::string id;  // C-CLASH ...
  bool pass = true;
  double meas = 0;
  double limit = 0;
  std::string detail;
};

struct VerifyResult {
  bool ok = true;
  std::vector<Check> checks;
};

struct FailReport {
  std::string entity;
  std::string code;
  std::string message;
};

enum class PickKind { Body, Port, Segment };
enum class PickFilter { All, Body, Port, Segment };

inline bool pick_allows(PickFilter f, PickKind k) {
  if (f == PickFilter::All) return true;
  if (f == PickFilter::Body) return k == PickKind::Body;
  if (f == PickFilter::Port) return k == PickKind::Port;
  return k == PickKind::Segment;
}

// Fail copy: C-BEND / C-STRAIGHT must show meas, limit, and the real relation.
// The relation is between the numbers as printed (%.1f): 71.98 against 72.0 reads "72.0 = 72.0",
// never "72.0 < 72.0" (Round SD, docs/orders/sd-small-order.md).
inline const char* fail_rel(double meas, double limit) {
  auto shown = [](double x) {
    if (!(std::fabs(x) < 1e15)) return x;
    char s[64];
    std::snprintf(s, sizeof(s), "%.1f", x);
    return std::strtod(s, nullptr);
  };
  const double m = shown(meas), l = shown(limit);
  if (m < l) return "<";
  if (m > l) return ">";
  return "=";
}

// FIT carries the largest bend radius whose fillets fit between the corners (geom.h fit_r_max)
// against the spec's minimum: R=17.5 mm < 80.0 mm (the g10 proof's pair).
inline std::string format_fail(const std::string& code, double meas, double limit) {
  char buf[192];
  const char* rel = fail_rel(meas, limit);
  if (code == "C-BEND" || code == "FIT")
    std::snprintf(buf, sizeof(buf), "Code: %s\nR=%.1f mm %s %.1f mm", code.c_str(), meas, rel, limit);
  else if (code == "C-STRAIGHT")
    std::snprintf(buf, sizeof(buf), "Code: C-STRAIGHT\nL=%.1f mm %s %.1f mm", meas, rel, limit);
  else
    std::snprintf(buf, sizeof(buf), "Code: %s\nMeasured %.1f mm (limit %.1f mm)", code.c_str(), meas, limit);
  return buf;
}

}  // namespace obrussa
