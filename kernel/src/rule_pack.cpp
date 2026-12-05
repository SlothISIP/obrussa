#include "obrussa/rule_pack.h"
#include <algorithm>
#include <fstream>
#include <sstream>

namespace obrussa {

std::string fnv1a_hex(std::string_view bytes) {
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : bytes) {
    h ^= c;
    h *= 1099511628211ull;
  }
  std::ostringstream o;
  o << std::hex << h;
  return o.str();
}

bool parse_system(std::string_view s, SystemKind* out) {
  auto eq = [&](const char* n) { return s == n; };
  if (eq("lv_power")) *out = SystemKind::lv_power;
  else if (eq("lv_signal")) *out = SystemKind::lv_signal;
  else if (eq("hv")) *out = SystemKind::hv;
  else if (eq("water_potable")) *out = SystemKind::water_potable;
  else if (eq("water_waste")) *out = SystemKind::water_waste;
  else if (eq("fuel")) *out = SystemKind::fuel;
  else if (eq("air")) *out = SystemKind::air;
  else if (eq("other")) *out = SystemKind::other;
  else return false;
  return true;
}

bool parse_status(std::string_view s, RunStatus* out) {
  if (s == "draft") *out = RunStatus::draft;
  else if (s == "stale") *out = RunStatus::stale;
  else if (s == "verified") *out = RunStatus::verified;
  else if (s == "failed") *out = RunStatus::failed;
  else return false;
  return true;
}

const char* status_name(RunStatus s) {
  switch (s) {
    case RunStatus::draft: return "draft";
    case RunStatus::stale: return "stale";
    case RunStatus::verified: return "verified";
    case RunStatus::failed: return "failed";
  }
  return "draft";
}

const char* seg_kind_name(SegmentKind k) {
  switch (k) {
    case SegmentKind::line: return "line";
    case SegmentKind::arc: return "arc";
    case SegmentKind::elbow: return "elbow";
  }
  return "line";
}

const char* solver_name(SolverKind k) {
  return k == SolverKind::pipe ? "pipe" : "cable";
}

RulePack RulePack::load_file(const std::string& path, std::string* err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = "cannot open pack: " + path;
    return {};
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string bytes = ss.str();
  std::string perr;
  Json j = parse_json(bytes, &perr);
  if (!perr.empty()) {
    if (err) *err = perr;
    return {};
  }
  RulePack p;
  p.id = j.at("id").as_str("automotive.v1");
  p.hash = fnv1a_hex(bytes);
  // A pack may name the edition whose numbers it holds: {"hash", "rules"}, where rules is the fnv of the pack
  // without its notes (note, sources, edition) as dump_json writes it. While the numbers are the edition's the
  // hash is the edition's, so rewording a note does not turn stored runs stale. Any other pack, and a pack
  // whose numbers moved, has the hash of its bytes.
  const Json& ed = j.at("edition");
  if (ed.kind == Json::OBJ && !ed.at("hash").as_str().empty()) {
    Json rules = j;
    rules.o.erase("note");
    rules.o.erase("sources");
    rules.o.erase("edition");
    if (ed.at("rules").as_str() == fnv1a_hex(dump_json(rules))) p.hash = ed.at("hash").as_str();
  }
  p.eps_mm = j.at("eps_mm").as_num(0.05);
  p.safety_margin_mm = j.at("safety_margin_mm").as_num(1.0);
  p.tess_deflection_max_mm = j.at("tess_deflection_max_mm").as_num(0.2);
  p.pipe_ortho_deg = j.at("pipe_ortho_deg").as_num(5.0);
  p.solver_timeout_s = j.at("solver_timeout_s").as_num(8.0);
  p.candidate_n = static_cast<int>(j.at("candidate_n").as_num(3));
  p.cell_mm_min = j.at("cell_mm_min").as_num(2);
  p.cell_mm_max = j.at("cell_mm_max").as_num(20);
  p.cable_bend_extra = j.at("cable_bend_extra").as_num(15);
  p.pipe_elbow_extra = j.at("pipe_elbow_extra").as_num(80);
  p.wall_milli = static_cast<uint16_t>(
      std::clamp(j.at("wall_milli").as_num(1000), 1.0, 1000.0));
  p.wall_band_cells = static_cast<int>(j.at("wall_band_cells").as_num(0));
  if (p.wall_band_cells < 0) p.wall_band_cells = 0;
  p.tray_fill_max = j.at("tray_fill_max").as_num(0.4);
  p.clip_span_cable_mm = j.at("clip_span_mm").at("cable").as_num(400);
  p.clip_span_pipe_mm = j.at("clip_span_mm").at("pipe").as_num(1500);
  p.clip_end_mm = j.at("clip_end_mm").as_num(150);
  p.redundancy_sep_mm = j.at("redundancy_sep_mm").as_num(1000);
  if (j.at("queue_order").kind == Json::ARR) {
    for (auto& e : j.at("queue_order").a) {
      auto s = e.as_str();
      if (!s.empty()) p.queue_order.push_back(s);
    }
  }
  if (j.at("bend_k").kind == Json::OBJ) {
    for (auto& kv : j.at("bend_k").o) p.bend_k[kv.first] = kv.second.as_num(0);
  }
  if (j.at("segregation_mm").kind == Json::OBJ) {
    for (auto& row : j.at("segregation_mm").o) {
      for (auto& col : row.second.o) p.seg[row.first][col.first] = col.second.as_num(0);
    }
  }
  return p;
}

double RulePack::clearance(SystemKind a, SystemKind b) const {
  auto ia = seg.find(system_name(a));
  if (ia == seg.end()) return 0;
  auto ib = ia->second.find(system_name(b));
  if (ib == ia->second.end()) return 0;
  return ib->second;
}

double RulePack::min_positive_clearance() const {
  double m = 0;
  for (auto& row : seg)
    for (auto& col : row.second)
      if (col.second > 0 && (m <= 0 || col.second < m)) m = col.second;
  return m;
}

int RulePack::queue_rank(SystemKind k) const {
  const char* n = system_name(k);
  for (size_t i = 0; i < queue_order.size(); ++i)
    if (queue_order[i] == n) return static_cast<int>(i);
  return system_route_rank(k) + static_cast<int>(queue_order.size());
}

}  // namespace obrussa
