#pragma once
#include "obrussa/json.h"
#include "obrussa/types.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace obrussa {

struct RulePack {
  std::string id;
  std::string hash;
  double eps_mm = 0.05;
  double safety_margin_mm = 1.0;
  double tess_deflection_max_mm = 0.2;
  double pipe_ortho_deg = 5.0;
  double solver_timeout_s = 8.0;
  int candidate_n = 3;
  double cell_mm_min = 2.0;
  double cell_mm_max = 20.0;
  double cable_bend_extra = 15;  // A* turn penalty; was solver.h constexpr
  double pipe_elbow_extra = 80;
  uint16_t wall_milli = 1000;  // 1000 = off (free-space cost)
  int wall_band_cells = 0;     // Chebyshev band around solids; 0 = off
  double tray_fill_max = 0.4;
  double clip_span_cable_mm = 400;
  double clip_span_pipe_mm = 1500;
  double clip_end_mm = 150;
  double redundancy_sep_mm = 1000;
  std::vector<std::string> queue_order;
  std::unordered_map<std::string, double> bend_k;
  // segregation[a][b] surface mm
  std::unordered_map<std::string, std::unordered_map<std::string, double>> seg;

  static RulePack load_file(const std::string& path, std::string* err);
  double clearance(SystemKind a, SystemKind b) const;
  double min_positive_clearance() const;  // min c(sys,sys)>0; 0 if none
  double tess_deflection(double c_min) const {
    return std::min(tess_deflection_max_mm, c_min / 10.0);
  }
  // Spec ε = max(10% of pair clearance, pack floor). Floor is safety_margin_mm (1 mm).
  double safety_eps(double c_pair) const {
    return std::max(safety_margin_mm, 0.1 * std::max(0.0, c_pair));
  }
  int queue_rank(SystemKind k) const;
  double clip_span(SolverKind k) const {
    return k == SolverKind::pipe ? clip_span_pipe_mm : clip_span_cable_mm;
  }
};

std::string fnv1a_hex(std::string_view bytes);

}  // namespace obrussa
