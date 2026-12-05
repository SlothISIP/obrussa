#pragma once
#include "obrussa/document.h"
#include "obrussa/geom.h"
#include <cstdint>
#include <vector>

namespace obrussa {

// spec ≤ 2e7 search nodes. Production cap tracks the spec; G2 ≤8s is the gate
// (occupancy_cap_table.log). Dense sid-A* + pad-with-cell is the 2e7 attempt.
// 2e6→0.28s 726k; 5e6→0.94s 2.2e6; 1e7/2e7→4.2s 6.9e6 (2026-09-05).
inline constexpr long long kOccupancyCellCapSpec = 20'000'000;
inline constexpr long long kOccupancyCellCap = kOccupancyCellCapSpec;
long long occupancy_cell_cap();
void set_occupancy_cell_cap(long long n);

struct Occupancy {
  Vec3 origin{};
  int nx = 0, ny = 0, nz = 0;
  double cell = 20;
  std::vector<uint8_t> blocked;  // 1 = blocked
  // millicost 1000 = free space. Prefer corridors write a lower integer (no RNG).
  std::vector<uint16_t> cost_milli;
  uint16_t min_cost_milli = 1000;
  Aabb core;  // the box the grid was sized from, before its four-cell pad (S-1a differential test)

  int idx(int x, int y, int z) const { return x + nx * (y + ny * z); }
  bool in(int x, int y, int z) const {
    return x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz;
  }
  bool is_blocked(int x, int y, int z) const {
    return !in(x, y, z) || blocked[static_cast<size_t>(idx(x, y, z))] != 0;
  }
  double cost_at(int x, int y, int z) const {
    if (cost_milli.empty() || !in(x, y, z)) return 1.0;
    return cost_milli[static_cast<size_t>(idx(x, y, z))] / 1000.0;
  }
  Vec3 cell_center(int x, int y, int z) const {
    return origin + Vec3{(x + 0.5) * cell, (y + 0.5) * cell, (z + 0.5) * cell};
  }
  bool world_to_cell(Vec3 p, int* x, int* y, int* z) const;
};

// Spec: r_inflate = od/2 + c_pair + ε. ε = pack.safety_eps(c_pair).
inline double r_inflate_mm(double od, double c_pair, double eps_mm) {
  return od * 0.5 + c_pair + eps_mm;
}

// S-1a (docs/orders/s1a-ship-order.md): what build_occupancy re-derives from the document on every call,
// taken once. items follows d.instances. corr is the first corridor on the solid (what the call's
// corridor_of finds, prefer or not) and prefer is is_prefer_corridor. The pointers are into the document,
// which must not change while the index is used.
struct OccItem {
  const Instance* inst = nullptr;
  Aabb box;
  const Corridor* corr = nullptr;
  bool prefer = false;
};
struct OccIndex {
  std::vector<OccItem> items;
  // The cell a windowed grid never goes below (0 = the spec's own). A window is small enough to fit the cell cap at
  // the spec's finest cell, but the grid it stands for, a ship's, is coarsened to the pack's coarsest, and the exact
  // checks that carve a port bubble cost one B-Rep distance per blocked cell, so a 2 mm bubble costs seconds.
  double min_cell = 0.0;
};
OccIndex make_occ_index(const Document& d);

// capsule_runs (ER-3, docs/orders/er-lanes-order.md): an earlier run's segment blocks the cells within its
// clearance of the segment itself, not its whole inflated bounding box. A 45 degree chord of a fillet
// blocked a box a full chord long on each side. Off is the box, as every frozen bench ran.
// window (S-1a): non-null = the grid covers [extra_min, extra_max] alone. No prefer corridor widens it and no
// connected obstacle grows it, so a ship's decks and bulkheads do not chain into one hull-sized grid. The
// obstacles come from the index. With the box a window-less call sized (Occupancy::core) the two grids are the same.
Occupancy build_occupancy(const Document& d, const RulePack& pack, const Spec& spec,
                          SystemKind sys, Vec3 extra_min, Vec3 extra_max,
                          const std::string& ignore_run_id = {}, bool tess_flood_only = false,
                          bool capsule_runs = false, const OccIndex* window = nullptr);

}  // namespace obrussa
