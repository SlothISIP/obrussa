#pragma once
#include "obrussa/document.h"
#include <string>
#include <vector>

namespace obrussa {

// Early C-CLIP rejection in the verifier's own numbers (V-b). Everything here relaxes what
// verify_run can pass, so a pair is rejected only when no run the verifier accepts exists.

// A superset of the points C-CLIP can count as support for this spec: fill-usable prefer trays
// minus the slices where no clash-free point can lie. A slab is sliced every ≤ 5 mm and a slice
// stays when a 9×9 grid point clears the equipment by rad − eps − delta (delta = the grid's reach),
// widened by half a step. Cylinders and short trays stay whole. Sorted by tray id; memoised on
// instances and corridors only, so committing a run keeps it.
std::vector<Aabb> clip_superset_islands(const Document& d, const RulePack& pack, const Spec& spec);

struct EndBound {
  double lb = 1e300;          // arc length from the port to its first support is at least this (mm)
  const char* term = "none";  // axis / euclid / lateral / behind / window / wrap
  int box = -1;               // index into the targets
  double wrap_d = 0;          // wrap: the detour in the plane across the port axis (mm)
  int wrap_n = 0;             // wrap: prisms spanning the axial range
};
// Cable end bound: a straight of 2od − eps along the port axis (C-STRAIGHT), then curvature
// ≤ 1/(r_min − eps) (C-BEND). Kinks, free joints and gaps are folded into a virtual C¹ path within
// delta of the run; targets grow by delta and wrap obstacles shrink by it.
EndBound clip_end_bound(const Document& d, const RulePack& pack, const Spec& spec, Vec3 p, Vec3 axis,
                        const std::vector<Aabb>& targets);

struct ClipUnsat {
  const char* why = nullptr;  // nullptr = a verified run may exist; else no_usable_tray, a_port,
                              // b_port, tray_gap, bend_a, bend_b or bend_gap
  EndBound a, b;              // cables that pass the island BFS
  double budget = 0;          // span + clip_end + 2 eps: the first support's arc length at most
};
ClipUnsat clip_unsat(const Document& d, const RulePack& pack, const Spec& spec, Vec3 pa, Vec3 axa,
                     Vec3 pb, Vec3 axb);

struct StubClash {
  const char* port = nullptr;  // nullptr = a stub may clear; else "a" or "b"
  bool at_port = false;        // the port point itself, not the stub's end
  std::string inst;            // the instance every admitted stub enters
  double sd = 0;               // its largest signed distance over the point or cap (mm)
  double reach = 0;            // the port end's gap plus tolerance (mm)
  double limit = 0;            // rad - eps: C-CLASH fails a stub closer than this (mm)
};
// Every run starts within kJoinGapMm of the port (C-SEGMENTS), and C-STRAIGHT puts its point at
// arc length 2od - eps on a cap in front of the port: the stub leans at most the admitted angle.
// When one exact solid comes closer than rad - eps at the port point, or over the whole cap
// (sd + reach < limit), C-CLASH fails every such run.
StubClash stub_clash(const Document& d, const RulePack& pack, const Spec& spec, Vec3 pa, Vec3 axa,
                     Vec3 pb, Vec3 axb);

}  // namespace obrussa
