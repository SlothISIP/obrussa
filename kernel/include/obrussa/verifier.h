#pragma once
#include "obrussa/document.h"

namespace obrussa {

constexpr int kVerifierVer = 3;

// Joint rules (C-BEND, C-SEGMENTS, C-STRAIGHT). F-3's curvature bound reads the same numbers.
inline constexpr double kKinkRad = 0.02;    // a line–line joint above this is a kink (its fillet's sag
                                            // r_min(1/cos(kKinkRad/2) − 1) stays below eps)
inline constexpr double kJointRad = 1e-6;   // a joint at or below this is tangent-continuous
inline constexpr double kJoinGapMm = 1e-6;  // a segment's true end to the next start (and port ends)
inline constexpr int kMaxSegs = 4096;       // C-SEGMENTS count cap
inline constexpr double kAxisSin = 1e-6;    // C-STRAIGHT: stub direction off the port axis

// every_instance (Round VR, docs/orders/vr-report-order.md): C-CLASH against every instance, in id order, instead
// of stopping at the first one that fails. The verdict is the same. VerifyReport asks for it, so the checks dock
// lists every part a run clashes with and its pass count does not hang on the hash order of the ids. Committing,
// re-verifying and the solvers keep the early stop.
VerifyResult verify_run(const Document& d, const RulePack& pack, const Run& run, bool every_instance = false);

// The gap between two segments' capsule pieces, each piece's sagitta taken off: the number C-CLASH, C-SEG and
// C-SEP read when they do not use the sweeps.
double piece_gap(const Segment& a, double ra, const Segment& b, double rb);

// K-1 (docs/orders/k1-pool-order.md). verify_run's cross-run half, for one other run and no other: run's
// C-CLASH and C-SEG against other, and C-SEP when both carry the same non-empty redundancy_group. It is
// verify_run's own loop body. d holds both runs' segments and sweeps; other's status is not read.
VerifyResult verify_run_pair(const Document& d, const RulePack& pack, const Run& run, const Run& other);

// C-FILL at its seam. fill_limit: the checked run's limit. fill_members: the prefer corridors whose solid
// holds a sample of the centreline at step ds (clip_sample_step_mm of the checked run's spec), the test
// verify_run counts every run by. fill_entries: for the checked run, the corridors it enters. closed =
// verify_run fails there whatever the other runs are (no BRep, no body, tray area <= 0). Otherwise
// C-FILL passes when (own cable area + the area of every other run that fill_members lists the corridor
// for) / tray_area <= fill_limit + eps.
struct FillEntry {
  std::string corridor;
  double tray_area = 0;
  bool closed = false;
};
double fill_limit(const RulePack& pack, const Spec& spec);
std::vector<std::string> fill_members(const Document& d, double ds, const std::vector<Segment>& segs);
std::vector<FillEntry> fill_entries(const Document& d, double ds, const std::vector<Segment>& segs);

// Chord-based: for the solver's heuristics and for diagnosis only, never for a verdict.
// Longest unsupported centerline span (mm). Same definition as C-CLIP.
// Optional outs are the worst span's endpoints (same samples as L_max).
double clip_unsupported_mm(const Document& d, const RulePack& pack, const Spec& spec,
                           const std::vector<Segment>& segs, Vec3* worst_a = nullptr,
                           Vec3* worst_b = nullptr, double* worst_s0 = nullptr,
                           double* worst_s1 = nullptr);
bool path_in_prefer_tray(const Document& d, const std::vector<Segment>& segs);
double tray_area(const SolidBody& b);
double cable_area(const Spec& spec);

double clip_sample_step_mm(const RulePack& pack, const Spec& spec);
double clip_unsupported_true_mm(const Document& d, const RulePack& pack, const Spec& spec,
                                const std::vector<Segment>& segs);
double first_support_true_mm(const Document& d, const RulePack& pack, const Spec& spec,
                             const std::vector<Segment>& segs);
Check clash_instance_exact(const Document& d, const RulePack& pack, const Run& run,
                           const Instance& inst);

}  // namespace obrussa
