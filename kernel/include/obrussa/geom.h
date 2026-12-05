#pragma once
#include "obrussa/document.h"

namespace obrussa {

double segment_segment_dist(Vec3 a0, Vec3 a1, Vec3 b0, Vec3 b1);
double capsule_surface_dist(Vec3 a0, Vec3 a1, double ra, Vec3 b0, Vec3 b1, double rb);
double segment_aabb_dist(Vec3 a, Vec3 b, Aabb box);
bool segment_intersects_aabb(Vec3 a, Vec3 b, Aabb box, double inflate);

double circumradius(Vec3 a, Vec3 b, Vec3 c);
double slope_of(Vec3 a, Vec3 b);  // -Δz / Δxy  (positive = downhill in z)
double angle_to_xyz_deg(Vec3 dir);

TessMesh tess_box(Vec3 size, const Xform& xf, int rev = 0);
TessMesh tess_cyl(double r, double h, const Xform& xf, int rev = 0);
TessMesh tess_capsule_run(const std::vector<Segment>& segs, double od,
                          int sides = 8);
void tint_sys(TessMesh* m, SystemKind k);
Vec3 fillet_arc_center(Vec3 p0, Vec3 u_in, Vec3 v_out, double r);

// Cornu (κ=s/A², drawn as a C¹ arc spline) + circular, emitted as line|arc. Fail → false and
// empty (discard grid path). A corner below 1e-4 rad stays a line–line joint whose r_min fillet
// room is reserved; every other corner is tangent-continuous.
// R3: end_reserve > 0 also keeps that much straight before the first and after the last corner.
bool fit_line_arc(const std::vector<Vec3>& pts, double r_min, std::vector<Segment>* out,
                  double end_reserve = 0);
double cornu_T(double R, double Lc, double alpha);

// After fit_line_arc's de-duplication (1e-12) and simplification (acos < 0.02), every corner is a pure arc of radius
// r_min (Lc = 0). False and empty out if 0.999·L − T_e − T_{e+1} < 0 on any edge. Equals fit_diag(pts, r_min).deficit >= 0.
bool fit_pure_arc(const std::vector<Vec3>& pts, double r_min, std::vector<Segment>* out);

double cell_size_mm(double c_min, double r_min, double od, double lo, double hi);

double path_length_mm(const std::vector<Segment>& segs);
int path_bend_count(const std::vector<Segment>& segs);
double path_score(const std::vector<Segment>& segs, const RulePack& pack);

// The slack measured with the pure-arc T, after fit_line_arc's de-duplication (1e-12) and simplification (acos < 0.02).
struct FitDiag {
  bool fits = false;
  double deficit = 1e300;  // min_e (0.999·L_e − T0_e − T0_{e+1}); 1e300 when there is no interior point
  int edge = -1;           // argmin (the smaller e on a tie)
  int n_edge = 0;          // simp.size() − 1 (0 with fewer than 2 points)
  int n_corner = 0;        // number of interior points with ang ≥ 0.02
  double L = 0, ang0 = 0, ang1 = 0, T0 = 0, T1 = 0;
  Vec3 p0{}, p1{};
};
FitDiag fit_diag(const std::vector<Vec3>& pts, double r_min);
// The largest radius whose pure-arc fillets fit (fit_diag(pts, r).deficit >= 0): min over the edges of
// 0.999·L_e / (tan(ang_e/2) + tan(ang_{e+1}/2)) after the same simplification. 1e300 when no corner.
// A FIT failure carries it as its measurement (Round SD, docs/orders/sd-small-order.md).
double fit_r_max(const std::vector<Vec3>& pts);

double seg_true_length(const Segment& s, bool* degenerate = nullptr);
Vec3 seg_true_point(const Segment& s, double t);    // t ∈ [0,1], proportional to arc length
Vec3 seg_true_tangent(const Segment& s, double t);  // unit tangent, in the a→b direction
double path_true_length_mm(const std::vector<Segment>& segs);
std::vector<Segment> reversed_segs(const std::vector<Segment>& segs);

double segment_aabb_dist_exact(Vec3 a, Vec3 b, Aabb box);
double seg_true_aabb_dist(const Segment& s, Aabb box);

constexpr double kPieceSag = 0.01;  // upper bound of the sagitta of an arc piece (mm)
// Chord pieces of a segment: {(a,b)} for a line, pieces of sagitta ≤ kPieceSag for an arc, one chord for a frameless arc.
std::vector<std::pair<Vec3, Vec3>> seg_pieces(const Segment& s);
// Upper bound of the distance from a piece to the true curve: kPieceSag for an arc with a frame, else 0.
double seg_piece_sag(const Segment& s);
double line_aabb_dist(Vec3 p, Vec3 dir, Aabb box);

struct BendLb {
  double lb = 1e300;
  const char* term = "none";
  int box = -1;
};
BendLb bend_lower_bound(Vec3 p, Vec3 axis, double r_min, double straight_mm,
                        const std::vector<Aabb>& boxes);
// The same bound for one box (box = 0).
BendLb bend_lower_bound_box(Vec3 p, Vec3 axis, double r_min, double straight_mm, const Aabb& box);

}  // namespace obrussa
