#pragma once
#include "obrussa/occupancy.h"

namespace obrussa {

// Defaults match pack cable_bend_extra / pipe_elbow_extra (tests pin these).
inline constexpr double kPipeElbowExtra = 80;
inline constexpr double kCableBendExtra = 15;

struct SolveResult {
  bool ok = false;
  std::string code;  // NO_PATH, TIMEOUT, START_BLOCKED, GOAL_BLOCKED, FIT
  std::string detail;
  std::vector<Segment> segs;
  SolverKind solver = SolverKind::cable;
  std::string via;
  unsigned worker_pid = 0;
  bool los_shortcut = false;  // stubs saw each other; A* not called
  bool via_ride = false;      // prefer-tray ride, not A* / LOS
  bool via_dip = false;       // take_via with va≈vb (one dip, not a ride)
  std::string via_miss;       // take_via gate that failed; empty if rode
  bool via_pts = false;       // prefer_ride produced va/vb (even if not taken)
  Vec3 via_s0{}, via_s1{}, via_va{}, via_vb{};
  bool aimed_exit = false;    // used the aimed-exit retry
  std::string aim = "aimed_none";
  std::string origin;          // which branch produced this result; empty on fail(...)
  bool time_cut = false;       // front() only: the wall clock (1.0 s diversity cut, 8 s budget)
                               // dropped later candidates
  int knees = 0;               // exits reached through knees: 1 port A, 2 port B, 3 both
  double fit_r = 0;            // FIT only: the largest radius that fits (fit_r_max), shown against r_min
};

SolveResult solve_cable(const Document& d, const RulePack& pack, const Port& a,
                        const Port& b, const Spec& spec, uint64_t seed);
SolveResult solve_pipe(const Document& d, const RulePack& pack, const Port& a,
                       const Port& b, const Spec& spec, uint64_t seed);
SolveResult solve_run(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                      const Spec& spec, uint64_t seed);
// R-2 ranker (docs/orders/rl-ranker-order.md). After the default solve (and its aimed retry) the ranker
// scores every exit choice RlEnum would list, less the default's copy and the current choice (the
// one the first candidate came from). When the top choice beats the current by ranker_tau() it is
// solved on the same grid; the session takes it only when it verifies and scores lower. Its time is
// kept out of the 1 s diversity cut.
struct RankChoice {
  int side = 0, kind = 0, index = 0;
  bool current = false;
  double score = 0;
  std::vector<double> f;  // kFeatN features (ranker.h)
};
struct RankOut {
  bool ran = false;    // the default solve reached the choices
  int top = -1;        // index into choices of the best non-current choice
  double margin = 0;   // score(top) - score(current); -inf (never fires) when no choice is current
  bool fired = false;  // margin >= ranker_tau(): res holds the top choice solved
  std::vector<RankChoice> choices;
  SolveResult res;
};

// N = pack.candidate_n. 1st A* best; later paths forbid prior sweep occupancy (diversity).
std::vector<SolveResult> solve_candidates(const Document& d, const RulePack& pack, const Port& a,
                                          const Port& b, const Spec& spec, uint64_t seed,
                                          RankOut* rk = nullptr);

// RlEnum (docs/orders/rl-env-order.md): one solve per exit choice, on the grid the default solve builds.
// side 0 = port A, 1 = port B, 2 = both. kind 0 = resample offset (index into port_resample_offsets),
// 1 = aimed exit toward the tray prefer_ride picks (index = lean × 2 + length), 2 = both ends at the
// aimed exit nearest the tray (the retry's pair). The other end keeps its pick. Never commits.
// f is the choice's ranker features, the same RankChoice::f the ranker sees (empty with a status).
struct ExitTry {
  int side = 0, kind = 0, index = 0;
  std::string status;  // "" = solved into res; else why the offset gives no exit: chain, oob, blocked, los
  double solve_s = 0;  // wall clock, not a result
  SolveResult res;
  std::vector<double> f;
};
struct ExitEnum {
  std::string code;  // the pair failed before any exit (START_BLOCKED:…)
  int pick_a = -1, pick_b = -1;  // the offsets pick_exit takes
  bool tray = false;             // prefer_ride found a tray to aim at
  std::vector<ExitTry> tries;
};
ExitEnum enumerate_exits(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                         const Spec& spec, uint64_t seed);

// Cancel token: in-process atomic + optional sidecar file for --solve worker.
void request_solver_cancel();
void clear_solver_cancel();
bool solver_cancelled();
void set_solver_cancel_file(std::string path);

// Measurement only. Off by default; BenchCorpus turns it on. Never changes a result.
void set_solver_probe(bool on);
bool solver_probe();

std::vector<Vec3> port_resample_offsets(Vec3 axis, double step, uint64_t seed);
bool prefer_ride(const Document& d, Vec3 a, Vec3 b, Vec3* va, Vec3* vb, double margin_mm = 0,
                 const Instance** tray_inst = nullptr);

// Tray minus equipment, sliced on the prefer_ride long axis. Not a verdict.
std::vector<Aabb> clip_support_islands(const Document& d, const RulePack& pack, const Spec& spec);

// The same value as clip_support_islands. It neither reads nor writes the memo (g_island_memo).
std::vector<Aabb> clip_support_islands_uncached(const Document& d, const RulePack& pack, const Spec& spec);

// The islands clip_support_islands returns, in its order, with the tray they lie on. An axis tray's
// island carries its piece of the tray centreline, c0 → c1, inset from the tray's end caps as
// prefer_slice_pt insets it. A prefer box that is not an axis tray has long_ax -1 and no centreline.
struct TrayIsland {
  std::string inst;           // the tray instance
  int long_ax = -1;           // local long axis; -1 = not an axis tray
  double t0 = 0, t1 = 0;      // the island on the local long axis
  Vec3 c0{}, c1{};            // centreline ends (world)
  Vec3 o{};                   // the tray's centre (world); local long coordinate = (p - o)·u
  Vec3 u{}, v{}, w{};         // world unit axes: u long, v and w across
  double hv = 0, hw = 0;      // half sizes along v and w
  Aabb box;                   // = clip_support_islands()[i]
};
std::vector<TrayIsland> tray_islands(const Document& d, const RulePack& pack, const Spec& spec);

// R-3a via sequences (docs/orders/rl-traynet-order.md). The grid a RecommendRun of a→b builds, bubbles
// carved at both ports.
Occupancy via_occupancy(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                        const Spec& spec, bool capsule_runs = false);
// A cable through waypoints pts (pts.front() = port A, pts[1] its stub end, pts[n-2] port B's stub
// end, pts.back() = port B). A leg without line of sight on g becomes an A* leg, simplified; the
// rest is finish without pull. Never verifies.
struct ViaStat {
  int n_leg = 0, n_astar = 0;
  int blocked_leg = -1;  // the first leg A* could not join
  bool timeout = false;  // an A* leg hit its wall clock
};
SolveResult solve_via_waypoints(const Occupancy& g, const Document& d, const RulePack& pack,
                                const Spec& spec, const std::vector<Vec3>& pts, ViaStat* st = nullptr);
// S-1a (docs/orders/s1a-ship-order.md): the same cable through the same waypoints, with a grid per leg in place
// of the one grid via_occupancy builds for the pair. A leg's grid covers the leg's box and margin_mm around it
// (build_occupancy window mode) with both ports' bubbles carved, so what a leg costs follows the leg and not the
// ship. The stub legs and the legs without line of sight are the ones that need a grid; the rest is finish
// without pull, which reads none. Never verifies, so the window changes what comes out, never what is signed.
struct ViaWinStat {
  int n_win = 0;            // grids built
  long long cells_max = 0;  // cells of the largest
  double t_win = 0;         // seconds spent building them
};
SolveResult solve_via_waypoints_windowed(const Document& d, const RulePack& pack, const OccIndex& ix,
                                         const Spec& spec, const Port& a, const Port& b,
                                         const std::vector<Vec3>& pts, double margin_mm, bool capsule_runs,
                                         ViaStat* st = nullptr, ViaWinStat* ws = nullptr);
// The solver's los (anonymous in solver.cpp). Same samples, same answer.
bool grid_los(const Occupancy& g, Vec3 a, Vec3 b);

// True when a solid that is not a prefer corridor comes within rad - eps of p: p inside its brep,
// or its brep distance below rad - eps, or a timed-out distance. The first solid near p without a
// brep answers by its box alone, and the loop stops there. The solver's own test, exported for the
// corpus generator (gen_scene) unchanged.
bool equip_hits_point(const Document& d, Vec3 p, double rad, double eps);

// S-1a: the same test against an index of the solids. Which solid answers does not depend on the index: the items keep
// the order d.instances iterates in, a query hands back the ones whose box is within rad + eps of p in that order, and
// the one-solid verdict is the loop body above. A ship has a few hundred solids and the island sampler asks for
// millions of points, so the plain loop is the cost that grows with the ship.
struct EquipIndex {
  struct Item {
    const Instance* inst = nullptr;
    Aabb box;
  };
  struct Node {
    Aabb box;
    int lo = 0, hi = 0;  // items [lo, hi) of `order`, for a leaf
    int left = -1, right = -1;
  };
  std::vector<Item> items;  // d.instances' order, prefer corridors and solids with no box left out
  std::vector<int> order;   // the leaves' permutation of item indices
  std::vector<Node> nodes;
  // Item indices, ascending, of the solids whose box lies within r of p (and possibly a few more).
  void near(Vec3 p, double r, std::vector<int>* out) const;
};
EquipIndex make_equip_index(const Document& d);
bool equip_hits_point(const Document& d, const EquipIndex& ix, Vec3 p, double rad, double eps);

}  // namespace obrussa
