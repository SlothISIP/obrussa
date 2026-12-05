#pragma once
#include "obrussa/solver.h"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace obrussa {

// R-3a synthetic tray nets (docs/orders/rl-traynet-order.md). A layout is boxes and candidate ports only;
// the session turns it into a document (GenTrayNet). Families: 1 ladder grid, 2 double spine with
// branches, 3 two levels joined by risers, 4 compartments behind bulkheads, 5 rings, 6 irregular.
enum TnRole {
  kTnTray = 0,     // prefer corridor
  kTnCabinet = 1,  // a port sits on its top face
  kTnPillar = 2,   // in a crossing's corner: a turn's fillet can hit it, a straight pass cannot
  kTnDuct = 3,     // across a tray: splits it into two islands
  kTnSide = 4,     // into a tray from one side, over its centreline: the island stays whole
  kTnWall = 5,     // a bulkhead piece (family 4)
};
struct TnBox {
  Vec3 c{}, size{};
  int role = kTnTray;
};
struct TnPort {
  Vec3 p{}, axis{};
  int tray = -1;  // the tray box whose centreline is above it
};
struct TnLayout {
  int family = 0;
  uint64_t seed = 0;
  int n_tray = 0;
  std::vector<TnBox> boxes;   // trays first, then the rest
  std::vector<TnPort> ports;  // candidates; GenTrayNet picks the pairs among them
};
constexpr int kTnFamilies = 6;
// false (with *err) on a bad family or n_tray, or when no attempt placed enough ports.
bool tn_layout(int family, uint64_t seed, int n_tray, TnLayout* out, std::string* err);
// FNV-1a over boxes and ports rounded to 0.01 mm. A regenerated document never has the same ULIDs;
// its layout has the same fingerprint.
uint64_t tn_layout_fp(const TnLayout& L);

// The portal graph of one spec. Nodes are the axis-tray islands (tray_islands, sorted by their
// centrelines), then port A and port B. An edge joins two islands by the closest points of their
// centrelines (a crossing is one point); parallel islands side by side get an S hop each way.
// Edges never look at equipment: that is what the via solve and the verifier judge.
enum TnEdgeKind { kTnContact = 0, kTnHop = 1, kTnPortEdge = 2 };
struct TnNode {
  int island = -1;  // index into tray_islands(); -1 for a port
  Vec3 c0{}, c1{};  // centreline; a port: its point and its stub end
  Aabb box;
};
struct TnEdge {
  int a = -1, b = -1;  // a < b; a port edge has the island as a
  int kind = kTnContact;
  Vec3 pa{}, pb{};     // portal on a's centreline, portal on b's (a port edge: pb = pa)
  double u_est = 0;    // the part of pa→pb outside both boxes
};
struct TnGraph {
  int n_island = 0;  // node n_island is port A, n_island + 1 port B (after tn_with_ports)
  std::vector<TnNode> nodes;
  std::vector<TnEdge> edges;
  std::vector<std::vector<int>> adj;  // edge ids per node, ascending
  uint64_t fp = 0;                    // islands and edges rounded to 0.01 mm
};
TnGraph tn_island_graph(const Document& d, const RulePack& pack, const Spec& spec);
// The islands whose centreline the port's axis ray crosses (within 1 mm), between 2·OD and
// clip_end + span + r_min from the port; *e gets the crossing points.
std::vector<int> tn_port_islands(const TnGraph& g, const RulePack& pack, const Spec& spec, Vec3 p,
                                 Vec3 axis, std::vector<Vec3>* e = nullptr);
// A copy of g with ports A and B and their edges.
TnGraph tn_with_ports(const TnGraph& g, const RulePack& pack, const Spec& spec, Vec3 pA, Vec3 axA,
                      Vec3 pB, Vec3 axB);
// Fewest islands on any path between two ports' islands (0 when none), by BFS over island edges.
int tn_island_hops(const TnGraph& g, const std::vector<int>& from, const std::vector<int>& to);

// Up to k sequences port A → port B over simple node paths, cheapest first. Cost is the waypoint
// polyline's length plus cable_bend_extra per corner, simplified as fit_line_arc simplifies it.
// A prefix whose polyline cannot take pure r_min arcs (with 2·OD straight at both ports) is cut.
// open_tail (ER-2, docs/orders/er-tn-fallback-order.md): the prefix's last edge is not room-checked, since its
// end point is not a corner yet and the next edge can continue straight through it. Off is the behaviour
// rl/data/tn1 was frozen on.
struct TnSeq {
  std::vector<int> nodes;  // port A, islands…, port B
  std::vector<int> edges;
  std::vector<Vec3> pts;   // pA, stub end A, portals…, stub end B, pB (solve_via_waypoints)
  double cost = 0;
  double len = 0;
  int corners = 0;
};
struct TnKStat {
  int pops = 0;
  int pushed = 0;
  int cut_fit = 0;  // prefixes cut by the arc room check
  int dup = 0;      // complete paths whose polyline an earlier one already had
  bool cap = false; // stopped at pop_cap
};
std::vector<TnSeq> tn_kshortest(const TnGraph& g, const RulePack& pack, const Spec& spec, int k,
                                int pop_cap, TnKStat* st = nullptr, bool open_tail = false);

// Rebuilds the sequence tn_kshortest would emit for this edge list: the same contrib points, the same
// eval_poly (dedupe, joint drop, arc room, keep). ok is false with why "PATH" (not a simple path from
// port A to port B over g) or "ROOM" (the arc room check refuses the polyline).
struct TnSeqOf {
  bool ok = false;
  std::string why;
  TnSeq seq;
};
TnSeqOf tn_seq_of(const TnGraph& g, const RulePack& pack, const Spec& spec, const std::vector<int>& edges);

// ER-3 (docs/orders/er-lanes-order.md): a sequence's polyline laid in a lane, shift_mm to the right of
// travel (negative: left). Waypoints that only split a straight run are dropped, every other waypoint from
// the corner after port A's stub to the corner before port B's moves sideways by the miter of its two legs'
// horizontal right normals, and a waypoint between vertical legs takes the shift its neighbours give,
// blended by length. Each port is left along its own axis and reaches the lane through an S-bend of two
// r_min fillets after 2·OD (exit_chain's construction), when the axis run to the port's first corner holds
// the S-bend and that corner's fillet; otherwise that corner keeps lane 0 and the lane is reached along the
// leg after it. shift_mm 0, or a polyline of fewer than 5 waypoints, comes back as it went in.
// N-1 (docs/orders/n1-slots-order.md): rise_mm lifts the lane by that much (negative: lowers it), a layer of the
// tray's section. Every waypoint the lane moves also moves up by rise_mm. At a port end the part of the lift that
// lies across the port's axis joins the S-bend's offset, and the part along it moves that corner along the axis (a
// vertical port's corner goes up or down its stub). rise_mm 0 is the lane above, bit for bit.
std::vector<Vec3> tn_lane_pts(const std::vector<Vec3>& pts, double shift_mm, const Spec& spec,
                              const RulePack& pack, double rise_mm = 0);

// Picks up to want disjoint pairs among candidate ports (by index), each at least min_isl islands
// apart, pairs max_isl apart first, and ok(i, j) when given. attach[i] = tn_port_islands of candidate
// i. Deterministic in seed.
std::vector<std::pair<int, int>> tn_pick_pairs(const TnGraph& g,
                                               const std::vector<std::vector<int>>& attach,
                                               uint64_t seed, int want, int min_isl, int max_isl,
                                               const std::function<bool(int, int)>& ok = {});

}  // namespace obrussa
