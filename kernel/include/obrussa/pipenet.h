#pragma once
#include "obrussa/solver.h"
#include <map>
#include <string>
#include <vector>

namespace obrussa {

// P-1a (docs/orders/p1a-pipenet-order.md): a pipe through a rack network. There is no grid and no A*:
// the route is axis-aligned legs along rack centrelines, joined at crossings, so the occupancy cell cap
// never applies. A rack is an axis tray (tray_islands for the spec) whose centreline is clear of equipment.
// The result is never verified here; Session::ingest_solve verifies it and keeps nothing when it fails.
struct PnStat {
  int n_island = 0;  // axis islands tray_islands gave for the spec
  int n_rack = 0;    // stretches of their centrelines that clear equipment
  int n_chain = 0;   // stretches on one line joined into straight chains
  int n_node = 0;
  int n_leg = 0;                   // straight edges between nodes (both directions counted once)
  int n_conn_a = 0, n_conn_b = 0;  // connectors from a port end to a chain
  int n_pop = 0;                   // search states settled
  double build_ms = 0, search_ms = 0;
  int n_search = 0;  // P-1d: searches the k-best loop ran
  int n_soft = 0;    // P-1d: of them, routes on the graph that no heights could grade (grade_waste only)
};

// code when not ok: PN_NOT_PIPE, PN_WASTE, PN_WASTE_SLOPE, PN_PORT_AXIS, PN_NO_RACK, PN_NO_ROUTE, PN_LEG.
struct PnResult {
  SolveResult sr;
  PnStat st;
  std::vector<std::string> racks;  // instance ids the route runs along, in order
  double cost = 0;                 // the search's cost for the route: length plus pipe_elbow_extra per elbow, mm
};

// S-1a (docs/orders/s1a-ship-order.md): the racks of one spec, the one part of pn_routes' graph that costs per
// metre of tray and not per pair (a sample every 10 mm, each against the equipment). A pool that plans many pairs
// of one spec hands every call the same cache, and the first call fills it. Valid while the document is unchanged.
struct PnRack {
  std::string inst;
  int ax = 0;
  double lo = 0, hi = 0;
  Vec3 c{};
  double hz = 0;  // P-1d: half the height of the tray's section at the centreline, mm (a horizontal rack's z window)
};
struct PnCache {
  struct Entry {
    std::vector<PnRack> racks;
    int n_island = 0;
  };
  std::map<std::string, Entry> by_key;
};

// P-1d (docs/orders/p1d-waste-order.md): heights for the vertices of a polyline whose legs run along the world
// axes, so that every horizontal leg falls by a slope in [slope_lo, slope_hi] (a drop of slope × run) and every
// vertical leg falls by at least min_len. Vertex i has a band of allowed heights; the two ends are pinned
// (lo == hi). One forward pass gives the heights each vertex can have, one backward pass picks them, each the
// one nearest want[i] that still fits the next. Exact for a chain of difference constraints.
struct PnGradeLeg {
  double run = 0;      // horizontal length of the leg; 0 for a vertical leg
  double min_len = 0;  // a vertical leg: the least it may fall
};
struct PnZBand {
  double lo = -1e15, hi = 1e15;
};
bool pn_grade_z(const std::vector<PnGradeLeg>& legs, const std::vector<PnZBand>& band, const std::vector<double>& want,
                double slope_lo, double slope_hi, std::vector<double>* z, int* bad_vertex = nullptr);

// only: instance ids of the racks to use (empty = every axis tray the spec fits in). grade_waste (default off): a
// water_waste spec is planned with heights that give every leg its fall (pn_grade_z) in place of the PN_WASTE
// refusal; a route no heights can grade is PN_WASTE_SLOPE. It changes nothing for any other spec.
PnResult pn_route(const Document& d, const RulePack& pack, const Port& a, const Port& b, const Spec& spec,
                  const std::vector<std::string>& only = {}, bool grade_waste = false);

// P-1b (docs/orders/p1b-pnfallback-order.md): up to k routes, best first, all different as polylines. The first
// is pn_route's. The others are the best route under each ban of one part of a better route, a rack or a
// connector or hop leg, so a route that keeps every part of a better one and adds another is not offered. Equal
// costs come in the order of the bans. A miss with nothing to offer comes back as one result that is not ok,
// with the same code as pn_route's. The graph is built once.
std::vector<PnResult> pn_routes(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                                const Spec& spec, int k, const std::vector<std::string>& only = {},
                                PnCache* cache = nullptr, bool grade_waste = false);

// N-1 (docs/orders/n1-slots-order.md): route r in a height lane of its racks, dz above it (negative: below). Both end
// legs run along vertical port axes, so every vertex between the two ports moves by (0, 0, dz): every other leg keeps
// its direction and length, every elbow its angle and radius, and the two end legs get longer or shorter by dz. Not ok
// with code PN_LANE_AXIS when an end leg is not vertical, and PN_LEG when an end leg would turn round or come out
// shorter than 2·OD. A route that is not ok, or dz 0, comes back as it went in. Never verifies.
PnResult pn_lane(const PnResult& r, double dz, const Spec& spec);

}  // namespace obrussa
