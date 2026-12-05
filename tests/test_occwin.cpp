#include "catch_amalgamated.hpp"
#include "obrussa/occ_bridge.h"
#include "obrussa/occupancy.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/traynet.h"
#include "obrussa/verifier.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

// S-1a (docs/orders/s1a-ship-order.md): the per-leg grid window. A window is a grid sized from one leg's box and a
// margin, painted from an index of the document's solids. It changes how much of a ship a leg's grid has to
// cover, never what the verifier signs.

using namespace obrussa;

namespace {

bool env_on(const char* k) {
  const char* v = std::getenv(k);
  return v && *v && *v != '0';
}

bool require_occt(const char* what) {
  if (occ_available()) return true;
  if (env_on("OBRUSSA_REQUIRE_OCCT")) FAIL("OCCT required but not built: " << what);
  SKIP("OCCT not built");
  return false;
}

Session fresh() {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.dnv.v1.json", &err));
  REQUIRE(err.empty());
  s.new_document();
  return s;
}

Spec power20() {
  Spec s;
  s.id = "s_power_20";
  s.od_mm = 20;
  s.r_min_mm = 80;
  s.sys = SystemKind::lv_power;
  s.solver = SolverKind::cable;
  return s;
}

std::string put_box(Session* s, Vec3 size, Vec3 centre, bool tray) {
  Xform xf;
  xf.t = centre;
  const CmdOut o = s->add_box(size, xf);
  REQUIRE(o.ok);
  if (tray) REQUIRE(s->set_corridor(o.id, true, 0.4).ok);
  return o.id;
}

void put_port(Session* s, const char* id, Vec3 p, Vec3 axis) {
  Port q;
  q.id = id;
  q.p_local = p;
  q.axis_local = axis;
  q.sys = SystemKind::lv_power;
  q.spec_id = "s_power_20";
  REQUIRE(s->define_port(q).ok);
}

// One tray along x (length len, 300 x 100, centreline z 1200) and two ports 400 mm under it, 200 mm in from its ends.
void one_tray(Session* s, double len) {
  put_box(s, {len, 300, 100}, {len / 2, 0, 1200}, true);
  REQUIRE(s->add_spec(power20()).ok);
  put_port(s, "pA", {200, 0, 800}, {0, 0, 1});
  put_port(s, "pB", {len - 200, 0, 800}, {0, 0, 1});
}

std::vector<Vec3> tray_pts(const Session& s) {
  const Spec& sp = s.doc.specs.at("s_power_20");
  const Port &A = s.doc.ports.at("pA"), &B = s.doc.ports.at("pB");
  const TnGraph g = tn_with_ports(tn_island_graph(s.doc, s.pack, sp), s.pack, sp, port_world_p(s.doc, A),
                                  port_world_axis(s.doc, A), port_world_p(s.doc, B), port_world_axis(s.doc, B));
  const auto list = tn_kshortest(g, s.pack, sp, 1, 1000);
  REQUIRE(list.size() == 1);
  return list[0].pts;
}

bool grids_equal(const Occupancy& a, const Occupancy& b) {
  return a.nx == b.nx && a.ny == b.ny && a.nz == b.nz && a.cell == b.cell && a.origin.x == b.origin.x &&
         a.origin.y == b.origin.y && a.origin.z == b.origin.z && a.min_cost_milli == b.min_cost_milli &&
         a.blocked == b.blocked && a.cost_milli == b.cost_milli;
}

bool blocked_at(const Occupancy& g, Vec3 p) {
  int x, y, z;
  if (!g.world_to_cell(p, &x, &y, &z)) return true;
  return g.is_blocked(x, y, z);
}

}  // namespace

TEST_CASE("S-1a a window that is the whole grid builds the grid the window-less call builds", "[occwin]") {
  if (!require_occt("occwin differential")) return;
  struct Row {
    const char* tag;
    int n_obstacle;
    bool tray;
  };
  for (const Row& row : {Row{"obstacles and a tray", 5, true}, Row{"obstacles only", 4, false},
                         Row{"a tray only", 0, true}}) {
    INFO(row.tag);
    Session s = fresh();
    REQUIRE(s.add_spec(power20()).ok);
    if (row.tray) put_box(&s, {2400, 300, 100}, {1200, 0, 600}, true);
    for (int i = 0; i < row.n_obstacle; ++i)
      put_box(&s, {150.0 + 40 * i, 220, 180}, {300.0 + 450 * i, 40.0 * i - 60, 300.0 + 70 * i}, false);
    const Spec& sp = s.doc.specs.at("s_power_20");
    const Occupancy whole = build_occupancy(s.doc, s.pack, sp, sp.sys, {100, -100, 100}, {900, 100, 500});
    const OccIndex ix = make_occ_index(s.doc);
    const Occupancy win =
        build_occupancy(s.doc, s.pack, sp, sp.sys, whole.core.mn, whole.core.mx, {}, false, false, &ix);
    CHECK(grids_equal(whole, win));
    const auto n_blocked = std::count(whole.blocked.begin(), whole.blocked.end(), uint8_t{1});
    const auto n_cheap = std::count_if(whole.cost_milli.begin(), whole.cost_milli.end(),
                                       [](uint16_t c) { return c < 1000; });
    INFO("blocked " << n_blocked << " cheap " << n_cheap << " cells " << whole.blocked.size());
    CHECK((row.n_obstacle == 0 || n_blocked > 0));
    CHECK((!row.tray || n_cheap > 0));
  }
}

TEST_CASE("S-1a a window paints the solids that cross its edge and the solids deep inside it", "[occwin]") {
  if (!require_occt("occwin edge")) return;
  Session s = fresh();
  REQUIRE(s.add_spec(power20()).ok);
  put_box(&s, {400, 400, 400}, {0, 0, 0}, false);      // x -200..200, crosses the window's min x edge (100)
  put_box(&s, {400, 400, 400}, {1000, 0, 0}, false);   // x 800..1200, crosses the window's max x edge (700)
  put_box(&s, {400, 400, 400}, {5000, 0, 0}, false);   // far outside the window
  const Spec& sp = s.doc.specs.at("s_power_20");
  const OccIndex ix = make_occ_index(s.doc);
  const Occupancy g = build_occupancy(s.doc, s.pack, sp, sp.sys, {100, -50, -50}, {700, 50, 50}, {}, false, false, &ix);
  // The edge solids block what lies inside them and inside the window.
  CHECK(blocked_at(g, {150, 0, 0}));
  CHECK(blocked_at(g, {750, 0, 0}));
  // What is 100 mm off a solid is free: the inflation is under 40 mm for this cable.
  CHECK_FALSE(blocked_at(g, {330, 0, 0}));
  CHECK_FALSE(blocked_at(g, {650, 0, 0}));
  CHECK_FALSE(blocked_at(g, {400, 0, 0}));
  // A window stays the size of its box, whatever else the document holds: the window-less grid of the same box
  // widens to hold the far solid and is several times larger.
  const Occupancy whole = build_occupancy(s.doc, s.pack, sp, sp.sys, {100, -50, -50}, {700, 50, 50});
  INFO("window " << g.blocked.size() << " cells, window-less " << whole.blocked.size());
  CHECK(g.blocked.size() * 4 < whole.blocked.size());
}

TEST_CASE("S-1a a window grid never goes below the cell the caller asks for", "[occwin]") {
  if (!require_occt("occwin min_cell")) return;
  Session s = fresh();
  REQUIRE(s.add_spec(power20()).ok);
  put_box(&s, {200, 200, 200}, {0, 0, 0}, false);
  const Spec& sp = s.doc.specs.at("s_power_20");
  OccIndex ix = make_occ_index(s.doc);
  const Occupancy fine = build_occupancy(s.doc, s.pack, sp, sp.sys, {-100, -100, -100}, {400, 100, 100}, {}, false, false, &ix);
  CHECK(fine.cell < 12.0);
  ix.min_cell = 12.0;
  const Occupancy floored =
      build_occupancy(s.doc, s.pack, sp, sp.sys, {-100, -100, -100}, {400, 100, 100}, {}, false, false, &ix);
  CHECK(floored.cell == 12.0);
  ix.min_cell = fine.cell / 2;  // below the spec's own cell: the spec's cell stays
  const Occupancy under =
      build_occupancy(s.doc, s.pack, sp, sp.sys, {-100, -100, -100}, {400, 100, 100}, {}, false, false, &ix);
  CHECK(under.cell == fine.cell);
  CHECK(floored.blocked.size() < fine.blocked.size());
}

TEST_CASE("S-1a a windowed via solve gives the whole-grid solve's path on straight legs, and the verifier signs it", "[occwin]") {
  if (!require_occt("occwin straight")) return;
  Session s = fresh();
  one_tray(&s, 3000);
  const Spec& sp = s.doc.specs.at("s_power_20");
  const std::vector<Vec3> pts = tray_pts(s);
  const Port &A = s.doc.ports.at("pA"), &B = s.doc.ports.at("pB");
  const Occupancy occ = via_occupancy(s.doc, s.pack, A, B, sp);
  ViaStat vs0;
  const SolveResult whole = solve_via_waypoints(occ, s.doc, s.pack, sp, pts, &vs0);
  INFO(whole.code << " " << whole.detail);
  REQUIRE(whole.ok);
  OccIndex ix = make_occ_index(s.doc);
  ix.min_cell = s.pack.cell_mm_max;
  ViaStat vs1;
  ViaWinStat ws;
  const SolveResult win = solve_via_waypoints_windowed(s.doc, s.pack, ix, sp, A, B, pts, 1500, false, &vs1, &ws);
  INFO(win.code << " " << win.detail);
  REQUIRE(win.ok);
  CHECK(win.origin == "via");
  CHECK(vs1.n_astar == 0);
  CHECK(vs1.n_leg == vs0.n_leg);
  CHECK(ws.n_win >= 2 + vs1.n_leg);  // the two stubs and a thin grid for every leg
  CHECK(ws.cells_max < static_cast<long long>(occ.blocked.size()) + 1);
  REQUIRE(win.segs.size() == whole.segs.size());
  for (size_t i = 0; i < win.segs.size(); ++i) {
    CHECK((win.segs[i].a - whole.segs[i].a).length() < 1e-6);
    CHECK((win.segs[i].b - whole.segs[i].b).length() < 1e-6);
  }
  const CmdOut v = s.verify_candidate("pA", "pB", sp.id, 1, win);
  INFO(v.code << " " << v.error);
  CHECK(v.ok);
  CHECK(s.doc.runs.empty());
}

TEST_CASE("S-1a a window grid frees the cells round a port that sits on a solid, so the stub can leave", "[occwin]") {
  if (!require_occt("occwin port bubble")) return;
  // A solid under each end with its port a few millimetres over the top face, as a port sits on its own equipment.
  // The inflation blocks the cell the port is in (a window grid's cells are the pack's coarsest, 20 mm), and the
  // grid has to give back the cells whose centre a cable can pass (the bubble) for the stub to leave. The port is
  // on its leg grid's cell edge, so which cell it falls in follows its height; the height is the first of a few
  // that puts the port in a blocked cell of the bare grid.
  int n_premise = 0, n_ok = 0;
  for (double off = 1; off <= 9.5; off += 1) {
    Session s = fresh();
    put_box(&s, {3000, 300, 100}, {1500, 0, 1200}, true);
    REQUIRE(s.add_spec(power20()).ok);
    const std::string ea = put_box(&s, {300, 300, 200}, {200, 0, 700}, false);
    const std::string eb = put_box(&s, {300, 300, 200}, {2800, 0, 700}, false);
    for (const auto& e : {std::make_pair("pA", ea), std::make_pair("pB", eb)}) {
      Port q;
      q.id = e.first;
      q.instance_id = e.second;
      q.p_local = {0, 0, 100 + off};
      q.axis_local = {0, 0, 1};
      q.sys = SystemKind::lv_power;
      q.spec_id = "s_power_20";
      REQUIRE(s.define_port(q).ok);
    }
    const Spec& sp = s.doc.specs.at("s_power_20");
    const std::vector<Vec3> pts = tray_pts(s);
    const Port &A = s.doc.ports.at("pA"), &B = s.doc.ports.at("pB");
    OccIndex ix = make_occ_index(s.doc);
    ix.min_cell = s.pack.cell_mm_max;
    // The grids the stub legs get, without the bubble.
    const double thin = 2.0 * s.pack.cell_mm_max;
    auto bare = [&](Vec3 p, Vec3 q) {
      Aabb e;
      e.expand(p);
      e.expand(q);
      e.mn = e.mn - Vec3{thin, thin, thin};
      e.mx = e.mx + Vec3{thin, thin, thin};
      return build_occupancy(s.doc, s.pack, sp, sp.sys, e.mn, e.mx, {}, false, false, &ix);
    };
    if (!blocked_at(bare(pts[0], pts[1]), pts[0]) || !blocked_at(bare(pts[pts.size() - 2], pts.back()), pts.back())) continue;
    ++n_premise;
    const SolveResult win = solve_via_waypoints_windowed(s.doc, s.pack, ix, sp, A, B, pts, 1500, false);
    INFO("offset " << off << " " << win.code << " " << win.detail);
    if (!win.ok) continue;  // the port's cell centre is within half a cable of the face: no bubble frees it
    ++n_ok;
    CHECK(s.verify_candidate("pA", "pB", sp.id, 1, win).ok);
    break;
  }
  CHECK(n_premise >= 1);
  CHECK(n_ok == 1);
}

TEST_CASE("S-1a the port bubble leaves blocked the cells a solid beside the port still holds", "[occwin]") {
  if (!require_occt("occwin bubble keeps")) return;
  Session s = fresh();
  one_tray(&s, 3000);
  const Spec& sp = s.doc.specs.at("s_power_20");
  const Port &A = s.doc.ports.at("pA"), &B = s.doc.ports.at("pB");
  const Vec3 pA = port_world_p(s.doc, A);
  const double r = std::max(2.0 * sp.od_mm + sp.r_min_mm, 10.0);  // the stub reach the bubble is carved to
  // A wall whose face is 121 mm from the port, a few millimetres past the bubble's edge: the cells of the bubble
  // within half a cable of the face are inside what the cable cannot cross, and have to stay blocked.
  put_box(&s, {300, 300, 400}, {pA.x + 121 + 150, pA.y, pA.z}, false);
  const Occupancy occ = via_occupancy(s.doc, s.pack, A, B, sp);
  int n_near = 0, n_free = 0;
  for (int z = 0; z < occ.nz; ++z)
    for (int y = 0; y < occ.ny; ++y)
      for (int x = 0; x < occ.nx; ++x) {
        const Vec3 c = occ.cell_center(x, y, z);
        if ((c - pA).length() > r || c.x < pA.x + 121 - 0.5 * sp.od_mm + 1e-6 || c.x > pA.x + 121) continue;
        if (c.y < pA.y - 150 || c.y > pA.y + 150 || c.z < pA.z - 200 || c.z > pA.z + 200) continue;
        ++n_near;
        n_free += occ.is_blocked(x, y, z) ? 0 : 1;
      }
  INFO("cell " << occ.cell << " near " << n_near << " free " << n_free);
  CHECK(n_near > 0);
  CHECK(n_free == 0);
}

TEST_CASE("S-1a a leg that line of sight cannot join gets a wider grid, and a window too narrow to detour says so", "[occwin]") {
  if (!require_occt("occwin detour")) return;
  Session s = fresh();
  one_tray(&s, 3000);
  const Spec& sp = s.doc.specs.at("s_power_20");
  const std::vector<Vec3> pts = tray_pts(s);
  // A solid across the run along the tray. The waypoints were laid before it came.
  put_box(&s, {200, 160, 120}, {1500, 0, 1200}, false);
  const Port &A = s.doc.ports.at("pA"), &B = s.doc.ports.at("pB");
  const Occupancy occ = via_occupancy(s.doc, s.pack, A, B, sp);
  ViaStat vs0;
  const SolveResult whole = solve_via_waypoints(occ, s.doc, s.pack, sp, pts, &vs0);
  INFO(whole.code << " " << whole.detail);
  REQUIRE(vs0.n_astar >= 1);  // the premise: the whole grid had to search
  OccIndex ix = make_occ_index(s.doc);
  {
    // The spec's own cell, as the whole grid has: the same search, so the same answer. (The pool's coarser floor,
    // pack.cell_mm_max, is a yield choice and is not compared here.)
    ViaStat vs;
    ViaWinStat ws;
    const SolveResult wide = solve_via_waypoints_windowed(s.doc, s.pack, ix, sp, A, B, pts, 1500, false, &vs, &ws);
    INFO(wide.code << " " << wide.detail);
    CHECK(wide.ok == whole.ok);
    CHECK(vs.n_astar == vs0.n_astar);
    CHECK(ws.n_win == 2 + vs.n_leg + vs.n_astar);  // stubs, a thin grid per leg, a wide one per searched leg
  }
  ix.min_cell = s.pack.cell_mm_max;
  {
    ViaStat vs;
    ViaWinStat ws;
    const SolveResult tight = solve_via_waypoints_windowed(s.doc, s.pack, ix, sp, A, B, pts, 10, false, &vs, &ws);
    CHECK_FALSE(tight.ok);
    CHECK(tight.code == "VIA_BLOCKED");
    CHECK(vs.blocked_leg >= 1);
  }
}

TEST_CASE("S-1a the window of a long leg is the size of the leg, not of the ship", "[occwin]") {
  if (!require_occt("occwin long leg")) return;
  long long cells[2] = {0, 0};
  for (int far_tray = 0; far_tray < 2; ++far_tray) {
    Session s = fresh();
    one_tray(&s, 40000);
    // A second tray 30 m off the leg: a window-less grid widens the world to hold it, a window does not.
    if (far_tray) put_box(&s, {40000, 300, 100}, {20000, 30000, 1200}, true);
    const Spec& sp = s.doc.specs.at("s_power_20");
    const std::vector<Vec3> pts = tray_pts(s);
    OccIndex ix = make_occ_index(s.doc);
    ix.min_cell = s.pack.cell_mm_max;
    ViaWinStat ws;
    const SolveResult r = solve_via_waypoints_windowed(s.doc, s.pack, ix, sp, s.doc.ports.at("pA"),
                                                       s.doc.ports.at("pB"), pts, 1500, false, nullptr, &ws);
    INFO(r.code << " " << r.detail);
    REQUIRE(r.ok);
    cells[far_tray] = ws.cells_max;
    CHECK(ws.cells_max < 400000);  // 38 m of leg at 20 mm: about 1900 x 12 x 12 cells
    CHECK(ws.cells_max > 1000);
  }
  CHECK(cells[0] == cells[1]);
}

namespace {

std::filesystem::path scene_file() {
  return std::filesystem::path(OBRUSSA_PACKS_DIR).parent_path() / "bench" / "er" / "pt1.scene.json";
}

std::string slurp(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  REQUIRE(f);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// What a pool file says about its candidates: the candidates, the pairs, the specs and the trays. The cost block
// (clocks, and the window's grid counts) and the window echoes are left out.
std::string pool_without_clock(const std::filesystem::path& p) {
  std::string err;
  const Json root = parse_json(slurp(p), &err);
  REQUIRE(err.empty());
  Json c = Json::obj();
  for (const char* k : {"cands", "pairs", "specs", "trays", "k", "lanes", "tray_fill_max"}) c.o[k] = root.at(k);
  for (Json& cand : c.o["cands"].a) {  // a candidate's own clocks
    cand.o.erase("t_solve");
    cand.o.erase("t_verify");
  }
  return dump_json(c);
}

}  // namespace

TEST_CASE("S-1a CandidatePool with a window finds the candidates it finds without one", "[occwin]") {
  if (!require_occt("occwin pool")) return;
  if (!std::filesystem::exists(scene_file())) SKIP("bench/er/pt1.scene.json not found");
  auto dir = std::filesystem::temp_directory_path() / "obrussa_occwin_pool";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &err));
  Json bp = Json::obj();
  bp.o["scene"] = Json::str(scene_file().string());
  bp.o["out"] = Json::str((dir / "pt1.obrussa").string());
  REQUIRE(s.apply("BuildScene", bp).ok);
  // The pool without a window, with one at the default cell floor (the pack's coarsest cell), with the same floor
  // asked for, and with a floor five times as coarse.
  const char* const names[4] = {"off.json", "win.json", "win20.json", "win100.json"};
  Json costs[4];
  for (int w = 0; w < 4; ++w) {
    Json p = Json::obj();
    p.o["path"] = Json::str((dir / "pt1.obrussa").string());
    p.o["out"] = Json::str((dir / names[w]).string());
    p.o["k"] = Json::number(8);
    p.o["lanes"] = Json::number(1);
    Json pairs = Json::arr();
    pairs.a.push_back(Json::number(4));  // EC1, the cable pair
    p.o["pairs"] = pairs;
    if (w) p.o["via_window_mm"] = Json::number(1500);
    if (w == 2) p.o["via_cell_mm"] = Json::number(s.pack.cell_mm_max);
    if (w == 3) p.o["via_cell_mm"] = Json::number(5 * s.pack.cell_mm_max);
    Session w_s;
    REQUIRE(w_s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &err));
    const CmdOut o = w_s.apply("CandidatePool", p);
    INFO(o.code << " " << o.error);
    REQUIRE(o.ok);
    costs[w] = o.extra;
  }
  CHECK(pool_without_clock(dir / "off.json") == pool_without_clock(dir / "win.json"));
  CHECK(pool_without_clock(dir / "off.json") == pool_without_clock(dir / "win20.json"));
  CHECK(costs[0].at("n_ok").as_num() >= 1);
  CHECK(costs[0].at("n_ok").as_num() == costs[1].at("n_ok").as_num());
  // Only a windowed pool counts its grids.
  CHECK(costs[0].o.count("n_win") == 0);
  CHECK(costs[0].o.count("cells_max") == 0);
  CHECK(costs[1].at("n_win").as_num() >= 1);
  CHECK(costs[1].at("cells_max").as_num() > 0);
  // The default floor is the pack's coarsest cell, and a coarser one asked for makes the grids smaller.
  CHECK(costs[1].at("cells_max").as_num() == costs[2].at("cells_max").as_num());
  CHECK(costs[3].at("cells_max").as_num() < costs[2].at("cells_max").as_num());
}

TEST_CASE("S-1a the equipment index answers the point test as the plain loop does", "[occwin]") {
  if (!require_occt("occwin equip index")) return;
  Session s = fresh();
  REQUIRE(s.add_spec(power20()).ok);
  uint64_t rng = 0x9e3779b97f4a7c15ULL;
  auto next = [&](double lo, double hi) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return lo + (hi - lo) * static_cast<double>(rng >> 11) / 9007199254740992.0;
  };
  // Forty solids in a 3 m block, close enough that a point is often within reach of several, and two trays the
  // index has to leave out.
  for (int i = 0; i < 40; ++i)
    put_box(&s, {next(80, 420), next(80, 420), next(80, 420)}, {next(0, 3000), next(0, 3000), next(0, 3000)}, false);
  put_box(&s, {2000, 300, 100}, {1500, 1500, 1500}, true);
  put_box(&s, {300, 2000, 100}, {800, 1500, 900}, true);
  std::vector<Vec3> pts;
  for (int i = 0; i < 4000; ++i) pts.push_back({next(-200, 3200), next(-200, 3200), next(-200, 3200)});
  // Points a few millimetres either side of a solid's faces, where the answer turns.
  for (auto& kv : s.doc.instances) {
    if (is_prefer_corridor(s.doc, kv.second)) continue;
    const Aabb b = instance_aabb(s.doc, kv.second);
    for (double off : {-30.0, -5.0, -0.04, 0.0, 0.04, 5.0, 30.0})
      pts.push_back({b.mx.x + off, (b.mn.y + b.mx.y) / 2, (b.mn.z + b.mx.z) / 2});
  }
  const double eps = s.pack.eps_mm;
  for (int phase = 0; phase < 2; ++phase) {
    if (phase == 1) {  // every third solid loses its brep: a near one then answers by its box and ends the loop
      int n = 0;
      for (auto& kv : s.doc.instances)
        if (n++ % 3 == 0) s.doc.brep.erase(kv.second.body_id);
    }
    const EquipIndex ix = make_equip_index(s.doc);
    size_t n_solid = 0;
    for (auto& kv : s.doc.instances) n_solid += is_prefer_corridor(s.doc, kv.second) ? 0 : 1;
    CHECK(ix.items.size() == n_solid);
    int n_hit = 0, n_miss = 0, n_diff = 0;
    for (double rad : {10.0, 25.0})
      for (const Vec3& p : pts) {
        const bool plain = equip_hits_point(s.doc, p, rad, eps);
        const bool fast = equip_hits_point(s.doc, ix, p, rad, eps);
        n_diff += plain != fast;
        (plain ? n_hit : n_miss) += 1;
      }
    INFO("phase " << phase << ": hit " << n_hit << " miss " << n_miss);
    CHECK(n_diff == 0);
    CHECK(n_hit > 300);
    CHECK(n_miss > 300);
  }
  // The loop's answer depends on the order of the solids: a near solid with no brep answers by its box alone and
  // ends the loop with a miss, so a solid with a brep that holds the point answers hit only when it comes first.
  // Pairs of the two at one point (the first's near face is exactly the radius off it); which of a pair comes first
  // in the document is the ids' business, so both orders occur, and the index has to keep the document's.
  Session o = fresh();
  REQUIRE(o.add_spec(power20()).ok);
  std::vector<Vec3> centres;
  for (int i = 0; i < 60; ++i) {
    const Vec3 c{300.0 * (i % 10), 300.0 * (i / 10), 0};
    centres.push_back(c);
    const std::string a = put_box(&o, {100, 100, 100}, {c.x + 60, c.y, c.z}, false);
    o.doc.brep.erase(o.doc.instances.at(a).body_id);
    put_box(&o, {200, 200, 200}, c, false);
  }
  const EquipIndex ox = make_equip_index(o.doc);
  int n_miss_first = 0, n_hit_first = 0, n_order = 0;
  for (const Vec3& c : centres) {
    const bool plain = equip_hits_point(o.doc, c, 10.0, eps);
    (plain ? n_hit_first : n_miss_first) += 1;
    n_order += plain != equip_hits_point(o.doc, ox, c, 10.0, eps);
  }
  INFO("miss first " << n_miss_first << " hit first " << n_hit_first);
  CHECK(n_miss_first >= 10);  // the premise: both orders are in the document
  CHECK(n_hit_first >= 10);
  CHECK(n_order == 0);
}
