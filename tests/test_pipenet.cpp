#include "catch_amalgamated.hpp"
#include "obrussa/occ_bridge.h"
#include "obrussa/pipenet.h"
#include "obrussa/session.h"
#include "obrussa/verifier.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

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

Spec pipe_spec(SystemKind sys, double od, double r_min) {
  Spec s;
  s.od_mm = od;
  s.r_min_mm = r_min;
  s.sys = sys;
  s.solver = SolverKind::pipe;
  return s;
}

// A ship-sized block, 20 m × 4 m × 12 m. A bridge console at the top of a riser, a pump in the engine room at
// the far end of a main rack, and a second rack that joins nothing. Every port stands 30 mm off its device.
struct Ship {
  Session s;
  std::string spec, pa, pb, pc, riser, main_rack, main_rack2, decoy_rack, pillar, alt_rack, alt2_rack;
  double riser_y = 0;
};

std::string put_box(Session& s, Vec3 size, Vec3 centre, bool rack) {
  Xform xf;
  xf.t = centre;
  auto o = s.add_box(size, xf);
  REQUIRE(o.ok);
  if (rack) REQUIRE(s.set_corridor(o.id, true, 0.4).ok);
  return o.id;
}

std::string put_port(Session& s, Vec3 p, Vec3 axis, SystemKind sys, const std::string& spec) {
  Port q;
  q.p_local = p;
  q.axis_local = axis;
  q.sys = sys;
  q.spec_id = spec;
  auto o = s.define_port(q);
  REQUIRE(o.ok);
  return o.id;
}

struct ShipOpts {
  double riser_y = 0;        // the riser's y; port A and the console follow it (the main rack is at y = 200)
  double port_dy = 0;        // port A's y offset from the riser's centreline
  bool pillar = false;       // a pillar across the main rack's centreline at x = 10000
  double main_gap = 0;       // the main rack is two boxes with this much air between them, mid-way
  bool hop_block = false;    // a box across the hop from the riser to the main rack
  bool stub_plate = false;   // a thin plate across port A's stub, clear of the port itself
  bool stub_plate_b = false; // the same across port B's stub
  bool conn_block = false;   // a box across the connector from port A's stub to the riser (with port_dy = 1000)
  SystemKind sys = SystemKind::water_potable;
  SolverKind solver = SolverKind::pipe;
  Vec3 axis_a{0, 0, -1};
  Vec3 axis_b{0, 0, 1};
  double len = 20000;        // x extent of the block, mm
  double main_h = 200;       // the main rack's height, mm (P-1d: a waste pipe falls inside it)
  double alt_h = 0;          // > 0: a second main rack this high beside the first, at y = -300
  double pin_z = 0;          // > 0: a 100 × 100 × 300 box in the main rack at x = 10000, centred at this z
  double b_up = 0;           // the pump and port B stand this much higher
  double alt2_h = 0;         // > 0: a third main rack this high at y = -600, against the second
  double slope_min = 0;      // the spec's own fall (0: the verifier's 0.02)
  bool sump = false;         // a low tank beside the riser, its port (pc) facing the riser: a pipe from it to port A climbs
};

void build_ship(Ship& sh, const ShipOpts& o = {}) {
  std::string err;
  REQUIRE(sh.s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &err));
  REQUIRE(err.empty());
  sh.s.new_document();
  Spec sp = pipe_spec(o.sys, 50, 75);
  sp.solver = o.solver;
  sp.slope_min = o.slope_min;
  sh.spec = sh.s.add_spec(sp).id;
  sh.riser_y = o.riser_y;
  sh.riser = put_box(sh.s, {300, 300, 9500}, {1500, o.riser_y, 6250}, true);
  const double L = o.len;
  if (o.main_gap > 0) {
    const double xm = (L + 1000) / 2, w = (L - 1000 - o.main_gap) / 2;  // two halves of width w, centred on xm ± (gap + w) / 2
    sh.main_rack = put_box(sh.s, {w, 300, o.main_h}, {xm - (o.main_gap + w) / 2, 200, 2000}, true);
    sh.main_rack2 = put_box(sh.s, {w, 300, o.main_h}, {xm + (o.main_gap + w) / 2, 200, 2000}, true);
  } else {
    sh.main_rack = put_box(sh.s, {L - 1000, 300, o.main_h}, {(L + 1000) / 2, 200, 2000}, true);
  }
  if (o.alt_h > 0) sh.alt_rack = put_box(sh.s, {L - 1000, 300, o.alt_h}, {(L + 1000) / 2, -300, 2000}, true);
  if (o.alt2_h > 0) sh.alt2_rack = put_box(sh.s, {L - 1000, 300, o.alt2_h}, {(L + 1000) / 2, -600, 2000}, true);
  if (o.pin_z > 0) put_box(sh.s, {100, 100, 300}, {10000, 200, o.pin_z}, false);
  sh.decoy_rack = put_box(sh.s, {L - 2000, 300, 200}, {L / 2, -1800, 6000}, true);
  put_box(sh.s, {1000, 1000, 600}, {1500, o.riser_y + o.port_dy, 11700}, false);  // bridge console, underside z 11400
  put_box(sh.s, {1000, 1000, 800}, {L - 1500, 200, 1000 + o.b_up}, false);  // pump, top z 1400
  for (int k = 0; k < static_cast<int>((L - 2000) / 1500); ++k) put_box(sh.s, {800, 600, 1200}, {2000.0 + 1500.0 * k, 1500, 600}, false);
  if (o.pillar) sh.pillar = put_box(sh.s, {100, 100, 100}, {10000, 200, 2000}, false);
  if (o.stub_plate) put_box(sh.s, {400, 400, 40}, {1500, o.riser_y + o.port_dy, 11290}, false);  // z 11270..11310
  if (o.stub_plate_b) put_box(sh.s, {400, 400, 40}, {L - 1500, 200, 1520}, false);  // z 1500..1540
  if (o.conn_block) put_box(sh.s, {200, 200, 600}, {1500, o.riser_y + o.port_dy / 2, 11000}, false);
  if (o.hop_block) put_box(sh.s, {200, 200, 200}, {1500, (o.riser_y + 200) / 2, 2000}, false);
  sh.pa = put_port(sh.s, {1500, o.riser_y + o.port_dy, 11370}, o.axis_a, o.sys, sh.spec);
  sh.pb = put_port(sh.s, {L - 1500, 200, 1430 + o.b_up}, o.axis_b, o.sys, sh.spec);
  if (o.sump) {
    put_box(sh.s, {600, 600, 600}, {1500, -1000, 800}, false);  // y -1300..-700, z 500..1100
    sh.pc = put_port(sh.s, {1500, -670, 800}, {0, 1, 0}, o.sys, sh.spec);
  }
}

Json route_payload(const Ship& sh) {
  Json p = Json::obj();
  p.o["a"] = Json::str(sh.pa);
  p.o["b"] = Json::str(sh.pb);
  p.o["spec"] = Json::str(sh.spec);
  return p;
}

}  // namespace

TEST_CASE("P-1a a pipe runs down a riser and along the main rack, and the verifier signs it", "[pipenet]") {
  if (!require_occt("P-1a route")) return;
  Ship sh;
  build_ship(sh);
  const CmdOut o = sh.s.pipe_net_route(route_payload(sh));
  INFO("code " << o.code << " " << o.error);
  REQUIRE(o.ok);
  const Run& run = sh.s.doc.runs.at(o.id);
  REQUIRE(run.status == RunStatus::verified);
  REQUIRE(run.solver == SolverKind::pipe);
  REQUIRE(verify_run(sh.s.doc, sh.s.pack, run).ok);

  // Down the riser from the console (9370 mm, the stub and the connector in one leg), 200 mm over to the
  // main rack's line, 17000 mm along it, and down 570 mm into the pump: four legs, three 90° elbows.
  const auto segs = run_segments(sh.s.doc, run.id);
  REQUIRE(segs.size() == 4);
  const Vec3 want[5] = {{1500, 0, 11370}, {1500, 0, 2000}, {1500, 200, 2000}, {18500, 200, 2000}, {18500, 200, 1430}};
  for (size_t i = 0; i < 4; ++i) {
    INFO("leg " << i);
    CHECK((segs[i].a - want[i]).length() < 1e-6);
    CHECK((segs[i].b - want[i + 1]).length() < 1e-6);
    CHECK(segs[i].kind == (i == 0 ? SegmentKind::line : SegmentKind::elbow));
    if (i > 0) {
      CHECK(segs[i].elbow_deg == 90);
      CHECK(segs[i].radius == 75);
    }
  }
  const Json& pn = o.extra.at("pn");
  CHECK(pn.at("n_island").as_num() == 3);
  CHECK(pn.at("n_rack").as_num() == 3);
  CHECK(pn.at("n_chain").as_num() == 3);
  REQUIRE(pn.at("racks").a.size() == 2);
  CHECK(pn.at("racks").a[0].as_str() == sh.riser);
  CHECK(pn.at("racks").a[1].as_str() == sh.main_rack);
}

namespace {

struct Try {
  CmdOut o;
  size_t runs_before = 0, runs_after = 0;
  uint64_t seq_before = 0, seq_after = 0;
};

Try try_route(Ship& sh, const Json& payload) {
  Try t;
  t.runs_before = sh.s.doc.runs.size();
  t.seq_before = sh.s.doc.journal_seq;
  t.o = sh.s.pipe_net_route(payload);
  t.runs_after = sh.s.doc.runs.size();
  t.seq_after = sh.s.doc.journal_seq;
  return t;
}

// What the planner promises about every route it hands the verifier: a straight stub of 2×OD at each end and
// 2.25 r between two elbows, the room the sweep needs to trim r from each side of a leg.
void check_room(const std::vector<Segment>& segs, double od, double r) {
  REQUIRE(!segs.empty());
  for (size_t i = 0; i < segs.size(); ++i) {
    const double len = (segs[i].b - segs[i].a).length();
    const bool end = i == 0 || i + 1 == segs.size();
    INFO("leg " << i << " length " << len);
    CHECK(len >= (end ? 2.0 * od : 2.25 * r) - 1e-6);
  }
}

}  // namespace

TEST_CASE("P-1a it says no, and keeps nothing, when it cannot plan", "[pipenet]") {
  if (!require_occt("P-1a refusals")) return;
  struct Row {
    const char* tag;
    ShipOpts o;
    const char* code;
    int n_rack;  // -1: the planner stopped before it counted racks
  };
  std::vector<Row> rows;
  {
    ShipOpts o;
    o.sys = SystemKind::water_waste;
    rows.push_back({"waste needs a graded fall", o, "PN_WASTE", -1});
  }
  {
    ShipOpts o;
    o.sys = SystemKind::lv_power;
    o.solver = SolverKind::cable;
    rows.push_back({"a cable spec is not a pipe", o, "PN_NOT_PIPE", -1});
  }
  {
    ShipOpts o;
    o.axis_a = {0.6, 0, -0.8};
    rows.push_back({"a port axis off the world axes", o, "PN_PORT_AXIS", -1});
  }
  {
    ShipOpts o;
    o.axis_a = {0, 0, 1};
    rows.push_back({"the stub of port A runs into the console", o, "PN_NO_ROUTE", 3});
  }
  {
    ShipOpts o;
    o.axis_b = {0, 0.6, 0.8};
    rows.push_back({"port B's axis off the world axes", o, "PN_PORT_AXIS", -1});
  }
  {
    ShipOpts o;
    o.stub_plate = true;
    rows.push_back({"a plate across the stub of port A", o, "PN_NO_ROUTE", 3});
  }
  {
    ShipOpts o;
    o.stub_plate_b = true;
    rows.push_back({"a plate across the stub of port B", o, "PN_NO_ROUTE", 3});
  }
  {
    ShipOpts o;
    o.port_dy = 1000;
    o.conn_block = true;
    rows.push_back({"a box across the connector from port A to the riser", o, "PN_NO_ROUTE", 3});
  }
  {
    ShipOpts o;
    o.pillar = true;
    rows.push_back({"a pillar across the main rack's centreline", o, "PN_NO_ROUTE", 4});
  }
  for (const Row& r : rows) {
    INFO(r.tag);
    Ship sh;
    build_ship(sh, r.o);
    const Try t = try_route(sh, route_payload(sh));
    CHECK_FALSE(t.o.ok);
    CHECK(t.o.code == r.code);
    CHECK(t.runs_after == t.runs_before);
    CHECK(t.seq_after == t.seq_before);
    if (r.n_rack >= 0) CHECK(t.o.extra.at("pn").at("n_rack").as_num() == r.n_rack);
  }
}

TEST_CASE("P-1a a leg keeps the room its elbows need", "[pipenet]") {
  if (!require_occt("P-1a room")) return;
  // riser_y moves the riser and port A together, so the riser's centreline is riser_y and the hop from it to the
  // main rack (y = 200) is |200 - riser_y|. port_dy moves port A off the riser instead, and the connector from
  // the port's stub to the riser has to be that long. Both need 2.25 r = 168.75 mm, and neither may pass
  // one support span (1500 mm; the connector counts the stub and the 150 mm end allowance too).
  struct Row {
    double riser_y, port_dy;
    bool ok;
    int legs;
  };
  const Row rows[] = {
      {0, 0, true, 4},      // the riser sits under the port, the hop to the main rack is 200 mm
      {30, 0, true, 4},     // hop 170
      {31, 0, true, 4},     // hop 169
      {100, 0, false, 0},   // hop 100: too short for two elbows
      {200, 0, true, 3},    // hop 0: the riser meets the main rack, one elbow fewer
      {360, 0, false, 0},   // hop 160
      {370, 0, true, 4},    // hop 170
      {1000, 0, true, 4},   // hop 800
      {1700, 0, true, 4},   // hop 1500: exactly one span
      {1710, 0, false, 0},  // hop 1510
      {0, 50, false, 0},    // the port is 50 mm off the riser: no connector fits between two elbows
      {0, 168, false, 0},
      {0, 169, true, 6},
      {0, 1000, true, 6},
      {0, 1500, false, 0},  // stub + connector past one span and the end allowance
  };
  for (const Row& r : rows) {
    INFO("riser_y " << r.riser_y << " port_dy " << r.port_dy);
    Ship sh;
    ShipOpts o;
    o.riser_y = r.riser_y;
    o.port_dy = r.port_dy;
    build_ship(sh, o);
    const Try t = try_route(sh, route_payload(sh));
    INFO("code " << t.o.code << " " << t.o.error);
    CHECK(t.o.ok == r.ok);
    if (!r.ok) {
      CHECK(t.o.code == "PN_NO_ROUTE");
      CHECK(t.runs_after == t.runs_before);
      continue;
    }
    REQUIRE(t.o.ok);
    CHECK(sh.s.doc.runs.at(t.o.id).status == RunStatus::verified);
    const auto segs = run_segments(sh.s.doc, t.o.id);
    CHECK(static_cast<int>(segs.size()) == r.legs);
    check_room(segs, 50, 75);
  }
}

TEST_CASE("P-1a a gap in a rack is bridged only within one support span", "[pipenet]") {
  if (!require_occt("P-1a gap")) return;
  struct Row {
    double gap;
    bool ok;
  };
  // A rack's centreline stops 20 mm short of each box end, so the air the planner sees is the box gap + 40 mm.
  // Rows keep clear of the 1460 mm edge, where that sum meets the 1500 mm span.
  const Row rows[] = {{0, true}, {1400, true}, {1450, true}, {1470, false}, {1600, false}};
  for (const Row& r : rows) {
    INFO("gap " << r.gap);
    Ship sh;
    ShipOpts o;
    o.main_gap = r.gap;
    build_ship(sh, o);
    const Try t = try_route(sh, route_payload(sh));
    INFO("code " << t.o.code << " " << t.o.error);
    CHECK(t.o.ok == r.ok);
    if (!r.ok) {
      CHECK(t.o.code == "PN_NO_ROUTE");
      CHECK(t.runs_after == t.runs_before);
      continue;
    }
    REQUIRE(t.o.ok);
    CHECK(sh.s.doc.runs.at(t.o.id).status == RunStatus::verified);
    CHECK(run_segments(sh.s.doc, t.o.id).size() == 4);
    const Json& racks = t.o.extra.at("pn").at("racks");
    CHECK(racks.a.size() == (r.gap > 0 ? 3u : 2u));
    if (r.gap > 0) {
      CHECK(racks.a[1].as_str() == sh.main_rack);
      CHECK(racks.a[2].as_str() == sh.main_rack2);
    }
  }
}

TEST_CASE("P-1a a hop is refused when equipment stands in it", "[pipenet]") {
  if (!require_occt("P-1a hop block")) return;
  for (bool block : {false, true}) {
    INFO("block " << block);
    Ship sh;
    ShipOpts o;
    o.riser_y = 1000;
    o.hop_block = block;
    build_ship(sh, o);
    const Try t = try_route(sh, route_payload(sh));
    INFO("code " << t.o.code << " " << t.o.error);
    CHECK(t.o.ok == !block);
    if (block) CHECK(t.o.code == "PN_NO_ROUTE");
  }
}

TEST_CASE("P-1a the verifier, not the planner, decides", "[pipenet]") {
  if (!require_occt("P-1a verifier")) return;
  Ship sh;
  build_ship(sh);
  const Try first = try_route(sh, route_payload(sh));
  REQUIRE(first.o.ok);
  // A second pipe asks for the same racks and gets the same centreline; the planner has no lanes, so it
  // proposes it, and C-CLASH throws it out. The document is exactly what it was.
  const Try second = try_route(sh, route_payload(sh));
  CHECK_FALSE(second.o.ok);
  CHECK(second.o.code == "C-CLASH");
  CHECK(second.runs_after == second.runs_before);
  CHECK(second.runs_after == 1);
  CHECK(second.seq_after == second.seq_before);
  CHECK(second.o.extra.at("pn").at("n_chain").as_num() == 3);
}

TEST_CASE("P-1a the payload can name the racks", "[pipenet]") {
  if (!require_occt("P-1a racks")) return;
  {
    Ship sh;
    build_ship(sh);
    Json p = route_payload(sh);
    p.o["racks"] = Json::arr();
    p.o["racks"].a.push_back(Json::str(sh.decoy_rack));
    const Try t = try_route(sh, p);
    CHECK_FALSE(t.o.ok);
    CHECK(t.o.code == "PN_NO_ROUTE");
    CHECK(t.o.extra.at("pn").at("n_rack").as_num() == 1);
    CHECK(t.runs_after == 0);
  }
  {
    Ship sh;
    build_ship(sh);
    Json p = route_payload(sh);
    p.o["racks"] = Json::arr();
    p.o["racks"].a.push_back(Json::str(sh.riser));
    p.o["racks"].a.push_back(Json::str(sh.main_rack));
    const Try t = try_route(sh, p);
    REQUIRE(t.o.ok);
    CHECK(t.o.extra.at("pn").at("n_rack").as_num() == 2);
    CHECK(run_segments(sh.s.doc, t.o.id).size() == 4);
  }
}

TEST_CASE("P-1a the same scene gives the same route", "[pipenet]") {
  if (!require_occt("P-1a determinism")) return;
  Ship sh;
  build_ship(sh);
  const Port& a = sh.s.doc.ports.at(sh.pa);
  const Port& b = sh.s.doc.ports.at(sh.pb);
  const Spec& sp = sh.s.doc.specs.at(sh.spec);
  const PnResult x = pn_route(sh.s.doc, sh.s.pack, a, b, sp);
  const PnResult y = pn_route(sh.s.doc, sh.s.pack, a, b, sp);
  REQUIRE(x.sr.ok);
  REQUIRE(y.sr.ok);
  REQUIRE(x.sr.segs.size() == y.sr.segs.size());
  for (size_t i = 0; i < x.sr.segs.size(); ++i) {
    CHECK((x.sr.segs[i].a - y.sr.segs[i].a).length() == 0);
    CHECK((x.sr.segs[i].b - y.sr.segs[i].b).length() == 0);
    CHECK(x.sr.segs[i].kind == y.sr.segs[i].kind);
    CHECK(x.sr.segs[i].elbow_deg == y.sr.segs[i].elbow_deg);
  }
  CHECK(x.racks == y.racks);
  CHECK(x.st.n_node == y.st.n_node);
  CHECK(x.st.n_pop == y.st.n_pop);
}

namespace {

// Devices, ports and racks in one plane, no ship. build_fold puts port A on the end of a rack, its axis along the
// rack, and port B under the rack at b_x. build_mesh puts four x racks and four y racks in a grid.
void build_flat(Ship& sh) {
  std::string err;
  REQUIRE(sh.s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &err));
  sh.s.new_document();
  sh.spec = sh.s.add_spec(pipe_spec(SystemKind::water_potable, 50, 75)).id;
}

void build_fold(Ship& sh, double b_x) {
  build_flat(sh);
  put_box(sh.s, {1800, 1000, 1000}, {0, 0, 2000}, false);                       // x -900..900, z 1500..2500
  sh.main_rack = put_box(sh.s, {7100, 300, 200}, {900 + 3550, 0, 2000}, true);  // x 900..8000
  put_box(sh.s, {800, 1000, 500}, {b_x, 0, 750}, false);                        // top z 1000
  sh.pa = put_port(sh.s, {960, 0, 2000}, {1, 0, 0}, SystemKind::water_potable, sh.spec);
  sh.pb = put_port(sh.s, {b_x, 0, 1030}, {0, 0, 1}, SystemKind::water_potable, sh.spec);
}

void build_mesh(Ship& sh) {
  build_flat(sh);
  for (double y : {0.0, 1500.0, 3000.0, 4500.0}) put_box(sh.s, {10000, 300, 200}, {5000, y, 2000}, true);
  for (double x : {2000.0, 4000.0, 6000.0, 8000.0}) put_box(sh.s, {300, 4800, 200}, {x, 2250, 2000}, true);
  put_box(sh.s, {1000, 1000, 570}, {500, 0, 2915}, false);  // bottom z 2630
  put_box(sh.s, {1000, 1000, 570}, {9500, 4500, 2915}, false);
  sh.pa = put_port(sh.s, {500, 0, 2600}, {0, 0, -1}, SystemKind::water_potable, sh.spec);
  sh.pb = put_port(sh.s, {9500, 4500, 2600}, {0, 0, -1}, SystemKind::water_potable, sh.spec);
}

}  // namespace

TEST_CASE("P-1a a pipe does not fold back on itself", "[pipenet]") {
  if (!require_occt("P-1a fold")) return;
  // Port A leaves along the rack (+x). Port B rises from a device behind A's stub, so the only way to B from
  // the end of A's stub is back over it: a 180 degree turn, which no elbow makes. With B ahead there is a route.
  {
    Ship sh;
    build_fold(sh, 940);
    const Try t = try_route(sh, route_payload(sh));
    INFO("code " << t.o.code << " " << t.o.error);
    CHECK_FALSE(t.o.ok);
    CHECK(t.o.code == "PN_NO_ROUTE");
    CHECK(t.runs_after == 0);
    CHECK(t.o.extra.at("pn").at("n_rack").as_num() == 1);
  }
  {
    Ship sh;
    build_fold(sh, 3000);
    const Try t = try_route(sh, route_payload(sh));
    INFO("code " << t.o.code << " " << t.o.error);
    REQUIRE(t.o.ok);
    const auto segs = run_segments(sh.s.doc, t.o.id);
    REQUIRE(segs.size() == 2);
    CHECK((segs[0].b - Vec3{3000, 0, 2000}).length() < 1e-6);
    CHECK((segs[1].b - Vec3{3000, 0, 1030}).length() < 1e-6);
    check_room(segs, 50, 75);
  }
}

TEST_CASE("P-1a across a grid of racks it turns four times, not six", "[pipenet]") {
  if (!require_occt("P-1a mesh")) return;
  Ship sh;
  build_mesh(sh);
  const Try t = try_route(sh, route_payload(sh));
  INFO("code " << t.o.code << " " << t.o.error);
  REQUIRE(t.o.ok);
  CHECK(t.o.extra.at("pn").at("n_rack").as_num() == 8);
  // Every way across the grid is 9000 + 4500 mm of run. East to a y rack, north along it to the last x rack and
  // east again takes four elbows; going up in steps takes six or more. Which of the four y racks it picks is a
  // tie, so the test does not say. It does not guard the search's charge per elbow: with that charge removed the
  // search still lands on this route (mutation Y21 in the order).
  const auto segs = run_segments(sh.s.doc, t.o.id);
  REQUIRE(segs.size() == 5);
  CHECK((segs[0].a - Vec3{500, 0, 2600}).length() < 1e-6);
  CHECK((segs[0].b - Vec3{500, 0, 2000}).length() < 1e-6);
  const double x = segs[1].b.x;
  CHECK((segs[1].b - Vec3{x, 0, 2000}).length() < 1e-6);
  CHECK((segs[2].b - Vec3{x, 4500, 2000}).length() < 1e-6);
  CHECK((segs[3].b - Vec3{9500, 4500, 2000}).length() < 1e-6);
  CHECK((segs[4].b - Vec3{9500, 4500, 2600}).length() < 1e-6);
  CHECK((x == 2000 || x == 4000 || x == 6000 || x == 8000));
  check_room(segs, 50, 75);
}

TEST_CASE("P-1a an 80 m block plans in the same way, with no grid", "[pipenet]") {
  if (!require_occt("P-1a long")) return;
  Ship sh;
  ShipOpts o;
  o.len = 80000;
  build_ship(sh, o);
  const Try t = try_route(sh, route_payload(sh));
  INFO("code " << t.o.code << " " << t.o.error);
  REQUIRE(t.o.ok);
  CHECK(sh.s.doc.runs.at(t.o.id).status == RunStatus::verified);
  const auto segs = run_segments(sh.s.doc, t.o.id);
  REQUIRE(segs.size() == 4);
  CHECK((segs[2].b - Vec3{78500, 200, 2000}).length() < 1e-6);
  CHECK((segs[3].b - Vec3{78500, 200, 1430}).length() < 1e-6);
  check_room(segs, 50, 75);
}

// Measurement only (hidden): what the grid solver does with the same pair, and what the network costs.
TEST_CASE("P-1a measure: the grid solver on the ship block", "[.pn-baseline]") {
  if (!require_occt("P-1a baseline")) return;
  using Clock = std::chrono::steady_clock;
  for (double len : {20000.0, 40000.0, 80000.0}) {
    Ship sh;
    ShipOpts so;
    so.len = len;
    build_ship(sh, so);
    const auto t1 = Clock::now();
    const Occupancy g = via_occupancy(sh.s.doc, sh.s.pack, sh.s.doc.ports.at(sh.pa), sh.s.doc.ports.at(sh.pb),
                                      sh.s.doc.specs.at(sh.spec));
    const double gs = std::chrono::duration<double>(Clock::now() - t1).count();
    const auto t0 = Clock::now();
    const CmdOut o = sh.s.recommend_run(sh.pa, sh.pb, sh.spec, 0);
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    WARN("len " << len << ": grid " << g.nx << " x " << g.ny << " x " << g.nz << " cell " << g.cell << " = "
                << static_cast<double>(g.nx) * g.ny * g.nz << " cells (cap " << occupancy_cell_cap() << "), built in "
                << gs << " s; recommend_run ok " << o.ok << " code " << o.code << " " << o.error << " " << sec << " s");
  }
}

TEST_CASE("P-1a measure: the network on the ship block", "[.pn-time]") {
  if (!require_occt("P-1a time")) return;
  using Clock = std::chrono::steady_clock;
  for (double len : {20000.0, 40000.0, 80000.0}) {
    Ship sh;
    ShipOpts so;
    so.len = len;
    build_ship(sh, so);
    const auto t0 = Clock::now();
    const CmdOut o = sh.s.pipe_net_route(route_payload(sh));
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    const Json& pn = o.extra.at("pn");
    WARN("len " << len << " pipe_net_route: ok " << o.ok << " " << sec << " s; build " << pn.at("build_ms").as_num()
                << " ms search " << pn.at("search_ms").as_num() << " ms; node " << pn.at("n_node").as_num() << " leg "
                << pn.at("n_leg").as_num() << " conn " << pn.at("n_conn_a").as_num() << "/" << pn.at("n_conn_b").as_num()
                << " pop " << pn.at("n_pop").as_num());
  }
}

TEST_CASE("P-1a measure: the grid solver's own path", "[.pn-path]") {
  if (!require_occt("P-1a path")) return;
  Ship sh;
  build_ship(sh);
  const SolveResult sr = solve_pipe(sh.s.doc, sh.s.pack, sh.s.doc.ports.at(sh.pa), sh.s.doc.ports.at(sh.pb),
                                    sh.s.doc.specs.at(sh.spec), 0);
  std::string t = "ok " + std::to_string(sr.ok) + " " + sr.code + " origin " + sr.origin + " segs " + std::to_string(sr.segs.size());
  for (const Segment& g : sr.segs)
    t += "\n  (" + std::to_string(int(g.a.x)) + "," + std::to_string(int(g.a.y)) + "," + std::to_string(int(g.a.z)) + ") -> (" +
         std::to_string(int(g.b.x)) + "," + std::to_string(int(g.b.y)) + "," + std::to_string(int(g.b.z)) + ")";
  WARN(t);
}

// ---- P-1b -------------------------------------------------------------------------------------------------------

namespace {

// Two risers and two pumps under one main rack, and a second rack beside it (alt = false leaves it out). A pipe is
// blind to the runs already in the document, so both pipes plan the main rack first; the verifier turns the second
// one away and the next route the planner offers is on the other rack.
struct Twin {
  Session s;
  std::string spec, pa1, pb1, pa2, pb2, riser1, riser2, main_rack, alt_rack;
};

void build_twin(Twin& t, bool alt = true) {
  std::string err;
  REQUIRE(t.s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &err));
  t.s.new_document();
  t.spec = t.s.add_spec(pipe_spec(SystemKind::water_potable, 50, 75)).id;
  const double L = 20000;
  t.riser1 = put_box(t.s, {300, 300, 9500}, {1500, 0, 6250}, true);
  t.riser2 = put_box(t.s, {300, 300, 9500}, {2500, 0, 6250}, true);
  t.main_rack = put_box(t.s, {L - 1000, 300, 200}, {(L + 1000) / 2, 200, 2000}, true);
  if (alt) t.alt_rack = put_box(t.s, {L - 1000, 300, 200}, {(L + 1000) / 2, -600, 2000}, true);
  put_box(t.s, {800, 1000, 600}, {1500, 0, 11700}, false);  // consoles, underside z 11400
  put_box(t.s, {800, 1000, 600}, {2500, 0, 11700}, false);
  put_box(t.s, {800, 1000, 800}, {L - 1500, 200, 1000}, false);  // pumps, top z 1400
  put_box(t.s, {800, 1000, 800}, {L - 3000, 200, 1000}, false);
  t.pa1 = put_port(t.s, {1500, 0, 11370}, {0, 0, -1}, SystemKind::water_potable, t.spec);
  t.pa2 = put_port(t.s, {2500, 0, 11370}, {0, 0, -1}, SystemKind::water_potable, t.spec);
  t.pb1 = put_port(t.s, {L - 1500, 200, 1430}, {0, 0, 1}, SystemKind::water_potable, t.spec);
  t.pb2 = put_port(t.s, {L - 3000, 200, 1430}, {0, 0, 1}, SystemKind::water_potable, t.spec);
}

std::string leg_text(const std::vector<Segment>& segs) {
  std::string t;
  for (const Segment& g : segs)
    t += "(" + std::to_string(std::llround(g.a.x)) + "," + std::to_string(std::llround(g.a.y)) + "," +
         std::to_string(std::llround(g.a.z)) + ")>(" + std::to_string(std::llround(g.b.x)) + "," +
         std::to_string(std::llround(g.b.y)) + "," + std::to_string(std::llround(g.b.z)) + ") ";
  return t;
}

std::string tag_of(const Twin& t, const std::string& id) {
  return id == t.riser1 ? "riser1" : id == t.riser2 ? "riser2" : id == t.main_rack ? "main" : id == t.alt_rack ? "alt" : "?";
}

std::string racks_text(const Twin& t, const std::vector<std::string>& racks) {
  std::string r;
  for (const std::string& id : racks) r += (r.empty() ? "" : "+") + tag_of(t, id);
  return r;
}

std::string extra_str(const CmdOut& o, const char* k) { return o.extra.has(k) ? o.extra.at(k).as_str() : std::string("-"); }
double extra_num(const CmdOut& o, const char* k) { return o.extra.has(k) ? o.extra.at(k).as_num() : -1; }

}  // namespace

TEST_CASE("P-1b the planner offers several routes, best first, and the first is the one it always gave", "[pipenet][pnb]") {
  if (!require_occt("P-1b routes")) return;
  Twin t;
  build_twin(t);
  const Port& a = t.s.doc.ports.at(t.pa1);
  const Port& b = t.s.doc.ports.at(t.pb1);
  const Spec& sp = t.s.doc.specs.at(t.spec);
  const PnResult one = pn_route(t.s.doc, t.s.pack, a, b, sp);
  const auto v1 = pn_routes(t.s.doc, t.s.pack, a, b, sp, 1);
  const auto v4 = pn_routes(t.s.doc, t.s.pack, a, b, sp, 4);
  const auto v8 = pn_routes(t.s.doc, t.s.pack, a, b, sp, 8);
  const auto v20 = pn_routes(t.s.doc, t.s.pack, a, b, sp, 20);
  REQUIRE(one.sr.ok);
  REQUIRE(v1.size() == 1);
  REQUIRE(v4.size() == 4);
  // Ban-one-part enumeration runs out at seven routes here, so eight asked for gives seven and twenty the same.
  REQUIRE(v8.size() == 7);
  REQUIRE(v20.size() == 7);
  CHECK(leg_text(v1[0].sr.segs) == leg_text(one.sr.segs));
  CHECK(leg_text(v8[0].sr.segs) == leg_text(one.sr.segs));
  CHECK(v8[0].racks == one.racks);
  CHECK(v8[0].cost == one.cost);

  std::set<std::string> distinct;
  const std::string want_racks[7] = {"riser1+main", "riser2+main", "riser2+main", "riser1+alt",
                                     "riser1+alt",  "riser2+alt",  "riser2+alt"};
  for (size_t i = 0; i < v8.size(); ++i) {
    INFO("route " << i << " " << leg_text(v8[i].sr.segs));
    REQUIRE(v8[i].sr.ok);
    CHECK(v8[i].sr.solver == SolverKind::pipe);
    CHECK((v8[i].sr.segs.front().a - port_world_p(t.s.doc, a)).length() < 1e-6);
    CHECK((v8[i].sr.segs.back().b - port_world_p(t.s.doc, b)).length() < 1e-6);
    if (i > 0) CHECK(v8[i].cost >= v8[i - 1].cost);
    CHECK(distinct.insert(leg_text(v8[i].sr.segs)).second);
    CHECK(racks_text(t, v8[i].racks) == want_racks[i]);
    check_room(v8[i].sr.segs, 50, 75);
    if (i < 4) CHECK(leg_text(v4[i].sr.segs) == leg_text(v8[i].sr.segs));
    CHECK(leg_text(v20[i].sr.segs) == leg_text(v8[i].sr.segs));
  }
  CHECK(distinct.size() == 7);
  // The same again gives the same list.
  const auto again = pn_routes(t.s.doc, t.s.pack, a, b, sp, 8);
  REQUIRE(again.size() == v8.size());
  for (size_t i = 0; i < again.size(); ++i) CHECK(leg_text(again[i].sr.segs) == leg_text(v8[i].sr.segs));
}

TEST_CASE("P-1b the fallback is off until it is asked for, and off it changes nothing", "[pipenet][pnb]") {
  if (!require_occt("P-1b flag")) return;
  Twin t;
  build_twin(t);
  CHECK_FALSE(t.s.pn_fallback);
  const CmdOut off = t.s.recommend_run(t.pa1, t.pb1, t.spec, 0);
  CHECK_FALSE(off.ok);
  CHECK(off.code == "C-CLIP");
  CHECK_FALSE(off.extra.has("pn_fallback"));
  CHECK(t.s.doc.runs.empty());

  Json on = Json::obj();
  on.o["on"] = Json::boolean(true);
  CmdOut c = t.s.apply("SetPipeNetFallback", on);
  REQUIRE(c.ok);
  CHECK(t.s.pn_fallback);
  CHECK(c.extra.at("on").as_bool(false));
  // No "on", or one that is not a bool, leaves it where it was.
  c = t.s.apply("SetPipeNetFallback", Json::obj());
  CHECK(t.s.pn_fallback);
  CHECK(c.extra.at("on").as_bool(false));
  Json junk = Json::obj();
  junk.o["on"] = Json::str("no");
  c = t.s.apply("SetPipeNetFallback", junk);
  CHECK(t.s.pn_fallback);
  on.o["on"] = Json::boolean(false);
  c = t.s.apply("SetPipeNetFallback", on);
  CHECK_FALSE(t.s.pn_fallback);
  CHECK_FALSE(c.extra.at("on").as_bool(true));
  // Off again, it is as it was.
  const CmdOut off2 = t.s.recommend_run(t.pa1, t.pb1, t.spec, 0);
  CHECK_FALSE(off2.ok);
  CHECK(off2.code == "C-CLIP");
  CHECK_FALSE(off2.extra.has("pn_fallback"));
}

TEST_CASE("P-1b a pipe the grid cannot place takes the network's route, and the next one takes the next free one", "[pipenet][pnb]") {
  if (!require_occt("P-1b fallback")) return;
  std::string legs1[2], legs2[2];
  for (int rep = 0; rep < 2; ++rep) {
    Twin t;
    build_twin(t);
    t.s.pn_fallback = true;
    const CmdOut r1 = t.s.recommend_run(t.pa1, t.pb1, t.spec, 0);
    INFO("pipe 1: " << r1.code << " " << r1.error << " " << extra_str(r1, "pn_fallback"));
    REQUIRE(r1.ok);
    CHECK(extra_str(r1, "pn_fallback") == "took");
    CHECK(extra_num(r1, "pn_fallback_i") == 0);
    CHECK(extra_num(r1, "pn_fallback_n") == 7);
    CHECK(extra_str(r1, "pn_fallback_was") == "illegal:C-CLIP");
    CHECK(t.s.doc.runs.at(r1.id).status == RunStatus::verified);
    CHECK(t.s.doc.runs.at(r1.id).solver == SolverKind::pipe);
    legs1[rep] = leg_text(run_segments(t.s.doc, r1.id));
    CHECK(legs1[rep] ==
          "(1500,0,11370)>(1500,0,2000) (1500,0,2000)>(1500,200,2000) (1500,200,2000)>(18500,200,2000) "
          "(18500,200,2000)>(18500,200,1430) ");

    // Pipe 2 is offered the main rack first too. C-CLASH throws that route, and the next one on the main rack,
    // out; the third, along the other rack, is signed. Route 2 of 8 is the first with the other rack.
    const CmdOut r2 = t.s.recommend_run(t.pa2, t.pb2, t.spec, 0);
    INFO("pipe 2: " << r2.code << " " << r2.error << " " << extra_str(r2, "pn_fallback"));
    REQUIRE(r2.ok);
    CHECK(extra_str(r2, "pn_fallback") == "took");
    CHECK(extra_num(r2, "pn_fallback_i") == 2);
    CHECK(extra_num(r2, "pn_fallback_n") == 8);
    CHECK(extra_str(r2, "pn_fallback_was").rfind("illegal:", 0) == 0);
    legs2[rep] = leg_text(run_segments(t.s.doc, r2.id));
    CHECK(legs2[rep] ==
          "(2500,0,11370)>(2500,0,2000) (2500,0,2000)>(2500,-600,2000) (2500,-600,2000)>(17000,-600,2000) "
          "(17000,-600,2000)>(17000,-600,1605) (17000,-600,1605)>(17000,200,1605) (17000,200,1605)>(17000,200,1430) ");

    // Two runs, both signed; the routes the verifier turned away left nothing behind.
    CHECK(t.s.doc.runs.size() == 2);
    for (const auto& kv : t.s.doc.runs) {
      CHECK(kv.second.status == RunStatus::verified);
      CHECK(verify_run(t.s.doc, t.s.pack, kv.second).ok);
    }
    CHECK(t.s.last_cand_run == r2.id);
  }
  CHECK(legs1[0] == legs1[1]);
  CHECK(legs2[0] == legs2[1]);
}

TEST_CASE("P-1b when the network has nothing that is signed, the failure is the grid's and the miss is named", "[pipenet][pnb]") {
  if (!require_occt("P-1b miss")) return;
  {
    // No second rack: every route pipe 2 is offered runs down the main rack's line pipe 1 already holds.
    Twin t;
    build_twin(t, false);
    t.s.pn_fallback = true;
    const CmdOut r1 = t.s.recommend_run(t.pa1, t.pb1, t.spec, 0);
    REQUIRE(r1.ok);
    CHECK(extra_num(r1, "pn_fallback_n") == 3);
    const size_t seq = t.s.doc.journal_seq;
    const CmdOut r2 = t.s.recommend_run(t.pa2, t.pb2, t.spec, 0);
    CHECK_FALSE(r2.ok);
    CHECK(r2.code == "C-CLIP");  // the grid solver's failure, not the network's
    CHECK(extra_str(r2, "pn_fallback") == "none:illegal:C-CLASH");
    CHECK(t.s.doc.runs.size() == 1);
    CHECK(t.s.doc.journal_seq == seq);
  }
  {
    // Port A leans off every world axis: the planner has no heading for it. The grid solver still fails (its path
    // rides the decoy rack), so the fallback runs and finds nothing to try.
    Ship sh;
    ShipOpts o;
    o.axis_a = Vec3{0.6, 0, -0.8};
    build_ship(sh, o);
    const CmdOut off = sh.s.recommend_run(sh.pa, sh.pb, sh.spec, 0);
    sh.s.pn_fallback = true;
    const CmdOut on = sh.s.recommend_run(sh.pa, sh.pb, sh.spec, 0);
    INFO("off " << off.code << " " << off.error << " on " << on.code << " " << on.error);
    CHECK_FALSE(off.ok);
    CHECK_FALSE(on.ok);
    CHECK(on.code == off.code);
    CHECK(extra_str(on, "pn_fallback") == "none:PN_PORT_AXIS");
    CHECK(sh.s.doc.runs.empty());
  }
  {
    // A main rack in two pieces with more air between them than a support span: refuse_early says no before any
    // solver runs, so the fallback is never asked and stamps nothing. The gate is the one gate.
    Ship sh;
    ShipOpts o;
    o.main_gap = 3000;
    build_ship(sh, o);
    sh.s.pn_fallback = true;
    const CmdOut on = sh.s.recommend_run(sh.pa, sh.pb, sh.spec, 0);
    CHECK_FALSE(on.ok);
    CHECK(on.code == "NO_SUPPORT");
    CHECK(on.error == "tray_gap");
    CHECK_FALSE(on.extra.has("pn_fallback"));
    CHECK(sh.s.doc.runs.empty());
  }
}

TEST_CASE("P-1b a cable is not the fallback's business", "[pipenet][pnb]") {
  if (!require_occt("P-1b cable")) return;
  Twin t;
  build_twin(t);
  Spec c;
  c.od_mm = 20;
  c.r_min_mm = 60;
  c.sys = SystemKind::lv_power;
  c.solver = SolverKind::cable;
  const std::string cs = t.s.add_spec(c).id;
  const std::string ca = put_port(t.s, {1500, 0, 11370}, {0, 0, -1}, SystemKind::lv_power, cs);
  const std::string cb = put_port(t.s, {18500, 200, 1430}, {0, 0, 1}, SystemKind::lv_power, cs);
  // The fallback is handed a failure and a cable pair: it gives the failure back as it was, stamps nothing, and
  // puts nothing in the document. (Not through recommend_run: a cable pair that gets past refuse_early and fails
  // deterministically is not to be had here, the closed-room ones end in TIMEOUT.) The same call with the pipe pair
  // takes route 0, so the test can tell.
  CmdOut failed;
  failed.ok = false;
  failed.code = "C-CLIP";
  failed.error = "handed in";
  t.s.pn_fallback = true;
  const CmdOut cable = t.s.pn_fallback_run(ca, cb, cs, 0, "", failed);
  CHECK_FALSE(cable.ok);
  CHECK(cable.code == "C-CLIP");
  CHECK(cable.error == "handed in");
  CHECK_FALSE(cable.extra.has("pn_fallback"));
  CHECK(t.s.doc.runs.empty());
  const CmdOut pipe = t.s.pn_fallback_run(t.pa1, t.pb1, t.spec, 0, "", failed);
  REQUIRE(pipe.ok);
  CHECK(extra_str(pipe, "pn_fallback") == "took");
  CHECK(extra_num(pipe, "pn_fallback_i") == 0);
  CHECK(extra_str(pipe, "pn_fallback_was") == "illegal:C-CLIP");
  CHECK(t.s.doc.runs.size() == 1);
}

// Measurement only (hidden): what k routes and the fallback cost on the ship block, next to what the grid solver
// spends first on the same pair.
TEST_CASE("P-1b measure: k routes and the fallback on the ship block", "[.pnb-time]") {
  if (!require_occt("P-1b time")) return;
  using Clock = std::chrono::steady_clock;
  for (double len : {20000.0, 40000.0, 80000.0}) {
    Ship sh;
    ShipOpts so;
    so.len = len;
    build_ship(sh, so);
    const Port& a = sh.s.doc.ports.at(sh.pa);
    const Port& b = sh.s.doc.ports.at(sh.pb);
    const Spec& sp = sh.s.doc.specs.at(sh.spec);
    for (int k : {1, 8}) {
      const auto t0 = Clock::now();
      const auto v = pn_routes(sh.s.doc, sh.s.pack, a, b, sp, k);
      const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
      WARN("len " << len << " k " << k << ": " << v.size() << " routes, " << sec << " s");
    }
    const auto t1 = Clock::now();
    const CmdOut off = sh.s.recommend_run(sh.pa, sh.pb, sh.spec, 0);
    const double s_off = std::chrono::duration<double>(Clock::now() - t1).count();
    sh.s.pn_fallback = true;
    const auto t2 = Clock::now();
    const CmdOut on = sh.s.recommend_run(sh.pa, sh.pb, sh.spec, 0);
    const double s_on = std::chrono::duration<double>(Clock::now() - t2).count();
    WARN("len " << len << " recommend_run off: ok " << off.ok << " " << off.code << " " << s_off << " s; on: ok " << on.ok
                << " " << extra_str(on, "pn_fallback") << " i " << extra_num(on, "pn_fallback_i") << " n "
                << extra_num(on, "pn_fallback_n") << " " << s_on << " s");
  }
}

TEST_CASE("P-1b measure: k routes on the twin scene", "[.pnb-time]") {
  if (!require_occt("P-1b time twin")) return;
  using Clock = std::chrono::steady_clock;
  Twin t;
  build_twin(t);
  const Port& a = t.s.doc.ports.at(t.pa1);
  const Port& b = t.s.doc.ports.at(t.pb1);
  const Spec& sp = t.s.doc.specs.at(t.spec);
  for (int k : {1, 4, 8, 20}) {
    const auto t0 = Clock::now();
    const auto v = pn_routes(t.s.doc, t.s.pack, a, b, sp, k);
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    WARN("twin k " << k << ": " << v.size() << " routes, " << sec << " s");
  }
}

// ---- P-1d (docs/orders/p1d-waste-order.md): a waste pipe is graded --------------------------------------------------

namespace {

Json grade_payload(const Ship& sh, bool on = true) {
  Json p = route_payload(sh);
  if (on) p.o["grade_waste"] = Json::boolean(true);
  return p;
}

ShipOpts waste_opts(double main_h) {
  ShipOpts o;
  o.sys = SystemKind::water_waste;
  o.main_h = main_h;
  return o;
}

constexpr double kTan5 = 0.08748866352592401;  // tan 5°, the pack's pipe_ortho_deg

std::string pts_text(const std::vector<Segment>& segs) {
  std::string t;
  char buf[160];
  for (size_t i = 0; i < segs.size(); ++i) {
    if (i == 0) {
      std::snprintf(buf, sizeof buf, "(%.3f,%.3f,%.3f)", segs[i].a.x, segs[i].a.y, segs[i].a.z);
      t += buf;
    }
    std::snprintf(buf, sizeof buf, ">(%.3f,%.3f,%.3f)", segs[i].b.x, segs[i].b.y, segs[i].b.z);
    t += buf;
  }
  return t;
}

// What the verifier's C-SLOPE and the planner's own ceiling ask of every leg of a graded waste pipe.
void check_fall(const std::vector<Segment>& segs, double need) {
  REQUIRE(!segs.empty());
  for (size_t i = 0; i < segs.size(); ++i) {
    const Vec3 d = segs[i].b - segs[i].a;
    const double h = std::hypot(d.x, d.y);
    INFO("leg " << i << " " << pts_text({segs[i]}));
    if (h < 1e-6) {
      CHECK(d.z < 0);  // a vertical leg goes down
      continue;
    }
    CHECK(-d.z / h >= need);
    CHECK(-d.z / h <= kTan5);
  }
}

// The two rack vertices of the ship route: the heights at the ends of the main rack's leg lie inside the rack, 20 mm
// clear of its faces.
void check_in_rack(const std::vector<Segment>& segs, double main_h) {
  REQUIRE(segs.size() >= 3);
  for (const Vec3& v : {segs[2].a, segs[2].b}) {
    CHECK(v.z >= 2000 - main_h / 2 + 20 - 1e-9);
    CHECK(v.z <= 2000 + main_h / 2 - 20 + 1e-9);
  }
}

}  // namespace

TEST_CASE("P-1d a waste pipe falls along a tall rack, and the verifier signs it", "[pnwaste]") {
  if (!require_occt("P-1d route")) return;
  Ship sh;
  build_ship(sh, waste_opts(500));
  const Try t = try_route(sh, grade_payload(sh));
  INFO("code " << t.o.code << " " << t.o.error);
  REQUIRE(t.o.ok);
  const Run& run = sh.s.doc.runs.at(t.o.id);
  REQUIRE(run.status == RunStatus::verified);
  REQUIRE(verify_run(sh.s.doc, sh.s.pack, run).ok);
  const auto segs = run_segments(sh.s.doc, run.id);
  // The same four legs as the potable pipe (P-1a), with the heights the fall gives them: the riser ends 4.4 mm over the
  // main rack's top end, 200 mm across at 2.2 %, 17000 mm along the rack at 2.2 %, and down into the pump.
  CHECK(pts_text(segs) ==
        "(1500.000,0.000,11370.000)>(1500.000,0.000,2234.400)>(1500.000,200.000,2230.000)>(18500.000,200.000,"
        "1856.000)>(18500.000,200.000,1430.000)");
  check_fall(segs, 0.02);
  check_in_rack(segs, 500);
  CHECK(segs[0].kind == SegmentKind::line);
  for (size_t i = 1; i < segs.size(); ++i) {
    CHECK(segs[i].kind == SegmentKind::elbow);
    CHECK(segs[i].elbow_deg == 90);
  }
  const Json& pn = t.o.extra.at("pn");
  CHECK(pn.at("n_search").as_num() == 6);
  CHECK(pn.at("n_soft").as_num() == 0);
  CHECK(pn.at("n_rack").as_num() == 3);
  // The flag is part of the call: without it the same scene is the refusal it was.
  Ship off;
  build_ship(off, waste_opts(500));
  const Try u = try_route(off, grade_payload(off, false));
  CHECK_FALSE(u.o.ok);
  CHECK(u.o.code == "PN_WASTE");
  CHECK_FALSE(u.o.extra.at("pn").has("n_search"));
  CHECK(u.runs_after == 0);
}

TEST_CASE("P-1d what a rack's height lets a waste pipe do", "[pnwaste]") {
  if (!require_occt("P-1d height")) return;
  // The main rack's leg is 17000 mm, so it falls at least 374 mm at 2.2 %, and both of its ends keep 20 mm off the faces
  // of the rack: the least rack is 374 + 40 = 414 mm high.
  struct Row {
    double h;
    bool ok;
    double z2, z3;  // the heights at the two ends of the main rack's leg
  };
  const Row rows[] = {{200, false, 0, 0},      {400, false, 0, 0},      {413, false, 0, 0},       {414, true, 2187, 1813},
                      {420, true, 2190, 1816}, {500, true, 2230, 1856}, {1000, true, 2374, 2000}};
  for (const Row& r : rows) {
    INFO("main rack " << r.h << " mm high");
    Ship sh;
    build_ship(sh, waste_opts(r.h));
    const Try t = try_route(sh, grade_payload(sh));
    INFO("code " << t.o.code << " " << t.o.error);
    CHECK(t.o.ok == r.ok);
    if (!r.ok) {
      CHECK(t.o.code == "PN_WASTE_SLOPE");
      CHECK(t.runs_after == t.runs_before);
      CHECK(t.seq_after == t.seq_before);
      CHECK(t.o.extra.at("pn").at("n_soft").as_num() == 1);
      continue;
    }
    REQUIRE(t.o.ok);
    CHECK(sh.s.doc.runs.at(t.o.id).status == RunStatus::verified);
    const auto segs = run_segments(sh.s.doc, t.o.id);
    REQUIRE(segs.size() == 4);
    CHECK(segs[2].a.z == Catch::Approx(r.z2).margin(1e-6));
    CHECK(segs[2].b.z == Catch::Approx(r.z3).margin(1e-6));
    check_fall(segs, 0.02);
    check_in_rack(segs, r.h);
  }
  // The spec's own fall is the one asked: 3 % asks 0.032 of the long leg (544 mm), so the least rack is 584 mm high.
  for (const double h : {500.0, 700.0}) {
    INFO("slope_min 0.03, main rack " << h << " mm high");
    ShipOpts o = waste_opts(h);
    o.slope_min = 0.03;
    Ship sh;
    build_ship(sh, o);
    const Try t = try_route(sh, grade_payload(sh));
    INFO("code " << t.o.code << " " << t.o.error);
    CHECK(t.o.ok == (h > 600));
    if (h < 600) {
      CHECK(t.o.code == "PN_WASTE_SLOPE");
      CHECK(t.runs_after == t.runs_before);
      continue;
    }
    REQUIRE(t.o.ok);
    CHECK(sh.s.doc.runs.at(t.o.id).status == RunStatus::verified);
    const auto segs = run_segments(sh.s.doc, t.o.id);
    REQUIRE(segs.size() == 4);
    CHECK(segs[1].a.z == Catch::Approx(2336.4).margin(1e-6));
    CHECK(segs[2].a.z == Catch::Approx(2330).margin(1e-6));
    CHECK(segs[2].b.z == Catch::Approx(1786).margin(1e-6));
    check_fall(segs, 0.03);
    check_in_rack(segs, h);
  }
  // A pump 300 mm up leaves the last vertical leg too short: it must be as long as the stub (175 mm), the long leg
  // ends at 1856 at the lowest a 500 mm rack lets it start, and that is 126 mm over the port. A 700 mm rack has room.
  for (const double h : {500.0, 700.0}) {
    INFO("pump 300 mm up, main rack " << h << " mm high");
    ShipOpts o = waste_opts(h);
    o.b_up = 300;
    Ship sh;
    build_ship(sh, o);
    const Try t = try_route(sh, grade_payload(sh));
    INFO("code " << t.o.code << " " << t.o.error);
    CHECK(t.o.ok == (h > 600));
    if (h < 600) {
      CHECK(t.o.code == "PN_WASTE_SLOPE");
      CHECK(t.o.extra.at("pn").at("n_soft").as_num() == 1);
      CHECK(t.runs_after == t.runs_before);
      // the same pump with a potable pipe is signed: the refusal is the fall's
      ShipOpts q = o;
      q.sys = SystemKind::water_potable;
      Ship pw;
      build_ship(pw, q);
      CHECK(try_route(pw, grade_payload(pw)).o.ok);
      continue;
    }
    REQUIRE(t.o.ok);
    const auto segs = run_segments(sh.s.doc, t.o.id);
    REQUIRE(segs.size() == 4);
    CHECK(segs[2].b.z == Catch::Approx(1956).margin(1e-6));
    CHECK(segs[3].a.z - segs[3].b.z >= 175.05 - 1e-6);
    check_fall(segs, 0.02);
  }
}

TEST_CASE("P-1d the flag does nothing to a pipe that is not waste, or to a cable", "[pnwaste]") {
  if (!require_occt("P-1d flag")) return;
  Ship a, b;
  build_ship(a);
  build_ship(b);
  const Try off = try_route(a, grade_payload(a, false));
  const Try on = try_route(b, grade_payload(b, true));
  REQUIRE(off.o.ok);
  REQUIRE(on.o.ok);
  CHECK(pts_text(run_segments(a.s.doc, off.o.id)) == pts_text(run_segments(b.s.doc, on.o.id)));
  ShipOpts o;
  o.sys = SystemKind::lv_power;
  o.solver = SolverKind::cable;
  Ship c;
  build_ship(c, o);
  const Try cab = try_route(c, grade_payload(c, true));
  CHECK_FALSE(cab.o.ok);
  CHECK(cab.o.code == "PN_NOT_PIPE");
}

TEST_CASE("P-1d a pipe that would have to climb is refused", "[pnwaste]") {
  if (!require_occt("P-1d climb")) return;
  {  // port A's stub leaves upward
    ShipOpts o = waste_opts(500);
    o.axis_a = {0, 0, 1};
    Ship sh;
    build_ship(sh, o);
    const Try t = try_route(sh, grade_payload(sh));
    CHECK_FALSE(t.o.ok);
    CHECK(t.o.code == "PN_WASTE_SLOPE");
    CHECK(t.o.error == "the stub of port A climbs");
    CHECK(t.o.extra.at("pn").at("n_rack").as_num() == 0);  // refused before any rack was counted
    CHECK(t.runs_after == 0);
  }
  {  // port B faces down: its stub would be entered from below
    ShipOpts o = waste_opts(500);
    o.axis_b = {0, 0, -1};
    Ship sh;
    build_ship(sh, o);
    const Try t = try_route(sh, grade_payload(sh));
    CHECK_FALSE(t.o.ok);
    CHECK(t.o.code == "PN_WASTE_SLOPE");
    CHECK(t.o.error == "the stub of port B climbs into the port");
    CHECK(t.runs_after == 0);
  }
  {  // the ports the wrong way round: the low one is port A and its stub leaves upward
    Ship sh;
    build_ship(sh, waste_opts(500));
    Json p = grade_payload(sh);
    p.o["a"] = Json::str(sh.pb);
    p.o["b"] = Json::str(sh.pa);
    const Try t = try_route(sh, p);
    CHECK_FALSE(t.o.ok);
    CHECK(t.o.code == "PN_WASTE_SLOPE");
    CHECK(t.o.error == "the stub of port A climbs");
  }
  {  // from a low tank to the console the way is up the riser: the graph has no way up, so nothing is searched
    ShipOpts o = waste_opts(500);
    o.sump = true;
    Ship sh;
    build_ship(sh, o);
    Json p = grade_payload(sh);
    p.o["a"] = Json::str(sh.pc);
    const Try t = try_route(sh, p);
    CHECK_FALSE(t.o.ok);
    CHECK(t.o.code == "PN_NO_ROUTE");
    CHECK(t.o.extra.at("pn").at("n_search").as_num() == 0);
    CHECK(t.runs_after == 0);
    // The same pair as a potable pipe has its route, and the route climbs: the climb is what the graph refuses.
    ShipOpts q = o;
    q.sys = SystemKind::water_potable;
    Ship pw;
    build_ship(pw, q);
    const PnResult up = pn_route(pw.s.doc, pw.s.pack, pw.s.doc.ports.at(pw.pc), pw.s.doc.ports.at(pw.pa),
                                 pw.s.doc.specs.at(pw.spec));
    REQUIRE(up.sr.ok);
    double rise = 0;
    for (const Segment& sg : up.sr.segs) rise += std::max(0.0, sg.b.z - sg.a.z);
    CHECK(rise > 9000);
  }
  {  // a pump 1500 mm up stands in the way of the last leg: there is no route at all, and nothing is searched
    ShipOpts o = waste_opts(500);
    o.b_up = 1500;
    Ship sh;
    build_ship(sh, o);
    const Try t = try_route(sh, grade_payload(sh));
    CHECK_FALSE(t.o.ok);
    CHECK(t.o.code == "PN_NO_ROUTE");
    CHECK(t.o.extra.at("pn").at("n_search").as_num() == 0);
    CHECK(t.runs_after == 0);
  }
}

TEST_CASE("P-1d a route that cannot be graded is passed over for the next one", "[pnwaste]") {
  if (!require_occt("P-1d next route")) return;
  ShipOpts o = waste_opts(200);  // 200 mm: no fall fits 17 m
  o.alt_h = 500;                 // a second rack 300 mm over, 500 mm high
  Ship sh;
  build_ship(sh, o);
  const Try t = try_route(sh, grade_payload(sh));
  INFO("code " << t.o.code << " " << t.o.error);
  REQUIRE(t.o.ok);
  const Json& pn = t.o.extra.at("pn");
  CHECK(pn.at("n_soft").as_num() == 1);
  CHECK(pn.at("n_search").as_num() == 11);
  bool alt = false, main = false;
  for (const Json& r : pn.at("racks").a) {
    alt = alt || r.as_str() == sh.alt_rack;
    main = main || r.as_str() == sh.main_rack;
  }
  CHECK(alt);
  CHECK_FALSE(main);
  const auto segs = run_segments(sh.s.doc, t.o.id);
  CHECK(pts_text(segs) ==
        "(1500.000,0.000,11370.000)>(1500.000,0.000,2236.600)>(1500.000,-300.000,2230.000)>(18500.000,-300.000,"
        "1856.000)>(18500.000,200.000,1845.000)>(18500.000,200.000,1430.000)");
  check_fall(segs, 0.02);
  CHECK(sh.s.doc.runs.at(t.o.id).status == RunStatus::verified);
  // Two low racks and then a high one: the way to the high rack is a child of a route that cannot be graded.
  ShipOpts three = waste_opts(200);
  three.alt_h = 200;
  three.alt2_h = 500;
  Ship th;
  build_ship(th, three);
  const Try tt = try_route(th, grade_payload(th));
  INFO("code " << tt.o.code << " " << tt.o.error);
  REQUIRE(tt.o.ok);
  CHECK(tt.o.extra.at("pn").at("n_soft").as_num(-1) == 7);  // seven routes along the low racks are passed over first
  CHECK(pts_text(run_segments(th.s.doc, tt.o.id)).find("-600.000") != std::string::npos);
  check_fall(run_segments(th.s.doc, tt.o.id), 0.02);
  // With nothing else to offer the miss is the planner's: one result, the code and no route.
  ShipOpts lone = waste_opts(200);
  Ship ln;
  build_ship(ln, lone);
  const Port& a = ln.s.doc.ports.at(ln.pa);
  const Port& b = ln.s.doc.ports.at(ln.pb);
  const auto v = pn_routes(ln.s.doc, ln.s.pack, a, b, ln.s.doc.specs.at(ln.spec), 4, {}, nullptr, true);
  REQUIRE(v.size() == 1);
  CHECK_FALSE(v[0].sr.ok);
  CHECK(v[0].sr.code == "PN_WASTE_SLOPE");
  CHECK(v[0].sr.segs.empty());
  // k routes, all graded: with both racks 500 mm high every one has its fall. Ban-one-part enumeration runs out at
  // three routes here, so four asked for gives three.
  ShipOpts both = waste_opts(500);
  both.alt_h = 500;
  Ship bt;
  build_ship(bt, both);
  const auto w = pn_routes(bt.s.doc, bt.s.pack, bt.s.doc.ports.at(bt.pa), bt.s.doc.ports.at(bt.pb),
                           bt.s.doc.specs.at(bt.spec), 4, {}, nullptr, true);
  REQUIRE(w.size() == 3);
  std::set<std::string> distinct;
  for (size_t i = 0; i < w.size(); ++i) {
    INFO("route " << i << " " << pts_text(w[i].sr.segs));
    REQUIRE(w[i].sr.ok);
    check_fall(w[i].sr.segs, 0.02);
    CHECK(distinct.insert(pts_text(w[i].sr.segs)).second);
    if (i > 0) CHECK(w[i].cost >= w[i - 1].cost);
  }
}

TEST_CASE("P-1d the planner looks at its graded legs, which the rack's centreline did not", "[pnwaste]") {
  if (!require_occt("P-1d equipment")) return;
  // A 100 x 100 x 300 box in the rack, its underside at z 2060: 60 mm over the centreline at z 2000, so the rack is whole.
  // The graded leg passes it at z 2043, 17 mm under it, closer than a 30 mm pipe's radius.
  ShipOpts o = waste_opts(500);
  o.pin_z = 2210;
  Ship sh;
  build_ship(sh, o);
  const Try t = try_route(sh, grade_payload(sh));
  CHECK_FALSE(t.o.ok);
  CHECK(t.o.code == "PN_WASTE_SLOPE");
  CHECK(t.o.error == "a graded leg meets equipment");
  CHECK(t.o.extra.at("pn").at("n_rack").as_num() == 3);
  CHECK(t.runs_after == t.runs_before);
  // The same box for a potable pipe, whose leg stays on the centreline, is nothing.
  ShipOpts q = o;
  q.sys = SystemKind::water_potable;
  Ship pw;
  build_ship(pw, q);
  CHECK(try_route(pw, grade_payload(pw)).o.ok);
}

TEST_CASE("P-1d a graded leg is longer, and the spans it may bridge are shorter by as much", "[pnwaste]") {
  if (!require_occt("P-1d spans")) return;
  struct Row {
    const char* what;
    ShipOpts o;
    bool ok_off;  // the same scene as a potable pipe, which stays level
    bool ok_on;
  };
  std::vector<Row> rows;
  {
    ShipOpts o;
    o.main_gap = 1450;  // the planner sees 1490 mm of air: 1495.7 mm graded
    rows.push_back({"gap 1450", o, true, true});
    o.main_gap = 1458;  // 1498 mm of air: 1503.7 mm graded
    rows.push_back({"gap 1458", o, true, false});
  }
  {
    ShipOpts o;
    o.riser_y = 1690;  // the hop to the main rack is 1490 mm
    rows.push_back({"hop 1490", o, true, true});
    o.riser_y = 1700;  // exactly one span; graded it is over
    rows.push_back({"hop 1500", o, true, false});
  }
  {
    ShipOpts o;
    o.port_dy = 1250;  // stub 175 mm + connector 1250 mm + 215 mm down to the riser's top: 1640 mm
    rows.push_back({"connector 1250", o, true, true});
    o.port_dy = 1256;  // 1646 mm: under the span and the 150 mm end allowance (1650), over it once graded (1652)
    rows.push_back({"connector 1256", o, true, false});
  }
  for (const Row& r : rows) {
    INFO(r.what);
    Ship p;
    build_ship(p, r.o);
    const Try pt = try_route(p, grade_payload(p, false));
    INFO("potable " << pt.o.code << " " << pt.o.error);
    CHECK(pt.o.ok == r.ok_off);
    ShipOpts wo = r.o;
    wo.sys = SystemKind::water_waste;
    wo.main_h = 500;
    Ship w;
    build_ship(w, wo);
    const Try wt = try_route(w, grade_payload(w));
    INFO("waste " << wt.o.code << " " << wt.o.error);
    CHECK(wt.o.ok == r.ok_on);
    if (r.ok_on) {
      CHECK(w.s.doc.runs.at(wt.o.id).status == RunStatus::verified);
      check_fall(run_segments(w.s.doc, wt.o.id), 0.02);
    } else {
      CHECK(wt.o.code == "PN_NO_ROUTE");
    }
  }
}

TEST_CASE("P-1d the same scene gives the same graded route, and the same list", "[pnwaste]") {
  if (!require_occt("P-1d determinism")) return;
  std::string text[2];
  for (int i = 0; i < 2; ++i) {
    ShipOpts o = waste_opts(500);
    o.alt_h = 500;
    Ship sh;
    build_ship(sh, o);
    const auto v = pn_routes(sh.s.doc, sh.s.pack, sh.s.doc.ports.at(sh.pa), sh.s.doc.ports.at(sh.pb),
                             sh.s.doc.specs.at(sh.spec), 6, {}, nullptr, true);
    for (const PnResult& r : v) text[i] += pts_text(r.sr.segs) + "|" + std::to_string(r.cost) + "\n";
  }
  CHECK_FALSE(text[0].empty());
  CHECK(text[0] == text[1]);
}

namespace {

// An independent answer to pn_grade_z's question: the constraints are differences between heights, so they have a
// solution exactly when the graph that holds them has no negative cycle (Bellman-Ford).
bool difference_feasible(const std::vector<PnGradeLeg>& legs, const std::vector<PnZBand>& band, double lo, double hi) {
  const int n = static_cast<int>(legs.size()) + 1, ref = n;
  struct E {
    int from, to;
    double w;
  };
  std::vector<E> es;  // x_to - x_from <= w
  for (int i = 0; i + 1 < n; ++i) {
    const PnGradeLeg& g = legs[static_cast<size_t>(i)];
    const double dmin = g.run > 0 ? lo * g.run : g.min_len;
    es.push_back({i, i + 1, -dmin});  // z_i - z_{i+1} >= dmin
    if (g.run > 0) es.push_back({i + 1, i, hi * g.run});
  }
  for (int i = 0; i < n; ++i) {
    if (band[static_cast<size_t>(i)].hi < 1e14) es.push_back({ref, i, band[static_cast<size_t>(i)].hi});
    if (band[static_cast<size_t>(i)].lo > -1e14) es.push_back({i, ref, -band[static_cast<size_t>(i)].lo});
  }
  std::vector<double> dist(static_cast<size_t>(n) + 1, 0.0);
  for (int pass = 0; pass <= n; ++pass) {
    bool moved = false;
    for (const E& e : es)
      if (dist[static_cast<size_t>(e.from)] + e.w < dist[static_cast<size_t>(e.to)]) {
        dist[static_cast<size_t>(e.to)] = dist[static_cast<size_t>(e.from)] + e.w;
        moved = true;
      }
    if (!moved) return true;
  }
  return false;
}

}  // namespace

TEST_CASE("P-1d heights for a chain of legs: the pass agrees with Bellman-Ford and keeps every constraint", "[pnwaste]") {
  // Slopes 1/32 and 1/16 and runs in multiples of 32: every bound is a whole number of mm, so the two answers meet
  // exactly.
  const double lo = 1.0 / 32, hi = 1.0 / 16;
  std::mt19937 rng(20261006);
  auto rnd = [&](int a, int b) { return a + static_cast<int>(rng() % static_cast<unsigned>(b - a + 1)); };
  int n_ok = 0, n_no = 0, n_free = 0;
  for (int it = 0; it < 6000; ++it) {
    const int n = rnd(1, 7);
    std::vector<PnGradeLeg> legs(static_cast<size_t>(n));
    std::vector<PnZBand> band(static_cast<size_t>(n) + 1);
    std::vector<double> want(static_cast<size_t>(n) + 1);
    for (auto& g : legs) {
      if (rng() % 3 == 0) g.min_len = rnd(0, 400);
      else g.run = 32.0 * rnd(1, 128);
    }
    if (rng() % 2) {  // random bands and pinned ends: mostly infeasible
      for (size_t i = 1; i < band.size(); ++i)
        if (rng() % 2) {
          const int c = rnd(0, 2500), w = rnd(0, 700);
          band[i].lo = c - w / 2;
          band[i].hi = c + w / 2;
        }
      band[0].lo = band[0].hi = rnd(0, 3000);
      band.back().lo = band.back().hi = rnd(0, 3000);
    } else {  // a trajectory the legs allow, and bands round it: always feasible
      double zc = rnd(1500, 3500);
      band[0].lo = band[0].hi = zc;
      for (size_t i = 0; i < legs.size(); ++i) {
        const double drop = legs[i].run > 0 ? legs[i].run / 32 + rnd(0, static_cast<int>(legs[i].run / 32))
                                            : legs[i].min_len + rnd(0, 300);
        zc -= drop;
        if (i + 1 == legs.size()) band[i + 1].lo = band[i + 1].hi = zc;
        else if (rng() % 2) {
          band[i + 1].lo = zc - rnd(0, 200);
          band[i + 1].hi = zc + rnd(0, 200);
        }
      }
    }
    for (double& w : want) w = rnd(0, 3000);
    std::vector<double> z;
    int bad = -1;
    const bool got = pn_grade_z(legs, band, want, lo, hi, &z, &bad);
    const bool ref = difference_feasible(legs, band, lo, hi);
    INFO("iteration " << it << " legs " << n);
    REQUIRE(got == ref);
    if (!got) {
      ++n_no;
      CHECK(bad >= 1);
      CHECK(bad <= n);
      continue;
    }
    ++n_ok;
    REQUIRE(z.size() == band.size());
    for (size_t i = 0; i < band.size(); ++i) {
      CHECK(z[i] >= band[i].lo - 1e-9);
      CHECK(z[i] <= band[i].hi + 1e-9);
    }
    for (size_t i = 0; i < legs.size(); ++i) {
      const double drop = z[i] - z[i + 1];
      if (legs[i].run > 0) {
        CHECK(drop >= lo * legs[i].run - 1e-9);
        CHECK(drop <= hi * legs[i].run + 1e-9);
      } else {
        CHECK(drop >= legs[i].min_len - 1e-9);
      }
    }
    // A height nobody bounds is the one asked for, when the legs on either side let it be.
    for (size_t i = 1; i + 1 < z.size(); ++i)
      if (band[i].lo < -1e14 && band[i].hi > 1e14 && z[i] == want[i]) ++n_free;
  }
  CHECK(n_ok > 2500);  // both answers occur often enough to mean something
  CHECK(n_no > 900);
  CHECK(n_free > 100);
}

// ---- N-1: a pipe's height lane (docs/orders/n1-slots-order.md) --------------------------------------------------

TEST_CASE("N-1 a pipe's height lane moves every vertex between its ports, and the verifier signs both lanes",
          "[pipenet][n1]") {
  if (!require_occt("N-1 pn_lane")) return;
  Ship sh;
  build_ship(sh);
  const Spec& sp = sh.s.doc.specs.at(sh.spec);
  const Port &A = sh.s.doc.ports.at(sh.pa), &B = sh.s.doc.ports.at(sh.pb);
  const PnResult r = pn_route(sh.s.doc, sh.s.pack, A, B, sp);
  REQUIRE(r.sr.ok);
  REQUIRE(r.sr.segs.size() == 4);
  auto same = [](const Vec3& p, const Vec3& q) {
    return std::memcmp(&p.x, &q.x, sizeof(double)) == 0 && std::memcmp(&p.y, &q.y, sizeof(double)) == 0 &&
           std::memcmp(&p.z, &q.z, sizeof(double)) == 0;
  };
  // dz 0 is the route, to the bit.
  const PnResult z0 = pn_lane(r, 0, sp);
  REQUIRE(z0.sr.ok);
  REQUIRE(z0.sr.segs.size() == r.sr.segs.size());
  for (size_t i = 0; i < r.sr.segs.size(); ++i) {
    CHECK(same(z0.sr.segs[i].a, r.sr.segs[i].a));
    CHECK(same(z0.sr.segs[i].b, r.sr.segs[i].b));
  }
  for (double dz : {60.0, -60.0}) {
    INFO("dz " << dz);
    const PnResult l = pn_lane(r, dz, sp);
    INFO(l.sr.code << " " << l.sr.detail);
    REQUIRE(l.sr.ok);
    REQUIRE(l.sr.segs.size() == r.sr.segs.size());
    CHECK(l.sr.solver == SolverKind::pipe);
    CHECK(l.racks == r.racks);
    const size_t n = r.sr.segs.size();
    for (size_t i = 0; i < n; ++i) {
      INFO("leg " << i);
      const Segment &g = l.sr.segs[i], &h = r.sr.segs[i];
      CHECK(g.i == h.i);
      CHECK(g.kind == h.kind);
      CHECK(g.radius == h.radius);
      CHECK(g.elbow_deg == h.elbow_deg);
      // The two port ends stay; every other vertex is dz higher.
      if (i == 0) CHECK(same(g.a, h.a));
      else CHECK(same(g.a, h.a + Vec3{0, 0, dz}));
      if (i + 1 == n) CHECK(same(g.b, h.b));
      else CHECK(same(g.b, h.b + Vec3{0, 0, dz}));
    }
    // Down the riser from 11370 and up into the pump from 1430: the first leg is dz shorter, the last dz longer.
    CHECK((l.sr.segs[0].b - l.sr.segs[0].a).length() == Catch::Approx(9370 - dz).margin(1e-9));
    CHECK((l.sr.segs[3].b - l.sr.segs[3].a).length() == Catch::Approx(570 + dz).margin(1e-9));
    // 60 mm off the main rack's centreline is inside its 200 mm, and the verifier signs the lane alone.
    Ship t;
    build_ship(t);
    const CmdOut o = t.s.ingest_solve(t.pa, t.pb, t.spec, 1, l.sr);
    INFO("verifier: " << o.code << " " << o.error);
    REQUIRE(o.ok);
    const Run& run = t.s.doc.runs.at(o.id);
    CHECK(run.status == RunStatus::verified);
    CHECK(run.solver == SolverKind::pipe);
    CHECK(verify_run(t.s.doc, t.s.pack, run).ok);
  }
  // An end leg that would come out shorter than 2 OD (570 - 500 = 70 < 100), or turn round, is PN_LEG.
  for (double dz : {-500.0, -600.0}) {
    INFO("dz " << dz);
    const PnResult l = pn_lane(r, dz, sp);
    CHECK_FALSE(l.sr.ok);
    CHECK(l.sr.code == "PN_LEG");
    CHECK(l.sr.segs.empty());
  }
  CHECK(pn_lane(r, -460, sp).sr.ok);  // 110 mm is room enough
  // An end leg that is not vertical is PN_LANE_AXIS.
  PnResult level = r;
  level.sr.segs[0].a = {1500, -500, 2000};
  level.sr.segs[0].b = {1500, 0, 2000};
  const PnResult la = pn_lane(level, 60, sp);
  CHECK_FALSE(la.sr.ok);
  CHECK(la.sr.code == "PN_LANE_AXIS");
  CHECK(la.sr.segs.empty());
  // A route that is not ok comes back as it went in.
  PnResult miss;
  miss.sr.ok = false;
  miss.sr.code = "PN_NO_ROUTE";
  miss.sr.detail = "no chain of racks joins the two ports";
  const PnResult m = pn_lane(miss, 60, sp);
  CHECK_FALSE(m.sr.ok);
  CHECK(m.sr.code == "PN_NO_ROUTE");
  CHECK(m.sr.detail == miss.sr.detail);
}
