#include "catch_amalgamated.hpp"
#include "obrussa/clip_bound.h"
#include "obrussa/geom.h"
#include "obrussa/json.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/store.h"
#include "obrussa/verifier.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace obrussa;

static std::string pack_path() { return std::string(OBRUSSA_PACKS_DIR) + "/automotive.v1.json"; }

static bool env_on(const char* k) {
  const char* v = std::getenv(k);
  return v && *v && *v != '0';
}

static bool require_occt(const char* what) {
  if (occ_available()) return true;
  if (env_on("OBRUSSA_REQUIRE_OCCT")) FAIL("OCCT required but not built: " << what);
  SKIP("OCCT not built");
  return false;
}

static Session fresh() {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(pack_path(), &err));
  REQUIRE(err.empty());
  s.new_document();
  return s;
}

// The corpus hv cable: od 24, bend_k 8.
static Spec hv24() {
  Spec s;
  s.od_mm = 24;
  s.r_min_mm = 192;
  s.sys = SystemKind::hv;
  s.solver = SolverKind::cable;
  return s;
}

// The corpus fuel pipe.
static Spec pipe32() {
  Spec s;
  s.od_mm = 32;
  s.r_min_mm = 64;
  s.sys = SystemKind::fuel;
  s.solver = SolverKind::pipe;
  return s;
}

static void add_tray(Session& s, Vec3 size, Vec3 t) {
  Xform xf;
  xf.t = t;
  auto o = s.add_box(size, xf);
  REQUIRE(o.ok);
  REQUIRE(s.set_corridor(o.id, true, 0.4).ok);
}

static Aabb box_of(Vec3 mn, Vec3 mx) {
  Aabb b;
  b.mn = mn;
  b.mx = mx;
  return b;
}

static bool in_any(const std::vector<Aabb>& boxes, Vec3 p) {
  for (auto& b : boxes)
    if (p.x >= b.mn.x - 1e-9 && p.x <= b.mx.x + 1e-9 && p.y >= b.mn.y - 1e-9 &&
        p.y <= b.mx.y + 1e-9 && p.z >= b.mn.z - 1e-9 && p.z <= b.mx.z + 1e-9)
      return true;
  return false;
}

static double comp(Vec3 v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }

static Vec3 with(Vec3 v, int k, double x) {
  if (k == 0) v.x = x;
  else if (k == 1) v.y = x;
  else v.z = x;
  return v;
}

static double surface(const Document& d, const Instance& inst, Vec3 p) {
  auto r = capsule_brep_dist(d, inst, p, p, 0);
  REQUIRE(r.ok);
  return r.surface_mm;
}

TEST_CASE("V-b imported boxes and cylinders are read off their faces", "[vb]") {
  if (!require_occt("V-b imported boxes and cylinders are read off their faces")) return;
  std::string err;
  const auto box_step = (std::filesystem::temp_directory_path() / "obrussa_vb_box.step").string();
  REQUIRE(write_box_step(box_step, {300, 200, 100}, &err));
  const auto holed_step = (std::filesystem::temp_directory_path() / "obrussa_vb_holed.step").string();
  REQUIRE(write_holed_box_step(holed_step, &err));
  const auto scene_step = (std::filesystem::temp_directory_path() / "obrussa_vb_sedan.step").string();
  REQUIRE(write_demo_scene_step(scene_step, "car_sedan", &err, 0, false));

  {
    auto s = fresh();
    Json j = Json::obj();
    j.o["path"] = Json::str(box_step);
    REQUIRE(s.apply("ImportStep", j).ok);
    REQUIRE(s.doc.instances.size() == 1);
    const AxisSolid a = brep_axis_solid(s.doc, s.doc.instances.begin()->second);
    REQUIRE(a.kind == 1);
    CHECK(a.box.mn.x == Catch::Approx(0).margin(1e-9));
    CHECK(a.box.mn.y == Catch::Approx(0).margin(1e-9));
    CHECK(a.box.mn.z == Catch::Approx(0).margin(1e-9));
    CHECK(a.box.mx.x == Catch::Approx(300).margin(1e-9));
    CHECK(a.box.mx.y == Catch::Approx(200).margin(1e-9));
    CHECK(a.box.mx.z == Catch::Approx(100).margin(1e-9));
  }
  {
    // A box with a hole through it is neither: its bounding box would claim the hole.
    auto s = fresh();
    Json j = Json::obj();
    j.o["path"] = Json::str(holed_step);
    REQUIRE(s.apply("ImportStep", j).ok);
    REQUIRE(s.doc.instances.size() == 1);
    CHECK(brep_axis_solid(s.doc, s.doc.instances.begin()->second).kind == 0);
  }
  {
    // The corpus solids: every box and cylinder matches the distance the verifier measures.
    auto s = fresh();
    Json j = Json::obj();
    j.o["path"] = Json::str(scene_step);
    REQUIRE(s.apply("ImportStep", j).ok);
    int n[3] = {0, 0, 0};
    for (auto& kv : s.doc.instances) {
      const Instance& inst = kv.second;
      const AxisSolid a = brep_axis_solid(s.doc, inst);
      ++n[a.kind];
      if (a.kind == 1) {
        const Vec3 c = (a.box.mn + a.box.mx) * 0.5;
        CHECK(surface(s.doc, inst, with(c, 0, a.box.mx.x + 7)) == Catch::Approx(7).margin(1e-5));
        CHECK(surface(s.doc, inst, with(c, 2, a.box.mn.z - 3)) == Catch::Approx(3).margin(1e-5));
      } else if (a.kind == 2) {
        const int k = a.axis, m = (k + 1) % 3;
        const double mid = (comp(a.box.mn, k) + comp(a.box.mx, k)) * 0.5;
        const Vec3 on = with(a.c, k, mid);
        CHECK(surface(s.doc, inst, with(on, m, comp(on, m) + a.r + 9)) == Catch::Approx(9).margin(1e-5));
        CHECK(surface(s.doc, inst, with(on, k, comp(a.box.mx, k) + 5)) == Catch::Approx(5).margin(1e-5));
      }
    }
    INFO("other " << n[0] << " box " << n[1] << " cyl " << n[2]);
    CHECK(n[0] == 0);
    CHECK(n[1] > 0);
    CHECK(n[2] > 0);
  }
}

TEST_CASE("V-b superset islands keep every clash-free tray point", "[vb]") {
  if (!require_occt("V-b superset islands keep every clash-free tray point")) return;
  auto s = fresh();
  add_tray(s, {2000, 40, 40}, {0, 0, 0});
  REQUIRE(s.add_box({200, 200, 200}).ok);  // buries the middle
  Xform xc;
  xc.t = {600, 0, 0};
  REQUIRE(s.add_cyl(60, 300, xc).ok);  // crosses the tray
  Xform xr;
  const double c = std::cos(kPi / 4), sn = std::sin(kPi / 4);
  xr.r[0] = c;
  xr.r[1] = -sn;
  xr.r[3] = sn;
  xr.r[4] = c;
  xr.t = {-600, 75, 0};
  REQUIRE(s.add_box({100, 100, 300}, xr).ok);  // a corner pokes in
  auto sid = s.add_spec(hv24()).id;
  const Spec& sp = s.doc.specs.at(sid);
  const auto isl = clip_superset_islands(s.doc, s.pack, sp);
  REQUIRE(isl.size() == 3);
  REQUIRE_FALSE(in_any(isl, {0, 0, 0}));
  REQUIRE_FALSE(in_any(isl, {600, 0, 0}));
  // C-CLASH passes a centreline point only rad − eps clear of every solid.
  const double need = sp.od_mm * 0.5 - s.pack.eps_mm;
  uint64_t st = 0x9E3779B97F4A7C15ULL;
  auto u = [&] {
    st ^= st << 13;
    st ^= st >> 7;
    st ^= st << 17;
    return static_cast<double>(st >> 11) * (1.0 / 9007199254740992.0);
  };
  int legal = 0, blocked = 0;
  for (int i = 0; i < 3000; ++i) {
    const Vec3 p{-1000 + 2000 * u(), -20 + 40 * u(), -20 + 40 * u()};
    double clear = 1e300;
    for (auto& kv : s.doc.instances)
      if (!is_prefer_corridor(s.doc, kv.second)) clear = std::min(clear, surface(s.doc, kv.second, p));
    if (clear < need) {
      ++blocked;
      continue;
    }
    ++legal;
    INFO(p.x << " " << p.y << " " << p.z << " clear " << clear);
    REQUIRE(in_any(isl, p));
  }
  CHECK(legal > 1500);
  CHECK(blocked > 200);
}

TEST_CASE("V-b superset follows the scene", "[vb]") {
  if (!require_occt("V-b superset follows the scene")) return;
  auto s = fresh();
  add_tray(s, {2000, 40, 40}, {0, 0, 0});
  auto sid = s.add_spec(hv24()).id;
  const auto before = clip_superset_islands(s.doc, s.pack, s.doc.specs.at(sid));
  REQUIRE(before.size() == 1);
  REQUIRE(s.add_box({200, 200, 200}).ok);
  CHECK(clip_superset_islands(s.doc, s.pack, s.doc.specs.at(sid)).size() == 2);
  REQUIRE(s.undo().ok);
  const auto after = clip_superset_islands(s.doc, s.pack, s.doc.specs.at(sid));
  REQUIRE(after.size() == 1);
  CHECK(after[0].mn.x == before[0].mn.x);
  CHECK(after[0].mx.x == before[0].mx.x);
}

TEST_CASE("V-b end bound terms", "[vb]") {
  auto s = fresh();
  auto sid = s.add_spec(hv24()).id;
  const Spec& sp = s.doc.specs.at(sid);
  const double R = sp.r_min_mm - s.pack.eps_mm;
  const double l0 = 2 * sp.od_mm - s.pack.eps_mm;
  const double budget = s.pack.clip_span(SolverKind::cable) + s.pack.clip_end_mm + 2 * s.pack.eps_mm;
  const Vec3 p{0, 0, 0}, ax{1, 0, 0};
  SECTION("lateral is tight against the fastest turn") {
    const double D = 100;
    auto e = clip_end_bound(s.doc, s.pack, sp, p, ax, {box_of({0, D, -20}, {3000, D + 40, 20})});
    // The shortest straight C-STRAIGHT passes, then an arc C-BEND passes, until it reaches y = D.
    const double fastest = l0 + R * std::acos(1 - D / R);
    CHECK(std::string(e.term) == "lateral");
    CHECK(e.lb <= fastest);
    CHECK(e.lb >= fastest - 1.5);
  }
  SECTION("behind the port costs a half turn") {
    auto e = clip_end_bound(s.doc, s.pack, sp, p, ax, {box_of({-400, -20, -20}, {-360, 20, 20})});
    CHECK(std::string(e.term) == "behind");
    CHECK(e.lb > kPi * R);
  }
  SECTION("a box that ends beside the straight needs an overshoot") {
    auto e = clip_end_bound(s.doc, s.pack, sp, p, ax, {box_of({0, 60, -20}, {100, 100, 20})});
    CHECK(std::string(e.term) == "window");
    CHECK(e.lb > budget);
  }
  SECTION("a wall across the plane forces a wrap") {
    Xform xw;
    xw.t = {0, 45, 0};
    REQUIRE(s.add_box({4000, 30, 600}, xw).ok);  // y 30..60, z ±300, spans every reachable x
    auto e = clip_end_bound(s.doc, s.pack, sp, p, ax, {box_of({0, 100, -20}, {3000, 140, 20})});
    CHECK(std::string(e.term) == "wrap");
    CHECK(e.wrap_n == 1);
    CHECK(e.wrap_d > 550);
    CHECK(e.lb > budget);
  }
}

TEST_CASE("V-b clip_unsat rejects a cable that cannot bend into a parallel tray", "[vb]") {
  auto verdict = [](double D, SolverKind sk) {
    auto s = fresh();
    add_tray(s, {2400, 40, 40}, {1000, D, 0});
    Spec sp = hv24();
    if (sk == SolverKind::pipe) {
      sp.solver = SolverKind::pipe;
      sp.sys = SystemKind::air;
    }
    auto sid = s.add_spec(sp).id;
    return clip_unsat(s.doc, s.pack, s.doc.specs.at(sid), {0, 0, 0}, {1, 0, 0}, {2000, 0, 0},
                      {-1, 0, 0});
  };
  // Tray face 460 mm off the axis: 2od of straight, a quarter turn at r_min, then 460 − r_min.
  auto far = verdict(480, SolverKind::cable);
  CHECK(std::string(far.why ? far.why : "") == "bend_a");
  CHECK(std::string(far.a.term) == "lateral");
  CHECK(far.a.lb > far.budget);
  auto near = verdict(300, SolverKind::cable);
  CHECK(near.why == nullptr);
  CHECK(near.a.lb < near.budget);
  CHECK(near.b.lb < near.budget);
  // Pipes turn at elbows: the end bounds are for cables.
  CHECK(verdict(480, SolverKind::pipe).why == nullptr);
}

TEST_CASE("V-b recommend_run refuses with the bend bound", "[vb]") {
  auto s = fresh();
  add_tray(s, {2400, 40, 40}, {1000, 480, 0});
  auto sid = s.add_spec(hv24()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {2000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  auto u = clip_unsat(s.doc, s.pack, s.doc.specs.at(sid), {0, 0, 0}, {1, 0, 0}, {2000, 0, 0},
                      {-1, 0, 0});
  REQUIRE(std::string(u.why ? u.why : "") == "bend_a");
  auto rec = s.recommend_run(pa, pb, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code == "NO_SUPPORT");
  REQUIRE(rec.error == "bend_a");
  CHECK(rec.extra.at("meas").as_num() == Catch::Approx(u.a.lb).margin(1e-9));
  CHECK(rec.extra.at("limit").as_num() == Catch::Approx(u.budget).margin(1e-9));
  CHECK(rec.extra.at("bound").as_str() == "lateral");
  CHECK(s.doc.runs.empty());
}

TEST_CASE("V-b corpus end bounds", "[vb]") {
  if (!require_occt("V-b corpus end bounds")) return;
  struct Row {
    const char* scene;
    const char* a;
    const char* b;
    const char* spec;
    const char* why;
    double lbA, lbB;
  };
  const Row rows[] = {
      {"car_sedan_09", "p0", "p1", "s_hv_cable_20", "bend_a", 639.5852, 639.5852},
      {"car_sedan_15", "p0", "p1", "s_hv_cable_20", "bend_a", 557.0905, 557.0905},
      {"ship_ferry_14", "p2", "p3", "s_lv_signal_cable_12", "bend_a", 608.1378, 608.1378},
      {"ship_workboat_02", "p0", "p1", "s_hv_cable_24", "bend_b", 520.8376, 605.4140},
      // Constructed entries close these (V-c): the bound must leave them open.
      {"car_sedan_00", "p0", "p1", "s_hv_cable_20", "", 371.8856, 371.8856},
      {"ship_ferry_05", "p2", "p3", "s_lv_signal_cable_12", "", 490.1965, 490.1965},
      {"ship_naval_14", "p0", "p1", "s_hv_cable_24", "", 510.3099, 507.6376},
  };
  for (const Row& r : rows) {
    const std::string path = std::string(OBRUSSA_BENCH_V1_DIR) + "/" + r.scene + ".obrussa";
    // CI has no v1 corpus (build/bench-v1 is a copy of the v1 corpus, docs/orders/rl-split-order.md §1.5).
    if (!std::filesystem::exists(path)) {
      if (env_on("OBRUSSA_REQUIRE_CORPUS")) FAIL("corpus required but missing: " << path);
      SKIP("corpus missing: " << path);
    }
    auto s = fresh();
    std::string err;
    REQUIRE(load_obrussa(&s, path, &err));
    REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + s.doc.rule_pack_id + ".json", &err));
    const Port& pa = s.doc.ports.at(r.a);
    const Port& pb = s.doc.ports.at(r.b);
    auto u = clip_unsat(s.doc, s.pack, s.doc.specs.at(r.spec), port_world_p(s.doc, pa),
                        port_world_axis(s.doc, pa), port_world_p(s.doc, pb), port_world_axis(s.doc, pb));
    INFO(r.scene << " " << r.a << " " << r.b);
    CHECK(std::string(u.why ? u.why : "") == r.why);
    CHECK(u.a.lb == Catch::Approx(r.lbA).margin(1e-3));
    CHECK(u.b.lb == Catch::Approx(r.lbB).margin(1e-3));
  }
}

struct FaceScene {
  Session s;
  std::string sid, box;
};

// A 100 mm box whose near face crosses the x axis at x = xf, across ±100 in y and z.
static FaceScene face_scene(const Spec& sp, double xf) {
  FaceScene f{fresh(), {}, {}};
  f.sid = f.s.add_spec(sp).id;
  Xform xb;
  xb.t = {xf + 50, 0, 0};
  auto o = f.s.add_box({100, 200, 200}, xb);
  REQUIRE(o.ok);
  f.box = o.id;
  return f;
}

TEST_CASE("V-c stub_clash refuses exactly when every admitted stub ends too close", "[vc]") {
  const Vec3 pa{0, 0, 0}, axa{1, 0, 0}, pb{3000, 0, 0}, axb{-1, 0, 0};
  for (const bool pipe : {false, true}) {
    const Spec sp0 = pipe ? pipe32() : hv24();
    const RulePack pack = fresh().pack;
    const double eps = pack.eps_mm;
    const double L = 2 * sp0.od_mm - eps;
    const double lean = pipe ? (pack.pipe_ortho_deg + 1e-6) * kPi / 180.0 : std::asin(kAxisSin);
    const double rad = sp0.od_mm * 0.5, limit = rad - eps, reach = kJoinGapMm + 1e-6;
    // The cap's far corners sit at axial L cos(lean): a nearer face refuses, a farther one not.
    const double xf = L * std::cos(lean) + limit - reach;
    INFO((pipe ? "pipe" : "cable") << " xf " << xf);
    // The stubs a verified run can start with: along the axis, and leaning the most.
    const Vec3 lean_y = axa * std::cos(lean) + Vec3{0, 1, 0} * std::sin(lean);
    const Vec3 lean_z = axa * std::cos(lean) - Vec3{0, 0, 1} * std::sin(lean);
    {
      auto f = face_scene(sp0, xf - 0.01);
      const Spec& sp = f.s.doc.specs.at(f.sid);
      auto sc = stub_clash(f.s.doc, f.s.pack, sp, pa, axa, pb, axb);
      REQUIRE(sc.port != nullptr);
      CHECK(std::string(sc.port) == "a");
      CHECK_FALSE(sc.at_port);
      CHECK(sc.inst == f.box);
      CHECK(sc.sd == Catch::Approx(xf - 0.01 - L * std::cos(lean)).margin(1e-9));
      CHECK(sc.reach == Catch::Approx(reach).margin(1e-15));
      CHECK(sc.limit == Catch::Approx(limit).margin(1e-12));
      auto sb = stub_clash(f.s.doc, f.s.pack, sp, pb, axb, pa, axa);
      REQUIRE(sb.port != nullptr);
      CHECK(std::string(sb.port) == "b");
      if (occ_available()) {
        // Each of them ends closer than rad - eps: C-CLASH fails it.
        const Instance& inst = f.s.doc.instances.at(f.box);
        for (const Vec3& w : {axa, lean_y, lean_z})
          CHECK(surface(f.s.doc, inst, pa + w * L) - rad < -eps);
      }
    }
    {
      auto f = face_scene(sp0, xf + 0.01);
      const Spec& sp = f.s.doc.specs.at(f.sid);
      CHECK(stub_clash(f.s.doc, f.s.pack, sp, pa, axa, pb, axb).port == nullptr);
      if (occ_available()) {
        // The most leaning stub ends clear: the bound gives away no more than reach + 0.01.
        const Instance& inst = f.s.doc.instances.at(f.box);
        CHECK(surface(f.s.doc, inst, pa + lean_y * L) - rad >= -eps);
      }
    }
  }
  {
    // A tray is not an obstacle: C-CLASH skips prefer corridors.
    auto f = face_scene(hv24(), 10);
    REQUIRE(f.s.set_corridor(f.box, true, 0.4).ok);
    CHECK(stub_clash(f.s.doc, f.s.pack, f.s.doc.specs.at(f.sid), pa, axa, pb, axb).port == nullptr);
  }
}

TEST_CASE("V-c stub_clash names a port point inside the limit", "[vc]") {
  const Vec3 pa{0, 0, 0}, axa{1, 0, 0}, pb{3000, 0, 0}, axb{-1, 0, 0};
  const Spec sp0 = hv24();
  const double eps = fresh().pack.eps_mm;
  const double limit = sp0.od_mm * 0.5 - eps, reach = kJoinGapMm + 1e-6;
  {
    // The port inside the box.
    auto f = face_scene(sp0, -30);
    auto sc = stub_clash(f.s.doc, f.s.pack, f.s.doc.specs.at(f.sid), pa, axa, pb, axb);
    REQUIRE(sc.port != nullptr);
    CHECK(std::string(sc.port) == "a");
    CHECK(sc.at_port);
    CHECK(sc.inst == f.box);
    CHECK(sc.sd == Catch::Approx(-30).margin(1e-9));
  }
  // A face behind the port: the stub leaves it, but the run starts at the port.
  for (const double dx : {-0.01, 0.01}) {
    const double back = limit - reach + dx;  // the port point's distance to the face
    auto f = face_scene(sp0, -back - 100);
    auto sc = stub_clash(f.s.doc, f.s.pack, f.s.doc.specs.at(f.sid), pa, axa, pb, axb);
    INFO("dx " << dx);
    if (dx < 0) {
      REQUIRE(sc.port != nullptr);
      CHECK(sc.at_port);
      CHECK(sc.sd == Catch::Approx(back).margin(1e-9));
      if (occ_available())
        CHECK(surface(f.s.doc, f.s.doc.instances.at(f.box), pa) - sp0.od_mm * 0.5 < -eps);
    } else {
      CHECK(sc.port == nullptr);
    }
  }
}

TEST_CASE("V-c corpus stub clash", "[vc]") {
  if (!require_occt("V-c corpus stub clash")) return;
  struct Row {
    const char* scene;
    const char* a;
    const char* b;
    const char* spec;
    const char* port;  // nullptr: no refusal
    bool at_port;
    const char* inst;
    double sd;
  };
  const Row rows[] = {
      // The illegal pair: a box 75.5 mm before b, inside every admitted pipe stub's end. The box's
      // face is read off its B-Rep (y 1664.5059); the document rounds it to 1611.28 + 106.454 / 2.
      {"ship_tanker_01", "p0", "p1", "s_fuel_pipe_32", "b", false, "06G806WHVWE088P5MMF15GECZ4",
       11.787424},
      {"bld_house_00", "p2", "p3", "s_water_waste_pipe_50", "b", true, "06G8071AQP5PEHRQNQ034JB971",
       20.0},
      {"bld_factory_00", "p2", "p3", "s_air_pipe_40", "a", true, "06G8072Z6DYFSW60PFSSNTPTN4", -260.0},
      {"car_bus_07", "p0", "p1", "s_hv_cable_24", "a", false, "06G8070TXHMVXVPHM68AKK1JJ6", -27.95},
      {"bld_office_01", "p0", "p1", "s_lv_signal_cable_12", "a", false, "06G8073JJEB4FDH2G1R7Y9QH25",
       -3.95},
      // Solved, and the lanes' pairs (V-c): nothing to refuse.
      {"bld_apt_00", "p2", "p3", "s_water_potable_pipe_25", nullptr, false, "", 0},
      {"car_sedan_00", "p0", "p1", "s_hv_cable_20", nullptr, false, "", 0},
      {"ship_ferry_05", "p2", "p3", "s_lv_signal_cable_12", nullptr, false, "", 0},
      {"ship_naval_14", "p0", "p1", "s_hv_cable_24", nullptr, false, "", 0},
  };
  for (const Row& r : rows) {
    const std::string path = std::string(OBRUSSA_BENCH_V1_DIR) + "/" + r.scene + ".obrussa";
    if (!std::filesystem::exists(path)) {
      if (env_on("OBRUSSA_REQUIRE_CORPUS")) FAIL("corpus required but missing: " << path);
      SKIP("corpus missing: " << path);
    }
    auto s = fresh();
    std::string err;
    REQUIRE(load_obrussa(&s, path, &err));
    REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + s.doc.rule_pack_id + ".json", &err));
    const Port& pa = s.doc.ports.at(r.a);
    const Port& pb = s.doc.ports.at(r.b);
    auto sc = stub_clash(s.doc, s.pack, s.doc.specs.at(r.spec), port_world_p(s.doc, pa),
                         port_world_axis(s.doc, pa), port_world_p(s.doc, pb), port_world_axis(s.doc, pb));
    INFO(r.scene << " " << r.a << " " << r.b << " port " << (sc.port ? sc.port : "-") << " inst "
                 << sc.inst << " sd " << sc.sd);
    if (!r.port) {
      CHECK(sc.port == nullptr);
      continue;
    }
    REQUIRE(sc.port != nullptr);
    CHECK(std::string(sc.port) == r.port);
    CHECK(sc.at_port == r.at_port);
    CHECK(sc.inst == r.inst);
    CHECK(sc.sd == Catch::Approx(r.sd).margin(1e-5));
    CHECK(sc.sd + sc.reach < sc.limit);
  }
}

TEST_CASE("V-c recommend_run refuses a clashing stub before the solver", "[vc]") {
  struct Case {
    double cx;  // the 100 mm box's centre on the x axis
    const char* code;
    const char* error;
    const char* stub;
  };
  // Ports at x = 0 (+x) and x = 600 (-x): short enough that clip_unsat lets the pair through.
  const Case cases[] = {
      {90, "START_BLOCKED", "STUB_CLASH", "cap"},  // the face x = 40 inside a's 47.95 mm stub
      {0, "START_BLOCKED", "IN_SOLID", "port"},    // a inside the box
      {510, "GOAL_BLOCKED", "STUB_CLASH", "cap"},  // the face x = 560 inside b's stub
      {300, nullptr, nullptr, nullptr},            // off both stubs
  };
  const Vec3 pa{0, 0, 0}, axa{1, 0, 0}, pb{600, 0, 0}, axb{-1, 0, 0};
  for (const Case& c : cases) {
    INFO("cx " << c.cx);
    auto s = fresh();
    auto sid = s.add_spec(hv24()).id;
    Xform xb;
    xb.t = {c.cx, 0, 0};
    auto box = s.add_box({100, 200, 200}, xb);
    REQUIRE(box.ok);
    Port a, b;
    a.p_local = pa;
    a.axis_local = axa;
    a.spec_id = sid;
    b.p_local = pb;
    b.axis_local = axb;
    b.spec_id = sid;
    auto ida = s.define_port(a).id;
    auto idb = s.define_port(b).id;
    const Spec& sp = s.doc.specs.at(sid);
    REQUIRE(clip_unsat(s.doc, s.pack, sp, pa, axa, pb, axb).why == nullptr);
    auto early = s.refuse_early(ida, idb, sid);
    if (!c.code) {
      CHECK(early.ok);
      continue;
    }
    const StubClash sc = stub_clash(s.doc, s.pack, sp, pa, axa, pb, axb);
    REQUIRE(sc.port != nullptr);
    auto rec = s.recommend_run(ida, idb, sid, 0);
    INFO(rec.code << " " << rec.error);
    REQUIRE_FALSE(rec.ok);
    CHECK(rec.code == c.code);
    CHECK(rec.error == c.error);
    CHECK(rec.extra.at("stub").as_str() == c.stub);
    CHECK(rec.extra.at("meas").as_num() == Catch::Approx(sc.sd + sc.reach).margin(1e-12));
    CHECK(rec.extra.at("limit").as_num() == Catch::Approx(sp.od_mm * 0.5 - s.pack.eps_mm).margin(1e-12));
    CHECK(rec.extra.at("meas").as_num() < rec.extra.at("limit").as_num());
    CHECK(rec.extra.at("inst").as_str() == box.id);
    CHECK(s.doc.runs.empty());
    // refuse_early says the same without the solver.
    CHECK_FALSE(early.ok);
    CHECK(early.code == rec.code);
    CHECK(early.error == rec.error);
  }
}

// Two trays, each on one port's axis: tray 1 (x 300..1300) on a's, tray 2 (x 100..700, y = yb)
// on b's. Each port is within budget of both trays in a straight line.
struct GapScene {
  Session s;
  std::string sid, pa, pb;
  Aabb t1, t2;
};

static GapScene gap_scene(double yb) {
  GapScene g{fresh(), {}, {}, {}, box_of({300, -20, -20}, {1300, 20, 20}),
             box_of({100, yb - 20, -20}, {700, yb + 20, 20})};
  add_tray(g.s, {1000, 40, 40}, {800, 0, 0});
  add_tray(g.s, {600, 40, 40}, {400, yb, 0});
  g.sid = g.s.add_spec(hv24()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = g.sid;
  b.p_local = {1000, yb, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = g.sid;
  g.pa = g.s.define_port(a).id;
  g.pb = g.s.define_port(b).id;
  return g;
}

TEST_CASE("F-v2 clip_unsat joins the islands each end's bound reaches", "[fv2]") {
  const Vec3 pa{0, 0, 0}, axa{1, 0, 0}, axb{-1, 0, 0};
  for (double yb : {480.0, 430.0}) {
    INFO("yb " << yb);
    auto g = gap_scene(yb);
    const Spec& sp = g.s.doc.specs.at(g.sid);
    const Vec3 pb{1000, yb, 0};
    const double budget =
        g.s.pack.clip_span(SolverKind::cable) + g.s.pack.clip_end_mm + 2 * g.s.pack.eps_mm;
    // Straight into its own tray; a quarter turn at r_min and more into the other one.
    CHECK(clip_end_bound(g.s.doc, g.s.pack, sp, pa, axa, {g.t1}).lb < budget);
    CHECK(clip_end_bound(g.s.doc, g.s.pack, sp, pa, axa, {g.t2}).lb > budget);
    CHECK(clip_end_bound(g.s.doc, g.s.pack, sp, pb, axb, {g.t2}).lb < budget);
    CHECK(clip_end_bound(g.s.doc, g.s.pack, sp, pb, axb, {g.t1}).lb > budget);
    auto u = clip_unsat(g.s.doc, g.s.pack, sp, pa, axa, pb, axb);
    CHECK(u.a.lb < u.budget);
    CHECK(u.b.lb < u.budget);
    // 480: the trays are 440 apart, past span + eps. 430: 390 apart, one hop.
    CHECK(std::string(u.why ? u.why : "") == (yb > 450 ? "bend_gap" : ""));
  }
}

TEST_CASE("F-v2 recommend_run refuses when the end bounds leave the trays apart", "[fv2]") {
  auto g = gap_scene(480);
  auto rec = g.s.recommend_run(g.pa, g.pb, g.sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code == "NO_SUPPORT");
  REQUIRE(rec.error == "bend_gap");
  CHECK_FALSE(rec.extra.has("bound"));
  CHECK(g.s.doc.runs.empty());
  // Let past the gate, the solver finds no run the verifier passes either.
  auto cands = solve_candidates(g.s.doc, g.s.pack, g.s.doc.ports.at(g.pa), g.s.doc.ports.at(g.pb),
                                g.s.doc.specs.at(g.sid), 0);
  auto acc = g.s.accept_candidates(g.pa, g.pb, g.sid, 0, cands);
  INFO(acc.code << " " << acc.error);
  CHECK_FALSE(acc.ok);
  CHECK(g.s.doc.runs.empty());
}

TEST_CASE("F-v2 corpus bend gap", "[fv2]") {
  if (!require_occt("F-v2 corpus bend gap")) return;
  const std::string path = std::string(OBRUSSA_BENCH_DIR) + "/ship_workboat_14.obrussa";
  // build/bench is the v2 corpus after the regeneration (docs/orders/rl-split-order.md §1.5). CI has no corpus.
  std::ifstream pf(path + ".pairs.json", std::ios::binary);
  if (!pf) {
    if (env_on("OBRUSSA_REQUIRE_CORPUS")) FAIL("corpus required but missing: " << path);
    SKIP("corpus missing: " << path);
  }
  std::string err;
  const Json side = parse_json(std::string(std::istreambuf_iterator<char>(pf), {}), &err);
  REQUIRE(err.empty());
  if (side.at("gen_ver").as_num() != 2) {
    if (env_on("OBRUSSA_REQUIRE_CORPUS")) FAIL("not the v2 corpus: " << path);
    SKIP("not the v2 corpus: " << path);
  }
  auto s = fresh();
  REQUIRE(load_obrussa(&s, path, &err));
  REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + s.doc.rule_pack_id + ".json", &err));
  const Port& pa = s.doc.ports.at("p0");
  const Port& pb = s.doc.ports.at("p1");
  auto u = clip_unsat(s.doc, s.pack, s.doc.specs.at("s_hv_cable_24"), port_world_p(s.doc, pa),
                      port_world_axis(s.doc, pa), port_world_p(s.doc, pb), port_world_axis(s.doc, pb));
  // The v2 baseline's one illegal pair (C-CLIP 572.95): b bends into the tray a reaches only past
  // budget, and the tray b reaches is out of a hop.
  CHECK(std::string(u.why ? u.why : "") == "bend_gap");
  CHECK(u.a.lb == Catch::Approx(482.4810).margin(1e-3));
  CHECK(u.b.lb == Catch::Approx(461.7678).margin(1e-3));
}

// S-1a (docs/orders/s1a-ship-order.md): end_bound asks for the wrap detour of a target only when its bound before the
// wrap is within the budget, or when no target is. The nearest target, its bound and its term must be what they are
// when every wrap is asked: a call with every target gives what the per-target calls (each of which always asks) give.
TEST_CASE("S-1a the end bound of a target list is the nearest of the end bounds of its targets", "[wrapdefer]") {
  uint64_t st = 0x2545F4914F6CDD1DULL;
  auto u = [&] {
    st ^= st << 13;
    st ^= st >> 7;
    st ^= st << 17;
    return static_cast<double>(st >> 11) * (1.0 / 9007199254740992.0);
  };
  auto rnd = [&](double lo, double hi) { return lo + (hi - lo) * u(); };
  int n_near = 0, n_far = 0, n_wrap = 0, n_moved = 0;
  for (int trial = 0; trial < 240; ++trial) {
    auto s = fresh();
    auto sid = s.add_spec(hv24()).id;
    const double budget = s.pack.clip_span(SolverKind::cable) + s.pack.clip_end_mm + 2 * s.pack.eps_mm;
    // walls across the plane of a port on the x axis: each spans every reachable x
    const int n_walls = static_cast<int>(rnd(0, 4.99));
    for (int w = 0; w < n_walls; ++w) {
      Xform xw;
      xw.t = {0, rnd(-500, 500), rnd(-150, 150)};
      REQUIRE(s.add_box({rnd(3000, 5000), rnd(20, 80), rnd(100, 500)}, xw).ok);
    }
    const Spec& sp = s.doc.specs.at(sid);
    const Vec3 p{0, 0, 0}, ax{trial % 2 ? 1.0 : -1.0, 0, 0};
    std::vector<Aabb> targets;
    const int n_t = 2 + static_cast<int>(rnd(0, 4.99));
    for (int t = 0; t < n_t; ++t) {
      const double x0 = rnd(-300, 1500) * ax.x, len = rnd(100, 3000);
      const double y0 = rnd(-900, 900), z0 = rnd(-200, 200);
      targets.push_back(box_of({std::min(x0, x0 + len * ax.x), y0, z0},
                               {std::max(x0, x0 + len * ax.x), y0 + rnd(20, 60), z0 + rnd(20, 60)}));
    }
    const EndBound all = clip_end_bound(s.doc, s.pack, sp, p, ax, targets);
    EndBound want;
    int want_box = -1;
    for (int t = 0; t < n_t; ++t) {
      const EndBound one = clip_end_bound(s.doc, s.pack, sp, p, ax, {targets[static_cast<size_t>(t)]});
      if (want_box < 0 || one.lb < want.lb) {
        want = one;
        want_box = t;
      }
    }
    INFO("trial " << trial << " walls " << n_walls << " targets " << n_t);
    REQUIRE(all.box == want_box);
    REQUIRE(all.lb == want.lb);
    REQUIRE(std::string(all.term) == std::string(want.term));
    REQUIRE(all.wrap_d == want.wrap_d);
    REQUIRE(all.wrap_n == want.wrap_n);
    (all.lb <= budget ? n_near : n_far)++;
    if (std::string(all.term) == "wrap") ++n_wrap;
    if (all.box != 0) ++n_moved;
  }
  INFO("within the budget " << n_near << ", past it " << n_far << ", wrap " << n_wrap << ", not the first " << n_moved);
  CHECK(n_near >= 20);
  CHECK(n_far >= 20);
  CHECK(n_wrap >= 20);
  CHECK(n_moved >= 20);
}
