// Round IM (docs/orders/im-move-order.md): an imported part's inspection shape (its BRep) and its display mesh go
// where its instance goes. Before this round MoveInstance and PlaceInstance changed an imported instance's
// transform and box but left the BRep where the STEP file put it, so the verifier passed a run the moved part sat
// on. Found while filming the intro video.
#include "catch_amalgamated.hpp"
#include "obrussa/json.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include "obrussa/store.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <string>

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

static Spec cable_spec() {
  Spec s;
  s.od_mm = 6;
  s.r_min_mm = 5 * 6 + 6 / 2.0;
  s.sys = SystemKind::lv_signal;
  s.solver = SolverKind::cable;
  return s;
}

static Xform at(double x, double y, double z) {
  Xform xf;
  xf.t = {x, y, z};
  return xf;
}

// deg degrees about z (counter-clockwise seen from +z), centred on (x, y, z).
static Xform turned_z(double deg, double x, double y, double z) {
  const double a = deg * 3.14159265358979323846 / 180.0;
  const double c = deg == 90 ? 0.0 : std::cos(a), s = deg == 90 ? 1.0 : std::sin(a);
  Xform xf;
  const double r[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
  for (int i = 0; i < 9; ++i) xf.r[i] = r[i];
  xf.t = {x, y, z};
  return xf;
}

struct Imp {
  std::string inst, body;
};

// A STEP box from (0,0,0) to size, imported as is: its instance sits at the box centre.
static Imp import_box(Session& s, Vec3 size, const std::string& name) {
  auto dir = std::filesystem::temp_directory_path();
  auto step = (dir / ("obrussa_im_" + name + ".step")).string();
  std::string err;
  REQUIRE(write_box_step(step, size, &err));
  std::set<std::string> before;
  for (auto& kv : s.doc.instances) before.insert(kv.first);
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  j.o["autosave"] = Json::str((dir / ("obrussa_im_" + name + "_autosave.obrussa")).string());
  auto o = s.apply("ImportStep", j);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  Imp r;
  for (auto& kv : s.doc.instances)
    if (!before.count(kv.first)) r.inst = kv.first;
  REQUIRE_FALSE(r.inst.empty());
  r.body = s.doc.instances.at(r.inst).body_id;
  REQUIRE(s.doc.bodies.at(r.body).origin == BodyOrigin::imported);
  return r;
}

// A straight verified run from p to q with free ports.
static std::string verified_line(Session& s, Vec3 p, Vec3 q) {
  auto spec = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = p;
  a.axis_local = (q - p).normalized();
  a.spec_id = spec;
  b.p_local = q;
  b.axis_local = (p - q).normalized();
  b.spec_id = spec;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  auto sk = s.sketch_run(pa, pb, spec, {p, q});
  REQUIRE(sk.ok);
  auto c = s.commit_run(sk.id);
  INFO(c.code << " " << c.error);
  REQUIRE(c.ok);
  REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::verified);
  return sk.id;
}

static Aabb mesh_box(const TessMesh& m) {
  Aabb b;
  b.mn = {1e300, 1e300, 1e300};
  b.mx = {-1e300, -1e300, -1e300};
  for (size_t i = 0; i + 2 < m.xyz.size(); i += 3) {
    b.mn = {std::min(b.mn.x, double(m.xyz[i])), std::min(b.mn.y, double(m.xyz[i + 1])),
            std::min(b.mn.z, double(m.xyz[i + 2]))};
    b.mx = {std::max(b.mx.x, double(m.xyz[i])), std::max(b.mx.y, double(m.xyz[i + 1])),
            std::max(b.mx.z, double(m.xyz[i + 2]))};
  }
  return b;
}

static bool inside(const Session& s, const std::string& inst, Vec3 p) {
  return brep_contains_point(s.doc, s.doc.instances.at(inst), p);
}

TEST_CASE("IM MoveInstance of an imported part onto a verified run stales it and Reverify fails it", "[im]") {
  if (!require_occt("IM MoveInstance of an imported part")) return;
  auto s = fresh();
  auto im = import_box(s, {80, 40, 20}, "move");
  auto run = verified_line(s, {-20, 200, 10}, {100, 200, 10});
  REQUIRE(s.move_instance(im.inst, at(40, 200, 10)).ok);
  REQUIRE(s.doc.runs.at(run).status == RunStatus::stale);
  auto rv = s.reverify(run);
  INFO(rv.code << " " << rv.error);
  REQUIRE_FALSE(rv.ok);
  CHECK(rv.code == "C-CLASH");
  REQUIRE(s.doc.runs.at(run).status == RunStatus::failed);
}

TEST_CASE("IM a moved imported shape and its mesh are where the instance is, and Undo takes them back", "[im]") {
  if (!require_occt("IM a moved imported shape and its mesh")) return;
  auto s = fresh();
  auto im = import_box(s, {80, 40, 20}, "undo");
  REQUIRE(inside(s, im.inst, {40, 20, 10}));
  REQUIRE(s.move_instance(im.inst, at(40, 200, 10)).ok);
  CHECK(inside(s, im.inst, {40, 200, 10}));
  CHECK_FALSE(inside(s, im.inst, {40, 20, 10}));
  Aabb mb = mesh_box(s.doc.tess.at(im.inst));
  CHECK(mb.mn.y == Catch::Approx(180).margin(0.5));
  CHECK(mb.mx.y == Catch::Approx(220).margin(0.5));
  REQUIRE(s.undo().ok);
  CHECK(inside(s, im.inst, {40, 20, 10}));
  CHECK_FALSE(inside(s, im.inst, {40, 200, 10}));
  mb = mesh_box(s.doc.tess.at(im.inst));
  CHECK(mb.mn.y == Catch::Approx(0).margin(0.5));
  CHECK(mb.mx.y == Catch::Approx(40).margin(0.5));
  REQUIRE(s.redo().ok);
  CHECK(inside(s, im.inst, {40, 200, 10}));
  mb = mesh_box(s.doc.tess.at(im.inst));
  CHECK(mb.mn.y == Catch::Approx(180).margin(0.5));
}

TEST_CASE("IM a turned imported part is checked turned", "[im]") {
  if (!require_occt("IM a turned imported part")) return;
  auto s = fresh();
  // Centre (60, 20, 10); turned a quarter about z on that centre it spans x 40..80 and y -40..80.
  auto im = import_box(s, {120, 40, 20}, "turn");
  auto run = verified_line(s, {30, 75, 10}, {90, 75, 10});
  REQUIRE(s.move_instance(im.inst, turned_z(90, 60, 20, 10)).ok);
  CHECK(inside(s, im.inst, {60, 70, 10}));
  CHECK_FALSE(inside(s, im.inst, {10, 20, 10}));
  auto rv = s.reverify(run);
  INFO(rv.code << " " << rv.error);
  REQUIRE_FALSE(rv.ok);
  CHECK(rv.code == "C-CLASH");
  REQUIRE(s.doc.runs.at(run).status == RunStatus::failed);
  // A quarter turn cannot tell a turn from its reverse on a box; 45 degrees can: the long axis runs along
  // (1, 1), so (95, 55) is inside and its mirror (95, -15) is not.
  REQUIRE(s.move_instance(im.inst, turned_z(45, 60, 20, 10)).ok);
  CHECK(inside(s, im.inst, {95, 55, 10}));
  CHECK_FALSE(inside(s, im.inst, {95, -15, 10}));
}

TEST_CASE("IM PlaceInstance of an imported body puts the copy's shape where the copy is", "[im]") {
  if (!require_occt("IM PlaceInstance of an imported body")) return;
  auto s = fresh();
  auto im = import_box(s, {80, 40, 20}, "place");
  auto run = verified_line(s, {-20, 200, 10}, {100, 200, 10});
  auto pl = s.place_instance(im.body, at(40, 200, 10));
  REQUIRE(pl.ok);
  CHECK(inside(s, pl.id, {40, 200, 10}));
  CHECK(inside(s, im.inst, {40, 20, 10}));
  CHECK_FALSE(inside(s, im.inst, {40, 200, 10}));
  REQUIRE(s.doc.runs.at(run).status == RunStatus::stale);
  auto rv = s.reverify(run);
  INFO(rv.code << " " << rv.error);
  REQUIRE_FALSE(rv.ok);
  CHECK(rv.code == "C-CLASH");
  REQUIRE(s.doc.runs.at(run).status == RunStatus::failed);
}

TEST_CASE("IM a moved imported part stays moved through save and load, in mm and in inch", "[im]") {
  if (!require_occt("IM a moved imported part through save and load")) return;
  auto s = fresh();
  auto im = import_box(s, {80, 40, 20}, "save");
  REQUIRE(s.move_instance(im.inst, at(40, 200, 10)).ok);
  auto dir = std::filesystem::temp_directory_path();
  std::string err;
  auto mm_path = (dir / "obrussa_im_save_mm.obrussa").string();
  REQUIRE(save_obrussa(s, mm_path, &err));
  Session a;
  REQUIRE(a.load_pack_file(pack_path(), &err));
  REQUIRE(load_obrussa(&a, mm_path, &err));
  CHECK(inside(a, im.inst, {40, 200, 10}));
  CHECK_FALSE(inside(a, im.inst, {40, 20, 10}));
  s.doc.units = "inch";
  auto in_path = (dir / "obrussa_im_save_inch.obrussa").string();
  REQUIRE(save_obrussa(s, in_path, &err));
  Session b;
  REQUIRE(b.load_pack_file(pack_path(), &err));
  REQUIRE(load_obrussa(&b, in_path, &err));
  CHECK(inside(b, im.inst, {40 * 25.4, 200 * 25.4, 10 * 25.4}));
  CHECK_FALSE(inside(b, im.inst, {40 * 25.4, 20 * 25.4, 10 * 25.4}));
  // Near the moved box's low corner, (4, 184, 4) in the file's numbers: the box spans x 0..80, y 180..220 and
  // z 0..20 there. Unscaled, brep_at would leave the box 976 mm further along x.
  CHECK(inside(b, im.inst, {4 * 25.4, 184 * 25.4, 4 * 25.4}));
}

TEST_CASE("IM only a moved imported body writes brep_at, so other documents keep their bytes", "[im]") {
  if (!require_occt("IM only a moved imported body writes brep_at")) return;
  auto s = fresh();
  auto im = import_box(s, {80, 40, 20}, "bytes");
  auto box = s.add_box({50, 50, 50}, at(500, 0, 0));
  REQUIRE(box.ok);
  CHECK(dump_json(s.doc.to_json()).find("brep_at") == std::string::npos);
  REQUIRE(s.move_instance(box.id, at(500, 300, 0)).ok);
  CHECK(dump_json(s.doc.to_json()).find("brep_at") == std::string::npos);
  REQUIRE(s.move_instance(im.inst, at(40, 200, 10)).ok);
  CHECK(dump_json(s.doc.to_json()).find("brep_at") != std::string::npos);
}
