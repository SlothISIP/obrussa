// Round ST (docs/orders/st-stale-order.md): every command that changes what the verifier reads turns verified
// runs stale, and Reverify re-checks any committed run (stale, verified or failed), so a run that a predicate
// fails never stays verified. Found while filming the intro video.
#include "catch_amalgamated.hpp"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include <cstdlib>
#include <filesystem>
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

struct Scene {
  std::string run, box, body, spec, a, b;
};

// A verified run from (0,0,0) to (400,0,0) and a 50 mm box far from it at x = 2000.
static Scene verified_run(Session& s) {
  Scene sc;
  Xform far;
  far.t = {2000, 0, 0};
  auto box = s.add_box({50, 50, 50}, far);
  REQUIRE(box.ok);
  sc.box = box.id;
  sc.body = box.extra.at("body_id").as_str();
  sc.spec = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sc.spec;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sc.spec;
  sc.a = s.define_port(a).id;
  sc.b = s.define_port(b).id;
  auto rec = s.recommend_run(sc.a, sc.b, sc.spec, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  sc.run = rec.id;
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::verified);
  return sc;
}

static Xform at(double x, double y, double z) {
  Xform xf;
  xf.t = {x, y, z};
  return xf;
}

TEST_CASE("ST AddBox onto a verified run stales it and Reverify fails it", "[st]") {
  auto s = fresh();
  auto sc = verified_run(s);
  REQUIRE(s.add_box({80, 80, 80}, at(200, 0, 0)).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
  auto rv = s.reverify(sc.run);
  INFO(rv.code << " " << rv.error);
  REQUIRE_FALSE(rv.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::failed);
  CHECK(rv.code == "C-CLASH");
}

TEST_CASE("ST AddCyl stales a verified run and Reverify signs it again", "[st]") {
  auto s = fresh();
  auto sc = verified_run(s);
  REQUIRE(s.add_cyl(40, 80, at(0, 1000, 0)).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
  auto rv = s.reverify(sc.run);
  INFO(rv.code << " " << rv.error);
  REQUIRE(rv.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::verified);
}

TEST_CASE("ST PlaceInstance of an existing body onto a verified run stales it", "[st]") {
  auto s = fresh();
  auto sc = verified_run(s);
  REQUIRE(s.place_instance(sc.body, at(200, 0, 0)).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
  auto rv = s.reverify(sc.run);
  INFO(rv.code << " " << rv.error);
  REQUIRE_FALSE(rv.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::failed);
}

TEST_CASE("ST ImportStep stales a verified run", "[st]") {
  if (!require_occt("ST ImportStep stales a verified run")) return;
  auto s = fresh();
  auto sc = verified_run(s);
  auto dir = std::filesystem::temp_directory_path();
  auto step = (dir / "obrussa_st_box.step").string();
  std::string err;
  REQUIRE(write_box_step(step, {30, 30, 30}, &err));
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  j.o["autosave"] = Json::str((dir / "obrussa_st_autosave.obrussa").string());
  auto o = s.apply("ImportStep", j);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
}

TEST_CASE("ST SetCorridor new and changed stales a verified run", "[st]") {
  auto s = fresh();
  auto sc = verified_run(s);
  REQUIRE(s.set_corridor(sc.box, true, 0.4).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
  REQUIRE(s.reverify(sc.run).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::verified);
  REQUIRE(s.set_corridor(sc.box, false, 0.4).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
  auto rv = s.reverify(sc.run);
  INFO(rv.code << " " << rv.error);
  REQUIRE(rv.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::verified);
}

TEST_CASE("ST Reverify a verified run that still passes keeps it with no undo step", "[st]") {
  auto s = fresh();
  auto sc = verified_run(s);
  const size_t n = s.undo_stack.size();
  auto rv = s.reverify(sc.run);
  INFO(rv.code << " " << rv.error);
  REQUIRE(rv.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::verified);
  REQUIRE(s.undo_stack.size() == n);
}

TEST_CASE("ST Reverify a verified run that now fails marks it failed and Undo never restores verified", "[st]") {
  auto s = fresh();
  auto sc = verified_run(s);
  REQUIRE(s.add_box({80, 80, 80}, at(200, 0, 0)).ok);
  // A document saved before this round could carry this: a box on the run and the run still verified.
  s.doc.runs.at(sc.run).status = RunStatus::verified;
  const size_t n = s.undo_stack.size();
  auto rv = s.reverify(sc.run);
  INFO(rv.code << " " << rv.error);
  REQUIRE_FALSE(rv.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::failed);
  REQUIRE(s.undo_stack.size() == n + 1);
  REQUIRE(s.undo().ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
}

TEST_CASE("ST Reverify a failed run keeps it failed while blocked and signs it once the obstacle is gone", "[st]") {
  auto s = fresh();
  auto sc = verified_run(s);
  REQUIRE(s.move_instance(sc.box, at(200, 0, 0)).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
  REQUIRE_FALSE(s.reverify(sc.run).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::failed);
  const size_t n = s.undo_stack.size();
  auto again = s.reverify(sc.run);
  INFO(again.code << " " << again.error);
  REQUIRE_FALSE(again.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::failed);
  REQUIRE(s.undo_stack.size() == n);
  CHECK(again.code == "C-CLASH");
  REQUIRE(s.delete_entity(sc.box).ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::failed);
  auto rv = s.reverify(sc.run);
  INFO(rv.code << " " << rv.error);
  REQUIRE(rv.ok);
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::verified);
}

TEST_CASE("ST Reverify still refuses a draft", "[st]") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, spec.id, {{0, 0, 0}, {400, 0, 0}});
  REQUIRE(sk.ok);
  REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::draft);
  auto rv = s.reverify(sk.id);
  REQUIRE_FALSE(rv.ok);
  REQUIRE(rv.code == "NOT_STALE");
  REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::draft);
}
