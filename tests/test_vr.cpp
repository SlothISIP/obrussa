// Round VR (docs/orders/vr-report-order.md): VerifyReport, the checks dock's source, checks C-CLASH against every
// instance in id order. verify_run's instance loop stops at the first instance a run clashes with and walks
// Document::instances (an unordered_map keyed by ULIDs) in hash order, so after a clash the dock counted only the
// parts that happened to come first: the same move read 31, 103 and 92 passed checks in three takes (Round IM
// §10.4), and a second clashing part went unnamed. Committing, re-verifying and the solvers keep the early stop.
#include "catch_amalgamated.hpp"
#include "obrussa/json.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include "obrussa/verifier.h"
#include <algorithm>
#include <cstdlib>
#include <set>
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

// A verified run along x at y 200, z 10, from x -20 to 120 through x 50: two straight segments.
static std::string verified_two_segments(Session& s) {
  const Vec3 p{-20, 200, 10}, m{50, 200, 10}, q{120, 200, 10};
  auto spec = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = p;
  a.axis_local = {1, 0, 0};
  a.spec_id = spec;
  b.p_local = q;
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  auto sk = s.sketch_run(pa, pb, spec, {p, m, q});
  REQUIRE(sk.ok);
  auto c = s.commit_run(sk.id);
  INFO(c.code << " " << c.error);
  REQUIRE(c.ok);
  REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::verified);
  REQUIRE(run_segments(s.doc, sk.id).size() == 2);
  return sk.id;
}

struct Scene {
  std::string run;
  std::vector<std::string> clear, clash;  // instance ids
};

// Gives the boxes fixed ids, in the order given, and puts them back into the map from the largest id down, so the
// map's own order is not the ids' order and does not change from one run of the test to the next (ULIDs would).
static std::vector<std::string> rekey_backwards(Session& s, const std::vector<std::string>& insts) {
  std::vector<std::string> ids;
  std::vector<Instance> v;
  for (size_t i = 0; i < insts.size(); ++i) {
    ids.push_back("01KVR00000000000000000000" + std::string(1, char('1' + i)));
    v.push_back(s.doc.instances.at(insts[i]));
    s.doc.instances.erase(insts[i]);
  }
  for (size_t k = insts.size(); k-- > 0;) {
    v[k].id = ids[k];
    s.doc.instances[ids[k]] = v[k];
  }
  return ids;
}

// Two boxes across the run's second segment only (x 80..90 and 105..115), so the first segment passes against both
// and the second fails, and three boxes well clear of the run. The clashing pair takes the two smallest ids.
static Scene clash_scene(Session& s) {
  Scene sc;
  sc.run = verified_two_segments(s);
  std::vector<std::string> made;
  for (double x : {85.0, 110.0}) {
    auto o = s.add_box({10, 40, 40}, at(x, 200, 10), "clash");
    REQUIRE(o.ok);
    made.push_back(o.id);
  }
  for (int i = 0; i < 3; ++i) {
    auto o = s.add_box({20, 20, 20}, at(0, 600 + 100 * i, 10), "clear" + std::to_string(i));
    REQUIRE(o.ok);
    made.push_back(o.id);
  }
  REQUIRE(s.doc.runs.at(sc.run).status == RunStatus::stale);
  auto ids = rekey_backwards(s, made);
  sc.clash = {ids[0], ids[1]};
  sc.clear = {ids[2], ids[3], ids[4]};
  return sc;
}

struct Report {
  bool ok = true;
  std::vector<std::string> clash_fail, clash_pass;  // C-CLASH details in report order
  int n_fail = 0, n_pass = 0;
};

static Report report(Session& s, const std::string& run) {
  Json j = Json::obj();
  j.o["run_id"] = Json::str(run);
  auto o = s.apply("VerifyReport", j);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  Report r;
  r.ok = o.extra.at("ok").as_bool();
  for (const auto& c : o.extra.at("checks").a) {
    const bool pass = c.at("pass").as_bool();
    (pass ? r.n_pass : r.n_fail)++;
    if (c.at("id").as_str() != "C-CLASH") continue;
    (pass ? r.clash_pass : r.clash_fail).push_back(c.at("detail").as_str());
  }
  return r;
}

static std::vector<std::string> sorted(std::vector<std::string> v) {
  std::sort(v.begin(), v.end());
  return v;
}

TEST_CASE("VR VerifyReport names every part a run clashes with and counts every part it passes", "[vr]") {
  if (!require_occt("VR VerifyReport names every part")) return;
  auto s = fresh();
  auto sc = clash_scene(s);
  REQUIRE(s.doc.brep.count(sc.run));  // the run's sweep: C-CLASH takes the BRep path, one check per part
  auto r = report(s, sc.run);
  CHECK_FALSE(r.ok);
  CHECK(r.n_fail == 2);
  CHECK(sorted(r.clash_fail) == sorted(sc.clash));
  CHECK(sorted(r.clash_pass) == sorted(sc.clear));
  // The report reads the document; it does not commit.
  CHECK(s.doc.runs.at(sc.run).status == RunStatus::stale);
  // A part whose shape cannot be read fails under its own id, and the parts after it are still checked.
  for (auto& id : sc.clash) s.doc.brep[s.doc.instances.at(id).body_id] = "not a brep";
  r = report(s, sc.run);
  CHECK_FALSE(r.ok);
  CHECK(r.n_fail == 2);
  CHECK(sorted(r.clash_fail) == sorted(sc.clash));
  CHECK(sorted(r.clash_pass) == sorted(sc.clear));
}

TEST_CASE("VR without the run's sweep or the parts' BRep every part is still checked on every segment", "[vr]") {
  if (!require_occt("VR without the sweep")) return;
  auto s = fresh();
  auto sc = clash_scene(s);
  // Capsule path: no sweep for the run, each clashing box checked once per segment (first passes, second fails).
  s.doc.brep.erase(sc.run);
  auto r = report(s, sc.run);
  CHECK_FALSE(r.ok);
  CHECK(sorted(r.clash_fail) == sorted(sc.clash));
  CHECK(r.clash_pass.size() == 3 + 2);
  // Box path: no BRep for the parts either.
  for (auto& id : sc.clear) s.doc.brep.erase(s.doc.instances.at(id).body_id);
  for (auto& id : sc.clash) s.doc.brep.erase(s.doc.instances.at(id).body_id);
  r = report(s, sc.run);
  CHECK_FALSE(r.ok);
  CHECK(sorted(r.clash_fail) == sorted(sc.clash));
  CHECK(r.clash_pass.size() == 3 + 2);
}

TEST_CASE("VR VerifyReport checks the parts in id order whatever the map's order", "[vr]") {
  if (!require_occt("VR VerifyReport checks the parts in id order")) return;
  auto s = fresh();
  auto run = verified_two_segments(s);
  std::vector<std::string> boxes;
  for (int i = 0; i < 6; ++i) {
    auto o = s.add_box({20, 20, 20}, at(100 * i, 600, 10), "clear" + std::to_string(i));
    REQUIRE(o.ok);
    boxes.push_back(o.id);
  }
  auto ids = rekey_backwards(s, boxes);
  std::vector<std::string> walked;
  for (auto& kv : s.doc.instances) walked.push_back(kv.first);
  REQUIRE(walked != ids);  // the map does not hand them out in id order
  auto r = report(s, run);
  CHECK(r.ok);
  CHECK(r.clash_fail.empty());
  CHECK(r.clash_pass == ids);
  // With the clashing pair: failures in id order, then every clear part, nothing skipped.
  auto s2 = fresh();
  auto sc = clash_scene(s2);
  auto r2 = report(s2, sc.run);
  CHECK_FALSE(r2.ok);
  CHECK(r2.clash_fail == sc.clash);
  CHECK(r2.clash_pass == sc.clear);
}

TEST_CASE("VR committing and re-verifying keep the early stop and VerifyReport keeps their verdict", "[vr]") {
  if (!require_occt("VR committing and re-verifying keep the early stop")) return;
  auto s = fresh();
  auto sc = clash_scene(s);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sc.run));
  CHECK_FALSE(vr.ok);
  int fails = 0;
  for (auto& c : vr.checks)
    if (!c.pass) {
      ++fails;
      CHECK(c.id == "C-CLASH");
      CHECK(std::find(sc.clash.begin(), sc.clash.end(), c.detail) != sc.clash.end());
    }
  CHECK(fails == 1);  // the first clashing part ends the instance loop
  auto r = report(s, sc.run);
  CHECK(r.ok == vr.ok);
  auto rv = s.reverify(sc.run);
  INFO(rv.code << " " << rv.error);
  REQUIRE_FALSE(rv.ok);
  CHECK(rv.code == "C-CLASH");
  CHECK(s.doc.runs.at(sc.run).status == RunStatus::failed);
  // A clean run reads the same both ways: every part passes, the same checks, the same count.
  auto s2 = fresh();
  auto run2 = verified_two_segments(s2);
  for (int i = 0; i < 4; ++i) REQUIRE(s2.add_box({20, 20, 20}, at(100 * i, 600, 10), "c").ok);
  auto v2 = verify_run(s2.doc, s2.pack, s2.doc.runs.at(run2));
  auto r2 = report(s2, run2);
  CHECK(v2.ok);
  CHECK(r2.ok);
  CHECK(r2.n_fail == 0);
  CHECK(r2.n_pass == static_cast<int>(v2.checks.size()));
}
