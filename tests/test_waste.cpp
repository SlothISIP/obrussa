#include "catch_amalgamated.hpp"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include "obrussa/verifier.h"
#include <cmath>
#include <cstdlib>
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

static Spec pipe_spec(SystemKind sys, double od) {
  Spec s;
  s.od_mm = od;
  s.r_min_mm = 40;
  s.sys = sys;
  s.solver = SolverKind::pipe;
  s.slope_min = sys == SystemKind::water_waste ? 0.02 : 0;
  return s;
}

// A run with one straight segment and no BRep sweep: verify_run_pair takes its capsule path.
static Run raw_run(Session& s, const std::string& id, const std::string& spec, SystemKind sys, Vec3 a, Vec3 b) {
  Run run;
  run.id = id;
  run.spec_id = spec;
  run.sys = sys;
  run.solver = SolverKind::pipe;
  run.rule_pack_id = s.pack.id;
  s.doc.runs[id] = run;
  Segment seg;
  seg.id = id + "-seg0";
  seg.run_id = id;
  seg.i = 0;
  seg.kind = SegmentKind::line;
  seg.a = a;
  seg.b = b;
  s.doc.segments[seg.id] = seg;
  return run;
}

// What C-SEG says about a pair, read from both runs' sides.
struct SegVerdict {
  bool seen = false;
  bool pass = true;
  double meas = 0;
  double limit = 0;
};

static SegVerdict seg_of(const VerifyResult& vr) {
  SegVerdict v;
  for (auto& c : vr.checks) {
    if (c.id != "C-SEG") continue;
    v.seen = true;
    v.pass = v.pass && c.pass;
    v.meas = c.meas;
    v.limit = c.limit;
  }
  return v;
}

// Potable run along x at y = 0, z = 0 (od 20); waste run along x at y = dy (od 25) from z = wz to wz - 10.
// The distance test of C-SEG passes everywhere below (the 3D gap is at least 67 mm), so only the z rule can fail.
static void pair_verdicts(Session& s, const RulePack& pack, double dy, double wz, bool* waste_side_pass,
                          bool* potable_side_pass, double* plan_or_3d_gap = nullptr) {
  const std::string pid = s.add_spec(pipe_spec(SystemKind::water_potable, 20)).id;
  const std::string wid = s.add_spec(pipe_spec(SystemKind::water_waste, 25)).id;
  Run p = raw_run(s, "run-p", pid, SystemKind::water_potable, {0, 0, 0}, {400, 0, 0});
  Run w = raw_run(s, "run-w", wid, SystemKind::water_waste, {0, dy, wz}, {400, dy, wz - 10});
  const SegVerdict a = seg_of(verify_run_pair(s.doc, pack, w, p));
  const SegVerdict b = seg_of(verify_run_pair(s.doc, pack, p, w));
  REQUIRE(a.seen);
  REQUIRE(b.seen);
  *waste_side_pass = a.pass;
  *potable_side_pass = b.pass;
  if (plan_or_3d_gap) *plan_or_3d_gap = a.meas;
}

TEST_CASE("V-S waste over potable fails only within the plan-view reach", "[vs]") {
  struct Row {
    double dy, wz;
    bool pass;
    const char* why;
  };
  // Reach = the pack's waste-potable clearance, 50 mm. Plan gap = dy - 12.5 - 10 = dy - 22.5.
  const Row rows[] = {
      {0, 100, false, "directly above: plan gap 0"},
      {72.5, 100, false, "plan gap 50.0, at the reach"},
      {72.53, 100, false, "plan gap 50.03, inside reach + eps (0.05)"},
      {72.6, 100, true, "plan gap 50.1, beyond reach + eps"},
      {300, 100, true, "plan gap 277.5, a pipe on the next bay"},
      {-300, 100, true, "the other side"},
      {0, -100, true, "waste below potable, plan gap 0 (never a fault)"},
      {72.53, -100, true, "waste below potable, inside reach"},
  };
  for (const Row& r : rows) {
    auto s = fresh();
    bool wp = false, pp = false;
    double gap = 0;
    pair_verdicts(s, s.pack, r.dy, r.wz, &wp, &pp, &gap);
    INFO("dy " << r.dy << " wz " << r.wz << ": " << r.why << " (3D gap " << gap << ")");
    REQUIRE(gap + 1e-9 >= 50);  // the distance part passes, so the z rule alone decides
    REQUIRE(wp == r.pass);
    REQUIRE(pp == r.pass);  // the same verdict from either run's side
  }
}

TEST_CASE("V-S the reach is the pack's clearance, not a constant", "[vs]") {
  // Waste 400 mm above the potable run (3D gap over 300 mm at every offset used), so the distance passes
  // in both packs and the reach decides.
  auto s = fresh();
  RulePack wide = s.pack;
  wide.seg["water_waste"]["water_potable"] = 300;
  wide.seg["water_potable"]["water_waste"] = 300;
  struct Row {
    const RulePack* pack;
    double dy;
    bool pass;
  };
  const Row rows[] = {
      {&s.pack, 200, true},  // reach 50: plan gap 177.5 is outside
      {&wide, 200, false},   // reach 300: inside
      {&wide, 300, false},   // plan gap 277.5: inside
      {&wide, 400, true},    // plan gap 377.5: outside
  };
  for (const Row& r : rows) {
    auto s2 = fresh();
    bool wp = false, pp = false;
    double gap = 0;
    pair_verdicts(s2, *r.pack, r.dy, 400, &wp, &pp, &gap);
    INFO("reach " << r.pack->clearance(SystemKind::water_waste, SystemKind::water_potable) << " dy " << r.dy
                  << " 3D gap " << gap);
    REQUIRE(gap + 1e-9 >= 300);
    REQUIRE(wp == r.pass);
    REQUIRE(pp == r.pass);
  }
}

TEST_CASE("V-S the BRep path reads the plan-view reach too", "[vs]") {
  if (!require_occt("V-S BRep path")) return;
  struct Row {
    double dy;
    bool pass;
  };
  const Row rows[] = {{0, false}, {300, true}};
  for (const Row& r : rows) {
    auto s = fresh();
    const std::string pid = s.add_spec(pipe_spec(SystemKind::water_potable, 20)).id;
    const std::string wid = s.add_spec(pipe_spec(SystemKind::water_waste, 25)).id;
    auto mk = [&](const std::string& spec, SystemKind sys, Vec3 a, Vec3 b, const std::vector<Vec3>& pts) {
      Port pa, pb;
      pa.p_local = a;
      pa.axis_local = {1, 0, 0};
      pa.sys = sys;
      pa.spec_id = spec;
      pb.p_local = b;
      pb.axis_local = {-1, 0, 0};
      pb.sys = sys;
      pb.spec_id = spec;
      return s.sketch_run(s.define_port(pa).id, s.define_port(pb).id, spec, pts);
    };
    auto psk = mk(pid, SystemKind::water_potable, {0, 0, 0}, {400, 0, 0}, {{0, 0, 0}, {400, 0, 0}});
    REQUIRE(psk.ok);
    REQUIRE(s.commit_run(psk.id).ok);
    auto wsk = mk(wid, SystemKind::water_waste, {0, r.dy, 100}, {400, r.dy, 90}, {{0, r.dy, 100}, {400, r.dy, 90}});
    REQUIRE(wsk.ok);
    REQUIRE(!s.doc.brep.at(psk.id).empty());
    REQUIRE(!s.doc.brep.at(wsk.id).empty());
    const Run& p = s.doc.runs.at(psk.id);
    const Run& w = s.doc.runs.at(wsk.id);
    const SegVerdict a = seg_of(verify_run_pair(s.doc, s.pack, w, p));
    const SegVerdict b = seg_of(verify_run_pair(s.doc, s.pack, p, w));
    INFO("dy " << r.dy << " gap " << a.meas);
    REQUIRE(a.seen);
    REQUIRE(b.seen);
    REQUIRE(a.meas + 1e-6 >= 50);
    REQUIRE(a.pass == r.pass);
    REQUIRE(b.pass == r.pass);
    if (r.dy == 0) REQUIRE(a.limit == Catch::Approx(50).margin(1e-6));
  }
}
