#include "catch_amalgamated.hpp"
#include "obrussa/json.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/rule_pack.h"
#include "obrussa/session.h"
#include "obrussa/verifier.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>

using namespace obrussa;

static std::string pack_file(const char* id) { return std::string(OBRUSSA_PACKS_DIR) + "/" + id + ".json"; }

static RulePack load(const char* id) {
  std::string err;
  RulePack p = RulePack::load_file(pack_file(id), &err);
  REQUIRE(err.empty());
  REQUIRE(!p.id.empty());
  return p;
}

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

// V-P: the nine values that carry a clause tag. Everything else in marine.dnv.v1 is marine.v1's number.
static const char* kCited[] = {
    "clip_span_mm.cable",
    "bend_k.unshielded",
    "bend_k.hv",
    "segregation_mm.hv.lv_power",
    "segregation_mm.hv.lv_signal",
    "segregation_mm.lv_power.hv",
    "segregation_mm.lv_signal.hv",
    "segregation_mm.lv_power.lv_signal",
    "segregation_mm.lv_signal.lv_power",
};

TEST_CASE("V-P marine.dnv.v1 differs from marine.v1 in the tagged values and nowhere else", "[pack]") {
  const RulePack m = load("marine.v1");
  const RulePack d = load("marine.dnv.v1");
  REQUIRE(d.id == "marine.dnv.v1");
  REQUIRE(m.id == "marine.v1");
  REQUIRE(d.hash != m.hash);
  REQUIRE(!d.hash.empty());

  REQUIRE(d.eps_mm == m.eps_mm);
  REQUIRE(d.safety_margin_mm == m.safety_margin_mm);
  REQUIRE(d.tess_deflection_max_mm == m.tess_deflection_max_mm);
  REQUIRE(d.pipe_ortho_deg == m.pipe_ortho_deg);
  REQUIRE(d.solver_timeout_s == m.solver_timeout_s);
  REQUIRE(d.candidate_n == m.candidate_n);
  REQUIRE(d.cell_mm_min == m.cell_mm_min);
  REQUIRE(d.cell_mm_max == m.cell_mm_max);
  REQUIRE(d.cable_bend_extra == m.cable_bend_extra);
  REQUIRE(d.pipe_elbow_extra == m.pipe_elbow_extra);
  REQUIRE(d.wall_milli == m.wall_milli);
  REQUIRE(d.wall_band_cells == m.wall_band_cells);
  REQUIRE(d.tray_fill_max == m.tray_fill_max);
  REQUIRE(d.clip_span_cable_mm == m.clip_span_cable_mm);  // 400 in both; only the tag changed
  REQUIRE(d.clip_span_pipe_mm == m.clip_span_pipe_mm);
  REQUIRE(d.clip_end_mm == m.clip_end_mm);
  REQUIRE(d.redundancy_sep_mm == m.redundancy_sep_mm);
  REQUIRE(d.queue_order == m.queue_order);

  std::set<std::string> bend;
  REQUIRE(d.bend_k.size() == m.bend_k.size());
  for (auto& kv : m.bend_k) {
    REQUIRE(d.bend_k.count(kv.first) == 1);
    if (d.bend_k.at(kv.first) != kv.second) bend.insert(kv.first);
  }
  REQUIRE(bend == std::set<std::string>{"unshielded", "hv"});

  std::set<std::string> seg;
  REQUIRE(d.seg.size() == m.seg.size());
  for (auto& row : m.seg) {
    REQUIRE(d.seg.count(row.first) == 1);
    REQUIRE(d.seg.at(row.first).size() == row.second.size());
    for (auto& col : row.second) {
      REQUIRE(d.seg.at(row.first).count(col.first) == 1);
      if (d.seg.at(row.first).at(col.first) != col.second) seg.insert(row.first + "." + col.first);
    }
  }
  REQUIRE(seg == std::set<std::string>{"hv.lv_power", "hv.lv_signal", "lv_power.hv", "lv_signal.hv",
                                       "lv_power.lv_signal", "lv_signal.lv_power"});
}

TEST_CASE("V-P the cited values and their tags", "[pack]") {
  const RulePack d = load("marine.dnv.v1");
  REQUIRE(d.clearance(SystemKind::hv, SystemKind::lv_power) == 300);
  REQUIRE(d.clearance(SystemKind::lv_power, SystemKind::hv) == 300);
  REQUIRE(d.clearance(SystemKind::hv, SystemKind::lv_signal) == 300);
  REQUIRE(d.clearance(SystemKind::lv_signal, SystemKind::hv) == 300);
  REQUIRE(d.clearance(SystemKind::lv_power, SystemKind::lv_signal) == 50);
  REQUIRE(d.clearance(SystemKind::lv_signal, SystemKind::lv_power) == 50);
  REQUIRE(d.clip_span_cable_mm == 400);
  REQUIRE(d.bend_k.at("unshielded") == 4);
  REQUIRE(d.bend_k.at("hv") == 12);

  std::ifstream in(pack_file("marine.dnv.v1"), std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string perr;
  const Json j = parse_json(ss.str(), &perr);
  REQUIRE(perr.empty());
  const Json& src = j.at("sources");
  REQUIRE(src.kind == Json::OBJ);

  // The tags that name an A-grade clause are exactly the nine keys, and each says which standard it is.
  std::set<std::string> graded;
  for (auto& kv : src.o)
    if (kv.second.as_str().find("grade A") != std::string::npos) graded.insert(kv.first);
  std::set<std::string> want(std::begin(kCited), std::end(kCited));
  REQUIRE(graded == want);
  for (const char* k : kCited) {
    const std::string tag = src.at(k).as_str();
    const bool names_standard = tag.find("DNV Rules for Classification of Ships 2007-01") != std::string::npos ||
                                tag.find("IEC 60092-352:2005") != std::string::npos;
    INFO(k << ": " << tag);
    REQUIRE(names_standard);
  }
  // A tag never claims a clause for a value the kernel does not read.
  REQUIRE(src.at("bend_k.unshielded").as_str().find("The kernel does not read it") != std::string::npos);
  REQUIRE(src.at("bend_k.hv").as_str().find("The kernel does not read it") != std::string::npos);
  REQUIRE(j.at("note").as_str().find("The kernel does not read bend_k") != std::string::npos);
}

// One HV run and one power run (or a power run and a signal run) side by side, routed under one pack and
// checked under the other. The run is the same bytes; only the number the verifier compares it to changes.
static Spec cable_spec(SystemKind sys, double od, double k) {
  Spec s;
  s.od_mm = od;
  s.r_min_mm = k * od + od / 2.0;
  s.sys = sys;
  s.solver = SolverKind::cable;
  return s;
}

static void prefer_box(Session& s, Vec3 size, Vec3 t) {
  Xform xf;
  xf.t = t;
  auto o = s.add_box(size, xf);
  REQUIRE(o.ok);
  REQUIRE(s.set_corridor(o.id, true, 0.4).ok);
}

static std::string route(Session& s, const Spec& sp, double y) {
  const std::string sid = s.add_spec(sp).id;
  Port a, b;
  a.p_local = {0, y, 0};
  a.axis_local = {1, 0, 0};
  a.sys = sp.sys;
  a.spec_id = sid;
  b.p_local = {800, y, 0};
  b.axis_local = {-1, 0, 0};
  b.sys = sp.sys;
  b.spec_id = sid;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, sid, 0);
  REQUIRE(rec.ok);
  return rec.id;
}

// The smallest C-SEG gap in the result, and whether every C-SEG check passed.
struct SegRead {
  bool seen = false;
  bool all_pass = true;
  double min_gap = 1e9;
  double limit = 0;
};

static SegRead read_seg(const VerifyResult& vr) {
  SegRead r;
  for (auto& c : vr.checks) {
    if (c.id != "C-SEG") continue;
    r.seen = true;
    r.all_pass = r.all_pass && c.pass;
    if (c.meas < r.min_gap) {
      r.min_gap = c.meas;
      r.limit = c.limit;
    }
  }
  return r;
}

TEST_CASE("V-P the new pack decides a real verdict: HV beside power, power beside signal", "[pack]") {
  if (!require_occt("V-P pack verdict")) return;
  const RulePack marine = load("marine.v1");
  const RulePack dnv = load("marine.dnv.v1");

  {  // routed under marine.v1 (HV to power 150 mm), 250 mm apart centre to centre
    Session s;
    std::string err;
    REQUIRE(s.load_pack_file(pack_file("marine.v1"), &err));
    s.new_document();
    prefer_box(s, {900, 40, 40}, {400, 0, 0});
    prefer_box(s, {900, 40, 40}, {400, 250, 0});
    route(s, cable_spec(SystemKind::hv, 10, 8), 0);
    const std::string pw = route(s, cable_spec(SystemKind::lv_power, 20, 5), 250);
    const auto under_m = read_seg(verify_run(s.doc, marine, s.doc.runs.at(pw)));
    const auto under_d = read_seg(verify_run(s.doc, dnv, s.doc.runs.at(pw)));
    INFO("gap " << under_m.min_gap << " limit marine " << under_m.limit << " dnv " << under_d.limit);
    REQUIRE(under_m.seen);
    REQUIRE(under_d.seen);
    REQUIRE(under_m.all_pass);
    REQUIRE(under_d.min_gap == under_m.min_gap);  // same geometry
    REQUIRE(std::abs(under_m.min_gap - 235) < 1e-6);  // 250 - 10/2 - 20/2
    REQUIRE(under_m.min_gap > 150 - marine.eps_mm);
    REQUIRE(under_m.min_gap < 300 - dnv.eps_mm);  // the gap sits between the two clearances
    REQUIRE_FALSE(under_d.all_pass);
    REQUIRE(under_d.limit == 300);
  }
  {  // routed under marine.dnv.v1 (power to signal 50 mm), 120 mm apart centre to centre
    Session s;
    std::string err;
    REQUIRE(s.load_pack_file(pack_file("marine.dnv.v1"), &err));
    s.new_document();
    prefer_box(s, {900, 40, 40}, {400, 0, 0});
    prefer_box(s, {900, 40, 40}, {400, 120, 0});
    route(s, cable_spec(SystemKind::lv_power, 20, 5), 0);
    const std::string sg = route(s, cable_spec(SystemKind::lv_signal, 6, 5), 120);
    const auto under_d = read_seg(verify_run(s.doc, dnv, s.doc.runs.at(sg)));
    const auto under_m = read_seg(verify_run(s.doc, marine, s.doc.runs.at(sg)));
    INFO("gap " << under_d.min_gap << " limit dnv " << under_d.limit << " marine " << under_m.limit);
    REQUIRE(under_d.seen);
    REQUIRE(under_m.seen);
    REQUIRE(under_d.all_pass);
    REQUIRE(under_m.min_gap == under_d.min_gap);
    REQUIRE(std::abs(under_d.min_gap - 107) < 1e-6);  // 120 - 20/2 - 6/2
    REQUIRE(under_d.min_gap > 50 - dnv.eps_mm);
    REQUIRE(under_d.min_gap < 500 - marine.eps_mm);
    REQUIRE_FALSE(under_m.all_pass);
    REQUIRE(under_m.limit == 500);
  }
}
