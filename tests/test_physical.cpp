#include "catch_amalgamated.hpp"
#include "obrussa/geom.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/store.h"
#include "obrussa/verifier.h"
#include "sqlite3.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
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

static VerifyResult vphys(const Document& d, const RulePack& pack, const Run& run) {
  return verify_run(d, pack, run);
}

static Spec cable6() {
  Spec s;
  s.od_mm = 6;
  s.r_min_mm = 33;
  s.sys = SystemKind::lv_signal;
  s.solver = SolverKind::cable;
  return s;
}

static std::string add_port(Session& s, const std::string& spec, Vec3 p, Vec3 axis, SystemKind sys) {
  Port port;
  port.p_local = p;
  port.axis_local = axis;
  port.spec_id = spec;
  port.sys = sys;
  auto o = s.define_port(port);
  REQUIRE(o.ok);
  return o.id;
}

static Run put_run(Session& s, const std::string& spec, const std::string& a, const std::string& b,
                   std::vector<Segment> segs, SolverKind sk) {
  Run run;
  run.id = "run-v";
  run.spec_id = spec;
  run.sys = s.doc.specs.at(spec).sys;
  run.a_port = a;
  run.b_port = b;
  run.solver = sk;
  run.rule_pack_id = s.pack.id;
  s.doc.runs[run.id] = run;
  for (int i = 0; i < static_cast<int>(segs.size()); ++i) {
    segs[static_cast<size_t>(i)].id = "seg" + std::to_string(i);
    segs[static_cast<size_t>(i)].run_id = run.id;
    segs[static_cast<size_t>(i)].i = i;
    s.doc.segments[segs[static_cast<size_t>(i)].id] = segs[static_cast<size_t>(i)];
  }
  return s.doc.runs.at(run.id);
}

static int n_fail(const VerifyResult& vr, const char* id = nullptr) {
  int n = 0;
  for (auto& c : vr.checks)
    if (!c.pass && (id == nullptr || c.id == id)) ++n;
  return n;
}

static const Check* first_fail(const VerifyResult& vr) {
  for (auto& c : vr.checks)
    if (!c.pass) return &c;
  return nullptr;
}

TEST_CASE("V kink", "[v]") {
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {100, 100, 0}, {0, -1, 0}, sp.sys);
  Segment s0, s1;
  s0.kind = SegmentKind::line;
  s0.a = {0, 0, 0};
  s0.b = {100, 0, 0};
  s1.kind = SegmentKind::line;
  s1.a = {100, 0, 0};
  s1.b = {100, 100, 0};
  auto run = put_run(s, sid, a, b, {s0, s1}, SolverKind::cable);
  auto vr = vphys(s.doc, s.pack, run);
  REQUIRE(n_fail(vr) == 1);
  auto* c = first_fail(vr);
  REQUIRE(c->id == "C-BEND");
  REQUIRE(c->meas == 0);
  REQUIRE(c->limit == sp.r_min_mm);
}

TEST_CASE("V tilt", "[v]") {
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  Vec3 baxis = Vec3{-200, -20, 0}.normalized();
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {200, 20, 0}, baxis, sp.sys);
  Segment seg;
  seg.kind = SegmentKind::line;
  seg.a = {0, 0, 0};
  seg.b = {200, 20, 0};
  auto run = put_run(s, sid, a, b, {seg}, SolverKind::cable);
  auto vr = vphys(s.doc, s.pack, run);
  REQUIRE(n_fail(vr) == 1);
  auto* c = first_fail(vr);
  REQUIRE(c->id == "C-STRAIGHT");
  REQUIRE(c->detail == "port A");
  REQUIRE(c->meas == 0);
}

TEST_CASE("V arc exit", "[v]") {
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  Segment arc, ln;
  arc.kind = SegmentKind::arc;
  arc.a = {0, 0, 0};
  arc.b = {50, 50, 0};
  arc.arc_center = {0, 50, 0};
  arc.radius = 50;
  ln.kind = SegmentKind::line;
  ln.a = {50, 50, 0};
  ln.b = {50, 150, 0};
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, ln.b, {0, -1, 0}, sp.sys);
  auto run = put_run(s, sid, a, b, {arc, ln}, SolverKind::cable);
  auto vr = vphys(s.doc, s.pack, run);
  REQUIRE(n_fail(vr) == 1);
  auto* c = first_fail(vr);
  REQUIRE(c->id == "C-STRAIGHT");
  REQUIRE(c->detail == "port A");
}

TEST_CASE("V pipe elbow exit passes", "[v]") {
  auto s = fresh();
  Spec sp;
  sp.od_mm = 32;
  sp.r_min_mm = 48;
  sp.sys = SystemKind::fuel;
  sp.solver = SolverKind::pipe;
  auto sid = s.add_spec(sp).id;
  Segment ln, el;
  ln.kind = SegmentKind::line;
  ln.a = {0, 0, 0};
  ln.b = {300, 0, 0};
  el.kind = SegmentKind::elbow;
  el.a = {300, 0, 0};
  el.b = {300, 300, 0};
  el.elbow_deg = 90;
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {300, 300, 0}, {0, -1, 0}, sp.sys);
  auto run = put_run(s, sid, a, b, {ln, el}, SolverKind::pipe);
  auto old = verify_run(s.doc, s.pack, run);
  auto vr = vphys(s.doc, s.pack, run);
  REQUIRE(n_fail(old, "C-STRAIGHT") == 0);
  REQUIRE(n_fail(vr, "C-STRAIGHT") == 0);
  int n_old = 0, n_new = 0;
  for (auto& c : old.checks)
    if (c.id == "C-STRAIGHT") {
      ++n_old;
      REQUIRE(c.pass);
    }
  for (auto& c : vr.checks)
    if (c.id == "C-STRAIGHT") {
      ++n_new;
      REQUIRE(c.pass);
    }
  REQUIRE(n_old == 2);
  REQUIRE(n_new == 2);
}

TEST_CASE("V fitted corner is not a kink", "[v]") {
  std::vector<Vec3> pts{{0, 0, 0}, {400, 0, 0}, {400, 400, 0}};
  std::vector<Segment> segs;
  REQUIRE(fit_line_arc(pts, 33, &segs));
  REQUIRE(segs.size() >= 2);
  double max_j = 0;
  for (size_t i = 0; i + 1 < segs.size(); ++i) {
    Vec3 u = seg_true_tangent(segs[i], 1);
    Vec3 v = seg_true_tangent(segs[i + 1], 0);
    double ang = std::acos(clampd(u.normalized().dot(v.normalized()), -1.0, 1.0));
    max_j = std::max(max_j, ang);
  }
  REQUIRE(max_j <= 0.0146);
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  auto run = put_run(s, sid, "", "", segs, SolverKind::cable);
  auto vr = vphys(s.doc, s.pack, run);
  REQUIRE(n_fail(vr, "C-BEND") == 0);
}

TEST_CASE("V early pass sees the arc bulge", "[v]") {
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  SolidBody body;
  body.id = "bulge-body";
  body.box_size = {20, 7, 10};
  Instance inst;
  inst.id = "bulge-inst";
  inst.body_id = body.id;
  inst.xform.t = {70, 28.5, 0};
  s.doc.bodies[body.id] = body;
  s.doc.instances[inst.id] = inst;
  Segment arc;
  arc.kind = SegmentKind::arc;
  arc.a = {0, 0, 0};
  arc.b = {100, 100, 0};
  arc.arc_center = {0, 100, 0};
  arc.radius = 100;
  Aabb box = instance_aabb(s.doc, s.doc.instances.at(inst.id));
  REQUIRE(segment_aabb_dist_exact(arc.a, arc.b, box) == Catch::Approx(19.8).margin(0.2));
  REQUIRE(segment_aabb_dist(arc.a, arc.b, box) > sp.od_mm / 2.0 + s.pack.eps_mm);
  auto run = put_run(s, sid, "", "", {arc}, SolverKind::cable);
  auto vr = vphys(s.doc, s.pack, run);
  REQUIRE(n_fail(vr, "C-CLASH") >= 1);
  REQUIRE_FALSE(vr.ok);
}

TEST_CASE("V true clip both ways", "[v]") {
  if (!require_occt("V true clip both ways")) return;
  const double R = 400;
  const double half = 60.0 * kPi / 180.0;
  Segment arc;
  arc.kind = SegmentKind::arc;
  arc.radius = R;
  arc.arc_center = {0, -R * std::cos(half), 0};
  arc.a = arc.arc_center + Vec3{-R * std::sin(half), R * std::cos(half), 0};
  arc.b = arc.arc_center + Vec3{R * std::sin(half), R * std::cos(half), 0};
  const Vec3 t0 = seg_true_tangent(arc, 0);
  const Vec3 t1 = seg_true_tangent(arc, 1);
  const double Ls = 40;
  Segment s0, s1;
  s0.kind = SegmentKind::line;
  s0.a = arc.a - t0 * Ls;
  s0.b = arc.a;
  s1.kind = SegmentKind::line;
  s1.a = arc.b;
  s1.b = arc.b + t1 * Ls;
  auto scene = [&](Vec3 size, Vec3 at, bool chord_inside) {
    auto s = fresh();
    auto sp = cable6();
    auto sid = s.add_spec(sp).id;
    auto a = add_port(s, sid, s0.a, t0, sp.sys);
    auto b = add_port(s, sid, s1.b, -t1, sp.sys);
    Xform xf;
    xf.t = at;
    auto box = s.add_box(size, xf);
    REQUIRE(box.ok);
    REQUIRE(s.set_corridor(box.id, true, 0.4).ok);
    auto run = put_run(s, sid, a, b, {s0, arc, s1}, SolverKind::cable);
    const auto segs = run_segments(s.doc, run.id);
    const double chord = clip_unsupported_mm(s.doc, s.pack, s.doc.specs.at(sid), segs);
    const double tru = clip_unsupported_true_mm(s.doc, s.pack, s.doc.specs.at(sid), segs);
    const double lim = s.pack.clip_span(SolverKind::cable) + s.pack.eps_mm;
    INFO("chord " << chord << " true " << tru << " lim " << lim);
    if (chord_inside) {
      REQUIRE(chord <= lim);
      REQUIRE(tru > lim);
      auto vr = vphys(s.doc, s.pack, run);
      REQUIRE(n_fail(vr, "C-CLIP") == 1);
      REQUIRE_FALSE(vr.ok);
    } else {
      REQUIRE(tru <= lim);
      REQUIRE(chord > lim);
      auto vr = vphys(s.doc, s.pack, run);
      if (!vr.ok)
        for (auto& c : vr.checks)
          if (!c.pass) WARN(c.id << " " << c.detail << " meas=" << c.meas);
      REQUIRE(vr.ok);
    }
  };
  scene({1000, 60, 80}, {0, 0, 0}, true);
  scene({1000, 260, 100}, {0, 170, 0}, false);
}

static std::vector<std::pair<Vec3, Vec3>> expect_pieces(const Segment& s) {
  std::vector<std::pair<Vec3, Vec3>> ch;
  auto one = [&] { ch.push_back({s.a, s.b}); };
  if (s.kind != SegmentKind::arc) {
    one();
    return ch;
  }
  Vec3 u = s.a - s.arc_center;
  Vec3 w = s.b - s.arc_center;
  const double lu = u.length(), lw = w.length();
  const double cross = u.cross(w).length();
  const bool deg = lu < 1e-9 || lw < 1e-9 || cross < 1e-12 * lu * lw ||
                   std::abs(lu - lw) > 1e-6 * std::max(1.0, lu);
  if (deg) {
    one();
    return ch;
  }
  const double rho = lu;
  const double theta = std::atan2(cross, u.dot(w));
  int n = 1;
  if (rho > 1e-12 && theta > 0 && rho * (1.0 - std::cos(theta * 0.5)) > 0.01) {
    const double half = std::acos(clampd(1.0 - 0.01 / rho, -1.0, 1.0));
    if (half > 1e-18) n = std::max(1, static_cast<int>(std::ceil(theta / (2.0 * half))));
  }
  for (int i = 0; i < n; ++i)
    ch.push_back({seg_true_point(s, i / static_cast<double>(n)),
                  seg_true_point(s, (i + 1) / static_cast<double>(n))});
  return ch;
}

static bool same_piece(std::pair<Vec3, Vec3> a, std::pair<Vec3, Vec3> b) {
  auto eq = [](Vec3 p, Vec3 q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
  return eq(a.first, b.first) && eq(a.second, b.second);
}

TEST_CASE("V seg_pieces matches sagitta_chords", "[v]") {
  auto arc_of = [](double deg) {
    const double R = 100, th = deg * kPi / 180.0;
    Segment s;
    s.kind = SegmentKind::arc;
    s.radius = R;
    s.arc_center = {0, 0, 0};
    s.a = {R, 0, 0};
    s.b = {R * std::cos(th), R * std::sin(th), 0};
    return s;
  };
  Segment line;
  line.kind = SegmentKind::line;
  line.a = {0, 0, 0};
  line.b = {10, 0, 0};
  for (auto s : {arc_of(90), arc_of(10), arc_of(179), line}) {
    auto got = seg_pieces(s);
    auto exp = expect_pieces(s);
    REQUIRE(got.size() == exp.size());
    for (size_t i = 0; i < got.size(); ++i) REQUIRE(same_piece(got[i], exp[i]));
  }
  REQUIRE(seg_piece_sag(arc_of(90)) == kPieceSag);
  REQUIRE(seg_piece_sag(line) == 0);
}

TEST_CASE("V verifier_ver marks old files stale", "[v]") {
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {200, 0, 0}, {-1, 0, 0}, sp.sys);
  Segment seg;
  seg.kind = SegmentKind::line;
  seg.a = {0, 0, 0};
  seg.b = {200, 0, 0};
  auto run = put_run(s, sid, a, b, {seg}, SolverKind::cable);
  s.doc.runs.at(run.id).status = RunStatus::verified;
  auto keep = std::filesystem::temp_directory_path() / "obrussa_vver_keep.obrussa";
  auto drop = std::filesystem::temp_directory_path() / "obrussa_vver_drop.obrussa";
  REQUIRE(save_obrussa(s, keep.string(), nullptr));
  REQUIRE(save_obrussa(s, drop.string(), nullptr));
  sqlite3* db = nullptr;
  REQUIRE(sqlite3_open(drop.string().c_str(), &db) == SQLITE_OK);
  char* em = nullptr;
  int rc = sqlite3_exec(db, "DELETE FROM meta WHERE k='verifier_ver';", nullptr, nullptr, &em);
  std::string emsg = em ? em : "";
  sqlite3_free(em);
  sqlite3_close(db);
  REQUIRE(rc == SQLITE_OK);
  INFO(emsg);

  std::string err;
  Session kept;
  REQUIRE(kept.load_pack_file(pack_path(), &err));
  REQUIRE(load_obrussa(&kept, keep.string(), &err));
  REQUIRE(kept.doc.runs.at(run.id).status == RunStatus::verified);

  Session stale;
  REQUIRE(stale.load_pack_file(pack_path(), &err));
  REQUIRE(load_obrussa(&stale, drop.string(), &err));
  REQUIRE(stale.doc.runs.at(run.id).status == RunStatus::stale);
}

static double line_turn(const Segment& a, const Segment& b) {
  if (seg_true_length(a) < 1e-9 || seg_true_length(b) < 1e-9) return 0;
  double d = seg_true_tangent(a, 1).dot(seg_true_tangent(b, 0));
  d = std::clamp(d, -1.0, 1.0);
  return std::acos(d);
}

TEST_CASE("V finish keeps the fitted arcs", "[v]") {
  if (!require_occt("V finish keeps the fitted arcs")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  Xform xf;
  xf.t = {1000, 0, 530};
  auto box = s.add_box({1800, 40, 40}, xf);
  REQUIRE(box.ok);
  REQUIRE(s.set_corridor(box.id, true, 0.4).ok);
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  a.sys = sp.sys;
  b.p_local = {2000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  b.sys = sp.sys;
  auto pa = s.define_port(a);
  auto pb = s.define_port(b);
  REQUIRE(pa.ok);
  REQUIRE(pb.ok);
  auto cands = solve_candidates(s.doc, s.pack, s.doc.ports.at(pa.id), s.doc.ports.at(pb.id),
                                s.doc.specs.at(sid), 0);
  bool saw = false;
  for (auto& sr : cands) {
    if (sr.segs.empty()) continue;
    saw = true;
    for (size_t i = 0; i + 1 < sr.segs.size(); ++i) {
      if (sr.segs[i].kind != SegmentKind::line || sr.segs[i + 1].kind != SegmentKind::line) continue;
      INFO("turn " << line_turn(sr.segs[i], sr.segs[i + 1]));
      REQUIRE(line_turn(sr.segs[i], sr.segs[i + 1]) <= 0.02);
    }
  }
  REQUIRE(saw);
}

TEST_CASE("V fit keeps the port straight when asked", "[v]") {
  // od 12, r_min 102: the stub 2·OD + r_min = 126 is shorter than a 90° Cornu corner's tangent.
  const std::vector<Vec3> pts{{0, 0, 0}, {126, 0, 0}, {126, 400, 0}};
  const double keep = 2.0 * 12 - 0.5 * 0.05;
  std::vector<Segment> plain, kept;
  REQUIRE(fit_line_arc(pts, 102, &plain));
  REQUIRE(plain.front().kind == SegmentKind::line);
  // Lc 102 → 25.5 after two halvings; T is the arc spline's (V-b), 126 − 115.0653.
  REQUIRE(seg_true_length(plain.front()) == Catch::Approx(10.9347).margin(1e-3));
  REQUIRE(fit_line_arc(pts, 102, &kept, keep));
  REQUIRE(kept.size() == 3);
  REQUIRE(kept[0].kind == SegmentKind::line);
  REQUIRE(seg_true_length(kept[0]) == Catch::Approx(24.0).margin(1e-3));
  REQUIRE(kept[1].kind == SegmentKind::arc);
  REQUIRE(kept[1].radius == Catch::Approx(102));
  REQUIRE(kept[2].kind == SegmentKind::line);
  REQUIRE(seg_true_length(kept[2]) == Catch::Approx(298.0).margin(1e-3));
  const std::vector<Vec3> short_stub{{0, 0, 0}, {110, 0, 0}, {110, 400, 0}};
  REQUIRE(fit_line_arc(short_stub, 102, &plain));
  REQUIRE_FALSE(fit_line_arc(short_stub, 102, &kept, keep));
  const std::vector<Vec3> long_stub{{0, 0, 0}, {400, 0, 0}, {400, 400, 0}};
  std::vector<Segment> a, b;
  REQUIRE(fit_line_arc(long_stub, 33, &a));
  REQUIRE(fit_line_arc(long_stub, 33, &b, 2.0 * 6 - 0.5 * 0.05));
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    REQUIRE(a[i].kind == b[i].kind);
    REQUIRE((a[i].a - b[i].a).length() == 0);
    REQUIRE((a[i].b - b[i].b).length() == 0);
    REQUIRE(a[i].radius == b[i].radius);
  }
}

TEST_CASE("V pipe stub leans within pipe_ortho_deg", "[v]") {
  auto lean = [](bool pipe, double deg) {
    auto s = fresh();
    Spec sp = cable6();
    if (pipe) {
      sp.od_mm = 32;
      sp.r_min_mm = 48;
      sp.sys = SystemKind::fuel;
      sp.solver = SolverKind::pipe;
    }
    auto sid = s.add_spec(sp).id;
    const double t = deg * kPi / 180.0;
    const Vec3 end{400 * std::cos(t), 400 * std::sin(t), 0};
    auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
    auto b = add_port(s, sid, end, Vec3{-end.x, -end.y, 0}.normalized(), sp.sys);
    Segment ln;
    ln.kind = SegmentKind::line;
    ln.a = {0, 0, 0};
    ln.b = end;
    auto run = put_run(s, sid, a, b, {ln}, sp.solver);
    return verify_run(s.doc, s.pack, run);
  };
  REQUIRE(lean(true, 4.999).ok);
  auto over = lean(true, 5.001);
  REQUIRE(n_fail(over) == 1);
  REQUIRE(first_fail(over)->id == "C-STRAIGHT");
  REQUIRE(first_fail(over)->detail == "port A");
  REQUIRE(first_fail(over)->meas == 0);
  REQUIRE(first_fail(over)->limit == 64);
  auto cab = lean(false, 0.5);
  REQUIRE(n_fail(cab) == 1);
  REQUIRE(first_fail(cab)->id == "C-STRAIGHT");
  REQUIRE(first_fail(cab)->detail == "port A");
  REQUIRE(first_fail(cab)->limit == 12);
}

// V-c2. A pair fails with its first candidate's code, and a port whose axial exit is blocked is
// left through knees along its axis.

namespace {
struct ProbeOn {
  ProbeOn() { set_solver_probe(true); }
  ~ProbeOn() { set_solver_probe(false); }
};
}  // namespace

TEST_CASE("Vc2 first candidate names the failure", "[vc2]") {
  if (!require_occt("Vc2 first candidate names the failure")) return;
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {200, 20, 0}, {-1, 0, 0}, sp.sys);
  Segment ln;
  ln.kind = SegmentKind::line;
  ln.a = {0, 0, 0};
  ln.b = {200, 20, 0};
  SolveResult lean;
  lean.ok = true;
  lean.solver = SolverKind::cable;
  lean.segs = {ln};
  SolveResult none;
  none.code = "NO_PATH";
  auto rec = s.accept_candidates(a, b, sid, 0, {lean, none});
  INFO(rec.code << " " << rec.error);
  REQUIRE_FALSE(rec.ok);
  REQUIRE(rec.code == "C-STRAIGHT");
  REQUIRE(rec.extra.at("n_tried").as_num() == 2);
  REQUIRE(rec.extra.at("meas").as_num() == 0);
  REQUIRE(rec.extra.at("limit").as_num() == 12);
}

TEST_CASE("Vc2 a blocked cable stub end leaves through an S-bend", "[vc2]") {
  if (!require_occt("Vc2 a blocked cable stub end leaves through an S-bend")) return;
  ProbeOn probe;
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  // The axial exit 2×OD + r_min = 45 out is in the box; the first offset is u = (0, −12, 0).
  Xform xf;
  xf.t = {45, 0, 0};
  REQUIRE(s.add_box({12, 12, 12}, xf).ok);
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {300, 0, 0}, {-1, 0, 0}, sp.sys);
  auto rec = s.recommend_run(a, b, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(rec.extra.at("solve_knees").as_num() == 1);
  REQUIRE(vphys(s.doc, s.pack, s.doc.runs.at(rec.id)).ok);
  auto segs = run_segments(s.doc, rec.id);
  // The first knee is 2×OD + ε + T out, T = R' tan(θ/2) with R' = 1.01 r_min and cos θ = 1 − 12/(2R').
  // The fit rounds it with an r_min arc, so the port's line ends r_min tan(θ/2) short of the knee.
  const double R = 33.0 * 1.01, th = std::acos(1.0 - 12.0 / (2.0 * R));
  const double K1 = 12.05 + R * std::tan(0.5 * th);
  REQUIRE(segs.front().kind == SegmentKind::line);
  REQUIRE(segs.front().a.x == 0);
  REQUIRE(segs.front().b.y == 0);
  REQUIRE(segs.front().b.z == 0);
  REQUIRE(segs.front().b.x == Catch::Approx(K1 - 33.0 * std::tan(0.5 * th)).margin(1e-9));
  // ScoreRun measures the arcs, not their chords.
  auto sc = s.apply("ScoreRun", [&] {
    Json j = Json::obj();
    j.o["run_id"] = Json::str(rec.id);
    return j;
  }());
  REQUIRE(sc.ok);
  const double L = sc.extra.at("score").at("length_mm").as_num();
  REQUIRE(L == Catch::Approx(path_true_length_mm(segs)).epsilon(1e-12));
  REQUIRE(L > path_length_mm(segs));
}

TEST_CASE("Vc2 a blocked pipe stub end jogs square", "[vc2]") {
  if (!require_occt("Vc2 a blocked pipe stub end jogs square")) return;
  ProbeOn probe;
  auto s = fresh();
  Spec sp;
  sp.od_mm = 20;
  sp.r_min_mm = 40;
  sp.sys = SystemKind::fuel;
  sp.solver = SolverKind::pipe;
  auto sid = s.add_spec(sp).id;
  // The axial exit 2×OD + r_min = 80 out is in the box; the first offset is u = (0, −40, 0).
  Xform xf;
  xf.t = {80, 0, 0};
  REQUIRE(s.add_box({30, 30, 30}, xf).ok);
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {400, 0, 0}, {-1, 0, 0}, sp.sys);
  auto rec = s.recommend_run(a, b, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(rec.extra.at("solve_knees").as_num() == 1);
  auto segs = run_segments(s.doc, rec.id);
  REQUIRE(segs.size() >= 3);
  REQUIRE(vphys(s.doc, s.pack, s.doc.runs.at(rec.id)).ok);
  // 2×OD + ε along the axis, 40 across, then along the axis again.
  REQUIRE((segs[0].b - Vec3{40.05, 0, 0}).length() < 1e-9);
  REQUIRE((segs[1].b - Vec3{40.05, -40, 0}).length() < 1e-9);
  REQUIRE(segs[2].b.y == -40);
  REQUIRE(segs[2].b.z == 0);
  REQUIRE(segs[2].b.x > 40.05);
}

// A corner scores as one bend at its arc length.

TEST_CASE("Vc2 a Cornu corner is one bend", "[vc2]") {
  std::vector<Segment> segs;
  REQUIRE(fit_line_arc({{0, 0, 0}, {600, 0, 0}, {600, 600, 0}}, 192, &segs));
  int n_arc = 0;
  for (auto& sg : segs) n_arc += sg.kind == SegmentKind::arc;
  REQUIRE(n_arc == 7);
  REQUIRE(path_bend_count(segs) == 1);
  RulePack pack;
  pack.cable_bend_extra = 50;
  REQUIRE(path_score(segs, pack) == Catch::Approx(path_true_length_mm(segs) + 50).epsilon(1e-12));
  REQUIRE(path_true_length_mm(segs) > path_length_mm(segs));
  // A second corner the other way, and one out of the plane, are bends of their own.
  REQUIRE(fit_line_arc({{0, 0, 0}, {600, 0, 0}, {600, 600, 0}, {1200, 600, 0}}, 192, &segs));
  REQUIRE(path_bend_count(segs) == 2);
  REQUIRE(fit_line_arc({{0, 0, 0}, {600, 0, 0}, {600, 600, 0}, {600, 600, 600}}, 192, &segs));
  REQUIRE(path_bend_count(segs) == 2);
}

TEST_CASE("Vc2 arcs turning opposite ways back to back are two bends", "[vc2]") {
  // Two quarter circles of radius 50 with no line between: left about +z, then right about −z.
  Segment a1, a2;
  a1.kind = a2.kind = SegmentKind::arc;
  a1.radius = a2.radius = 50;
  a1.a = {0, 0, 0};
  a1.b = {50, 50, 0};
  a1.arc_center = {0, 50, 0};
  a2.a = {50, 50, 0};
  a2.b = {100, 100, 0};
  a2.arc_center = {100, 50, 0};
  REQUIRE(path_bend_count({a1, a2}) == 2);
  REQUIRE(path_bend_count({a1}) == 1);
}

// A sketch can be stored as the cable would lie.

TEST_CASE("Vc2 a filleted sketch verifies where the polyline kinks", "[vc2]") {
  if (!require_occt("Vc2 a filleted sketch verifies where the polyline kinks")) return;
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {120, 120, 0}, {0, -1, 0}, sp.sys);
  const std::vector<Vec3> pts{{0, 0, 0}, {120, 0, 0}, {120, 120, 0}};
  auto raw = s.sketch_run(a, b, sid, pts);
  REQUIRE(raw.ok);
  REQUIRE_FALSE(raw.extra.has("fillet"));
  auto vr = vphys(s.doc, s.pack, s.doc.runs.at(raw.id));
  REQUIRE_FALSE(vr.ok);
  REQUIRE(first_fail(vr)->id == "C-BEND");
  REQUIRE(first_fail(vr)->meas == 0);
  auto fil = s.sketch_run(a, b, sid, pts, {}, true);
  REQUIRE(fil.ok);
  REQUIRE(fil.extra.at("fillet").as_str() == "ok");
  auto segs = run_segments(s.doc, fil.id);
  REQUIRE(segs.size() == 3);
  REQUIRE(segs[1].kind == SegmentKind::arc);
  REQUIRE(segs[1].radius == 33);
  auto vf = vphys(s.doc, s.pack, s.doc.runs.at(fil.id));
  INFO((first_fail(vf) ? first_fail(vf)->id : std::string("ok")));
  REQUIRE(vf.ok);
  REQUIRE(s.commit_run(fil.id).ok);
  REQUIRE(s.doc.runs.at(fil.id).status == RunStatus::verified);
  // The IPC command takes the same flag; without it a sketch is stored as drawn.
  auto ipc = [&](bool fillet) {
    Json j = Json::obj();
    j.o["a_port"] = Json::str(a);
    j.o["b_port"] = Json::str(b);
    j.o["spec_id"] = Json::str(sid);
    Json pj = Json::arr();
    for (auto& q : pts) pj.a.push_back(Json::arr({Json::number(q.x), Json::number(q.y), Json::number(q.z)}));
    j.o["pts"] = std::move(pj);
    if (fillet) j.o["fillet"] = Json::boolean(true);
    return s.apply("SketchRun", j);
  };
  auto on = ipc(true);
  REQUIRE(on.ok);
  REQUIRE(on.extra.at("fillet").as_str() == "ok");
  REQUIRE(run_segments(s.doc, on.id).size() == 3);
  auto off = ipc(false);
  REQUIRE(off.ok);
  REQUIRE_FALSE(off.extra.has("fillet"));
  REQUIRE(run_segments(s.doc, off.id).size() == 2);
}

TEST_CASE("Vc2 a filleted sketch leaves its port along the axis", "[vc2]") {
  if (!require_occt("Vc2 a filleted sketch leaves its port along the axis")) return;
  auto s = fresh();
  auto sp = cable6();
  auto sid = s.add_spec(sp).id;
  auto a = add_port(s, sid, {0, 0, 0}, {1, 0, 0}, sp.sys);
  auto b = add_port(s, sid, {200, 100, 0}, {-1, 0, 0}, sp.sys);
  // The first leg leans 45° off A's axis; B's leg is on its axis. A's stub ends 2×OD + r_min = 45 out,
  // and the corner there turns atan2(100, 55) toward (100, 100, 0).
  const std::vector<Vec3> pts{{0, 0, 0}, {100, 100, 0}, {200, 100, 0}};
  auto fil = s.sketch_run(a, b, sid, pts, {}, true);
  REQUIRE(fil.ok);
  REQUIRE(fil.extra.at("fillet").as_str() == "ok");
  auto segs = run_segments(s.doc, fil.id);
  REQUIRE(segs.front().kind == SegmentKind::line);
  REQUIRE(segs.front().b.y == 0);
  REQUIRE(segs.front().b.x == Catch::Approx(45 - 33 * std::tan(0.5 * std::atan2(100.0, 55.0))).margin(1e-9));
  auto vf = vphys(s.doc, s.pack, s.doc.runs.at(fil.id));
  INFO((first_fail(vf) ? first_fail(vf)->id : std::string("ok")));
  REQUIRE(vf.ok);
  // A corner the fillet cannot fit stays a joint, and the verifier calls it a kink.
  auto tight = s.sketch_run(a, b, sid, {{0, 0, 0}, {60, 0, 0}, {60, 30, 0}, {200, 100, 0}}, {}, true);
  REQUIRE(tight.ok);
  REQUIRE(tight.extra.at("fillet").as_str() == "none");
  auto vt = vphys(s.doc, s.pack, s.doc.runs.at(tight.id));
  REQUIRE_FALSE(vt.ok);
}
