#include "catch_amalgamated.hpp"
#include "obrussa/geom.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include "obrussa/verifier.h"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

static std::string add_prefer_box(Session& s, Vec3 size, Vec3 t) {
  Xform xf;
  xf.t = t;
  auto o = s.add_box(size, xf);
  REQUIRE(o.ok);
  REQUIRE(s.set_corridor(o.id, true, 0.4).ok);
  return o.id;
}

static const Check* find_check(const VerifyResult& vr, const char* id) {
  for (auto& c : vr.checks)
    if (c.id == id) return &c;
  return nullptr;
}

static uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static Spec hv24() {
  Spec s;
  s.od_mm = 24;
  s.r_min_mm = 192;
  s.sys = SystemKind::hv;
  s.solver = SolverKind::cable;
  return s;
}

TEST_CASE("F1 fit_diag deficit on hand polylines", "[f1]") {
  const double r = 192;
  std::vector<Vec3> y300{{0, 0, 0}, {500, 0, 0}, {500, 300, 0}, {1000, 300, 0}};
  auto a = fit_diag(y300, r);
  REQUIRE(a.deficit == Catch::Approx(-84.3).margin(1e-9));
  REQUIRE(a.edge == 1);
  REQUIRE(a.n_edge == 3);
  REQUIRE(a.n_corner == 2);
  REQUIRE(a.fits == false);

  std::vector<Vec3> y400{{0, 0, 0}, {500, 0, 0}, {500, 400, 0}, {1000, 400, 0}};
  auto b = fit_diag(y400, r);
  REQUIRE(b.deficit == Catch::Approx(15.6).margin(1e-9));
  REQUIRE(b.fits == true);

  std::vector<Vec3> line{{0, 0, 0}, {500, 0, 0}};
  auto c = fit_diag(line, r);
  REQUIRE(c.deficit == 1e300);
  REQUIRE(c.n_corner == 0);
  REQUIRE(c.fits == true);
}

TEST_CASE("F1 fit_diag agrees with fit_line_arc", "[f1]") {
  const double rs[3] = {100, 160, 192};
  for (int seed = 0; seed < 500; ++seed) {
    uint64_t st = static_cast<uint64_t>(seed);
    int n = 3 + static_cast<int>(splitmix64(st) % 5);
    std::vector<Vec3> pts;
    pts.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      auto u = [&] {
        return static_cast<double>(splitmix64(st) >> 11) * (1000.0 / 9007199254740992.0);
      };
      pts.push_back({u(), u(), u()});
    }
    const double r = rs[seed % 3];
    std::vector<Segment> tmp;
    const bool fits = fit_line_arc(pts, r, &tmp);
    auto d = fit_diag(pts, r);
    REQUIRE(d.fits == fits);
    if (fits) REQUIRE(d.deficit >= 0);
    if (!fits) REQUIRE(d.deficit < 1.0);
  }
}

TEST_CASE("F1 true arc of a quarter fillet", "[f1]") {
  Segment s;
  s.kind = SegmentKind::arc;
  s.a = {0, 0, 0};
  s.b = {192, 192, 0};
  s.arc_center = {0, 192, 0};
  s.radius = 192;
  REQUIRE(seg_true_length(s) == Catch::Approx(301.5928947446201).margin(1e-9));
  Vec3 mid = seg_true_point(s, 0.5);
  REQUIRE(mid.x == Catch::Approx(135.764501987817).margin(1e-6));
  REQUIRE(mid.y == Catch::Approx(56.2354980121830).margin(1e-6));
  REQUIRE(mid.z == Catch::Approx(0).margin(1e-6));
  Vec3 t0 = seg_true_tangent(s, 0);
  Vec3 t1 = seg_true_tangent(s, 1);
  REQUIRE(t0.x == Catch::Approx(1).margin(1e-12));
  REQUIRE(t0.y == Catch::Approx(0).margin(1e-12));
  REQUIRE(t0.z == Catch::Approx(0).margin(1e-12));
  REQUIRE(t1.x == Catch::Approx(0).margin(1e-12));
  REQUIRE(t1.y == Catch::Approx(1).margin(1e-12));
  REQUIRE(t1.z == Catch::Approx(0).margin(1e-12));
  REQUIRE(path_length_mm({s}) == Catch::Approx(271.529003975630).margin(1e-6));
  auto back = reversed_segs(reversed_segs({s}));
  REQUIRE(back.size() == 1);
  REQUIRE(back[0].a.x == s.a.x);
  REQUIRE(back[0].a.y == s.a.y);
  REQUIRE(back[0].a.z == s.a.z);
  REQUIRE(back[0].b.x == s.b.x);
  REQUIRE(back[0].b.y == s.b.y);
  REQUIRE(back[0].b.z == s.b.z);
  REQUIRE(back[0].arc_center.x == s.arc_center.x);
  REQUIRE(back[0].arc_center.y == s.arc_center.y);
  REQUIRE(back[0].arc_center.z == s.arc_center.z);
  REQUIRE(back[0].kind == s.kind);
  REQUIRE(back[0].radius == s.radius);
}

TEST_CASE("F1 exact segment box distance closes the sampling hole", "[f1]") {
  Vec3 a{0, 0, 0}, b{1000, 0, 0};
  Aabb box;
  box.mn = {30, -5, -5};
  box.mx = {32, 5, 5};
  REQUIRE(segment_aabb_dist(a, b, box) == 30);
  REQUIRE(segment_aabb_dist_exact(a, b, box) == 0);
  box.mn.y = 5;
  box.mx.y = 15;
  REQUIRE(segment_aabb_dist_exact(a, b, box) == Catch::Approx(5).margin(1e-9));
  REQUIRE(segment_aabb_dist(a, b, box) == Catch::Approx(30.4138).margin(1e-3));
}

TEST_CASE("F1 bend lower bound hand values", "[f1]") {
  const double R = 192, l0 = 48;
  Vec3 p{0, 0, 0}, ax{1, 0, 0};
  auto one = [&](Aabb box) { return bend_lower_bound(p, ax, R, l0, {box}); };
  Aabb t1;
  t1.mn = {-1000, 449, -20};
  t1.mx = {3000, 489, 20};
  auto a = one(t1);
  REQUIRE(a.lb == Catch::Approx(606.59289474462014).margin(1e-6));
  REQUIRE(std::string(a.term) == "lateral");

  Aabb t2;
  t2.mn = {-1000, 100, -20};
  t2.mx = {3000, 140, 20};
  auto b = one(t2);
  REQUIRE(b.lb == Catch::Approx(253.64952691882223).margin(1e-6));
  REQUIRE(std::string(b.term) == "lateral");

  Aabb t3;
  t3.mn = {-500, -20, -20};
  t3.mx = {-10, 20, 20};
  auto c = one(t3);
  REQUIRE(c.lb == Catch::Approx(709.18578948924028).margin(1e-6));
  REQUIRE(std::string(c.term) == "behind");

  Aabb t4;
  t4.mn = {30, -20, -20};
  t4.mx = {70, 20, 20};
  auto d = one(t4);
  REQUIRE(d.lb == Catch::Approx(30).margin(1e-6));
  REQUIRE(std::string(d.term) == "axis");
}

TEST_CASE("F1 true clip exceeds chord clip on an arc", "[f1]") {
  auto s = fresh();
  auto spec = hv24();
  Segment ln0, arc, ln1;
  ln0.kind = SegmentKind::line;
  ln0.a = {0, 0, 0};
  ln0.b = {400, 0, 0};
  arc.kind = SegmentKind::arc;
  arc.a = {400, 0, 0};
  arc.b = {592, 192, 0};
  arc.arc_center = {400, 192, 0};
  arc.radius = 192;
  ln1.kind = SegmentKind::line;
  ln1.a = {592, 192, 0};
  ln1.b = {592, 592, 0};
  std::vector<Segment> segs{ln0, arc, ln1};
  const double ds = clip_sample_step_mm(s.pack, spec);
  const double diff = clip_unsupported_true_mm(s.doc, s.pack, spec, segs) -
                      clip_unsupported_mm(s.doc, s.pack, spec, segs);
  REQUIRE(diff == Catch::Approx(30.064).margin(2 * ds));
}

TEST_CASE("F1 true clip equals chord clip on lines", "[f1]") {
  if (!require_occt("F1 true clip equals chord clip on lines")) return;
  auto s = fresh();
  add_prefer_box(s, {1000, 80, 80}, {1000, 0, 0});
  auto spec = hv24();
  Segment a, b;
  a.kind = SegmentKind::line;
  a.a = {0, 0, 0};
  a.b = {800, 0, 0};
  b.kind = SegmentKind::line;
  b.a = {800, 0, 0};
  b.b = {2000, 0, 0};
  std::vector<Segment> segs{a, b};
  // V-b: the true clip finds both support boundaries (500 − 150.05 on either side); the chord
  // clip is its sampled version, short by less than two steps.
  const double tru = clip_unsupported_true_mm(s.doc, s.pack, spec, segs);
  const double chord = clip_unsupported_mm(s.doc, s.pack, spec, segs);
  const double ds = clip_sample_step_mm(s.pack, spec);
  REQUIRE(tru == Catch::Approx(349.95).margin(2e-3));
  REQUIRE(chord <= tru);
  REQUIRE(tru <= chord + 2 * ds);
}

TEST_CASE("F1 first support on a straight path", "[f1]") {
  if (!require_occt("F1 first support on a straight path")) return;
  auto spec = hv24();
  {
    auto s = fresh();
    add_prefer_box(s, {1000, 80, 80}, {1000, 0, 0});
    Segment ln;
    ln.kind = SegmentKind::line;
    ln.a = {0, 0, 0};
    ln.b = {2000, 0, 0};
    const double ds = clip_sample_step_mm(s.pack, spec);
    const double s0 = first_support_true_mm(s.doc, s.pack, spec, {ln});
    REQUIRE(s0 >= 500);
    REQUIRE(s0 <= 500 + ds);
  }
  {
    auto s = fresh();
    Segment ln;
    ln.kind = SegmentKind::line;
    ln.a = {0, 0, 0};
    ln.b = {2000, 0, 0};
    REQUIRE(first_support_true_mm(s.doc, s.pack, spec, {ln}) == -1);
  }
}

static bool seg_coord_eq(const Segment& a, const Segment& b) {
  auto eq = [](double x, double y) {
    uint64_t ux = 0, uy = 0;
    std::memcpy(&ux, &x, sizeof ux);
    std::memcpy(&uy, &y, sizeof uy);
    return ux == uy;
  };
  return a.kind == b.kind && eq(a.a.x, b.a.x) && eq(a.a.y, b.a.y) && eq(a.a.z, b.a.z) &&
         eq(a.b.x, b.b.x) && eq(a.b.y, b.b.y) && eq(a.b.z, b.b.z) && eq(a.radius, b.radius) &&
         eq(a.elbow_deg, b.elbow_deg) && eq(a.arc_center.x, b.arc_center.x) &&
         eq(a.arc_center.y, b.arc_center.y) && eq(a.arc_center.z, b.arc_center.z);
}

static CmdOut run_s3_scene(bool probe, std::vector<Segment>* segs) {
  struct Off {
    ~Off() { set_solver_probe(false); }
  } off;
  set_solver_probe(probe);
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {2400, 40, 40}, {1000, 80, 0});
  Xform wall;
  wall.t = {45, 28, 0};
  REQUIRE(s.add_box({24, 24, 40}, wall).ok);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {2000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  if (rec.ok && segs) *segs = run_segments(s.doc, rec.id);
  return rec;
}

TEST_CASE("F1 probe does not change the S-3 bridge scene", "[f1]") {
  if (!require_occt("F1 probe does not change the S-3 bridge scene")) return;
  std::vector<Segment> off_segs, on_segs;
  auto off = run_s3_scene(false, &off_segs);
  auto on = run_s3_scene(true, &on_segs);
  INFO(off.code << " " << off.error);
  INFO(on.code << " " << on.error);
  REQUIRE(off.ok);
  REQUIRE(on.ok);
  REQUIRE(off_segs.size() == on_segs.size());
  for (size_t i = 0; i < off_segs.size(); ++i) REQUIRE(seg_coord_eq(off_segs[i], on_segs[i]));
  REQUIRE(on.extra.has("solve_origin"));
  WARN("solve_origin=" << on.extra.at("solve_origin").as_str() << " predicted construct");
  REQUIRE_FALSE(off.extra.has("solve_origin"));
  std::vector<Segment> again_segs;
  auto again = run_s3_scene(true, &again_segs);
  REQUIRE(again_segs.size() == on_segs.size());
  for (size_t i = 0; i < on_segs.size(); ++i) REQUIRE(seg_coord_eq(on_segs[i], again_segs[i]));
}
