#include "catch_amalgamated.hpp"
#include "obrussa/construct.h"
#include "obrussa/geom.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/store.h"
#include "obrussa/verifier.h"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

static bool bit_eq(double x, double y) {
  uint64_t ux = 0, uy = 0;
  std::memcpy(&ux, &x, sizeof ux);
  std::memcpy(&uy, &y, sizeof uy);
  return ux == uy;
}

static bool path_eq(const std::vector<Segment>& a, const std::vector<Segment>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!seg_coord_eq(a[i], b[i])) return false;
  return true;
}

static bool pts_eq(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!bit_eq(a[i].x, b[i].x) || !bit_eq(a[i].y, b[i].y) || !bit_eq(a[i].z, b[i].z)) return false;
  return true;
}

// The port's sys is set equal to the spec's. Port{p_local, axis, spec_id} as specified does not give sys, and the
// default, lv_signal, does not match an hv spec.
static void bind_ports(Session& s, const Spec& sp, Vec3 pa, Vec3 aa, Vec3 pb, Vec3 ba,
                       std::string* spec, std::string* a, std::string* b) {
  auto so = s.add_spec(sp);
  REQUIRE(so.ok);
  *spec = so.id;
  Port A, B;
  A.p_local = pa;
  A.axis_local = aa;
  A.spec_id = *spec;
  A.sys = sp.sys;
  B.p_local = pb;
  B.axis_local = ba;
  B.spec_id = *spec;
  B.sys = sp.sys;
  *a = s.define_port(A).id;
  *b = s.define_port(B).id;
}

static ConstructResult run_construct(Session& s, const std::string& a, const std::string& b,
                                     const std::string& spec) {
  return construct_entry(s.doc, s.pack, s.doc.ports.at(a), s.doc.ports.at(b), s.doc.specs.at(spec));
}

static void warn_final(const char* tag, const ConstructResult& r) {
  if (r.finals.empty()) {
    WARN(tag << " why=" << r.why << " n_final=0 ea=" << r.n_entry_a << " eb=" << r.n_entry_b
             << " cand=" << r.n_cand);
    return;
  }
  const auto& f = r.finals[0];
  WARN(tag << " why=" << r.why << " kind=" << f.kind << " L=" << f.L << " clip_true=" << f.clip_true
           << " clip=" << f.clip << " clear=" << f.clear << " n_final=" << r.finals.size()
           << " n_cand=" << r.n_cand << " ea=" << r.n_entry_a << " eb=" << r.n_entry_b);
}

static bool ingest_ok(Session& s, const std::string& a, const std::string& b, const std::string& spec,
                      const std::vector<Segment>& segs) {
  SolveResult sr;
  sr.ok = true;
  sr.segs = segs;
  sr.solver = SolverKind::cable;
  return s.ingest_solve(a, b, spec, 0, sr).ok;
}

TEST_CASE("F2 fit_pure_arc matches the pure-arc deficit", "[f2]") {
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
    std::vector<Segment> out;
    const bool ok = fit_pure_arc(pts, r, &out);
    auto d = fit_diag(pts, r);
    REQUIRE(ok == (d.deficit >= 0));
    if (!ok) {
      REQUIRE(out.empty());
      continue;
    }
    REQUIRE_FALSE(out.empty());
    REQUIRE((out.front().a - pts.front()).length() <= 1e-9);
    REQUIRE((out.back().b - pts.back()).length() <= 1e-9);
    for (auto& seg : out)
      if (seg.kind == SegmentKind::arc) REQUIRE(seg.radius == Catch::Approx(r).margin(1e-9));
    for (size_t i = 0; i + 1 < out.size(); ++i) {
      REQUIRE((out[i].b - out[i + 1].a).length() <= 1e-9);
      const bool arcish = out[i].kind == SegmentKind::arc || out[i + 1].kind == SegmentKind::arc;
      if (arcish) {
        Vec3 t0 = seg_true_tangent(out[i], 1);
        Vec3 t1 = seg_true_tangent(out[i + 1], 0);
        REQUIRE((t0 - t1).length() <= 1e-6);
      } else {
        Vec3 u = (out[i].b - out[i].a).normalized();
        Vec3 v = (out[i + 1].b - out[i + 1].a).normalized();
        REQUIRE(std::acos(clampd(u.dot(v), -1.0, 1.0)) < 0.02);
      }
    }
  }

  const double r = 192;
  std::vector<Vec3> y400{{0, 0, 0}, {500, 0, 0}, {500, 400, 0}, {1000, 400, 0}};
  std::vector<Segment> out;
  REQUIRE(fit_pure_arc(y400, r, &out));
  REQUIRE(out.size() == 5);
  auto near = [](Vec3 p, double x, double y, double z) {
    REQUIRE(p.x == Catch::Approx(x).margin(1e-9));
    REQUIRE(p.y == Catch::Approx(y).margin(1e-9));
    REQUIRE(p.z == Catch::Approx(z).margin(1e-9));
  };
  REQUIRE(out[0].kind == SegmentKind::line);
  near(out[0].a, 0, 0, 0);
  near(out[0].b, 308, 0, 0);
  REQUIRE(out[1].kind == SegmentKind::arc);
  near(out[1].a, 308, 0, 0);
  near(out[1].b, 500, 192, 0);
  near(out[1].arc_center, 308, 192, 0);
  REQUIRE(out[1].radius == Catch::Approx(r).margin(1e-9));
  REQUIRE(out[2].kind == SegmentKind::line);
  near(out[2].a, 500, 192, 0);
  near(out[2].b, 500, 208, 0);
  REQUIRE(out[3].kind == SegmentKind::arc);
  near(out[3].a, 500, 208, 0);
  near(out[3].b, 692, 400, 0);
  near(out[3].arc_center, 692, 208, 0);
  REQUIRE(out[3].radius == Catch::Approx(r).margin(1e-9));
  REQUIRE(out[4].kind == SegmentKind::line);
  near(out[4].a, 692, 400, 0);
  near(out[4].b, 1000, 400, 0);

  std::vector<Vec3> y300{{0, 0, 0}, {500, 0, 0}, {500, 300, 0}, {1000, 300, 0}};
  std::vector<Segment> empty;
  REQUIRE_FALSE(fit_pure_arc(y300, r, &empty));
  REQUIRE(empty.empty());
}

TEST_CASE("F2 uncached islands equal cached islands", "[f2]") {
  auto s = fresh();
  auto spec = hv24();
  std::string sid, a, b;
  bind_ports(s, spec, {0, 0, 0}, {1, 0, 0}, {2400, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
  add_prefer_box(s, {2200, 40, 40}, {1200, 120, 0});
  Xform wall;
  wall.t = {1200, 120, 0};
  REQUIRE(s.add_box({40, 60, 60}, wall).ok);
  const Spec& sp = s.doc.specs.at(sid);
  auto cached = clip_support_islands(s.doc, s.pack, sp);
  auto raw = clip_support_islands_uncached(s.doc, s.pack, sp);
  REQUIRE_FALSE(cached.empty());
  REQUIRE(cached.size() == raw.size());
  for (size_t i = 0; i < cached.size(); ++i) {
    REQUIRE(bit_eq(cached[i].mn.x, raw[i].mn.x));
    REQUIRE(bit_eq(cached[i].mn.y, raw[i].mn.y));
    REQUIRE(bit_eq(cached[i].mn.z, raw[i].mn.z));
    REQUIRE(bit_eq(cached[i].mx.x, raw[i].mx.x));
    REQUIRE(bit_eq(cached[i].mx.y, raw[i].mx.y));
    REQUIRE(bit_eq(cached[i].mx.z, raw[i].mx.z));
  }
}

TEST_CASE("F2 same-island entry closes a far tray", "[f2]") {
  if (!require_occt("F2 same-island entry closes a far tray")) return;
  auto s = fresh();
  std::string sid, a, b;
  bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {3200, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
  add_prefer_box(s, {2800, 40, 40}, {1600, 80, 0});
  auto r = run_construct(s, a, b, sid);
  warn_final("T3", r);
  REQUIRE(r.why == "");
  REQUIRE_FALSE(r.finals.empty());
  REQUIRE(r.finals[0].kind == "same");
  REQUIRE(ingest_ok(s, a, b, sid, r.finals[0].segs));
}

TEST_CASE("F2 island hop dips around a wall", "[f2]") {
  if (!require_occt("F2 island hop dips around a wall")) return;
  auto s = fresh();
  std::string sid, a, b;
  bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {2400, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
  add_prefer_box(s, {2200, 40, 40}, {1200, 120, 0});
  Xform wall;
  wall.t = {1200, 120, 0};
  REQUIRE(s.add_box({40, 60, 60}, wall).ok);
  auto r = run_construct(s, a, b, sid);
  warn_final("T4", r);
  REQUIRE_FALSE(r.finals.empty());
  REQUIRE(r.finals[0].kind == "hop");
  REQUIRE(ingest_ok(s, a, b, sid, r.finals[0].segs));
}

TEST_CASE("F2 true-arc clearance rejects the chord-clear final", "[f2]") {
  if (!require_occt("F2 true-arc clearance rejects the chord-clear final")) return;
  std::vector<Segment> t3;
  {
    auto s = fresh();
    std::string sid, a, b;
    bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {3200, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
    add_prefer_box(s, {2800, 40, 40}, {1600, 80, 0});
    auto r = run_construct(s, a, b, sid);
    REQUIRE(r.why == "");
    REQUIRE_FALSE(r.finals.empty());
    t3 = r.finals[0].segs;
  }
  auto s = fresh();
  std::string sid, a, b;
  bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {3200, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
  add_prefer_box(s, {2800, 40, 40}, {1600, 80, 0});
  Xform boxf;
  boxf.t = {257.536861, 90.667607, 0};
  REQUIRE(s.add_box({10, 10, 10}, boxf).ok);
  auto r = run_construct(s, a, b, sid);
  warn_final("T5", r);
  REQUIRE_FALSE(r.finals.empty());
  for (auto& f : r.finals) REQUIRE_FALSE(path_eq(f.segs, t3));
  REQUIRE(r.finals[0].clear > s.pack.eps_mm);

  Segment old;
  old.kind = SegmentKind::arc;
  old.a = {220.1553, 60.5635, 0};
  old.b = {304.3326, 80, 0};
  old.arc_center = {304.3326, -112, 0};
  old.radius = 192;
  const double rho = (old.a - old.arc_center).length();
  const double theta = seg_true_length(old) / rho;
  const double sag = rho * (1.0 - std::cos(theta * 0.5));
  REQUIRE(sag >= 2);
  Aabb box;
  bool found = false;
  for (auto& kv : s.doc.instances) {
    auto bit = s.doc.bodies.find(kv.second.body_id);
    if (bit == s.doc.bodies.end()) continue;
    Vec3 sz = bit->second.box_size;
    if (std::abs(sz.x - 10) < 1e-9 && std::abs(sz.y - 10) < 1e-9 && std::abs(sz.z - 10) < 1e-9) {
      box = instance_aabb(s.doc, kv.second);
      found = true;
    }
  }
  REQUIRE(found);
  const double rad = 12;
  REQUIRE(seg_true_aabb_dist(old, box) - rad < -1);
  REQUIRE(segment_aabb_dist_exact(old.a, old.b, box) - rad > s.pack.eps_mm);
}

TEST_CASE("F2 construct is deterministic under insertion order", "[f2]") {
  auto build = [](bool rev) {
    Session s = fresh();
    std::string sid, a, b;
    bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {2400, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
    auto prefer = [&] { add_prefer_box(s, {2200, 40, 40}, {1200, 120, 0}); };
    auto wall = [&] {
      Xform xf;
      xf.t = {1200, 120, 0};
      REQUIRE(s.add_box({40, 60, 60}, xf).ok);
    };
    auto far = [&] {
      Xform xf;
      xf.t = {1200, 2000, 1000};
      REQUIRE(s.add_box({100, 100, 100}, xf).ok);
    };
    auto farp = [&] { add_prefer_box(s, {1000, 40, 40}, {1200, 3000, 1500}); };
    if (!rev) {
      prefer();
      wall();
      far();
      farp();
    } else {
      farp();
      far();
      wall();
      prefer();
    }
    return run_construct(s, a, b, sid);
  };
  auto fwd = build(false);
  auto rev = build(true);
  REQUIRE_FALSE(fwd.finals.empty());
  REQUIRE(fwd.finals.size() == rev.finals.size());
  for (size_t i = 0; i < fwd.finals.size(); ++i) {
    REQUIRE(pts_eq(fwd.finals[i].pts, rev.finals[i].pts));
    REQUIRE(path_eq(fwd.finals[i].segs, rev.finals[i].segs));
  }
}

TEST_CASE("F2 no entry when the tray is out of bend reach", "[f2]") {
  auto s = fresh();
  std::string sid, a, b;
  bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {3200, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
  add_prefer_box(s, {2800, 40, 40}, {1600, 600, 0});
  auto r = run_construct(s, a, b, sid);
  REQUIRE(r.why == "no_entry_a");
  REQUIRE(r.n_entry_a == 0);
  REQUIRE(r.n_entry_b == 0);
}

TEST_CASE("F2 corpus 15 rows", "[.][f2corpus]") {
  if (!require_occt("F2 corpus 15 rows")) return;
  struct Row {
    const char* file;
    const char* spec;
    const char* kind;
  };
  const Row rows[] = {
      {"car_ev_08.obrussa", "s_hv_cable_24", "same"},
      {"car_ev_09.obrussa", "s_hv_cable_24", "same"},
      {"car_ev_15.obrussa", "s_hv_cable_24", "same"},
      {"car_sedan_15.obrussa", "s_hv_cable_20", nullptr},
      {"ship_naval_06.obrussa", "s_hv_cable_24", "same"},
      {"ship_naval_10.obrussa", "s_hv_cable_24", "hop"},
      {"ship_naval_12.obrussa", "s_hv_cable_24", "hop"},
      {"ship_workboat_00.obrussa", "s_hv_cable_24", nullptr},
      {"ship_workboat_02.obrussa", "s_hv_cable_24", nullptr},
      {"ship_workboat_06.obrussa", "s_hv_cable_24", nullptr},
      {"ship_workboat_10.obrussa", "s_hv_cable_24", "same"},
      {"ship_workboat_11.obrussa", "s_hv_cable_24", nullptr},
      {"ship_workboat_12.obrussa", "s_hv_cable_24", "same"},
      {"ship_workboat_14.obrussa", "s_hv_cable_24", nullptr},
      {"ship_workboat_18.obrussa", "s_hv_cable_24", nullptr},
  };
  for (auto& row : rows) {
    const std::string path = std::string(OBRUSSA_BENCH_V1_DIR) + "/" + row.file;
    REQUIRE(std::filesystem::exists(path));
    auto s = fresh();
    std::string err;
    REQUIRE(load_obrussa(&s, path, &err));
    REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + s.doc.rule_pack_id + ".json", &err));
    uint64_t seed = 0;
    std::ifstream pf(path + ".pairs.json");
    std::string raw((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    Json side = parse_json(raw, &err);
    for (auto& e : side.at("pairs").a) {
      if (e.at("a").as_str() == "p0" && e.at("b").as_str() == "p1")
        seed = static_cast<uint64_t>(e.at("seed").as_num(0));
    }
    auto r = construct_entry(s.doc, s.pack, s.doc.ports.at("p0"), s.doc.ports.at("p1"),
                             s.doc.specs.at(row.spec));
    warn_final(row.file, r);
    WARN(row.file << " seed=" << seed);
    if (row.kind == nullptr) {
      REQUIRE(r.finals.empty());
      continue;
    }
    REQUIRE_FALSE(r.finals.empty());
    REQUIRE(r.finals[0].kind == row.kind);
    int ate_i = -1;
    for (int i = 0; i < static_cast<int>(r.finals.size()); ++i) {
      if (ingest_ok(s, "p0", "p1", row.spec, r.finals[static_cast<size_t>(i)].segs)) {
        ate_i = i;
        break;
      }
    }
    WARN(row.file << " ingest_i=" << ate_i);
    REQUIRE(ate_i >= 0);
  }
}

TEST_CASE("F2 construct solves the two S-3 golden scenes", "[f2]") {
  if (!require_occt("F2 construct solves the two S-3 golden scenes")) return;
  {
    auto s = fresh();
    std::string sid, a, b;
    bind_ports(s, cable_spec(), {0, 0, 0}, {1, 0, 0}, {2000, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
    add_prefer_box(s, {2400, 40, 40}, {1000, 80, 0});
    Xform wall;
    wall.t = {45, 28, 0};
    REQUIRE(s.add_box({24, 24, 40}, wall).ok);
    auto r = run_construct(s, a, b, sid);
    warn_final("S2063", r);
    REQUIRE_FALSE(r.finals.empty());
    REQUIRE(ingest_ok(s, a, b, sid, r.finals[0].segs));
  }
  {
    auto s = fresh();
    std::string sid, a, b;
    bind_ports(s, cable_spec(), {0, 0, 0}, {1, 0, 0}, {1600, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
    add_prefer_box(s, {1200, 24, 24}, {800, 18, 0});
    Xform bury;
    bury.t = {800, 20, 0};
    REQUIRE(s.add_box({1200, 28, 28}, bury).ok);
    const std::string far_id = add_prefer_box(s, {2000, 40, 40}, {800, 100, 0});
    auto r = run_construct(s, a, b, sid);
    warn_final("S2085", r);
    REQUIRE_FALSE(r.finals.empty());
    REQUIRE(ingest_ok(s, a, b, sid, r.finals[0].segs));
    bool hit_far = false;
    for (auto& seg : run_segments(s.doc, s.doc.runs.begin()->second.id)) {
      for (double t : {0.0, 0.5, 1.0}) {
        Vec3 p = seg.a + (seg.b - seg.a) * t;
        if (brep_contains_point(s.doc, s.doc.instances.at(far_id), p)) hit_far = true;
      }
    }
    REQUIRE(hit_far);
  }
}

TEST_CASE("F2 construct hook shadow", "[f2]") {
  if (!require_occt("F2 construct hook shadow")) return;
  auto run = [](bool other, bool probe) {
    struct Off {
      ~Off() { set_solver_probe(false); }
    } off;
    set_solver_probe(probe);
    clear_solver_cancel();
    auto s = fresh();
    s.pack.tray_fill_max = 0.03;
    auto so = s.add_spec(hv24());
    REQUIRE(so.ok);
    add_prefer_box(s, {2400, 200, 40}, {1200, 150, 0});
    Port A, B;
    A.id = "p0";
    A.p_local = {0, 0, 0};
    A.axis_local = {1, 0, 0};
    A.spec_id = so.id;
    A.sys = SystemKind::hv;
    B.id = "p1";
    B.p_local = {2400, 0, 0};
    B.axis_local = {-1, 0, 0};
    B.spec_id = so.id;
    B.sys = SystemKind::hv;
    REQUIRE(s.define_port(A).id == "p0");
    REQUIRE(s.define_port(B).id == "p1");
    if (other) {
      Port C, D;
      C.id = "q0";
      C.p_local = {100, 230, 0};
      C.axis_local = {1, 0, 0};
      C.spec_id = so.id;
      C.sys = SystemKind::hv;
      D.id = "q1";
      D.p_local = {2300, 230, 0};
      D.axis_local = {-1, 0, 0};
      D.spec_id = so.id;
      D.sys = SystemKind::hv;
      REQUIRE(s.define_port(C).id == "q0");
      REQUIRE(s.define_port(D).id == "q1");
      auto sk = s.sketch_run("q0", "q1", so.id, {{100, 230, 0}, {2300, 230, 0}});
      REQUIRE(sk.ok);
      REQUIRE(s.commit_run(sk.id).ok);
    }
    std::vector<Segment> segs;
    REQUIRE(fit_line_arc({{0, 0, 0}, {2400, 0, 0}}, s.doc.specs.at(so.id).r_min_mm, &segs));
    SolveResult sr;
    sr.ok = true;
    sr.segs = segs;
    sr.solver = SolverKind::cable;
    clear_solver_cancel();
    struct Got {
      CmdOut rec;
      std::vector<Segment> segs;
    } g;
    g.rec = s.accept_candidates("p0", "p1", so.id, 0, {sr});
    if (!g.rec.id.empty() && s.doc.runs.count(g.rec.id)) g.segs = run_segments(s.doc, g.rec.id);
    return g;
  };

  auto neg = run(true, true);
  INFO(neg.rec.code << " " << neg.rec.error);
  REQUIRE(neg.rec.code == "C-CLIP");
  REQUIRE(neg.rec.extra.at("construct").as_str() == "fail:C-FILL");

  auto on = run(false, true);
  auto off = run(false, false);
  INFO(on.rec.code << " " << on.rec.error);
  INFO(off.rec.code << " " << off.rec.error);
  REQUIRE(on.rec.ok);
  REQUIRE(off.rec.ok);
  REQUIRE(on.rec.extra.at("solve_origin").as_str() == "construct");
  REQUIRE_FALSE(on.segs.empty());
  REQUIRE(path_eq(on.segs, off.segs));
}

// T3's tray with a box over its far half (y >= 82): the centre line at y = 80 runs 2 mm off the
// box, a lane at y = 61 runs 21 mm off it.
static Session half_buried(bool rev, std::string* sid, std::string* a, std::string* b) {
  Session s = fresh();
  bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {3200, 0, 0}, {-1, 0, 0}, sid, a, b);
  auto tray = [&] { add_prefer_box(s, {2800, 40, 40}, {1600, 80, 0}); };
  auto box = [&] {
    Xform xf;
    xf.t = {1600, 282, 0};
    REQUIRE(s.add_box({3000, 400, 400}, xf).ok);
  };
  if (!rev) {
    tray();
    box();
  } else {
    box();
    tray();
  }
  return s;
}

TEST_CASE("V-c lanes ride the clear side of a half-buried tray", "[vc]") {
  if (!require_occt("V-c lanes ride the clear side of a half-buried tray")) return;
  std::string sid, a, b;
  Session s = half_buried(false, &sid, &a, &b);
  auto r = run_construct(s, a, b, sid);
  warn_final("VC1", r);
  WARN("VC1 lane_why=" << r.lane_why << " la=" << r.n_lane_a << " lb=" << r.n_lane_b
                       << " lc=" << r.n_lane_cand);
  // The centre line gives no entry at either port; the lanes do.
  CHECK(r.n_entry_a == 0);
  CHECK(r.n_entry_b == 0);
  REQUIRE(r.lane_ran);
  CHECK(r.lane_why == "");
  CHECK(r.n_lane_a > 0);
  CHECK(r.n_lane_b > 0);
  REQUIRE_FALSE(r.finals.empty());
  CHECK(r.why == "");
  REQUIRE(r.finals[0].kind == "lane");
  for (auto& f : r.finals) {
    // Every final rides the tray below the box: its ride leg, a's entry to b's entry (pts 2 and 3),
    // crosses the middle in the clear strip y <= 82 - (rad - eps) = 70.05.
    REQUIRE(f.pts.size() == 6);
    const Vec3 va = f.pts[2], vb = f.pts[3];
    INFO("va " << va.x << " " << va.y << " " << va.z << " vb " << vb.x << " " << vb.y << " " << vb.z);
    CHECK(std::min(va.x, vb.x) < 1600);
    CHECK(std::max(va.x, vb.x) > 1600);
    CHECK((va.y > 59 && va.y < 70));
    CHECK((vb.y > 59 && vb.y < 70));
  }
  REQUIRE(ingest_ok(s, a, b, sid, r.finals[0].segs));

  // The same finals in the same order whatever the insertion order.
  std::string sid2, a2, b2;
  Session t = half_buried(true, &sid2, &a2, &b2);
  auto q = run_construct(t, a2, b2, sid2);
  REQUIRE(q.finals.size() == r.finals.size());
  for (size_t i = 0; i < r.finals.size(); ++i) {
    REQUIRE(pts_eq(q.finals[i].pts, r.finals[i].pts));
    REQUIRE(path_eq(q.finals[i].segs, r.finals[i].segs));
  }
}

TEST_CASE("V-c lanes run only when the centre line gives no final", "[vc]") {
  {
    // Out of bend reach: no lane enters either.
    auto s = fresh();
    std::string sid, a, b;
    bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {3200, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
    add_prefer_box(s, {2800, 40, 40}, {1600, 600, 0});
    auto r = run_construct(s, a, b, sid);
    CHECK(r.why == "no_entry_a");
    CHECK(r.lane_ran);
    CHECK(r.lane_why == "no_entry_a");
    CHECK(r.n_lane_a == 0);
    CHECK(r.finals.empty());
  }
  if (!require_occt("V-c lanes run only when the centre line gives no final")) return;
  {
    // T3: the centre line closes it.
    auto s = fresh();
    std::string sid, a, b;
    bind_ports(s, hv24(), {0, 0, 0}, {1, 0, 0}, {3200, 0, 0}, {-1, 0, 0}, &sid, &a, &b);
    add_prefer_box(s, {2800, 40, 40}, {1600, 80, 0});
    auto r = run_construct(s, a, b, sid);
    REQUIRE_FALSE(r.finals.empty());
    CHECK(r.finals[0].kind == "same");
    CHECK_FALSE(r.lane_ran);
  }
}

TEST_CASE("V-c corpus lanes close the offset pairs", "[vc]") {
  if (!require_occt("V-c corpus lanes close the offset pairs")) return;
  struct Row {
    const char* scene;
    const char* a;
    const char* b;
    const char* spec;
    int ea, eb;  // tier 1's entries on the centre line
  };
  const Row rows[] = {
      // The centre line runs beside equipment that buries the tray's far half.
      {"car_sedan_00", "p0", "p1", "s_hv_cable_20", 0, 0},
      // Equipment buries the tray's bottom.
      {"ship_ferry_05", "p2", "p3", "s_lv_signal_cable_12", 0, 0},
      // The centre line enters late (~555 mm > 550.1): only a deep lane enters in budget.
      {"ship_naval_14", "p0", "p1", "s_hv_cable_24", 12, 12},
  };
  for (const Row& row : rows) {
    const std::string path = std::string(OBRUSSA_BENCH_V1_DIR) + "/" + row.scene + ".obrussa";
    if (!std::filesystem::exists(path)) {
      if (env_on("OBRUSSA_REQUIRE_CORPUS")) FAIL("corpus required but missing: " << path);
      SKIP("corpus missing: " << path);
    }
    auto s = fresh();
    std::string err;
    REQUIRE(load_obrussa(&s, path, &err));
    REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + s.doc.rule_pack_id + ".json", &err));
    auto r = construct_entry(s.doc, s.pack, s.doc.ports.at(row.a), s.doc.ports.at(row.b),
                             s.doc.specs.at(row.spec));
    warn_final(row.scene, r);
    WARN(row.scene << " lane_why=" << r.lane_why << " la=" << r.n_lane_a << " lb=" << r.n_lane_b
                   << " lc=" << r.n_lane_cand);
    CHECK(r.n_entry_a == row.ea);
    CHECK(r.n_entry_b == row.eb);
    REQUIRE(r.lane_ran);
    REQUIRE_FALSE(r.finals.empty());
    REQUIRE(r.finals[0].kind == "lane");
    int ate_i = -1;
    for (int i = 0; i < static_cast<int>(r.finals.size()); ++i) {
      if (ingest_ok(s, row.a, row.b, row.spec, r.finals[static_cast<size_t>(i)].segs)) {
        ate_i = i;
        break;
      }
    }
    WARN(row.scene << " ingest_i=" << ate_i);
    REQUIRE(ate_i >= 0);
  }
}
