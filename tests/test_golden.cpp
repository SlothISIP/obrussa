#include "catch_amalgamated.hpp"
#include "obrussa/clip_bound.h"
#include "obrussa/session.h"
#include "obrussa/snap.h"
#include "obrussa/store.h"
#include "obrussa/ulid.h"
#include "obrussa/verifier.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/occupancy.h"
#include "obrussa/ipc.h"
#include "obrussa/geom.h"
#include "obrussa/solver.h"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <chrono>
#include <algorithm>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace obrussa;

#ifdef _WIN32
// A kernel server a test spawns ends with the test, also when a REQUIRE fails before its Quit:
// a server left running holds obrussa-kernel.exe open and the next build cannot link it.
struct ServerGuard {
  HANDLE h;
  ~ServerGuard() {
    if (WaitForSingleObject(h, 0) == WAIT_TIMEOUT) TerminateProcess(h, 1);
    CloseHandle(h);
  }
};
#endif

static std::string pack_path() { return std::string(OBRUSSA_PACKS_DIR) + "/automotive.v1.json"; }

// A development build without OCCT: skip. CI (OBRUSSA_REQUIRE_OCCT=1): no skipping → fail.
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
  s.r_min_mm = 5 * 6 + 6 / 2.0;  // k=5 shielded → R_cl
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

static void add_prefer_aabb(Session& s, Vec3 a, Vec3 b, double pad = 80) {
  double x0 = std::min(a.x, b.x) - pad, x1 = std::max(a.x, b.x) + pad;
  double y0 = std::min(a.y, b.y) - pad, y1 = std::max(a.y, b.y) + pad;
  double z0 = std::min(a.z, b.z) - pad, z1 = std::max(a.z, b.z) + pad;
  add_prefer_box(s, {x1 - x0, y1 - y0, z1 - z0},
                 {(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5});
}

static const Check* find_check(const VerifyResult& vr, const char* id) {
  for (auto& c : vr.checks)
    if (c.id == id) return &c;
  return nullptr;
}

static double run_length(const Document& d, const std::string& id) {
  double L = 0;
  for (auto& s : run_segments(d, id)) L += (s.b - s.a).length();
  return L;
}

static bool run_crosses_yz_disk(const Document& d, const std::string& id, double x, double y,
                                double z, double r) {
  const double r2 = r * r;
  for (auto& s : run_segments(d, id)) {
    if ((s.a.x - x) * (s.b.x - x) > 0) continue;
    double dx = s.b.x - s.a.x;
    double t = std::abs(dx) < 1e-12 ? 0.0 : (x - s.a.x) / dx;
    if (t < -1e-9 || t > 1.0 + 1e-9) continue;
    double py = s.a.y + t * (s.b.y - s.a.y);
    double pz = s.a.z + t * (s.b.z - s.a.z);
    double dy = py - y, dz = pz - z;
    if (dy * dy + dz * dz <= r2) return true;
  }
  return false;
}

TEST_CASE("M1 ULID survives save/load and undo") {
  auto s = fresh();
  auto box = s.add_box({10, 20, 30});
  REQUIRE(box.ok);
  REQUIRE(is_ulid(box.id));
  auto inst_id = box.id;
  auto body_id = box.extra.at("body_id").as_str();
  REQUIRE(is_ulid(body_id));

  std::filesystem::path tmp = std::filesystem::temp_directory_path() / "obrussa_m1.obrussa";
  std::string err;
  REQUIRE(save_obrussa(s, tmp.string(), &err));
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, tmp.string(), &err));
  REQUIRE(s2.doc.instances.count(inst_id) == 1);
  REQUIRE(s2.doc.instances.at(inst_id).body_id == body_id);
  REQUIRE(s2.doc.schema_ver == kSchemaVer);

  REQUIRE(s.undo().ok);
  REQUIRE(s.doc.instances.count(inst_id) == 0);
  REQUIRE(s.redo().ok);
  REQUIRE(s.doc.instances.count(inst_id) == 1);
}

// A run the verifier signed keeps the geometry it was signed on: the saved document carries every double (a run from the candidate
// pool has tangent points and arc centres that six significant digits move by up to 5e-3 mm, which C-SEGMENTS (gap 1e-6) and the
// arc checks then refuse after the reload).
TEST_CASE("SaveObrussa keeps every double of a segment") {
  auto s = fresh();
  Segment g;
  g.id = "SEG_EXACT";
  g.run_id = "RUN_EXACT";
  g.kind = SegmentKind::arc;
  g.a = {3060.4110016944364, 2850.1234567891234, 600.0000012345678};
  g.b = {3079.7343914320836, 2850.1234567891234, 600.5368989244369};
  g.arc_center = {3060.4110016944364, 3198.1234567891234, 600.0000012345678};
  g.radius = 348.00000012345;
  s.doc.segments[g.id] = g;

  std::filesystem::path tmp = std::filesystem::temp_directory_path() / "obrussa_exact.obrussa";
  std::string err;
  REQUIRE(save_obrussa(s, tmp.string(), &err));
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, tmp.string(), &err));
  REQUIRE(s2.doc.segments.count(g.id) == 1);
  const Segment& h = s2.doc.segments.at(g.id);
  CHECK(h.a.x == g.a.x);
  CHECK(h.a.y == g.a.y);
  CHECK(h.a.z == g.a.z);
  CHECK(h.b.x == g.b.x);
  CHECK(h.b.y == g.b.y);
  CHECK(h.b.z == g.b.z);
  CHECK(h.arc_center.x == g.arc_center.x);
  CHECK(h.arc_center.y == g.arc_center.y);
  CHECK(h.arc_center.z == g.arc_center.z);
  CHECK(h.radius == g.radius);
}

// The six significant digits were the stream default, not a decision: the journal (undo and redo are replayed from its text), the
// IPC answers the UI's replica is built from, and the worker snapshot all carry coordinates.
TEST_CASE("dump_json writes every double") {
  const double xs[] = {3060.4110016944364, 2850.1234567891234, 0.1 + 0.2, 1e-7, 123456789.12345679, -0.000123456789012345,
                       5.4321098765432109, 348.00000012345, 1.0 / 3.0};
  for (double x : xs) {
    std::string perr;
    const Json back = parse_json(dump_json(Json::number(x)), &perr);
    CHECK(perr.empty());
    CHECK(back.n == x);
  }
  CHECK(dump_json(Json::number(400)) == "400");
  CHECK(dump_json(Json::number(-2.5)) == "-2.5");
}

TEST_CASE("undo and redo restore every double of a transform") {
  auto s = fresh();
  Xform at, to;
  at.t = {1234.5678901234567, 87.654321098765432, 5.4321098765432109};
  to.t = {2000.1234567890123, -45.678901234567891, 7.7777777777777777};
  auto box = s.add_box({10, 20, 30}, at);
  REQUIRE(box.ok);
  REQUIRE(s.move_instance(box.id, to).ok);
  REQUIRE(s.undo().ok);
  CHECK(s.doc.instances.at(box.id).xform.t.x == at.t.x);
  CHECK(s.doc.instances.at(box.id).xform.t.y == at.t.y);
  CHECK(s.doc.instances.at(box.id).xform.t.z == at.t.z);
  REQUIRE(s.redo().ok);
  CHECK(s.doc.instances.at(box.id).xform.t.x == to.t.x);
  CHECK(s.doc.instances.at(box.id).xform.t.y == to.t.y);
  CHECK(s.doc.instances.at(box.id).xform.t.z == to.t.z);
}

// What the UI pulls after every command: DumpDoc through the IPC text, back into a Document.
TEST_CASE("DumpDoc answer text keeps every double of a transform") {
  auto s = fresh();
  Xform at;
  at.t = {1234.5678901234567, 87.654321098765432, 5.4321098765432109};
  auto box = s.add_box({10, 20, 30}, at);
  REQUIRE(box.ok);
  const auto d = s.apply("DumpDoc", Json::obj());
  REQUIRE(d.ok);
  std::string perr;
  const Json wire = parse_json(dump_json(d.extra.at("doc")), &perr);
  REQUIRE(perr.empty());
  const Document back = Document::from_json(wire, &perr);
  REQUIRE(back.instances.count(box.id) == 1);
  CHECK(back.instances.at(box.id).xform.t.x == at.t.x);
  CHECK(back.instances.at(box.id).xform.t.y == at.t.y);
  CHECK(back.instances.at(box.id).xform.t.z == at.t.z);
}

static Session verified_run_session(std::string* run_id) {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  *run_id = rec.id;
  return s;
}

// A file is judged against the pack it names. A session that holds another pack when the file is opened (the UI starts on
// automotive.v1, a ship document names marine.dnv.v1) must not stale a run whose own pack is unchanged.
TEST_CASE("LoadObrussa under another pack keeps the runs of the pack the file names") {
  std::string rid;
  auto s = verified_run_session(&rid);
  auto tmp = std::filesystem::temp_directory_path() / "obrussa_pack_named.obrussa";
  REQUIRE(save_obrussa(s, tmp.string(), nullptr));
  const std::string other_path = std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json";

  std::string err;
  Session cmd_open;  // the command the UI sends
  REQUIRE(cmd_open.load_pack_file(other_path, &err));
  REQUIRE(cmd_open.pack.hash != s.pack.hash);
  Json lp = Json::obj();
  lp.o["path"] = Json::str(tmp.string());
  REQUIRE(cmd_open.apply("LoadObrussa", lp).ok);
  CHECK(cmd_open.doc.runs.at(rid).status == RunStatus::verified);
  CHECK(cmd_open.pack.id == s.pack.id);
  CHECK(cmd_open.pack.hash == s.pack.hash);

  Session fn_open;  // the function the scene loaders call
  REQUIRE(fn_open.load_pack_file(other_path, &err));
  REQUIRE(load_obrussa(&fn_open, tmp.string(), &err));
  CHECK(fn_open.doc.runs.at(rid).status == RunStatus::verified);

  // the other direction: the named pack's hash is not the file's, so the run is stale whichever pack the session holds
  s.doc.rule_pack_hash = "deadbeef";
  auto bad = std::filesystem::temp_directory_path() / "obrussa_pack_named_bad.obrussa";
  REQUIRE(save_obrussa(s, bad.string(), nullptr));
  Session stale_open;
  REQUIRE(stale_open.load_pack_file(other_path, &err));
  Json lp2 = Json::obj();
  lp2.o["path"] = Json::str(bad.string());
  REQUIRE(stale_open.apply("LoadObrussa", lp2).ok);
  CHECK(stale_open.doc.runs.at(rid).status == RunStatus::stale);
}

// An install carries its packs beside the pack it started on (dist/packs); the source tree baked into OBRUSSA_PACKS_DIR is not there.
TEST_CASE("LoadObrussa takes the named pack from beside the active pack first") {
  std::string rid;
  auto s = verified_run_session(&rid);
  auto tmp = std::filesystem::temp_directory_path() / "obrussa_pack_beside.obrussa";
  REQUIRE(save_obrussa(s, tmp.string(), nullptr));

  const auto dir = std::filesystem::temp_directory_path() / "obrussa_pack_beside_dir";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto slurp = [](const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  };
  const auto put = [&](const char* name, const std::string& bytes) {
    std::ofstream f(dir / name, std::ios::binary);
    f << bytes;
  };
  put("marine.v1.json", slurp(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json"));
  // The same id with one number moved: another hash. (A copy that differs only in its notes or its white space
  // keeps the hash of the edition it names, Round EN.)
  std::string moved = slurp(pack_path());
  const std::string num = "\"redundancy_sep_mm\": 1000,";
  REQUIRE(moved.find(num) != std::string::npos);
  moved.replace(moved.find(num), num.size(), "\"redundancy_sep_mm\": 1001,");
  put("automotive.v1.json", moved);

  std::string err;
  Session beside;
  REQUIRE(beside.load_pack_file((dir / "marine.v1.json").string(), &err));
  Json lp = Json::obj();
  lp.o["path"] = Json::str(tmp.string());
  REQUIRE(beside.apply("LoadObrussa", lp).ok);
  CHECK(beside.pack.id == s.pack.id);
  CHECK(beside.pack_file == (dir / "automotive.v1.json").string());  // the copy beside, not the source tree's
  CHECK(beside.pack.hash != s.pack.hash);
  CHECK(beside.doc.runs.at(rid).status == RunStatus::stale);  // the file was saved under the source tree's bytes
}

TEST_CASE("G1 empty cable near-straight") {
  auto s = fresh();
  add_prefer_box(s, {1100, 40, 40}, {500, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.sys = SystemKind::lv_signal;
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.sys = SystemKind::lv_signal;
  b.spec_id = spec.id;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  auto rec = s.recommend_run(pa, pb, spec.id, 0);
  REQUIRE(rec.ok);
  auto& run = s.doc.runs.at(rec.id);
  REQUIRE(run.status == RunStatus::verified);
  double eu = 1000;
  REQUIRE(run_length(s.doc, rec.id) <= eu * 1.05);
  auto vr = verify_run(s.doc, s.pack, run);
  REQUIRE(vr.ok);
}

TEST_CASE("cable Cornu clothoid fit is curvature-linear and fail-closed") {
  std::vector<Segment> segs;
  REQUIRE(fit_line_arc({{0, 0, 0}, {1000, 0, 0}}, 33, &segs));
  REQUIRE(segs.size() == 1);
  REQUIRE(segs[0].kind == SegmentKind::line);

  // 90° with room: clothoid-in + arc + clothoid-out. A single R=r_min fillet fails this.
  const double rmin = 33;
  REQUIRE(fit_line_arc({{0, 0, 0}, {200, 0, 0}, {200, 200, 0}}, rmin, &segs));
  for (size_t i = 0; i + 1 < segs.size(); ++i)
    REQUIRE((segs[i].b - segs[i + 1].a).length() < 0.05);

  std::vector<double> Rs;
  for (auto& s : segs) {
    if (s.kind != SegmentKind::arc) continue;
    REQUIRE(s.radius + 1e-6 >= rmin);
    Rs.push_back(s.radius);
  }
  REQUIRE(Rs.size() >= 5);
  size_t imin = 0;
  for (size_t i = 1; i < Rs.size(); ++i)
    if (Rs[i] < Rs[imin]) imin = i;
  REQUIRE(imin > 0);
  REQUIRE(imin + 1 < Rs.size());
  for (size_t i = 0; i < imin; ++i) REQUIRE(Rs[i] > Rs[i + 1] + 1e-6);
  for (size_t i = imin; i + 1 < Rs.size(); ++i) REQUIRE(Rs[i] + 1e-6 < Rs[i + 1]);
  REQUIRE(Rs.front() > 2 * rmin);
  REQUIRE(Rs[imin] <= rmin * 1.05);

  // Entry arcs: κ = s/A² (A² = s R constant). Fillet has one R and no A.
  double s = 0, A2sum = 0;
  int nA = 0;
  for (size_t i = 0, ai = 0; i < segs.size() && ai < imin; ++i) {
    if (segs[i].kind != SegmentKind::arc) continue;
    double R = segs[i].radius;
    double ch = (segs[i].b - segs[i].a).length();
    double th = 2 * std::asin(std::min(1.0, ch / (2 * R)));
    double ds = R * th;
    double sm = s + 0.5 * ds;
    A2sum += sm * R;
    ++nA;
    s += ds;
    ++ai;
  }
  REQUIRE(nA >= 2);
  const double A2 = A2sum / nA;
  REQUIRE(A2 > rmin);
  s = 0;
  size_t aj = 0;
  for (size_t i = 0; i < segs.size() && aj < imin; ++i) {
    if (segs[i].kind != SegmentKind::arc) continue;
    double R = segs[i].radius;
    double ch = (segs[i].b - segs[i].a).length();
    double th = 2 * std::asin(std::min(1.0, ch / (2 * R)));
    double ds = R * th;
    double sm = s + 0.5 * ds;
    REQUIRE(std::abs(sm * R - A2) / A2 < 0.25);
    s += ds;
    ++aj;
  }

  REQUIRE_FALSE(fit_line_arc({{0, 0, 0}, {5, 0, 0}, {5, 5, 0}}, 33, &segs));
  REQUIRE(segs.empty());
}

TEST_CASE("G2 box obstacle detours without clash") {
  auto s = fresh();
  Xform xf;
  xf.t = {500, 0, 0};
  REQUIRE(s.add_box({60, 400, 400}, xf).ok);
  add_prefer_aabb(s, {0, 0, 0}, {1000, 0, 0}, 280);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  REQUIRE(run_length(s.doc, rec.id) > 1000.0);  // must detour
  REQUIRE(verify_run(s.doc, s.pack, s.doc.runs.at(rec.id)).ok);
}

TEST_CASE("G3 door narrower than OD → NO_PATH") {
  auto s = fresh();
  // Spec G3: 4 mm door in an enclosed corridor. OD=6 cannot pass. Enclosure
  // blocks walking around the partition AABB (boxing the start is not G3).
  auto wall = [&](Vec3 size, Vec3 t) {
    Xform xf;
    xf.t = t;
    REQUIRE(s.add_box(size, xf).ok);
  };
  wall({620, 100, 10}, {300, 0, -45});
  wall({620, 100, 10}, {300, 0, 45});
  wall({620, 10, 100}, {300, -45, 0});
  wall({620, 10, 100}, {300, 45, 0});
  wall({10, 100, 100}, {-5, 0, 0});
  wall({10, 100, 100}, {605, 0, 0});
  wall({10, 38, 80}, {300, -21, 0});
  wall({10, 38, 80}, {300, 21, 0});
  wall({10, 4, 38}, {300, 0, -21});
  wall({10, 4, 38}, {300, 0, 21});
  auto spec = s.add_spec(cable_spec());
  const Spec& sp = s.doc.specs.at(spec.id);
  Occupancy g = build_occupancy(s.doc, s.pack, sp, sp.sys, {80, 0, 0}, {520, 0, 0});
  int sx, sy, sz, hx, hy, hz, gx, gy, gz;
  REQUIRE(g.world_to_cell({80, 0, 0}, &sx, &sy, &sz));
  REQUIRE_FALSE(g.is_blocked(sx, sy, sz));
  REQUIRE(g.world_to_cell({520, 0, 0}, &gx, &gy, &gz));
  REQUIRE_FALSE(g.is_blocked(gx, gy, gz));
  REQUIRE(g.world_to_cell({300, 0, 0}, &hx, &hy, &hz));
  REQUIRE(g.is_blocked(hx, hy, hz));
  Port a, b;
  a.p_local = {80, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {520, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE_FALSE(rec.ok);
  REQUIRE((rec.code == "NO_PATH" || rec.code == "START_BLOCKED" || rec.code == "GOAL_BLOCKED"));
  REQUIRE(s.doc.runs.empty());
}

TEST_CASE("G4 hv then water surface clearance") {
  auto s = fresh();
  add_prefer_box(s, {900, 40, 40}, {400, 0, 0});
  add_prefer_box(s, {900, 40, 40}, {400, 250, 0});
  Spec hv;
  hv.od_mm = 10;
  hv.r_min_mm = 8 * 10 + 5;
  hv.sys = SystemKind::hv;
  hv.solver = SolverKind::cable;
  Spec water;
  water.od_mm = 20;
  water.r_min_mm = 40;
  water.sys = SystemKind::water_potable;
  water.solver = SolverKind::pipe;
  water.slope_min = 0;
  auto hid = s.add_spec(hv).id;
  auto wid = s.add_spec(water).id;
  Port ha, hb, wa, wb;
  ha.p_local = {0, 0, 0};
  ha.axis_local = {1, 0, 0};
  ha.sys = SystemKind::hv;
  ha.spec_id = hid;
  hb.p_local = {800, 0, 0};
  hb.axis_local = {-1, 0, 0};
  hb.sys = SystemKind::hv;
  hb.spec_id = hid;
  wa.p_local = {0, 250, 0};
  wa.axis_local = {1, 0, 0};
  wa.sys = SystemKind::water_potable;
  wa.spec_id = wid;
  wb.p_local = {800, 250, 0};
  wb.axis_local = {-1, 0, 0};
  wb.sys = SystemKind::water_potable;
  wb.spec_id = wid;
  auto rh = s.recommend_run(s.define_port(ha).id, s.define_port(hb).id, hid, 0);
  REQUIRE(rh.ok);
  auto rw = s.recommend_run(s.define_port(wa).id, s.define_port(wb).id, wid, 0);
  REQUIRE(rw.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(rw.id));
  REQUIRE(vr.ok);
  bool saw_seg = false;
  for (auto& c : vr.checks) {
    if (c.id == "C-SEG") {
      saw_seg = true;
      REQUIRE(c.meas + 1e-6 >= 200.0 - s.pack.eps_mm);
    }
  }
  REQUIRE(saw_seg);
}

TEST_CASE("G5 waste slope") {
  auto s = fresh();
  Spec w;
  w.od_mm = 25;
  w.r_min_mm = 40;
  w.sys = SystemKind::water_waste;
  w.solver = SolverKind::pipe;
  w.slope_min = 0.02;
  auto sid = s.add_spec(w).id;
  Port a, b;
  a.p_local = {0, 0, 200};
  a.axis_local = {1, 0, 0};
  a.sys = SystemKind::water_waste;
  a.spec_id = sid;
  b.p_local = {500, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.sys = SystemKind::water_waste;
  b.spec_id = sid;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(rec.id));
  REQUIRE(vr.ok);
  int n_slope = 0;
  for (auto& c : vr.checks) {
    if (c.id != "C-SLOPE") continue;
    ++n_slope;
    REQUIRE(c.pass);
    REQUIRE(c.meas + 1e-6 >= 0.02);
  }
  REQUIRE(n_slope >= 1);
}

TEST_CASE("G6 pipe straight then ortho") {
  auto s = fresh();
  Spec p;
  p.od_mm = 20;
  p.r_min_mm = 30;
  p.sys = SystemKind::water_potable;
  p.solver = SolverKind::pipe;
  auto sid = s.add_spec(p).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = Vec3{1.0, 1.0, 0.0}.normalized();
  a.sys = SystemKind::water_potable;
  a.spec_id = sid;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.sys = SystemKind::water_potable;
  b.spec_id = sid;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(rec.id));
  REQUIRE(vr.ok);
  bool straight = false, ortho = true;
  for (auto& c : vr.checks) {
    if (c.id == "C-STRAIGHT") {
      straight = c.pass;
    }
    if (c.id == "C-ORTHO") ortho = ortho && c.pass;
  }
  REQUIRE(straight);
  REQUIRE(ortho);
}

TEST_CASE("G7 determinism 100x") {
  auto s = fresh();
  add_prefer_box(s, {1100, 40, 40}, {500, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  auto first = s.recommend_run(pa, pb, spec.id, 0);
  REQUIRE(first.ok);
  auto h = path_hash(s.doc, first.id);
  for (int i = 0; i < 99; ++i) {
    Session t = fresh();
    add_prefer_box(t, {1100, 40, 40}, {500, 0, 0});
    auto sid = t.add_spec(cable_spec()).id;
    Port a2 = a, b2 = b;
    a2.spec_id = sid;
    b2.spec_id = sid;
    auto r = t.recommend_run(t.define_port(a2).id, t.define_port(b2).id, sid, 0);
    REQUIRE(r.ok);
    REQUIRE(path_hash(t.doc, r.id) == h);
  }
}

TEST_CASE("G8 envelope move marks stale") {
  auto s = fresh();
  Xform xf;
  xf.t = {2000, 0, 0};  // off the path
  auto box = s.add_box({50, 50, 50}, xf);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  Xform xf2 = xf;
  xf2.t.x += 10;
  REQUIRE(s.move_instance(box.id, xf2).ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::stale);
  auto c = s.commit_run(rec.id);
  REQUIRE_FALSE(c.ok);
}

TEST_CASE("G9 illegal sketch is fail-closed") {
  auto s = fresh();
  Xform xf;
  xf.t = {200, 0, 0};
  REQUIRE(s.add_box({80, 80, 80}, xf).ok);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  auto sk = s.sketch_run(pa, pb, spec.id, {{0, 0, 0}, {400, 0, 0}});
  REQUIRE(sk.ok);
  REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::draft);
  auto c = s.commit_run(sk.id);
  REQUIRE_FALSE(c.ok);
  REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::draft);
}

TEST_CASE("primitive box B-Rep C-CLASH and PlaceInstance") {
  if (!require_occt("primitive box B-Rep C-CLASH and PlaceInstance")) return;
  auto s = fresh();
  Xform xf;
  xf.t = {200, 0, 0};
  auto box = s.add_box({80, 80, 80}, xf);
  REQUIRE(box.ok);
  auto body = box.extra.at("body_id").as_str();
  REQUIRE(s.doc.brep.count(body) == 1);
  REQUIRE_FALSE(s.doc.brep.at(body).empty());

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
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  REQUIRE_FALSE(vr.ok);
  bool clash = false;
  for (auto& c : vr.checks)
    if (c.id == "C-CLASH" && !c.pass) clash = true;
  REQUIRE(clash);

  Xform xf2;
  xf2.t = {200, 400, 0};
  auto inst2 = s.place_instance(body, xf2);
  REQUIRE(inst2.ok);
  REQUIRE(s.doc.instances.size() == 2);
  REQUIRE(s.doc.bodies.size() == 1);
  REQUIRE(s.doc.instances.at(inst2.id).body_id == body);
}

TEST_CASE("Delete refuses dangling and journals") {
  auto s = fresh();
  auto box = s.add_box({40, 40, 40});
  REQUIRE(box.ok);
  auto spec = s.add_spec(cable_spec());
  Port p;
  p.instance_id = box.id;
  p.p_local = {0, 0, 0};
  p.axis_local = {1, 0, 0};
  p.spec_id = spec.id;
  auto pid = s.define_port(p).id;
  auto di = s.delete_entity(box.id);
  REQUIRE_FALSE(di.ok);
  REQUIRE(di.code == "DANGLING");
  REQUIRE(s.doc.instances.count(box.id) == 1);

  Port q;
  q.p_local = {400, 0, 0};
  q.axis_local = {-1, 0, 0};
  q.spec_id = spec.id;
  auto qid = s.define_port(q).id;
  auto sk = s.sketch_run(pid, qid, spec.id, {{0, 0, 0}, {400, 0, 0}});
  REQUIRE(sk.ok);
  auto dp = s.delete_entity(pid);
  REQUIRE_FALSE(dp.ok);
  REQUIRE(dp.code == "DANGLING");

  Json j = Json::obj();
  j.o["id"] = Json::str(sk.id);
  auto dr = s.apply("Delete", j);
  REQUIRE(dr.ok);
  REQUIRE(s.doc.runs.count(sk.id) == 0);
  REQUIRE(s.doc.segments.empty());
  REQUIRE(s.delete_entity(pid).ok);
  REQUIRE(s.doc.ports.count(pid) == 0);
  REQUIRE(s.delete_entity(box.id).ok);
  REQUIRE(s.doc.instances.empty());
  REQUIRE(s.doc.bodies.empty());
  REQUIRE(s.undo().ok);
  REQUIRE(s.doc.instances.count(box.id) == 1);
}

TEST_CASE("AddCyl SetCorridor MeasureDist ClashQuery") {
  auto s = fresh();
  REQUIRE_FALSE(s.add_cyl(0, 80).ok);
  Xform xf;
  auto cyl = s.add_cyl(20, 80, xf);
  REQUIRE(cyl.ok);
  auto body = cyl.extra.at("body_id").as_str();
  REQUIRE(s.doc.bodies.at(body).cyl_r == 20);
  REQUIRE(s.doc.bodies.at(body).box_size.z == 80);
  if (occ_available()) REQUIRE_FALSE(s.doc.brep.at(body).empty());

  Xform xa, xb;
  xa.t = {0, 0, 0};
  xb.t = {200, 0, 0};
  auto ia = s.add_box({80, 80, 80}, xa).id;
  auto ib = s.add_box({80, 80, 80}, xb).id;
  auto md = s.measure_dist(ia, ib);
  REQUIRE(md.ok);
  REQUIRE(md.extra.at("meas").as_num() > 100);
  REQUIRE(md.extra.at("meas").as_num() < 140);

  Json jm = Json::obj();
  jm.o["a"] = Json::str(ia);
  jm.o["b"] = Json::str(ib);
  REQUIRE(s.apply("MeasureDist", jm).ok);

  Xform xo;
  xo.t = {10, 0, 0};
  auto ic = s.add_box({80, 80, 80}, xo).id;
  auto cq = s.clash_query({ia}, {ic}, 0);
  REQUIRE(cq.ok);
  REQUIRE(cq.extra.at("n_clash").as_num() >= 1);

  auto vs = s.clash_query({ia}, {}, 0);
  REQUIRE(vs.ok);
  REQUIRE(vs.extra.at("n_clash").as_num() >= 1);

  REQUIRE(s.set_corridor(ia, true, 0.4).ok);
  REQUIRE(s.doc.corridors.size() == 1);
  REQUIRE(s.set_corridor(ia, false, 0.4).ok);
  REQUIRE(s.doc.corridors.size() == 1);
  REQUIRE_FALSE(s.doc.corridors.begin()->second.prefer);
  Json jc = Json::obj();
  jc.o["solid"] = Json::str(ia);
  jc.o["prefer"] = Json::str("forbid");
  REQUIRE(s.apply("SetCorridor", jc).ok);
  REQUIRE(s.doc.corridors.size() == 1);
}

TEST_CASE("G10 generated STEP load", "[g10][.]") {
  if (!require_occt("G10 generated STEP load")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_g10.step").string();
  std::string err;
  REQUIRE(write_compound_step(step, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  auto t0 = std::chrono::steady_clock::now();
  auto o = s.apply("ImportStep", j);
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  INFO(o.code << " " << o.error << " load_s=" << load_s << " n_face=" << o.extra.at("n_face").as_num());
  REQUIRE(o.ok);
  const int nbox = kG10GridNx * kG10GridNy * kG10GridNz;
  REQUIRE(s.doc.instances.size() >= static_cast<size_t>(nbox));
  REQUIRE(s.doc.brep.size() >= static_cast<size_t>(nbox));
  int faces = count_doc_faces(s.doc);
  size_t nidx = 0;
  for (auto& kv : s.doc.instances) {
    REQUIRE(s.doc.tess.count(kv.first) == 1);
    REQUIRE(s.doc.tess.at(kv.first).idx.size() >= 12);
    nidx += s.doc.tess.at(kv.first).idx.size();
  }
  const size_t ntri = nidx / 3;
  WARN("G10 load_s=" << load_s << " n_face=" << faces << " n_inst=" << s.doc.instances.size()
                     << " n_tri=" << ntri);
  REQUIRE(faces >= kG10FaceMin);
  REQUIRE(load_s < 15.0);
  REQUIRE(nidx >= static_cast<size_t>(nbox) * 12);
  REQUIRE(ntri <= 5000000);

  const double hy = kCompartmentWallYZ * 0.5, hz = hy;
  const Vec3 hole{kCompartmentWallX * 0.5, hy, hz};
  bool aabb_eats = false;
  for (auto& kv : s.doc.instances) {
    Aabb b = instance_aabb(s.doc, kv.second);
    if (hole.x >= b.mn.x && hole.x <= b.mx.x && hole.y >= b.mn.y && hole.y <= b.mx.y &&
        hole.z >= b.mn.z && hole.z <= b.mx.z)
      aabb_eats = true;
  }
  REQUIRE(aabb_eats);

  auto spec_id = s.add_spec(cable_spec()).id;
  const Spec& spec = s.doc.specs.at(spec_id);
  Occupancy g = build_occupancy(s.doc, s.pack, spec, spec.sys, {-20, hy, hz},
                               {kCompartmentWallX + 20, hy, hz});
  const long long cells = static_cast<long long>(g.nx) * g.ny * g.nz;
  WARN("G10 occupancy cells=" << cells << " cell_mm=" << g.cell << " cap=" << occupancy_cell_cap());
  REQUIRE(cells <= occupancy_cell_cap());
  int cx, cy, cz;
  REQUIRE(g.world_to_cell(hole, &cx, &cy, &cz));
  REQUIRE_FALSE(g.is_blocked(cx, cy, cz));

  Port a, b;
  a.p_local = {-20, hy, hz};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec_id;
  b.p_local = {kCompartmentWallX + 20, hy, hz};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec_id;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  std::vector<double> rec_s;
  rec_s.reserve(10);
  std::string last_id;
  for (int i = 0; i < 10; ++i) {
    if (!last_id.empty()) REQUIRE(s.delete_entity(last_id).ok);
    auto t1 = std::chrono::steady_clock::now();
    auto rec = s.recommend_run(pa, pb, spec_id, 0);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    INFO(rec.code << " " << rec.error << " rec_s=" << sec);
    REQUIRE(rec.ok);
    REQUIRE(sec < 8.0);
    rec_s.push_back(sec);
    last_id = rec.id;
  }
  REQUIRE(s.doc.runs.at(last_id).status == RunStatus::verified);
  REQUIRE(verify_run(s.doc, s.pack, s.doc.runs.at(last_id)).ok);
  REQUIRE(run_crosses_yz_disk(s.doc, last_id, hole.x, hole.y, hole.z,
                              kCompartmentHoleR - spec.od_mm));
  std::sort(rec_s.begin(), rec_s.end());
  double p95 = rec_s[static_cast<size_t>(std::ceil(0.95 * rec_s.size()) - 1)];
  WARN("G10 A-B n=" << rec_s.size() << " min=" << rec_s.front() << " p95=" << p95
                    << " max=" << rec_s.back());
  REQUIRE(p95 <= 3.0);
}

TEST_CASE("G10 ImportStep load p95", "[g10][.]") {
  if (!require_occt("G10 ImportStep load p95")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_g10_p95.step").string();
  std::string err;
  REQUIRE(write_compound_step(step, &err));
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  std::vector<double> load_s;
  load_s.reserve(10);
  int faces = 0;
  for (int i = 0; i < 10; ++i) {
    auto s = fresh();
    auto t0 = std::chrono::steady_clock::now();
    auto o = s.apply("ImportStep", j);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    INFO("i=" << i << " " << o.code << " " << o.error << " load_s=" << sec
              << " n_face=" << o.extra.at("n_face").as_num());
    REQUIRE(o.ok);
    faces = count_doc_faces(s.doc);
    REQUIRE(faces >= kG10FaceMin);
    load_s.push_back(sec);
  }
  std::sort(load_s.begin(), load_s.end());
  const double p95 = load_s[static_cast<size_t>(std::ceil(0.95 * load_s.size()) - 1)];
  WARN("G10 load n=" << load_s.size() << " min=" << load_s.front() << " p50=" << load_s[4]
                     << " p95=" << p95 << " max=" << load_s.back() << " n_face=" << faces);
  for (size_t i = 0; i < load_s.size(); ++i)
    WARN("G10 load[" << i << "]=" << load_s[i]);
  REQUIRE(load_s.size() >= 10);
  REQUIRE(p95 <= 15.0);
  REQUIRE(faces >= kG10FaceMin);
}

TEST_CASE("imported STEP hole occupancy and fail-closed RecommendRun") {
  if (!require_occt("imported STEP hole occupancy and fail-closed RecommendRun")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_holed.step").string();
  std::string err;
  REQUIRE(write_holed_box_step(step, &err));

  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  auto o = s.apply("ImportStep", j);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  REQUIRE(s.doc.instances.size() == 1);
  REQUIRE(s.doc.brep.size() == 1);

  const double mid = kHoledBoxWid * 0.5;
  const Vec3 hole{kHoledBoxLen * 0.5, mid, mid};
  Aabb box = instance_aabb(s.doc, s.doc.instances.begin()->second);
  REQUIRE(hole.x >= box.mn.x);
  REQUIRE(hole.x <= box.mx.x);
  REQUIRE(hole.y >= box.mn.y);
  REQUIRE(hole.y <= box.mx.y);
  REQUIRE(hole.z >= box.mn.z);
  REQUIRE(hole.z <= box.mx.z);

  auto spec_id = s.add_spec(cable_spec()).id;
  const Spec& spec = s.doc.specs.at(spec_id);
  Occupancy g = build_occupancy(s.doc, s.pack, spec, spec.sys, {-30, mid, mid},
                               {kHoledBoxLen + 30, mid, mid});
  int cx, cy, cz;
  REQUIRE(g.world_to_cell(hole, &cx, &cy, &cz));
  REQUIRE_FALSE(g.is_blocked(cx, cy, cz));
  Vec3 wall{kHoledBoxLen * 0.5, 8, mid};
  int wx, wy, wz;
  REQUIRE(g.world_to_cell(wall, &wx, &wy, &wz));
  REQUIRE(g.is_blocked(wx, wy, wz));

  Port a, b;
  a.p_local = {-30, mid, mid};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec_id;
  b.p_local = {kHoledBoxLen + 30, mid, mid};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec_id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec_id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  REQUIRE(verify_run(s.doc, s.pack, s.doc.runs.at(rec.id)).ok);
  REQUIRE(run_crosses_yz_disk(s.doc, rec.id, hole.x, hole.y, hole.z,
                              kHoledBoxHoleR - spec.od_mm));

  {
    auto s2 = fresh();
    Json j2 = Json::obj();
    j2.o["path"] = Json::str(step);
    REQUIRE(s2.apply("ImportStep", j2).ok);
    auto spec2 = s2.add_spec(cable_spec());
    Port wa, wb;
    wa.p_local = {-20, 8, mid};
    wa.axis_local = {1, 0, 0};
    wa.spec_id = spec2.id;
    wb.p_local = {kHoledBoxLen + 20, 8, mid};
    wb.axis_local = {-1, 0, 0};
    wb.spec_id = spec2.id;
    auto sk = s2.sketch_run(s2.define_port(wa).id, s2.define_port(wb).id, spec2.id,
                            {{-20, 8, mid}, {kHoledBoxLen + 20, 8, mid}});
    REQUIRE(sk.ok);
    auto vr = verify_run(s2.doc, s2.pack, s2.doc.runs.at(sk.id));
    REQUIRE_FALSE(vr.ok);
    REQUIRE_FALSE(s2.commit_run(sk.id).ok);
    REQUIRE(s2.doc.runs.at(sk.id).status == RunStatus::draft);
  }

  {
    auto solid = (std::filesystem::temp_directory_path() / "obrussa_enclose.step").string();
    REQUIRE(write_box_step(solid, {80, 80, 80}, &err));
    auto s3 = fresh();
    Json j3 = Json::obj();
    j3.o["path"] = Json::str(solid);
    REQUIRE(s3.apply("ImportStep", j3).ok);
    auto spec3 = s3.add_spec(cable_spec());
    Port ia, ib;
    ia.p_local = {40, 40, 40};
    ia.axis_local = {1, 0, 0};
    ia.spec_id = spec3.id;
    ib.p_local = {200, 40, 40};
    ib.axis_local = {-1, 0, 0};
    ib.spec_id = spec3.id;
    auto rec3 = s3.recommend_run(s3.define_port(ia).id, s3.define_port(ib).id, spec3.id, 0);
    REQUIRE_FALSE(rec3.ok);
    REQUIRE((rec3.code == "NO_PATH" || rec3.code == "START_BLOCKED" || rec3.code == "GOAL_BLOCKED" ||
             rec3.code == "TIMEOUT"));
    REQUIRE(s3.doc.runs.empty());
  }
}

TEST_CASE("OCCT sweep solid on RecommendRun") {
  if (!require_occt("OCCT sweep solid on RecommendRun")) return;
  auto s = fresh();
  add_prefer_box(s, {1100, 40, 40}, {500, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.brep.count(rec.id) == 1);
  REQUIRE_FALSE(s.doc.brep.at(rec.id).empty());
  REQUIRE(s.doc.tess.at(rec.id).idx.size() >= 36);
  auto tmp = std::filesystem::temp_directory_path() / "obrussa_sweep.obrussa";
  std::string err;
  REQUIRE(save_obrussa(s, tmp.string(), &err));
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, tmp.string(), &err));
  REQUIRE(s2.doc.brep.count(rec.id) == 1);
  REQUIRE(s2.doc.tess.at(rec.id).idx.size() >= 36);
}

TEST_CASE("OCCT STEP box import has B-Rep tess") {
  if (!require_occt("OCCT STEP box import has B-Rep tess")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_occt_box.step").string();
  std::string err;
  REQUIRE(write_box_step(step, {80, 40, 20}, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  auto o = s.apply("ImportStep", j);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  REQUIRE(s.doc.instances.size() == 1);
  REQUIRE(s.doc.brep.size() == 1);
  auto iid = s.doc.instances.begin()->first;
  REQUIRE(s.doc.tess.count(iid) == 1);
  REQUIRE(s.doc.tess.at(iid).idx.size() >= 36);
  auto tmp = std::filesystem::temp_directory_path() / "obrussa_occt.obrussa";
  REQUIRE(save_obrussa(s, tmp.string(), &err));
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, tmp.string(), &err));
  REQUIRE(s2.doc.brep.size() == 1);
  REQUIRE(s2.doc.tess.at(s2.doc.instances.begin()->first).idx.size() >= 36);
}

TEST_CASE("OCCT BRepExtrema C-CLASH on imported STEP") {
  if (!require_occt("OCCT BRepExtrema C-CLASH on imported STEP")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_extrema_box.step").string();
  std::string err;
  REQUIRE(write_box_step(step, {80, 40, 20}, &err));

  auto imported = [&]() {
    auto s = fresh();
    Json j = Json::obj();
    j.o["path"] = Json::str(step);
    auto o = s.apply("ImportStep", j);
    REQUIRE(o.ok);
    REQUIRE(s.doc.brep.size() == 1);
    return s;
  };

  {
    auto s = imported();
    auto spec = s.add_spec(cable_spec());
    Port a, b;
    a.p_local = {-20, 20, 10};
    a.axis_local = {1, 0, 0};
    a.spec_id = spec.id;
    b.p_local = {100, 20, 10};
    b.axis_local = {-1, 0, 0};
    b.spec_id = spec.id;
    auto pa = s.define_port(a).id;
    auto pb = s.define_port(b).id;
    auto sk = s.sketch_run(pa, pb, spec.id, {{-20, 20, 10}, {100, 20, 10}});
    REQUIRE(sk.ok);
    auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
    REQUIRE_FALSE(vr.ok);
    bool clash = false;
    for (auto& c : vr.checks)
      if (c.id == "C-CLASH" && !c.pass) clash = true;
    REQUIRE(clash);
    auto cmt = s.commit_run(sk.id);
    REQUIRE_FALSE(cmt.ok);
    REQUIRE(cmt.code == "C-CLASH");
    REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::draft);
  }

  {
    auto s = imported();
    auto spec = s.add_spec(cable_spec());
    Port a, b;
    a.p_local = {-20, 200, 10};
    a.axis_local = {1, 0, 0};
    a.spec_id = spec.id;
    b.p_local = {100, 200, 10};
    b.axis_local = {-1, 0, 0};
    b.spec_id = spec.id;
    auto pa = s.define_port(a).id;
    auto pb = s.define_port(b).id;
    auto sk = s.sketch_run(pa, pb, spec.id, {{-20, 200, 10}, {100, 200, 10}});
    REQUIRE(sk.ok);
    auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
    REQUIRE(vr.ok);
    REQUIRE(s.commit_run(sk.id).ok);
    REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::verified);
  }
}

TEST_CASE("prefer corridor millicost punches cheaper tunnel") {
  auto s = fresh();
  Xform wall;
  wall.t = {500, 0, 0};
  REQUIRE(s.add_box({60, 400, 400}, wall).ok);
  Xform bypass;
  bypass.t = {500, 125, 0};
  auto cid = s.add_box({1100, 300, 80}, bypass).id;
  REQUIRE(s.set_corridor(cid, true, 0.4).ok);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  bool through = false;
  for (auto& seg : run_segments(s.doc, rec.id)) {
    Vec3 m = (seg.a + seg.b) * 0.5;
    if (std::abs(m.x - 500) < 80 && std::abs(m.y - 250) < 80) through = true;
  }
  REQUIRE(through);
}

TEST_CASE("prefer millicost uses solid occupancy not AABB") {
  auto s = fresh();
  auto cid = s.add_cyl(40, 80).id;
  REQUIRE(s.set_corridor(cid, true, 0.4).ok);
  auto spec_id = s.add_spec(cable_spec()).id;
  const Spec& spec = s.doc.specs.at(spec_id);
  Occupancy g = build_occupancy(s.doc, s.pack, spec, spec.sys, {-50, -50, -50}, {50, 50, 50});
  int cx, cy, cz;
  REQUIRE(g.world_to_cell({0, 0, 0}, &cx, &cy, &cz));
  REQUIRE(g.cost_at(cx, cy, cz) < 0.5);
  int ax, ay, az;
  REQUIRE(g.world_to_cell({39, 39, 0}, &ax, &ay, &az));
  REQUIRE(g.cost_at(ax, ay, az) > 0.9);
}

TEST_CASE("prefer millicost walks AABB corner outside blocked solid") {
  if (!require_occt("prefer millicost walks AABB corner outside blocked solid")) return;
  auto s = fresh();
  auto forbid = s.add_cyl(40, 80).id;
  REQUIRE(s.set_corridor(forbid, false, 1.0).ok);
  Xform pf;
  pf.t = {0, 200, 0};
  auto pref = s.add_cyl(40, 80, pf).id;
  REQUIRE(s.set_corridor(pref, true, 0.4).ok);
  auto spec_id = s.add_spec(cable_spec()).id;
  const Spec& spec = s.doc.specs.at(spec_id);
  Occupancy g = build_occupancy(s.doc, s.pack, spec, spec.sys, {-150, -50, -50}, {150, 250, 50});
  int cx, cy, cz;
  REQUIRE(g.world_to_cell({0, 0, 0}, &cx, &cy, &cz));
  REQUIRE(g.is_blocked(cx, cy, cz));
  int ax, ay, az;
  REQUIRE(g.world_to_cell({39, 39, 0}, &ax, &ay, &az));
  REQUIRE_FALSE(g.is_blocked(ax, ay, az));
  int pcx, pcy, pcz;
  REQUIRE(g.world_to_cell({0, 200, 0}, &pcx, &pcy, &pcz));
  REQUIRE(g.cost_at(pcx, pcy, pcz) < 0.5);
  int pax, pay, paz;
  REQUIRE(g.world_to_cell({39, 239, 0}, &pax, &pay, &paz));
  REQUIRE(g.cost_at(pax, pay, paz) > 0.9);
  Port a, b;
  a.p_local = {-150, 39, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec_id;
  b.p_local = {150, 39, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec_id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec_id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  bool through_corner = false, through_core = false;
  for (auto& seg : run_segments(s.doc, rec.id)) {
    for (int i = 0; i <= 16; ++i) {
      double t = i / 16.0;
      Vec3 p = seg.a + (seg.b - seg.a) * t;
      if (std::abs(p.x) < 45 && std::abs(p.y - 39) < 25 && std::abs(p.z) < 25) through_corner = true;
      if (std::hypot(p.x, p.y) < 20 && std::abs(p.z) < 20) through_core = true;
    }
  }
  REQUIRE(through_corner);
  REQUIRE_FALSE(through_core);
}

// Shell of two rooms (a closed passage as in G3) + a prefer tray at the ceiling. With penetration: bulkhead hole + sleeve.
static void tray_two_rooms(Session& s, bool penetration) {
  auto box = [&](Vec3 size, Vec3 t) {
    Xform xf;
    xf.t = t;
    REQUIRE(s.add_box(size, xf).ok);
  };
  box({620, 100, 10}, {300, 0, -45});
  box({620, 100, 10}, {300, 0, 45});
  box({620, 10, 100}, {300, -45, 0});
  box({620, 10, 100}, {300, 45, 0});
  box({10, 100, 100}, {-5, 0, 0});
  box({10, 100, 100}, {605, 0, 0});
  if (penetration) {
    box({10, 12, 80}, {300, -34, 0});
    box({10, 12, 80}, {300, 34, 0});
    box({10, 56, 12}, {300, 0, -34});
    box({10, 56, 12}, {300, 0, 34});
  } else {
    box({10, 100, 100}, {300, 0, 0});
  }
  Xform ta;
  ta.t = {155, 0, 0};
  auto tray_a = s.add_box({230, 20, 16}, ta).id;
  REQUIRE(s.set_corridor(tray_a, true, 0.4).ok);
  Xform tb;
  tb.t = {445, 0, 0};
  auto tray_b = s.add_box({230, 20, 16}, tb).id;
  REQUIRE(s.set_corridor(tray_b, true, 0.4).ok);
  if (penetration) {
    Xform sl;
    sl.t = {300, 0, 0};
    auto sleeve = s.add_box({16, 40, 40}, sl).id;
    REQUIRE(s.set_corridor(sleeve, true, 0.4).ok);
  }
}

TEST_CASE("tray network RecommendRun through bulkhead penetration") {
  auto s = fresh();
  tray_two_rooms(s, true);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {80, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {520, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  const Spec& sp = s.doc.specs.at(spec.id);
  Occupancy g = build_occupancy(s.doc, s.pack, sp, sp.sys, {80, -40, -40}, {520, 40, 40});
  int hx, hy, hz, wx, wy, wz;
  REQUIRE(g.world_to_cell({300, 0, 0}, &hx, &hy, &hz));
  REQUIRE_FALSE(g.is_blocked(hx, hy, hz));
  REQUIRE(g.cost_at(hx, hy, hz) < 0.5);
  REQUIRE(g.world_to_cell({300, 34, 0}, &wx, &wy, &wz));
  REQUIRE(g.is_blocked(wx, wy, wz));
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  auto rec = s.recommend_run(pa, pb, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  REQUIRE(run_crosses_yz_disk(s.doc, rec.id, 300, 0, 0, 20));
  auto sk = s.sketch_run(pa, pb, spec.id, {{80, 32, 0}, {520, 32, 0}});
  REQUIRE(sk.ok);
  REQUIRE_FALSE(verify_run(s.doc, s.pack, s.doc.runs.at(sk.id)).ok);
  REQUIRE_FALSE(s.commit_run(sk.id).ok);
}

TEST_CASE("tray network without penetration → NO_PATH") {
  auto s = fresh();
  tray_two_rooms(s, false);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {80, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {520, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE_FALSE(rec.ok);
  REQUIRE((rec.code == "NO_PATH" || rec.code == "START_BLOCKED" || rec.code == "GOAL_BLOCKED"));
  REQUIRE(s.doc.runs.empty());
}

TEST_CASE("pack candidate_n drives diversity re-search") {
  auto s = fresh();
  add_prefer_box(s, {1100, 40, 40}, {500, 0, 0});
  REQUIRE(s.pack.candidate_n == 3);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  REQUIRE(rec.extra.at("candidate_n").as_num() == 3);
  REQUIRE(rec.extra.at("n_tried").as_num() >= 2);
  REQUIRE(rec.extra.at("n_verified").as_num() >= 1);

  auto s1 = fresh();
  add_prefer_box(s1, {1100, 40, 40}, {500, 0, 0});
  s1.pack.candidate_n = 1;
  auto spec1 = s1.add_spec(cable_spec());
  Port a1 = a, b1 = b;
  a1.spec_id = spec1.id;
  b1.spec_id = spec1.id;
  auto rec1 = s1.recommend_run(s1.define_port(a1).id, s1.define_port(b1).id, spec1.id, 0);
  REQUIRE(rec1.ok);
  REQUIRE(rec1.extra.at("candidate_n").as_num() == 1);
  REQUIRE(rec1.extra.at("n_tried").as_num() == 1);
}

TEST_CASE("marine.v1 pack loads and overlays lv_power/lv_signal 500") {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &err));
  REQUIRE(err.empty());
  REQUIRE(s.pack.id == "marine.v1");
  REQUIRE(s.pack.clearance(SystemKind::lv_power, SystemKind::lv_signal) == 500);
  REQUIRE(s.pack.clearance(SystemKind::lv_signal, SystemKind::lv_power) == 500);
  REQUIRE(s.pack.candidate_n == 3);
  REQUIRE(s.pack.solver_timeout_s == 8.0);
  auto auto_s = fresh();
  REQUIRE(auto_s.pack.clearance(SystemKind::lv_power, SystemKind::lv_signal) == 50);
}

TEST_CASE("RecommendQueue hv then water then lv") {
  auto s = fresh();
  add_prefer_aabb(s, {0, 0, 0}, {800, 0, 0});
  add_prefer_aabb(s, {0, 560, 0}, {800, 560, 0});
  Spec hv;
  hv.od_mm = 10;
  hv.r_min_mm = 8 * 10 + 5;
  hv.sys = SystemKind::hv;
  hv.solver = SolverKind::cable;
  Spec fuel;
  fuel.od_mm = 20;
  fuel.r_min_mm = 40;
  fuel.sys = SystemKind::fuel;
  fuel.solver = SolverKind::pipe;
  Spec waste;
  waste.od_mm = 25;
  waste.r_min_mm = 40;
  waste.sys = SystemKind::water_waste;
  waste.solver = SolverKind::pipe;
  waste.slope_min = 0.02;
  Spec water;
  water.od_mm = 20;
  water.r_min_mm = 40;
  water.sys = SystemKind::water_potable;
  water.solver = SolverKind::pipe;
  Spec lv = cable_spec();
  lv.sys = SystemKind::lv_signal;
  auto hid = s.add_spec(hv).id;
  auto fid = s.add_spec(fuel).id;
  auto eid = s.add_spec(waste).id;
  auto wid = s.add_spec(water).id;
  auto lid = s.add_spec(lv).id;
  auto mk = [&](double x, double y, double z, double ax, const std::string& spec, SystemKind sys) {
    Port p;
    p.p_local = {x, y, z};
    p.axis_local = {ax, 0, 0};
    p.sys = sys;
    p.spec_id = spec;
    return s.define_port(p).id;
  };
  auto ha = mk(0, 0, 0, 1, hid, SystemKind::hv);
  auto hb = mk(800, 0, 0, -1, hid, SystemKind::hv);
  auto fa = mk(0, 2000, 0, 1, fid, SystemKind::fuel);
  auto fb = mk(800, 2000, 0, -1, fid, SystemKind::fuel);
  auto ea = mk(0, 840, 200, 1, eid, SystemKind::water_waste);
  auto eb = mk(500, 840, 0, -1, eid, SystemKind::water_waste);
  auto wa = mk(0, 280, 300, 1, wid, SystemKind::water_potable);
  auto wb = mk(800, 280, 300, -1, wid, SystemKind::water_potable);
  auto la = mk(0, 560, 0, 1, lid, SystemKind::lv_signal);
  auto lb = mk(800, 560, 0, -1, lid, SystemKind::lv_signal);
  Json jobs = Json::arr();
  auto job = [](const std::string& a, const std::string& b, const std::string& spec) {
    Json j = Json::obj();
    j.o["a_port"] = Json::str(a);
    j.o["b_port"] = Json::str(b);
    j.o["spec_id"] = Json::str(spec);
    j.o["seed"] = Json::number(0);
    return j;
  };
  jobs.a.push_back(job(la, lb, lid));
  jobs.a.push_back(job(wa, wb, wid));
  jobs.a.push_back(job(ea, eb, eid));
  jobs.a.push_back(job(fa, fb, fid));
  jobs.a.push_back(job(ha, hb, hid));
  Json payload = Json::obj();
  payload.o["jobs"] = jobs;
  auto q = s.apply("RecommendQueue", payload);
  INFO(q.code << " " << q.error);
  if (q.extra.has("results")) INFO("results=" << dump_json(q.extra.at("results")));
  REQUIRE(q.ok);
  REQUIRE(q.extra.at("order").a.size() == 5);
  REQUIRE(q.extra.at("order").a[0].as_str() == "hv");
  REQUIRE(q.extra.at("order").a[1].as_str() == "fuel");
  REQUIRE(q.extra.at("order").a[2].as_str() == "water_waste");
  REQUIRE(q.extra.at("order").a[3].as_str() == "water_potable");
  REQUIRE(q.extra.at("order").a[4].as_str() == "lv_signal");
  REQUIRE(s.doc.runs.size() == 5);
}

TEST_CASE("RecommendQueue fail-closed job does not block rest") {
  auto s = fresh();
  add_prefer_aabb(s, {0, 0, 0}, {800, 0, 0});
  add_prefer_aabb(s, {0, 560, 0}, {800, 560, 0});
  Spec hv;
  hv.od_mm = 10;
  hv.r_min_mm = 8 * 10 + 5;
  hv.sys = SystemKind::hv;
  hv.solver = SolverKind::cable;
  Spec fuel;
  fuel.od_mm = 20;
  fuel.r_min_mm = 40;
  fuel.sys = SystemKind::fuel;
  fuel.solver = SolverKind::pipe;
  Spec waste;
  waste.od_mm = 25;
  waste.r_min_mm = 40;
  waste.sys = SystemKind::water_waste;
  waste.solver = SolverKind::pipe;
  waste.slope_min = 0.02;
  Spec water;
  water.od_mm = 20;
  water.r_min_mm = 40;
  water.sys = SystemKind::water_potable;
  water.solver = SolverKind::pipe;
  Spec lv = cable_spec();
  lv.sys = SystemKind::lv_signal;
  auto hid = s.add_spec(hv).id;
  auto fid = s.add_spec(fuel).id;
  auto eid = s.add_spec(waste).id;
  auto wid = s.add_spec(water).id;
  auto lid = s.add_spec(lv).id;
  auto mk = [&](double x, double y, double z, double ax, const std::string& spec, SystemKind sys) {
    Port p;
    p.p_local = {x, y, z};
    p.axis_local = {ax, 0, 0};
    p.sys = sys;
    p.spec_id = spec;
    return s.define_port(p).id;
  };
  auto ha = mk(0, 0, 0, 1, hid, SystemKind::hv);
  auto hb = mk(800, 0, 0, -1, hid, SystemKind::hv);
  Xform xf;
  xf.t = {0, 2000, 0};
  REQUIRE(s.add_box({80, 80, 80}, xf).ok);
  auto fa = mk(0, 2000, 0, 1, fid, SystemKind::fuel);
  auto fb = mk(1000, 2000, 0, -1, fid, SystemKind::fuel);
  auto ea = mk(0, 840, 200, 1, eid, SystemKind::water_waste);
  auto eb = mk(500, 840, 0, -1, eid, SystemKind::water_waste);
  auto wa = mk(0, 280, 300, 1, wid, SystemKind::water_potable);
  auto wb = mk(800, 280, 300, -1, wid, SystemKind::water_potable);
  auto la = mk(0, 560, 0, 1, lid, SystemKind::lv_signal);
  auto lb = mk(800, 560, 0, -1, lid, SystemKind::lv_signal);
  auto job = [](const std::string& a, const std::string& b, const std::string& spec) {
    Json j = Json::obj();
    j.o["a_port"] = Json::str(a);
    j.o["b_port"] = Json::str(b);
    j.o["spec_id"] = Json::str(spec);
    j.o["seed"] = Json::number(0);
    return j;
  };
  Json jobs = Json::arr();
  jobs.a.push_back(job(la, lb, lid));
  jobs.a.push_back(job(wa, wb, wid));
  jobs.a.push_back(job(ea, eb, eid));
  jobs.a.push_back(job(fa, fb, fid));
  jobs.a.push_back(job(ha, hb, hid));
  Json payload = Json::obj();
  payload.o["jobs"] = jobs;
  auto q = s.apply("RecommendQueue", payload);
  INFO(q.code << " " << q.error << " n_ok=" << q.extra.at("n_ok").as_num()
              << " n_fail=" << q.extra.at("n_fail").as_num());
  REQUIRE(q.ok);
  REQUIRE(q.extra.at("order").a.size() == 5);
  REQUIRE(q.extra.at("order").a[0].as_str() == "hv");
  REQUIRE(q.extra.at("order").a[1].as_str() == "fuel");
  REQUIRE(q.extra.at("order").a[2].as_str() == "water_waste");
  REQUIRE(q.extra.at("order").a[3].as_str() == "water_potable");
  REQUIRE(q.extra.at("order").a[4].as_str() == "lv_signal");
  REQUIRE(q.extra.at("n_fail").as_num() == 1);
  REQUIRE(q.extra.at("n_ok").as_num() == 4);
  REQUIRE(q.extra.at("failed_sys").as_str() == "fuel");
  int n_ver = 0;
  bool fuel_run = false;
  bool waste_ver = false;
  for (auto& kv : s.doc.runs) {
    if (kv.second.status == RunStatus::verified) ++n_ver;
    if (kv.second.sys == SystemKind::fuel) fuel_run = true;
    if (kv.second.sys == SystemKind::water_waste && kv.second.status == RunStatus::verified)
      waste_ver = true;
  }
  REQUIRE(n_ver == 4);
  REQUIRE_FALSE(fuel_run);
  REQUIRE(waste_ver);
  REQUIRE(q.extra.has("blocked_by"));
  REQUIRE(q.extra.at("blocked_by").kind == Json::ARR);
  REQUIRE(q.extra.at("blocked_by").a.size() >= 1);
  bool saw_hv = false;
  for (auto& b : q.extra.at("blocked_by").a) {
    REQUIRE_FALSE(b.at("id").as_str().empty());
    REQUIRE_FALSE(b.at("sys").as_str().empty());
    if (b.at("sys").as_str() == "hv") saw_hv = true;
  }
  REQUIRE(saw_hv);
  REQUIRE(q.extra.at("fails").a.size() >= 1);
  REQUIRE(q.extra.at("fails").a[0].has("blocked_by"));
}

TEST_CASE("snap_world viewport four stages") {
  Document d;
  Port p;
  p.id = "portA";
  p.p_local = {0, 0, 0};
  p.axis_local = {1, 0, 0};
  d.ports["portA"] = p;
  Instance inst;
  inst.id = "instA";
  inst.xform.t = {0, 500, 0};
  d.instances["instA"] = inst;
  Segment seg;
  seg.id = "segA";
  seg.run_id = "runA";
  seg.a = {0, 100, 0};
  seg.b = {200, 100, 0};
  d.segments["segA"] = seg;

  auto ep = snap_world(d, {5, 0, 0}, false);
  REQUIRE(std::string(ep.kind) == "endpoint");
  REQUIRE(ep.entity == "portA");
  REQUIRE(ep.p.x == Catch::Approx(0).margin(1e-9));

  auto axp = snap_world(d, {47, 3, 1}, false);
  REQUIRE(std::string(axp.kind) == "axis");
  REQUIRE(axp.entity == "portA");
  REQUIRE(axp.p.x == Catch::Approx(47).margin(1e-9));
  REQUIRE(axp.p.y == Catch::Approx(0).margin(1e-9));

  auto axi = snap_world(d, {1, 500, 4}, false);
  REQUIRE(std::string(axi.kind) == "axis");
  REQUIRE(axi.entity == "instA");
  REQUIRE(axi.p.z == Catch::Approx(4).margin(1e-9));

  auto axs = snap_world(d, {83, 103, 1}, false);
  REQUIRE(std::string(axs.kind) == "axis");
  REQUIRE(axs.entity == "segA");
  REQUIRE(axs.p.y == Catch::Approx(100).margin(1e-9));

  TessMesh face_m;
  auto push = [&](double x, double y, double z) {
    face_m.xyz.push_back(static_cast<float>(x));
    face_m.xyz.push_back(static_cast<float>(y));
    face_m.xyz.push_back(static_cast<float>(z));
  };
  push(20, 480, -20);
  push(20, 520, -20);
  push(20, 520, 20);
  push(20, 480, 20);
  face_m.idx = {0, 1, 2, 0, 2, 3};
  d.tess["faceA"] = face_m;
  auto face = snap_world(d, {24, 508, 6}, false);
  REQUIRE(std::string(face.kind) == "face");
  REQUIRE(face.entity == "faceA");
  REQUIRE(face.p.x == Catch::Approx(20).margin(1e-6));
  REQUIRE(face.p.y == Catch::Approx(508).margin(1e-6));
  REQUIRE(face.p.z == Catch::Approx(6).margin(1e-6));

  auto flagged = snap_world(d, {13, 13, 13}, true);
  REQUIRE(std::string(flagged.kind) == "grid");
  REQUIRE(flagged.p.x == Catch::Approx(10).margin(1e-9));

  auto grid = snap_world(d, {13, 13, 13}, false);
  REQUIRE(std::string(grid.kind) == "grid");
  REQUIRE(grid.p.x == Catch::Approx(10).margin(1e-9));
  REQUIRE(grid.p.y == Catch::Approx(10).margin(1e-9));
  REQUIRE(grid.p.z == Catch::Approx(10).margin(1e-9));
}

TEST_CASE("SnapQuery four stages") {
  auto s = fresh();
  Port p;
  p.p_local = {0, 0, 0};
  p.axis_local = {1, 0, 0};
  REQUIRE(s.define_port(p).ok);
  Xform xf;
  xf.t = {0, 500, 0};
  REQUIRE(s.add_box({40, 40, 40}, xf).ok);

  Json j = Json::obj();
  j.o["x"] = Json::number(5);
  j.o["y"] = Json::number(0);
  j.o["z"] = Json::number(0);
  auto ep = s.apply("SnapQuery", j);
  REQUIRE(ep.ok);
  REQUIRE(ep.extra.at("kind").as_str() == "endpoint");
  REQUIRE(ep.extra.at("x").as_num() == Catch::Approx(0).margin(1e-9));

  j.o["x"] = Json::number(47);
  j.o["y"] = Json::number(3);
  j.o["z"] = Json::number(1);
  auto ax = s.apply("SnapQuery", j);
  REQUIRE(ax.extra.at("kind").as_str() == "axis");
  REQUIRE(ax.extra.at("y").as_num() == Catch::Approx(0).margin(1e-9));

  j.o["x"] = Json::number(1);
  j.o["y"] = Json::number(500);
  j.o["z"] = Json::number(4);
  auto axi = s.apply("SnapQuery", j);
  REQUIRE(axi.extra.at("kind").as_str() == "axis");
  REQUIRE(axi.extra.at("z").as_num() == Catch::Approx(4).margin(1e-9));

  j.o["x"] = Json::number(24);
  j.o["y"] = Json::number(508);
  j.o["z"] = Json::number(6);
  auto face = s.apply("SnapQuery", j);
  REQUIRE(face.extra.at("kind").as_str() == "face");
  REQUIRE(face.extra.at("x").as_num() == Catch::Approx(20).margin(1e-4));
  REQUIRE(face.extra.at("y").as_num() == Catch::Approx(508).margin(1e-4));
  REQUIRE(face.extra.at("z").as_num() == Catch::Approx(6).margin(1e-4));

  j.o["x"] = Json::number(13);
  j.o["y"] = Json::number(13);
  j.o["z"] = Json::number(13);
  j.o["on_face"] = Json::boolean(true);
  auto flagged = s.apply("SnapQuery", j);
  REQUIRE(flagged.extra.at("kind").as_str() == "grid");
  REQUIRE(flagged.extra.at("x").as_num() == Catch::Approx(10).margin(1e-9));

  j.o["on_face"] = Json::boolean(false);
  auto grid = s.apply("SnapQuery", j);
  REQUIRE(grid.extra.at("kind").as_str() == "grid");
  REQUIRE(grid.extra.at("x").as_num() == Catch::Approx(10).margin(1e-9));
}

TEST_CASE("Recommend SLO 8s kill") {
  REQUIRE(fresh().pack.solver_timeout_s == 8.0);
  auto s = fresh();
  s.pack.solver_timeout_s = 0;
  Xform xf;
  xf.t = {500, 0, 0};
  REQUIRE(s.add_box({60, 400, 400}, xf).ok);
  // A 1000mm cable exceeds the unsupported budget (2*clip_end + span = 700), so without a tray
  // recommend_run refuses it as NO_SUPPORT before the solver even runs. What is measured here is the
  // timeout SLO, not C-CLIP, so a tray is laid that makes the pair feasible.
  add_prefer_box(s, {1100, 40, 40}, {500, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE_FALSE(rec.ok);
  REQUIRE(rec.code == "TIMEOUT");
}

TEST_CASE("v1 verifier has C-FILL C-CLIP C-SEP") {
  auto s = fresh();
  add_prefer_box(s, {360, 40, 40}, {200, 0, 0});
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b, c, d;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  c.p_local = {0, 80, 0};
  c.axis_local = {1, 0, 0};
  c.spec_id = sid;
  d.p_local = {200, 80, 0};
  d.axis_local = {-1, 0, 0};
  d.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {400, 0, 0}},
                         "g1");
  auto sk2 = s.sketch_run(s.define_port(c).id, s.define_port(d).id, sid, {{0, 80, 0}, {200, 80, 0}},
                          "g1");
  REQUIRE(sk.ok);
  REQUIRE(sk2.ok);
  s.doc.runs.at(sk2.id).status = RunStatus::verified;
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  REQUIRE(find_check(vr, "C-FILL"));
  REQUIRE(find_check(vr, "C-CLIP"));
  REQUIRE(find_check(vr, "C-SEP"));
  REQUIRE(find_check(vr, "C-STRAIGHT"));
}

TEST_CASE("C-FILL tray over pack limit fails") {
  if (!require_occt("C-FILL tray over pack limit fails")) return;
  auto s = fresh();
  add_prefer_box(s, {360, 24, 24}, {200, 0, 0});
  Spec spec;
  spec.od_mm = 20;
  spec.r_min_mm = 5 * 20 + 10;
  spec.sys = SystemKind::lv_signal;
  spec.solver = SolverKind::cable;
  auto sid = s.add_spec(spec).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {400, 0, 0}});
  REQUIRE(sk.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  auto* fill = find_check(vr, "C-FILL");
  REQUIRE(fill);
  REQUIRE_FALSE(fill->pass);
  REQUIRE(fill->meas > fill->limit);
}

TEST_CASE("C-FILL counts only runs inside the tray solid") {
  if (!require_occt("C-FILL counts only runs inside the tray solid")) return;
  auto s = fresh();
  auto cid = s.add_cyl(15, 200).id;
  REQUIRE(s.set_corridor(cid, true, 0.4).ok);
  Spec spec;
  spec.od_mm = 16;
  spec.r_min_mm = 5 * 16 + 8;
  spec.sys = SystemKind::lv_signal;
  spec.solver = SolverKind::cable;
  auto sid = s.add_spec(spec).id;
  Port a, b, c, d;
  a.p_local = {0, 0, -80};
  a.axis_local = {0, 0, 1};
  a.spec_id = sid;
  b.p_local = {0, 0, 80};
  b.axis_local = {0, 0, -1};
  b.spec_id = sid;
  c.p_local = {14, 14, -80};
  c.axis_local = {0, 0, 1};
  c.spec_id = sid;
  d.p_local = {14, 14, 80};
  d.axis_local = {0, 0, -1};
  d.spec_id = sid;
  auto inside = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid,
                             {{0, 0, -80}, {0, 0, 80}});
  auto corner = s.sketch_run(s.define_port(c).id, s.define_port(d).id, sid,
                             {{14, 14, -80}, {14, 14, 80}});
  REQUIRE(inside.ok);
  REQUIRE(corner.ok);
  s.doc.runs.at(corner.id).status = RunStatus::verified;
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(inside.id));
  auto* fill = find_check(vr, "C-FILL");
  REQUIRE(fill);
  REQUIRE(fill->pass);
  REQUIRE(fill->meas * 2 > fill->limit);
}

TEST_CASE("C-FILL without B-Rep is fail-closed") {
  auto s = fresh();
  auto box = s.add_box({360, 40, 40}, [] {
    Xform xf;
    xf.t = {200, 0, 0};
    return xf;
  }());
  REQUIRE(box.ok);
  REQUIRE(s.set_corridor(box.id, true, 0.4).ok);
  s.doc.brep.erase(box.extra.at("body_id").as_str());
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {400, 0, 0}});
  REQUIRE(sk.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  auto* fill = find_check(vr, "C-FILL");
  REQUIRE(fill);
  REQUIRE_FALSE(fill->pass);
}

TEST_CASE("C-CLIP free span over pack limit fails") {
  auto s = fresh();
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {800, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {800, 0, 0}});
  REQUIRE(sk.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  auto* clip = find_check(vr, "C-CLIP");
  REQUIRE(clip);
  REQUIRE_FALSE(clip->pass);
  REQUIRE(clip->meas > clip->limit);
}

TEST_CASE("C-CLIP run fully inside tray passes") {
  if (!require_occt("C-CLIP run fully inside tray passes")) return;
  auto s = fresh();
  add_prefer_box(s, {440, 40, 40}, {200, 0, 0});
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {400, 0, 0}});
  REQUIRE(sk.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  auto* clip = find_check(vr, "C-CLIP");
  REQUIRE(clip);
  REQUIRE(clip->pass);
  REQUIRE(clip->meas <= s.pack.eps_mm);
}

TEST_CASE("C-CLIP exempts clip_end_mm near ports") {
  auto s = fresh();
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {500, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {500, 0, 0}});
  REQUIRE(sk.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  auto* clip = find_check(vr, "C-CLIP");
  REQUIRE(clip);
  REQUIRE(clip->pass);
  REQUIRE(clip->meas + s.pack.eps_mm <= s.pack.clip_span(SolverKind::cable));
}

TEST_CASE("C-CLIP unsupported span reports worst endpoints") {
  auto s = fresh();
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {1000, 0, 0}});
  REQUIRE(sk.ok);
  auto segs = run_segments(s.doc, sk.id);
  Vec3 wa, wb;
  double s0 = -1, s1 = -1;
  const double L = clip_unsupported_mm(s.doc, s.pack, s.doc.specs.at(sid), segs, &wa, &wb, &s0, &s1);
  REQUIRE(L == Catch::Approx(700).margin(5));
  REQUIRE(s0 == Catch::Approx(150).margin(5));
  REQUIRE(s1 == Catch::Approx(850).margin(5));
  REQUIRE(wa.x == Catch::Approx(s0).margin(1e-6));
  REQUIRE(wb.x == Catch::Approx(s1).margin(1e-6));
  REQUIRE(std::abs(wa.y) < 1e-9);
  REQUIRE(std::abs(wa.z) < 1e-9);
  REQUIRE(std::abs(wb.y) < 1e-9);
  REQUIRE(std::abs(wb.z) < 1e-9);
}

TEST_CASE("RecommendRun rides offset tray instead of LOS shortcut") {
  if (!require_occt("RecommendRun rides offset tray instead of LOS shortcut")) return;
  auto s = fresh();
  add_prefer_box(s, {980, 40, 40}, {450, 80, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {900, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("RecommendRun rides Y-axis offset tray instead of LOS shortcut") {
  if (!require_occt("RecommendRun rides Y-axis offset tray instead of LOS shortcut")) return;
  auto s = fresh();
  // 900mm mid-dip splits 600 into 300+300 < span; A* millicost already rides Y trays on later
  // candidates. n=1 + 1200mm makes the X-only AABB slice fail C-CLIP (a real guard).
  s.pack.candidate_n = 1;
  add_prefer_box(s, {40, 1280, 40}, {80, 600, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {0, 1, 0};
  a.spec_id = spec.id;
  b.p_local = {0, 1200, 0};
  b.axis_local = {0, -1, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("RecommendRun rides Z-axis offset tray instead of LOS shortcut") {
  if (!require_occt("RecommendRun rides Z-axis offset tray instead of LOS shortcut")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {40, 40, 1280}, {80, 0, 600});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {0, 0, 1};
  a.spec_id = spec.id;
  b.p_local = {0, 0, 1200};
  b.axis_local = {0, 0, -1};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("RecommendRun rides rotated offset tray instead of LOS shortcut") {
  if (!require_occt("RecommendRun rides rotated offset tray instead of LOS shortcut")) return;
  auto s = fresh();
  const double c = std::cos(kPi / 4), sn = std::sin(kPi / 4);
  Xform xf;
  xf.r[0] = c;
  xf.r[1] = -sn;
  xf.r[2] = 0;
  xf.r[3] = sn;
  xf.r[4] = c;
  xf.r[5] = 0;
  xf.r[6] = 0;
  xf.r[7] = 0;
  xf.r[8] = 1;
  xf.t = {450 * c - 80 * sn, 450 * sn + 80 * c, 0};
  auto tray = s.add_box({980, 40, 40}, xf);
  REQUIRE(tray.ok);
  REQUIRE(s.set_corridor(tray.id, true, 0.4).ok);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {c, sn, 0};
  a.spec_id = spec.id;
  b.p_local = {900 * c, 900 * sn, 0};
  b.axis_local = {-c, -sn, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("waste tray ride is refused because grade_waste_pts leaves the tray") {
  // Guard: take_via would fire (ports off-axis so va≠vb, not on_segment).
  // b5e54a3 adopts it → C-CLIP 3075.1/1500 (grade_waste_pts skips the Z-first
  // vertical, so the box at (0,0,400) never becomes C-CLASH). After: via_miss=waste.
  if (!require_occt("waste tray ride is refused because grade_waste_pts leaves the tray"))
    return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {2000, 120, 120}, {1600, 0, 400});
  Xform xf;
  xf.t = {0, 0, 400};
  REQUIRE(s.add_box({80, 80, 80}, xf).ok);
  Spec w;
  w.od_mm = 50;
  w.r_min_mm = 80;
  w.sys = SystemKind::water_waste;
  w.solver = SolverKind::pipe;
  auto spec = s.add_spec(w);
  Port a, b;
  a.p_local = {0, 0, 1180};
  a.axis_local = {0, 0, -1};
  a.spec_id = spec.id;
  b.p_local = {2600, 250, 220};
  b.axis_local = {0, 0, 1};
  b.spec_id = spec.id;
  auto pa = s.define_port(a);
  auto pb = s.define_port(b);
  auto rec = s.recommend_run(pa.id, pb.id, spec.id, 0);
  INFO(rec.code << " " << rec.error << " via=" << rec.extra.at("solve_via").as_bool(false)
                << " miss=" << rec.extra.at("solve_via_miss").as_str(""));
  REQUIRE(rec.code != "C-CLASH");
  REQUIRE_FALSE(rec.extra.at("solve_via").as_bool(false));
  REQUIRE(rec.extra.at("solve_via_miss").as_str() == "waste");
  if (rec.ok) REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("clip_unsatisfiable rejects a pipe that cannot fit any tray") {
  if (!require_occt("clip_unsatisfiable rejects a pipe that cannot fit any tray")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {3200, 40, 40}, {1500, 0, 0});
  Spec p;
  p.od_mm = 40;
  p.r_min_mm = 80;
  p.sys = SystemKind::air;
  p.solver = SolverKind::pipe;
  auto spec = s.add_spec(p);
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {3000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code == "NO_SUPPORT");
  REQUIRE(rec.error == "no_usable_tray");
}

TEST_CASE("clip_unsatisfiable rejects trays farther than span") {
  if (!require_occt("clip_unsatisfiable rejects trays farther than span")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {200, 40, 40}, {0, 0, 0});
  add_prefer_box(s, {200, 40, 40}, {2500, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {2500, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code == "NO_SUPPORT");
  REQUIRE(rec.error == "tray_gap");
}

TEST_CASE("aimed exit on car_sedan_09 is rejected by the physical verifier") {
  if (!require_occt("aimed exit on car_sedan_09 is rejected by the physical verifier")) return;
  const std::string path = std::string(OBRUSSA_BENCH_V1_DIR) + "/car_sedan_09.obrussa";
  // CI has no v1 corpus (build/bench-v1 is a copy of the v1 corpus, docs/orders/rl-split-order.md §1.5).
  if (!std::filesystem::exists(path)) {
    if (env_on("OBRUSSA_REQUIRE_CORPUS")) FAIL("corpus required but missing: " << path);
    SKIP("corpus missing: " << path);
  }
  auto s = fresh();
  std::string err;
  REQUIRE(load_obrussa(&s, path, &err));
  REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + s.doc.rule_pack_id + ".json", &err));
  // V-b: no cable leaves p0 along its axis and bends into a tray within the C-CLIP budget, so
  // recommend_run refuses before the solver.
  auto rec = s.recommend_run("p0", "p1", "s_hv_cable_20", 900);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code == "NO_SUPPORT");
  REQUIRE(rec.error == "bend_a");
  // The solver's own candidates, the aimed exit among them, still fail the physical verifier.
  auto cands = solve_candidates(s.doc, s.pack, s.doc.ports.at("p0"), s.doc.ports.at("p1"),
                                s.doc.specs.at("s_hv_cable_20"), 900);
  REQUIRE_FALSE(cands.empty());
  auto acc = s.accept_candidates("p0", "p1", "s_hv_cable_20", 900, cands);
  const std::string aim = acc.extra.has("solve_aim") ? acc.extra.at("solve_aim").as_str("") : "";
  INFO(acc.code << " " << acc.error << " aim=" << aim);
  REQUIRE_FALSE(acc.ok);
  REQUIRE((acc.code == "C-STRAIGHT" || acc.code == "C-CLIP"));
}

static void e2_aim_scene(Session& s, std::string* a_id, std::string* b_id, std::string* spec_id) {
  s.pack.candidate_n = 1;
  add_prefer_box(s, {1800, 40, 40}, {1000, 0, 530});
  auto spec = s.add_spec(cable_spec());
  *spec_id = spec.id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {2000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  *a_id = s.define_port(a).id;
  *b_id = s.define_port(b).id;
}

TEST_CASE("E-1 clip_port_bound_mm str and st0 on a vertical tray") {
  if (!require_occt("E-1 clip_port_bound_mm str and st0 on a vertical tray")) return;
  auto s = fresh();
  // The arithmetic: str=440-150. Half the slab's thickness is 20 → a centre at 460 is 440 from the face.
  add_prefer_box(s, {2000, 40, 40}, {0, 0, 460});
  const Spec spec = cable_spec();
  REQUIRE(spec.od_mm == 6);
  REQUIRE(spec.r_min_mm == Catch::Approx(33));
  const Vec3 p{0, 0, 0};
  const Vec3 ax{1, 0, 0};
  const double str = clip_port_bound_mm(s.doc, s.pack, spec, p, ax, 0);
  const double st0 = clip_port_bound_mm(s.doc, s.pack, spec, p, ax, 1);
  REQUIRE(str == Catch::Approx(290).margin(0.5));
  REQUIRE(st0 == Catch::Approx(335).margin(0.5));
}

TEST_CASE("E-2 aimed exit reaches a perpendicular tray through a knee") {
  if (!require_occt("E-2 aimed exit reaches a perpendicular tray through a knee")) return;
  // V-a2 refused this aimed exit: its first line leaned off the port axis. V-c2 aims from a knee
  // 2×OD + ε + r_min out along the axis, so the physical verifier passes it.
  auto s = fresh();
  std::string a, b, sid;
  e2_aim_scene(s, &a, &b, &sid);
  auto rec = s.recommend_run(a, b, sid, 0);
  const std::string aim = rec.extra.has("solve_aim") ? rec.extra.at("solve_aim").as_str("") : "";
  const std::string miss = rec.extra.has("solve_via_miss") ? rec.extra.at("solve_via_miss").as_str("") : "";
  INFO(rec.code << " " << rec.error << " aim=" << aim << " via=" << miss);
  REQUIRE(rec.ok);
  REQUIRE(aim == "aimed_ok");
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("E-2 aimed exit keeps C-STRAIGHT along the port axis") {
  if (!require_occt("E-2 aimed exit keeps C-STRAIGHT along the port axis")) return;
  auto s = fresh();
  std::string a, b, sid;
  e2_aim_scene(s, &a, &b, &sid);
  auto rec = s.recommend_run(a, b, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(rec.id));
  auto* st = find_check(vr, "C-STRAIGHT");
  REQUIRE(st);
  REQUIRE(st->pass);
  REQUIRE(st->meas >= 2.0 * s.doc.specs.at(sid).od_mm);
  // The first line runs along A's axis, +x.
  auto segs = run_segments(s.doc, rec.id);
  REQUIRE(segs.front().kind == SegmentKind::line);
  REQUIRE(segs.front().b.y == 0);
  REQUIRE(segs.front().b.z == 0);
  REQUIRE(segs.front().b.x > 0);
}

TEST_CASE("E-3 via corner margin clears a short approach FIT") {
  if (!require_occt("E-3 via corner margin clears a short approach FIT")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {2400, 40, 40}, {1000, 0, 270});
  auto add_wall = [&](Vec3 size, Vec3 t) {
    Xform xf;
    xf.t = t;
    REQUIRE(s.add_box(size, xf).ok);
  };
  // Discrete L1/L2 aim_exit landings. Sized so the Ls2 T-push
  // (432,0,0)→(137,0,270) misses every box.
  add_wall({24, 80, 24}, {28, 0, 248});
  add_wall({24, 80, 24}, {55, 0, 243});
  add_wall({24, 80, 24}, {87, 0, 234});
  add_wall({24, 80, 24}, {125, 0, 217});
  add_wall({24, 80, 24}, {175, 0, 179});
  add_wall({400, 200, 80}, {150, 0, 400});
  add_wall({400, 200, 80}, {1850, 0, 400});
  Spec hv;
  hv.od_mm = 24;
  hv.r_min_mm = 192;
  hv.sys = SystemKind::hv;
  hv.solver = SolverKind::cable;
  auto spec = s.add_spec(hv);
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {2000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  Vec3 va{}, vb{};
  REQUIRE(prefer_ride(s.doc, {240, 0, 0}, {1760, 0, 0}, &va, &vb));
  REQUIRE((va - Vec3{240, 0, 0}).length() < 2.0 * cornu_T(192, 0, kPi / 2));
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error << " via=" << rec.extra.at("solve_via").as_bool(false)
                << " miss=" << rec.extra.at("solve_via_miss").as_str("")
                << " aim=" << rec.extra.at("solve_aim").as_str(""));
  REQUIRE(rec.code != "FIT");
  REQUIRE(rec.extra.at("solve_via_miss").as_str("") != "fit_retry");
}

TEST_CASE("clip_unsatisfiable does not reject a tray both ports can reach") {
  if (!require_occt("clip_unsatisfiable does not reject a tray both ports can reach")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {1200, 40, 40}, {450, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {900, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code != "NO_SUPPORT");
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

static double aabb_sep_mm(Aabb a, Aabb b) {
  double dx = std::max(0.0, std::max(a.mn.x - b.mx.x, b.mn.x - a.mx.x));
  double dy = std::max(0.0, std::max(a.mn.y - b.mx.y, b.mn.y - a.mx.y));
  double dz = std::max(0.0, std::max(a.mn.z - b.mx.z, b.mn.z - a.mx.z));
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

TEST_CASE("S-1 support islands split around a mid-tray solid") {
  if (!require_occt("S-1 support islands split around a mid-tray solid")) return;
  auto s = fresh();
  add_prefer_box(s, {2000, 40, 40}, {0, 0, 300});
  Xform xf;
  xf.t = {0, 0, 300};
  REQUIRE(s.add_box({200, 200, 200}, xf).ok);
  const Spec spec = cable_spec();
  auto islands = clip_support_islands(s.doc, s.pack, spec);
  REQUIRE(islands.size() == 2);
  const double sep = aabb_sep_mm(islands[0], islands[1]);
  const double want = 200.0 + spec.od_mm;
  const double cell = cell_size_mm(s.pack.min_positive_clearance(), spec.r_min_mm, spec.od_mm,
                                   s.pack.cell_mm_min, s.pack.cell_mm_max);
  INFO("sep=" << sep << " want=" << want << " cell=" << cell);
  REQUIRE(sep == Catch::Approx(want).margin(cell));
}

TEST_CASE("S-1 buried tray is not support") {
  if (!require_occt("S-1 buried tray is not support")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {2000, 40, 40}, {0, 0, 0});
  Xform xf;
  xf.t = {0, 0, 0};
  REQUIRE(s.add_box({2200, 200, 200}, xf).ok);
  auto spec = s.add_spec(cable_spec());
  REQUIRE(clip_support_islands(s.doc, s.pack, s.doc.specs.at(spec.id)).empty());
  Port a, b;
  a.p_local = {-1200, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code == "NO_SUPPORT");
  REQUIRE(rec.code != "C-CLIP");
}

TEST_CASE("S-3 A* bridges a blocked tray approach") {
  if (!require_occt("S-3 A* bridges a blocked tray approach")) return;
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
  INFO(rec.code << " " << rec.error << " miss=" << rec.extra.at("solve_via_miss").as_str(""));
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("S-3 rides a farther empty tray when the near one is buried") {
  if (!require_occt("S-3 rides a farther empty tray when the near one is buried")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {1200, 24, 24}, {800, 18, 0});
  Xform bury;
  bury.t = {800, 20, 0};
  REQUIRE(s.add_box({1200, 28, 28}, bury).ok);
  const std::string far_id = add_prefer_box(s, {2000, 40, 40}, {800, 100, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1600, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error << " miss=" << rec.extra.at("solve_via_miss").as_str(""));
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  bool hit_far = false;
  for (auto& seg : run_segments(s.doc, rec.id)) {
    for (double t : {0.0, 0.5, 1.0}) {
      Vec3 p = seg.a + (seg.b - seg.a) * t;
      if (brep_contains_point(s.doc, s.doc.instances.at(far_id), p)) hit_far = true;
    }
  }
  REQUIRE(hit_far);
}

TEST_CASE("S leftover 15 dump", "[.]") {
  if (!require_occt("S leftover 15 dump")) return;
  const char* rows[][4] = {
      {"car_ev_08.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"car_ev_09.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"car_ev_15.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"car_sedan_15.obrussa", "p0", "p1", "s_hv_cable_20"},
      {"ship_naval_06.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_naval_10.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_naval_12.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_workboat_00.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_workboat_02.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_workboat_06.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_workboat_10.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_workboat_11.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_workboat_12.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_workboat_14.obrussa", "p0", "p1", "s_hv_cable_24"},
      {"ship_workboat_18.obrussa", "p0", "p1", "s_hv_cable_24"},
  };
  for (auto& row : rows) {
    const std::string path = std::string(OBRUSSA_BENCH_V1_DIR) + "/" + row[0];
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
      if (e.at("a").as_str() == row[1] && e.at("b").as_str() == row[2])
        seed = static_cast<uint64_t>(e.at("seed").as_num(0));
    }
    auto rec = s.recommend_run(row[1], row[2], row[3], seed);
    WARN(row[0] << " ok=" << rec.ok << " code=" << rec.code
                << " miss=" << rec.extra.at("solve_via_miss").as_str("")
                << " s3=" << rec.extra.at("solve_s3").as_str("")
                << " hop=" << rec.extra.at("solve_island_hop_mm").as_num(-1)
                << " err=" << rec.error);
  }
}

TEST_CASE("S-2 empty tray stays satisfiable") {
  if (!require_occt("S-2 empty tray stays satisfiable")) return;
  auto s = fresh();
  s.pack.candidate_n = 1;
  add_prefer_box(s, {2000, 40, 40}, {0, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {-1200, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  REQUIRE(clip_unsat(s.doc, s.pack, s.doc.specs.at(spec.id), {-1200, 0, 0}, {1, 0, 0}, {1200, 0, 0},
                     {-1, 0, 0})
              .why == nullptr);
  auto rec = s.recommend_run(pa, pb, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code != "NO_SUPPORT");
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("BenchCorpus writes report.json", "[.]") {
  if (!require_occt("BenchCorpus writes report.json")) return;
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(OBRUSSA_BENCH_DIR);
  auto o = s.apply("BenchCorpus", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
}

// The ER-1 scene that BuildScene froze in build/er (docs/orders/er-scene-order.md). scripts/bench.ps1 -Dir build/er.
TEST_CASE("BenchCorpus er writes report.json", "[.]") {
  if (!require_occt("BenchCorpus er writes report.json")) return;
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(std::string(OBRUSSA_BENCH_DIR) + "/../er");
  auto o = s.apply("BenchCorpus", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
}

// ER-2 (docs/orders/er-tn-fallback-order.md): the tray-net fallback behind Session::tn_fallback.
TEST_CASE("tn_fallback stamps a miss and keeps the default failure", "[fallback]") {
  // The G3 door scene has no prefer tray, so the tray net has no sequence at all.
  auto door = [](Session& s, std::string* a, std::string* b, std::string* sp) {
    auto wall = [&](Vec3 size, Vec3 t) {
      Xform xf;
      xf.t = t;
      REQUIRE(s.add_box(size, xf).ok);
    };
    wall({620, 100, 10}, {300, 0, -45});
    wall({620, 100, 10}, {300, 0, 45});
    wall({620, 10, 100}, {300, -45, 0});
    wall({620, 10, 100}, {300, 45, 0});
    wall({10, 100, 100}, {-5, 0, 0});
    wall({10, 100, 100}, {605, 0, 0});
    wall({10, 38, 80}, {300, -21, 0});
    wall({10, 38, 80}, {300, 21, 0});
    wall({10, 4, 38}, {300, 0, -21});
    wall({10, 4, 38}, {300, 0, 21});
    *sp = s.add_spec(cable_spec()).id;
    Port pa, pb;
    pa.p_local = {80, 0, 0};
    pa.axis_local = {1, 0, 0};
    pa.spec_id = *sp;
    pb.p_local = {520, 0, 0};
    pb.axis_local = {-1, 0, 0};
    pb.spec_id = *sp;
    *a = s.define_port(pa).id;
    *b = s.define_port(pb).id;
  };
  std::string a, b, sp;
  auto off = fresh();
  door(off, &a, &b, &sp);
  const CmdOut r0 = off.recommend_run(a, b, sp, 0);
  REQUIRE_FALSE(r0.ok);
  CHECK_FALSE(r0.extra.has("tn_fallback"));
  auto on = fresh();
  door(on, &a, &b, &sp);
  on.tn_fallback = true;
  const CmdOut r1 = on.recommend_run(a, b, sp, 0);
  INFO(r1.code << " " << r1.error);
  CHECK_FALSE(r1.ok);
  CHECK(r1.code == r0.code);
  CHECK(r1.error == r0.error);
  CHECK(r1.extra.at("tn_fallback").as_str() == "none:no_seq");
  CHECK(on.doc.runs.empty());
}

TEST_CASE("tn_fallback leaves a solved pair alone", "[fallback]") {
  auto solve = [](bool fallback, CmdOut* out) {
    auto s = fresh();
    tray_two_rooms(s, true);
    auto spec = s.add_spec(cable_spec());
    Port a, b;
    a.p_local = {80, 0, 0};
    a.axis_local = {1, 0, 0};
    a.spec_id = spec.id;
    b.p_local = {520, 0, 0};
    b.axis_local = {-1, 0, 0};
    b.spec_id = spec.id;
    s.tn_fallback = fallback;
    *out = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  };
  CmdOut off, on;
  solve(false, &off);
  solve(true, &on);
  REQUIRE(off.ok);
  REQUIRE(on.ok);
  CHECK_FALSE(on.extra.has("tn_fallback"));
  CHECK(on.extra.at("hash").as_str() == off.extra.at("hash").as_str());
}

// The same two benches with the ER-2 tray-net fallback on (docs/orders/er-tn-fallback-order.md).
TEST_CASE("BenchCorpus er tn_fallback writes report.json", "[.]") {
  if (!require_occt("BenchCorpus er tn_fallback writes report.json")) return;
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(std::string(OBRUSSA_BENCH_DIR) + "/../er");
  p.o["tn_fallback"] = Json::boolean(true);
  auto o = s.apply("BenchCorpus", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
}

// The same with the ER-3 lanes on too (docs/orders/er-lanes-order.md).
TEST_CASE("BenchCorpus er lanes writes report.json", "[.]") {
  if (!require_occt("BenchCorpus er lanes writes report.json")) return;
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(std::string(OBRUSSA_BENCH_DIR) + "/../er");
  p.o["tn_fallback"] = Json::boolean(true);
  p.o["lanes"] = Json::number(5);
  auto o = s.apply("BenchCorpus", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
}

TEST_CASE("BenchCorpus tn_fallback writes report.json", "[.]") {
  if (!require_occt("BenchCorpus tn_fallback writes report.json")) return;
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(OBRUSSA_BENCH_DIR);
  p.o["tn_fallback"] = Json::boolean(true);
  auto o = s.apply("BenchCorpus", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
}

TEST_CASE("C-SEP same group under redundancy_sep_mm fails") {
  auto s = fresh();
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b, c, d;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  c.p_local = {0, 80, 0};
  c.axis_local = {1, 0, 0};
  c.spec_id = sid;
  d.p_local = {200, 80, 0};
  d.axis_local = {-1, 0, 0};
  d.spec_id = sid;
  auto r1 = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {200, 0, 0}},
                         "red");
  auto r2 = s.sketch_run(s.define_port(c).id, s.define_port(d).id, sid, {{0, 80, 0}, {200, 80, 0}},
                         "red");
  REQUIRE(r1.ok);
  REQUIRE(r2.ok);
  s.doc.runs.at(r1.id).status = RunStatus::verified;
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(r2.id));
  auto* sep = find_check(vr, "C-SEP");
  REQUIRE(sep);
  REQUIRE_FALSE(sep->pass);
}

TEST_CASE("C-SEP same group sharing one tray fails even when far") {
  if (!require_occt("C-SEP same group sharing one tray fails even when far")) return;
  auto s = fresh();
  add_prefer_box(s, {2800, 40, 40}, {1400, 0, 0});
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b, c, d;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  c.p_local = {2500, 0, 0};
  c.axis_local = {1, 0, 0};
  c.spec_id = sid;
  d.p_local = {2700, 0, 0};
  d.axis_local = {-1, 0, 0};
  d.spec_id = sid;
  auto r1 = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {200, 0, 0}},
                         "red");
  auto r2 = s.sketch_run(s.define_port(c).id, s.define_port(d).id, sid,
                         {{2500, 0, 0}, {2700, 0, 0}}, "red");
  REQUIRE(r1.ok);
  REQUIRE(r2.ok);
  s.doc.runs.at(r1.id).status = RunStatus::verified;
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(r2.id));
  bool shared = false;
  for (auto& ck : vr.checks) {
    if (ck.id == "C-SEP" && !ck.pass && ck.detail.find("shared tray") != std::string::npos)
      shared = true;
  }
  REQUIRE(shared);
}

TEST_CASE("C-SEP empty group makes no check") {
  auto s = fresh();
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b, c, d;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  c.p_local = {0, 80, 0};
  c.axis_local = {1, 0, 0};
  c.spec_id = sid;
  d.p_local = {200, 80, 0};
  d.axis_local = {-1, 0, 0};
  d.spec_id = sid;
  auto r1 = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {200, 0, 0}});
  auto r2 = s.sketch_run(s.define_port(c).id, s.define_port(d).id, sid, {{0, 80, 0}, {200, 80, 0}});
  REQUIRE(r1.ok);
  REQUIRE(r2.ok);
  s.doc.runs.at(r1.id).status = RunStatus::verified;
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(r2.id));
  REQUIRE_FALSE(find_check(vr, "C-SEP"));
}

TEST_CASE("redundancy_group survives save load and undo") {
  auto s = fresh();
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {200, 0, 0}});
  REQUIRE(sk.ok);
  REQUIRE(s.set_run_group(sk.id, "A").ok);
  REQUIRE(s.doc.runs.at(sk.id).redundancy_group == "A");
  auto tmp = std::filesystem::temp_directory_path() / "obrussa_group.obrussa";
  std::string err;
  REQUIRE(save_obrussa(s, tmp.string(), &err));
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, tmp.string(), &err));
  REQUIRE(s2.doc.runs.at(sk.id).redundancy_group == "A");
  REQUIRE(s.undo().ok);
  REQUIRE(s.doc.runs.at(sk.id).redundancy_group.empty());
  REQUIRE(s.redo().ok);
  REQUIRE(s.doc.runs.at(sk.id).redundancy_group == "A");
}

TEST_CASE("SetRunGroup stales the sibling runs") {
  auto s = fresh();
  auto sid = s.add_spec(cable_spec()).id;
  Port a, b, c, d;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  c.p_local = {0, 200, 0};
  c.axis_local = {1, 0, 0};
  c.spec_id = sid;
  d.p_local = {200, 200, 0};
  d.axis_local = {-1, 0, 0};
  d.spec_id = sid;
  auto r1 = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, {{0, 0, 0}, {200, 0, 0}});
  auto r2 = s.sketch_run(s.define_port(c).id, s.define_port(d).id, sid, {{0, 200, 0}, {200, 200, 0}});
  REQUIRE(r1.ok);
  REQUIRE(r2.ok);
  REQUIRE(s.commit_run(r1.id).ok);
  REQUIRE(s.commit_run(r2.id).ok);
  REQUIRE(s.doc.runs.at(r1.id).status == RunStatus::verified);
  REQUIRE(s.doc.runs.at(r2.id).status == RunStatus::verified);
  REQUIRE(s.set_run_group(r1.id, "G").ok);
  REQUIRE(s.doc.runs.at(r1.id).status == RunStatus::stale);
  REQUIRE(s.reverify(r1.id).ok);
  REQUIRE(s.doc.runs.at(r1.id).status == RunStatus::verified);
  REQUIRE(s.set_run_group(r2.id, "G").ok);
  REQUIRE(s.doc.runs.at(r1.id).status == RunStatus::stale);
  REQUIRE(s.doc.runs.at(r2.id).status == RunStatus::stale);
}

TEST_CASE("tess TES1 roundtrip") {
  Document d;
  TessMesh m;
  m.entity_id = "box1";
  m.xyz = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  m.nrm = {0, 0, 1, 0, 0, 1, 0, 0, 1};
  m.idx = {0, 1, 2};
  m.color = {0.1f, 0.2f, 0.3f};
  d.tess["box1"] = m;
  std::string bin;
  tess_map_to_bin(d.tess, &bin);
  REQUIRE(bin.size() >= 8);
  Document e;
  std::string err;
  REQUIRE(tess_map_from_bin(&e, bin, &err));
  REQUIRE(err.empty());
  REQUIRE(e.tess.count("box1"));
  REQUIRE(e.tess["box1"].xyz == m.xyz);
  REQUIRE(e.tess["box1"].idx == m.idx);
  REQUIRE(e.tess["box1"].color[1] == m.color[1]);
}

TEST_CASE("IPC kernel Ping AddBox DumpDoc") {
#ifndef OBRUSSA_KERNEL_EXE
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: OBRUSSA_KERNEL_EXE not set");
  SKIP("OBRUSSA_KERNEL_EXE not set");
#else
#ifdef _WIN32
  auto pf = std::filesystem::temp_directory_path() / "obrussa_ipc_port.txt";
  std::error_code ec;
  std::filesystem::remove(pf, ec);
  std::string cmd = std::string("\"") + OBRUSSA_KERNEL_EXE + "\" --port 0 --port-file \"" +
                    pf.string() + "\" --pack \"" + pack_path() + "\"";
  std::vector<char> buf(cmd.begin(), cmd.end());
  buf.push_back(0);
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  REQUIRE(CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                         nullptr, &si, &pi));
  CloseHandle(pi.hThread);
  ServerGuard server{pi.hProcess};
  uint16_t port = 0;
  for (int i = 0; i < 200; ++i) {
    std::ifstream f(pf);
    unsigned p = 0;
    if (f >> p && p > 0 && p < 65536) {
      port = static_cast<uint16_t>(p);
      break;
    }
    Sleep(20);
  }
  REQUIRE(port != 0);
  IpcClient cli;
  std::string err;
  REQUIRE(cli.connect_local(port, &err));
  auto ping = cli.call("Ping");
  REQUIRE(ping.ok);
  Json j = Json::obj();
  j.o["x"] = Json::number(40);
  j.o["y"] = Json::number(40);
  j.o["z"] = Json::number(40);
  auto box = cli.call("AddBox", j);
  REQUIRE(box.ok);
  Json faceq = Json::obj();
  faceq.o["x"] = Json::number(24);
  faceq.o["y"] = Json::number(8);
  faceq.o["z"] = Json::number(6);
  auto face_sn = cli.call("SnapQuery", faceq);
  REQUIRE(face_sn.ok);
  REQUIRE(face_sn.extra.at("kind").as_str() == "face");
  REQUIRE(face_sn.extra.at("x").as_num() == Catch::Approx(20).margin(1e-4));
  REQUIRE(face_sn.extra.at("y").as_num() == Catch::Approx(8).margin(1e-4));
  REQUIRE(face_sn.extra.at("z").as_num() == Catch::Approx(6).margin(1e-4));
  auto dump = cli.call("DumpDoc");
  REQUIRE(dump.ok);
  REQUIRE(dump.extra.at("doc").at("instances").kind == Json::ARR);
  REQUIRE(dump.extra.at("doc").at("instances").a.size() >= 1);
  REQUIRE_FALSE(dump.extra.has("tess"));
  Document tessdoc;
  REQUIRE(cli.fetch_tess(&tessdoc));
  REQUIRE(tessdoc.tess.size() >= 1);
  bool has_xyz = false;
  for (auto& kv : tessdoc.tess)
    if (!kv.second.xyz.empty() && !kv.second.idx.empty()) has_xyz = true;
  REQUIRE(has_xyz);
  REQUIRE(cli.call("NewDocument").ok);
  Json spec = Json::obj();
  spec.o["od_mm"] = Json::number(6);
  spec.o["r_min_mm"] = Json::number(33);
  spec.o["sys"] = Json::str("lv_signal");
  spec.o["solver"] = Json::str("cable");
  auto sid = cli.call("AddSpec", spec);
  REQUIRE(sid.ok);
  auto mkport = [&](double x, double ax) {
    Json p = Json::obj();
    p.o["x"] = Json::number(x);
    p.o["y"] = Json::number(0);
    p.o["z"] = Json::number(0);
    p.o["ax"] = Json::number(ax);
    p.o["ay"] = Json::number(0);
    p.o["az"] = Json::number(0);
    p.o["spec_id"] = Json::str(sid.id);
    return cli.call("DefinePort", p);
  };
  auto pa = mkport(0, 1);
  auto pb = mkport(1000, -1);
  REQUIRE(pa.ok);
  REQUIRE(pb.ok);
  Json tray = Json::obj();
  tray.o["x"] = Json::number(1100);
  tray.o["y"] = Json::number(80);
  tray.o["z"] = Json::number(80);
  tray.o["tx"] = Json::number(500);
  tray.o["ty"] = Json::number(0);
  tray.o["tz"] = Json::number(0);
  auto tb = cli.call("AddBox", tray);
  REQUIRE(tb.ok);
  Json cor = Json::obj();
  cor.o["solid"] = Json::str(tb.id);
  cor.o["prefer"] = Json::boolean(true);
  REQUIRE(cli.call("SetCorridor", cor).ok);
  Json rec = Json::obj();
  rec.o["a_port"] = Json::str(pa.id);
  rec.o["b_port"] = Json::str(pb.id);
  rec.o["spec_id"] = Json::str(sid.id);
  rec.o["seed"] = Json::number(0);
  auto rr = cli.call("RecommendRun", rec);
  INFO(rr.code << " " << rr.error);
  REQUIRE(rr.ok);
  REQUIRE(rr.extra.at("via").as_str() == "solve_worker");
  REQUIRE(rr.extra.at("worker_pid").as_num() > 0);
  REQUIRE(static_cast<DWORD>(rr.extra.at("worker_pid").as_num()) != pi.dwProcessId);
  Json jobs = Json::obj();
  Json ja = Json::obj();
  ja.o["a_port"] = Json::str(pa.id);
  ja.o["b_port"] = Json::str(pb.id);
  ja.o["spec_id"] = Json::str(sid.id);
  jobs.o["jobs"] = Json::arr({ja});
  auto qq = cli.call("RecommendQueue", jobs);
  INFO("queue " << qq.code << " " << qq.error);
  REQUIRE((qq.ok || qq.code == "VERIFY" || qq.code == "NO_PATH" || qq.code == "C-CLASH" ||
           qq.code == "START_BLOCKED"));
  Json cmt = Json::obj();
  cmt.o["run_id"] = Json::str(rr.id);
  REQUIRE(cli.call("CommitRun", cmt).ok);

  Json cyl = Json::obj();
  cyl.o["r"] = Json::number(10);
  cyl.o["h"] = Json::number(40);
  auto cy = cli.call("AddCyl", cyl);
  REQUIRE(cy.ok);

  Json place = Json::obj();
  place.o["body_id"] = Json::str(cy.extra.at("body_id").as_str());
  place.o["tx"] = Json::number(100);
  auto pl = cli.call("PlaceInstance", place);
  REQUIRE(pl.ok);

  Json mv = Json::obj();
  mv.o["id"] = Json::str(pl.id);
  mv.o["tx"] = Json::number(110);
  REQUIRE(cli.call("MoveInstance", mv).ok);

  Json md = Json::obj();
  md.o["a"] = Json::str(cy.id);
  md.o["b"] = Json::str(pl.id);
  REQUIRE(cli.call("MeasureDist", md).ok);

  Json cq = Json::obj();
  cq.o["setA"] = Json::arr({Json::str(cy.id)});
  cq.o["setB"] = Json::arr({Json::str(pl.id)});
  cq.o["clearance"] = Json::number(0);
  REQUIRE(cli.call("ClashQuery", cq).ok);

  Json corr = Json::obj();
  corr.o["solid"] = Json::str(cy.id);
  corr.o["prefer"] = Json::boolean(true);
  REQUIRE(cli.call("SetCorridor", corr).ok);
  corr.o["prefer"] = Json::str("forbid");
  REQUIRE(cli.call("SetCorridor", corr).ok);

  Json snap = Json::obj();
  snap.o["x"] = Json::number(3);
  snap.o["y"] = Json::number(3);
  snap.o["z"] = Json::number(3);
  auto sn = cli.call("SnapQuery", snap);
  REQUIRE(sn.ok);
  REQUIRE(sn.extra.at("x").as_num() == 0);
  REQUIRE(sn.extra.at("kind").as_str() == "endpoint");

  Json sk = Json::obj();
  sk.o["a_port"] = Json::str(pa.id);
  sk.o["b_port"] = Json::str(pb.id);
  sk.o["spec_id"] = Json::str(sid.id);
  sk.o["pts"] = Json::arr({Json::arr({Json::number(0), Json::number(0), Json::number(0)}),
                           Json::arr({Json::number(200), Json::number(0), Json::number(0)})});
  auto sket = cli.call("SketchRun", sk);
  REQUIRE(sket.ok);

  REQUIRE(cli.call("Undo").ok);
  REQUIRE(cli.call("Redo").ok);

  Json del = Json::obj();
  del.o["id"] = Json::str(sket.id);
  REQUIRE(cli.call("Delete", del).ok);

  auto step = (std::filesystem::temp_directory_path() / "obrussa_ipc.step").string();
  std::string serr;
  if (!require_occt("IPC kernel Ping AddBox DumpDoc")) return;
  REQUIRE(write_box_step(step, {30, 30, 30}, &serr));
  Json imp = Json::obj();
  imp.o["path"] = Json::str(step);
  REQUIRE(cli.call("ImportStep", imp).ok);

  auto obrussa_path = (std::filesystem::temp_directory_path() / "obrussa_ipc.obrussa").string();
  Json sv = Json::obj();
  sv.o["path"] = Json::str(obrussa_path);
  REQUIRE(cli.call("SaveObrussa", sv).ok);
  REQUIRE(cli.call("LoadObrussa", sv).ok);

  auto q = cli.call("Quit");
  REQUIRE(q.ok);
  WaitForSingleObject(pi.hProcess, 5000);
#else
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: Windows IPC spawn");
  SKIP("Windows IPC spawn");
#endif
#endif
}

TEST_CASE("C-SLOPE fails one flat waste segment even if net downhill") {
  auto s = fresh();
  Spec w;
  w.od_mm = 25;
  w.r_min_mm = 40;
  w.sys = SystemKind::water_waste;
  w.solver = SolverKind::pipe;
  w.slope_min = 0.02;
  auto sid = s.add_spec(w).id;
  Port a, b;
  a.p_local = {0, 0, 200};
  a.axis_local = {1, 0, 0};
  a.sys = SystemKind::water_waste;
  a.spec_id = sid;
  b.p_local = {500, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.sys = SystemKind::water_waste;
  b.spec_id = sid;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  auto sk = s.sketch_run(pa, pb, sid, {{0, 0, 200}, {500, 0, 200}, {500, 0, 0}});
  REQUIRE(sk.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  REQUIRE_FALSE(vr.ok);
  bool flat_fail = false;
  for (auto& c : vr.checks)
    if (c.id == "C-SLOPE" && !c.pass) flat_fail = true;
  REQUIRE(flat_fail);
  REQUIRE_FALSE(s.commit_run(sk.id).ok);
}

TEST_CASE("C-ZONE forbid uses solid occupancy not AABB") {
  if (!require_occt("C-ZONE forbid uses solid occupancy not AABB")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_zone_hole.step").string();
  std::string err;
  REQUIRE(write_holed_box_step(step, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  REQUIRE(s.apply("ImportStep", j).ok);
  auto iid = s.doc.instances.begin()->first;
  REQUIRE(s.set_corridor(iid, false, 1.0).ok);

  const double mid = kHoledBoxWid * 0.5;
  const Vec3 hole{kHoledBoxLen * 0.5, mid, mid};
  Aabb box = instance_aabb(s.doc, s.doc.instances.at(iid));
  REQUIRE(hole.x >= box.mn.x);
  REQUIRE(hole.x <= box.mx.x);

  auto spec_id = s.add_spec(cable_spec()).id;
  const Spec& spec = s.doc.specs.at(spec_id);
  Occupancy g = build_occupancy(s.doc, s.pack, spec, spec.sys, {-30, mid, mid},
                               {kHoledBoxLen + 30, mid, mid});
  int cx, cy, cz;
  REQUIRE(g.world_to_cell(hole, &cx, &cy, &cz));
  REQUIRE_FALSE(g.is_blocked(cx, cy, cz));
  Vec3 wall{kHoledBoxLen * 0.5, 8, mid};
  int wx, wy, wz;
  REQUIRE(g.world_to_cell(wall, &wx, &wy, &wz));
  REQUIRE(g.is_blocked(wx, wy, wz));

  Port a, b;
  a.p_local = {-30, mid, mid};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec_id;
  b.p_local = {kHoledBoxLen + 30, mid, mid};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec_id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec_id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(rec.id));
  REQUIRE(vr.ok);
  bool zone_ok = false;
  for (auto& c : vr.checks)
    if (c.id == "C-ZONE" && c.pass) zone_ok = true;
  REQUIRE(zone_ok);

  auto s2 = fresh();
  REQUIRE(s2.apply("ImportStep", j).ok);
  auto iid2 = s2.doc.instances.begin()->first;
  REQUIRE(s2.set_corridor(iid2, false, 1.0).ok);
  auto spec2 = s2.add_spec(cable_spec());
  Port wa, wb;
  wa.p_local = {-20, 8, mid};
  wa.axis_local = {1, 0, 0};
  wa.spec_id = spec2.id;
  wb.p_local = {kHoledBoxLen + 20, 8, mid};
  wb.axis_local = {-1, 0, 0};
  wb.spec_id = spec2.id;
  auto sk = s2.sketch_run(s2.define_port(wa).id, s2.define_port(wb).id, spec2.id,
                          {{-20, 8, mid}, {kHoledBoxLen + 20, 8, mid}});
  REQUIRE(sk.ok);
  auto vr2 = verify_run(s2.doc, s2.pack, s2.doc.runs.at(sk.id));
  REQUIRE_FALSE(vr2.ok);
  bool zone_fail = false;
  for (auto& c : vr2.checks)
    if (c.id == "C-ZONE" && !c.pass) zone_fail = true;
  REQUIRE(zone_fail);
  REQUIRE_FALSE(s2.commit_run(sk.id).ok);
}

TEST_CASE("forbid cylinder occupancy is solid not AABB") {
  auto s = fresh();
  auto cid = s.add_cyl(40, 80).id;
  REQUIRE(s.set_corridor(cid, false, 1.0).ok);
  auto spec_id = s.add_spec(cable_spec()).id;
  const Spec& spec = s.doc.specs.at(spec_id);
  Occupancy g = build_occupancy(s.doc, s.pack, spec, spec.sys, {-50, -50, -50}, {50, 50, 50});
  int cx, cy, cz;
  REQUIRE(g.world_to_cell({0, 0, 0}, &cx, &cy, &cz));
  REQUIRE(g.is_blocked(cx, cy, cz));
  int ax, ay, az;
  REQUIRE(g.world_to_cell({39, 39, 0}, &ax, &ay, &az));
  REQUIRE_FALSE(g.is_blocked(ax, ay, az));
}

TEST_CASE("SaveObrussa LoadObrussa roundtrip not autosave") {
  if (!require_occt("SaveObrussa LoadObrussa roundtrip not autosave")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_roundtrip_box.step").string();
  auto obrussa_path =
      (std::filesystem::temp_directory_path() / "obrussa_roundtrip_explicit.obrussa").string();
  std::string err;
  REQUIRE(write_box_step(step, {80, 40, 20}, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  auto o = s.apply("ImportStep", j);
  REQUIRE(o.ok);
  const auto autosave = o.extra.at("autosave").as_str();
  REQUIRE(autosave != obrussa_path);
  const int faces = count_doc_faces(s.doc);
  REQUIRE(faces >= 6);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {-80, 80, 10};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {160, 80, 10};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  REQUIRE(s.define_port(a).ok);
  REQUIRE(s.define_port(b).ok);
  REQUIRE(save_obrussa(s, obrussa_path, &err));
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, obrussa_path, &err));
  REQUIRE(count_doc_faces(s2.doc) == faces);
  REQUIRE(s2.doc.instances.size() == s.doc.instances.size());
  REQUIRE(s2.doc.tess.size() >= 1);
  REQUIRE_FALSE(s2.doc.tess.begin()->second.xyz.empty());
  auto pit = s2.doc.ports.begin();
  auto pa = pit->first;
  auto pb = std::next(pit)->first;
  auto rec = s2.recommend_run(pa, pb, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
}

TEST_CASE("ImportStep autosave B-Rep survives live-cache drop") {
  if (!require_occt("ImportStep autosave B-Rep survives live-cache drop")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_persist_box.step").string();
  std::string err;
  REQUIRE(write_box_step(step, {80, 40, 20}, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  auto o = s.apply("ImportStep", j);
  REQUIRE(o.ok);
  REQUIRE(o.extra.has("autosave"));
  const auto asp = o.extra.at("autosave").as_str();
  REQUIRE_FALSE(asp.empty());
  const int faces = count_doc_faces(s.doc);
  REQUIRE(faces >= 6);
  release_live_breps();
  REQUIRE(count_doc_faces(s.doc) == faces);

  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, asp, &err));
  REQUIRE(count_doc_faces(s2.doc) == faces);
  REQUIRE(s2.doc.instances.size() == s.doc.instances.size());
  auto spec = s2.add_spec(cable_spec());
  Port a, b;
  a.p_local = {-40, 200, 10};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {120, 200, 10};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s2.recommend_run(s2.define_port(a).id, s2.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
}

TEST_CASE("LoadPack marine.v1 overlay from command") {
  auto s = fresh();
  REQUIRE(s.pack.id == "automotive.v1");
  REQUIRE(s.pack.clearance(SystemKind::lv_power, SystemKind::lv_signal) == 50);
  Json j = Json::obj();
  j.o["path"] = Json::str(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json");
  auto o = s.apply("LoadPack", j);
  REQUIRE(o.ok);
  REQUIRE(s.pack.id == "marine.v1");
  REQUIRE(s.doc.rule_pack_id == "marine.v1");
  REQUIRE(o.extra.at("pack_id").as_str() == "marine.v1");
  REQUIRE(o.extra.at("lv_power_lv_signal").as_num() == 500);
  REQUIRE(s.pack.clearance(SystemKind::lv_power, SystemKind::lv_signal) == 500);
}

TEST_CASE("occupancy cap n_cells time table") {
  auto restore = occupancy_cell_cap();
  struct Row {
    long long cap;
    long long cells;
    double rec_s;
    std::string code;
    bool ok;
  };
  std::vector<Row> rows;
  const long long caps[] = {2'000'000, 5'000'000, 10'000'000, 20'000'000};
  for (long long cap : caps) {
    set_occupancy_cell_cap(cap);
    auto s = fresh();
    add_prefer_aabb(s, {0, 0, 0}, {1000, 0, 0}, 280);
    Xform xf;
    xf.t = {500, 0, 0};
    REQUIRE(s.add_box({60, 400, 400}, xf).ok);
    auto spec = s.add_spec(cable_spec());
    const Spec& sp = s.doc.specs.at(spec.id);
    Occupancy og = build_occupancy(s.doc, s.pack, sp, sp.sys, {0, 0, 0}, {1000, 0, 0});
    const long long cells = static_cast<long long>(og.nx) * og.ny * og.nz;
    Port a, b;
    a.p_local = {0, 0, 0};
    a.axis_local = {1, 0, 0};
    a.spec_id = spec.id;
    b.p_local = {1000, 0, 0};
    b.axis_local = {-1, 0, 0};
    b.spec_id = spec.id;
    auto t0 = std::chrono::steady_clock::now();
    auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    rows.push_back({cap, cells, sec, rec.code, rec.ok});
    WARN("cap=" << cap << " cells=" << cells << " rec_s=" << sec << " ok=" << rec.ok << " "
                << rec.code);
  }
  set_occupancy_cell_cap(restore);
  auto path = std::filesystem::path(OBRUSSA_BENCH_DIR).parent_path() / "occupancy_cap_table.log";
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  std::ofstream out(path);
  REQUIRE(out.good());
  out << "cap cells rec_s ok code\n";
  for (auto& r : rows)
    out << r.cap << " " << r.cells << " " << r.rec_s << " " << (r.ok ? 1 : 0) << " " << r.code
        << "\n";
  out.close();
  REQUIRE(rows.size() == 4);
  REQUIRE(occupancy_cell_cap() == kOccupancyCellCap);
  REQUIRE(rows.front().ok);
  REQUIRE(rows.front().rec_s < 8.0);
  REQUIRE(rows.back().cap == kOccupancyCellCapSpec);
  // Dense A* attempt: 2e7 · n_cells · G2 must be ≤8s to keep spec cap.
  if (rows.back().ok && rows.back().rec_s <= 8.0) {
    REQUIRE(kOccupancyCellCap == kOccupancyCellCapSpec);
    REQUIRE(rows.back().rec_s <= 8.0);
  } else {
    FAIL("2e7 G2 missed 8s: cells=" << rows.back().cells << " rec_s=" << rows.back().rec_s
                                    << " code=" << rows.back().code);
  }
}

TEST_CASE("B-Rep occupancy cavity free where tess flood is solid") {
  if (!require_occt("B-Rep occupancy cavity free where tess flood is solid")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_cavity.step").string();
  std::string err;
  REQUIRE(write_cavity_box_step(step, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  REQUIRE(s.apply("ImportStep", j).ok);
  auto spec_id = s.add_spec(cable_spec()).id;
  const Spec& spec = s.doc.specs.at(spec_id);
  const Vec3 cavity{kCavityPad + kCavityInner * 0.5, kCavityPad + kCavityInner * 0.5,
                    kCavityPad + kCavityInner * 0.5};
  const Vec3 wall{4, kCavityOuter * 0.5, kCavityOuter * 0.5};
  Occupancy tess = build_occupancy(s.doc, s.pack, spec, spec.sys, {-20, -20, -20}, {100, 100, 100},
                                   {}, true);
  Occupancy solid = build_occupancy(s.doc, s.pack, spec, spec.sys, {-20, -20, -20}, {100, 100, 100});
  int tx, ty, tz, sx, sy, sz, wx, wy, wz;
  REQUIRE(tess.world_to_cell(cavity, &tx, &ty, &tz));
  REQUIRE(solid.world_to_cell(cavity, &sx, &sy, &sz));
  REQUIRE(solid.world_to_cell(wall, &wx, &wy, &wz));
  REQUIRE(tess.is_blocked(tx, ty, tz));
  REQUIRE_FALSE(solid.is_blocked(sx, sy, sz));
  REQUIRE(solid.is_blocked(wx, wy, wz));
  Aabb box = instance_aabb(s.doc, s.doc.instances.begin()->second);
  REQUIRE(cavity.x >= box.mn.x);
  REQUIRE(cavity.x <= box.mx.x);
}

TEST_CASE("candidate_n diversity forbids first sweep volume") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto pa = s.define_port(a);
  auto pb = s.define_port(b);
  auto cands = solve_candidates(s.doc, s.pack, s.doc.ports.at(pa.id), s.doc.ports.at(pb.id),
                                s.doc.specs.at(spec.id), 0);
  int n_ok = 0;
  for (auto& c : cands)
    if (c.ok) ++n_ok;
  INFO("n_ok=" << n_ok << " n=" << cands.size());
  REQUIRE(n_ok >= 3);
  const double od = s.doc.specs.at(spec.id).od_mm;
  const Vec3 pA = port_world_p(s.doc, s.doc.ports.at(pa.id));
  const Vec3 pB = port_world_p(s.doc, s.doc.ports.at(pb.id));
  auto core = [&](const std::vector<Segment>& segs) {
    std::vector<Segment> out;
    for (auto& e : segs) {
      if ((e.a - pA).length() < 80 && (e.b - pA).length() < 80) continue;
      if ((e.a - pB).length() < 80 && (e.b - pB).length() < 80) continue;
      out.push_back(e);
    }
    return out;
  };
  auto overlap = [&](const std::vector<Segment>& A, const std::vector<Segment>& B) {
    auto a = core(A), b = core(B);
    REQUIRE_FALSE(a.empty());
    REQUIRE_FALSE(b.empty());
    for (auto& u : a)
      for (auto& v : b)
        if (capsule_surface_dist(u.a, u.b, od / 2.0, v.a, v.b, od / 2.0) < -0.05) return true;
    return false;
  };
  REQUIRE_FALSE(overlap(cands[0].segs, cands[1].segs));
  REQUIRE_FALSE(overlap(cands[0].segs, cands[2].segs));
  REQUIRE_FALSE(overlap(cands[1].segs, cands[2].segs));
}

TEST_CASE("MakePipeShell fail-closed no cylinder-sphere verified") {
  if (!require_occt("MakePipeShell fail-closed no cylinder-sphere verified")) return;
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {100, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, spec.id,
                         {{0, 0, 0}, {50, 0, 0}});
  REQUIRE(sk.ok);
  REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::draft);
  std::vector<std::string> ids;
  for (auto& kv : s.doc.segments)
    if (kv.second.run_id == sk.id) ids.push_back(kv.first);
  REQUIRE(ids.size() >= 1);
  s.doc.segments[ids[0]].a = {0, 0, 0};
  s.doc.segments[ids[0]].b = {10, 0, 0};
  if (ids.size() == 1) {
    Segment extra;
    extra.id = make_ulid();
    extra.run_id = sk.id;
    extra.i = 1;
    extra.a = {80, 80, 80};
    extra.b = {90, 80, 80};
    s.doc.segments[extra.id] = extra;
  } else {
    s.doc.segments[ids.back()].a = {80, 80, 80};
    s.doc.segments[ids.back()].b = {90, 80, 80};
  }
  auto sw = sweep_run_solid(run_segments(s.doc, sk.id), s.doc.specs.at(spec.id).od_mm);
  REQUIRE_FALSE(sw.ok);
  auto cmt = s.commit_run(sk.id);
  REQUIRE_FALSE(cmt.ok);
  REQUIRE(s.doc.runs.at(sk.id).status != RunStatus::verified);
}

TEST_CASE("pack_id persists in .obrussa and jobs table is used") {
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json");
  REQUIRE(s.apply("LoadPack", j).ok);
  REQUIRE(s.doc.rule_pack_id == "marine.v1");
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  Json jobs = Json::arr();
  Json job = Json::obj();
  job.o["a_port"] = Json::str(pa);
  job.o["b_port"] = Json::str(pb);
  job.o["spec_id"] = Json::str(spec.id);
  jobs.a.push_back(job);
  REQUIRE(s.recommend_queue(jobs).ok);
  REQUIRE_FALSE(s.jobs.empty());
  auto path = (std::filesystem::temp_directory_path() / "obrussa_pack_jobs.obrussa").string();
  std::string err;
  REQUIRE(save_obrussa(s, path, &err));
  Session s2;
  REQUIRE(s2.load_pack_file(pack_path(), &err));
  REQUIRE(s2.pack.id == "automotive.v1");
  REQUIRE(load_obrussa(&s2, path, &err));
  REQUIRE(s2.doc.rule_pack_id == "marine.v1");
  REQUIRE_FALSE(s2.jobs.empty());
  Json ld = Json::obj();
  ld.o["path"] = Json::str(path);
  Session s3;
  REQUIRE(s3.load_pack_file(pack_path(), &err));
  auto o = s3.apply("LoadObrussa", ld);
  REQUIRE(o.ok);
  REQUIRE(o.extra.at("pack_id").as_str() == "marine.v1");
  REQUIRE(s3.pack.id == "marine.v1");
  REQUIRE(s3.doc.rule_pack_id == "marine.v1");
  REQUIRE_FALSE(s3.jobs.empty());
}

TEST_CASE("undo inverse ops after import not full-document snapshot") {
  if (!require_occt("undo inverse ops after import not full-document snapshot")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_g10_undo.step").string();
  std::string err;
  REQUIRE(write_compound_step(step, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  auto imp = s.apply("ImportStep", j);
  REQUIRE(imp.ok);
  const int faces0 = count_doc_faces(s.doc);
  REQUIRE(faces0 >= kG10FaceMin);
  REQUIRE(s.doc.rule_pack_id == "automotive.v1");
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {-80, 400, 400};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {800, 400, 400};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto pa = s.define_port(a);
  auto pb = s.define_port(b);
  REQUIRE(pa.ok);
  REQUIRE(pb.ok);
  auto sk = s.sketch_run(pa.id, pb.id, spec.id, {{-80, 400, 400}, {-40, 400, 400}});
  REQUIRE(sk.ok);
  REQUIRE(s.doc.runs.count(sk.id));
  const int faces_sk = count_doc_faces(s.doc);
  auto box = s.add_box({10, 10, 10});
  REQUIRE(box.ok);
  const int faces1 = count_doc_faces(s.doc);
  REQUIRE(faces1 > faces_sk);
  REQUIRE_FALSE(s.undo_stack.empty());
  REQUIRE(s.undo_stack.back().inverse.find("\"op\":\"erase\"") != std::string::npos);
  REQUIRE(s.undo_stack.back().inverse.size() < 4096);
  REQUIRE(s.undo_stack.back().inverse.find("xyz") == std::string::npos);
  REQUIRE(s.undo().ok);
  REQUIRE(count_doc_faces(s.doc) == faces_sk);
  REQUIRE(s.doc.runs.count(sk.id));
  REQUIRE(s.doc.rule_pack_id == "automotive.v1");
  REQUIRE(s.undo().ok);
  REQUIRE_FALSE(s.doc.runs.count(sk.id));
  REQUIRE(s.redo().ok);
  REQUIRE(s.doc.runs.count(sk.id));
  REQUIRE(s.redo().ok);
  REQUIRE(count_doc_faces(s.doc) == faces1);
}

TEST_CASE("worker Recommend through imported hole uses B-Rep snapshot") {
#ifndef OBRUSSA_KERNEL_EXE
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: OBRUSSA_KERNEL_EXE not set");
  SKIP("OBRUSSA_KERNEL_EXE not set");
#else
#ifdef _WIN32
  if (!require_occt("worker Recommend through imported hole uses B-Rep snapshot")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_worker_hole.step").string();
  std::string serr;
  REQUIRE(write_holed_box_step(step, &serr));
  auto pf = std::filesystem::temp_directory_path() / "obrussa_worker_hole_port.txt";
  std::error_code ec;
  std::filesystem::remove(pf, ec);
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  std::string cmd = std::string("\"") + OBRUSSA_KERNEL_EXE + "\" --port 0 --port-file \"" +
                    pf.string() + "\" --pack \"" + pack_path() + "\"";
  std::vector<char> buf(cmd.begin(), cmd.end());
  buf.push_back(0);
  REQUIRE(CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                         nullptr, &si, &pi));
  CloseHandle(pi.hThread);
  ServerGuard server{pi.hProcess};
  uint16_t port = 0;
  for (int i = 0; i < 200; ++i) {
    std::ifstream f(pf);
    unsigned p = 0;
    if (f >> p && p > 0 && p < 65536) {
      port = static_cast<uint16_t>(p);
      break;
    }
    Sleep(20);
  }
  REQUIRE(port != 0);
  IpcClient cli;
  std::string err;
  REQUIRE(cli.connect_local(port, &err));
  Json imp = Json::obj();
  imp.o["path"] = Json::str(step);
  auto io = cli.call("ImportStep", imp);
  REQUIRE(io.ok);
  Json spec = Json::obj();
  spec.o["od_mm"] = Json::number(6);
  spec.o["r_min_mm"] = Json::number(33);
  spec.o["sys"] = Json::str("lv_signal");
  spec.o["solver"] = Json::str("cable");
  auto sid = cli.call("AddSpec", spec);
  REQUIRE(sid.ok);
  const double mid = kHoledBoxWid * 0.5;
  auto mkport = [&](double x) {
    Json p = Json::obj();
    p.o["x"] = Json::number(x);
    p.o["y"] = Json::number(mid);
    p.o["z"] = Json::number(mid);
    p.o["ax"] = Json::number(x < 0 ? 1 : -1);
    p.o["ay"] = Json::number(0);
    p.o["az"] = Json::number(0);
    p.o["spec_id"] = Json::str(sid.id);
    return cli.call("DefinePort", p);
  };
  auto pa = mkport(-30);
  auto pb = mkport(kHoledBoxLen + 30);
  REQUIRE(pa.ok);
  REQUIRE(pb.ok);
  Json rec = Json::obj();
  rec.o["a_port"] = Json::str(pa.id);
  rec.o["b_port"] = Json::str(pb.id);
  rec.o["spec_id"] = Json::str(sid.id);
  rec.o["seed"] = Json::number(0);
  auto rr = cli.call("RecommendRun", rec);
  INFO(rr.code << " " << rr.error);
  REQUIRE(rr.ok);
  REQUIRE(rr.extra.at("via").as_str() == "solve_worker");
  REQUIRE(rr.extra.at("worker_pid").as_num() > 0);
  REQUIRE(static_cast<DWORD>(rr.extra.at("worker_pid").as_num()) != pi.dwProcessId);
  auto dump = cli.call("DumpDoc");
  REQUIRE(dump.ok);
  REQUIRE_FALSE(dump.extra.has("tess"));
  std::string derr;
  Document d = Document::from_json(dump.extra.at("doc"), &derr);
  REQUIRE(derr.empty());
  REQUIRE(d.runs.count(rr.id));
  const Vec3 hole{kHoledBoxLen * 0.5, mid, mid};
  REQUIRE(run_crosses_yz_disk(d, rr.id, hole.x, hole.y, hole.z, kHoledBoxHoleR - 6));
  cli.call("Quit");
  WaitForSingleObject(pi.hProcess, 5000);
#else
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: Windows IPC spawn");
  SKIP("Windows IPC spawn");
#endif
#endif
}

TEST_CASE("worker Recommend refuses before the worker like recommend_run", "[vc]") {
#ifndef OBRUSSA_KERNEL_EXE
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: OBRUSSA_KERNEL_EXE not set");
  SKIP("OBRUSSA_KERNEL_EXE not set");
#else
#ifdef _WIN32
  auto pf = std::filesystem::temp_directory_path() / "obrussa_worker_refuse_port.txt";
  std::error_code ec;
  std::filesystem::remove(pf, ec);
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  std::string cmd = std::string("\"") + OBRUSSA_KERNEL_EXE + "\" --port 0 --port-file \"" +
                    pf.string() + "\" --pack \"" + pack_path() + "\"";
  std::vector<char> buf(cmd.begin(), cmd.end());
  buf.push_back(0);
  REQUIRE(CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                         nullptr, &si, &pi));
  CloseHandle(pi.hThread);
  ServerGuard server{pi.hProcess};
  uint16_t port = 0;
  for (int i = 0; i < 200; ++i) {
    std::ifstream f(pf);
    unsigned p = 0;
    if (f >> p && p > 0 && p < 65536) {
      port = static_cast<uint16_t>(p);
      break;
    }
    Sleep(20);
  }
  REQUIRE(port != 0);
  IpcClient cli;
  std::string err;
  REQUIRE(cli.connect_local(port, &err));
  // An hv24 cable from x = 0 (+x) to x = bx (-x) past one box; the box is a tray when prefer.
  std::string box_id;
  auto recommend = [&](double bx, Vec3 size, Vec3 t, bool prefer) {
    REQUIRE(cli.call("NewDocument").ok);
    Json spec = Json::obj();
    spec.o["od_mm"] = Json::number(24);
    spec.o["r_min_mm"] = Json::number(192);
    spec.o["sys"] = Json::str("hv");
    spec.o["solver"] = Json::str("cable");
    auto sid = cli.call("AddSpec", spec);
    REQUIRE(sid.ok);
    Json box = Json::obj();
    box.o["x"] = Json::number(size.x);
    box.o["y"] = Json::number(size.y);
    box.o["z"] = Json::number(size.z);
    box.o["tx"] = Json::number(t.x);
    box.o["ty"] = Json::number(t.y);
    box.o["tz"] = Json::number(t.z);
    auto bo = cli.call("AddBox", box);
    REQUIRE(bo.ok);
    box_id = bo.id;
    if (prefer) {
      Json c = Json::obj();
      c.o["solid"] = Json::str(bo.id);
      c.o["prefer"] = Json::boolean(true);
      REQUIRE(cli.call("SetCorridor", c).ok);
    }
    auto mkport = [&](double x) {
      Json p = Json::obj();
      p.o["x"] = Json::number(x);
      p.o["y"] = Json::number(0);
      p.o["z"] = Json::number(0);
      p.o["ax"] = Json::number(x <= 0 ? 1 : -1);
      p.o["ay"] = Json::number(0);
      p.o["az"] = Json::number(0);
      p.o["spec_id"] = Json::str(sid.id);
      return cli.call("DefinePort", p);
    };
    auto pa = mkport(0);
    auto pb = mkport(bx);
    REQUIRE(pa.ok);
    REQUIRE(pb.ok);
    Json rec = Json::obj();
    rec.o["a_port"] = Json::str(pa.id);
    rec.o["b_port"] = Json::str(pb.id);
    rec.o["spec_id"] = Json::str(sid.id);
    rec.o["seed"] = Json::number(0);
    return cli.call("RecommendRun", rec);
  };
  {
    // The box's face x = 40 is inside a's 47.95 mm stub: C-CLASH fails every run.
    auto rr = recommend(600, {100, 200, 200}, {90, 0, 0}, false);
    INFO(rr.code << " " << rr.error);
    REQUIRE_FALSE(rr.ok);
    CHECK(rr.code == "START_BLOCKED");
    CHECK(rr.error == "STUB_CLASH");
    CHECK(rr.extra.at("stub").as_str() == "cap");
    CHECK(rr.extra.at("inst").as_str() == box_id);
    CHECK_FALSE(rr.extra.has("via"));
  }
  {
    // V-b's bend case: the tray runs parallel 480 mm off the axis.
    auto rr = recommend(2000, {2400, 40, 40}, {1000, 480, 0}, true);
    INFO(rr.code << " " << rr.error);
    REQUIRE_FALSE(rr.ok);
    CHECK(rr.code == "NO_SUPPORT");
    CHECK(rr.error == "bend_a");
    CHECK(rr.extra.at("bound").as_str() == "lateral");
    CHECK_FALSE(rr.extra.has("via"));
  }
  auto dump = cli.call("DumpDoc");
  REQUIRE(dump.ok);
  std::string derr;
  Document d = Document::from_json(dump.extra.at("doc"), &derr);
  REQUIRE(derr.empty());
  CHECK(d.runs.empty());
  cli.call("Quit");
  WaitForSingleObject(pi.hProcess, 5000);
#else
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: Windows IPC spawn");
  SKIP("Windows IPC spawn");
#endif
#endif
}

TEST_CASE("Reverify stale OK and CommitRun rejects stale") {
  auto s = fresh();
  Xform xf;
  xf.t = {2000, 0, 0};
  auto box = s.add_box({50, 50, 50}, xf);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  Xform xf2 = xf;
  xf2.t.x += 10;
  REQUIRE(s.move_instance(box.id, xf2).ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::stale);
  auto c = s.commit_run(rec.id);
  REQUIRE_FALSE(c.ok);
  REQUIRE(c.code == "NOT_COMMITTING");
  auto rv = s.reverify(rec.id);
  INFO(rv.code << " " << rv.error);
  REQUIRE(rv.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  REQUIRE(s.commit_run(rec.id).ok);
}

TEST_CASE("Reverify NG marks failed") {
  auto s = fresh();
  Xform xf;
  xf.t = {2000, 0, 0};
  auto box = s.add_box({80, 80, 80}, xf);
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  Xform onto;
  onto.t = {200, 0, 0};
  REQUIRE(s.move_instance(box.id, onto).ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::stale);
  auto rv = s.reverify(rec.id);
  REQUIRE_FALSE(rv.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::failed);
  REQUIRE_FALSE(s.commit_run(rec.id).ok);
}

TEST_CASE("SketchRun draft CommitRun Verify OK") {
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
  auto c = s.commit_run(sk.id);
  INFO(c.code << " " << c.error);
  REQUIRE(c.ok);
  REQUIRE(s.doc.runs.at(sk.id).status == RunStatus::verified);
}

TEST_CASE("shapes tess TES1 blob roundtrip and created") {
  auto s = fresh();
  REQUIRE_FALSE(s.doc.created.empty());
  REQUIRE(s.add_box({40, 40, 40}).ok);
  auto path = (std::filesystem::temp_directory_path() / "obrussa_tess_blob.obrussa").string();
  std::string err;
  REQUIRE(save_obrussa(s, path, &err));
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, path, &err, false));
  REQUIRE(s2.doc.created == s.doc.created);
  REQUIRE_FALSE(s2.doc.tess.empty());
  REQUIRE_FALSE(s2.doc.tess.begin()->second.xyz.empty());
  REQUIRE(s2.doc.tess.begin()->second.idx.size() >= 12);
  std::string tes1;
  tess_map_to_bin(s2.doc.tess, &tes1);
  REQUIRE(tes1.size() >= 8);
  REQUIRE(static_cast<unsigned char>(tes1[0]) == 'T');
  REQUIRE(static_cast<unsigned char>(tes1[1]) == 'E');
  REQUIRE(static_cast<unsigned char>(tes1[2]) == 'S');
  REQUIRE(static_cast<unsigned char>(tes1[3]) == '1');
}

TEST_CASE("G10 SaveObrussa p95", "[g10][.]") {
  if (!require_occt("G10 SaveObrussa p95")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_g10_save.step").string();
  std::string err;
  REQUIRE(write_compound_step(step, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  REQUIRE(s.apply("ImportStep", j).ok);
  REQUIRE_FALSE(s.doc.created.empty());
  auto obrussa = (std::filesystem::temp_directory_path() / "obrussa_g10_save.obrussa").string();
  std::vector<double> secs;
  for (int i = 0; i < 10; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    REQUIRE(save_obrussa(s, obrussa, &err));
    secs.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(secs.begin(), secs.end());
  const double p95 = secs[static_cast<size_t>(std::ceil(0.95 * secs.size()) - 1)];
  WARN("save p95=" << p95 << " max=" << secs.back());
  REQUIRE(p95 <= 2.0);
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, obrussa, &err, false));
  REQUIRE(s2.doc.tess.size() >= s.doc.instances.size());
}

TEST_CASE("ImportStep extra.fails per-entity list") {
  auto s = fresh();
  auto bad = (std::filesystem::temp_directory_path() / "obrussa_bad.step").string();
  {
    std::ofstream f(bad);
    f << "not a step file\n";
  }
  Json j = Json::obj();
  j.o["path"] = Json::str(bad);
  auto o = s.apply("ImportStep", j);
  REQUIRE_FALSE(o.ok);
  REQUIRE(o.extra.at("fails").kind == Json::ARR);
  REQUIRE(o.extra.at("fails").a.size() >= 1);
  REQUIRE_FALSE(o.extra.at("fails").a[0].at("code").as_str().empty());
  REQUIRE(o.extra.at("n_fail").as_num() >= 1);

  const char* nist = std::getenv("OBRUSSA_NIST_STEP");
  if (!nist || !*nist || !std::filesystem::exists(nist)) {
    if (env_on("OBRUSSA_REQUIRE_NIST")) FAIL("OBRUSSA_NIST_STEP missing");
    return;
  }
  if (!require_occt("ImportStep extra.fails per-entity list")) return;
  Json n = Json::obj();
  n.o["path"] = Json::str(nist);
  auto ok = s.apply("ImportStep", n);
  REQUIRE(ok.ok);
  REQUIRE(ok.extra.at("n_fail").as_num() == 0);
  REQUIRE(ok.extra.at("fails").kind == Json::ARR);
  REQUIRE(ok.extra.at("fails").a.empty());
}

TEST_CASE("BRepMesh Angle is 0.35 rad") {
  REQUIRE(kTessAngleRad == Catch::Approx(0.35));
}

TEST_CASE("BRepExtrema timeout fail-closed") {
  if (!require_occt("BRepExtrema timeout fail-closed")) return;
  auto restore = extrema_timeout_s();
  set_extrema_timeout_s(0);
  auto s = fresh();
  Xform xf;
  xf.t = {200, 0, 0};
  REQUIRE(s.add_box({40, 40, 40}, xf).ok);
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
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  bool to = false;
  for (auto& c : vr.checks)
    if (!c.pass && c.detail == "EXTREMA_TIMEOUT") to = true;
  REQUIRE_FALSE(vr.ok);
  REQUIRE(to);
  REQUIRE_FALSE(s.commit_run(sk.id).ok);
  REQUIRE(s.doc.runs.at(sk.id).status != RunStatus::verified);
  set_extrema_timeout_s(restore);
}

TEST_CASE("candidate N UI extra is verified-only") {
  auto s = fresh();
  add_prefer_box(s, {900, 40, 40}, {400, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {800, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  REQUIRE(rec.extra.at("candidates").kind == Json::ARR);
  const int n = static_cast<int>(rec.extra.at("n_verified").as_num());
  REQUIRE(n >= 1);
  REQUIRE(static_cast<int>(rec.extra.at("candidates").a.size()) == n);
  for (auto& e : rec.extra.at("candidates").a) REQUIRE(e.at("ok").as_bool());
  REQUIRE(s.last_cands.size() == static_cast<size_t>(n));
  if (n >= 2) {
    auto p = s.recommend_pick(1);
    REQUIRE(p.ok);
    REQUIRE(p.id != rec.id);
  }
}

TEST_CASE("inflated start resample offset exit leaves through an S-bend") {
  // The offset exit is 12 mm off the port axis. V-a2 left for it on a line leaning atan(12/45) = 14.9°
  // and failed C-STRAIGHT; V-c2 reaches it through two r_min knees after 2×OD + ε along the axis.
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  const Spec& sp = s.doc.specs.at(spec.id);
  const double L = std::max(2.0 * sp.od_mm + sp.r_min_mm, 10.0);
  Xform xf;
  xf.t = {L, 0, 0};
  REQUIRE(s.add_box({12, 12, 12}, xf).ok);
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  // Along the axis first, then around the box.
  auto segs = run_segments(s.doc, rec.id);
  REQUIRE(segs.front().kind == SegmentKind::line);
  REQUIRE(segs.front().b.y == 0);
  REQUIRE(segs.front().b.z == 0);
  REQUIRE(segs.front().b.x >= 2.0 * sp.od_mm);
}

TEST_CASE("port bubble does not uncarve od/2 clash band") {
  if (!require_occt("port bubble does not uncarve od/2 clash band")) return;
  auto s = fresh();
  REQUIRE(s.add_box({80, 80, 80}).ok);
  // The port is 5mm off the box's surface (x=40) with its axis parallel to the surface. od/2 = 12, so
  // the stub digs 7mm into the box. If carve frees these cells the solver commits that path and
  // dies on C-CLASH: that is what this test has to catch.
  // With the axis pointing away from the box the stub leaves at once and the defect does not show. That
  // would be an empty guard that passes before the fix too.
  add_prefer_aabb(s, {45, 0, 0}, {45, 400, 0}, 80);
  Spec sp;
  sp.od_mm = 24;
  sp.r_min_mm = 192;
  sp.sys = SystemKind::hv;
  sp.solver = SolverKind::cable;
  auto spec = s.add_spec(sp);
  Port a, b;
  a.p_local = {45, 0, 0};
  a.axis_local = {0, 1, 0};
  a.spec_id = spec.id;
  b.p_local = {45, 400, 0};
  b.axis_local = {0, -1, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.code != "C-CLASH");
  if (rec.ok) REQUIRE(verify_run(s.doc, s.pack, s.doc.runs.at(rec.id)).ok);
}

TEST_CASE("SketchRun SELF_CLASH writes no Run") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {100, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  const auto n = s.doc.runs.size();
  const auto seq = s.doc.journal_seq;
  auto sk = s.sketch_run(pa, pb, spec.id,
                         {{0, 0, 0}, {100, 0, 0}, {100, 50, 0}, {50, 50, 0}, {50, -20, 0}});
  REQUIRE_FALSE(sk.ok);
  REQUIRE(sk.code == "SELF_CLASH");
  REQUIRE(s.doc.runs.size() == n);
  REQUIRE(s.doc.journal_seq == seq);
}

TEST_CASE("C-STRAIGHT port B fail and pass") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;

  auto fail = s.sketch_run(pa, pb, spec.id, {{0, 0, 0}, {200, 0, 0}, {200, 20, 0}, {205, 20, 0}});
  REQUIRE(fail.ok);
  auto vr_fail = verify_run(s.doc, s.pack, s.doc.runs.at(fail.id));
  bool b_fail = false, a_ok = false;
  for (auto& c : vr_fail.checks) {
    if (c.id != "C-STRAIGHT") continue;
    if (c.detail == "port A") a_ok = c.pass;
    if (c.detail == "port B") b_fail = !c.pass;
  }
  REQUIRE(a_ok);
  REQUIRE(b_fail);
  REQUIRE_FALSE(vr_fail.ok);

  auto pass = s.sketch_run(pa, pb, spec.id, {{0, 0, 0}, {380, 0, 0}, {400, 0, 0}});
  REQUIRE(pass.ok);
  auto vr_pass = verify_run(s.doc, s.pack, s.doc.runs.at(pass.id));
  int n_straight = 0, n_ok = 0;
  for (auto& c : vr_pass.checks) {
    if (c.id != "C-STRAIGHT") continue;
    ++n_straight;
    if (c.pass) ++n_ok;
  }
  REQUIRE(n_straight == 2);
  REQUIRE(n_ok == 2);
}

TEST_CASE("DefinePort axis unit length roundtrip AXIS_ZERO") {
  auto s = fresh();
  Port z;
  z.axis_local = {0, 0, 0};
  auto bad = s.define_port(z);
  REQUIRE_FALSE(bad.ok);
  REQUIRE(bad.code == "AXIS_ZERO");

  Port p;
  p.axis_local = {3, 0, 0};
  p.p_local = {1, 2, 3};
  auto id = s.define_port(p).id;
  REQUIRE(s.doc.ports.at(id).axis_local.length() == Catch::Approx(1.0).margin(1e-12));
  auto dump = s.apply("DumpDoc", Json::obj());
  REQUIRE(dump.ok);
  const Json& ports = dump.extra.at("doc").at("ports");
  REQUIRE(ports.kind == Json::ARR);
  bool found = false;
  for (auto& e : ports.a) {
    if (e.at("id").as_str() != id) continue;
    found = true;
    const Json& ax = e.at("axis_local");
    Vec3 v{ax.a[0].as_num(), ax.a[1].as_num(), ax.a[2].as_num()};
    REQUIRE(v.length() == Catch::Approx(1.0).margin(1e-12));
  }
  REQUIRE(found);

  auto tmp = std::filesystem::temp_directory_path() / "obrussa_axis.obrussa";
  REQUIRE(save_obrussa(s, tmp.string(), nullptr));
  Session t;
  std::string err;
  REQUIRE(t.load_pack_file(pack_path(), &err));
  REQUIRE(load_obrussa(&t, tmp.string(), &err));
  REQUIRE(t.doc.ports.at(id).axis_local.length() == Catch::Approx(1.0).margin(1e-12));
}

TEST_CASE("PlaceInstance MoveInstance reject scale keep identity-R") {
  auto s = fresh();
  auto box = s.add_box({10, 10, 10});
  REQUIRE(box.ok);
  auto body = box.extra.at("body_id").as_str();
  const auto n = s.doc.instances.size();
  const auto seq = s.doc.journal_seq;
  Xform scaled;
  scaled.r[0] = 2;
  auto badp = s.place_instance(body, scaled);
  REQUIRE_FALSE(badp.ok);
  REQUIRE(badp.code == "SCALE");
  REQUIRE(s.doc.instances.size() == n);
  REQUIRE(s.doc.journal_seq == seq);

  Xform shear;
  shear.r[1] = 0.5;
  REQUIRE_FALSE(s.place_instance(body, shear).ok);
  REQUIRE(s.doc.instances.size() == n);

  Xform id;
  id.t = {40, 0, 0};
  auto okp = s.place_instance(body, id);
  REQUIRE(okp.ok);

  Xform old = s.doc.instances.at(box.id).xform;
  Xform badm;
  badm.t = {5, 0, 0};
  badm.r[0] = 2;
  auto mv = s.move_instance(box.id, badm);
  REQUIRE_FALSE(mv.ok);
  REQUIRE(mv.code == "SCALE");
  REQUIRE(s.doc.instances.at(box.id).xform.t.x == Catch::Approx(old.t.x));
  REQUIRE(s.doc.instances.at(box.id).xform.r[0] == Catch::Approx(1.0));

  Xform snap;
  snap.t = {12, 0, 0};
  REQUIRE(s.move_instance(box.id, snap).ok);
  REQUIRE(s.doc.instances.at(box.id).xform.t.x == Catch::Approx(12.0));
}

TEST_CASE("CableSolver bend extra 15 next to pipe 80") {
  REQUIRE(kCableBendExtra == 15);
  REQUIRE(kPipeElbowExtra == 80);
  auto s = fresh();
  REQUIRE(s.pack.cable_bend_extra == 15);
  REQUIRE(s.pack.pipe_elbow_extra == 80);
  REQUIRE(s.pack.wall_band_cells == 0);
  REQUIRE(s.pack.queue_order.front() == "hv");
}

TEST_CASE("ScoreRun length and pack queue_order") {
  auto s = fresh();
  add_prefer_box(s, {1100, 40, 40}, {500, 0, 0});
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {1000, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  REQUIRE(rec.extra.has("score"));
  REQUIRE(rec.extra.at("score").at("length_mm").as_num() <= 1000 * 1.05);
  auto sc = s.apply("ScoreRun", [&] {
    Json j = Json::obj();
    j.o["run_id"] = Json::str(rec.id);
    return j;
  }());
  REQUIRE(sc.ok);
  REQUIRE(sc.extra.at("score").at("length_mm").as_num() ==
          Catch::Approx(rec.extra.at("score").at("length_mm").as_num()));
}

TEST_CASE("wall millicost discounts cells beside solids") {
  auto s = fresh();
  REQUIRE(s.add_box({80, 80, 80}).ok);
  s.pack.wall_band_cells = 1;
  s.pack.wall_milli = 700;
  auto spec_id = s.add_spec(cable_spec()).id;
  const Spec& spec = s.doc.specs.at(spec_id);
  Occupancy g = build_occupancy(s.doc, s.pack, spec, spec.sys, {-120, -120, -120}, {120, 120, 120});
  int x, y, z;
  REQUIRE(g.world_to_cell({0, 0, 0}, &x, &y, &z));
  REQUIRE(g.is_blocked(x, y, z));
  int fx = -1;
  for (int i = 1; i < g.nx - x; ++i) {
    if (!g.is_blocked(x + i, y, z)) {
      fx = x + i;
      break;
    }
  }
  REQUIRE(fx >= 0);
  REQUIRE(g.cost_at(fx, y, z) < 0.8);
}

TEST_CASE("RecommendQueue respects pack queue_order") {
  auto s = fresh();
  s.pack.queue_order = {"lv_signal", "hv"};
  Spec hv;
  hv.od_mm = 10;
  hv.r_min_mm = 8 * 10 + 5;
  hv.sys = SystemKind::hv;
  hv.solver = SolverKind::cable;
  Spec lv = cable_spec();
  auto hid = s.add_spec(hv).id;
  auto lid = s.add_spec(lv).id;
  auto mk = [&](double y, const std::string& spec, SystemKind sys) {
    Port p;
    p.p_local = {0, y, 0};
    p.axis_local = {1, 0, 0};
    p.sys = sys;
    p.spec_id = spec;
    auto a = s.define_port(p).id;
    p.p_local.x = 400;
    p.axis_local = {-1, 0, 0};
    auto b = s.define_port(p).id;
    return std::pair<std::string, std::string>{a, b};
  };
  auto hp = mk(0, hid, SystemKind::hv);
  auto lp = mk(200, lid, SystemKind::lv_signal);
  Json jobs = Json::arr();
  auto job = [](const std::string& a, const std::string& b, const std::string& spec) {
    Json j = Json::obj();
    j.o["a_port"] = Json::str(a);
    j.o["b_port"] = Json::str(b);
    j.o["spec_id"] = Json::str(spec);
    j.o["seed"] = Json::number(0);
    return j;
  };
  jobs.a.push_back(job(hp.first, hp.second, hid));
  jobs.a.push_back(job(lp.first, lp.second, lid));
  Json payload = Json::obj();
  payload.o["jobs"] = jobs;
  auto q = s.apply("RecommendQueue", payload);
  REQUIRE(q.ok);
  REQUIRE(q.extra.at("order").a[0].as_str() == "lv_signal");
  REQUIRE(q.extra.at("order").a[1].as_str() == "hv");
}

TEST_CASE("tess_deflection uses pack min positive c not 50.0") {
  auto s = fresh();
  const double cmin = s.pack.min_positive_clearance();
  REQUIRE(cmin > 0);
  const double defl = s.pack.tess_deflection(cmin);
  REQUIRE(defl == Catch::Approx(std::min(s.pack.tess_deflection_max_mm, cmin / 10.0)));
  auto box = s.add_box({10, 10, 10});
  REQUIRE(box.ok);
  s.doc.tess.clear();
  ensure_display_tess(&s.doc, s.pack);
  REQUIRE_FALSE(s.doc.tess.empty());
  bool any = false;
  for (auto& kv : s.doc.tess)
    if (!kv.second.xyz.empty()) any = true;
  REQUIRE(any);
}

TEST_CASE("tint_sys paints air and other") {
  TessMesh m;
  m.color = {0.7f, 0.7f, 0.75f};
  tint_sys(&m, SystemKind::air);
  REQUIRE(m.color[0] != Catch::Approx(0.7f).margin(0.01f));
  TessMesh o;
  o.color = {0.7f, 0.7f, 0.75f};
  tint_sys(&o, SystemKind::other);
  REQUIRE(o.color[0] != Catch::Approx(0.7f).margin(0.01f));
  REQUIRE(m.color[0] != Catch::Approx(o.color[0]).margin(0.01f));
}

TEST_CASE("LoadObrussa pack hash mismatch stales verified") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  const auto saved_hash = s.doc.rule_pack_hash;
  auto tmp = std::filesystem::temp_directory_path() / "obrussa_hash_ok.obrussa";
  REQUIRE(save_obrussa(s, tmp.string(), nullptr));

  Session keep;
  std::string err;
  REQUIRE(keep.load_pack_file(pack_path(), &err));
  Json lp = Json::obj();
  lp.o["path"] = Json::str(tmp.string());
  REQUIRE(keep.apply("LoadObrussa", lp).ok);
  REQUIRE(keep.doc.runs.at(rec.id).status == RunStatus::verified);

  s.doc.rule_pack_hash = "deadbeef";
  auto tmp2 = std::filesystem::temp_directory_path() / "obrussa_hash_bad.obrussa";
  REQUIRE(save_obrussa(s, tmp2.string(), nullptr));
  Session stale;
  REQUIRE(stale.load_pack_file(pack_path(), &err));
  Json lp2 = Json::obj();
  lp2.o["path"] = Json::str(tmp2.string());
  REQUIRE(stale.apply("LoadObrussa", lp2).ok);
  REQUIRE(stale.pack.hash == saved_hash);
  REQUIRE(stale.pack.hash != "deadbeef");
  REQUIRE(stale.doc.runs.at(rec.id).status == RunStatus::stale);
}

TEST_CASE("SaveObrussa LoadObrussa undo redo restores ImportStep Delete B-Rep faces") {
  if (!require_occt("SaveObrussa LoadObrussa undo redo restores ImportStep Delete B-Rep faces")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_undo_brep.step").string();
  auto path = (std::filesystem::temp_directory_path() / "obrussa_undo_brep.obrussa").string();
  std::string err;
  REQUIRE(write_box_step(step, {80, 40, 20}, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  auto imp = s.apply("ImportStep", j);
  REQUIRE(imp.ok);
  const int faces_imp = count_doc_faces(s.doc);
  REQUIRE(faces_imp >= 6);
  REQUIRE_FALSE(s.doc.instances.empty());
  const auto inst = s.doc.instances.begin()->first;
  REQUIRE(s.delete_entity(inst).ok);
  const int faces_del = count_doc_faces(s.doc);
  REQUIRE(faces_del < faces_imp);
  REQUIRE(save_obrussa(s, path, &err));
  release_live_breps();

  Session loaded;
  REQUIRE(loaded.load_pack_file(pack_path(), &err));
  REQUIRE(load_obrussa(&loaded, path, &err));
  REQUIRE(count_doc_faces(loaded.doc) == faces_del);
  REQUIRE(loaded.undo().ok);
  REQUIRE(count_doc_faces(loaded.doc) == faces_imp);
  REQUIRE(loaded.redo().ok);
  REQUIRE(count_doc_faces(loaded.doc) == faces_del);

  Session loaded2;
  REQUIRE(loaded2.load_pack_file(pack_path(), &err));
  Json ld = Json::obj();
  ld.o["path"] = Json::str(path);
  REQUIRE(loaded2.apply("LoadObrussa", ld).ok);
  REQUIRE(count_doc_faces(loaded2.doc) == faces_del);
  REQUIRE(loaded2.apply("Undo", Json::obj()).ok);
  REQUIRE(count_doc_faces(loaded2.doc) == faces_imp);
  REQUIRE(loaded2.apply("Redo", Json::obj()).ok);
  REQUIRE(count_doc_faces(loaded2.doc) == faces_del);
}

TEST_CASE("Reverify CommitRun rebuild sweep from Segment+Spec when brep tess cleared") {
  if (!require_occt("Reverify CommitRun rebuild sweep from Segment+Spec when brep tess cleared")) return;
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.brep.count(rec.id));
  const int faces = count_brep_faces(s.doc.brep.at(rec.id));
  REQUIRE(faces > 0);
  s.doc.brep.erase(rec.id);
  s.doc.tess.erase(rec.id);
  s.doc.runs.at(rec.id).status = RunStatus::stale;
  auto rv = s.reverify(rec.id);
  INFO(rv.code << " " << rv.error);
  REQUIRE(rv.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  REQUIRE(s.doc.brep.count(rec.id));
  REQUIRE(count_brep_faces(s.doc.brep.at(rec.id)) == faces);

  auto s2 = fresh();
  auto spec2 = s2.add_spec(cable_spec());
  Port c, d;
  c.p_local = {0, 0, 0};
  c.axis_local = {1, 0, 0};
  c.spec_id = spec2.id;
  d.p_local = {400, 0, 0};
  d.axis_local = {-1, 0, 0};
  d.spec_id = spec2.id;
  // The sketch reaches port B: a run that stops short is not connected (C-SEGMENTS gap, V-b).
  auto sk = s2.sketch_run(s2.define_port(c).id, s2.define_port(d).id, spec2.id,
                          {{0, 0, 0}, {400, 0, 0}});
  REQUIRE(sk.ok);
  s2.doc.brep.erase(sk.id);
  s2.doc.tess.erase(sk.id);
  auto cmt = s2.commit_run(sk.id);
  INFO(cmt.code << " " << cmt.error);
  REQUIRE(cmt.ok);
  REQUIRE(s2.doc.runs.at(sk.id).status == RunStatus::verified);
  REQUIRE(s2.doc.brep.count(sk.id));
  REQUIRE_FALSE(s2.doc.brep.at(sk.id).empty());
}

TEST_CASE("C-ELBOW 30 fail-closed 90 pass") {
  auto s = fresh();
  Spec p;
  p.od_mm = 20;
  p.r_min_mm = 30;
  p.sys = SystemKind::water_potable;
  p.solver = SolverKind::pipe;
  auto sid = s.add_spec(p).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.sys = SystemKind::water_potable;
  a.spec_id = sid;
  b.p_local = {80 + 80 * std::cos(30.0 * kPi / 180.0), 80 * std::sin(30.0 * kPi / 180.0), 0};
  b.axis_local = {-std::cos(30.0 * kPi / 180.0), -std::sin(30.0 * kPi / 180.0), 0};
  b.sys = SystemKind::water_potable;
  b.spec_id = sid;
  auto sk = s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid,
                         {{0, 0, 0}, {80, 0, 0}, b.p_local});
  REQUIRE(sk.ok);
  for (auto& kv : s.doc.segments) {
    if (kv.second.run_id == sk.id && kv.second.i == 1) {
      kv.second.kind = SegmentKind::elbow;
      kv.second.elbow_deg = 30;
    }
  }
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(sk.id));
  REQUIRE_FALSE(vr.ok);
  bool elbow_fail = false;
  for (auto& c : vr.checks)
    if (c.id == "C-ELBOW" && !c.pass) elbow_fail = true;
  REQUIRE(elbow_fail);
  REQUIRE_FALSE(s.commit_run(sk.id).ok);
  REQUIRE(s.doc.runs.at(sk.id).status != RunStatus::verified);

  auto s2 = fresh();
  auto sid2 = s2.add_spec(p).id;
  Port c, d;
  c.p_local = {0, 0, 0};
  c.axis_local = {1, 0, 0};
  c.sys = SystemKind::water_potable;
  c.spec_id = sid2;
  d.p_local = {80, 80, 0};
  d.axis_local = {0, -1, 0};
  d.sys = SystemKind::water_potable;
  d.spec_id = sid2;
  auto sk2 = s2.sketch_run(s2.define_port(c).id, s2.define_port(d).id, sid2,
                           {{0, 0, 0}, {80, 0, 0}, {80, 80, 0}});
  REQUIRE(sk2.ok);
  for (auto& kv : s2.doc.segments) {
    if (kv.second.run_id == sk2.id && kv.second.i == 1) {
      kv.second.kind = SegmentKind::elbow;
      kv.second.elbow_deg = 90;
    }
  }
  auto vr2 = verify_run(s2.doc, s2.pack, s2.doc.runs.at(sk2.id));
  bool elbow_ok = false;
  for (auto& c : vr2.checks)
    if (c.id == "C-ELBOW" && c.pass) elbow_ok = true;
  REQUIRE(elbow_ok);
  REQUIRE(s2.commit_run(sk2.id).ok);
  REQUIRE(s2.doc.runs.at(sk2.id).status == RunStatus::verified);
}

TEST_CASE("C-SEG waste centerline above potable fails at pack 50 mm") {
  auto s = fresh();
  Spec pot;
  pot.od_mm = 20;
  pot.r_min_mm = 30;
  pot.sys = SystemKind::water_potable;
  pot.solver = SolverKind::pipe;
  Spec wst;
  wst.od_mm = 25;
  wst.r_min_mm = 40;
  wst.sys = SystemKind::water_waste;
  wst.solver = SolverKind::pipe;
  wst.slope_min = 0.02;
  auto pid = s.add_spec(pot).id;
  auto wid = s.add_spec(wst).id;
  Port pa, pb, wa, wb;
  pa.p_local = {0, 0, 0};
  pa.axis_local = {1, 0, 0};
  pa.sys = SystemKind::water_potable;
  pa.spec_id = pid;
  pb.p_local = {400, 0, 0};
  pb.axis_local = {-1, 0, 0};
  pb.sys = SystemKind::water_potable;
  pb.spec_id = pid;
  auto psk = s.sketch_run(s.define_port(pa).id, s.define_port(pb).id, pid, {{0, 0, 0}, {400, 0, 0}});
  REQUIRE(psk.ok);
  REQUIRE(s.commit_run(psk.id).ok);
  wa.p_local = {0, 0, 80};
  wa.axis_local = {1, 0, 0};
  wa.sys = SystemKind::water_waste;
  wa.spec_id = wid;
  wb.p_local = {400, 0, 70};
  wb.axis_local = {-1, 0, 0};
  wb.sys = SystemKind::water_waste;
  wb.spec_id = wid;
  auto wsk = s.sketch_run(s.define_port(wa).id, s.define_port(wb).id, wid,
                          {{0, 0, 80}, {400, 0, 70}});
  REQUIRE(wsk.ok);
  auto vr = verify_run(s.doc, s.pack, s.doc.runs.at(wsk.id));
  REQUIRE_FALSE(vr.ok);
  bool seg_fail = false;
  for (auto& c : vr.checks)
    if (c.id == "C-SEG" && !c.pass) {
      seg_fail = true;
      REQUIRE(c.limit == Catch::Approx(50).margin(1e-6));
    }
  REQUIRE(seg_fail);
  REQUIRE_FALSE(s.commit_run(wsk.id).ok);
  REQUIRE(s.doc.runs.at(wsk.id).status != RunStatus::verified);
}

TEST_CASE("same system parallel contact C-CLASH pass crossing penetration fail") {
  auto s = fresh();
  Spec p;
  p.od_mm = 20;
  p.r_min_mm = 30;
  p.sys = SystemKind::water_potable;
  p.solver = SolverKind::pipe;
  auto sid = s.add_spec(p).id;
  auto mk = [&](Vec3 pa, Vec3 axa, Vec3 pb, Vec3 axb, std::vector<Vec3> pts) {
    Port a, b;
    a.p_local = pa;
    a.axis_local = axa;
    a.sys = SystemKind::water_potable;
    a.spec_id = sid;
    b.p_local = pb;
    b.axis_local = axb;
    b.sys = SystemKind::water_potable;
    b.spec_id = sid;
    return s.sketch_run(s.define_port(a).id, s.define_port(b).id, sid, pts);
  };
  auto r1 = mk({0, 0, 0}, {1, 0, 0}, {200, 0, 0}, {-1, 0, 0}, {{0, 0, 0}, {200, 0, 0}});
  REQUIRE(r1.ok);
  REQUIRE(s.commit_run(r1.id).ok);
  auto r2 = mk({0, 20, 0}, {1, 0, 0}, {200, 20, 0}, {-1, 0, 0}, {{0, 20, 0}, {200, 20, 0}});
  REQUIRE(r2.ok);
  auto vr2 = verify_run(s.doc, s.pack, s.doc.runs.at(r2.id));
  INFO(vr2.ok);
  bool clash_pass = false;
  for (auto& c : vr2.checks)
    if (c.id == "C-CLASH" && c.pass && c.meas + 1e-6 >= -s.pack.eps_mm) clash_pass = true;
  REQUIRE(clash_pass);
  REQUIRE(vr2.ok);
  REQUIRE(s.commit_run(r2.id).ok);

  auto s3 = fresh();
  auto sid3 = s3.add_spec(p).id;
  Port a, b, c, d;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.sys = SystemKind::water_potable;
  a.spec_id = sid3;
  b.p_local = {200, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.sys = SystemKind::water_potable;
  b.spec_id = sid3;
  auto ra = s3.sketch_run(s3.define_port(a).id, s3.define_port(b).id, sid3, {{0, 0, 0}, {200, 0, 0}});
  REQUIRE(ra.ok);
  REQUIRE(s3.commit_run(ra.id).ok);
  c.p_local = {100, -80, 0};
  c.axis_local = {0, 1, 0};
  c.sys = SystemKind::water_potable;
  c.spec_id = sid3;
  d.p_local = {100, 80, 0};
  d.axis_local = {0, -1, 0};
  d.sys = SystemKind::water_potable;
  d.spec_id = sid3;
  auto rb = s3.sketch_run(s3.define_port(c).id, s3.define_port(d).id, sid3,
                          {{100, -80, 0}, {100, 80, 0}});
  REQUIRE(rb.ok);
  auto vr = verify_run(s3.doc, s3.pack, s3.doc.runs.at(rb.id));
  REQUIRE_FALSE(vr.ok);
  bool clash_fail = false;
  for (auto& ch : vr.checks)
    if (ch.id == "C-CLASH" && !ch.pass) clash_fail = true;
  REQUIRE(clash_fail);
  REQUIRE_FALSE(s3.commit_run(rb.id).ok);
  REQUIRE(s3.doc.runs.at(rb.id).status != RunStatus::verified);
}

TEST_CASE("inch .obrussa loads as mm times 25.4 else UNITS") {
  if (!require_occt("inch .obrussa loads as mm times 25.4 else UNITS")) return;
  auto s = fresh();
  REQUIRE(s.add_box({1, 1, 1}).ok);
  s.doc.units = "inch";
  auto path = (std::filesystem::temp_directory_path() / "obrussa_inch.obrussa").string();
  std::string err;
  REQUIRE(save_obrussa(s, path, &err));
  Session mm;
  REQUIRE(mm.load_pack_file(pack_path(), &err));
  REQUIRE(load_obrussa(&mm, path, &err));
  REQUIRE(mm.doc.units == "mm");
  REQUIRE_FALSE(mm.doc.bodies.empty());
  auto body = mm.doc.bodies.begin()->second;
  REQUIRE(body.box_size.x == Catch::Approx(25.4).margin(1e-6));
  REQUIRE(body.box_size.y == Catch::Approx(25.4).margin(1e-6));
  REQUIRE(body.box_size.z == Catch::Approx(25.4).margin(1e-6));
  REQUIRE_FALSE(mm.doc.instances.empty());
  Aabb box = instance_aabb(mm.doc, mm.doc.instances.begin()->second);
  REQUIRE((box.mx.x - box.mn.x) == Catch::Approx(25.4).margin(1e-3));
  REQUIRE(count_doc_faces(mm.doc) >= 6);

  auto s2 = fresh();
  REQUIRE(s2.add_box({10, 10, 10}).ok);
  s2.doc.units = "ft";
  auto bad = (std::filesystem::temp_directory_path() / "obrussa_ft.obrussa").string();
  REQUIRE(save_obrussa(s2, bad, &err));
  Session rej;
  REQUIRE(rej.load_pack_file(pack_path(), &err));
  REQUIRE_FALSE(load_obrussa(&rej, bad, &err));
  REQUIRE(err == "UNITS");
  Json ld = Json::obj();
  ld.o["path"] = Json::str(bad);
  Session rej2;
  REQUIRE(rej2.load_pack_file(pack_path(), &err));
  auto o = rej2.apply("LoadObrussa", ld);
  REQUIRE_FALSE(o.ok);
  REQUIRE(o.code == "UNITS");
}

TEST_CASE("solver cancel token Recommend TIMEOUT kernel alive") {
#ifndef OBRUSSA_KERNEL_EXE
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: OBRUSSA_KERNEL_EXE not set");
  SKIP("OBRUSSA_KERNEL_EXE not set");
#else
#ifdef _WIN32
  auto pf = std::filesystem::temp_directory_path() / "obrussa_cancel_port.txt";
  std::error_code ec;
  std::filesystem::remove(pf, ec);
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  std::string cmd = std::string("\"") + OBRUSSA_KERNEL_EXE + "\" --port 0 --port-file \"" +
                    pf.string() + "\" --pack \"" + pack_path() + "\"";
  std::vector<char> buf(cmd.begin(), cmd.end());
  buf.push_back(0);
  REQUIRE(CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                         nullptr, &si, &pi));
  CloseHandle(pi.hThread);
  ServerGuard server{pi.hProcess};
  uint16_t port = 0;
  for (int i = 0; i < 200; ++i) {
    std::ifstream f(pf);
    unsigned p = 0;
    if (f >> p && p > 0 && p < 65536) {
      port = static_cast<uint16_t>(p);
      break;
    }
    Sleep(20);
  }
  REQUIRE(port != 0);
  IpcClient cli;
  std::string err;
  REQUIRE(cli.connect_local(port, &err));
  REQUIRE(cli.call("Ping").ok);
  Json box = Json::obj();
  box.o["x"] = Json::number(60);
  box.o["y"] = Json::number(400);
  box.o["z"] = Json::number(400);
  box.o["tx"] = Json::number(500);
  REQUIRE(cli.call("AddBox", box).ok);
  // A tray beside the box: the pair solves (about 4 s through the worker), so the early refusal
  // (V-c) lets it through and Cancel lands while the worker runs.
  Json tray = Json::obj();
  tray.o["x"] = Json::number(1000);
  tray.o["y"] = Json::number(40);
  tray.o["z"] = Json::number(40);
  tray.o["tx"] = Json::number(500);
  tray.o["ty"] = Json::number(260);
  auto tb = cli.call("AddBox", tray);
  REQUIRE(tb.ok);
  Json cor = Json::obj();
  cor.o["solid"] = Json::str(tb.id);
  cor.o["prefer"] = Json::boolean(true);
  REQUIRE(cli.call("SetCorridor", cor).ok);
  Json spec = Json::obj();
  spec.o["od_mm"] = Json::number(6);
  spec.o["r_min_mm"] = Json::number(33);
  spec.o["sys"] = Json::str("lv_signal");
  spec.o["solver"] = Json::str("cable");
  auto sid = cli.call("AddSpec", spec);
  REQUIRE(sid.ok);
  auto mkport = [&](double x, double ax) {
    Json p = Json::obj();
    p.o["x"] = Json::number(x);
    p.o["y"] = Json::number(0);
    p.o["z"] = Json::number(0);
    p.o["ax"] = Json::number(ax);
    p.o["spec_id"] = Json::str(sid.id);
    return cli.call("DefinePort", p);
  };
  auto pa = mkport(0, 1);
  auto pb = mkport(1000, -1);
  REQUIRE(pa.ok);
  REQUIRE(pb.ok);
  Json rec = Json::obj();
  rec.o["a_port"] = Json::str(pa.id);
  rec.o["b_port"] = Json::str(pb.id);
  rec.o["spec_id"] = Json::str(sid.id);
  rec.o["seed"] = Json::number(0);
  CmdOut rr;
  std::thread th([&] { rr = cli.call("RecommendRun", rec); });
  Sleep(200);
  IpcClient cancel;
  REQUIRE(cancel.connect_local(port, &err));
  auto co = cancel.call("Cancel");
  REQUIRE(co.ok);
  th.join();
  INFO(rr.code << " " << rr.error);
  REQUIRE_FALSE(rr.ok);
  REQUIRE((rr.code == "TIMEOUT" || rr.code == "CANCEL"));
  DWORD st = 0;
  REQUIRE(GetExitCodeProcess(pi.hProcess, &st));
  REQUIRE(st == STILL_ACTIVE);
  REQUIRE(cancel.call("Ping").ok);
  auto dump = cancel.call("DumpDoc");
  REQUIRE(dump.ok);
  if (dump.extra.at("doc").at("runs").kind == Json::ARR) {
    for (auto& e : dump.extra.at("doc").at("runs").a)
      REQUIRE(e.at("status").as_str() != "verified");
  }
  cancel.call("Quit");
  WaitForSingleObject(pi.hProcess, 5000);
#else
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: Windows IPC spawn");
  SKIP("Windows IPC spawn");
#endif
#endif
}

TEST_CASE("NewDocument fails without pack hash") {
  Session s;
  auto o = s.new_document();
  REQUIRE_FALSE(o.ok);
  REQUIRE(o.code == "PACK");
  REQUIRE(s.doc.bodies.empty());
  REQUIRE(s.doc.rule_pack_hash.empty());
  s.pack.id = "marine.v1";
  s.pack.hash.clear();
  auto o2 = s.new_document();
  REQUIRE_FALSE(o2.ok);
  REQUIRE(o2.code == "PACK");
  REQUIRE(s.doc.rule_pack_id.empty());
  auto ok = fresh();
  REQUIRE(ok.new_document().ok);
  REQUIRE_FALSE(ok.doc.rule_pack_id.empty());
  REQUIRE_FALSE(ok.doc.rule_pack_hash.empty());
}

TEST_CASE("pick filter body click is not a port pick") {
  REQUIRE(pick_allows(PickFilter::Port, PickKind::Port));
  REQUIRE_FALSE(pick_allows(PickFilter::Port, PickKind::Body));
  REQUIRE_FALSE(pick_allows(PickFilter::Port, PickKind::Segment));
  REQUIRE(pick_allows(PickFilter::Segment, PickKind::Segment));
  REQUIRE_FALSE(pick_allows(PickFilter::Segment, PickKind::Body));
  REQUIRE_FALSE(pick_allows(PickFilter::Segment, PickKind::Port));
  REQUIRE(pick_allows(PickFilter::Body, PickKind::Body));
  REQUIRE_FALSE(pick_allows(PickFilter::Body, PickKind::Port));
  REQUIRE(pick_allows(PickFilter::All, PickKind::Body));
  REQUIRE(pick_allows(PickFilter::All, PickKind::Port));
  REQUIRE(pick_allows(PickFilter::All, PickKind::Segment));
}

TEST_CASE("C-BEND fail text has meas and limit") {
  auto lo = format_fail("C-BEND", 12.1, 15.0);
  REQUIRE(lo.find("C-BEND") != std::string::npos);
  REQUIRE(lo.find("12.1") != std::string::npos);
  REQUIRE(lo.find("15") != std::string::npos);
  REQUIRE(lo.find("<") != std::string::npos);
  REQUIRE(lo.find(">") == std::string::npos);
  auto hi = format_fail("C-BEND", 20.0, 15.0);
  REQUIRE(hi.find(">") != std::string::npos);
  REQUIRE(hi.find("<") == std::string::npos);
  auto eq = format_fail("C-STRAIGHT", 12.0, 12.0);
  REQUIRE(eq.find("=") != std::string::npos);
  auto st = format_fail("C-STRAIGHT", 8.0, 12.0);
  REQUIRE(st.find("C-STRAIGHT") != std::string::npos);
  REQUIRE(st.find("8.0") != std::string::npos);
  REQUIRE(st.find("12.0") != std::string::npos);
  REQUIRE(st.find("<") != std::string::npos);
  auto s = fresh();
  Spec spec = cable_spec();
  spec.r_min_mm = 80;
  auto sid = s.add_spec(spec).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {40, 40, 0};
  b.axis_local = {0, 1, 0};
  b.spec_id = sid;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, sid, 0);
  if (!rec.ok && rec.extra.has("meas") && rec.extra.has("limit") &&
      (rec.code == "C-BEND" || rec.code == "C-STRAIGHT" || rec.code == "FIT")) {
    REQUIRE(rec.error.find(std::to_string(static_cast<int>(rec.extra.at("limit").as_num()))) !=
            std::string::npos);
  }
}

TEST_CASE("RecommendQueue enqueues jobs then serial writes") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  auto mk = [&](double x, double y) {
    Port p;
    p.p_local = {x, y, 0};
    p.axis_local = {x < 100 ? 1.0 : -1.0, 0, 0};
    p.spec_id = spec.id;
    return s.define_port(p).id;
  };
  auto a0 = mk(0, 0), b0 = mk(400, 0);
  auto a1 = mk(0, 800), b1 = mk(400, 800);
  Json jobs = Json::arr();
  auto job = [](const std::string& a, const std::string& b, const std::string& spec) {
    Json j = Json::obj();
    j.o["a_port"] = Json::str(a);
    j.o["b_port"] = Json::str(b);
    j.o["spec_id"] = Json::str(spec);
    j.o["seed"] = Json::number(0);
    return j;
  };
  jobs.a.push_back(job(a0, b0, spec.id));
  jobs.a.push_back(job(a1, b1, spec.id));
  auto q = s.recommend_queue(jobs);
  INFO(q.code << " " << q.error);
  REQUIRE(q.ok);
  REQUIRE(q.extra.at("queued").kind == Json::ARR);
  REQUIRE(q.extra.at("queued").a.size() == 2);
  REQUIRE(s.jobs.size() == 2);
  REQUIRE(s.jobs[0].kind == "RecommendQueue");
  REQUIRE(s.jobs[1].kind == "RecommendQueue");
  REQUIRE(q.extra.at("jobs").kind == Json::ARR);
  REQUIRE(q.extra.at("jobs").a.size() == 2);
  REQUIRE(q.extra.has("job_id"));
  int n_ver = 0;
  for (auto& kv : s.doc.runs)
    if (kv.second.status == RunStatus::verified) ++n_ver;
  REQUIRE(n_ver == 2);
  CmdOut ra, rb;
  Session t = fresh();
  auto sid = t.add_spec(cable_spec()).id;
  Port pa, pb, pc, pd;
  pa.p_local = {0, 0, 0};
  pa.axis_local = {1, 0, 0};
  pa.spec_id = sid;
  pb.p_local = {400, 0, 0};
  pb.axis_local = {-1, 0, 0};
  pb.spec_id = sid;
  pc.p_local = {0, 900, 0};
  pc.axis_local = {1, 0, 0};
  pc.spec_id = sid;
  pd.p_local = {400, 900, 0};
  pd.axis_local = {-1, 0, 0};
  pd.spec_id = sid;
  auto ia = t.define_port(pa).id, ib = t.define_port(pb).id;
  auto ic = t.define_port(pc).id, idp = t.define_port(pd).id;
  std::thread th1([&] { ra = t.recommend_run(ia, ib, sid, 0); });
  std::thread th2([&] { rb = t.recommend_run(ic, idp, sid, 0); });
  th1.join();
  th2.join();
  INFO(ra.code << " " << ra.error << " | " << rb.code << " " << rb.error);
  REQUIRE(ra.ok);
  REQUIRE(rb.ok);
  REQUIRE(ra.id != rb.id);
  int nv = 0;
  for (auto& kv : t.doc.runs)
    if (kv.second.status == RunStatus::verified) ++nv;
  REQUIRE(nv == 2);
}

TEST_CASE("pipe 90 elbow B-Rep is torus and verified") {
  if (!require_occt("pipe 90 elbow B-Rep is torus and verified")) return;
  auto s = fresh();
  Spec p;
  p.od_mm = 20;
  p.r_min_mm = 30;
  p.sys = SystemKind::water_potable;
  p.solver = SolverKind::pipe;
  auto sid = s.add_spec(p).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.sys = SystemKind::water_potable;
  a.spec_id = sid;
  b.p_local = {200, 200, 0};
  b.axis_local = {0, -1, 0};
  b.sys = SystemKind::water_potable;
  b.spec_id = sid;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  bool has_90 = false;
  for (auto& seg : run_segments(s.doc, rec.id)) {
    if (seg.kind == SegmentKind::elbow && std::abs(seg.elbow_deg - 90) < 1) has_90 = true;
  }
  REQUIRE(has_90);
  REQUIRE(s.doc.brep.count(rec.id));
  const bool geom = brep_has_geom_torus(s.doc.brep.at(rec.id));
  WARN("geom_torus=" << geom);
  {
    std::ofstream f("build/elbow_torus.log");
    f << (geom ? "GeomAbs_Torus\n" : "OCCT gave no torus surface, the elbow series stays\n");
  }
  REQUIRE(brep_has_torus(s.doc.brep.at(rec.id)));
}

TEST_CASE("occupancy inflate matches od/2 + c_pair + eps") {
  auto scene = [](double od, double c_pair) {
    Session s = fresh();
    Spec spec;
    spec.od_mm = od;
    spec.r_min_mm = std::max(5.0 * od, 20.0);
    spec.sys = SystemKind::lv_signal;
    spec.solver = SolverKind::cable;
    auto sid = s.add_spec(spec).id;
    Xform xf;
    xf.t = {0, 0, 0};
    REQUIRE(s.add_box({40, 40, 40}, xf).ok);
    Occupancy g = build_occupancy(s.doc, s.pack, s.doc.specs.at(sid), spec.sys, {-80, 0, 0}, {80, 0, 0});
    const double want = r_inflate_mm(od, 0.0, s.pack.safety_eps(0.0));
    Aabb box;
    box.expand({-20, -20, -20});
    box.expand({20, 20, 20});
    double max_out = 0;
    for (int z = 0; z < g.nz; ++z)
      for (int y = 0; y < g.ny; ++y)
        for (int x = 0; x < g.nx; ++x) {
          if (!g.is_blocked(x, y, z)) continue;
          Vec3 c = g.cell_center(x, y, z);
          double dx = 0, dy = 0, dz = 0;
          if (c.x < box.mn.x) dx = box.mn.x - c.x;
          else if (c.x > box.mx.x) dx = c.x - box.mx.x;
          if (c.y < box.mn.y) dy = box.mn.y - c.y;
          else if (c.y > box.mx.y) dy = c.y - box.mx.y;
          if (c.z < box.mn.z) dz = box.mn.z - c.z;
          else if (c.z > box.mx.z) dz = c.z - box.mx.z;
          double cheb = std::max({dx, dy, dz});
          if (cheb > max_out) max_out = cheb;
        }
    return std::pair<double, double>{want, max_out};
  };
  auto a = scene(6, 0);
  auto b = scene(20, 0);
  INFO("od6 want=" << a.first << " max_out=" << a.second);
  INFO("od20 want=" << b.first << " max_out=" << b.second);
  REQUIRE(a.second + 1e-6 >= a.first - 6);
  REQUIRE(a.second <= a.first + 20);
  REQUIRE(b.second + 1e-6 >= b.first - 20);
  REQUIRE(b.second <= b.first + 20);
  REQUIRE(b.second > a.second + 2);

  Session s = fresh();
  Spec cable = cable_spec();
  auto sid = s.add_spec(cable).id;
  Spec other;
  other.od_mm = 10;
  other.r_min_mm = 40;
  other.sys = SystemKind::water_potable;
  other.solver = SolverKind::pipe;
  auto oid = s.add_spec(other).id;
  Port a1, b1;
  a1.p_local = {0, 0, 0};
  a1.axis_local = {1, 0, 0};
  a1.spec_id = oid;
  a1.sys = SystemKind::water_potable;
  b1.p_local = {300, 0, 0};
  b1.axis_local = {-1, 0, 0};
  b1.spec_id = oid;
  b1.sys = SystemKind::water_potable;
  auto rec = s.recommend_run(s.define_port(a1).id, s.define_port(b1).id, oid, 0);
  REQUIRE(rec.ok);
  const double cpair = s.pack.clearance(SystemKind::lv_signal, SystemKind::water_potable);
  const double od2 = 10;
  const double want_run = r_inflate_mm(cable.od_mm, cpair, s.pack.safety_eps(cpair)) + od2 / 2.0;
  Occupancy g = build_occupancy(s.doc, s.pack, s.doc.specs.at(sid), SystemKind::lv_signal,
                                {0, -250, -250}, {300, 250, 250});
  int cx, cy, cz;
  REQUIRE(g.world_to_cell({150, 0, 0}, &cx, &cy, &cz));
  REQUIRE(g.is_blocked(cx, cy, cz));
  int ncell = static_cast<int>(std::floor(want_run / g.cell));
  REQUIRE(ncell >= 1);
  REQUIRE(g.is_blocked(cx, cy + ncell, cz));
  int past1 = cy + ncell + 3;
  if (past1 < g.ny) REQUIRE_FALSE(g.is_blocked(cx, past1, cz));
  Session s2 = fresh();
  s2.pack.seg["lv_signal"]["water_potable"] = 20;
  s2.pack.seg["water_potable"]["lv_signal"] = 20;
  auto sid2 = s2.add_spec(cable).id;
  auto oid2 = s2.add_spec(other).id;
  Port a2 = a1, b2 = b1;
  a2.spec_id = oid2;
  b2.spec_id = oid2;
  auto rec2 = s2.recommend_run(s2.define_port(a2).id, s2.define_port(b2).id, oid2, 0);
  REQUIRE(rec2.ok);
  const double cpair2 = s2.pack.clearance(SystemKind::lv_signal, SystemKind::water_potable);
  REQUIRE(std::abs(cpair2 - 20) < 1e-9);
  REQUIRE(cpair2 + 1 < cpair);
  Occupancy g2 = build_occupancy(s2.doc, s2.pack, s2.doc.specs.at(sid2), SystemKind::lv_signal,
                                 {0, -250, -250}, {300, 250, 250});
  const double want2 = r_inflate_mm(cable.od_mm, cpair2, s2.pack.safety_eps(cpair2)) + od2 / 2.0;
  REQUIRE(want2 + 5 < want_run);
  int x2, y2, z2;
  REQUIRE(g2.world_to_cell({150, 0, 0}, &x2, &y2, &z2));
  int ncell2 = static_cast<int>(std::floor(want2 / g2.cell));
  REQUIRE(g2.is_blocked(x2, y2 + ncell2, z2));
  int past = static_cast<int>(std::ceil((want2 + g2.cell * 2) / g2.cell));
  if (y2 + past < g2.ny) REQUIRE_FALSE(g2.is_blocked(x2, y2 + past, z2));
}

TEST_CASE("safety_eps is max of 10 percent pair and pack floor") {
  auto s = fresh();
  REQUIRE(s.pack.safety_margin_mm == Catch::Approx(1.0));
  REQUIRE(s.pack.safety_eps(0) == Catch::Approx(1.0));
  REQUIRE(s.pack.safety_eps(50) >= 5.0);
  REQUIRE(s.pack.safety_eps(50) == Catch::Approx(5.0));
  REQUIRE(s.pack.safety_eps(4) == Catch::Approx(1.0));
}

TEST_CASE("fit OK verify NG leaves no verified run") {
  auto s = fresh();
  Spec spec = cable_spec();
  auto sid = s.add_spec(spec).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {160, 80, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = sid;
  auto pa = s.define_port(a).id;
  auto pb = s.define_port(b).id;
  std::vector<Vec3> pts{{0, 0, 0}, {80, 0, 0}, {80, 80, 0}, {160, 80, 0}};
  SolveResult sr;
  sr.solver = SolverKind::cable;
  REQUIRE(fit_line_arc(pts, spec.r_min_mm, &sr.segs));
  sr.ok = !sr.segs.empty();
  REQUIRE(sr.ok);
  bool fitted = false;
  for (auto& seg : sr.segs)
    if (seg.kind == SegmentKind::arc && seg.radius > 0) fitted = true;
  REQUIRE(fitted);
  s.doc.specs.at(sid).r_min_mm = 1e5;
  auto o = s.ingest_solve(pa, pb, sid, 0, sr);
  REQUIRE_FALSE(o.ok);
  REQUIRE(o.code == "C-BEND");
  REQUIRE(o.extra.has("meas"));
  REQUIRE(o.extra.has("limit"));
  for (auto& kv : s.doc.runs) REQUIRE(kv.second.status != RunStatus::verified);
  REQUIRE(s.doc.runs.empty());
}

TEST_CASE("demo compartment HV through bulkhead is verified") {
  if (!require_occt("demo compartment HV through bulkhead is verified")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_demo_er.step").string();
  std::string err;
  REQUIRE(write_demo_compartment_step(step, &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  REQUIRE(s.apply("ImportStep", j).ok);
  REQUIRE(s.doc.instances.size() >= 45);
  add_prefer_aabb(s, {kDemoHvEngX, kDemoHvEngY, kDemoHvEngZ},
                  {kDemoHvOutX, kDemoHvOutY, kDemoHvOutZ}, 200);
  bool has_cabin = false;
  for (auto& kv : s.doc.instances) {
    if (instance_aabb(s.doc, kv.second).mx.x > 7000) has_cabin = true;
  }
  REQUIRE(has_cabin);
  Spec spec = cable_spec();
  spec.od_mm = 12;
  spec.r_min_mm = 8 * 12 + 6;
  spec.sys = SystemKind::hv;
  auto sid = s.add_spec(spec).id;
  Port a, b;
  a.p_local = {kDemoHvEngX, kDemoHvEngY, kDemoHvEngZ};
  a.axis_local = {kDemoHvEngAx, kDemoHvEngAy, kDemoHvEngAz};
  a.sys = SystemKind::hv;
  a.spec_id = sid;
  b.p_local = {kDemoHvOutX, kDemoHvOutY, kDemoHvOutZ};
  b.axis_local = {kDemoHvOutAx, kDemoHvOutAy, kDemoHvOutAz};
  b.sys = SystemKind::hv;
  b.spec_id = sid;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  REQUIRE(run_crosses_yz_disk(s.doc, rec.id, kDemoWall * 0.5, kDemoAisleY, kDemoHoleZ,
                              kDemoHoleR - spec.od_mm));
}

TEST_CASE("demo scene catalog writes and imports") {
  if (!require_occt("demo scene catalog writes and imports")) return;
  REQUIRE(demo_scene_count() >= 13);
  REQUIRE(find_demo_scene("demo") != nullptr);
  REQUIRE(find_demo_scene("car_sedan") != nullptr);
  REQUIRE(find_demo_scene("bld_house") != nullptr);
  REQUIRE(find_demo_scene("nope") == nullptr);
  for (int i = 0; i < demo_scene_count(); ++i) {
    const auto& sc = demo_scene_at(i);
    REQUIRE(sc.nport >= 2);
    REQUIRE(sc.nport % 2 == 0);
    auto step = (std::filesystem::temp_directory_path() /
                 ("obrussa_cat_" + std::string(sc.kind) + ".step"))
                    .string();
    std::string err;
    INFO(sc.kind);
    REQUIRE(write_demo_scene_step(step, sc.kind, &err));
    auto s = fresh();
    Json j = Json::obj();
    j.o["path"] = Json::str(step);
    REQUIRE(s.apply("ImportStep", j).ok);
    REQUIRE(s.doc.instances.size() >= 8);
  }
}

TEST_CASE("demo scenes route and verify in UI mode") {
  if (!require_occt("demo scenes route and verify in UI mode")) return;
  std::string report;
  int n_bad = 0;
  for (int i = 0; i < demo_scene_count(); ++i) {
    const std::string kind = demo_scene_at(i).kind;
    auto s = fresh();
    Json j = Json::obj();
    j.o["kind"] = Json::str(kind);
    auto lo = s.apply("LoadDemoScene", j);
    INFO(kind << " " << lo.code << " " << lo.error);
    REQUIRE(lo.ok);
    REQUIRE(s.pack.id == demo_scene_at(i).pack_id);
    REQUIRE(lo.extra.at("trays").a.size() >= 1);
    for (auto& kv : s.doc.instances) REQUIRE_FALSE(kv.second.name.empty());
    for (auto& kv : s.doc.ports) REQUIRE_FALSE(kv.second.name.empty());
    // The jobs MainWindow::runRecommendQueue sends.
    const auto pairs = open_port_pairs(s.doc);
    REQUIRE(pairs.size() * 2 == s.doc.ports.size());
    Json jobs = Json::arr();
    for (auto& pr : pairs) {
      Json e = Json::obj();
      e.o["a_port"] = Json::str(pr.first);
      e.o["b_port"] = Json::str(pr.second);
      e.o["spec_id"] = Json::str(s.doc.ports.at(pr.first).spec_id);
      e.o["seed"] = Json::number(0);
      jobs.a.push_back(std::move(e));
    }
    auto t0 = std::chrono::steady_clock::now();
    auto q = s.recommend_queue(jobs);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (auto& r : q.extra.at("results").a) {
      const bool ok = r.at("ok").as_bool(false) && s.doc.runs.count(r.at("id").as_str()) &&
                      s.doc.runs.at(r.at("id").as_str()).status == RunStatus::verified;
      std::string err = r.at("error").as_str();
      std::replace(err.begin(), err.end(), '\n', ' ');
      report += kind + " " + r.at("sys").as_str() + (ok ? " ok" : " FAIL") + " code=" +
                r.at("code").as_str() + " err=" + err +
                " via_miss=" + r.at("via_miss").as_str("") +
                " meas=" + std::to_string(r.at("meas").as_num()) +
                " limit=" + std::to_string(r.at("limit").as_num()) + "\n";
      if (!ok) ++n_bad;
    }
    report += kind + " queue " + std::to_string(sec) + " s\n";
  }
  std::printf("%s", report.c_str());
  INFO(report);
  REQUIRE(n_bad == 0);
}

TEST_CASE("instance name and colour survive json, save/load, undo") {
  auto s = fresh();
  Json j = Json::obj();
  j.o["x"] = Json::number(100);
  j.o["y"] = Json::number(40);
  j.o["z"] = Json::number(40);
  j.o["name"] = Json::str("Cable tray Ø40\t A\x01");
  auto o = s.apply("AddBox", j);
  REQUIRE(o.ok);
  REQUIRE(s.doc.instances.at(o.id).name == "Cable tray Ø40 A");
  s.doc.instances.at(o.id).has_color = true;
  s.doc.instances.at(o.id).color = {0.25f, 0.5f, 1.0f};
  auto plain = s.add_box({10, 10, 10});
  REQUIRE(plain.ok);

  std::string err;
  Document back = Document::from_json(parse_json(dump_json(s.doc.to_json()), &err), &err);
  REQUIRE(err.empty());
  const Instance& named = back.instances.at(o.id);
  REQUIRE(named.name == "Cable tray Ø40 A");
  REQUIRE(named.has_color);
  REQUIRE(named.color[2] == Catch::Approx(1.0f));
  REQUIRE(back.instances.at(plain.id).name.empty());
  REQUIRE_FALSE(back.instances.at(plain.id).has_color);
  // Unnamed instances dump exactly as before the field existed.
  REQUIRE(s.doc.to_json().at("instances").a.size() == 2);
  for (auto& e : s.doc.to_json().at("instances").a)
    if (e.at("id").as_str() == plain.id) {
      REQUIRE(e.o.count("name") == 0);
      REQUIRE(e.o.count("color") == 0);
    }

  auto tmp = (std::filesystem::temp_directory_path() / "obrussa_names.obrussa").string();
  REQUIRE(save_obrussa(s, tmp, &err));
  Session s2;
  s2.pack = s.pack;
  REQUIRE(load_obrussa(&s2, tmp, &err));
  REQUIRE(s2.doc.instances.at(o.id).name == "Cable tray Ø40 A");
  REQUIRE(s2.doc.instances.at(o.id).has_color);

  Json d = Json::obj();
  d.o["id"] = Json::str(o.id);
  REQUIRE(s.apply("Delete", d).ok);
  REQUIRE(s.undo().ok);
  REQUIRE(s.doc.instances.at(o.id).name == "Cable tray Ø40 A");
}

TEST_CASE("UI demo STEP carries part names and colours through XCAF import") {
  if (!require_occt("UI demo STEP carries part names and colours through XCAF import")) return;
  for (int i = 0; i < demo_scene_count(); ++i) {
    const auto& sc = demo_scene_at(i);
    INFO(sc.kind);
    auto step = (std::filesystem::temp_directory_path() /
                 ("obrussa_ui_" + std::string(sc.kind) + ".step"))
                    .string();
    std::string err;
    REQUIRE(write_demo_scene_step(step, sc.kind, &err, 0, true));
    auto s = fresh();
    Json j = Json::obj();
    j.o["path"] = Json::str(step);
    auto o = s.apply("ImportStep", j);
    INFO(o.code << " " << o.error);
    REQUIRE(o.ok);
    REQUIRE(s.doc.instances.size() >= 8);
    std::set<std::string> names;
    for (auto& kv : s.doc.instances) {
      INFO(kv.first);
      REQUIRE_FALSE(kv.second.name.empty());
      REQUIRE(kv.second.has_color);
      REQUIRE(s.doc.tess.at(kv.first).color == kv.second.color);
      names.insert(kv.second.name);
    }
    // Repeated parts are numbered, so every instance stays tellable apart.
    REQUIRE(names.size() == s.doc.instances.size());
    if (std::string(sc.kind) == "car_sedan") {
      REQUIRE(names.count("Engine block") == 1);
      REQUIRE(names.count("Left front wheel") == 1);
      for (auto& kv : s.doc.instances) {
        if (kv.second.name != "Left front wheel") continue;
        // standing tyre: tall in Z, thin in Y
        const Aabb bb = instance_aabb(s.doc, kv.second);
        REQUIRE(bb.mx.z - bb.mn.z == Catch::Approx(180).margin(2));
        REQUIRE(bb.mx.y - bb.mn.y == Catch::Approx(80).margin(2));
        REQUIRE(kv.second.color[0] < 0.2f);
      }
    }
    if (std::string(sc.kind) == "demo") REQUIRE(names.count("Main engine") == 1);
  }
}

TEST_CASE("plain STEP import leaves translator banners out of names") {
  if (!require_occt("plain STEP import leaves translator banners out of names")) return;
  auto step = (std::filesystem::temp_directory_path() / "obrussa_plain_names.step").string();
  std::string err;
  REQUIRE(write_demo_scene_step(step, "car_sedan", &err));
  auto s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  REQUIRE(s.apply("ImportStep", j).ok);
  for (auto& kv : s.doc.instances) {
    REQUIRE(kv.second.name.find("Open CASCADE") == std::string::npos);
    REQUIRE_FALSE(kv.second.has_color);
  }
}

TEST_CASE("ListRuns returns score and status per run") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  auto o = s.apply("ListRuns", Json::obj());
  REQUIRE(o.ok);
  REQUIRE(o.extra.at("runs").kind == Json::ARR);
  REQUIRE(o.extra.at("runs").a.size() >= 1);
  bool found = false;
  for (auto& e : o.extra.at("runs").a) {
    if (e.at("id").as_str() != rec.id) continue;
    found = true;
    REQUIRE(e.at("status").as_str() == "verified");
    REQUIRE(e.at("length_mm").as_num() > 0);
    REQUIRE(e.at("bends").kind == Json::NUM);
    REQUIRE(e.at("score").kind == Json::NUM);
  }
  REQUIRE(found);
}

TEST_CASE("VerifyReport is read-only and does not change status") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {400, 0, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, spec.id, 0);
  REQUIRE(rec.ok);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
  const auto seq = s.doc.journal_seq;
  Json j = Json::obj();
  j.o["run_id"] = Json::str(rec.id);
  auto o = s.apply("VerifyReport", j);
  REQUIRE(o.ok);
  REQUIRE(o.extra.at("ok").as_bool());
  REQUIRE(o.extra.at("checks").kind == Json::ARR);
  REQUIRE_FALSE(o.extra.at("checks").a.empty());
  REQUIRE(s.doc.journal_seq == seq);
  REQUIRE(s.doc.runs.at(rec.id).status == RunStatus::verified);
}

TEST_CASE("pack swap flips a verified run to failed") {
  if (!require_occt("pack swap flips a verified run to failed")) return;
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &err));
  s.new_document();
  add_prefer_box(s, {520, 280, 80}, {200, 90, 0});
  Spec fuel;
  fuel.od_mm = 20;
  fuel.r_min_mm = 40;
  fuel.sys = SystemKind::fuel;
  fuel.solver = SolverKind::pipe;
  Spec pot;
  pot.od_mm = 20;
  pot.r_min_mm = 40;
  pot.sys = SystemKind::water_potable;
  pot.solver = SolverKind::pipe;
  auto fid = s.add_spec(fuel).id;
  auto pid = s.add_spec(pot).id;
  auto mk = [&](double x, double y, double ax, const std::string& spec, SystemKind sys) {
    Port p;
    p.p_local = {x, y, 0};
    p.axis_local = {ax, 0, 0};
    p.sys = sys;
    p.spec_id = spec;
    return s.define_port(p).id;
  };
  auto fa = mk(0, 0, 1, fid, SystemKind::fuel);
  auto fb = mk(400, 0, -1, fid, SystemKind::fuel);
  auto pa = mk(0, 180, 1, pid, SystemKind::water_potable);
  auto pb = mk(400, 180, -1, pid, SystemKind::water_potable);
  auto sw = s.sketch_run(fa, fb, fid, {{0, 0, 0}, {40, 0, 0}, {360, 0, 0}, {400, 0, 0}});
  REQUIRE(sw.ok);
  auto c1 = s.commit_run(sw.id);
  INFO(c1.code << " " << c1.error);
  REQUIRE(c1.ok);
  auto sp = s.sketch_run(pa, pb, pid, {{0, 180, 0}, {40, 180, 0}, {360, 180, 0}, {400, 180, 0}});
  REQUIRE(sp.ok);
  auto c2 = s.commit_run(sp.id);
  INFO(c2.code << " " << c2.error);
  REQUIRE(c2.ok);
  Json lp = Json::obj();
  lp.o["path"] = Json::str(std::string(OBRUSSA_PACKS_DIR) + "/strict.v1.json");
  REQUIRE(s.apply("LoadPack", lp).ok);
  REQUIRE(s.pack.id == "strict.v1");
  REQUIRE(s.doc.runs.at(sp.id).status == RunStatus::stale);
  auto rv = s.reverify(sp.id);
  REQUIRE_FALSE(rv.ok);
}

TEST_CASE("BaselineRun is manhattan sketch not solver") {
  auto s = fresh();
  auto spec = s.add_spec(cable_spec());
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = spec.id;
  b.p_local = {200, 80, 0};
  b.axis_local = {-1, 0, 0};
  b.spec_id = spec.id;
  auto o = s.baseline_run(s.define_port(a).id, s.define_port(b).id, spec.id);
  REQUIRE(o.ok);
  REQUIRE(s.doc.runs.at(o.id).status == RunStatus::draft);
  auto segs = run_segments(s.doc, o.id);
  REQUIRE(segs.size() >= 3);
  for (auto& seg : segs) {
    REQUIRE(seg.kind == SegmentKind::line);
    Vec3 d = seg.b - seg.a;
    int nz = (std::abs(d.x) > 1e-6) + (std::abs(d.y) > 1e-6) + (std::abs(d.z) > 1e-6);
    REQUIRE(nz <= 1);
  }
}

TEST_CASE("GenScene same seed same n_inst") {
  if (!require_occt("GenScene same seed same n_inst")) return;
  auto dir = std::filesystem::temp_directory_path();
  auto p1 = (dir / "obrussa_gen_a.obrussa").string();
  auto p2 = (dir / "obrussa_gen_b.obrussa").string();
  // GenScene refuses to overwrite a scene, and an earlier run of this test left these two.
  for (const std::string& p : {p1, p2}) {
    std::error_code ec;
    std::filesystem::remove(p, ec);
    std::filesystem::remove(p + ".pairs.json", ec);
  }
  auto s = fresh();
  auto a = s.gen_scene("ship_tanker", 3, p1);
  INFO(a.code << " " << a.error);
  REQUIRE(a.ok);
  auto b = s.gen_scene("ship_tanker", 3, p2);
  REQUIRE(b.ok);
  REQUIRE(a.extra.at("n_inst").as_num() == b.extra.at("n_inst").as_num());
  REQUIRE(a.extra.at("n_pair").as_num() == b.extra.at("n_pair").as_num());
  REQUIRE(s.doc.ports.count("p_open_a"));
  Session t;
  std::string lerr;
  REQUIRE(t.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &lerr));
  REQUIRE(load_obrussa(&t, p2, &lerr));
  auto br2 = t.baseline_run("p_open_a", "p_open_b", "s_open_pipe");
  REQUIRE(br2.ok);
  auto vr2 = verify_run(t.doc, t.pack, t.doc.runs.at(br2.id));
  for (auto& c : vr2.checks)
    if (!c.pass) INFO("reload base " << c.id << " " << c.meas << " " << c.limit << " " << c.detail);
  REQUIRE(vr2.ok);
  auto rec2 = t.recommend_run("p_open_a", "p_open_b", "s_open_pipe", 99);
  INFO("reload " << rec2.code << " " << rec2.error);
  REQUIRE(rec2.ok);
}

TEST_CASE("G11 bench report gates", "[bench][.]") {
  auto p = std::filesystem::path("build/bench/report.json");
  if (!std::filesystem::exists(p)) {
    if (env_on("OBRUSSA_REQUIRE_G11")) FAIL("build/bench/report.json missing");
    SKIP("build/bench/report.json missing");
  }
  std::ifstream f(p, std::ios::binary);
  std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string err;
  Json j = parse_json(raw, &err);
  REQUIRE(err.empty());
  // The headline is not "shorter than a person". A* is axis-aligned in 6 directions (`solver.cpp` dir[6][3]) and
  // pipes have `pipe_ortho_deg 5.0`, which forbids diagonals → in free space the length ties with the Manhattan
  // human proxy mathematically. "Shorter" cannot be measured on this corpus in principle.
  // The claim that can be measured is illegality: the human proxy leaves illegal runs and the solver leaves none.
  // CHECK, not REQUIRE: the report behind this gate costs a 19-minute bench run, so one run
  // reports every unmet condition instead of stopping at the first.
  CHECK(j.at("baseline").at("illegal").as_num() > 0);
  CHECK(j.at("solver").at("illegal").as_num() == 0);
  const Json& c = j.at("compared");
  // With an empty paired population the no-regression conditions below pass for free. Block that first.
  CHECK(c.at("n_pair").as_num() >= 100);
  // The solver does not miss a pair that the human proxy solved legally.
  CHECK(c.at("solver_missed").as_num() == 0);
  // Length and bends came down to no regression: not worse than the human proxy. Why a direct comparison
  // and not a ratio: on a corpus where both medians are 0 (all straight) the ratio is 0/0, undefined, and the
  // report gives the fail-closed sentinel 2. The comparison is defined, as 0 <= 0. `ratio_*` is still reported.
  CHECK(c.at("solver_median_length_mm").as_num() <= c.at("baseline_median_length_mm").as_num());
  CHECK(c.at("solver_median_bends").as_num() <= c.at("baseline_median_bends").as_num());
}

TEST_CASE("bench report names one corpus version and one split", "[bench][.]") {
  auto p = std::filesystem::path("build/bench/report.json");
  if (!std::filesystem::exists(p)) {
    if (env_on("OBRUSSA_REQUIRE_G11")) FAIL("build/bench/report.json missing");
    SKIP("build/bench/report.json missing");
  }
  std::ifstream f(p, std::ios::binary);
  std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string err;
  Json j = parse_json(raw, &err);
  REQUIRE(err.empty());
  // A headline over v1 and v2 scenes together is the number of neither generator
  // (docs/orders/rl-split-order.md §1.6).
  const std::string ver = j.at("corpus").at("ver").as_str();
  CHECK((ver == "v1" || ver == "v2"));
  // Every scene falls in a half of the frozen split, and the halves add up to the headline.
  const Json& sp = j.at("split");
  CHECK(sp.at("id").as_str() == "split.v1");
  CHECK_FALSE(sp.has("none"));
  const Json& tr = sp.at("train");
  const Json& te = sp.at("test");
  CHECK(tr.at("n_pair").as_num() + te.at("n_pair").as_num() == j.at("n_pair").as_num());
  CHECK(tr.at("solved").as_num() + te.at("solved").as_num() == j.at("solver").at("solved").as_num());
  CHECK(tr.at("illegal").as_num() + te.at("illegal").as_num() == j.at("solver").at("illegal").as_num());
}


