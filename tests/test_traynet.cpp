#include "catch_amalgamated.hpp"
#include "obrussa/document.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/pipenet.h"
#include "obrussa/rule_pack.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/store.h"
#include "obrussa/traynet.h"
#include "obrussa/verifier.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace obrussa;

namespace {

std::string pack_path() { return std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json"; }

bool env_on(const char* k) {
  const char* v = std::getenv(k);
  return v && *v && *v != '0';
}

bool require_occt(const char* what) {
  if (occ_available()) return true;
  if (env_on("OBRUSSA_REQUIRE_OCCT")) FAIL("OCCT required but not built: " << what);
  SKIP("OCCT not built");
  return false;
}

Session fresh() {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(pack_path(), &err));
  REQUIRE(err.empty());
  s.new_document();
  return s;
}

Spec hv24() {
  Spec s;
  s.id = "s_hv_cable_24";
  s.od_mm = 24;
  s.r_min_mm = 192;
  s.sys = SystemKind::hv;
  s.solver = SolverKind::cable;
  return s;
}

std::string hex(uint64_t v) {
  char buf[24];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

// One tray along X (3000 × 200 × 100, centreline z 1200) and ports pA, pB h under it, 2000 mm apart,
// axis +z. The one sequence is up, along, down: 2·h + 2000 long with two 90° corners.
void one_tray(Session* s, double h) {
  Xform xf;
  xf.t = {1500, 0, 1200};
  const CmdOut t = s->add_box({3000, 200, 100}, xf, "tray0");
  REQUIRE(t.ok);
  REQUIRE(s->set_corridor(t.id, true, 0.4).ok);
  REQUIRE(s->add_spec(hv24()).ok);
  for (int k = 0; k < 2; ++k) {
    Port p;
    p.id = k == 0 ? "pA" : "pB";
    p.p_local = {k == 0 ? 500.0 : 2500.0, 0, 1200 - h};
    p.axis_local = {0, 0, 1};
    p.sys = SystemKind::hv;
    p.spec_id = "s_hv_cable_24";
    REQUIRE(s->define_port(p).ok);
  }
}

TnGraph one_tray_graph(const Session& s) {
  const Spec& sp = s.doc.specs.at("s_hv_cable_24");
  const Port &A = s.doc.ports.at("pA"), &B = s.doc.ports.at("pB");
  return tn_with_ports(tn_island_graph(s.doc, s.pack, sp), s.pack, sp, port_world_p(s.doc, A),
                       port_world_axis(s.doc, A), port_world_p(s.doc, B), port_world_axis(s.doc, B));
}

std::filesystem::path fresh_dir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);
  return dir;
}

Json gen_payload(int family, int seed, int n_tray, const std::filesystem::path& out, bool overwrite) {
  Json p = Json::obj();
  p.o["family"] = Json::number(family);
  p.o["seed"] = Json::number(seed);
  p.o["n_tray"] = Json::number(n_tray);
  p.o["out"] = Json::str(out.string());
  p.o["split"] = Json::str("test");
  if (overwrite) p.o["overwrite"] = Json::boolean(true);
  return p;
}

std::vector<Json> read_rows(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  REQUIRE(f);
  std::vector<Json> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    std::string err;
    out.push_back(parse_json(line, &err));
    INFO(line);
    REQUIRE(err.empty());
  }
  return out;
}

// A row without its wall-clock keys (t_*), as text.
std::string untimed(Json row) {
  for (auto it = row.o.begin(); it != row.o.end();)
    it = it->first.rfind("t_", 0) == 0 || it->first == "t" ? row.o.erase(it) : std::next(it);
  if (row.o.count("seqs"))
    for (auto& q : row.o["seqs"].a)
      for (auto it = q.o.begin(); it != q.o.end();) it = it->first.rfind("t_", 0) == 0 ? q.o.erase(it) : std::next(it);
  if (row.o.count("base"))
    for (auto it = row.o["base"].o.begin(); it != row.o["base"].o.end();)
      it = it->first == "t" ? row.o["base"].o.erase(it) : std::next(it);
  return dump_json(row);
}

// TrayNetEval rows have no tn_kshortest counters. Drop those, then the clocks.
std::string canon_eval(Json row) {
  for (const char* k : {"pops", "pushed", "cut_fit", "dup", "cap"}) row.o.erase(k);
  return untimed(std::move(row));
}

bool pts_bits(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t xa = 0, ya = 0, za = 0, xb = 0, yb = 0, zb = 0;
    std::memcpy(&xa, &a[i].x, sizeof xa);
    std::memcpy(&ya, &a[i].y, sizeof ya);
    std::memcpy(&za, &a[i].z, sizeof za);
    std::memcpy(&xb, &b[i].x, sizeof xb);
    std::memcpy(&yb, &b[i].y, sizeof yb);
    std::memcpy(&zb, &b[i].z, sizeof zb);
    if (xa != xb || ya != yb || za != zb) return false;
  }
  return true;
}

std::vector<int> edge_ids(const Json& arr) {
  std::vector<int> e;
  for (auto& x : arr.a) e.push_back(static_cast<int>(x.as_num(0)));
  return e;
}

// The ER-1 scene file (docs/orders/er-scene-order.md): a virtual engine room of catalogue sizes.
std::string er1_scene() { return std::string(OBRUSSA_PACKS_DIR) + "/../bench/er/er1.scene.json"; }

Json scene_payload(const std::string& scene, const std::filesystem::path& out) {
  Json p = Json::obj();
  p.o["scene"] = Json::str(scene);
  p.o["out"] = Json::str(out.string());
  return p;
}

Json read_json(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  REQUIRE(f);
  const std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string err;
  Json j = parse_json(raw, &err);
  INFO(path.string());
  REQUIRE(err.empty());
  return j;
}

}  // namespace

TEST_CASE("tray net layouts are deterministic per family and seed", "[traynet]") {
  for (int f = 1; f <= kTnFamilies; ++f)
    for (int seed = 0; seed < 3; ++seed) {
      const int n = f == 5 ? 24 : 14;
      TnLayout a, b, c;
      std::string err;
      INFO("family " << f << " seed " << seed);
      REQUIRE(tn_layout(f, static_cast<uint64_t>(seed), n, &a, &err));
      REQUIRE(tn_layout(f, static_cast<uint64_t>(seed), n, &b, &err));
      REQUIRE(tn_layout(f, static_cast<uint64_t>(seed) + 100, n, &c, &err));
      CHECK(tn_layout_fp(a) == tn_layout_fp(b));
      CHECK(tn_layout_fp(a) != tn_layout_fp(c));
      REQUIRE(a.ports.size() >= 8);
      REQUIRE(a.n_tray >= 9);
      for (int i = 0; i < static_cast<int>(a.boxes.size()); ++i)
        CHECK((a.boxes[static_cast<size_t>(i)].role == kTnTray) == (i < a.n_tray));
      for (auto& p : a.ports) {
        CHECK(p.tray >= 0);
        CHECK(p.tray < a.n_tray);
        CHECK(p.axis.z == 1.0);
      }
    }
  TnLayout x;
  std::string err;
  CHECK_FALSE(tn_layout(0, 1, 14, &x, &err));
  CHECK_FALSE(tn_layout(7, 1, 14, &x, &err));
  CHECK_FALSE(tn_layout(1, 1, 8, &x, &err));
  CHECK_FALSE(tn_layout(1, 1, 41, &x, &err));
}

TEST_CASE("brep_contains_point answers a turned box and cylinder as their solids", "[traynet]") {
  if (!require_occt("brep_contains_point")) return;
  Session s = fresh();
  // R = Rx(20°)·Rz(30°), row-major as Xform::apply reads it: no face lies on a world axis.
  const double pi = std::acos(-1.0), a = 30 * pi / 180, b = 20 * pi / 180;
  const double ca = std::cos(a), sa = std::sin(a), cb = std::cos(b), sb = std::sin(b);
  Xform xf;
  const double r[9] = {ca, -sa, 0, cb * sa, cb * ca, -sb, sb * sa, sb * ca, cb};
  for (int i = 0; i < 9; ++i) xf.r[i] = r[i];
  xf.t = {1000, -500, 300};
  const CmdOut box = s.add_box({400, 200, 100}, xf, "box");
  const CmdOut cyl = s.add_cyl(150, 400, xf, "cyl");
  REQUIRE(box.ok);
  REQUIRE(cyl.ok);
  // Local points: in by 0.01 mm → inside; out by 0.01 mm (the classifier decides) or far (the box
  // test decides) → outside.
  const std::vector<std::pair<Vec3, bool>> in_box = {
      {{0, 0, 0}, true},           {{199.99, 0, 0}, true},    {{-199.99, 99.99, -49.99}, true},
      {{199.99, -99.99, 49.99}, true}, {{200.01, 0, 0}, false}, {{0, -100.01, 0}, false},
      {{0, 0, 50.01}, false},      {{202, 0, 0}, false},       {{-200.01, -100.01, -50.01}, false},
      {{3000, 3000, 3000}, false}};
  const std::vector<std::pair<Vec3, bool>> in_cyl = {
      {{0, 0, 0}, true},      {{149.99, 0, 0}, true},  {{0, 0, 199.99}, true}, {{105, 105, 0}, true},
      {{150.01, 0, 0}, false}, {{0, 0, 200.01}, false}, {{107, 107, 0}, false}, {{160, 0, 0}, false},
      {{0, -152, -199}, false}};
  const Instance& ib = s.doc.instances.at(box.id);
  const Instance& ic = s.doc.instances.at(cyl.id);
  for (auto& [q, want] : in_box) {
    INFO("box " << q.x << " " << q.y << " " << q.z);
    CHECK(brep_contains_point(s.doc, ib, xf.apply(q)) == want);
  }
  for (auto& [q, want] : in_cyl) {
    INFO("cyl " << q.x << " " << q.y << " " << q.z);
    CHECK(brep_contains_point(s.doc, ic, xf.apply(q)) == want);
  }
}

TEST_CASE("an axis tray island carries its centreline inside its box", "[traynet]") {
  if (!require_occt("tray_islands")) return;
  Session s = fresh();
  one_tray(&s, 400);
  const Spec& sp = s.doc.specs.at("s_hv_cable_24");
  const auto isl = tray_islands(s.doc, s.pack, sp);
  const auto box = clip_support_islands(s.doc, s.pack, sp);
  REQUIRE(isl.size() == 1);
  REQUIRE(box.size() == 1);
  CHECK(isl[0].long_ax == 0);
  CHECK(isl[0].box.mn.x == box[0].mn.x);
  CHECK(isl[0].box.mx.x == box[0].mx.x);
  CHECK(isl[0].c0.y == 0.0);
  CHECK(isl[0].c0.z == 1200.0);
  CHECK(isl[0].c1.z == 1200.0);
  CHECK(isl[0].c0.x < 500.0);
  CHECK(isl[0].c1.x > 2500.0);
}

TEST_CASE("tn_kshortest on one tray: the arc sequence, and the cut when the rise is short", "[traynet]") {
  if (!require_occt("tn_kshortest")) return;
  {
    Session s = fresh();
    one_tray(&s, 400);
    const TnGraph g = one_tray_graph(s);
    CHECK(g.n_island == 1);
    CHECK(g.edges.size() == 2);
    TnKStat st;
    const auto list = tn_kshortest(g, s.pack, s.doc.specs.at("s_hv_cable_24"), 32, 1000, &st);
    REQUIRE(list.size() == 1);
    CHECK(list[0].corners == 2);
    CHECK(list[0].len == Catch::Approx(2800.0).margin(1e-9));
    CHECK(list[0].cost == Catch::Approx(2830.0).margin(1e-9));
    CHECK(list[0].nodes == std::vector<int>{1, 0, 2});
    CHECK_FALSE(st.cap);
    CHECK(st.cut_fit == 0);
  }
  {
    // A 230 mm rise leaves 230 − (2·OD − eps/2) = 182.03 of straight for a 192 mm tangent.
    Session s = fresh();
    one_tray(&s, 230);
    TnKStat st;
    const auto list = tn_kshortest(one_tray_graph(s), s.pack, s.doc.specs.at("s_hv_cable_24"), 32, 1000, &st);
    CHECK(list.empty());
    CHECK(st.cut_fit >= 1);
  }
}

TEST_CASE("a via sequence on one tray verifies", "[traynet]") {
  if (!require_occt("solve_via_waypoints")) return;
  Session s = fresh();
  one_tray(&s, 400);
  const Spec& sp = s.doc.specs.at("s_hv_cable_24");
  const auto list = tn_kshortest(one_tray_graph(s), s.pack, sp, 1, 1000);
  REQUIRE(list.size() == 1);
  const Occupancy occ = via_occupancy(s.doc, s.pack, s.doc.ports.at("pA"), s.doc.ports.at("pB"), sp);
  ViaStat vs;
  const SolveResult sr = solve_via_waypoints(occ, s.doc, s.pack, sp, list[0].pts, &vs);
  INFO(sr.code << " " << sr.detail);
  REQUIRE(sr.ok);
  CHECK(vs.n_astar == 0);
  CHECK(vs.blocked_leg < 0);
  const CmdOut v = s.verify_candidate("pA", "pB", sp.id, 1, sr);
  INFO(v.code << " " << v.error);
  CHECK(v.ok);
  CHECK(s.doc.runs.empty());
}

TEST_CASE("GenTrayNet refuses an existing scene and regenerates the same layout", "[traynet]") {
  if (!require_occt("GenTrayNet")) return;
  const auto dir = fresh_dir("obrussa_traynet_gen");
  const auto out = dir / "tn_f1_s003.obrussa";
  Session s = fresh();
  const CmdOut a = s.apply("GenTrayNet", gen_payload(1, 3, 12, out, false));
  INFO(a.code << " " << a.error);
  REQUIRE(a.ok);
  REQUIRE(std::filesystem::exists(out));
  REQUIRE(std::filesystem::exists(out.string() + ".pairs.json"));
  CHECK(a.extra.at("gen").as_str() == "traynet");
  CHECK(a.extra.at("pairs").a.size() >= 1);
  for (auto& p : a.extra.at("pairs").a) CHECK(p.at("hops").as_num(0) >= 3);
  const CmdOut again = s.apply("GenTrayNet", gen_payload(1, 3, 12, out, false));
  CHECK_FALSE(again.ok);
  CHECK(again.code == "EXISTS");
  const CmdOut re = s.apply("GenTrayNet", gen_payload(1, 3, 12, out, true));
  REQUIRE(re.ok);
  CHECK(re.extra.at("layout_fp").as_str() == a.extra.at("layout_fp").as_str());
  CHECK(re.extra.at("graph_fp").as_str() == a.extra.at("graph_fp").as_str());
  CHECK(dump_json(re.extra.at("pairs")) == dump_json(a.extra.at("pairs")));
  TnLayout lay;
  std::string err;
  REQUIRE(tn_layout(1, 3, 12, &lay, &err));
  CHECK(a.extra.at("layout_fp").as_str() == hex(tn_layout_fp(lay)));
}

TEST_CASE("TrayNetEnum rows repeat outside their timing keys and leave no run", "[traynet]") {
  if (!require_occt("TrayNetEnum")) return;
  const auto dir = fresh_dir("obrussa_traynet_enum");
  {
    Session s = fresh();
    const CmdOut g = s.apply("GenTrayNet", gen_payload(1, 3, 12, dir / "tn_f1_s003.obrussa", false));
    REQUIRE(g.ok);
  }
  std::vector<std::vector<Json>> runs;
  for (int rep = 0; rep < 2; ++rep) {
    Session s = fresh();
    Json p = Json::obj();
    p.o["dir"] = Json::str(dir.string());
    p.o["out"] = Json::str((dir / ("rows" + std::to_string(rep) + ".jsonl")).string());
    p.o["k"] = Json::number(3);
    p.o["max_pair"] = Json::number(2);
    p.o["base"] = Json::boolean(rep == 0);
    const CmdOut o = s.apply("TrayNetEnum", p);
    INFO(o.code << " " << o.error);
    REQUIRE(o.ok);
    CHECK(o.extra.at("n_pair").as_num(0) == 2);
    CHECK(s.doc.runs.empty());
    runs.push_back(read_rows(dir / ("rows" + std::to_string(rep) + ".jsonl")));
  }
  REQUIRE(runs[0].size() == 2);
  REQUIRE(runs[1].size() == 2);
  for (size_t i = 0; i < 2; ++i) {
    Json a = runs[0][i];
    CHECK(a.has("base"));
    if (!a.has("early")) CHECK(a.at("base").has("time_cut"));
    a.o.erase("base");
    CHECK(untimed(a) == untimed(runs[1][i]));
    const Json& r = runs[1][i];
    if (r.has("early")) continue;
    int first = -1, n_ok = 0;
    for (auto& q : r.at("seqs").a)
      if (q.at("out").as_str() == "solved") {
        if (first < 0) first = static_cast<int>(q.at("i").as_num(0));
        ++n_ok;
      }
    CHECK(r.at("first_ok").as_num(0) == first);
    CHECK(r.at("n_ok").as_num(0) == n_ok);
    CHECK(r.at("n_seq").as_num(0) <= 3);
  }
}

TEST_CASE("tn_seq_of rebuilds every tn_kshortest sequence", "[traynet]") {
  if (!require_occt("tn_seq_of")) return;
  const auto dir = fresh_dir("obrussa_traynet_seq");
  Session s = fresh();
  const CmdOut g = s.apply("GenTrayNet", gen_payload(1, 3, 12, dir / "tn_f1_s003.obrussa", false));
  INFO(g.code << " " << g.error);
  REQUIRE(g.ok);
  int n_seq = 0;
  for (auto& e : g.extra.at("pairs").a) {
    const auto a = e.at("a").as_str(), b = e.at("b").as_str(), spec = e.at("spec_id").as_str();
    const Spec& sp = s.doc.specs.at(spec);
    const TnGraph graph =
        tn_with_ports(tn_island_graph(s.doc, s.pack, sp), s.pack, sp, port_world_p(s.doc, s.doc.ports.at(a)),
                      port_world_axis(s.doc, s.doc.ports.at(a)), port_world_p(s.doc, s.doc.ports.at(b)),
                      port_world_axis(s.doc, s.doc.ports.at(b)));
    const auto list = tn_kshortest(graph, s.pack, sp, 32, 200000);
    REQUIRE_FALSE(list.empty());
    for (auto& q : list) {
      const TnSeqOf got = tn_seq_of(graph, s.pack, sp, q.edges);
      INFO("pair " << e.at("a").as_str() << " edges " << q.edges.size());
      REQUIRE(got.ok);
      CHECK(got.seq.nodes == q.nodes);
      CHECK(got.seq.cost == q.cost);
      CHECK(got.seq.len == q.len);
      CHECK(got.seq.corners == q.corners);
      CHECK(pts_bits(got.seq.pts, q.pts));
      ++n_seq;
    }
    const std::vector<int>& edges = list[0].edges;
    std::vector<int> rev = edges;
    std::reverse(rev.begin(), rev.end());
    const TnSeqOf back = tn_seq_of(graph, s.pack, sp, rev);
    CHECK_FALSE(back.ok);
    CHECK(back.why == "PATH");
    const TnEdge& e0 = graph.edges[static_cast<size_t>(edges[0])];
    const int at = e0.a == graph.n_island ? e0.b : e0.a;
    int other = -1;
    for (int ei = 0; ei < static_cast<int>(graph.edges.size()); ++ei) {
      const TnEdge& E = graph.edges[static_cast<size_t>(ei)];
      if (E.a != at && E.b != at) {
        other = ei;
        break;
      }
    }
    REQUIRE(other >= 0);
    const TnSeqOf cut = tn_seq_of(graph, s.pack, sp, std::vector<int>{edges[0], other});
    CHECK_FALSE(cut.ok);
    CHECK(cut.why == "PATH");
    const TnSeqOf oor = tn_seq_of(graph, s.pack, sp, std::vector<int>{-1});
    CHECK_FALSE(oor.ok);
    CHECK(oor.why == "PATH");
  }
  CHECK(n_seq > 0);
  {
    Session t = fresh();
    one_tray(&t, 230);
    const TnGraph graph = one_tray_graph(t);
    int eA = -1, eB = -1;
    for (int i = 0; i < static_cast<int>(graph.edges.size()); ++i) {
      if (graph.edges[static_cast<size_t>(i)].b == graph.n_island) eA = i;
      if (graph.edges[static_cast<size_t>(i)].b == graph.n_island + 1) eB = i;
    }
    REQUIRE(eA >= 0);
    REQUIRE(eB >= 0);
    const TnSeqOf room = tn_seq_of(graph, t.pack, t.doc.specs.at("s_hv_cable_24"), {eA, eB});
    CHECK_FALSE(room.ok);
    CHECK(room.why == "ROOM");
  }
}

TEST_CASE("TrayNetEval replays TrayNetEnum rows", "[traynet]") {
  if (!require_occt("TrayNetEval")) return;
  const auto dir = fresh_dir("obrussa_traynet_eval");
  const auto scene = dir / "tn_f1_s003.obrussa";
  {
    Session s = fresh();
    REQUIRE(s.apply("GenTrayNet", gen_payload(1, 3, 12, scene, false)).ok);
  }
  const auto enum_path = dir / "enum.jsonl";
  const auto eval_path = dir / "eval.jsonl";
  Json items = Json::arr();
  {
    Session s = fresh();
    Json p = Json::obj();
    p.o["dir"] = Json::str(dir.string());
    p.o["out"] = Json::str(enum_path.string());
    p.o["k"] = Json::number(8);
    p.o["base"] = Json::boolean(false);
    const CmdOut o = s.apply("TrayNetEnum", p);
    INFO(o.code << " " << o.error);
    REQUIRE(o.ok);
    CHECK(s.doc.runs.empty());
  }
  const auto enum_rows = read_rows(enum_path);
  REQUIRE(enum_rows.size() == 6);
  for (auto& row : enum_rows) {
    Json it = Json::obj();
    it.o["pair"] = row.at("pair");
    Json seqs = Json::arr();
    if (row.has("seqs"))
      for (auto& q : row.at("seqs").a) seqs.a.push_back(q.at("edges"));
    it.o["seqs"] = std::move(seqs);
    items.a.push_back(std::move(it));
  }
  Session s = fresh();
  Json p = Json::obj();
  p.o["path"] = Json::str(scene.string());
  p.o["out"] = Json::str(eval_path.string());
  p.o["items"] = std::move(items);
  p.o["base"] = Json::boolean(false);
  const CmdOut o = s.apply("TrayNetEval", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  CHECK(s.doc.runs.empty());
  const auto eval_rows = read_rows(eval_path);
  REQUIRE(eval_rows.size() == enum_rows.size());
  for (size_t i = 0; i < enum_rows.size(); ++i) {
    const std::string a = canon_eval(enum_rows[i]), b = canon_eval(eval_rows[i]);
    if (a != b) {
      INFO(a);
      INFO(b);
    }
    CHECK(a == b);
  }
}

TEST_CASE("TrayNetEval reports a bad path without solving", "[traynet]") {
  if (!require_occt("TrayNetEval bad")) return;
  const auto dir = fresh_dir("obrussa_traynet_bad");
  const auto scene = dir / "tn_f1_s003.obrussa";
  {
    Session s = fresh();
    REQUIRE(s.apply("GenTrayNet", gen_payload(1, 3, 12, scene, false)).ok);
  }
  const auto enum_path = dir / "enum.jsonl";
  {
    Session s = fresh();
    Json p = Json::obj();
    p.o["dir"] = Json::str(dir.string());
    p.o["out"] = Json::str(enum_path.string());
    p.o["k"] = Json::number(8);
    p.o["base"] = Json::boolean(false);
    REQUIRE(s.apply("TrayNetEnum", p).ok);
  }
  int pair = -1;
  std::vector<int> good;
  for (auto& row : read_rows(enum_path)) {
    if (!row.has("seqs")) continue;
    for (auto& q : row.at("seqs").a)
      if (q.at("out").as_str() == "solved") {
        pair = static_cast<int>(row.at("pair").as_num(-1));
        good = edge_ids(q.at("edges"));
        break;
      }
    if (pair >= 0) break;
  }
  REQUIRE(pair >= 0);
  REQUIRE_FALSE(good.empty());
  Json seqs = Json::arr();
  Json bad = Json::arr();
  bad.a.push_back(Json::number(good[0]));
  bad.a.push_back(Json::number(good[0]));
  Json ok = Json::arr();
  for (int e : good) ok.a.push_back(Json::number(e));
  seqs.a.push_back(std::move(bad));
  seqs.a.push_back(std::move(ok));
  Json it = Json::obj();
  it.o["pair"] = Json::number(pair);
  it.o["seqs"] = std::move(seqs);
  Json items = Json::arr();
  items.a.push_back(std::move(it));
  Session s = fresh();
  Json p = Json::obj();
  p.o["path"] = Json::str(scene.string());
  p.o["out"] = Json::str((dir / "eval.jsonl").string());
  p.o["items"] = std::move(items);
  const CmdOut o = s.apply("TrayNetEval", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  const auto rows = read_rows(dir / "eval.jsonl");
  REQUIRE(rows.size() == 1);
  const Json& r = rows[0];
  REQUIRE(r.at("seqs").a.size() == 2);
  const Json& q0 = r.at("seqs").a[0];
  CHECK(q0.at("out").as_str() == "bad:PATH");
  CHECK(q0.at("t_solve").as_num(-1) == 0);
  CHECK(q0.at("n_astar").as_num(-1) == 0);
  CHECK(r.at("first_ok").as_num(-2) == 1);
  CHECK(r.at("seqs").a[1].at("out").as_str() == "solved");
}

TEST_CASE("TrayNetGraph dumps the ported graph relative to port A", "[traynet]") {
  if (!require_occt("TrayNetGraph")) return;
  const auto dir = fresh_dir("obrussa_traynet_graph");
  const auto scene = dir / "tn_f1_s003.obrussa";
  {
    Session s = fresh();
    REQUIRE(s.apply("GenTrayNet", gen_payload(1, 3, 12, scene, false)).ok);
  }
  const auto enum_path = dir / "enum.jsonl";
  const auto graph_path = dir / "graphs.jsonl";
  {
    Session s = fresh();
    Json p = Json::obj();
    p.o["dir"] = Json::str(dir.string());
    p.o["out"] = Json::str(enum_path.string());
    p.o["k"] = Json::number(1);
    p.o["base"] = Json::boolean(false);
    REQUIRE(s.apply("TrayNetEnum", p).ok);
  }
  Session s = fresh();
  Json p = Json::obj();
  p.o["path"] = Json::str(scene.string());
  p.o["out"] = Json::str(graph_path.string());
  const CmdOut o = s.apply("TrayNetGraph", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  const auto erows = read_rows(enum_path);
  const auto grows = read_rows(graph_path);
  REQUIRE(grows.size() == erows.size());
  std::string err;
  Session doc = fresh();
  REQUIRE(load_obrussa(&doc, scene.string(), &err));
  for (size_t i = 0; i < grows.size(); ++i) {
    const Json& g = grows[i];
    const Json& e = erows[i];
    INFO("pair " << i);
    CHECK(g.at("graph_fp").as_str() == e.at("graph_fp").as_str());
    CHECK(g.at("n_island").as_num(-1) == e.at("n_island").as_num(-2));
    CHECK(g.at("hops").as_num(-1) == e.at("hops").as_num(-2));
    CHECK(g.at("cell").as_num(-1) == e.at("cell").as_num(-2));
    const Json& ap = g.at("ports").at("a").at("p");
    REQUIRE(ap.a.size() == 3);
    CHECK(ap.a[0].as_num(1) == 0);
    CHECK(ap.a[1].as_num(1) == 0);
    CHECK(ap.a[2].as_num(1) == 0);
    int non_port = 0;
    std::map<int, int> deg;
    for (auto& ed : g.at("edges").a) {
      if (ed.at("kind").as_str() != "port") ++non_port;
      const int a = static_cast<int>(ed.at("a").as_num(-1));
      const int b = static_cast<int>(ed.at("b").as_num(-1));
      ++deg[a];
      ++deg[b];
      const double los = ed.at("los").as_num(-1);
      CHECK((los == 0.0 || los == 1.0));
    }
    CHECK(non_port == static_cast<int>(g.at("n_edge").as_num(-1)));
    int n_island = 0, expect_legs = 0;
    for (auto& n : g.at("nodes").a) {
      if (n.at("kind").as_str() != "island") continue;
      ++n_island;
      const int d = deg[static_cast<int>(n.at("i").as_num(-1))];
      expect_legs += d * (d - 1) / 2;
    }
    CHECK(n_island == static_cast<int>(g.at("n_island").as_num(-1)));
    CHECK(static_cast<int>(g.at("legs").a.size()) == expect_legs);
    for (auto& leg : g.at("legs").a) {
      REQUIRE(leg.a.size() == 5);
      const double los = leg.a[3].as_num(-1);
      CHECK((los == 0.0 || los == 1.0));
    }
    const Spec& sp = doc.doc.specs.at(g.at("spec").as_str());
    CHECK(g.at("R").as_num(-1) == sp.r_min_mm);
    CHECK(g.at("od").as_num(-1) == sp.od_mm);
    CHECK(g.at("eps").as_num(-1) == doc.pack.eps_mm);
    CHECK(g.at("bend_extra").as_num(-1) == doc.pack.cable_bend_extra);
    CHECK(g.at("keep").as_num(-1) == 2.0 * sp.od_mm - 0.5 * doc.pack.eps_mm);
    CHECK(g.at("span").as_num(-1) == doc.pack.clip_span(SolverKind::cable));
    CHECK(g.at("clip_end").as_num(-1) == doc.pack.clip_end_mm);
  }
}

TEST_CASE("BuildScene builds er1 and refuses to overwrite", "[scene]") {
  if (!require_occt("BuildScene")) return;
  const auto dir = fresh_dir("obrussa_scene_build");
  const auto out = dir / "er1.obrussa";
  Session s = fresh();
  const CmdOut o = s.apply("BuildScene", scene_payload(er1_scene(), out));
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  CHECK(o.id == out.string());
  CHECK(o.extra.at("kind").as_str() == "er1");
  CHECK(o.extra.at("pack").as_str() == "marine.v1");
  CHECK(o.extra.at("scene_fnv").as_str() == "bec36a236e98e24");
  CHECK(o.extra.at("n_box").as_num(0) == 76);
  CHECK(o.extra.at("n_tray").as_num(0) == 48);
  CHECK(o.extra.at("n_spec").as_num(0) == 5);
  CHECK(o.extra.at("n_port").as_num(0) == 50);
  CHECK(o.extra.at("n_pair").as_num(0) == 25);

  Session r = fresh();
  std::string err;
  REQUIRE(load_obrussa(&r, out.string(), &err));
  CHECK(r.doc.rule_pack_id == "marine.v1");
  CHECK(r.doc.instances.size() == 76);
  CHECK(r.doc.corridors.size() == 48);
  CHECK(r.doc.specs.size() == 5);
  CHECK(r.doc.ports.size() == 50);
  CHECK(r.doc.runs.empty());
  int n_prefer = 0;
  const Instance* me1 = nullptr;
  for (auto& kv : r.doc.instances) {
    if (is_prefer_corridor(r.doc, kv.second)) ++n_prefer;
    if (kv.second.name == "ME1") me1 = &kv.second;
  }
  CHECK(n_prefer == 48);
  REQUIRE(me1);
  const Aabb bb = instance_aabb(r.doc, *me1);  // at (1600, 1558, 300), size (3192, 2284, 2225)
  CHECK(bb.mn.x == 1600);
  CHECK(bb.mn.y == 1558);
  CHECK(bb.mn.z == 300);
  CHECK(bb.mx.x == 4792);
  CHECK(bb.mx.y == 3842);
  CHECK(bb.mx.z == 2525);

  const Json side = read_json(out.string() + ".pairs.json");
  CHECK(side.at("gen").as_str() == "scene");
  CHECK(side.at("kind").as_str() == "er1");
  CHECK(side.at("family").as_str() == "er1");
  CHECK(side.at("split").as_str() == "none");
  CHECK(side.at("pack").as_str() == "marine.v1");
  CHECK(side.at("scene_fnv").as_str() == "bec36a236e98e24");
  const auto& pairs = side.at("pairs").a;
  REQUIRE(pairs.size() == 25);
  const Json& g1 = pairs[0];  // DG1.G → MSB.G1, P70
  CHECK(g1.at("tag").as_str() == "G1");
  CHECK(g1.at("seed").as_num(-1) == 0);
  REQUIRE(r.doc.ports.count(g1.at("a").as_str()));
  REQUIRE(r.doc.ports.count(g1.at("b").as_str()));
  REQUIRE(r.doc.specs.count(g1.at("spec_id").as_str()));
  const Port& a = r.doc.ports.at(g1.at("a").as_str());
  CHECK(a.name == "DG1.G");
  CHECK(a.p_local.x == 7639);
  CHECK(a.p_local.y == 1000);
  CHECK(a.p_local.z == 900);
  CHECK(a.axis_local.x == 1);
  CHECK(a.axis_local.y == 0);
  CHECK(a.axis_local.z == 0);
  CHECK(a.instance_id.empty());
  CHECK(a.spec_id == g1.at("spec_id").as_str());
  CHECK(r.doc.ports.at(g1.at("b").as_str()).name == "MSB.G1");
  const Spec& sp = r.doc.specs.at(g1.at("spec_id").as_str());
  CHECK(sp.od_mm == 39);
  CHECK(sp.r_min_mm == 234);
  CHECK(sp.sys == SystemKind::lv_power);
  CHECK(sp.solver == SolverKind::cable);
  CHECK(pairs[24].at("tag").as_str() == "C9");
  CHECK(pairs[24].at("seed").as_num(-1) == 24);

  const CmdOut again = s.apply("BuildScene", scene_payload(er1_scene(), out));
  CHECK_FALSE(again.ok);
  CHECK(again.code == "EXISTS");
}

TEST_CASE("BuildScene refuses a malformed scene and writes nothing", "[scene]") {
  if (!require_occt("BuildScene")) return;
  const auto dir = fresh_dir("obrussa_scene_refuse");
  const Json base = read_json(er1_scene());
  struct Case {
    const char* name;
    const char* code;
    const char* msg;
    void (*edit)(Json*);
  };
  const Case cases[] = {
      {"format", "SCENE", "format", [](Json* j) { j->o["format"] = Json::str("obrussa-corpus"); }},
      {"units", "SCENE", "units", [](Json* j) { j->o["units"] = Json::str("m"); }},
      {"pack", "PACK", "", [](Json* j) { j->o["pack"] = Json::str("no_such_pack"); }},
      {"size", "SCENE", "box ME1: size",
       [](Json* j) {
         for (auto& b : j->o["boxes"].a)
           if (b.at("name").as_str() == "ME1") b.o["size"].a[1] = Json::number(0);
       }},
      {"axis", "SCENE", "port DG1.G: axis",
       [](Json* j) { j->o["ports"].a[0].o["ax"] = Json::arr({Json::number(0), Json::number(0), Json::number(0)}); }},
      {"dup", "SCENE", "port DG1.G: duplicate", [](Json* j) { j->o["ports"].a[1].o["name"] = Json::str("DG1.G"); }},
      {"spec", "SCENE", "cable G1: spec", [](Json* j) { j->o["cables"].a[0].o["spec"] = Json::str("S"); }},
      {"port", "SCENE", "cable G1: no port NOPE", [](Json* j) { j->o["cables"].a[0].o["a"] = Json::str("NOPE"); }},
  };
  Session s = fresh();
  for (const Case& c : cases) {
    INFO(c.name);
    Json j = base;
    c.edit(&j);
    const auto scene = dir / (std::string(c.name) + ".scene.json");
    {
      std::ofstream f(scene, std::ios::binary);
      f << dump_json(j);
    }
    const auto out = dir / (std::string(c.name) + ".obrussa");
    const CmdOut o = s.apply("BuildScene", scene_payload(scene.string(), out));
    INFO(o.code << " " << o.error);
    CHECK_FALSE(o.ok);
    CHECK(o.code == c.code);
    CHECK(o.error.find(c.msg) != std::string::npos);
    CHECK_FALSE(std::filesystem::exists(out));
    CHECK_FALSE(std::filesystem::exists(out.string() + ".pairs.json"));
  }
}

TEST_CASE("TrayNetEnum and TrayNetGraph read a BuildScene sidecar", "[scene]") {
  if (!require_occt("BuildScene")) return;
  const auto dir = fresh_dir("obrussa_scene_tn");
  const auto scene = dir / "er1.obrussa";
  {
    Session s = fresh();
    const CmdOut b = s.apply("BuildScene", scene_payload(er1_scene(), scene));
    INFO(b.code << " " << b.error);
    REQUIRE(b.ok);
  }
  Json p = Json::obj();
  p.o["dir"] = Json::str(dir.string());
  p.o["out"] = Json::str((dir / "enum.jsonl").string());
  p.o["k"] = Json::number(1);
  p.o["max_pair"] = Json::number(1);
  p.o["base"] = Json::boolean(false);
  Json g = Json::obj();
  g.o["path"] = Json::str(scene.string());
  g.o["out"] = Json::str((dir / "graph.jsonl").string());
  g.o["pairs"] = Json::arr({Json::number(0)});
  {
    Session s = fresh();
    const CmdOut o = s.apply("TrayNetEnum", p);
    INFO(o.code << " " << o.error);
    REQUIRE(o.ok);
    CHECK(o.extra.at("n_pair").as_num(0) == 1);
    const CmdOut og = s.apply("TrayNetGraph", g);
    INFO(og.code << " " << og.error);
    REQUIRE(og.ok);
  }
  const auto er = read_rows(dir / "enum.jsonl");
  const auto gr = read_rows(dir / "graph.jsonl");
  REQUIRE(er.size() == 1);
  REQUIRE(gr.size() == 1);
  // G1: every one of the 48 trays is an island, and both commands see the same ported graph.
  for (const Json* r : {&er[0], &gr[0]}) {
    CHECK(r->at("family").as_str() == "er1");
    CHECK(r->at("split").as_str() == "none");
    CHECK(r->at("hops").is_null());
    CHECK(r->at("pair").as_num(-1) == 0);
    CHECK(r->at("n_island").as_num(-1) == 48);
  }
  CHECK(er[0].at("n_edge").as_num(-1) == 73);  // TrayNetEnum counts the two port edges too
  CHECK(gr[0].at("n_edge").as_num(-1) == 71);
  CHECK(gr[0].at("graph_fp").as_str() == er[0].at("graph_fp").as_str());

  // A sidecar that names no generator is still refused.
  Json side = read_json(scene.string() + ".pairs.json");
  side.o.erase("gen");
  {
    std::ofstream f(scene.string() + ".pairs.json", std::ios::binary);
    f << dump_json(side);
  }
  Session s = fresh();
  p.o["out"] = Json::str((dir / "enum2.jsonl").string());
  g.o["out"] = Json::str((dir / "graph2.jsonl").string());
  CHECK(s.apply("TrayNetEnum", p).code == "SIDECAR");
  CHECK(s.apply("TrayNetGraph", g).code == "SIDECAR");
}

TEST_CASE("TrayNetEnum open_tail finds the sequences the default prunes", "[scene][fallback]") {
  if (!require_occt("BuildScene")) return;
  const auto dir = fresh_dir("obrussa_scene_open_tail");
  {
    Session s = fresh();
    const CmdOut b = s.apply("BuildScene", scene_payload(er1_scene(), dir / "er1.obrussa"));
    INFO(b.code << " " << b.error);
    REQUIRE(b.ok);
  }
  Json p = Json::obj();
  p.o["dir"] = Json::str(dir.string());
  p.o["k"] = Json::number(4);
  p.o["max_pair"] = Json::number(1);
  p.o["base"] = Json::boolean(false);
  Session s = fresh();
  p.o["out"] = Json::str((dir / "off.jsonl").string());
  REQUIRE(s.apply("TrayNetEnum", p).ok);
  p.o["out"] = Json::str((dir / "on.jsonl").string());
  p.o["open_tail"] = Json::boolean(true);
  REQUIRE(s.apply("TrayNetEnum", p).ok);
  const auto off = read_rows(dir / "off.jsonl");
  const auto on = read_rows(dir / "on.jsonl");
  REQUIRE(off.size() == 1);
  REQUIRE(on.size() == 1);
  // G1 (DG1.G to MSB.G1). The default search cuts every prefix whose last leg is a short run to a riser
  // and ends with no sequence (bench/er/er1-head.tn.txt). open_tail keeps them: the first four all verify.
  CHECK(off[0].at("n_seq").as_num(-1) == 0);
  CHECK(off[0].at("pops").as_num(-1) == 114);
  CHECK(off[0].at("cut_fit").as_num(-1) == 126);
  CHECK(on[0].at("n_seq").as_num(-1) == 4);
  CHECK(on[0].at("n_ok").as_num(-1) == 4);
  CHECK(on[0].at("first_ok").as_num(-1) == 0);
  CHECK(on[0].at("graph_fp").as_str() == off[0].at("graph_fp").as_str());
}

TEST_CASE("RecommendRun with tn_fallback takes a tray-net run where the default fails", "[scene][fallback]") {
  if (!require_occt("BuildScene")) return;
  const auto dir = fresh_dir("obrussa_scene_fallback");
  Session s = fresh();
  REQUIRE(s.apply("BuildScene", scene_payload(er1_scene(), dir / "er1.obrussa")).ok);
  CHECK_FALSE(s.tn_fallback);
  const Json side = read_json(dir / "er1.obrussa.pairs.json");
  const Json& c3 = side.at("pairs").a[18];  // C3, the signal pair the fallback solves fastest
  REQUIRE(c3.at("tag").as_str() == "C3");
  const std::string a = c3.at("a").as_str(), b = c3.at("b").as_str(), sp = c3.at("spec_id").as_str();
  const auto seed = static_cast<uint64_t>(c3.at("seed").as_num(0));
  const CmdOut off = s.recommend_run(a, b, sp, seed);
  INFO("default: " << off.code << " " << off.error);
  CHECK_FALSE(off.ok);
  CHECK_FALSE(off.extra.has("tn_fallback"));
  CHECK(s.doc.runs.empty());
  s.tn_fallback = true;
  const CmdOut on = s.recommend_run(a, b, sp, seed);
  INFO("fallback: " << on.code << " " << on.error);
  REQUIRE(on.ok);
  CHECK(on.extra.at("tn_fallback").as_str() == "took");
  CHECK(on.extra.at("tn_fallback_i").as_num(-1) == 0);
  CHECK(on.extra.at("tn_fallback_n").as_num(0) >= 1);
  CHECK_FALSE(on.extra.at("tn_fallback_was").as_str().empty());
  REQUIRE(s.doc.runs.size() == 1);
  const Run& run = s.doc.runs.at(on.id);
  CHECK(run.status == RunStatus::verified);
  CHECK(run.solver == SolverKind::cable);
  CHECK(verify_run(s.doc, s.pack, run).ok);  // the verifier signed it, not the fallback
  CHECK(s.last_cand_run == on.id);
}

// ER-3 (docs/orders/er-lanes-order.md): lanes for the tray-net fallback.
namespace {

// tn_lane_pts input: up from port A, along +x, down to port B, the way a tray-net sequence lists it
// (port, stub end, corners, stub end, port). rise_b is how far above port B the last corner is.
std::vector<Vec3> lane_seq(double rise_b) {
  return {{0, 0, 0}, {0, 0, 300}, {0, 0, 1000}, {2000, 0, 1000}, {2000, 0, 1000 - rise_b + 100}, {2000, 0, 1000 - rise_b}};
}

}  // namespace

TEST_CASE("tn_lane_pts: no shift and short input come back unchanged", "[lanes]") {
  Session s = fresh();
  const Spec sp = hv24();
  const auto in = lane_seq(1000);
  CHECK(pts_bits(tn_lane_pts(in, 0, sp, s.pack), in));
  const std::vector<Vec3> two{{0, 0, 0}, {0, 0, 300}, {500, 0, 300}, {500, 0, 0}};
  CHECK(pts_bits(tn_lane_pts(two, 40, sp, s.pack), two));
}

TEST_CASE("tn_lane_pts: the lane is the path shifted right of travel and entered by an S-bend at each port",
          "[lanes]") {
  Session s = fresh();
  const Spec sp = hv24();
  const auto in = lane_seq(1000);
  const auto out = tn_lane_pts(in, 40, sp, s.pack);
  // port, two knees, two shifted corners, two knees, port.
  REQUIRE(out.size() == 8);
  CHECK(pts_bits({out.front()}, {in.front()}));
  CHECK(pts_bits({out.back()}, {in.back()}));
  // Travelling along +x the right hand is -y.
  CHECK(out[3].x == Catch::Approx(0).margin(1e-9));
  CHECK(out[3].y == Catch::Approx(-40).margin(1e-9));
  CHECK(out[3].z == Catch::Approx(1000).margin(1e-9));
  CHECK(out[4].x == Catch::Approx(2000).margin(1e-9));
  CHECK(out[4].y == Catch::Approx(-40).margin(1e-9));
  // The first knee is on the port axis, at least 2 OD out. The second is a whole lane off it.
  CHECK(out[1].x == Catch::Approx(0).margin(1e-9));
  CHECK(out[1].y == Catch::Approx(0).margin(1e-9));
  CHECK(out[1].z >= 2 * sp.od_mm);
  CHECK(out[2].y == Catch::Approx(-40).margin(1e-6));
  CHECK(out[2].z > out[1].z);
  // The other side of the tray: the mirror image.
  const auto left = tn_lane_pts(in, -40, sp, s.pack);
  REQUIRE(left.size() == 8);
  for (size_t i = 0; i < left.size(); ++i) {
    CHECK(left[i].x == Catch::Approx(out[i].x).margin(1e-9));
    CHECK(left[i].y == Catch::Approx(-out[i].y).margin(1e-9));
    CHECK(left[i].z == Catch::Approx(out[i].z).margin(1e-9));
  }
}

TEST_CASE("tn_lane_pts: a port end with no room for the S-bend keeps its corner on the axis", "[lanes]") {
  Session s = fresh();
  const Spec sp = hv24();
  // Port B is 300 below its corner. A 40 mm S-bend and the corner's fillet need about 430.
  const auto in = lane_seq(300);
  const auto out = tn_lane_pts(in, 40, sp, s.pack);
  REQUIRE(out.size() == 7);
  CHECK(pts_bits({out.front()}, {in.front()}));
  CHECK(pts_bits({out.back()}, {in.back()}));
  CHECK(out[3].y == Catch::Approx(-40).margin(1e-9));  // A's end still moved
  CHECK(pts_bits({out[4]}, {in[3]}));  // B's corner did not
  CHECK(pts_bits({out[5]}, {in[4]}));
}

// N-1 (docs/orders/n1-slots-order.md): a layer of the tray's section, rise_mm above the lane.
TEST_CASE("tn_lane_pts: a layer lifts every corner the lane moves, and a vertical port takes the lift along its stub",
          "[lanes][n1]") {
  Session s = fresh();
  const Spec sp = hv24();
  const auto in = lane_seq(1000);
  // rise 0 is the lane as it was, to the bit.
  CHECK(pts_bits(tn_lane_pts(in, 40, sp, s.pack, 0), tn_lane_pts(in, 40, sp, s.pack)));
  CHECK(pts_bits(tn_lane_pts(in, 0, sp, s.pack, 0), in));
  // No shift: the two corners go up 30 and the stubs stay where they were. Both ports point up, so the lift is
  // along their axes and there is no S-bend.
  const std::vector<Vec3> up{{0, 0, 0}, {0, 0, 300}, {0, 0, 1030}, {2000, 0, 1030}, {2000, 0, 100}, {2000, 0, 0}};
  CHECK(pts_bits(tn_lane_pts(in, 0, sp, s.pack, 30), up));
  const std::vector<Vec3> down{{0, 0, 0}, {0, 0, 300}, {0, 0, 970}, {2000, 0, 970}, {2000, 0, 100}, {2000, 0, 0}};
  CHECK(pts_bits(tn_lane_pts(in, 0, sp, s.pack, -30), down));
  // With a shift the S-bends are the lane's own (the lift adds nothing across the axes) and the corners are the
  // lane's, 30 higher.
  const auto flat = tn_lane_pts(in, 40, sp, s.pack);
  const auto out = tn_lane_pts(in, 40, sp, s.pack, 30);
  REQUIRE(flat.size() == 8);
  REQUIRE(out.size() == 8);
  for (size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{5}, size_t{6}, size_t{7}}) {
    INFO("point " << i);
    CHECK(pts_bits({out[i]}, {flat[i]}));
  }
  for (size_t i : {size_t{3}, size_t{4}}) {
    INFO("corner " << i);
    CHECK(out[i].x == Catch::Approx(flat[i].x).margin(1e-9));
    CHECK(out[i].y == Catch::Approx(flat[i].y).margin(1e-9));
    CHECK(out[i].z == Catch::Approx(flat[i].z + 30).margin(1e-9));
  }
}

TEST_CASE("tn_lane_pts: at a port whose axis is level, a layer's lift is entered by the S-bend", "[lanes][n1]") {
  Session s = fresh();
  const Spec sp = hv24();
  // Out of port A along +y, along +x, back along -y into port B (whose axis points +y, at the path).
  const std::vector<Vec3> in{{0, 0, 0}, {0, 300, 0}, {0, 1500, 0}, {3000, 1500, 0}, {3000, 300, 0}, {3000, 0, 0}};
  const auto out = tn_lane_pts(in, 0, sp, s.pack, 30);
  // port, two knees, two lifted corners, two knees, port.
  REQUIRE(out.size() == 8);
  CHECK(pts_bits({out.front()}, {in.front()}));
  CHECK(pts_bits({out.back()}, {in.back()}));
  // The first knee is on the axis, 2 OD out at least; the second is the whole lift up, still in the plane x = 0.
  CHECK(out[1].x == 0);
  CHECK(out[1].z == 0);
  CHECK(out[1].y >= 2 * sp.od_mm);
  CHECK(out[2].x == Catch::Approx(0).margin(1e-9));
  CHECK(out[2].z == Catch::Approx(30).margin(1e-6));
  CHECK(out[2].y > out[1].y);
  CHECK(pts_bits({out[3]}, {Vec3{0, 1500, 30}}));
  CHECK(pts_bits({out[4]}, {Vec3{3000, 1500, 30}}));
  CHECK(out[5].z == Catch::Approx(30).margin(1e-6));
  CHECK(out[6].z == 0);
  CHECK(out[6].x == 3000);
}

TEST_CASE("build_occupancy with capsule_runs blocks the segment's clearance and not its bounding box", "[lanes]") {
  Session s = fresh();
  const Spec sp = hv24();
  REQUIRE(s.add_spec(sp).ok);
  Run r;
  r.id = "r0";
  r.spec_id = sp.id;
  r.sys = SystemKind::hv;
  r.status = RunStatus::verified;
  s.doc.runs[r.id] = r;
  Segment g;
  g.id = "g0";
  g.run_id = r.id;
  g.i = 0;
  g.a = {0, 0, 0};
  g.b = {2000, 2000, 0};
  s.doc.segments[g.id] = g;
  const Vec3 lo{-300, -300, -300}, hi{2300, 2300, 300};
  const Occupancy box = build_occupancy(s.doc, s.pack, sp, SystemKind::hv, lo, hi);
  const Occupancy cap = build_occupancy(s.doc, s.pack, sp, SystemKind::hv, lo, hi, {}, false, true);
  auto blocked = [](const Occupancy& o, Vec3 p) {
    int x, y, z;
    REQUIRE(o.world_to_cell(p, &x, &y, &z));
    return o.is_blocked(x, y, z);
  };
  // On the diagonal both block. In the box's far corner, 1100 mm from the chord, only the box does.
  CHECK(blocked(box, {1000, 1000, 0}));
  CHECK(blocked(cap, {1000, 1000, 0}));
  CHECK(blocked(box, {1800, 200, 0}));
  CHECK_FALSE(blocked(cap, {1800, 200, 0}));
  // The capsule is never smaller than the cable's own clearance: 14 mm off the chord still blocks.
  CHECK(blocked(cap, {1000, 1020, 0}));
}

namespace {

// One tray's two pairs of ports (500..2500 and 800..2200, 450 under the tray), the second pair laid in a lane.
struct TwoCables {
  Session s = fresh();
  TwoCables() {
    one_tray(&s, 450);
    for (int k = 0; k < 2; ++k) {
      Port p;
      p.id = k == 0 ? "pC" : "pD";
      p.p_local = {k == 0 ? 800.0 : 2200.0, 0, 750};
      p.axis_local = {0, 0, 1};
      p.sys = SystemKind::hv;
      p.spec_id = "s_hv_cable_24";
      REQUIRE(s.define_port(p).ok);
    }
  }
  // The tray-net sequence between two ports, shifted by shift_mm and lifted by rise_mm (N-1), solved against the
  // document as it is now.
  SolveResult solve(const std::string& a, const std::string& b, double shift_mm, bool capsule, double rise_mm = 0) {
    const Spec& sp = s.doc.specs.at("s_hv_cable_24");
    const Port &A = s.doc.ports.at(a), &B = s.doc.ports.at(b);
    const TnGraph g = tn_with_ports(tn_island_graph(s.doc, s.pack, sp), s.pack, sp, port_world_p(s.doc, A),
                                    port_world_axis(s.doc, A), port_world_p(s.doc, B), port_world_axis(s.doc, B));
    const auto list = tn_kshortest(g, s.pack, sp, 1, 200000, nullptr, true);
    REQUIRE(list.size() == 1);
    const auto pts = tn_lane_pts(list[0].pts, shift_mm, sp, s.pack, rise_mm);
    const Occupancy occ = via_occupancy(s.doc, s.pack, A, B, sp, capsule);
    return solve_via_waypoints(occ, s.doc, s.pack, sp, pts);
  }
  // A solve handed to the verifier.
  CmdOut take(const std::string& a, const std::string& b, const SolveResult& sr) {
    return s.ingest_solve(a, b, "s_hv_cable_24", 1, sr, {}, {});
  }
  CmdOut lay(const std::string& a, const std::string& b, double shift_mm, bool capsule) {
    return take(a, b, solve(a, b, shift_mm, capsule));
  }
};

}  // namespace

TEST_CASE("two cables share one tray only in different lanes and the verifier signs both", "[lanes]") {
  if (!require_occt("via")) return;
  TwoCables t;
  const CmdOut first = t.lay("pA", "pB", 0, true);
  INFO("first: " << first.code << " " << first.error);
  REQUIRE(first.ok);
  // The same centreline again: the first cable's capsule is in the way.
  const CmdOut same = t.lay("pC", "pD", 0, true);
  INFO("same lane: " << same.code << " " << same.error);
  CHECK_FALSE(same.ok);
  CHECK(t.s.doc.runs.size() == 1);
  for (double shift : {40.0, -40.0}) {
    TwoCables u;
    REQUIRE(u.lay("pA", "pB", 0, true).ok);
    const CmdOut lane = u.lay("pC", "pD", shift, true);
    INFO("lane " << shift << ": " << lane.code << " " << lane.error);
    REQUIRE(lane.ok);
    REQUIRE(u.s.doc.runs.size() == 2);
    for (const auto& kv : u.s.doc.runs) {
      CHECK(kv.second.status == RunStatus::verified);
      CHECK(verify_run(u.s.doc, u.s.pack, kv.second).ok);
    }
  }
}

TEST_CASE("N-1 two cables share one lane in two layers: the inner pair goes under the outer one, not over it",
          "[lanes][n1]") {
  if (!require_occt("via")) return;
  // The inner pair (800..2200) is solved before the outer one (500..2500) is laid, alone, the way CandidatePool
  // solves every candidate. Only the verifier sees the two together. 30 mm between centrelines of two 24 mm
  // cables is 6 mm of air, and hv to hv needs none. Over the outer cable, the inner one's risers cross it.
  struct Row {
    double rise;
    bool ok;
  };
  for (const Row& row : {Row{-30, true}, Row{0, false}, Row{30, false}}) {
    TwoCables t;
    const SolveResult inner = t.solve("pC", "pD", 0, true, row.rise);
    INFO("rise " << row.rise << ": " << inner.code << " " << inner.detail);
    REQUIRE(inner.ok);
    double top = -1e300;
    for (const Segment& g : inner.segs) top = std::max(top, std::max(g.a.z, g.b.z));
    CHECK(top == Catch::Approx(1200 + row.rise).margin(1e-6));  // the tray's centreline is at z 1200
    REQUIRE(t.lay("pA", "pB", 0, true).ok);
    const CmdOut o = t.take("pC", "pD", inner);
    INFO("verifier: " << o.code << " " << o.error);
    CHECK(o.ok == row.ok);
    if (!row.ok) {
      CHECK(o.code == "C-CLASH");
      CHECK(t.s.doc.runs.size() == 1);
      continue;
    }
    REQUIRE(t.s.doc.runs.size() == 2);
    for (const auto& kv : t.s.doc.runs) {
      CHECK(kv.second.status == RunStatus::verified);
      CHECK(verify_run(t.s.doc, t.s.pack, kv.second).ok);
    }
  }
}

namespace {

// er1's G1, G2, F1 in file order, one RecommendRun after the other with the fallback on.
struct Er1Three {
  Session s = fresh();
  Json side;
  explicit Er1Three(const char* dirname) {
    const auto dir = fresh_dir(dirname);
    REQUIRE(s.apply("BuildScene", scene_payload(er1_scene(), dir / "er1.obrussa")).ok);
    side = read_json(dir / "er1.obrussa.pairs.json");
  }
  CmdOut rec(int idx, int lanes) {
    const Json& pr = side.at("pairs").a[static_cast<size_t>(idx)];
    s.tn_fallback = true;
    s.tn_lanes = lanes;
    return s.recommend_run(pr.at("a").as_str(), pr.at("b").as_str(), pr.at("spec_id").as_str(),
                           static_cast<uint64_t>(pr.at("seed").as_num(0)));
  }
};

}  // namespace

TEST_CASE("RecommendRun with tn_fallback and tn_lanes stamps the lane it took", "[scene][lanes]") {
  if (!require_occt("BuildScene")) return;
  Er1Three t("obrussa_scene_lanes");
  // G1 and G2 lay their own centrelines. F1 shares a tray with them and takes slot -2.
  for (int i : {0, 1}) {
    const CmdOut g = t.rec(i, 5);
    INFO("pair " << i << ": " << g.code << " " << g.error);
    REQUIRE(g.ok);
    CHECK(g.extra.at("tn_fallback").as_str() == "took");
    CHECK(g.extra.at("tn_fallback_lane").as_num(99) == 0);
  }
  const CmdOut f1 = t.rec(2, 5);
  INFO("F1: " << f1.code << " " << f1.error);
  REQUIRE(f1.ok);
  CHECK(f1.extra.at("tn_fallback").as_str() == "took");
  CHECK(f1.extra.at("tn_fallback_lane").as_num(99) == -2);
  REQUIRE(t.s.doc.runs.size() == 3);
  for (const auto& kv : t.s.doc.runs) CHECK(verify_run(t.s.doc, t.s.pack, kv.second).ok);
}

TEST_CASE("RecommendRun with tn_lanes 0 is the ER-2 fallback with no lane and F1 misses", "[scene][lanes]") {
  if (!require_occt("BuildScene")) return;
  Er1Three t("obrussa_scene_lanes_off");
  for (int i : {0, 1}) {
    const CmdOut g = t.rec(i, 0);
    INFO("pair " << i << ": " << g.code << " " << g.error);
    REQUIRE(g.ok);
    CHECK(g.extra.at("tn_fallback").as_str() == "took");
    CHECK_FALSE(g.extra.has("tn_fallback_lane"));
  }
  // Without lanes F1 has no centreline of its own left: the sequences fit-fail against G1 and G2.
  const CmdOut f1 = t.rec(2, 0);
  INFO("F1: " << f1.code << " " << f1.error);
  CHECK_FALSE(f1.ok);
  CHECK(f1.extra.at("tn_fallback").as_str() == "none:fail:FIT");
  CHECK_FALSE(f1.extra.has("tn_fallback_lane"));
  CHECK(t.s.doc.runs.size() == 2);
}

// ---- K-1 (docs/orders/k1-pool-order.md): the verifier's pair and fill seams ------------------------------

namespace {

// The entries of a verdict that name one other run: C-CLASH and C-SEG (detail = the other run), or C-SEP's
// (detail = the other run, or "shared tray …").
std::vector<Check> entries_for(const VerifyResult& v, const std::string& other, bool sep) {
  std::vector<Check> out;
  for (const Check& c : v.checks) {
    if (sep) {
      if (c.id == "C-SEP" && (c.detail == other || c.detail.rfind("shared tray", 0) == 0)) out.push_back(c);
    } else if ((c.id == "C-CLASH" || c.id == "C-SEG") && c.detail == other) {
      out.push_back(c);
    }
  }
  return out;
}

void same_entries(const std::vector<Check>& a, const std::vector<Check>& b) {
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    INFO("entry " << i << " " << a[i].id);
    CHECK(a[i].id == b[i].id);
    CHECK(a[i].pass == b[i].pass);
    CHECK(a[i].meas == b[i].meas);
    CHECK(a[i].limit == b[i].limit);
    CHECK(a[i].detail == b[i].detail);
  }
}

// TwoCables with both runs laid: lane 0 and lane 40, both verified.
struct LaidTwo {
  TwoCables t;
  std::string r1, r2;
  LaidTwo() {
    const CmdOut a = t.lay("pA", "pB", 0, true);
    REQUIRE(a.ok);
    const CmdOut b = t.lay("pC", "pD", 40, true);
    REQUIRE(b.ok);
    r1 = a.id;
    r2 = b.id;
  }
  const Document& doc() const { return t.s.doc; }
};

}  // namespace

TEST_CASE("verify_run_pair holds the entries verify_run holds for that other run", "[k1][pair]") {
  if (!require_occt("via")) return;
  LaidTwo l;
  for (int dir = 0; dir < 2; ++dir) {
    const Run& run = l.doc().runs.at(dir == 0 ? l.r2 : l.r1);
    const Run& other = l.doc().runs.at(dir == 0 ? l.r1 : l.r2);
    INFO("checked " << run.id << " against " << other.id);
    const VerifyResult full = verify_run(l.doc(), l.t.s.pack, run);
    const VerifyResult pair = verify_run_pair(l.doc(), l.t.s.pack, run, other);
    CHECK(pair.ok);
    const auto a = entries_for(full, other.id, false);
    REQUIRE_FALSE(a.empty());
    same_entries(a, entries_for(pair, other.id, false));
    // Nothing but the cross-run checks: no C-FILL, C-CLIP or joint rule is in a pair verdict.
    for (const Check& c : pair.checks) CHECK((c.id == "C-CLASH" || c.id == "C-SEG"));
  }
}

TEST_CASE("verify_run_pair fails a clone of a run as verify_run does", "[k1][pair]") {
  if (!require_occt("via")) return;
  LaidTwo l;
  Document& d = l.t.s.doc;
  const Run first = d.runs.at(l.r1);
  Run clone = first;
  clone.id = "k1_clone";
  d.runs[clone.id] = clone;
  for (const Segment& s : run_segments(d, first.id)) {
    Segment c = s;
    c.id = s.id + "_clone";
    c.run_id = clone.id;
    d.segments[c.id] = c;
  }
  d.brep[clone.id] = d.brep.at(first.id);
  const VerifyResult full = verify_run(d, l.t.s.pack, d.runs.at(clone.id));
  const VerifyResult pair = verify_run_pair(d, l.t.s.pack, d.runs.at(clone.id), first);
  CHECK_FALSE(pair.ok);
  REQUIRE_FALSE(full.ok);
  const auto a = entries_for(full, first.id, false);
  const auto b = entries_for(pair, first.id, false);
  bool failed = false;
  for (const Check& c : b) failed = failed || (!c.pass && c.id == "C-CLASH");
  CHECK(failed);
  same_entries(a, b);
}

TEST_CASE("verify_run_pair reads C-SEP for a shared group as verify_run does", "[k1][pair]") {
  if (!require_occt("via")) return;
  LaidTwo l;
  Document& d = l.t.s.doc;
  d.runs.at(l.r1).redundancy_group = "gx";
  d.runs.at(l.r2).redundancy_group = "gx";
  const Run& run = d.runs.at(l.r2);
  const Run& other = d.runs.at(l.r1);
  const VerifyResult full = verify_run(d, l.t.s.pack, run);
  const VerifyResult pair = verify_run_pair(d, l.t.s.pack, run, other);
  CHECK_FALSE(pair.ok);
  const auto a = entries_for(full, other.id, true);
  REQUIRE_FALSE(a.empty());
  same_entries(a, entries_for(pair, other.id, true));
  // No group, no C-SEP.
  d.runs.at(l.r1).redundancy_group.clear();
  CHECK(entries_for(verify_run_pair(d, l.t.s.pack, d.runs.at(l.r2), d.runs.at(l.r1)), l.r1, true).empty());
}

TEST_CASE("fill_entries and fill_members give C-FILL its sum", "[k1][fill]") {
  if (!require_occt("via")) return;
  LaidTwo l;
  Session& s = l.t.s;
  const Spec& sp = s.doc.specs.at("s_hv_cable_24");
  const double ds = clip_sample_step_mm(s.pack, sp);
  const auto segs1 = run_segments(s.doc, l.r1);
  const auto segs2 = run_segments(s.doc, l.r2);
  const auto own = fill_entries(s.doc, ds, segs2);
  REQUIRE(own.size() == 1);
  CHECK_FALSE(own[0].closed);
  CHECK(own[0].tray_area > 0);
  const auto mem1 = fill_members(s.doc, ds, segs1);
  REQUIRE(std::find(mem1.begin(), mem1.end(), own[0].corridor) != mem1.end());
  // The sum verify_run reads is the surrogate's: own area + the area of each run whose members hold the tray.
  const double ratio = 2.0 * cable_area(sp) / own[0].tray_area;
  const VerifyResult v = verify_run(s.doc, s.pack, s.doc.runs.at(l.r2));
  const Check* fill = nullptr;
  for (const Check& c : v.checks)
    if (c.id == "C-FILL" && c.detail == own[0].corridor) fill = &c;
  REQUIRE(fill != nullptr);
  CHECK(fill->meas == Catch::Approx(ratio).epsilon(1e-12));
  CHECK(fill->limit == fill_limit(s.pack, sp));
  CHECK(fill->pass == (ratio <= fill_limit(s.pack, sp) + s.pack.eps_mm));
  // A limit between one cable's ratio and two cables': the pair fails, either direction, as predicted.
  s.pack.tray_fill_max = 1.5 * cable_area(sp) / own[0].tray_area - s.pack.eps_mm;
  for (const std::string& id : {l.r1, l.r2}) {
    const VerifyResult w = verify_run(s.doc, s.pack, s.doc.runs.at(id));
    bool fill_ok = true;
    for (const Check& c : w.checks)
      if (c.id == "C-FILL" && c.detail == own[0].corridor) fill_ok = c.pass;
    CHECK_FALSE(fill_ok);
  }
  // Its limit: spec.fill_max when below 1, else the pack's.
  Spec tight = sp;
  tight.fill_max = 0.2;
  CHECK(fill_limit(s.pack, tight) == 0.2);
  tight.fill_max = 1.0;
  CHECK(fill_limit(s.pack, tight) == s.pack.tray_fill_max);
}

TEST_CASE("verify_run_pair reads waste over potable inside the plan-view reach", "[k1][pair]") {
  Session s = fresh();
  Spec w;
  w.id = "s_waste";
  w.od_mm = 50;
  w.r_min_mm = 100;
  w.sys = SystemKind::water_waste;
  w.solver = SolverKind::pipe;
  Spec p = w;
  p.id = "s_potable";
  p.sys = SystemKind::water_potable;
  REQUIRE(s.add_spec(w).ok);
  REQUIRE(s.add_spec(p).ok);
  auto lay = [&](const Spec& sp, const std::string& id, double y, double z) {
    Run r;
    r.id = id;
    r.spec_id = sp.id;
    r.sys = sp.sys;
    r.status = RunStatus::verified;
    s.doc.runs[id] = r;
    Segment g;
    g.id = id + "_0";
    g.run_id = id;
    g.i = 0;
    g.a = {0, y, z};
    g.b = {1000, y, z};
    s.doc.segments[g.id] = g;
  };
  lay(w, "rw", 0, 1000);
  lay(p, "rp", 0, 500);  // waste 500 mm above potable; y is set per row below
  const Run& rw = s.doc.runs.at("rw");
  const Run& rp = s.doc.runs.at("rp");
  auto put_potable_at = [&](double y) { s.doc.segments["rp_0"].a.y = s.doc.segments["rp_0"].b.y = y; };
  // V-S: the reach is the pack's waste-potable clearance, and the plan-view gap is y - 50 (both od 50).
  // The 3D gap is over 450 mm in every row, so only the z rule can fail.
  struct Row {
    double y;
    bool fails;
  };
  const Row rows[] = {{60, true}, {3000, false}};
  for (const Row& r : rows) {
    put_potable_at(r.y);
    for (int dir = 0; dir < 2; ++dir) {
      const Run& a = dir == 0 ? rw : rp;
      const Run& b = dir == 0 ? rp : rw;
      const VerifyResult v = verify_run_pair(s.doc, s.pack, a, b);
      INFO("y " << r.y << " checked " << a.id << " against " << b.id);
      CHECK(v.ok == !r.fails);
      const Check* seg = nullptr;
      for (const Check& c : v.checks)
        if (c.id == "C-SEG" && !c.pass) seg = &c;
      CHECK((seg != nullptr) == r.fails);
      if (seg) CHECK(seg->meas >= seg->limit);
      same_entries(entries_for(verify_run(s.doc, s.pack, a), b.id, false), entries_for(v, b.id, false));
    }
  }
  // Waste below potable, inside the reach: the rule is met and so is the clearance.
  put_potable_at(60);
  s.doc.segments["rw_0"].a.z = s.doc.segments["rw_0"].b.z = 100;
  CHECK(verify_run_pair(s.doc, s.pack, rw, rp).ok);
  CHECK(verify_run_pair(s.doc, s.pack, rp, rw).ok);
}

// ---- K-1: the pool, the pair table, the assignment check --------------------------------------------------

namespace {

// er1 built once, and two pools of its first three port pairs (G1, G2, F1; k 2, one lane each side): pool.a under
// the pack's fill limit, pool.b under fill_max -0.03 (C-FILL's edge is limit + eps = 0.02).
struct K1Fx {
  std::filesystem::path dir, scene, pool, pool_b;
  std::string why;  // empty when everything was built
};

Json k1_pool_payload(const K1Fx& f, const std::filesystem::path& out, bool stress) {
  Json p = Json::obj();
  p.o["path"] = Json::str(f.scene.string());
  p.o["out"] = Json::str(out.string());
  p.o["k"] = Json::number(2);
  p.o["lanes"] = Json::number(1);
  Json only = Json::arr();
  for (int i : {0, 1, 2}) only.a.push_back(Json::number(i));
  p.o["pairs"] = only;
  if (stress) p.o["fill_max"] = Json::number(-0.03);
  return p;
}

const K1Fx& k1_fx() {
  static const K1Fx fx = [] {
    K1Fx f;
    f.dir = fresh_dir("obrussa_k1");
    f.scene = f.dir / "er1.obrussa";
    f.pool = f.dir / "pool.a.json";
    f.pool_b = f.dir / "pool.b.json";
    Session s = fresh();
    const CmdOut b = s.apply("BuildScene", scene_payload(er1_scene(), f.scene));
    if (!b.ok) {
      f.why = "BuildScene " + b.code + " " + b.error;
      return f;
    }
    for (int arm = 0; arm < 2; ++arm) {
      Session t = fresh();
      const CmdOut o = t.apply("CandidatePool", k1_pool_payload(f, arm == 0 ? f.pool : f.pool_b, arm == 1));
      if (!o.ok) {
        f.why = "CandidatePool " + o.code + " " + o.error;
        return f;
      }
    }
    return f;
  }();
  return fx;
}

// PairwiseCandidates over a pool into a new file of the fixture's dir; the file's JSON.
Json k1_pairs(const K1Fx& f, const std::filesystem::path& pool, const char* name, Json extra) {
  const auto out = f.dir / name;
  std::error_code ec;
  std::filesystem::remove(out, ec);
  Session s = fresh();
  extra.o["path"] = Json::str(f.scene.string());
  extra.o["pool"] = Json::str(pool.string());
  extra.o["out"] = Json::str(out.string());
  const CmdOut o = s.apply("PairwiseCandidates", extra);
  INFO("PairwiseCandidates " << o.code << " " << o.error);
  REQUIRE(o.ok);
  return read_json(out);
}

// (new, other) -> row, of a pair table.
std::map<std::pair<int, int>, Json> k1_rows(const Json& table) {
  std::map<std::pair<int, int>, Json> m;
  for (const Json& r : table.at("rows").a)
    m[{static_cast<int>(r.a[0].as_num(-1)), static_cast<int>(r.a[1].as_num(-1))}] = r;
  return m;
}

Json k1_assign_payload(const K1Fx& f, const std::filesystem::path& pool, const std::filesystem::path& out,
                       const std::vector<std::vector<int>>& assigns) {
  Json all = Json::arr();
  for (auto& as : assigns) {
    Json one = Json::arr();
    for (int c : as) {
      Json it = Json::obj();
      it.o["c"] = Json::number(c);
      one.a.push_back(std::move(it));
    }
    all.a.push_back(std::move(one));
  }
  Json p = Json::obj();
  p.o["path"] = Json::str(f.scene.string());
  p.o["pool"] = Json::str(pool.string());
  p.o["out"] = Json::str(out.string());
  p.o["assigns"] = std::move(all);
  return p;
}

// A candidate as IngestCandidate takes it.
Json k1_ingest_payload(const Json& pool, const Json& cand) {
  const Json& pr = pool.at("pairs").a[static_cast<size_t>(cand.at("pair").as_num(0))];
  Json p = Json::obj();
  p.o["a"] = pr.at("a");
  p.o["b"] = pr.at("b");
  p.o["spec"] = pr.at("spec");
  p.o["seed"] = pr.at("seed");
  p.o["segs"] = cand.at("segs");
  return p;
}

Session k1_session(const K1Fx& f) {
  Session s = fresh();
  std::string err;
  REQUIRE(load_obrussa(&s, f.scene.string(), &err));
  return s;
}

}  // namespace

TEST_CASE("CandidatePool writes candidates that verify alone and refuses to overwrite", "[k1][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  INFO(f.why);
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  CHECK(pool.at("format").as_str() == "obrussa-pool");
  CHECK(pool.at("tray_fill_max").as_num(-1) == fresh().pack.tray_fill_max);
  REQUIRE(pool.at("pairs").a.size() == 25);
  std::set<int> solved;
  for (const Json& p : pool.at("pairs").a) {
    const int i = static_cast<int>(p.at("pair").as_num(-1));
    if (i <= 2) {
      CHECK_FALSE(p.has("early"));
      CHECK(p.at("n_ok").as_num(0) >= 1);
      solved.insert(i);
    } else {
      CHECK(p.at("early").as_str() == "skipped");
    }
  }
  CHECK(solved.size() == 3);
  const auto& cands = pool.at("cands").a;
  REQUIRE(cands.size() >= 3);
  CHECK(pool.at("cost").at("n_ok").as_num(-1) == static_cast<double>(cands.size()));
  std::set<std::string> keys;
  for (size_t i = 0; i < cands.size(); ++i) {
    const Json& c = cands[i];
    INFO("candidate " << i);
    CHECK(c.at("id").as_num(-1) == static_cast<double>(i));
    CHECK(solved.count(static_cast<int>(c.at("pair").as_num(-1))) == 1);
    CHECK_FALSE(c.at("segs").a.empty());
    CHECK_FALSE(c.at("fill").at("own").a.empty());
    for (const Json& en : c.at("fill").at("own").a) {
      CHECK_FALSE(en.at("closed").as_bool(true));
      CHECK(en.at("A").as_num(0) > 0);
    }
    for (const auto& kv : pool.at("specs").o) CHECK(c.at("fill").at("mem").has(kv.second.at("ds").as_str()));
    keys.insert(dump_json(c.at("segs")));
  }
  CHECK(keys.size() == cands.size());  // no two candidates are the same run
  // The pool's file is not overwritten.
  Session s = fresh();
  const CmdOut again = s.apply("CandidatePool", k1_pool_payload(f, f.pool, false));
  CHECK_FALSE(again.ok);
  CHECK(again.code == "EXISTS");
  CHECK(s.doc.runs.empty());
  // Every candidate stands alone: one per port pair through IngestCandidate is verified and leaves one run.
  std::set<int> tried;
  for (const Json& c : cands) {
    if (!tried.insert(static_cast<int>(c.at("pair").as_num(0))).second) continue;
    Session t = k1_session(f);
    const CmdOut o = t.apply("IngestCandidate", k1_ingest_payload(pool, c));
    INFO("pair " << c.at("pair").as_num(-1) << ": " << o.code << " " << o.error);
    REQUIRE(o.ok);
    REQUIRE(t.doc.runs.size() == 1);
    const Run& run = t.doc.runs.begin()->second;
    CHECK(run.status == RunStatus::verified);
    CHECK(verify_run(t.doc, t.pack, run).ok);
    // The segments went in as the pool holds them, to the bit.
    const auto got = run_segments(t.doc, run.id);
    REQUIRE(got.size() == c.at("segs").a.size());
    for (size_t i = 0; i < got.size(); ++i) {
      const Json& sj = c.at("segs").a[i];
      CHECK(pts_bits({got[i].a, got[i].b}, {{sj.at("a").a[0].as_num(), sj.at("a").a[1].as_num(), sj.at("a").a[2].as_num()},
                                            {sj.at("b").a[0].as_num(), sj.at("b").a[1].as_num(), sj.at("b").a[2].as_num()}}));
    }
  }
}

TEST_CASE("IngestCandidate is the verifier's ingest: a repeat clashes and no segments is NO_PATH", "[k1][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  const Json& c = pool.at("cands").a[0];
  Session s = k1_session(f);
  const CmdOut first = s.apply("IngestCandidate", k1_ingest_payload(pool, c));
  REQUIRE(first.ok);
  const CmdOut twice = s.apply("IngestCandidate", k1_ingest_payload(pool, c));
  CHECK_FALSE(twice.ok);
  CHECK(twice.code == "C-CLASH");
  CHECK(s.doc.runs.size() == 1);
  Json none = k1_ingest_payload(pool, c);
  none.o["segs"] = Json::arr();
  const CmdOut empty = s.apply("IngestCandidate", none);
  CHECK_FALSE(empty.ok);
  CHECK(empty.code == "NO_PATH");
  CHECK(s.doc.runs.size() == 1);
}

TEST_CASE("PairwiseCandidates: the tiers give the verdicts of verify_run_pair on every ordered pair", "[k1][pairs]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  const int n_cand = static_cast<int>(pool.at("cands").a.size());
  Json all = Json::obj();
  all.o["all"] = Json::boolean(true);
  Json ex = all;
  ex.o["exact"] = Json::boolean(true);
  const Json tiered = k1_pairs(f, f.pool, "pairs.tiered.json", all);
  const Json exact = k1_pairs(f, f.pool, "pairs.exact.json", ex);
  const auto ta = k1_rows(tiered);
  const auto tb = k1_rows(exact);
  REQUIRE(ta.size() == tb.size());
  int expect = 0;
  for (int n = 0; n < n_cand; ++n)
    for (int q = 0; q < n_cand; ++q)
      if (pool.at("cands").a[static_cast<size_t>(n)].at("pair").as_num(0) !=
          pool.at("cands").a[static_cast<size_t>(q)].at("pair").as_num(0))
        ++expect;
  CHECK(static_cast<int>(ta.size()) == expect);
  int ok = 0, fail = 0, cheap = 0, disagree = 0;
  for (const auto& kv : tb) {
    const Json& a = ta.at(kv.first);
    const Json& b = kv.second;
    CHECK(b.a[3].as_num(-1) == 4);  // exact: no tier
    CHECK(b.a[2].as_num(-1) == (b.a[4].as_str().empty() ? 1 : 0));
    ok += b.a[2].as_num(0) == 1;
    fail += b.a[2].as_num(1) == 0;
    cheap += a.a[3].as_num(4) < 4;
    if (a.a[2].as_num(-1) != b.a[2].as_num(-2)) ++disagree;
    if (a.a[3].as_num(4) == 3) CHECK(a.a[4].as_str() == "C-CLASH");
  }
  CHECK(disagree == 0);
  // The test bites only when both verdicts occur and the tiers decided some pairs.
  CHECK(ok > 0);
  CHECK(fail > 0);
  CHECK(cheap > 0);
  int n_sum = 0;
  for (int t = 0; t < 5; ++t) n_sum += static_cast<int>(tiered.at("n_t" + std::to_string(t)).as_num(0));
  CHECK(n_sum == static_cast<int>(ta.size()));
  CHECK(exact.at("n_t4").as_num(0) == static_cast<double>(tb.size()));
  // One listed pair is one row, and the file is not overwritten.
  Json one = Json::obj();
  Json pr = Json::arr();
  Json e = Json::arr();
  e.a.push_back(Json::number(0));
  e.a.push_back(Json::number(n_cand - 1));
  pr.a.push_back(std::move(e));
  one.o["pairs"] = std::move(pr);
  const Json single = k1_pairs(f, f.pool, "pairs.one.json", one);
  REQUIRE(single.at("rows").a.size() == 1);
  CHECK(single.at("rows").a[0].a[2].as_num(-1) == ta.at({0, n_cand - 1}).a[2].as_num(-2));
  Session s = fresh();
  Json again = all;
  again.o["path"] = Json::str(f.scene.string());
  again.o["pool"] = Json::str(f.pool.string());
  again.o["out"] = Json::str((f.dir / "pairs.one.json").string());
  const CmdOut o = s.apply("PairwiseCandidates", again);
  CHECK_FALSE(o.ok);
  CHECK(o.code == "EXISTS");
  Json bad = one;
  bad.o["pairs"].a[0].a[1] = Json::number(n_cand);
  bad.o["path"] = Json::str(f.scene.string());
  bad.o["pool"] = Json::str(f.pool.string());
  bad.o["out"] = Json::str((f.dir / "pairs.bad.json").string());
  const CmdOut o2 = s.apply("PairwiseCandidates", bad);
  CHECK_FALSE(o2.ok);
  CHECK(o2.code == "BAD_ARG");
}

TEST_CASE("PairwiseCandidates sends a shared redundancy group to the verifier, and C-SEP can fail", "[k1][pairs]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  const int n_cand = static_cast<int>(pool.at("cands").a.size());
  Json plain = Json::obj();
  plain.o["all"] = Json::boolean(true);
  Json grouped = plain;
  Json groups = Json::obj();
  for (int i = 0; i < n_cand; ++i) groups.o[std::to_string(i)] = Json::str("gx");
  grouped.o["groups"] = std::move(groups);
  const auto a = k1_rows(k1_pairs(f, f.pool, "pairs.plain.json", plain));
  const auto b = k1_rows(k1_pairs(f, f.pool, "pairs.grouped.json", grouped));
  REQUIRE(a.size() == b.size());
  int flipped = 0;
  for (const auto& kv : b) {
    CHECK(kv.second.a[3].as_num(-1) == 4);
    const bool was = a.at(kv.first).a[2].as_num(0) == 1;
    const bool now = kv.second.a[2].as_num(0) == 1;
    CHECK((was || !now));  // a group never turns a failing pair into a passing one
    if (was && !now) {
      ++flipped;
      CHECK(kv.second.a[4].as_str() == "C-SEP");
    }
  }
  CHECK(flipped > 0);
}

TEST_CASE("AssignCheck ingests in order, rejects a clash, rechecks, and leaves the document alone", "[k1][assign]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  Json all = Json::obj();
  all.o["all"] = Json::boolean(true);
  const auto rows = k1_rows(k1_pairs(f, f.pool, "pairs.assign.json", all));
  // A candidate q with one candidate n that fits after it and one that does not.
  int q = -1, good = -1, bad = -1;
  for (int c = 0; c < static_cast<int>(pool.at("cands").a.size()) && bad < 0; ++c) {
    good = bad = -1;
    for (const auto& kv : rows) {
      if (kv.first.second != c) continue;
      if (kv.second.a[2].as_num(0) == 1 && good < 0) good = kv.first.first;
      if (kv.second.a[2].as_num(1) == 0 && bad < 0) bad = kv.first.first;
    }
    if (good >= 0 && bad >= 0) q = c;
    else bad = -1;
  }
  REQUIRE(q >= 0);
  const auto out = f.dir / "assign.one.jsonl";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  Session s = fresh();
  const CmdOut o = s.apply("AssignCheck", k1_assign_payload(f, f.pool, out, {{q, good}, {q, bad}, {q, good}}));
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  CHECK(o.extra.at("n_assign").as_num(-1) == 3);
  CHECK(s.doc.runs.empty());  // every assignment's runs are gone
  const auto r = read_rows(out);
  REQUIRE(r.size() == 3);
  // [q, good]: both in, both verified against the other.
  REQUIRE(r[0].at("items").a.size() == 2);
  CHECK(r[0].at("items").a[0].at("ok").as_bool(false));
  CHECK(r[0].at("items").a[1].at("ok").as_bool(false));
  REQUIRE(r[0].at("recheck").a.size() == 2);
  for (const Json& x : r[0].at("recheck").a) CHECK(x.at("ok").as_bool(false));
  // [q, bad]: the second is refused by the verifier and only q is rechecked.
  CHECK(r[1].at("items").a[0].at("ok").as_bool(false));
  CHECK_FALSE(r[1].at("items").a[1].at("ok").as_bool(true));
  CHECK(r[1].at("items").a[1].at("code").as_str() == rows.at({bad, q}).a[4].as_str());
  REQUIRE(r[1].at("recheck").a.size() == 1);
  CHECK(r[1].at("recheck").a[0].at("ok").as_bool(false));
  // The third assignment is the first again: the document was put back between them.
  CHECK(dump_json(r[2].at("items")) == dump_json(r[0].at("items")));
  // What the file is not: overwritten, or indexed past the pool.
  CHECK(s.apply("AssignCheck", k1_assign_payload(f, f.pool, out, {{q}})).code == "EXISTS");
  const CmdOut oob = s.apply("AssignCheck", k1_assign_payload(f, f.pool, f.dir / "assign.oob.jsonl", {{9999}}));
  CHECK_FALSE(oob.ok);
  CHECK(oob.code == "BAD_ARG");
}

TEST_CASE("AssignCheck applies the pool's fill limit and C-FILL rejects as the pool's tables predict", "[k1][assign]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  REQUIRE(f.why.empty());
  const Json pb = read_json(f.pool_b);
  CHECK(pb.at("tray_fill_max").as_num(0) == -0.03);
  const auto& cands = pb.at("cands").a;
  Json all = Json::obj();
  all.o["all"] = Json::boolean(true);
  const auto rows = k1_rows(k1_pairs(f, f.pool_b, "pairs.b.json", all));
  const double eps = fresh().pack.eps_mm;
  // The pool's own sum: candidate x entering a tray, y the run already in.
  auto ratio = [&](int x, int y, std::string* tray) {
    const Json& cx = cands[static_cast<size_t>(x)];
    const Json& cy = cands[static_cast<size_t>(y)];
    const Json& spx = pb.at("specs").at(pb.at("pairs").a[static_cast<size_t>(cx.at("pair").as_num(0))].at("spec").as_str());
    const Json& spy = pb.at("specs").at(pb.at("pairs").a[static_cast<size_t>(cy.at("pair").as_num(0))].at("spec").as_str());
    double worst = 0;
    for (const Json& en : cx.at("fill").at("own").a) {
      double total = spx.at("area").as_num(0);
      for (const Json& id : cy.at("fill").at("mem").at(spx.at("ds").as_str()).a)
        if (id.as_str() == en.at("c").as_str()) total += spy.at("area").as_num(0);
      const double r = total / en.at("A").as_num(1);
      if (r > worst) {
        worst = r;
        if (tray) *tray = en.at("c").as_str();
      }
    }
    return worst;
  };
  // Two candidates that clear each other but whose tray sum is over the edge.
  int x = -1, y = -1;
  for (int a = 0; a < static_cast<int>(cands.size()) && x < 0; ++a)
    for (int b = 0; b < static_cast<int>(cands.size()) && x < 0; ++b) {
      if (cands[static_cast<size_t>(a)].at("pair").as_num(0) == cands[static_cast<size_t>(b)].at("pair").as_num(0)) continue;
      if (rows.at({a, b}).a[2].as_num(0) != 1 || rows.at({b, a}).a[2].as_num(0) != 1) continue;
      if (ratio(a, b, nullptr) > pb.at("tray_fill_max").as_num(0) + eps &&
          ratio(b, a, nullptr) > pb.at("tray_fill_max").as_num(0) + eps) {
        x = a;
        y = b;
      }
    }
  REQUIRE(x >= 0);
  const auto out = f.dir / "assign.fill.jsonl";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  Session s = fresh();
  const CmdOut o = s.apply("AssignCheck", k1_assign_payload(f, f.pool_b, out, {{x, y}, {y, x}}));
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  const auto r = read_rows(out);
  REQUIRE(r.size() == 2);
  for (const Json& row : r) {
    CHECK(row.at("items").a[0].at("ok").as_bool(false));
    CHECK_FALSE(row.at("items").a[1].at("ok").as_bool(true));
    CHECK(row.at("items").a[1].at("code").as_str() == "C-FILL");
  }
  // Under the pack's own limit the same two candidates (same port pair, sequence and slot) both go in.
  const Json pa = read_json(f.pool);
  auto find_in_a = [&](const Json& c) {
    for (const Json& d : pa.at("cands").a)
      if (d.at("pair").as_num(-1) == c.at("pair").as_num(-2) && d.at("seq").as_num(-1) == c.at("seq").as_num(-2) &&
          d.at("slot").as_num(-1) == c.at("slot").as_num(-2))
        return static_cast<int>(d.at("id").as_num(-1));
    return -1;
  };
  const int xa = find_in_a(cands[static_cast<size_t>(x)]);
  const int ya = find_in_a(cands[static_cast<size_t>(y)]);
  REQUIRE(xa >= 0);
  REQUIRE(ya >= 0);
  const auto out_a = f.dir / "assign.fill-a.jsonl";
  std::filesystem::remove(out_a, ec);
  const CmdOut oa = s.apply("AssignCheck", k1_assign_payload(f, f.pool, out_a, {{xa, ya}}));
  REQUIRE(oa.ok);
  const auto ra = read_rows(out_a);
  REQUIRE(ra.size() == 1);
  CHECK(ra[0].at("items").a[0].at("ok").as_bool(false));
  CHECK(ra[0].at("items").a[1].at("ok").as_bool(false));
  CHECK(s.pack.tray_fill_max == fresh().pack.tray_fill_max);  // the override did not outlive the command
}

TEST_CASE("PairwiseCandidates: the tiers and the exact tier agree as a run slides off a copy of itself", "[k1][pairs]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  REQUIRE(f.why.empty());
  Json pool = read_json(f.pool);
  // Two reference candidates of port pair 0, a straight line and a quarter arc, and copies of each labelled as a
  // run of port pair 1 (same spec) slid in y by od - 3 mm … od + clearance + 3 mm: from tubes that overlap,
  // through touching and the clearance, to apart. The pair's gap is dy - od.
  const Json& pr1 = pool.at("pairs").a[1];
  REQUIRE(pr1.at("spec").as_str() == pool.at("pairs").a[0].at("spec").as_str());
  const double od = pool.at("specs").at(pr1.at("spec").as_str()).at("od").as_num(0);
  const double need = fresh().pack.clearance(SystemKind::hv, SystemKind::hv);
  auto vec = [](double x, double y, double z) {
    Json v = Json::arr();
    for (double c : {x, y, z}) v.a.push_back(Json::number(c));
    return v;
  };
  auto cand = [&](int id, int pair, bool arc, double dy) {
    Json sg = Json::obj();
    sg.o["kind"] = Json::str(arc ? "arc" : "line");
    sg.o["a"] = vec(arc ? 500 : 0, dy, arc ? 7000 : 5000);
    sg.o["b"] = vec(arc ? 0 : 1000, dy, arc ? 7500 : 5000);
    sg.o["radius"] = Json::number(arc ? 500 : 0);
    sg.o["elbow_deg"] = Json::number(arc ? 90 : 0);
    sg.o["arc_center"] = vec(0, dy, arc ? 7000 : 0);
    Json c = Json::obj();
    c.o["id"] = Json::number(id);
    c.o["pair"] = Json::number(pair);
    Json ss = Json::arr();
    ss.a.push_back(std::move(sg));
    c.o["segs"] = std::move(ss);
    return c;
  };
  const int n0 = static_cast<int>(pool.at("cands").a.size());
  pool.o["cands"].a.push_back(cand(n0, 0, false, 0));
  pool.o["cands"].a.push_back(cand(n0 + 1, 0, true, 0));
  Json rows = Json::arr();
  std::vector<double> gaps;
  int id = n0 + 2;
  for (double dy = od - 3; dy <= od + need + 3.0001; dy += 0.125)
    for (int arc = 0; arc < 2; ++arc) {
      pool.o["cands"].a.push_back(cand(id, 1, arc == 1, dy));
      Json e = Json::arr();
      e.a.push_back(Json::number(id++));
      e.a.push_back(Json::number(n0 + arc));
      rows.a.push_back(std::move(e));
      gaps.push_back(dy - od);
    }
  const auto slid = f.dir / "pool.slid.json";
  {
    std::ofstream o(slid, std::ios::binary);
    o << dump_json(pool) << '\n';
  }
  Json want = Json::obj();
  want.o["pairs"] = rows;
  Json ex = want;
  ex.o["exact"] = Json::boolean(true);
  const auto ta = k1_rows(k1_pairs(f, slid, "pairs.slid.json", want));
  const auto tb = k1_rows(k1_pairs(f, slid, "pairs.slid-exact.json", ex));
  REQUIRE(ta.size() == gaps.size());
  REQUIRE(tb.size() == gaps.size());
  int tier_seen[5] = {0, 0, 0, 0, 0};
  int ok = 0, fail = 0, disagree = 0;
  for (size_t i = 0; i < gaps.size(); ++i) {
    const std::pair<int, int> key{static_cast<int>(rows.a[i].a[0].as_num()), static_cast<int>(rows.a[i].a[1].as_num())};
    const Json& a = ta.at(key);
    const Json& b = tb.at(key);
    INFO((key.second == n0 ? "line" : "arc") << " gap " << gaps[i] << ": tiered tier " << a.a[3].as_num(-1) << " ok "
                                             << a.a[2].as_num(-1) << ", exact ok " << b.a[2].as_num(-1) << " "
                                             << b.a[4].as_str());
    CHECK(a.a[2].as_num(-1) == b.a[2].as_num(-2));
    if (a.a[2].as_num(-1) != b.a[2].as_num(-2)) ++disagree;
    ++tier_seen[static_cast<int>(a.a[3].as_num(4))];
    (b.a[2].as_num(0) == 1 ? ok : fail)++;
  }
  CHECK(disagree == 0);
  // The sweep crosses every boundary: pairs apart (tiers 0-2), pairs deep in each other (3) and the ones between
  // that only the verifier can call (4), passing and failing.
  CHECK(ok > 0);
  CHECK(fail > 0);
  CHECK(tier_seen[0] + tier_seen[1] + tier_seen[2] > 0);
  CHECK(tier_seen[3] > 0);
  CHECK(tier_seen[4] > 0);
}

// ---- P-1c: pipes in the K-1 pool (docs/orders/p1c-pipe-pool-order.md) ---------------------------------------

namespace {

std::string pt1_scene() { return std::string(OBRUSSA_PACKS_DIR) + "/../bench/er/pt1.scene.json"; }

// The port pairs of pt1 (bench/er/pt1_gen.py): 0 PW1 and 1 PW2 potable, 2 FU1 fuel, 3 WW1 waste, all pipes, and
// 4 EC1, a cable.
Json p1c_pool_payload(const K1Fx& f, const std::filesystem::path& out, int k, std::initializer_list<int> pairs,
                      bool stress) {
  Json p = Json::obj();
  p.o["path"] = Json::str(f.scene.string());
  p.o["out"] = Json::str(out.string());
  p.o["k"] = Json::number(k);
  p.o["lanes"] = Json::number(1);
  Json only = Json::arr();
  for (int i : pairs) only.a.push_back(Json::number(i));
  p.o["pairs"] = only;
  if (stress) p.o["fill_max"] = Json::number(0.0);  // C-FILL's edge is limit + eps = 0.05
  return p;
}

// pt1 built once, and two pools of PW1, FU1, WW1 and EC1 (k 5, one lane): pool.a under the pack's fill limit, pool.b
// under fill_max 0. The racks are 60000 mm² across; PW1 is 1963 mm², FU1 1257 mm²: each alone is under 0.05 of a
// rack and the two together are over it.
const K1Fx& p1c_fx() {
  static const K1Fx fx = [] {
    K1Fx f;
    f.dir = fresh_dir("obrussa_p1c");
    f.scene = f.dir / "pt1.obrussa";
    f.pool = f.dir / "pool.a.json";
    f.pool_b = f.dir / "pool.b.json";
    Session s = fresh();
    const CmdOut b = s.apply("BuildScene", scene_payload(pt1_scene(), f.scene));
    if (!b.ok) {
      f.why = "BuildScene " + b.code + " " + b.error;
      return f;
    }
    for (int arm = 0; arm < 2; ++arm) {
      Session t = fresh();
      const CmdOut o =
          t.apply("CandidatePool", p1c_pool_payload(f, arm == 0 ? f.pool : f.pool_b, 5, {0, 2, 3, 4}, arm == 1));
      if (!o.ok) {
        f.why = "CandidatePool " + o.code + " " + o.error;
        return f;
      }
    }
    return f;
  }();
  return fx;
}

// A pool without its clocks, as text.
std::string pool_untimed(Json pool) {
  pool.o.erase("cost");
  for (Json& c : pool.o["cands"].a) {
    c.o.erase("t_solve");
    c.o.erase("t_verify");
  }
  return dump_json(pool);
}

bool seg_bits(const Segment& s, const Json& j) {
  auto v = [](const Json& a) { return Vec3{a.a[0].as_num(), a.a[1].as_num(), a.a[2].as_num()}; };
  return pts_bits({s.a, s.b}, {v(j.at("a")), v(j.at("b"))});
}

}  // namespace

TEST_CASE("CandidatePool takes a pipe's candidates from the rack network, each signed alone, and names a waste miss",
          "[p1c][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1c_fx();
  INFO(f.why);
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  REQUIRE(pool.at("pairs").a.size() == 5);
  const auto& pr = pool.at("pairs").a;
  const auto& cands = pool.at("cands").a;
  CHECK(pr[1].at("early").as_str() == "skipped");
  for (size_t i : {size_t{0}, size_t{2}}) {
    INFO("pipe pair " << i);
    CHECK(pr[i].at("kind").as_str() == "pipe");
    CHECK_FALSE(pr[i].has("early"));
    CHECK(pr[i].at("n_seq").as_num(-1) == 5);  // k routes
    CHECK(pr[i].at("n_ok").as_num(-1) == 5);   // every one verified alone
    CHECK(pr[i].at("fail").o.empty());
  }
  // A waste pipe has no route: the planner's code is the pair's whole story and nothing enters the pool.
  CHECK(pr[3].at("kind").as_str() == "pipe");
  CHECK(pr[3].at("n_seq").as_num(-1) == 0);
  CHECK(pr[3].at("n_ok").as_num(-1) == 0);
  CHECK(pr[3].at("fail").at("PN_WASTE").as_num(-1) == 1);
  CHECK(pr[3].at("fail").o.size() == 1);
  // The cable pair is what it was: no kind key, one candidate (its two lane shifts repeat it).
  CHECK_FALSE(pr[4].has("kind"));
  CHECK(pr[4].at("n_ok").as_num(-1) == 1);
  CHECK(pool.at("cost").at("n_pipe").as_num(-1) == 3);
  CHECK(pool.at("cost").has("t_plan"));
  REQUIRE(cands.size() == 11);
  CHECK(pool.at("cost").at("n_ok").as_num(-1) == static_cast<double>(cands.size()));
  // The pipe's candidates are the planner's routes, best first, to the bit.
  Session s = k1_session(f);
  std::map<int, std::vector<PnResult>> routes;
  for (int i : {0, 2}) {
    const Json& p = pr[static_cast<size_t>(i)];
    routes[i] = pn_routes(s.doc, s.pack, s.doc.ports.at(p.at("a").as_str()), s.doc.ports.at(p.at("b").as_str()),
                          s.doc.specs.at(p.at("spec").as_str()), 5);
    REQUIRE(routes[i].size() == 5);
  }
  int per_pair[5] = {0, 0, 0, 0, 0};
  int last_seq[5] = {-1, -1, -1, -1, -1};
  for (size_t i = 0; i < cands.size(); ++i) {
    const Json& c = cands[i];
    INFO("candidate " << i);
    const int pair = static_cast<int>(c.at("pair").as_num(-1));
    REQUIRE(pair >= 0);
    REQUIRE(pair <= 4);
    CHECK(pair != 1);
    CHECK(pair != 3);
    ++per_pair[pair];
    CHECK(c.at("id").as_num(-1) == static_cast<double>(i));
    if (pair != 4) {
      CHECK(c.at("seq").as_num(-1) > last_seq[pair]);  // best route first, in the planner's order
      last_seq[pair] = static_cast<int>(c.at("seq").as_num(-1));
    }
    CHECK_FALSE(c.at("fill").at("own").a.empty());
    if (pair == 4) continue;
    CHECK(c.at("slot").as_num(-1) == 0);  // the network has no lanes
    const size_t seq = static_cast<size_t>(c.at("seq").as_num(-1));
    REQUIRE(seq < 5);
    const auto& want = routes.at(pair)[seq].sr.segs;
    REQUIRE(want.size() == c.at("segs").a.size());
    for (size_t k = 0; k < want.size(); ++k) CHECK(seg_bits(want[k], c.at("segs").a[k]));
  }
  CHECK(per_pair[0] == 5);
  CHECK(per_pair[2] == 5);
  CHECK(per_pair[4] == 1);
  // The first and the last candidate of each pipe pair stand alone, as a pipe run the verifier signs.
  for (int pair : {0, 2}) {
    std::vector<const Json*> mine;
    for (const Json& c : cands)
      if (static_cast<int>(c.at("pair").as_num(-1)) == pair) mine.push_back(&c);
    REQUIRE(mine.size() == 5);
    for (const Json* c : {mine.front(), mine.back()}) {
      Session t = k1_session(f);
      const CmdOut o = t.apply("IngestCandidate", k1_ingest_payload(pool, *c));
      INFO("pair " << pair << " seq " << c->at("seq").as_num(-1) << ": " << o.code << " " << o.error);
      REQUIRE(o.ok);
      REQUIRE(t.doc.runs.size() == 1);
      const Run& run = t.doc.runs.begin()->second;
      CHECK(run.status == RunStatus::verified);
      CHECK(run.solver == SolverKind::pipe);
      CHECK(verify_run(t.doc, t.pack, run).ok);
    }
  }
  // The pool's file is not overwritten.
  Session again = fresh();
  const CmdOut o = again.apply("CandidatePool", p1c_pool_payload(f, f.pool, 5, {0, 2, 3, 4}, false));
  CHECK_FALSE(o.ok);
  CHECK(o.code == "EXISTS");
}

TEST_CASE("CandidatePool of pipes is the same twice, and a cable-only pool has the keys it always had", "[p1c][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1c_fx();
  REQUIRE(f.why.empty());
  std::string text[2];
  for (int i = 0; i < 2; ++i) {
    const auto out = f.dir / (i == 0 ? "pool.twice-a.json" : "pool.twice-b.json");
    Session s = fresh();
    const CmdOut o = s.apply("CandidatePool", p1c_pool_payload(f, out, 3, {0, 4}, false));
    INFO(o.code << " " << o.error);
    REQUIRE(o.ok);
    text[i] = pool_untimed(read_json(out));
  }
  CHECK(text[0] == text[1]);
  CHECK(text[0].find("\"kind\"") != std::string::npos);
  // No pipe pair asked for: no pipe key anywhere.
  const auto out = f.dir / "pool.cable.json";
  Session s = fresh();
  REQUIRE(s.apply("CandidatePool", p1c_pool_payload(f, out, 3, {4}, false)).ok);
  const Json cp = read_json(out);
  CHECK_FALSE(cp.at("cost").has("n_pipe"));
  CHECK_FALSE(cp.at("cost").has("t_plan"));
  for (const Json& p : cp.at("pairs").a) CHECK_FALSE(p.has("kind"));
  CHECK(cp.at("cands").a.size() == 1);
}

TEST_CASE("PairwiseCandidates on a pool of pipes: the tiers agree with the verifier, pipes clash and the cable parts them",
          "[p1c][pairs]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1c_fx();
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  const auto& cands = pool.at("cands").a;
  Json all = Json::obj();
  all.o["all"] = Json::boolean(true);
  Json ex = all;
  ex.o["exact"] = Json::boolean(true);
  const Json tiered = k1_pairs(f, f.pool, "pairs.p1c-tiered.json", all);
  const Json exact = k1_pairs(f, f.pool, "pairs.p1c-exact.json", ex);
  const auto ta = k1_rows(tiered);
  const auto tb = k1_rows(exact);
  REQUIRE(ta.size() == tb.size());
  CHECK(ta.size() == 11 * 11 - (5 * 5 + 5 * 5 + 1 * 1));  // every ordered pair of candidates of different port pairs
  auto is_cable = [&](int c) { return cands[static_cast<size_t>(c)].at("pair").as_num(-1) == 4; };
  int pipe_ok = 0, pipe_clash = 0, cable_sep = 0, cable_ok = 0, disagree = 0, cheap = 0, other = 0;
  for (const auto& kv : tb) {
    const Json& a = ta.at(kv.first);
    const Json& b = kv.second;
    CHECK(b.a[3].as_num(-1) == 4);
    if (a.a[2].as_num(-1) != b.a[2].as_num(-2)) ++disagree;
    cheap += a.a[3].as_num(4) < 4;
    if (a.a[3].as_num(4) == 3) CHECK(a.a[4].as_str() == "C-CLASH");
    const bool ok = b.a[2].as_num(0) == 1;
    const std::string check = b.a[4].as_str();
    if (is_cable(kv.first.first) || is_cable(kv.first.second)) {
      cable_ok += ok;
      cable_sep += check == "C-SEG";
      if (!ok && check != "C-SEG" && check != "C-CLASH") ++other;
    } else {
      pipe_ok += ok;
      pipe_clash += check == "C-CLASH";
      if (!ok && check != "C-CLASH") ++other;
    }
  }
  CHECK(disagree == 0);
  CHECK(other == 0);  // two pipes of one rack clash, a pipe near the cable fails C-SEG or C-CLASH, nothing else
  // The test bites only when each of these occurs.
  CHECK(pipe_ok > 0);     // two pipes on different racks pass
  CHECK(pipe_clash > 0);  // two pipes on one rack's centreline clash (the network has no lanes)
  CHECK(cable_sep > 0);   // a potable or fuel pipe within the separation of a power cable: C-SEG
  CHECK(cable_ok > 0);
  CHECK(cheap > 0);
  int n_sum = 0;
  for (int t = 0; t < 5; ++t) n_sum += static_cast<int>(tiered.at("n_t" + std::to_string(t)).as_num(0));
  CHECK(n_sum == static_cast<int>(ta.size()));
}

TEST_CASE("AssignCheck on pipes rejects a clash and a separation as the table says, and C-FILL binds between two pipes",
          "[p1c][assign]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1c_fx();
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  const auto& cands = pool.at("cands").a;
  Json all = Json::obj();
  all.o["all"] = Json::boolean(true);
  Json ex = all;
  ex.o["exact"] = Json::boolean(true);
  const auto rows = k1_rows(k1_pairs(f, f.pool, "pairs.p1c-assign.json", ex));
  auto pair_of = [&](int c) { return static_cast<int>(cands[static_cast<size_t>(c)].at("pair").as_num(-1)); };
  auto ok_row = [&](int n, int o) { return rows.at({n, o}).a[2].as_num(0) == 1; };
  // q: a pipe with a pipe that fits after it and a pipe that does not; e: the cable, with a pipe that fails C-SEG
  // after it.
  int q = -1, good = -1, bad = -1, e = -1, sep = -1;
  for (int c = 0; c < static_cast<int>(cands.size()); ++c) {
    if (pair_of(c) == 4) {
      e = c;
      continue;
    }
    if (q >= 0) continue;
    int g = -1, b = -1;
    for (int n = 0; n < static_cast<int>(cands.size()); ++n) {
      if (pair_of(n) == 4 || pair_of(n) == pair_of(c)) continue;
      if (ok_row(n, c) && ok_row(c, n) && g < 0) g = n;
      if (!ok_row(n, c) && b < 0) b = n;
    }
    if (g >= 0 && b >= 0) {
      q = c;
      good = g;
      bad = b;
    }
  }
  REQUIRE(q >= 0);
  REQUIRE(e >= 0);
  for (int n = 0; n < static_cast<int>(cands.size()) && sep < 0; ++n)
    if (pair_of(n) != 4 && rows.at({n, e}).a[4].as_str() == "C-SEG") sep = n;
  REQUIRE(sep >= 0);
  const auto out = f.dir / "assign.p1c.jsonl";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  Session s = fresh();
  const CmdOut o = s.apply("AssignCheck", k1_assign_payload(f, f.pool, out, {{q, good}, {q, bad}, {e, sep}}));
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  CHECK(s.doc.runs.empty());
  const auto r = read_rows(out);
  REQUIRE(r.size() == 3);
  // Two pipes that clear each other both go in, signed against the other.
  CHECK(r[0].at("items").a[0].at("ok").as_bool(false));
  CHECK(r[0].at("items").a[1].at("ok").as_bool(false));
  REQUIRE(r[0].at("recheck").a.size() == 2);
  for (const Json& x : r[0].at("recheck").a) CHECK(x.at("ok").as_bool(false));
  // A pipe on the first one's rack is refused with the table's check, and only the first is rechecked.
  CHECK_FALSE(r[1].at("items").a[1].at("ok").as_bool(true));
  CHECK(r[1].at("items").a[1].at("code").as_str() == rows.at({bad, q}).a[4].as_str());
  CHECK(r[1].at("items").a[1].at("code").as_str() == "C-CLASH");
  CHECK(r[1].at("recheck").a.size() == 1);
  // A pipe too near the cable is refused as C-SEG.
  CHECK(r[2].at("items").a[0].at("ok").as_bool(false));
  CHECK_FALSE(r[2].at("items").a[1].at("ok").as_bool(true));
  CHECK(r[2].at("items").a[1].at("code").as_str() == "C-SEG");
  CHECK(r[2].at("recheck").a.size() == 1);
  // C-FILL: under fill_max 0 two pipes that clear each other but fill a rack past 0.05 are refused in either order.
  const Json pb = read_json(f.pool_b);
  CHECK(pb.at("tray_fill_max").as_num(1) == 0.0);
  const auto& cb = pb.at("cands").a;
  const auto rows_b = k1_rows(k1_pairs(f, f.pool_b, "pairs.p1c-b.json", ex));
  const double eps = fresh().pack.eps_mm;
  auto ratio = [&](int x, int y) {
    const Json& cx = cb[static_cast<size_t>(x)];
    const Json& cy = cb[static_cast<size_t>(y)];
    const Json& spx = pb.at("specs").at(pb.at("pairs").a[static_cast<size_t>(cx.at("pair").as_num(0))].at("spec").as_str());
    const Json& spy = pb.at("specs").at(pb.at("pairs").a[static_cast<size_t>(cy.at("pair").as_num(0))].at("spec").as_str());
    double worst = 0;
    for (const Json& en : cx.at("fill").at("own").a) {
      double total = spx.at("area").as_num(0);
      for (const Json& id : cy.at("fill").at("mem").at(spx.at("ds").as_str()).a)
        if (id.as_str() == en.at("c").as_str()) total += spy.at("area").as_num(0);
      worst = std::max(worst, total / en.at("A").as_num(1));
    }
    return worst;
  };
  int x = -1, y = -1;
  for (int a = 0; a < static_cast<int>(cb.size()) && x < 0; ++a)
    for (int b = 0; b < static_cast<int>(cb.size()) && x < 0; ++b) {
      const double pa = cb[static_cast<size_t>(a)].at("pair").as_num(0);
      const double pb2 = cb[static_cast<size_t>(b)].at("pair").as_num(0);
      if (pa == pb2 || pa == 4 || pb2 == 4) continue;
      if (rows_b.at({a, b}).a[2].as_num(0) != 1 || rows_b.at({b, a}).a[2].as_num(0) != 1) continue;
      if (ratio(a, b) > 0.0 + eps && ratio(b, a) > 0.0 + eps) {
        x = a;
        y = b;
      }
    }
  REQUIRE(x >= 0);
  const auto out_b = f.dir / "assign.p1c-fill.jsonl";
  std::filesystem::remove(out_b, ec);
  const CmdOut ob = s.apply("AssignCheck", k1_assign_payload(f, f.pool_b, out_b, {{x, y}, {y, x}}));
  INFO(ob.code << " " << ob.error);
  REQUIRE(ob.ok);
  const auto rb = read_rows(out_b);
  REQUIRE(rb.size() == 2);
  for (const Json& row : rb) {
    CHECK(row.at("items").a[0].at("ok").as_bool(false));
    CHECK_FALSE(row.at("items").a[1].at("ok").as_bool(true));
    CHECK(row.at("items").a[1].at("code").as_str() == "C-FILL");
  }
  // Under the pack's own limit the same two runs go in.
  auto find_in_a = [&](const Json& c) {
    for (const Json& d : cands)
      if (d.at("pair").as_num(-1) == c.at("pair").as_num(-2) && d.at("seq").as_num(-1) == c.at("seq").as_num(-2) &&
          d.at("slot").as_num(-1) == c.at("slot").as_num(-2))
        return static_cast<int>(d.at("id").as_num(-1));
    return -1;
  };
  const int xa = find_in_a(cb[static_cast<size_t>(x)]);
  const int ya = find_in_a(cb[static_cast<size_t>(y)]);
  REQUIRE(xa >= 0);
  REQUIRE(ya >= 0);
  const auto out_a = f.dir / "assign.p1c-fill-a.jsonl";
  std::filesystem::remove(out_a, ec);
  REQUIRE(s.apply("AssignCheck", k1_assign_payload(f, f.pool, out_a, {{xa, ya}})).ok);
  const auto ra = read_rows(out_a);
  REQUIRE(ra.size() == 1);
  CHECK(ra[0].at("items").a[0].at("ok").as_bool(false));
  CHECK(ra[0].at("items").a[1].at("ok").as_bool(false));
}

// ---- P-1d: waste pipes in the K-1 pool (docs/orders/p1d-waste-order.md) ---------------------------------------

namespace {

std::string pw1_scene() { return std::string(OBRUSSA_PACKS_DIR) + "/../bench/er/pw1.scene.json"; }

// The port pairs of pw1 (bench/er/pw1_gen.py): 0 PW1 potable, 1 FU1 fuel, 2 WW1, 3 WW2 and 4 WW3 waste, all pipes.
Json p1d_pool_payload(const K1Fx& f, const std::filesystem::path& out, bool grade) {
  Json p = Json::obj();
  p.o["path"] = Json::str(f.scene.string());
  p.o["out"] = Json::str(out.string());
  p.o["k"] = Json::number(5);
  p.o["lanes"] = Json::number(1);
  Json only = Json::arr();
  for (int i = 0; i < 5; ++i) only.a.push_back(Json::number(i));
  p.o["pairs"] = only;
  if (grade) p.o["grade_waste"] = Json::boolean(true);
  return p;
}

// pw1 built once, and two pools of all five pairs (k 5, one lane): pool.a with the grading flag, pool.b without.
const K1Fx& p1d_fx() {
  static const K1Fx fx = [] {
    K1Fx f;
    f.dir = fresh_dir("obrussa_p1d");
    f.scene = f.dir / "pw1.obrussa";
    f.pool = f.dir / "pool.a.json";
    f.pool_b = f.dir / "pool.b.json";
    Session s = fresh();
    const CmdOut b = s.apply("BuildScene", scene_payload(pw1_scene(), f.scene));
    if (!b.ok) {
      f.why = "BuildScene " + b.code + " " + b.error;
      return f;
    }
    for (int arm = 0; arm < 2; ++arm) {
      Session t = fresh();
      const CmdOut o = t.apply("CandidatePool", p1d_pool_payload(f, arm == 0 ? f.pool : f.pool_b, arm == 0));
      if (!o.ok) {
        f.why = "CandidatePool " + o.code + " " + o.error;
        return f;
      }
    }
    return f;
  }();
  return fx;
}

Vec3 json_vec(const Json& a) { return Vec3{a.a[0].as_num(), a.a[1].as_num(), a.a[2].as_num()}; }

}  // namespace

TEST_CASE("CandidatePool grades a waste pipe's routes when asked, and names the miss when not", "[p1d][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1d_fx();
  INFO(f.why);
  REQUIRE(f.why.empty());
  const Json graded = read_json(f.pool);
  const Json plain = read_json(f.pool_b);
  // The flag is in the pool's root only when it was on.
  CHECK(graded.at("grade_waste").as_bool(false));
  CHECK_FALSE(plain.has("grade_waste"));
  REQUIRE(graded.at("pairs").a.size() == 5);
  REQUIRE(plain.at("pairs").a.size() == 5);
  const auto& gp = graded.at("pairs").a;
  const auto& pp = plain.at("pairs").a;
  // Graded: every pair is a pipe with routes, and every route verified alone. WW1 has 3 routes: its enumeration runs out.
  const int want_seq[5] = {5, 5, 3, 5, 5};
  for (size_t i = 0; i < 5; ++i) {
    INFO("pair " << i);
    CHECK(gp[i].at("kind").as_str() == "pipe");
    CHECK(gp[i].at("n_seq").as_num(-1) == want_seq[i]);
    CHECK(gp[i].at("n_ok").as_num(-1) == want_seq[i]);
    CHECK(gp[i].at("fail").o.empty());
  }
  CHECK(graded.at("cost").at("n_ok").as_num(-1) == 23);
  CHECK(graded.at("cost").at("n_pipe").as_num(-1) == 5);
  REQUIRE(graded.at("cands").a.size() == 23);
  // Not graded: the two pairs that are not waste are as they were, the three waste pairs are the planner's refusal.
  CHECK(pp[0].at("n_ok").as_num(-1) == 5);
  CHECK(pp[1].at("n_ok").as_num(-1) == 5);
  for (size_t i = 2; i < 5; ++i) {
    INFO("pair " << i);
    CHECK(pp[i].at("n_seq").as_num(-1) == 0);
    CHECK(pp[i].at("n_ok").as_num(-1) == 0);
    CHECK(pp[i].at("fail").at("PN_WASTE").as_num(-1) == 1);
    CHECK(pp[i].at("fail").o.size() == 1);
  }
  REQUIRE(plain.at("cands").a.size() == 10);
  // The flag touches nothing but the waste pairs: the ten candidates of the other two are the same, clocks aside.
  const std::string g_text = pool_untimed(graded), p_text = pool_untimed(plain);
  for (size_t i = 0; i < 10; ++i) {
    Json a = graded.at("cands").a[i], b = plain.at("cands").a[i];
    for (Json* c : {&a, &b}) {
      c->o.erase("t_solve");
      c->o.erase("t_verify");
    }
    INFO("candidate " << i);
    CHECK(dump_json(a) == dump_json(b));
  }
  CHECK(g_text != p_text);
}

TEST_CASE("CandidatePool's graded candidates are the planner's routes, fall all the way, and each is signed alone",
          "[p1d][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1d_fx();
  REQUIRE(f.why.empty());
  const Json pool = read_json(f.pool);
  const auto& pr = pool.at("pairs").a;
  const auto& cands = pool.at("cands").a;
  Session s = k1_session(f);
  std::map<int, std::vector<PnResult>> routes;
  for (int i = 0; i < 5; ++i) {
    const Json& p = pr[static_cast<size_t>(i)];
    routes[i] = pn_routes(s.doc, s.pack, s.doc.ports.at(p.at("a").as_str()), s.doc.ports.at(p.at("b").as_str()),
                          s.doc.specs.at(p.at("spec").as_str()), 5, {}, nullptr, true);
  }
  CHECK(routes[0].size() == 5);
  CHECK(routes[2].size() == 3);
  int n_waste = 0;
  for (size_t i = 0; i < cands.size(); ++i) {
    const Json& c = cands[i];
    INFO("candidate " << i);
    const int pair = static_cast<int>(c.at("pair").as_num(-1));
    REQUIRE(pair >= 0);
    REQUIRE(pair <= 4);
    CHECK(c.at("slot").as_num(-1) == 0);
    const size_t seq = static_cast<size_t>(c.at("seq").as_num(-1));
    REQUIRE(seq < routes.at(pair).size());
    const auto& want = routes.at(pair)[seq].sr.segs;
    REQUIRE(want.size() == c.at("segs").a.size());
    for (size_t k = 0; k < want.size(); ++k) CHECK(seg_bits(want[k], c.at("segs").a[k]));
    if (pair < 2) continue;
    ++n_waste;
    // Every leg of a waste route falls: a vertical one goes down, a level one drops at 2 % up to tan 5 degrees.
    for (const Json& sg : c.at("segs").a) {
      const Vec3 d = json_vec(sg.at("b")) - json_vec(sg.at("a"));
      const double h = std::hypot(d.x, d.y);
      if (h < 1e-6) {
        CHECK(d.z < 0);
      } else {
        CHECK(-d.z / h >= 0.02);
        CHECK(-d.z / h <= 0.08748866352592401);
      }
    }
    // Alone in a fresh document the candidate is signed.
    Session t = k1_session(f);
    const CmdOut o = t.apply("IngestCandidate", k1_ingest_payload(pool, c));
    INFO("pair " << pair << " seq " << seq << ": " << o.code << " " << o.error);
    REQUIRE(o.ok);
    REQUIRE(t.doc.runs.size() == 1);
    const Run& run = t.doc.runs.begin()->second;
    CHECK(run.status == RunStatus::verified);
    CHECK(run.solver == SolverKind::pipe);
    CHECK(verify_run(t.doc, t.pack, run).ok);
  }
  CHECK(n_waste == 13);
  // The pool's file is not overwritten.
  Session again = fresh();
  const CmdOut o = again.apply("CandidatePool", p1d_pool_payload(f, f.pool, true));
  CHECK_FALSE(o.ok);
  CHECK(o.code == "EXISTS");
}

TEST_CASE("CandidatePool with grading is the same twice", "[p1d][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1d_fx();
  REQUIRE(f.why.empty());
  std::string text[2];
  for (int i = 0; i < 2; ++i) {
    const auto out = f.dir / (i == 0 ? "pool.twice-a.json" : "pool.twice-b.json");
    Session s = fresh();
    const CmdOut o = s.apply("CandidatePool", p1d_pool_payload(f, out, true));
    INFO(o.code << " " << o.error);
    REQUIRE(o.ok);
    text[i] = pool_untimed(read_json(out));
  }
  CHECK(text[0] == text[1]);
  CHECK(pool_untimed(read_json(f.pool)) == text[0]);
}

// ---- N-1: layers and pipe lanes in the pool (docs/orders/n1-slots-order.md) -------------------------------------

namespace {

int num(const Json& c, const char* key, int dflt) { return static_cast<int>(c.at(key).as_num(dflt)); }

double top_z(const Json& c) {
  double z = -1e300;
  for (const Json& sg : c.at("segs").a) z = std::max(z, std::max(json_vec(sg.at("a")).z, json_vec(sg.at("b")).z));
  return z;
}

}  // namespace

TEST_CASE("CandidatePool with layers keeps the pool it had and adds each lane a layer up and down, each signed alone",
          "[n1][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  INFO(f.why);
  REQUIRE(f.why.empty());
  const auto out = f.dir / "pool.n1-layers.json";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  Json p = k1_pool_payload(f, out, false);
  p.o["layers"] = Json::number(1);
  Session s = fresh();
  const CmdOut o = s.apply("CandidatePool", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  const Json pool = read_json(out);
  const Json base = read_json(f.pool);
  // The flag is in the root only when it is on, and a pool without it has no layer anywhere.
  CHECK(pool.at("layers").as_num(-1) == 1);
  CHECK(pool.at("layer_pitch_mm").as_num(-1) == 30);
  CHECK_FALSE(pool.has("pipe_lanes"));
  CHECK_FALSE(base.has("layers"));
  CHECK_FALSE(base.has("layer_pitch_mm"));
  for (const Json& c : base.at("cands").a) CHECK_FALSE(c.has("layer"));
  // Layer 0 is the pool it was: each pair's candidates of layer 0 are the old pool's, in its order, to the bit.
  std::map<int, std::vector<const Json*>> was, now;
  std::map<int, std::map<int, int>> n_layer;       // pair -> layer -> candidates
  std::map<std::vector<int>, const Json*> by_key;  // pair, seq, slot, layer
  for (const Json& c : base.at("cands").a) was[num(c, "pair", -1)].push_back(&c);
  for (const Json& c : pool.at("cands").a) {
    const int pair = num(c, "pair", -1), layer = num(c, "layer", -9);
    INFO("candidate " << num(c, "id", -1));
    REQUIRE((layer == 0 || layer == 1 || layer == -1));
    ++n_layer[pair][layer];
    if (layer == 0) now[pair].push_back(&c);
    by_key[{pair, num(c, "seq", -1), num(c, "slot", -9), layer}] = &c;
  }
  REQUIRE(was.size() == 3);
  REQUIRE(now.size() == 3);
  // Layer 0 comes first in each pair: every lane of another layer is after all of it.
  std::map<int, int> last0, first_other;
  for (const Json& c : pool.at("cands").a) {
    const int pair = num(c, "pair", -1), id = num(c, "id", -1);
    if (num(c, "layer", -9) == 0) last0[pair] = std::max(last0.count(pair) ? last0[pair] : -1, id);
    else if (!first_other.count(pair)) first_other[pair] = id;
  }
  for (int pair : {0, 1, 2}) {
    INFO("pair " << pair);
    REQUIRE(first_other.count(pair) == 1);
    CHECK(last0[pair] < first_other[pair]);
  }
  for (const auto& kv : was) {
    INFO("pair " << kv.first);
    const auto& w = kv.second;
    const auto& n = now[kv.first];
    REQUIRE(w.size() == n.size());
    for (size_t i = 0; i < w.size(); ++i) {
      CHECK(num(*w[i], "seq", -1) == num(*n[i], "seq", -2));
      CHECK(num(*w[i], "slot", -9) == num(*n[i], "slot", -8));
      CHECK(dump_json(w[i]->at("segs")) == dump_json(n[i]->at("segs")));
      CHECK(dump_json(w[i]->at("fill")) == dump_json(n[i]->at("fill")));
    }
  }
  // The sequences are the same, and every pair has lanes a layer up and a layer down.
  for (int pair : {0, 1, 2}) {
    INFO("pair " << pair);
    CHECK(pool.at("pairs").a[static_cast<size_t>(pair)].at("n_seq").as_num(-1) ==
          base.at("pairs").a[static_cast<size_t>(pair)].at("n_seq").as_num(-2));
    CHECK(n_layer[pair][1] >= 1);
    CHECK(n_layer[pair][-1] >= 1);
  }
  CHECK(pool.at("cost").at("n_ok").as_num(-1) == static_cast<double>(pool.at("cands").a.size()));
  // A layer's lane is the same lane a pitch higher or lower: its top is the layer-0 lane's top ± 30.
  int n_both = 0;
  for (const auto& kv : by_key) {
    if (kv.first[3] == 0) continue;
    auto it = by_key.find({kv.first[0], kv.first[1], kv.first[2], 0});
    if (it == by_key.end()) continue;
    INFO("pair " << kv.first[0] << " seq " << kv.first[1] << " slot " << kv.first[2] << " layer " << kv.first[3]);
    CHECK(top_z(*kv.second) == Catch::Approx(top_z(*it->second) + 30.0 * kv.first[3]).margin(1e-6));
    ++n_both;
  }
  CHECK(n_both >= 6);
  // One candidate of each layer of each pair stands alone through IngestCandidate.
  std::set<std::pair<int, int>> tried;
  for (const Json& c : pool.at("cands").a) {
    if (!tried.insert({num(c, "pair", -1), num(c, "layer", -9)}).second) continue;
    Session t = k1_session(f);
    const CmdOut v = t.apply("IngestCandidate", k1_ingest_payload(pool, c));
    INFO("pair " << num(c, "pair", -1) << " layer " << num(c, "layer", -9) << ": " << v.code << " " << v.error);
    REQUIRE(v.ok);
    REQUIRE(t.doc.runs.size() == 1);
    CHECK(verify_run(t.doc, t.pack, t.doc.runs.begin()->second).ok);
  }
  CHECK(tried.size() == 9);
}

TEST_CASE("CandidatePool with pipe lanes gives each route a lane over and under it, and the shorter of two pipes "
          "on one rack passes under the longer",
          "[n1][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1c_fx();
  INFO(f.why);
  REQUIRE(f.why.empty());
  const auto out = f.dir / "pool.n1-pipes.json";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  Json p = p1c_pool_payload(f, out, 1, {0, 1}, false);
  p.o["pipe_lanes"] = Json::number(1);
  Session s = fresh();
  const CmdOut o = s.apply("CandidatePool", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  const Json pool = read_json(out);
  CHECK(pool.at("pipe_lanes").as_num(-1) == 1);
  CHECK(pool.at("pipe_lane_gap_mm").as_num(-1) == 10);
  CHECK_FALSE(pool.has("layers"));
  const Json base = read_json(f.pool);
  CHECK_FALSE(base.has("pipe_lanes"));
  CHECK_FALSE(base.has("pipe_lane_gap_mm"));
  for (const Json& c : base.at("cands").a) CHECK_FALSE(c.has("layer"));
  // PW1 and PW2 (OD 50): each its one route, then the route 60 mm up (OD + 10), then 60 mm down, every one signed
  // alone, and to the bit what pn_lane makes of the planner's route.
  const auto& cands = pool.at("cands").a;
  REQUIRE(cands.size() == 6);
  Session d = k1_session(f);
  int at[2][3] = {{-1, -1, -1}, {-1, -1, -1}};  // pair, layer + 1 -> candidate
  for (size_t i = 0; i < cands.size(); ++i) {
    const Json& c = cands[i];
    INFO("candidate " << i);
    const int pair = num(c, "pair", -1), layer = num(c, "layer", -9);
    CHECK(pair == static_cast<int>(i / 3));
    CHECK(layer == (i % 3 == 0 ? 0 : (i % 3 == 1 ? 1 : -1)));
    REQUIRE((pair == 0 || pair == 1));
    REQUIRE((layer >= -1 && layer <= 1));
    CHECK(num(c, "seq", -1) == 0);
    CHECK(num(c, "slot", -9) == 0);
    const Json& pr = pool.at("pairs").a[static_cast<size_t>(pair)];
    const Spec& sp = d.doc.specs.at(pr.at("spec").as_str());
    const auto routes =
        pn_routes(d.doc, d.pack, d.doc.ports.at(pr.at("a").as_str()), d.doc.ports.at(pr.at("b").as_str()), sp, 1);
    REQUIRE(routes.size() == 1);
    const PnResult want = pn_lane(routes[0], layer * 60.0, sp);
    REQUIRE(want.sr.ok);
    REQUIRE(want.sr.segs.size() == c.at("segs").a.size());
    for (size_t k = 0; k < want.sr.segs.size(); ++k) CHECK(seg_bits(want.sr.segs[k], c.at("segs").a[k]));
    at[pair][layer + 1] = static_cast<int>(i);
  }
  for (int pair : {0, 1}) {
    const Json& pr = pool.at("pairs").a[static_cast<size_t>(pair)];
    INFO("pair " << pair);
    CHECK(pr.at("n_seq").as_num(-1) == 1);
    CHECK(pr.at("n_ok").as_num(-1) == 3);
    CHECK(pr.at("fail").o.empty());
  }
  // On one rack's centreline the two clash. PW2 (2500..17000) a lane under PW1 (1500..18500) passes either way
  // round; a lane over it, PW2's risers cross PW1.
  Json ex = Json::obj();
  ex.o["all"] = Json::boolean(true);
  ex.o["exact"] = Json::boolean(true);
  const auto rows = k1_rows(k1_pairs(f, out, "pairs.n1-pipes.json", ex));
  auto ok = [&](int n, int m) { return rows.at({n, m}).a[2].as_num(0) == 1; };
  auto why = [&](int n, int m) { return rows.at({n, m}).a[4].as_str(); };
  const int pw1 = at[0][1], pw2 = at[1][1], pw2_dn = at[1][0], pw2_up = at[1][2];
  CHECK_FALSE(ok(pw2, pw1));
  CHECK(why(pw2, pw1) == "C-CLASH");
  CHECK(ok(pw2_dn, pw1));
  CHECK(ok(pw1, pw2_dn));
  CHECK_FALSE(ok(pw2_up, pw1));
  CHECK(why(pw2_up, pw1) == "C-CLASH");
  // And the verifier signs the two in one document; on one centreline it refuses the second.
  const auto aout = f.dir / "assign.n1-pipes.jsonl";
  std::filesystem::remove(aout, ec);
  Session a = fresh();
  const CmdOut ac = a.apply("AssignCheck", k1_assign_payload(f, out, aout, {{pw1, pw2_dn}, {pw1, pw2}}));
  INFO(ac.code << " " << ac.error);
  REQUIRE(ac.ok);
  const auto r = read_rows(aout);
  REQUIRE(r.size() == 2);
  CHECK(r[0].at("items").a[0].at("ok").as_bool(false));
  CHECK(r[0].at("items").a[1].at("ok").as_bool(false));
  REQUIRE(r[0].at("recheck").a.size() == 2);
  for (const Json& x : r[0].at("recheck").a) CHECK(x.at("ok").as_bool(false));
  CHECK_FALSE(r[1].at("items").a[1].at("ok").as_bool(true));
  CHECK(r[1].at("items").a[1].at("code").as_str() == "C-CLASH");
}

// ---- N-6: the pool on demand (docs/orders/n6-demand-order.md) ---------------------------------------------------

namespace {

// A candidate's key as slots names it: pair, seq, slot, layer (a pool that does not lay a kind in layers says none of
// its candidates' layer, which is 0).
using N6Key = std::array<int, 4>;

N6Key n6_key(const Json& c) {
  return {num(c, "pair", -1), num(c, "seq", -1), num(c, "slot", -9), static_cast<int>(c.at("layer").as_num(0))};
}

N6Key n6_key_of(const Json& a) {
  N6Key k{};
  for (size_t t = 0; t < 4; ++t) k[t] = static_cast<int>(a.a.at(t).as_num(-99));
  return k;
}

Json n6_keys(const std::vector<N6Key>& keys) {
  Json a = Json::arr();
  for (const auto& k : keys) {
    Json e = Json::arr();
    for (int v : k) e.a.push_back(Json::number(v));
    a.a.push_back(std::move(e));
  }
  return a;
}

// A candidate as text without its id and its clocks.
std::string n6_cand(Json c) {
  c.o.erase("id");
  c.o.erase("t_solve");
  c.o.erase("t_verify");
  return dump_json(c);
}

// A pool's root without what a call says of itself: its cost, its candidates, its slots.
std::string n6_root(Json p) {
  p.o.erase("cost");
  p.o.erase("cands");
  p.o.erase("slots");
  return dump_json(p);
}

// CandidatePool of p to out (removed first), the pool read back; why says what went wrong.
Json n6_pool(Json p, const std::filesystem::path& out, std::string& why) {
  std::error_code ec;
  std::filesystem::remove(out, ec);
  p.o["out"] = Json::str(out.string());
  Session s = fresh();
  const CmdOut o = s.apply("CandidatePool", p);
  if (!o.ok) {
    why = "CandidatePool " + o.code + " " + o.error;
    return Json();
  }
  return read_json(out);
}

// f's pool payload with these slots and no pairs.
Json n6_slots_payload(const Json& p, const std::vector<N6Key>& keys) {
  Json q = p;
  q.o.erase("pairs");
  q.o["slots"] = n6_keys(keys);
  return q;
}

}  // namespace

TEST_CASE("CandidatePool refuses slots it cannot read before it builds anything", "[n6][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  INFO(f.why);
  REQUIRE(f.why.empty());
  const auto out = f.dir / "pool.n6-bad.json";
  auto call = [&](Json slots, bool with_pairs) {
    std::error_code ec;
    std::filesystem::remove(out, ec);
    Json p = k1_pool_payload(f, out, false);
    if (with_pairs) p.o["pairs"] = Json::arr();
    else p.o.erase("pairs");
    p.o["slots"] = std::move(slots);
    Session s = fresh();
    return s.apply("CandidatePool", p);
  };
  auto refused = [&](Json slots, bool with_pairs) {
    const CmdOut o = call(std::move(slots), with_pairs);
    INFO(o.code << " " << o.error);
    return !o.ok && o.code == "BAD_ARG" && o.error == "slots" && !std::filesystem::exists(out);
  };
  auto one = [](std::vector<Json> v) {
    Json e = Json::arr();
    for (auto& x : v) e.a.push_back(std::move(x));
    Json a = Json::arr();
    a.a.push_back(std::move(e));
    return a;
  };
  const Json z = Json::number(0);
  // slots and pairs both say which pairs a call builds: one of them (an empty pairs builds nothing without slots)
  REQUIRE(refused(n6_keys({{0, 0, 0, 0}}), true));
  CHECK(refused(Json::number(0), false));
  CHECK(refused(Json::obj(), false));
  CHECK(refused(Json::str("0,0,0,0"), false));
  {
    Json a = Json::arr();
    a.a.push_back(Json::number(0));
    CHECK(refused(a, false));  // a key not an array
  }
  CHECK(refused(one({z, z, z}), false));
  CHECK(refused(one({z, z, z, z, z}), false));
  CHECK(refused(one({z, z, z, Json::str("0")}), false));
  CHECK(refused(one({z, z, z, Json::boolean(false)}), false));
  CHECK(refused(one({z, z, Json::number(0.5), z}), false));
  CHECK(refused(one({z, z, z, Json::number(1e6 + 1)}), false));
  CHECK(refused(one({Json::number(-1e6 - 1), z, z, z}), false));
  CHECK(refused(n6_keys({{0, 1, 0, 0}, {2, 0, 0, 0}, {0, 1, 0, 0}}), false));  // a key twice
  // A key no pair has is read and has no slot: nothing is built.
  const CmdOut o = call(n6_keys({{1000000, 0, 0, 0}, {-1, 0, 0, 0}}), false);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  const Json pool = read_json(out);
  CHECK(pool.at("cands").a.empty());
  for (const Json& pr : pool.at("pairs").a) CHECK(pr.at("early").as_str() == "skipped");
  REQUIRE(pool.at("slots").a.size() == 2);
  for (const Json& sj : pool.at("slots").a) {
    CHECK(sj.at("code").as_str() == "NO_SLOT");
    CHECK_FALSE(sj.has("id"));
  }
  CHECK(n6_key_of(pool.at("slots").a[0].at("key")) == N6Key{1000000, 0, 0, 0});
  CHECK(pool.at("cost").at("n_slots").as_num(-1) == 2);
  CHECK(pool.at("cost").at("n_took").as_num(-1) == 0);
  CHECK(pool.at("cost").at("n_try").as_num(-1) == 0);
}

TEST_CASE("CandidatePool with slots builds the keys it names and no other, each the full pool's candidate to the bit "
          "in the full pool's order, and says of every key in the order asked the id it took or the code it has none for",
          "[n6][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = k1_fx();
  INFO(f.why);
  REQUIRE(f.why.empty());
  std::string why;
  // F: pairs 0 and 2 (k 2, a lane each side, a layer up and down). Pair 2's centre lane a layer up or down is
  // C-STRAIGHT on both its sequences.
  Json p = k1_pool_payload(f, f.dir / "x", false);
  p.o["layers"] = Json::number(1);
  Json pf = p;
  pf.o["pairs"] = Json::arr();
  for (int i : {0, 2}) pf.o["pairs"].a.push_back(Json::number(i));
  const Json full = n6_pool(pf, f.dir / "pool.n6-full.json", why);
  INFO(why);
  REQUIRE(why.empty());
  CHECK_FALSE(full.has("slots"));
  CHECK_FALSE(full.at("cost").has("n_slots"));
  CHECK_FALSE(full.at("cost").has("n_took"));
  std::map<N6Key, const Json*> by_key;
  for (const Json& c : full.at("cands").a) CHECK(by_key.emplace(n6_key(c), &c).second);
  const auto& fp = full.at("pairs").a;
  REQUIRE(fp.at(0).at("n_seq").as_num(-1) == 2);
  REQUIRE(fp.at(2).at("n_seq").as_num(-1) == 2);
  std::vector<N6Key> all;
  for (int pair : {0, 2})
    for (int layer : {0, 1, -1})
      for (int seq = 0; seq < 2; ++seq)
        for (int slot : {0, 1, -1}) all.push_back({pair, seq, slot, layer});
  REQUIRE(by_key.size() == 32);
  auto straight = [](const N6Key& k) { return k[0] == 2 && k[2] == 0 && k[3] != 0; };
  for (const auto& k : all) CHECK((by_key.count(k) == 1) == !straight(k));
  CHECK(dump_json(fp.at(2).at("fail")) == "{\"illegal:C-STRAIGHT\":4}");

  // T: every key, the last first, and five no option of F's gives: a third sequence, a second lane, a second layer,
  // and a pair the scene does not have.
  const std::vector<N6Key> none = {{0, 2, 0, 0}, {0, 0, 2, 0}, {2, 0, -2, -1}, {0, 0, 0, 2}, {25, 0, 0, 0}};
  std::vector<N6Key> ask(all.rbegin(), all.rend());
  ask.insert(ask.begin() + 5, none.begin(), none.end());
  const Json t = n6_pool(n6_slots_payload(p, ask), f.dir / "pool.n6-all.json", why);
  INFO(why);
  REQUIRE(why.empty());
  // T is F: its candidates, in F's order, numbered from 0; its pairs; its root but for what a call says of itself.
  const auto& fc = full.at("cands").a;
  const auto& tc = t.at("cands").a;
  REQUIRE(tc.size() == fc.size());
  for (size_t i = 0; i < tc.size(); ++i) {
    INFO("candidate " << i);
    CHECK(num(tc[i], "id", -1) == static_cast<int>(i));
    CHECK(n6_cand(tc[i]) == n6_cand(fc[i]));
  }
  CHECK(dump_json(t.at("pairs")) == dump_json(full.at("pairs")));
  CHECK(n6_root(t) == n6_root(full));
  for (const char* key : {"n_try", "n_solved", "n_ok", "n_dup"}) {
    INFO(key);
    CHECK(t.at("cost").at(key).as_num(-1) == full.at("cost").at(key).as_num(-2));
  }
  // Its slots: each key asked, in the order asked, with the id of its candidate or its code.
  const auto& sl = t.at("slots").a;
  REQUIRE(sl.size() == ask.size());
  int took = 0;
  for (size_t i = 0; i < sl.size(); ++i) {
    const N6Key k = ask[i];
    INFO("slot " << i << ": " << k[0] << " " << k[1] << " " << k[2] << " " << k[3]);
    CHECK(n6_key_of(sl[i].at("key")) == k);
    CHECK(sl[i].has("id") != sl[i].has("code"));
    if (by_key.count(k)) {
      REQUIRE(sl[i].has("id"));
      const int id = num(sl[i], "id", -1);
      REQUIRE((id >= 0 && id < static_cast<int>(tc.size())));
      CHECK(n6_key(tc[static_cast<size_t>(id)]) == k);
      ++took;
    } else if (straight(k)) {
      CHECK(sl[i].at("code").as_str() == "illegal:C-STRAIGHT");
    } else {
      CHECK(std::find(none.begin(), none.end(), k) != none.end());
      CHECK(sl[i].at("code").as_str() == "NO_SLOT");
    }
  }
  CHECK(took == 32);
  CHECK(t.at("cost").at("n_slots").as_num(-1) == static_cast<double>(ask.size()));
  CHECK(t.at("cost").at("n_took").as_num(-1) == 32);

  // S: one key of pair 0 and the six of pair 2's layer up, in an order of their own: those built and no other, in F's
  // order; the pair S names no key of is skipped; a pair's sequences are counted whatever it builds.
  const std::vector<N6Key> sub = {{2, 1, 1, 1}, {0, 1, -1, -1}, {2, 0, 0, 1}, {2, 0, -1, 1},
                                  {2, 1, 0, 1}, {2, 0, 1, 1},   {2, 1, -1, 1}};
  const Json s = n6_pool(n6_slots_payload(p, sub), f.dir / "pool.n6-some.json", why);
  INFO(why);
  REQUIRE(why.empty());
  std::vector<std::string> want;
  for (const Json& c : fc)
    if (std::find(sub.begin(), sub.end(), n6_key(c)) != sub.end()) want.push_back(n6_cand(c));
  REQUIRE(want.size() == 5);
  const auto& sc = s.at("cands").a;
  REQUIRE(sc.size() == want.size());
  for (size_t i = 0; i < sc.size(); ++i) {
    INFO("candidate " << i);
    CHECK(num(sc[i], "id", -1) == static_cast<int>(i));
    CHECK(n6_cand(sc[i]) == want[i]);
  }
  REQUIRE(s.at("slots").a.size() == sub.size());
  for (size_t i = 0; i < sub.size(); ++i) {
    const Json& sj = s.at("slots").a[i];
    INFO("slot " << i);
    CHECK(n6_key_of(sj.at("key")) == sub[i]);
    if (straight(sub[i])) CHECK(sj.at("code").as_str() == "illegal:C-STRAIGHT");
    else CHECK(n6_key(sc.at(static_cast<size_t>(num(sj, "id", -1)))) == sub[i]);
  }
  const auto& sp = s.at("pairs").a;
  CHECK(sp.at(1).at("early").as_str() == "skipped");
  CHECK(sp.at(0).at("n_seq").as_num(-1) == 2);
  CHECK(sp.at(0).at("n_ok").as_num(-1) == 1);
  CHECK(sp.at(0).at("fail").o.empty());
  CHECK(sp.at(2).at("n_seq").as_num(-1) == 2);
  CHECK(sp.at(2).at("n_ok").as_num(-1) == 4);
  CHECK(dump_json(sp.at(2).at("fail")) == "{\"illegal:C-STRAIGHT\":2}");
  CHECK(s.at("cost").at("n_try").as_num(-1) == 7);
  CHECK(s.at("cost").at("n_took").as_num(-1) == 5);

  // E: no key. Nothing is built and every pair is skipped; the root is F's but for its pairs' outcomes.
  const Json e = n6_pool(n6_slots_payload(p, {}), f.dir / "pool.n6-none.json", why);
  INFO(why);
  REQUIRE(why.empty());
  CHECK(e.at("cands").a.empty());
  CHECK(e.at("slots").a.empty());
  CHECK(e.at("cost").at("n_slots").as_num(-1) == 0);
  CHECK(e.at("cost").at("n_took").as_num(-1) == 0);
  CHECK(e.at("cost").at("n_try").as_num(-1) == 0);
  const auto& ep = e.at("pairs").a;
  REQUIRE(ep.size() == fp.size());
  REQUIRE(ep.size() == 25);
  for (size_t i = 0; i < ep.size(); ++i) {
    INFO("pair " << i);
    CHECK(ep[i].at("early").as_str() == "skipped");
    for (const char* key : {"pair", "a", "b", "spec", "seed"}) CHECK(dump_json(ep[i].at(key)) == dump_json(fp[i].at(key)));
  }
  Json er = e, fr = full;
  er.o.erase("pairs");
  fr.o.erase("pairs");
  CHECK(n6_root(er) == n6_root(fr));
}

TEST_CASE("CandidatePool with slots builds a pipe's routes and lanes it names, gives a waste pipe's keys the planner's "
          "code, and takes a path once a call: the first in the pool's order, whatever the order asked",
          "[n6][pool]") {
  if (!require_occt("BuildScene")) return;
  const K1Fx& f = p1c_fx();
  INFO(f.why);
  REQUIRE(f.why.empty());
  std::string why;
  // G: PW1, WW1 and EC1 (k 2, one lane, pipe lanes 1). PW1 has two routes, each a lane over and under it; WW1 has the
  // planner's PN_WASTE; EC1 has one sequence, and its lanes off the centre are the centre's path.
  Json p = p1c_pool_payload(f, f.dir / "x", 2, {0, 3, 4}, false);
  p.o["pipe_lanes"] = Json::number(1);
  const Json g = n6_pool(p, f.dir / "pool.n6-full.json", why);
  INFO(why);
  REQUIRE(why.empty());
  std::map<N6Key, const Json*> by_key;
  for (const Json& c : g.at("cands").a) CHECK(by_key.emplace(n6_key(c), &c).second);
  const auto& gp = g.at("pairs").a;
  REQUIRE(gp.at(0).at("n_seq").as_num(-1) == 2);
  REQUIRE(gp.at(0).at("n_ok").as_num(-1) == 6);
  REQUIRE(dump_json(gp.at(3).at("fail")) == "{\"PN_WASTE\":1}");
  REQUIRE(gp.at(3).at("n_seq").as_num(-1) == 0);
  REQUIRE(gp.at(4).at("n_seq").as_num(-1) == 1);
  REQUIRE(gp.at(4).at("n_ok").as_num(-1) == 1);
  REQUIRE(g.at("cost").at("n_dup").as_num(-1) == 2);
  REQUIRE(by_key.size() == 7);
  std::vector<N6Key> all;
  for (int layer : {0, 1, -1})
    for (int seq = 0; seq < 2; ++seq) all.push_back({0, seq, 0, layer});
  for (int layer : {0, 1, -1}) all.push_back({3, 0, 0, layer});
  for (int slot : {0, 1, -1}) all.push_back({4, 0, slot, 0});
  for (const auto& k : all) CHECK((by_key.count(k) == 1) == (k[0] == 0 || (k[0] == 4 && k[2] == 0)));
  // T: every key, the last first, and five none of G's options gives: a third route, a pipe's lane slot, the waste
  // pipe's second route, a layer of a cable the pool does not lay in layers, EC1's second sequence.
  const std::vector<N6Key> none = {{0, 2, 0, 0}, {0, 0, 1, 0}, {3, 1, 0, 0}, {4, 0, 0, 1}, {4, 1, 0, 0}};
  std::vector<N6Key> ask(all.rbegin(), all.rend());
  ask.insert(ask.begin() + 2, none.begin(), none.end());
  const Json t = n6_pool(n6_slots_payload(p, ask), f.dir / "pool.n6-all.json", why);
  INFO(why);
  REQUIRE(why.empty());
  const auto& gc = g.at("cands").a;
  const auto& tc = t.at("cands").a;
  REQUIRE(tc.size() == gc.size());
  for (size_t i = 0; i < tc.size(); ++i) {
    INFO("candidate " << i);
    CHECK(n6_cand(tc[i]) == n6_cand(gc[i]));
  }
  CHECK(dump_json(t.at("pairs")) == dump_json(g.at("pairs")));
  CHECK(n6_root(t) == n6_root(g));
  CHECK(t.at("cost").at("n_dup").as_num(-1) == 2);
  const auto& sl = t.at("slots").a;
  REQUIRE(sl.size() == ask.size());
  for (size_t i = 0; i < sl.size(); ++i) {
    const N6Key k = ask[i];
    INFO("slot " << i << ": " << k[0] << " " << k[1] << " " << k[2] << " " << k[3]);
    CHECK(n6_key_of(sl[i].at("key")) == k);
    if (by_key.count(k)) CHECK(n6_key(tc.at(static_cast<size_t>(num(sl[i], "id", -1)))) == k);
    else if (std::find(none.begin(), none.end(), k) != none.end()) CHECK(sl[i].at("code").as_str() == "NO_SLOT");
    else if (k[0] == 3) CHECK(sl[i].at("code").as_str() == "PN_WASTE");
    else CHECK(sl[i].at("code").as_str() == "DUP");
  }
  CHECK(t.at("cost").at("n_took").as_num(-1) == 7);
  // D: EC1's lane up alone is built, and it is the centre's path; PW1's second route a lane under it, alone, is G's,
  // and PW1 has the two routes it had.
  const Json d = n6_pool(n6_slots_payload(p, {{4, 0, 1, 0}, {0, 1, 0, -1}}), f.dir / "pool.n6-dup.json", why);
  INFO(why);
  REQUIRE(why.empty());
  const auto& dc = d.at("cands").a;
  REQUIRE(dc.size() == 2);
  CHECK(n6_key(dc[0]) == N6Key{0, 1, 0, -1});
  CHECK(n6_cand(dc[0]) == n6_cand(*by_key.at({0, 1, 0, -1})));
  CHECK(n6_key(dc[1]) == N6Key{4, 0, 1, 0});
  const Json& centre = *by_key.at({4, 0, 0, 0});
  CHECK(dump_json(dc[1].at("segs")) == dump_json(centre.at("segs")));
  CHECK(dump_json(dc[1].at("fill")) == dump_json(centre.at("fill")));
  CHECK(dc[1].at("h").as_str() == centre.at("h").as_str());
  CHECK(d.at("cost").at("n_dup").as_num(-1) == 0);
  CHECK(d.at("pairs").a.at(0).at("n_seq").as_num(-1) == 2);
  CHECK(d.at("pairs").a.at(0).at("n_ok").as_num(-1) == 1);
  CHECK(d.at("pairs").a.at(3).at("early").as_str() == "skipped");
  CHECK(num(d.at("slots").a.at(0), "id", -1) == 1);
  CHECK(num(d.at("slots").a.at(1), "id", -1) == 0);
  // EC1's lane up asked before its centre: the centre is taken, the lane is DUP.
  const Json u = n6_pool(n6_slots_payload(p, {{4, 0, 1, 0}, {4, 0, 0, 0}}), f.dir / "pool.n6-dup2.json", why);
  INFO(why);
  REQUIRE(why.empty());
  REQUIRE(u.at("cands").a.size() == 1);
  CHECK(n6_key(u.at("cands").a[0]) == N6Key{4, 0, 0, 0});
  CHECK(u.at("slots").a.at(0).at("code").as_str() == "DUP");
  CHECK(num(u.at("slots").a.at(1), "id", -1) == 0);
}
