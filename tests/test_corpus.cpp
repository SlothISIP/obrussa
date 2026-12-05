#include "catch_amalgamated.hpp"
#include "obrussa/document.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/rule_pack.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/store.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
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

// A fresh, empty directory under the temp dir. GenScene refuses to overwrite, so every test
// starts from nothing.
static std::filesystem::path scratch_dir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);
  return dir;
}

static CmdOut gen(Session& s, const std::string& kind, int seed, const std::string& path, int gen_ver,
                  bool overwrite = false) {
  Json p = Json::obj();
  p.o["kind"] = Json::str(kind);
  p.o["seed"] = Json::number(seed);
  p.o["out_path"] = Json::str(path);
  p.o["gen_ver"] = Json::number(gen_ver);
  if (overwrite) p.o["overwrite"] = Json::boolean(true);
  return s.apply("GenScene", p);
}

// Apart from the generator's predicate (equip_hits_point): a point is in the equipment when it
// is inside, or within rad of, any solid that is not a prefer corridor. A solid the BRep query
// cannot answer counts as a hit.
static bool point_in_equipment(const Document& d, Vec3 p, double rad) {
  for (auto& kv : d.instances) {
    if (is_prefer_corridor(d, kv.second)) continue;
    const Aabb b = instance_aabb(d, kv.second);
    if (!b.valid()) continue;
    if (p.x < b.mn.x - rad || p.x > b.mx.x + rad || p.y < b.mn.y - rad || p.y > b.mx.y + rad ||
        p.z < b.mn.z - rad || p.z > b.mx.z + rad)
      continue;
    if (brep_contains_point(d, kv.second, p)) return true;
    const auto cap = capsule_brep_dist(d, kv.second, p, p, rad);
    if (!cap.ok || cap.surface_mm < 0) return true;
  }
  return false;
}

// The corpus trays of a generated scene: prefer solids with a 40x40 section (the air tray is
// 80x80), as sorted "x0 x1 y z" rows of their boxes.
static std::vector<std::string> corpus_trays(const Document& d) {
  std::vector<std::string> out;
  for (auto& kv : d.instances) {
    if (!is_prefer_corridor(d, kv.second)) continue;
    const Aabb b = instance_aabb(d, kv.second);
    const Vec3 sz = b.size();
    if (std::abs(sz.y - 40) > 0.5 || std::abs(sz.z - 40) > 0.5) continue;
    char buf[160];
    std::snprintf(buf, sizeof buf, "%.3f %.3f %.3f %.3f", b.mn.x, b.mx.x, (b.mn.y + b.mx.y) * 0.5,
                  (b.mn.z + b.mx.z) * 0.5);
    out.push_back(buf);
  }
  std::sort(out.begin(), out.end());
  return out;
}

TEST_CASE("GenScene refuses to overwrite a scene", "[r1a]") {
  if (!require_occt("GenScene refuses to overwrite a scene")) return;
  const auto p = (scratch_dir("obrussa_r1a_guard") / "g.obrussa").string();
  auto s = fresh();
  auto a = gen(s, "car_sedan", 0, p, 2);
  INFO(a.code << " " << a.error);
  REQUIRE(a.ok);
  auto b = gen(s, "car_sedan", 0, p, 2);
  REQUIRE_FALSE(b.ok);
  REQUIRE(b.code == "EXISTS");
  auto c = gen(s, "car_sedan", 0, p, 2, true);
  INFO(c.code << " " << c.error);
  REQUIRE(c.ok);
}

TEST_CASE("GenScene v2 keeps every tray out of the equipment", "[r1a]") {
  if (!require_occt("GenScene v2 keeps every tray out of the equipment")) return;
  const auto dir = scratch_dir("obrussa_r1a_clear");
  const char* kinds[] = {"ship_tanker", "ship_ferry", "ship_workboat", "ship_naval", "car_sedan", "car_ev",
                         "car_truck",   "car_bus",    "bld_house",     "bld_apt",    "bld_factory", "bld_office"};
  int n_tray = 0, n_moved_or_shrunk = 0;
  for (const char* kind : kinds) {
    const auto p = (dir / (std::string(kind) + ".obrussa")).string();
    auto s = fresh();
    auto o = gen(s, kind, 0, p, 2);
    INFO(kind << " " << o.code << " " << o.error);
    REQUIRE(o.ok);
    REQUIRE(o.extra.at("gen_ver").as_num() == 2);
    int kept = 0;
    for (auto& t : o.extra.at("trays").a) {
      if (t.at("drop").as_bool(true)) continue;
      ++kept;
      if (t.at("attempt").as_num() > 0 || !t.at("full").as_bool(false)) ++n_moved_or_shrunk;
    }
    const auto rows = corpus_trays(s.doc);
    REQUIRE(static_cast<int>(rows.size()) == kept);
    n_tray += kept;
    // The generator keeps a tray 2 mm clear of the equipment (docs/orders/rl-split-order.md §1.3). Checked
    // here on points it never asks: X slices halfway between its own, a 9x9 section grid, its own
    // predicate, a 1 mm ball.
    for (auto& kv : s.doc.instances) {
      if (!is_prefer_corridor(s.doc, kv.second)) continue;
      const Aabb b = instance_aabb(s.doc, kv.second);
      if (std::abs(b.size().y - 40) > 0.5 || std::abs(b.size().z - 40) > 0.5) continue;
      INFO(kind << " tray x " << b.mn.x << ".." << b.mx.x);
      REQUIRE(b.size().x >= 120 - 1e-6);
      const double yc = (b.mn.y + b.mx.y) * 0.5, zc = (b.mn.z + b.mx.z) * 0.5;
      int hits = 0;
      for (double x = b.mn.x + 2.5; x < b.mx.x; x += 5.0)
        for (int i = 0; i < 9; ++i)
          for (int j = 0; j < 9; ++j)
            if (point_in_equipment(s.doc, Vec3{x, yc - 20 + 5.0 * i, zc - 20 + 5.0 * j}, 1.0)) ++hits;
      REQUIRE(hits == 0);
    }
  }
  // The seed-0 scenes exercise the redraw or the shrink at least once; otherwise this test would
  // pass on the v1 generator too.
  CHECK(n_tray >= 12);
  CHECK(n_moved_or_shrunk >= 1);
}

TEST_CASE("GenScene v2 is deterministic and v1 keeps the corpus trays", "[r1a]") {
  if (!require_occt("GenScene v2 is deterministic and v1 keeps the corpus trays")) return;
  const auto dir = scratch_dir("obrussa_r1a_det");
  struct Row {
    const char* kind;
    int seed;
    std::vector<std::string> v1;  // corpus_trays() of the v1 corpus scene (build/bench-v1), docs/orders/rl-split-order.md §2.2
  };
  // One scene per fate: car_sedan_00 moves both trays, car_bus_04 keeps one and shrinks one, car_ev_00
  // redraws 7 and 6 times.
  const Row rows[] = {
      {"car_sedan", 0, {"-40.000 1840.000 397.600 200.800", "-40.000 1840.000 793.240 58.000"}},
      {"car_bus", 4, {"-40.000 7040.000 1125.200 1622.240", "-40.000 7040.000 818.000 190.800"}},
      {"car_ev", 0, {"-40.000 4040.000 1024.320 45.400", "-40.000 4040.000 496.800 88.240"}},
  };
  for (const Row& r : rows) {
    auto s = fresh();
    const std::string stem = std::string(r.kind) + "_" + std::to_string(r.seed);
    auto a = gen(s, r.kind, r.seed, (dir / (stem + ".a.obrussa")).string(), 2);
    REQUIRE(a.ok);
    const auto ta = corpus_trays(s.doc);
    auto b = gen(s, r.kind, r.seed, (dir / (stem + ".b.obrussa")).string(), 2);
    REQUIRE(b.ok);
    INFO(stem);
    REQUIRE(corpus_trays(s.doc) == ta);
    REQUIRE(dump_json(a.extra.at("trays")) == dump_json(b.extra.at("trays")));
    auto c = gen(s, r.kind, r.seed, (dir / (stem + ".v1.obrussa")).string(), 1);
    REQUIRE(c.ok);
    const auto t1 = corpus_trays(s.doc);
    for (auto& row : t1) UNSCOPED_INFO("v1 " << row);
    CHECK(t1 == r.v1);
  }
}

TEST_CASE("split.v1 is frozen: 8 train kinds, 4 test kinds", "[r1a]") {
  std::ifstream f(OBRUSSA_SPLIT_FILE, std::ios::binary);
  REQUIRE(f);
  std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  raw.erase(std::remove(raw.begin(), raw.end(), '\r'), raw.end());
  // Frozen before any v2 result (docs/rl-order.md §11.3). Changing the split is a new file with a
  // new id, never an edit of this one.
  CHECK(fnv1a_hex(raw) == "40cd7d5af0a7387c");
  std::string err;
  Json j = parse_json(raw, &err);
  REQUIRE(err.empty());
  REQUIRE(j.at("id").as_str() == "split.v1");
  std::set<std::string> train, test;
  for (auto& k : j.at("train").a) train.insert(k.as_str());
  for (auto& k : j.at("test").a) test.insert(k.as_str());
  REQUIRE(train.size() == 8);
  REQUIRE(test == std::set<std::string>{"bld_factory", "car_ev", "ship_naval", "ship_tanker"});
  const std::set<std::string> all{"ship_tanker", "ship_ferry", "ship_workboat", "ship_naval",
                                  "car_sedan",   "car_ev",     "car_truck",     "car_bus",
                                  "bld_house",   "bld_apt",    "bld_factory",   "bld_office"};
  std::set<std::string> both = train;
  both.insert(test.begin(), test.end());
  REQUIRE(both == all);
}

TEST_CASE("BenchCorpus counts the split halves and names the corpus version", "[r1a]") {
  if (!require_occt("BenchCorpus counts the split halves and names the corpus version")) return;
  const auto dir = scratch_dir("obrussa_r1a_bench");
  {
    auto s = fresh();
    REQUIRE(gen(s, "car_sedan", 0, (dir / "car_sedan_00.obrussa").string(), 2).ok);  // train
    REQUIRE(gen(s, "car_ev", 0, (dir / "car_ev_00.obrussa").string(), 1).ok);        // test
  }
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(dir.string());
  auto o = s.apply("BenchCorpus", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  const Json& r = o.extra;
  REQUIRE(r.at("corpus").at("ver").as_str() == "mixed");
  REQUIRE(r.at("corpus").at("n_v1").as_num() == 1);
  REQUIRE(r.at("corpus").at("n_v2").as_num() == 1);
  // car_sedan_00 moves both its trays and keeps one of them whole (docs/orders/rl-split-order.md §2.2).
  REQUIRE(dump_json(r.at("corpus").at("trays")) == R"({"moved":1,"moved_shrunk":1,"n":2})");
  const Json& sp = r.at("split");
  REQUIRE(sp.at("id").as_str() == "split.v1");
  REQUIRE_FALSE(sp.has("none"));
  const Json& tr = sp.at("train");
  const Json& te = sp.at("test");
  REQUIRE(tr.at("n_scene").as_num() == 1);
  REQUIRE(te.at("n_scene").as_num() == 1);
  auto sum = [&](const char* k) { return tr.at(k).as_num() + te.at(k).as_num(); };
  REQUIRE(sum("n_pair") == r.at("n_pair").as_num());
  REQUIRE(sum("solved") == r.at("solver").at("solved").as_num());
  REQUIRE(sum("illegal") == r.at("solver").at("illegal").as_num());
  for (auto& kv : r.at("solver").at("fail").o) {
    INFO(kv.first);
    REQUIRE(tr.at("fail").at(kv.first).as_num(0) + te.at("fail").at(kv.first).as_num(0) == kv.second.as_num());
  }
  const Json& c = r.at("compared");
  REQUIRE(tr.at("compared").at("n_pair").as_num() + te.at("compared").at("n_pair").as_num() ==
          c.at("n_pair").as_num());
  REQUIRE(tr.at("compared").at("solver_missed").as_num() + te.at("compared").at("solver_missed").as_num() ==
          c.at("solver_missed").as_num());
  for (const char* k : {"solved", "illegal", "legal"}) {
    INFO(k);
    REQUIRE(tr.at("baseline").at(k).as_num() + te.at("baseline").at(k).as_num() == r.at("baseline").at(k).as_num());
  }
}
