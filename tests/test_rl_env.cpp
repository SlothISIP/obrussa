#include "catch_amalgamated.hpp"
#include "obrussa/document.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/rule_pack.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/store.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace obrussa;

namespace {

std::string pack_path() { return std::string(OBRUSSA_PACKS_DIR) + "/automotive.v1.json"; }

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

// car_ev_08 as the v2 corpus has it (GenScene is deterministic in kind, seed and gen_ver), alone in
// a fresh directory. Its hv pair needs the aimed retry, its signal pair does not, and its two pipes
// have no tray to aim at (docs/orders/rl-env-order.md §2).
std::filesystem::path ev08_dir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);
  auto s = fresh();
  Json p = Json::obj();
  p.o["kind"] = Json::str("car_ev");
  p.o["seed"] = Json::number(8);
  p.o["out_path"] = Json::str((dir / "car_ev_08.obrussa").string());
  p.o["gen_ver"] = Json::number(2);
  auto o = s.apply("GenScene", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  return dir;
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

// "scene a b outcome" -> {"scene a b": "outcome"}
std::map<std::string, std::string> by_pair(const Json& arr) {
  std::map<std::string, std::string> m;
  for (auto& e : arr.a) {
    const std::string v = e.as_str();
    const auto k = v.rfind(' ');
    m[v.substr(0, k)] = v.substr(k + 1);
  }
  return m;
}

const Json* find_try(const Json& row, int side, int kind, int i) {
  for (auto& t : row.at("tries").a)
    if (t.at("side").as_num(-1) == side && t.at("kind").as_num(-1) == kind && t.at("i").as_num(-1) == i)
      return &t;
  return nullptr;
}

int count_kind(const Json& row, int kind) {
  int n = 0;
  for (auto& t : row.at("tries").a) n += t.at("kind").as_num(-1) == kind;
  return n;
}

}  // namespace

TEST_CASE("RlEnum replays BenchCorpus pair for pair", "[r1b]") {
  if (!require_occt("RlEnum replays BenchCorpus pair for pair")) return;
  const auto dir = ev08_dir("obrussa_r1b_replay");
  std::map<std::string, std::string> outcome, hash;
  {
    auto s = fresh();
    Json p = Json::obj();
    p.o["dir"] = Json::str(dir.string());
    auto o = s.apply("BenchCorpus", p);
    INFO(o.code << " " << o.error);
    REQUIRE(o.ok);
    outcome = by_pair(o.extra.at("solver").at("pair_outcome"));
    hash = by_pair(o.extra.at("solver").at("pair_hash"));
  }
  REQUIRE(outcome.size() == 4);
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(dir.string());
  p.o["out"] = Json::str((dir / "env.jsonl").string());
  p.o["shard"] = Json::number(0);
  p.o["n_shard"] = Json::number(1);
  auto o = s.apply("RlEnum", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  REQUIRE(o.extra.at("n_scene").as_num() == 1);
  REQUIRE(o.extra.at("n_pair").as_num() == 4);
  const auto rows = read_rows(dir / "env.jsonl");
  REQUIRE(rows.size() == 4);
  // Sidecar order: p0 p1 (hv), p2 p3 (signal), then the two pipes.
  const char* origin_want[4] = {"aimed:direct", "direct", "direct", "direct"};
  const bool tray_want[4] = {true, true, false, false};
  int n_try = 0;
  for (size_t pi = 0; pi < rows.size(); ++pi) {
    const Json& r = rows[pi];
    const std::string k = r.at("scene").as_str() + " " + r.at("a").as_str() + " " + r.at("b").as_str();
    INFO(k);
    REQUIRE(r.at("pair").as_num() == static_cast<double>(pi));
    REQUIRE(r.at("split").as_str() == "test");
    // The RecommendRun after the enumeration is the bench's: the tries changed nothing it sees.
    CHECK(r.at("out").as_str() == outcome.at(k));
    CHECK(r.at("h").as_str() == hash.at(k));
    CHECK(r.at("out").as_str() == "solved");
    CHECK(r.at("origin").as_str() == origin_want[pi]);
    CHECK(r.at("tray").as_bool(!tray_want[pi]) == tray_want[pi]);
    // Every offset of both ports is listed once.
    CHECK(count_kind(r, 0) == 34);
    for (int side = 0; side < 2; ++side)
      for (int i = 0; i < 17; ++i) CHECK(find_try(r, side, 0, i));
    // Pipes aim at nothing.
    if (!tray_want[pi]) CHECK(count_kind(r, 1) + count_kind(r, 2) == 0);
    // B's pick row is A's pick row: the default solve.
    const Json* pa = find_try(r, 0, 0, static_cast<int>(r.at("pick_a").as_num(-1)));
    const Json* pb = find_try(r, 1, 0, static_cast<int>(r.at("pick_b").as_num(-1)));
    REQUIRE(pa);
    REQUIRE(pb);
    CHECK(pb->at("h").as_str() == pa->at("h").as_str());
    // The committed run is the default solve, or for the aimed retry the both-aimed try.
    const bool aimed = r.at("origin").as_str().rfind("aimed:", 0) == 0;
    const Json* d = aimed ? find_try(r, 2, 2, 0) : pa;
    REQUIRE(d);
    CHECK(d->at("out").as_str() == "solved");
    CHECK(d->at("h").as_str() == r.at("h").as_str());
    CHECK(d->at("S").as_num() == r.at("S").as_num());
    // The hv default exit is the one the retry fixes: over the clip span, so the verifier fails it.
    if (aimed) CHECK(pa->at("out").as_str() == "illegal:C-CLIP");
    for (auto& t : r.at("tries").a) n_try += !t.has("st");
  }
  CHECK(o.extra.at("n_try").as_num() == static_cast<double>(n_try));
}

TEST_CASE("RlEnum refuses a bad payload", "[r1b]") {
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str((std::filesystem::temp_directory_path() / "obrussa_r1b_no_such_dir").string());
  p.o["out"] = Json::str((std::filesystem::temp_directory_path() / "obrussa_r1b_bad.jsonl").string());
  p.o["shard"] = Json::number(0);
  p.o["n_shard"] = Json::number(1);
  CHECK(s.apply("RlEnum", p).code == "BAD_ARG");
  p.o["dir"] = Json::str(std::filesystem::temp_directory_path().string());
  p.o["shard"] = Json::number(1);
  CHECK(s.apply("RlEnum", p).code == "BAD_ARG");
  // A scene the filter names but the directory lacks is a typo, not an empty shard.
  p.o["shard"] = Json::number(0);
  Json only = Json::arr();
  only.a.push_back(Json::str("obrussa_r1b_no_such_scene.obrussa"));
  p.o["scenes"] = only;
  CHECK(s.apply("RlEnum", p).code == "BAD_ARG");
}
