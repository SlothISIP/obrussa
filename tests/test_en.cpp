// Round EN guards: what must not move when the program's words change language.
//  - the shape of every demo scene (the detail rules pick parts by words in their names)
//  - the hash of every rule pack (stored documents carry it; a run under another hash turns stale)
#include "catch_amalgamated.hpp"
#include "obrussa/document.h"
#include "obrussa/json.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/rule_pack.h"
#include "obrussa/session.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace obrussa;

namespace {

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

std::string pack_file(const std::string& id) { return std::string(OBRUSSA_PACKS_DIR) + "/" + id + ".json"; }

std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void spit(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << bytes;
}

Session fresh() {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(pack_file("automotive.v1"), &err));
  REQUIRE(err.empty());
  s.new_document();
  return s;
}

// The boxes of every instance, to 0.01 mm, sorted: names, ids and order play no part.
struct Shape {
  int n = 0;
  std::string hash;
};
Shape shape_of(const char* kind, bool ui) {
  const auto step = (std::filesystem::temp_directory_path() /
                     ("obrussa_en_" + std::string(kind) + (ui ? "_ui" : "_g11") + ".step"))
                        .string();
  std::string err;
  REQUIRE(write_demo_scene_step(step, kind, &err, 0, ui));
  Session s = fresh();
  Json j = Json::obj();
  j.o["path"] = Json::str(step);
  const auto o = s.apply("ImportStep", j);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  std::vector<std::string> rows;
  for (const auto& kv : s.doc.instances) {
    const Aabb bb = instance_aabb(s.doc, kv.second);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%.2f %.2f %.2f %.2f %.2f %.2f", bb.mn.x + 0.0, bb.mn.y + 0.0, bb.mn.z + 0.0,
                  bb.mx.x + 0.0, bb.mx.y + 0.0, bb.mx.z + 0.0);
    rows.push_back(buf);
  }
  std::sort(rows.begin(), rows.end());
  std::string all;
  for (const auto& r : rows) all += r + "\n";
  Shape sh;
  sh.n = static_cast<int>(rows.size());
  sh.hash = fnv1a_hex(all);
  return sh;
}

struct ShapePin {
  const char* kind;
  int n_g11;
  const char* h_g11;
  int n_ui;
  const char* h_ui;
};
// Written from this test's own output before any name changed.
const ShapePin kShape[] = {
    {"demo", 124, "b5e6c8493f679005", 464, "59d0674d0077e933"},
    {"ship_tanker", 35, "cb95d6eab6ded3ca", 108, "d82e0624552c432c"},
    {"ship_ferry", 51, "59b2242907f94c45", 93, "1366bd3810460428"},
    {"ship_workboat", 14, "4658bc11eb7183bf", 89, "12bc43e20588a8a5"},
    {"ship_naval", 23, "59a918fd9cb7830c", 116, "ebf09dcaee5af2c2"},
    {"car_sedan", 17, "1ccc0eda183a2a77", 68, "fa646f57321557bd"},
    {"car_ev", 20, "5d449ebb7195ebe", 62, "1c3af3d461016847"},
    {"car_truck", 19, "da8ef44bbdf16662", 84, "e546abbcd1b34642"},
    {"car_bus", 29, "aed0da495b08401c", 165, "4616c14de1b78460"},
    {"bld_house", 18, "e06f5f9308594aee", 93, "5c640a4aeeca7192"},
    {"bld_apt", 29, "c7f23ca3f97a56bb", 187, "a25243377d2461e3"},
    {"bld_factory", 24, "5e381fae150a4a93", 180, "5ec11af6240f2e8b"},
    {"bld_office", 24, "29dbb8f217ed3d86", 159, "2eb6fd313990fa60"},
};

struct PackPin {
  const char* id;
  const char* hash;
};
// RulePack::load_file's hash of each pack before its notes changed, as this test printed it.
const PackPin kPack[] = {
    {"automotive.v1", "645a2884d1389368"},
    {"marine.v1", "cf955a46bb80c103"},
    {"marine.dnv.v1", "b17acb149987558d"},
    {"strict.v1", "c6348264b6f82967"},
};

}  // namespace

TEST_CASE("EN demo scene shapes do not depend on the names", "[en]") {
  if (!require_occt("EN demo scene shapes do not depend on the names")) return;
  int bad = 0;
  for (int i = 0; i < demo_scene_count(); ++i) {
    const char* kind = demo_scene_at(i).kind;
    const Shape g = shape_of(kind, false);
    const Shape u = shape_of(kind, true);
    std::printf("    {\"%s\", %d, \"%s\", %d, \"%s\"},\n", kind, g.n, g.hash.c_str(), u.n, u.hash.c_str());
    const ShapePin* pin = nullptr;
    for (const auto& p : kShape)
      if (std::string(p.kind) == kind) pin = &p;
    INFO(kind);
    CHECK(pin != nullptr);
    if (!pin) {
      ++bad;
      continue;
    }
    CHECK(g.n == pin->n_g11);
    CHECK(g.hash == pin->h_g11);
    CHECK(u.n == pin->n_ui);
    CHECK(u.hash == pin->h_ui);
    if (g.n != pin->n_g11 || g.hash != pin->h_g11 || u.n != pin->n_ui || u.hash != pin->h_ui) ++bad;
  }
  CHECK(static_cast<int>(sizeof(kShape) / sizeof(kShape[0])) == demo_scene_count());
  if (bad) FAIL(bad << " demo scenes changed shape");
}

TEST_CASE("EN a pack keeps the hash stored documents carry", "[en][pack]") {
  for (const auto& p : kPack) {
    std::string err;
    const RulePack rp = RulePack::load_file(pack_file(p.id), &err);
    INFO(p.id);
    REQUIRE(err.empty());
    std::printf("    {\"%s\", \"%s\"},\n", p.id, rp.hash.c_str());
    CHECK(rp.hash == p.hash);

    // The pack names the edition whose numbers it holds: the hash above, and the fnv of the pack without its
    // notes as dump_json writes it. While the numbers are the edition's, the hash is the edition's.
    std::string perr;
    const Json j = parse_json(slurp(pack_file(p.id)), &perr);
    REQUIRE(perr.empty());
    Json rules = j;
    rules.o.erase("note");
    rules.o.erase("sources");
    rules.o.erase("edition");
    const std::string digest = fnv1a_hex(dump_json(rules));
    std::printf("    edition %s hash %s rules %s\n", p.id, rp.hash.c_str(), digest.c_str());
    CHECK(j.at("edition").at("hash").as_str() == p.hash);
    CHECK(j.at("edition").at("rules").as_str() == digest);

    const auto tmp = (std::filesystem::temp_directory_path() / ("obrussa_en_" + std::string(p.id) + ".json")).string();
    auto hash_of = [&](const Json& pack) {
      spit(tmp, dump_json(pack));
      std::string e;
      const RulePack r = RulePack::load_file(tmp, &e);
      REQUIRE(e.empty());
      return r.hash;
    };
    // Reworded notes: the same hash.
    Json reworded = j;
    reworded.o["note"] = Json::str("the same numbers, said in other words");
    reworded.o["sources"] = Json::obj();
    CHECK(hash_of(reworded) == p.hash);
    // One number changed: the hash of the bytes, never the edition's.
    Json moved = j;
    moved.o["redundancy_sep_mm"] = Json::number(j.at("redundancy_sep_mm").as_num(0) + 1);
    CHECK(hash_of(moved) != p.hash);
    CHECK(hash_of(moved) == fnv1a_hex(dump_json(moved)));
    // No edition, or an edition that names other numbers: the hash of the bytes.
    Json bare = j;
    bare.o.erase("edition");
    CHECK(hash_of(bare) == fnv1a_hex(dump_json(bare)));
    Json wrong = j;
    wrong.o["edition"] = Json::obj();
    wrong.o["edition"].o["hash"] = Json::str(p.hash);
    wrong.o["edition"].o["rules"] = Json::str("0");
    CHECK(hash_of(wrong) == fnv1a_hex(dump_json(wrong)));
  }
}
