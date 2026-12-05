// Round SI: failed persistence must not replace either the saved document or the live session.
#include "catch_amalgamated.hpp"
#include "obrussa/session.h"
#include "obrussa/store.h"
#include "obrussa/ulid.h"
#include "sqlite3.h"
#include <filesystem>
#include <string>

using namespace obrussa;

namespace {
Session fresh() {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/automotive.v1.json", &err));
  REQUIRE(s.new_document().ok);
  return s;
}

std::string path() {
  return (std::filesystem::temp_directory_path() / ("obrussa_si_" + make_ulid() + ".obrussa")).string();
}

struct Db {
  sqlite3* p = nullptr;
  explicit Db(const std::string& name) { REQUIRE(sqlite3_open(name.c_str(), &p) == SQLITE_OK); }
  ~Db() { sqlite3_close(p); }
  void sql(const std::string& q) {
    INFO(q);
    REQUIRE(sqlite3_exec(p, q.c_str(), nullptr, nullptr, nullptr) == SQLITE_OK);
  }
};

// Include the saved geometry, journal and jobs, not only the document JSON.
std::string rows(Db& db) {
  std::string out;
  for (const char* table : {"meta", "entities", "shapes", "journal", "jobs"}) {
    sqlite3_stmt* st = nullptr;
    const std::string q = std::string("SELECT * FROM ") + table + " ORDER BY 1";
    REQUIRE(sqlite3_prepare_v2(db.p, q.c_str(), -1, &st, nullptr) == SQLITE_OK);
    int rc;
    while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
      for (int i = 0; i < sqlite3_column_count(st); ++i) {
        out += std::to_string(sqlite3_column_type(st, i)) + ":";
        const auto* p = static_cast<const char*>(sqlite3_column_blob(st, i));
        const int n = sqlite3_column_bytes(st, i);
        out += std::to_string(n) + ":";
        if (n) out.append(p, n);
      }
      out += "\n";
    }
    sqlite3_finalize(st);
    REQUIRE(rc == SQLITE_DONE);
  }
  return out;
}

Json file_arg(const std::string& name) {
  Json j = Json::obj();
  j.o["path"] = Json::str(name);
  return j;
}

std::string history(const std::vector<JournalEntry>& entries) {
  std::string out;
  for (const auto& e : entries)
    out += std::to_string(e.seq) + e.cmd_name + e.payload + e.inverse;
  return out;
}
}  // namespace

TEST_CASE("SI failed inserts roll back every saved table and report SAVE", "[si]") {
  const auto table = GENERATE("meta", "entities", "journal", "shapes", "jobs");
  INFO(table);
  auto s = fresh();
  REQUIRE(s.add_box({10, 20, 30}).ok);
  s.jobs.push_back({"old_job", "test", "done", "original"});
  const auto name = path();
  REQUIRE(s.apply("SaveObrussa", file_arg(name)).ok);
  Db db(name);
  const auto before = rows(db);
  db.sql(std::string("CREATE TRIGGER si_fail BEFORE INSERT ON ") + table +
         " BEGIN SELECT RAISE(ABORT, 'SI injected write failure'); END");
  REQUIRE(s.add_box({40, 50, 60}).ok);
  s.jobs.front().log = "changed";
  const auto result = s.apply("SaveObrussa", file_arg(name));
  CHECK_FALSE(result.ok);
  CHECK(result.code == "SAVE");
  CHECK_FALSE(result.error.empty());
  CHECK(rows(db) == before);
}

TEST_CASE("SI locked writer reports failure and preserves saved data", "[si]") {
  auto s = fresh();
  REQUIRE(s.add_box({10, 20, 30}).ok);
  const auto name = path();
  REQUIRE(s.apply("SaveObrussa", file_arg(name)).ok);
  Db db(name);
  const auto before = rows(db);
  db.sql("BEGIN IMMEDIATE");
  REQUIRE(s.add_box({40, 50, 60}).ok);
  const auto result = s.apply("SaveObrussa", file_arg(name));
  CHECK_FALSE(result.ok);
  CHECK(result.code == "SAVE");
  CHECK_FALSE(result.error.empty());
  db.sql("ROLLBACK");
  CHECK(rows(db) == before);
}

TEST_CASE("SI SQL preparation failure is reported", "[si]") {
  auto s = fresh();
  const auto name = path();
  Db db(name);
  db.sql("CREATE TABLE entities(id TEXT PRIMARY KEY, type TEXT)");
  const auto result = s.apply("SaveObrussa", file_arg(name));
  CHECK_FALSE(result.ok);
  CHECK(result.code == "SAVE");
  CHECK_FALSE(result.error.empty());
}

TEST_CASE("SI refused load leaves the live document and history intact", "[si]") {
  auto source = fresh();
  REQUIRE(source.add_box({40, 50, 60}).ok);
  const auto name = path();
  REQUIRE(source.apply("SaveObrussa", file_arg(name)).ok);
  std::string code = "LOAD";
  {
    Db db(name);
    SECTION("invalid document JSON") { db.sql("UPDATE meta SET v='{' WHERE k='document'"); }
    SECTION("unsupported units") {
      source.doc.units = "metres";
      REQUIRE(source.apply("SaveObrussa", file_arg(name)).ok);
      code = "UNITS";
    }
    SECTION("wrong schema") { db.sql("UPDATE meta SET v='-1' WHERE k='schema_ver'"); }
    SECTION("unreadable shapes table") { db.sql("DROP TABLE shapes"); }
  }
  auto live = fresh();
  REQUIRE(live.add_box({10, 20, 30}).ok);
  const auto undone = live.add_box({70, 80, 90});
  REQUIRE(undone.ok);
  REQUIRE(live.undo().ok);
  live.jobs.push_back({"live_job", "test", "done", "keep"});
  live.last_path_hash = "live_path";
  const auto doc = dump_json(live.doc.to_json());
  const auto brep = live.doc.brep;
  std::string tess;
  tess_map_to_bin(live.doc.tess, &tess);
  const auto undo = history(live.undo_stack), redo = history(live.redo_stack);
  const auto result = live.apply("LoadObrussa", file_arg(name));
  CHECK_FALSE(result.ok);
  CHECK(result.code == code);
  CHECK_FALSE(result.error.empty());
  CHECK(dump_json(live.doc.to_json()) == doc);
  CHECK(live.doc.brep == brep);
  std::string after_tess;
  tess_map_to_bin(live.doc.tess, &after_tess);
  CHECK(after_tess == tess);
  CHECK(history(live.undo_stack) == undo);
  CHECK(history(live.redo_stack) == redo);
  CHECK(live.jobs.size() == 1);
  if (live.jobs.size() == 1) CHECK(live.jobs.front().id == "live_job");
  CHECK(live.last_path_hash == "live_path");
  CHECK(live.redo().ok);
  CHECK(live.doc.instances.count(undone.id) == 1);
}

TEST_CASE("SI opening another mm document cannot replay the previous redo", "[si]") {
  auto saved = fresh();
  const auto kept = saved.add_box({40, 50, 60});
  REQUIRE(kept.ok);
  const auto name = path();
  REQUIRE(saved.apply("SaveObrussa", file_arg(name)).ok);
  auto live = fresh();
  const auto foreign = live.add_box({10, 20, 30});
  REQUIRE(foreign.ok);
  REQUIRE(live.undo().ok);
  live.ranker_on = true;
  live.tn_fallback = true;
  live.tn_lanes = 2;
  live.pn_fallback = true;
  REQUIRE(live.apply("LoadObrussa", file_arg(name)).ok);
  const auto result = live.redo();
  CHECK_FALSE(result.ok);
  CHECK(result.code == "EMPTY");
  CHECK(live.doc.instances.count(foreign.id) == 0);
  CHECK(live.doc.instances.count(kept.id) == 1);
  CHECK(live.ranker_on);
  CHECK(live.tn_fallback);
  CHECK(live.tn_lanes == 2);
  CHECK(live.pn_fallback);
  // The loaded document's own persisted undo and subsequent redo still work.
  REQUIRE(live.undo().ok);
  CHECK(live.doc.instances.count(kept.id) == 0);
  REQUIRE(live.redo().ok);
  CHECK(live.doc.instances.count(kept.id) == 1);
}
