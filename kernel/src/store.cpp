#include "obrussa/store.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/json.h"
#include "obrussa/verifier.h"
#include "sqlite3.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace obrussa {
namespace {

struct SqlFailure : std::runtime_error { using std::runtime_error::runtime_error; };

// All statements die before the connection. An unsuccessful transaction is rolled back,
// including a failed COMMIT; cleanup never replaces the original diagnostic.
struct Database {
  sqlite3* p = nullptr;
  Database(const std::string& path, bool readonly = false) {
    const int flags = readonly ? SQLITE_OPEN_READONLY : SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
    if (sqlite3_open_v2(path.c_str(), &p, flags, nullptr) != SQLITE_OK) {
      const std::string message = sqlite3_errmsg(p);
      sqlite3_close(p);
      throw SqlFailure(message);
    }
  }
  Database(const Database&) = delete;
  Database& operator=(const Database&) = delete;
  ~Database() {
    if (!sqlite3_get_autocommit(p)) sqlite3_exec(p, "ROLLBACK", nullptr, nullptr, nullptr);
    sqlite3_close(p);
  }
  void exec(const char* sql) {
    char* em = nullptr;
    if (sqlite3_exec(p, sql, nullptr, nullptr, &em) != SQLITE_OK) {
      const std::string message = em ? em : sqlite3_errmsg(p);
      sqlite3_free(em);
      throw SqlFailure(message);
    }
  }
};

struct Statement {
  sqlite3* db;
  sqlite3_stmt* p = nullptr;
  Statement(Database& owner, const char* sql) : db(owner.p) {
    if (sqlite3_prepare_v2(db, sql, -1, &p, nullptr) != SQLITE_OK) {
      sqlite3_finalize(p);
      throw SqlFailure(sqlite3_errmsg(db));
    }
  }
  Statement(const Statement&) = delete;
  Statement& operator=(const Statement&) = delete;
  ~Statement() { sqlite3_finalize(p); }
  void check(int rc) { if (rc != SQLITE_OK) throw SqlFailure(sqlite3_errmsg(db)); }
  void reset() { check(sqlite3_reset(p)); check(sqlite3_clear_bindings(p)); }
  void text(int i, const std::string& v) { check(sqlite3_bind_text(p, i, v.c_str(), -1, SQLITE_TRANSIENT)); }
  void blob(int i, const std::string& v) {
    check(sqlite3_bind_blob(p, i, v.data(), static_cast<int>(v.size()), SQLITE_TRANSIENT));
  }
  void integer(int i, sqlite3_int64 v) { check(sqlite3_bind_int64(p, i, v)); }
  void null(int i) { check(sqlite3_bind_null(p, i)); }
  void done() { if (sqlite3_step(p) != SQLITE_DONE) throw SqlFailure(sqlite3_errmsg(db)); }
  bool row() {
    const int rc = sqlite3_step(p);
    if (rc == SQLITE_ROW) return true;
    if (rc != SQLITE_DONE) throw SqlFailure(sqlite3_errmsg(db));
    return false;
  }
  std::string text(int i) const {
    const char* value = reinterpret_cast<const char*>(sqlite3_column_text(p, i));
    return value ? value : "";
  }
};

std::string lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

void scale_doc_mm(Document* d, double k) {
  if (!d || std::abs(k - 1.0) < 1e-15) return;
  for (auto& kv : d->bodies) {
    kv.second.box_size = kv.second.box_size * k;
    kv.second.cyl_r *= k;
    kv.second.brep_at.t = kv.second.brep_at.t * k;
  }
  for (auto& kv : d->instances) kv.second.xform.t = kv.second.xform.t * k;
  for (auto& kv : d->ports) kv.second.p_local = kv.second.p_local * k;
  for (auto& kv : d->specs) {
    kv.second.od_mm *= k;
    kv.second.id_mm *= k;
    kv.second.r_min_mm *= k;
  }
  for (auto& kv : d->segments) {
    kv.second.a = kv.second.a * k;
    kv.second.b = kv.second.b * k;
    kv.second.radius *= k;
    kv.second.arc_center = kv.second.arc_center * k;
  }
  for (auto& kv : d->tess)
    for (float& x : kv.second.xyz) x = static_cast<float>(static_cast<double>(x) * k);
  for (auto& kv : d->brep) scale_brep_blob(&kv.second, k);
}

}  // namespace

bool save_obrussa(const Session& s, const std::string& path, std::string* err) {
  if (err) err->clear();
  try {
    Database db(path);
    db.exec("PRAGMA journal_mode=WAL;");
    db.exec("PRAGMA synchronous=NORMAL;");
    db.exec("BEGIN IMMEDIATE;");
    db.exec("CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);"
            "CREATE TABLE IF NOT EXISTS entities(id TEXT PRIMARY KEY, type TEXT, json TEXT);"
            "CREATE TABLE IF NOT EXISTS shapes(id TEXT PRIMARY KEY, brep BLOB, tess BLOB, tess_rev INTEGER);"
            "CREATE TABLE IF NOT EXISTS journal(seq INTEGER PRIMARY KEY, cmd_name TEXT, payload TEXT, inverse TEXT, brep TEXT);"
            "CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT, status TEXT, log TEXT);");
    bool has_brep = false;
    {
      Statement columns(db, "PRAGMA table_info(journal)");
      while (columns.row()) if (columns.text(1) == "brep") has_brep = true;
    }
    if (!has_brep) db.exec("ALTER TABLE journal ADD COLUMN brep TEXT;");
    db.exec("DELETE FROM meta; DELETE FROM entities; DELETE FROM journal; DELETE FROM shapes; DELETE FROM jobs;");

    Statement meta(db, "INSERT INTO meta(k,v) VALUES(?,?);");
    auto put_meta = [&](const char* k, const std::string& v) {
      meta.reset();
      meta.text(1, k);
      meta.text(2, v);
      meta.done();
    };
    put_meta("schema_ver", std::to_string(s.doc.schema_ver));
    put_meta("verifier_ver", std::to_string(kVerifierVer));
    put_meta("pack_id", s.doc.rule_pack_id);
    put_meta("pack_hash", s.doc.rule_pack_hash);
    put_meta("units", s.doc.units);
    put_meta("created", s.doc.created);
    put_meta("journal_seq", std::to_string(s.doc.journal_seq));
    put_meta("document", dump_json(s.doc.to_json()));
    Json pack_meta = Json::obj();
    pack_meta.o["id"] = Json::str(s.pack.id);
    pack_meta.o["hash"] = Json::str(s.pack.hash);
    put_meta("pack_json", dump_json(pack_meta));

    Statement journal(db, "INSERT INTO journal(seq,cmd_name,payload,inverse) VALUES(?,?,?,?);");
    for (auto& e : s.undo_stack) {
      journal.reset();
      journal.integer(1, static_cast<sqlite3_int64>(e.seq));
      journal.text(2, e.cmd_name);
      journal.text(3, e.payload);
      journal.text(4, e.inverse);
      journal.done();
    }
    Statement entity(db, "INSERT INTO entities(id,type,json) VALUES(?,?,?);");
    entity.text(1, "document");
    entity.text(2, "Document");
    entity.text(3, dump_json(s.doc.to_json()));
    entity.done();

    Statement shape(db, "INSERT INTO shapes(id,brep,tess,tess_rev) VALUES(?,?,?,?);");
    auto bind_tess = [&](const std::string& id) {
      auto tit = s.doc.tess.find(id);
      if (tit == s.doc.tess.end() || tit->second.xyz.empty()) {
        shape.null(3);
        return;
      }
      std::unordered_map<std::string, TessMesh> one{{id, tit->second}};
      std::string tes1;
      tess_map_to_bin(one, &tes1);
      shape.blob(3, tes1);
    };
    std::unordered_set<std::string> wrote;
    for (auto& kv : s.doc.brep) {
      shape.reset();
      shape.text(1, kv.first);
      shape.blob(2, persist_brep_blob(kv.second));
      bind_tess(kv.first);
      auto bit = s.doc.bodies.find(kv.first);
      shape.integer(4, bit == s.doc.bodies.end() ? 0 : bit->second.tess_rev);
      shape.done();
      wrote.insert(kv.first);
    }
    for (auto& e : s.undo_stack) {
      for (auto& kv : e.brep) {
        shape.reset();
        shape.text(1, std::string("_j/") + std::to_string(e.seq) + "/" + kv.first);
        shape.blob(2, persist_brep_blob(kv.second));
        shape.null(3);
        shape.integer(4, 0);
        shape.done();
      }
    }
    for (auto& kv : s.doc.tess) {
      if (wrote.count(kv.first) || kv.second.xyz.empty()) continue;
      shape.reset();
      shape.text(1, kv.first);
      shape.null(2);
      bind_tess(kv.first);
      shape.integer(4, 0);
      shape.done();
    }
    Statement jobs(db, "INSERT INTO jobs(id,kind,status,log) VALUES(?,?,?,?);");
    for (auto& j : s.jobs) {
      jobs.reset();
      jobs.text(1, j.id);
      jobs.text(2, j.kind);
      jobs.text(3, j.status);
      jobs.text(4, j.log);
      jobs.done();
    }
    db.exec("COMMIT;");
    return true;
  } catch (const SqlFailure& e) {
    if (err) *err = e.what();
    return false;
  }
}

bool load_obrussa(Session* destination, const std::string& path, std::string* err, bool rebuild_tess) {
  if (err) err->clear();
  // Parse, load geometry and apply compatibility rules without touching the live session.
  // Only document-owned persisted state is exchanged; runtime solver settings stay put.
  Session loaded;
  loaded.pack = destination->pack;
  loaded.pack_file = destination->pack_file;
  Session* s = &loaded;
  try {
    Database db(path, true);
    db.exec("BEGIN;");
    auto meta = [&](const char* key) {
      Statement st(db, "SELECT v FROM meta WHERE k=?;");
      st.text(1, key);
      return st.row() ? st.text(0) : std::string{};
    };
    if (meta("schema_ver") != std::to_string(kSchemaVer)) {
      if (err) *err = "schema_ver mismatch; no migrator";
      return false;
    }
    std::string perr;
    s->doc = Document::from_json(parse_json(meta("document"), &perr), &perr);
    if (!perr.empty()) {
      if (err) *err = perr;
      return false;
    }
    std::unordered_map<uint64_t, std::unordered_map<std::string, std::string>> jbrep;
    Statement shapes(db, "SELECT id,brep,tess FROM shapes;");
    while (shapes.row()) {
      const std::string id = shapes.text(0);
      const void* blob = sqlite3_column_blob(shapes.p, 1);
      const int n = sqlite3_column_bytes(shapes.p, 1);
      if (id.rfind("_j/", 0) == 0) {
        const auto slash = id.find('/', 3);
        if (slash != std::string::npos && blob && n > 0) {
          uint64_t seq = 0;
          try { seq = std::stoull(id.substr(3, slash - 3)); }
          catch (...) { continue; }
          jbrep[seq][id.substr(slash + 1)] = std::string(static_cast<const char*>(blob), n);
        }
        continue;
      }
      if (!id.empty() && blob && n > 0)
        s->doc.brep[id] = std::string(static_cast<const char*>(blob), n);
      const void* tblob = sqlite3_column_blob(shapes.p, 2);
      const int tn = sqlite3_column_bytes(shapes.p, 2);
      if (!id.empty() && tblob && tn > 0) {
        Document tmp;
        std::string terr;
        if (tess_map_from_bin(&tmp, std::string_view(static_cast<const char*>(tblob), tn), &terr))
          for (auto& kv : tmp.tess) s->doc.tess[kv.first] = std::move(kv.second);
      }
    }
    if (s->doc.created.empty()) s->doc.created = meta("created");
    // BRep history lives in shapes. Selecting the four common columns also accepts old journals.
    Statement journal(db, "SELECT seq,cmd_name,payload,inverse FROM journal ORDER BY seq;");
    while (journal.row()) {
      JournalEntry e;
      e.seq = static_cast<uint64_t>(sqlite3_column_int64(journal.p, 0));
      e.cmd_name = journal.text(1);
      e.payload = journal.text(2);
      e.inverse = journal.text(3);
      auto it = jbrep.find(e.seq);
      if (it != jbrep.end()) e.brep = std::move(it->second);
      s->undo_stack.push_back(std::move(e));
    }
    Statement jobs(db, "SELECT id,kind,status,log FROM jobs;");
    while (jobs.row()) s->jobs.push_back({jobs.text(0), jobs.text(1), jobs.text(2), jobs.text(3)});
    const std::string verifier_ver = meta("verifier_ver");
    db.exec("COMMIT;");
    const auto u = lower_ascii(s->doc.units);
    if (u == "inch" || u == "in" || u == "inches") {
      scale_doc_mm(&s->doc, 25.4);
      s->doc.units = "mm";
      s->undo_stack.clear();
    } else if (!u.empty() && u != "mm" && u != "millimeter" && u != "millimetre") {
      if (err) *err = "UNITS";
      return false;
    } else {
      s->doc.units = "mm";
    }
    if (rebuild_tess) rebuild_display_tess(&s->doc, s->pack, false);
    else ensure_display_tess(&s->doc, s->pack);
    // Use the named pack, not whichever pack was active before opening the file.
    std::string want_hash = s->pack.hash;
    if (!s->doc.rule_pack_id.empty() && s->doc.rule_pack_id != s->pack.id) {
      std::string perr;
      const RulePack named = RulePack::load_file(s->pack_path_of(s->doc.rule_pack_id), &perr);
      if (perr.empty() && !named.hash.empty()) want_hash = named.hash;
    }
    const bool pack_bad = !want_hash.empty() && !s->doc.rule_pack_hash.empty() && want_hash != s->doc.rule_pack_hash;
    const bool ver_bad = verifier_ver != std::to_string(kVerifierVer);
    if (pack_bad || ver_bad)
      for (auto& kv : s->doc.runs)
        if (kv.second.status == RunStatus::verified) kv.second.status = RunStatus::stale;

    destination->doc = std::move(s->doc);
    destination->undo_stack = std::move(s->undo_stack);
    destination->jobs = std::move(s->jobs);
    destination->redo_stack.clear();
    return true;
  } catch (const SqlFailure& e) {
    if (err) *err = e.what();
    return false;
  }
}

}  // namespace obrussa
