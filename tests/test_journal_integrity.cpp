// Round SI2: retained history keeps unique identities across document replacement and replay.
#include "catch_amalgamated.hpp"
#include "obrussa/session.h"
#include "obrussa/store.h"
#include "obrussa/ulid.h"
#include "sqlite3.h"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

using namespace obrussa;
namespace {
std::string pack_path() { return std::string(OBRUSSA_PACKS_DIR) + "/automotive.v1.json"; }
Session fresh() {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(pack_path(), &err));
  REQUIRE(s.new_document().ok);
  return s;
}
std::string temp_file(const char* suffix) {
  return (std::filesystem::temp_directory_path() / ("obrussa_si2_" + make_ulid() + suffix)).string();
}
Json file_arg(const std::string& p) {
  Json j = Json::obj(); j.o["path"] = Json::str(p); return j;
}
std::string read_text(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  REQUIRE(f);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
void unique_history(const Session& s) {
  std::set<uint64_t> ids;
  uint64_t previous = 0;
  for (const auto& e : s.undo_stack) {
    CHECK(e.seq > previous);
    CHECK(ids.insert(e.seq).second);
    previous = e.seq;
  }
  for (const auto& e : s.redo_stack) CHECK(ids.insert(e.seq).second);
}
Session roundtrip(Session& s) {
  const auto p = temp_file(".obrussa");
  const auto saved = s.apply("SaveObrussa", file_arg(p));
  INFO(saved.error);
  REQUIRE(saved.ok);
  auto loaded = fresh();
  REQUIRE(loaded.apply("LoadObrussa", file_arg(p)).ok);
  REQUIRE(loaded.undo_stack.size() == s.undo_stack.size());
  for (size_t i = 0; i < s.undo_stack.size(); ++i) {
    CHECK(loaded.undo_stack[i].seq == s.undo_stack[i].seq);
    CHECK(loaded.undo_stack[i].payload == s.undo_stack[i].payload);
    CHECK(loaded.undo_stack[i].inverse == s.undo_stack[i].inverse);
  }
  return loaded;
}
}

TEST_CASE("SI2 repeated NewDocument saves all history and its geometry", "[si2]") {
  auto s = fresh();
  const auto box = s.add_box({10, 20, 30});
  REQUIRE(box.ok);
  const auto body = box.extra.at("body_id").as_str();
  const auto issued = s.doc.journal_seq;
  REQUIRE(s.new_document().ok);
  CHECK(s.doc.journal_seq > issued);
  unique_history(s);
  auto loaded = roundtrip(s);
  CHECK(loaded.doc.instances.empty());
  REQUIRE(loaded.undo().ok);
  CHECK(loaded.doc.instances.count(box.id) == 1);
  CHECK(loaded.doc.brep.count(body) == 1);
  REQUIRE(loaded.redo().ok);
  CHECK(loaded.doc.instances.empty());
}

TEST_CASE("SI2 replay and branching never reuse retained journal keys", "[si2]") {
  auto s = fresh();
  REQUIRE(s.add_box({10, 20, 30}).ok);
  REQUIRE(s.new_document().ok);
  const auto issued = s.doc.journal_seq;
  REQUIRE(s.undo().ok);
  REQUIRE(s.redo().ok);
  CHECK(s.doc.journal_seq == issued);
  REQUIRE(s.add_box({40, 50, 60}).ok);
  const auto branch = s.doc.journal_seq;
  REQUIRE(s.undo().ok);
  REQUIRE(s.undo().ok);
  REQUIRE(s.add_box({70, 80, 90}).ok);
  CHECK(s.doc.journal_seq > branch);
  CHECK(s.redo_stack.empty());
  unique_history(s);
  auto loaded = roundtrip(s);
  CHECK(loaded.doc.instances.size() == s.doc.instances.size());
}

TEST_CASE("SI2 a restored document counter cannot collide with retained history", "[si2]") {
  auto s = fresh();
  REQUIRE(s.add_box({10, 20, 30}).ok);
  const auto snapshot = s.doc;
  REQUIRE(s.add_box({40, 50, 60}).ok);
  REQUIRE(s.add_box({70, 80, 90}).ok);
  const auto issued = s.doc.journal_seq;
  SECTION("history retained in undo") { s.doc = snapshot; }
  SECTION("latest entries retained in redo") {
    REQUIRE(s.undo().ok);
    REQUIRE(s.undo().ok);
    s.doc = snapshot;
  }
  REQUIRE(s.add_box({100, 110, 120}).ok);
  CHECK(s.doc.journal_seq > issued);
  unique_history(s);
  roundtrip(s);
}

TEST_CASE("SI2 NewDocument preserves the saved high water mark after undo", "[si2]") {
  auto s = fresh();
  for (int i = 0; i < 3; ++i) REQUIRE(s.add_box({10, 20, 30}).ok);
  const auto issued = s.doc.journal_seq;
  REQUIRE(s.undo().ok);
  REQUIRE(s.undo().ok);
  auto loaded = roundtrip(s);
  REQUIRE(loaded.redo_stack.empty());
  REQUIRE(loaded.doc.journal_seq == issued);
  REQUIRE(loaded.new_document().ok);
  CHECK(loaded.doc.journal_seq > issued);
  unique_history(loaded);
  roundtrip(loaded);
}

TEST_CASE("SI2 tray baseline evaluation leaves no phantom history or candidates", "[si2]") {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &err));
  const auto dir = temp_file("_tn");
  REQUIRE(std::filesystem::create_directories(dir));
  const auto scene = (std::filesystem::path(dir) / "tn_f1_s003.obrussa").string();
  Json gen = Json::obj();
  gen.o["family"] = Json::number(1); gen.o["seed"] = Json::number(3);
  gen.o["n_tray"] = Json::number(12); gen.o["out"] = Json::str(scene);
  gen.o["split"] = Json::str("test");
  const auto made = s.apply("GenTrayNet", gen);
  INFO(made.code << " " << made.error);
  REQUIRE(made.ok);
  Session original = s;
  REQUIRE(load_obrussa(&original, scene, &err));
  const auto output = (std::filesystem::path(dir) / "rows.jsonl").string();
  Json p = Json::obj();
  p.o["out"] = Json::str(output); p.o["base"] = Json::boolean(true);
  std::string command;
  SECTION("Enum") {
    command = "TrayNetEnum";
    p.o["dir"] = Json::str(dir); p.o["k"] = Json::number(1);
    p.o["max_pair"] = Json::number(2);
  }
  SECTION("Eval") {
    command = "TrayNetEval";
    p.o["path"] = Json::str(scene);
    Json items = Json::arr();
    for (int i = 0; i < 2; ++i) {
      Json item = Json::obj(); item.o["pair"] = Json::number(i);
      item.o["seqs"] = Json::arr(); items.a.push_back(std::move(item));
    }
    p.o["items"] = std::move(items);
  }
  const auto evaluated = s.apply(command, p);
  INFO(evaluated.code << " " << evaluated.error);
  REQUIRE(evaluated.ok);
  std::ifstream rows(output);
  std::string line;
  int solved = 0;
  while (std::getline(rows, line)) {
    const auto row = parse_json(line, &err);
    REQUIRE(err.empty());
    if (row.at("base").at("out").as_str() == "solved") ++solved;
  }
  REQUIRE(solved > 0);  // The baseline must actually commit a run to expose the old leak.
  CHECK(dump_json(s.doc.to_json()) == dump_json(original.doc.to_json()));
  CHECK(s.last_cand_run == original.last_cand_run);
  CHECK(s.last_cands.size() == original.last_cands.size());
  CHECK(s.redo_stack.empty());
  REQUIRE(s.undo_stack.size() == original.undo_stack.size());
  for (size_t i = 0; i < s.undo_stack.size(); ++i) {
    CHECK(s.undo_stack[i].seq == original.undo_stack[i].seq);
    CHECK(s.undo_stack[i].payload == original.undo_stack[i].payload);
    CHECK(s.undo_stack[i].inverse == original.undo_stack[i].inverse);
  }
  roundtrip(s);
}

TEST_CASE("SI2 IPC refuses a locked snapshot before starting the solver and recovers", "[si2]") {
#if defined(_WIN32) && defined(OBRUSSA_KERNEL_EXE)
  auto s = fresh();
  Spec spec;
  spec.od_mm = 6; spec.r_min_mm = 33;
  spec.sys = SystemKind::lv_signal; spec.solver = SolverKind::cable;
  const auto sid = s.add_spec(spec);
  REQUIRE(sid.ok);
  Port a, b;
  a.spec_id = b.spec_id = sid.id;
  a.sys = b.sys = spec.sys;
  a.p_local = {0, 0, 0}; b.p_local = {400, 0, 0};
  a.axis_local = {1, 0, 0}; b.axis_local = {-1, 0, 0};
  const auto pa = s.define_port(a), pb = s.define_port(b);
  REQUIRE(pa.ok); REQUIRE(pb.ok);
  const auto source = temp_file(".obrussa");
  REQUIRE(s.apply("SaveObrussa", file_arg(source)).ok);
  const auto port_file = temp_file(".port");
  const std::string command = std::string("\"") + OBRUSSA_KERNEL_EXE + "\" --port 0 --port-file \"" +
                              port_file + "\" --pack \"" + pack_path() + "\"";
  std::vector<char> buffer(command.begin(), command.end()); buffer.push_back(0);
  STARTUPINFOA startup{}; startup.cb = sizeof(startup);
  PROCESS_INFORMATION process{};
  REQUIRE(CreateProcessA(nullptr, buffer.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                         nullptr, nullptr, &startup, &process));
  CloseHandle(process.hThread);
  struct ServerGuard {
    HANDLE handle;
    ~ServerGuard() {
      if (WaitForSingleObject(handle, 1000) == WAIT_TIMEOUT) {
        TerminateProcess(handle, 1); WaitForSingleObject(handle, 3000);
      }
      CloseHandle(handle);
    }
  } server{process.hProcess};
  uint16_t port = 0;
  for (int i = 0; i < 200 && !port; ++i) {
    std::ifstream f(port_file); unsigned value = 0;
    if (f >> value && value > 0 && value < 65536) port = static_cast<uint16_t>(value);
    else Sleep(20);
  }
  REQUIRE(port != 0);
  IpcClient cli;
  std::string err;
  REQUIRE(cli.connect_local(port, &err));
  REQUIRE(cli.call("LoadObrussa", file_arg(source)).ok);
  const auto before = dump_json(cli.call("DumpDoc").extra.at("doc"));
  char temp[MAX_PATH]; REQUIRE(GetTempPathA(MAX_PATH, temp) > 0);
  const auto pid = std::to_string(process.dwProcessId);
  const std::string snapshot = std::string(temp) + "obrussa_solve_" + pid + ".obrussa";
  const std::string input = std::string(temp) + "obrussa_solve_in_" + pid + ".json";
  const std::string output = std::string(temp) + "obrussa_solve_out_" + pid + ".json";
  const std::string cancel = std::string(temp) + "obrussa_solve_in_" + pid + ".json.cancel";
  const std::string marker = "SI2: no worker may consume or replace this file";
  { std::ofstream f(input, std::ios::binary); f << marker; REQUIRE(f.good()); }
  { std::ofstream f(output, std::ios::binary); f << marker; REQUIRE(f.good()); }
  // A valid old snapshot makes the old server wrongly continue and solve after its failed save.
  REQUIRE(save_obrussa(s, snapshot, &err));
  sqlite3* db = nullptr;
  REQUIRE(sqlite3_open(snapshot.c_str(), &db) == SQLITE_OK);
  struct DbGuard { sqlite3* db; ~DbGuard() { sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr); sqlite3_close(db); } } lock{db};
  REQUIRE(sqlite3_exec(db, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr) == SQLITE_OK);
  Json rec = Json::obj();
  rec.o["a_port"] = Json::str(pa.id); rec.o["b_port"] = Json::str(pb.id); rec.o["spec_id"] = Json::str(sid.id);
  const auto rejected = cli.call("RecommendRun", rec);
  CHECK_FALSE(rejected.ok);
  CHECK(rejected.code == "SAVE");
  CHECK_FALSE(rejected.error.empty());
  CHECK_FALSE(rejected.extra.has("worker_pid"));
  CHECK(read_text(input) == marker);
  CHECK(read_text(output) == marker);
  CHECK(dump_json(cli.call("DumpDoc").extra.at("doc")) == before);
  REQUIRE(cli.call("Cancel").ok);
  CHECK_FALSE(std::filesystem::exists(cancel));
  REQUIRE(sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr) == SQLITE_OK);
  const auto recovered = cli.call("RecommendRun", rec);
  INFO(recovered.code << " " << recovered.error);
  CHECK(recovered.ok);
  CHECK(recovered.extra.at("worker_pid").as_num() > 0);
  REQUIRE(cli.call("Quit").ok);
#else
  SKIP("Windows IPC required");
#endif
}
