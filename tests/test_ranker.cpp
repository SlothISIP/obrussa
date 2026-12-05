#include "catch_amalgamated.hpp"
#include "obrussa/document.h"
#include "obrussa/ipc.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/ranker.h"
#include "obrussa/rule_pack.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/store.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace obrussa;

namespace {

#ifdef _WIN32
// The server a test spawns ends with the test, also when a REQUIRE fails before its Quit (test_golden.cpp).
struct ServerGuard {
  HANDLE h;
  ~ServerGuard() {
    if (WaitForSingleObject(h, 0) == WAIT_TIMEOUT) TerminateProcess(h, 1);
    CloseHandle(h);
  }
};
#endif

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

// One v2 corpus scene alone in a fresh directory: the generator is deterministic (test_rl_env.cpp).
std::filesystem::path scene_dir(const char* name, const char* kind, int seed, const std::string& file) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);
  auto s = fresh();
  Json p = Json::obj();
  p.o["kind"] = Json::str(kind);
  p.o["seed"] = Json::number(seed);
  p.o["out_path"] = Json::str((dir / file).string());
  p.o["gen_ver"] = Json::number(2);
  auto o = s.apply("GenScene", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
  return dir;
}

// car_ev_08: its hv pair takes the aimed retry, its signal pair does not, and its two pipes have no
// tray to aim at. car_ev is a test kind, so these tests only check features and bookkeeping: no
// assertion depends on what the trained ranker picks there (docs/rl-order.md §12.10).
std::filesystem::path ev08_dir(const char* name) { return scene_dir(name, "car_ev", 8, "car_ev_08.obrussa"); }

// Two train-kind scenes (bench/split.v1.json) where the shipped model fires on p2 p3 and decides both
// ways; ranker.py predict --split train lists them (docs/orders/rl-ranker-order.md §2). Its top choices there
// are offsets with the same features, so the enumeration order picks one (docs/rl-order.md §12.10): in
// bld_apt_00 that choice scores no lower than the run it would replace, in bld_apt_01 9.125 lower.
constexpr const char* kWorseFile = "bld_apt_00.obrussa";
constexpr const char* kTakeFile = "bld_apt_01.obrussa";
constexpr double kTakeGain = 9.125;
std::filesystem::path worse_dir(const char* name) { return scene_dir(name, "bld_apt", 0, kWorseFile); }
std::filesystem::path take_dir(const char* name) { return scene_dir(name, "bld_apt", 1, kTakeFile); }

// The scene and its pack, the way BenchCorpus loads them.
void load_scene(Session* s, const std::filesystem::path& path) {
  std::string err;
  INFO(path.string() << " " << err);
  REQUIRE(load_obrussa(s, path.string(), &err));
  if (!s->doc.rule_pack_id.empty()) {
    std::string perr;
    REQUIRE(s->load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + s->doc.rule_pack_id + ".json", &perr));
  }
}

struct PairRef {
  std::string a, b, spec;
  uint64_t seed = 0;
};

std::vector<PairRef> pairs_of(const std::filesystem::path& path) {
  std::ifstream f(path.string() + ".pairs.json", std::ios::binary);
  REQUIRE(f);
  std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string err;
  const Json side = parse_json(raw, &err);
  REQUIRE(err.empty());
  std::vector<PairRef> out;
  for (auto& e : side.at("pairs").a)
    out.push_back({e.at("a").as_str(), e.at("b").as_str(), e.at("spec_id").as_str(),
                   static_cast<uint64_t>(e.at("seed").as_num(0))});
  return out;
}

// A session on the scene with the ranker set on or off.
Session ranked_session(const std::filesystem::path& path, bool on) {
  auto s = fresh();
  load_scene(&s, path);
  Json p = Json::obj();
  p.o["on"] = Json::boolean(on);
  const auto sr = s.apply("SetRanker", p);
  REQUIRE(sr.ok);
  CHECK(sr.extra.at("on").as_bool(!on) == on);
  CHECK(sr.extra.at("id").as_str() == ranker_id());
  return s;
}

// The recommends the bench makes, in its order: each pair's baseline sketch stays in the document
// before the pair's recommend (bench_corpus), so the ranker sees what the bench and RlEnum saw.
std::vector<CmdOut> bench_recommends(Session* s, const std::vector<PairRef>& pairs) {
  std::vector<CmdOut> out;
  for (auto& pr : pairs) {
    s->baseline_run(pr.a, pr.b, pr.spec);
    out.push_back(s->recommend_run(pr.a, pr.b, pr.spec, pr.seed));
  }
  return out;
}

RankOut rank_pass(Session& s, const PairRef& pr) {
  RankOut rk;
  solve_candidates(s.doc, s.pack, s.doc.ports.at(pr.a), s.doc.ports.at(pr.b), s.doc.specs.at(pr.spec),
                   pr.seed, &rk);
  return rk;
}

Json read_json(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  REQUIRE(f);
  std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string err;
  Json j = parse_json(raw, &err);
  INFO(path << " " << err);
  REQUIRE(err.empty());
  return j;
}

// Every run object of a Document::to_json, whichever container dump_map writes.
std::vector<Json*> run_objs(Json* doc) {
  std::vector<Json*> out;
  Json& runs = doc->o["runs"];
  if (runs.kind == Json::OBJ)
    for (auto& kv : runs.o) out.push_back(&kv.second);
  if (runs.kind == Json::ARR)
    for (auto& e : runs.a) out.push_back(&e);
  return out;
}

}  // namespace

TEST_CASE("ranker weights are the ones rl/ranker.py exported", "[r2]") {
  CHECK(ranker_id_now() == std::string(ranker_id()));
  const Json g = read_json(std::string(OBRUSSA_GOLDEN_DIR) + "/ranker_vectors.json");
  CHECK(g.at("id").as_str() == ranker_id());
  CHECK(g.at("tau").as_num() == ranker_tau());
  const auto& rows = g.at("rows").a;
  if (ranker_tau() < 1e299) CHECK(rows.size() == 64);  // a trained model ships its 64 golden rows
  std::vector<double> c, py;
  for (auto& r : rows) {
    std::vector<double> f;
    for (auto& x : r.at("f").a) f.push_back(x.as_num());
    REQUIRE(f.size() == static_cast<size_t>(kFeatN));
    c.push_back(ranker_score(f.data()));
    py.push_back(r.at("s").as_num());
    CHECK(std::abs(c.back() - py.back()) <= 1e-9);
  }
  // The same order wherever Python's scores are more than the tolerance apart.
  for (size_t i = 0; i < c.size(); ++i)
    for (size_t j = 0; j < c.size(); ++j)
      if (py[i] > py[j] + 2e-9) CHECK(c[i] > c[j]);
}

TEST_CASE("the ranker scores the features RlEnum writes", "[r2]") {
  if (!require_occt("the ranker scores the features RlEnum writes")) return;
  const auto dir = ev08_dir("obrussa_r2_skew");
  auto s = fresh();
  load_scene(&s, dir / "car_ev_08.obrussa");
  int n_pair = 0, n_took = 0, n_aimed = 0;
  for (auto& pr : pairs_of(dir / "car_ev_08.obrussa")) {
    INFO(pr.a << " " << pr.b << " " << pr.spec);
    const ExitEnum en = enumerate_exits(s.doc, s.pack, s.doc.ports.at(pr.a), s.doc.ports.at(pr.b),
                                        s.doc.specs.at(pr.spec), pr.seed);
    const RankOut rk = rank_pass(s, pr);
    REQUIRE(en.code.empty());
    REQUIRE(rk.ran);
    // The ranker's choices are the enumerated tries with features, less the copy of the default solve.
    size_t n_f = 0;
    for (auto& t : en.tries)
      if (!t.f.empty() && !(t.side == 1 && t.kind == 0 && t.index == en.pick_b)) ++n_f;
    CHECK(rk.choices.size() == n_f);
    int n_cur = 0;
    for (auto& c : rk.choices) {
      const auto it = std::find_if(en.tries.begin(), en.tries.end(), [&](const ExitTry& t) {
        return t.side == c.side && t.kind == c.kind && t.index == c.index;
      });
      REQUIRE(it != en.tries.end());
      REQUIRE(it->f.size() == static_cast<size_t>(kFeatN));
      REQUIRE(c.f.size() == static_cast<size_t>(kFeatN));
      CHECK(std::memcmp(it->f.data(), c.f.data(), sizeof(double) * kFeatN) == 0);
      CHECK(c.score == ranker_score(c.f.data()));
      n_cur += c.current;
      n_took += c.f[8] == 1.0;
      n_aimed += c.kind != 0;
    }
    CHECK(n_cur == 1);
    ++n_pair;
  }
  CHECK(n_pair == 4);
  CHECK(n_took > 0);   // the hv pair's aimed retry is its current choice
  CHECK(n_aimed > 0);  // and it has aimed choices to rank
}

TEST_CASE("ranker features stay put when the scene moves", "[r2]") {
  if (!require_occt("ranker features stay put when the scene moves")) return;
  const auto dir = ev08_dir("obrussa_r2_move");
  auto pass = [&](bool moved) {
    auto s = fresh();
    load_scene(&s, dir / "car_ev_08.obrussa");
    if (moved) {
      const Vec3 T{1037.25, -2011.5, 523.75};
      std::vector<std::string> ids;
      for (auto& kv : s.doc.instances) ids.push_back(kv.first);
      for (auto& id : ids) {
        Xform xf = s.doc.instances.at(id).xform;
        xf.t = xf.t + T;
        REQUIRE(s.move_instance(id, xf).ok);
      }
      for (auto& kv : s.doc.ports)
        if (kv.second.instance_id.empty()) kv.second.p_local = kv.second.p_local + T;
    }
    std::vector<RankOut> out;
    for (auto& pr : pairs_of(dir / "car_ev_08.obrussa")) out.push_back(rank_pass(s, pr));
    return out;
  };
  const auto a = pass(false), b = pass(true);
  REQUIRE(a.size() == 4);
  REQUIRE(b.size() == a.size());
  for (size_t p = 0; p < a.size(); ++p) {
    INFO("pair " << p);
    REQUIRE(a[p].choices.size() == b[p].choices.size());
    for (size_t j = 0; j < a[p].choices.size(); ++j) {
      const auto& x = a[p].choices[j];
      const auto& y = b[p].choices[j];
      INFO("choice " << x.side << "/" << x.kind << "/" << x.index);
      CHECK((y.side == x.side && y.kind == x.kind && y.index == x.index && y.current == x.current));
      for (int k = 0; k < kFeatN; ++k) {
        INFO("f" << k << " " << x.f[k] << " " << y.f[k]);
        CHECK(std::abs(x.f[k] - y.f[k]) <= 1e-9 * std::max(1.0, std::abs(x.f[k])));
      }
    }
  }
}

TEST_CASE("the ranker never swaps in a worse run and leaves its id on the run", "[r2]") {
  if (!require_occt("the ranker never swaps in a worse run and leaves its id on the run")) return;
  // The bench's recommends with the ranker off and on.
  auto run_all = [](const std::filesystem::path& path, bool on) {
    auto s = ranked_session(path, on);
    const auto out = bench_recommends(&s, pairs_of(path));
    for (auto& o : out) {
      if (!o.ok) continue;  // a pair refused before the solver never reaches the ranker
      CHECK(s.doc.runs.at(o.id).ranker_id == (on ? std::string(ranker_id()) : std::string()));
      CHECK(o.extra.has("ranker") == on);
    }
    return out;
  };
  SECTION("a choice that does not score lower leaves every run as it was") {
    const auto path = worse_dir("obrussa_r2_worse") / kWorseFile;
    const auto off = run_all(path, false), on = run_all(path, true);
    REQUIRE(on.size() == off.size());
    int n_fired = 0, n_worse = 0;
    for (size_t i = 0; i < on.size(); ++i) {
      INFO("pair " << i << " " << on[i].extra.at("ranker_alt").as_str());
      CHECK(on[i].ok == off[i].ok);
      CHECK(on[i].code == off[i].code);
      CHECK(on[i].extra.at("hash").as_str() == off[i].extra.at("hash").as_str());
      n_fired += on[i].extra.at("ranker_fired").as_bool(false);
      n_worse += on[i].extra.at("ranker_alt").as_str() == "worse";
    }
    CHECK(n_fired == 1);  // p2 p3 (§2 of the order)
    CHECK(n_worse == 1);
  }
  SECTION("a choice that scores lower is taken, and the runs before it are as they were") {
    const auto path = take_dir("obrussa_r2_take") / kTakeFile;
    const auto pairs = pairs_of(path);
    const auto off = run_all(path, false), on = run_all(path, true), again = run_all(path, true);
    REQUIRE(off.size() == pairs.size());
    bool took = false;
    for (size_t i = 0; i < pairs.size() && !took; ++i) {
      INFO(pairs[i].a << " " << pairs[i].b << " " << on[i].extra.at("ranker_alt").as_str());
      // Deterministic: the same document, seed, pack and model give the same line.
      CHECK(again[i].ok == on[i].ok);
      CHECK(again[i].extra.at("hash").as_str() == on[i].extra.at("hash").as_str());
      CHECK(again[i].extra.at("ranker_alt").as_str() == on[i].extra.at("ranker_alt").as_str());
      if (on[i].extra.at("ranker_alt").as_str() == "took") {
        // the documents part here; later pairs see different runs
        took = true;
        CHECK(pairs[i].a == "p2");
        REQUIRE(off[i].ok);
        const double s_off = off[i].extra.at("score").at("score").as_num();
        const double s_on = on[i].extra.at("score").at("score").as_num();
        CHECK(s_on < s_off);
        CHECK(on[i].extra.at("ranker_gain").as_num() == Catch::Approx(s_off - s_on).margin(1e-6));
        CHECK(on[i].extra.at("ranker_gain").as_num() == Catch::Approx(kTakeGain).margin(1e-4));
        CHECK(on[i].extra.at("hash").as_str() != off[i].extra.at("hash").as_str());
        continue;
      }
      CHECK(on[i].ok == off[i].ok);
      CHECK(on[i].code == off[i].code);
      CHECK(on[i].extra.at("hash").as_str() == off[i].extra.at("hash").as_str());
    }
    CHECK(took);
  }
}

// The UI recommends through the IPC server and its --solve worker (ipc.cpp). The worker ranks and
// solves; the server verifies and takes. Both halves must decide what the in-process session decides.
// The worker's snapshot and answer are dump_json text (6 significant digits), so the lines match to
// the rounding, not bit for bit: the test holds the decisions and the gain to 0.5 mm, not the hash.
// The pairs after the take see the server's rounded copy of the taken run and must still decide alike.
TEST_CASE("the ranker gives the same runs through the solve worker", "[r2]") {
#ifndef OBRUSSA_KERNEL_EXE
  if (env_on("OBRUSSA_REQUIRE_IPC")) FAIL("IPC required: OBRUSSA_KERNEL_EXE not set");
  SKIP("OBRUSSA_KERNEL_EXE not set");
#else
#ifdef _WIN32
  if (!require_occt("the ranker gives the same runs through the solve worker")) return;
  const auto dir = take_dir("obrussa_r2_ipc");
  const auto path = (dir / kTakeFile).string();
  const auto pairs = pairs_of(dir / kTakeFile);
  // In process: the scene where a choice is taken, and the pairs after it.
  auto s = ranked_session(dir / kTakeFile, true);
  const auto mine = bench_recommends(&s, pairs);
  REQUIRE(std::any_of(mine.begin(), mine.end(),
                      [](const CmdOut& o) { return o.extra.at("ranker_alt").as_str() == "took"; }));
  // The same baselines and recommends through a server.
  auto pf = std::filesystem::temp_directory_path() / "obrussa_r2_ipc_port.txt";
  std::error_code ec;
  std::filesystem::remove(pf, ec);
  std::string cmd = std::string("\"") + OBRUSSA_KERNEL_EXE + "\" --port 0 --port-file \"" + pf.string() +
                    "\" --pack \"" + pack_path() + "\"";
  std::vector<char> buf(cmd.begin(), cmd.end());
  buf.push_back(0);
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  REQUIRE(CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr,
                         &si, &pi));
  CloseHandle(pi.hThread);
  ServerGuard server{pi.hProcess};
  uint16_t port = 0;
  for (int i = 0; i < 200 && !port; ++i) {
    std::ifstream f(pf);
    unsigned p = 0;
    if (f >> p && p > 0 && p < 65536) port = static_cast<uint16_t>(p);
    else Sleep(20);
  }
  REQUIRE(port != 0);
  IpcClient cli;
  std::string err;
  REQUIRE(cli.connect_local(port, &err));
  Json lp = Json::obj();
  lp.o["path"] = Json::str(path);
  REQUIRE(cli.call("LoadObrussa", lp).ok);
  Json on = Json::obj();
  on.o["on"] = Json::boolean(true);
  const auto so = cli.call("SetRanker", on);
  REQUIRE(so.ok);
  CHECK(so.extra.at("id").as_str() == ranker_id());
  for (size_t i = 0; i < mine.size(); ++i) {
    INFO(pairs[i].a << " " << pairs[i].b);
    Json rec = Json::obj();
    rec.o["a_port"] = Json::str(pairs[i].a);
    rec.o["b_port"] = Json::str(pairs[i].b);
    rec.o["spec_id"] = Json::str(pairs[i].spec);
    cli.call("BaselineRun", rec);  // the server's own session, as in process
    rec.o["seed"] = Json::number(static_cast<double>(pairs[i].seed));
    const auto rr = cli.call("RecommendRun", rec);
    CHECK(rr.ok == mine[i].ok);
    CHECK(rr.code == mine[i].code);
    if (!mine[i].ok) continue;
    CHECK(rr.extra.at("via").as_str() == "solve_worker");
    for (const char* k : {"ranker", "ranker_choice", "ranker_alt"})
      CHECK(rr.extra.at(k).as_str() == mine[i].extra.at(k).as_str());
    CHECK(rr.extra.at("ranker_fired").as_bool(false) == mine[i].extra.at("ranker_fired").as_bool(true));
    CHECK(rr.extra.at("ranker_gain").as_num(-1) ==
          Catch::Approx(mine[i].extra.at("ranker_gain").as_num(-100)).margin(0.5));
  }
  // Every run the server recommended carries the ranker's id, as in process.
  const auto dump = cli.call("DumpDoc");
  REQUIRE(dump.ok);
  Document d = Document::from_json(dump.extra.at("doc"), &err);
  REQUIRE(err.empty());
  auto n_ranked = [](const Document& doc) {
    return std::count_if(doc.runs.begin(), doc.runs.end(),
                         [](const auto& kv) { return kv.second.ranker_id == ranker_id(); });
  };
  CHECK(n_ranked(d) == n_ranked(s.doc));
  CHECK(n_ranked(d) > 0);
  cli.call("Quit");
#else
  SKIP("Windows only");
#endif
#endif
}

TEST_CASE("ranker_id survives save and load, and files without it still open", "[r2]") {
  if (!require_occt("ranker_id survives save and load, and files without it still open")) return;
  const auto dir = ev08_dir("obrussa_r2_save");
  const auto pairs = pairs_of(dir / "car_ev_08.obrussa");
  auto s = fresh();
  load_scene(&s, dir / "car_ev_08.obrussa");
  Json p = Json::obj();
  p.o["on"] = Json::boolean(true);
  REQUIRE(s.apply("SetRanker", p).ok);
  std::string run_id;
  for (auto& pr : pairs) {
    const auto o = s.recommend_run(pr.a, pr.b, pr.spec, pr.seed);
    if (o.ok) {
      run_id = o.id;
      break;
    }
  }
  REQUIRE(!run_id.empty());
  const auto path = (dir / "saved.obrussa").string();
  std::string err;
  REQUIRE(save_obrussa(s, path, &err));
  auto t = fresh();
  REQUIRE(load_obrussa(&t, path, &err));
  REQUIRE(t.doc.runs.count(run_id));
  CHECK(t.doc.runs.at(run_id).ranker_id == ranker_id());
  // A document written before the ranker has no ranker_id key: it opens with the field empty and
  // writes back without the key.
  Json old = s.doc.to_json();
  for (Json* r : run_objs(&old)) r->o.erase("ranker_id");
  Document d = Document::from_json(old, &err);
  REQUIRE(d.runs.count(run_id));
  CHECK(d.runs.at(run_id).ranker_id.empty());
  Json back = d.to_json();
  for (Json* r : run_objs(&back)) CHECK(!r->has("ranker_id"));
}

TEST_CASE("BenchCorpus split runs one half only", "[r2]") {
  if (!require_occt("BenchCorpus split runs one half only")) return;
  const auto dir = ev08_dir("obrussa_r2_split");  // car_ev is a test kind (bench/split.v1.json)
  auto bench = [&](const char* split) {
    auto s = fresh();
    Json p = Json::obj();
    p.o["dir"] = Json::str(dir.string());
    p.o["split"] = Json::str(split);
    return s.apply("BenchCorpus", p);
  };
  const auto tr = bench("train");
  INFO(tr.code << " " << tr.error);
  REQUIRE(tr.ok);
  CHECK(tr.extra.at("n_scene").as_num(-1) == 0);
  CHECK(tr.extra.at("split_only").as_str() == "train");
  const auto te = bench("test");
  REQUIRE(te.ok);
  CHECK(te.extra.at("n_scene").as_num(-1) == 1);
  CHECK(te.extra.at("n_pair").as_num(-1) == 4);
  CHECK(bench("both").code == "BAD_ARG");
}

// The bench with the ranker on, hidden like "BenchCorpus writes report.json" (scripts/bench.ps1 -Test).
// The train half may be run at any time; the other case also reads the test split, which is read once (docs/rl-order.md §11.3).
TEST_CASE("BenchCorpus ranker train writes report.json", "[.]") {
  if (!require_occt("BenchCorpus ranker train writes report.json")) return;
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(OBRUSSA_BENCH_DIR);
  p.o["split"] = Json::str("train");
  p.o["ranker"] = Json::boolean(true);
  auto o = s.apply("BenchCorpus", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
}

TEST_CASE("BenchCorpus ranker writes report.json", "[.]") {
  if (!require_occt("BenchCorpus ranker writes report.json")) return;
  auto s = fresh();
  Json p = Json::obj();
  p.o["dir"] = Json::str(OBRUSSA_BENCH_DIR);
  p.o["ranker"] = Json::boolean(true);
  auto o = s.apply("BenchCorpus", p);
  INFO(o.code << " " << o.error);
  REQUIRE(o.ok);
}

// Closes definition 5 of docs/completion-plan.md: the same input, 100 times, the same hash.
// Hidden: one pass is about 2.2 s, so 100 passes are about 4 minutes.
TEST_CASE("the ranker takes the same line 100 times", "[.][r2]") {
  if (!require_occt("the ranker takes the same line 100 times")) return;
  const auto path = take_dir("obrussa_r2_100x") / kTakeFile;
  const auto pairs = pairs_of(path);
  auto s = ranked_session(path, true);
  const auto base = bench_recommends(&s, pairs);
  REQUIRE(base.size() == pairs.size());
  bool took = false;
  for (size_t i = 0; i < pairs.size(); ++i) {
    if (pairs[i].a == "p2" && pairs[i].b == "p3") {
      REQUIRE(base[i].extra.at("ranker_alt").as_str() == "took");
      took = true;
    }
  }
  REQUIRE(took);
  for (int n = 1; n < 100; ++n) {
    auto again = ranked_session(path, true);
    const auto out = bench_recommends(&again, pairs);
    REQUIRE(out.size() == base.size());
    for (size_t i = 0; i < base.size(); ++i) {
      INFO("pass " << (n + 1) << " " << pairs[i].a << " " << pairs[i].b);
      REQUIRE(out[i].ok == base[i].ok);
      REQUIRE(out[i].code == base[i].code);
      REQUIRE(out[i].extra.at("hash").as_str() == base[i].extra.at("hash").as_str());
      REQUIRE(out[i].extra.at("ranker_alt").as_str() == base[i].extra.at("ranker_alt").as_str());
    }
  }
}
