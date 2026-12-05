#include "obrussa/ipc.h"
#include "obrussa/session.h"
#include "obrussa/solver.h"
#include "obrussa/store.h"
#include "obrussa/occ_bridge.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
using socklen_t = int;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstdlib>
#define SOCKET int
#define INVALID_SOCKET (-1)
#define closesocket close
#endif
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace obrussa {
namespace {

void wsa_once() {
#ifdef _WIN32
  static bool ok = false;
  if (ok) return;
  WSADATA wsa;
  WSAStartup(MAKEWORD(2, 2), &wsa);
  ok = true;
#endif
}

bool send_all(SOCKET s, const char* p, size_t n) {
  while (n > 0) {
    int chunk = n > 1u << 20 ? 1 << 20 : static_cast<int>(n);
    int k = send(s, p, chunk, 0);
    if (k <= 0) return false;
    p += k;
    n -= static_cast<size_t>(k);
  }
  return true;
}

Json vec_json(Vec3 v) {
  return Json::arr({Json::number(v.x), Json::number(v.y), Json::number(v.z)});
}
Vec3 vec_from(const Json& j) {
  if (j.kind != Json::ARR || j.a.size() < 3) return {};
  return {j.a[0].as_num(), j.a[1].as_num(), j.a[2].as_num()};
}

Json segs_json(const std::vector<Segment>& segs) {
  Json a = Json::arr();
  for (auto& s : segs) {
    Json j = Json::obj();
    j.o["kind"] = Json::str(seg_kind_name(s.kind));
    j.o["a"] = vec_json(s.a);
    j.o["b"] = vec_json(s.b);
    j.o["radius"] = Json::number(s.radius);
    j.o["elbow_deg"] = Json::number(s.elbow_deg);
    j.o["arc_center"] = vec_json(s.arc_center);
    a.a.push_back(std::move(j));
  }
  return a;
}

// The worker's ranker pass (RankOut) crosses the process boundary without the features. The margin
// of a pass with no current choice (-inf) travels as -1e300.
Json rank_json(const RankOut& rk) {
  Json r = Json::obj();
  r.o["ran"] = Json::boolean(rk.ran);
  r.o["top"] = Json::number(rk.top);
  r.o["margin"] = Json::number(std::isfinite(rk.margin) ? rk.margin : -1e300);
  r.o["fired"] = Json::boolean(rk.fired);
  Json ch = Json::arr();
  for (auto& c : rk.choices) {
    Json e = Json::obj();
    e.o["side"] = Json::number(c.side);
    e.o["kind"] = Json::number(c.kind);
    e.o["index"] = Json::number(c.index);
    e.o["current"] = Json::boolean(c.current);
    e.o["score"] = Json::number(c.score);
    ch.a.push_back(std::move(e));
  }
  r.o["choices"] = std::move(ch);
  return r;
}

std::vector<Segment> segs_from(const Json& a);

RankOut rank_from(const Json& r) {
  RankOut rk;
  rk.ran = r.at("ran").as_bool(false);
  rk.top = static_cast<int>(r.at("top").as_num(-1));
  const double m = r.at("margin").as_num(0);
  rk.margin = m <= -1e299 ? -std::numeric_limits<double>::infinity() : m;
  rk.fired = r.at("fired").as_bool(false);
  if (r.at("choices").kind == Json::ARR)
    for (auto& e : r.at("choices").a) {
      RankChoice c;
      c.side = static_cast<int>(e.at("side").as_num(0));
      c.kind = static_cast<int>(e.at("kind").as_num(0));
      c.index = static_cast<int>(e.at("index").as_num(0));
      c.current = e.at("current").as_bool(false);
      c.score = e.at("score").as_num(0);
      rk.choices.push_back(std::move(c));
    }
  if (rk.top >= static_cast<int>(rk.choices.size())) rk.top = -1;
  if (rk.fired) {
    const Json& res = r.at("res");
    rk.res.ok = res.at("ok").as_bool(false);
    rk.res.code = res.at("code").as_str();
    rk.res.detail = res.at("error").as_str();
    rk.res.segs = segs_from(res.at("segs"));
    rk.res.solver = res.at("solver").as_str() == "pipe" ? SolverKind::pipe : SolverKind::cable;
    rk.res.origin = res.at("origin").as_str();
    rk.res.knees = static_cast<int>(res.at("knees").as_num(0));
    if (rk.res.ok && rk.res.segs.empty()) {
      rk.res.ok = false;
      rk.res.code = "NO_PATH";
    }
  }
  return rk;
}

std::vector<Segment> segs_from(const Json& a) {
  std::vector<Segment> out;
  if (a.kind != Json::ARR) return out;
  for (auto& e : a.a) {
    Segment s;
    auto k = e.at("kind").as_str("line");
    s.kind = k == "arc" ? SegmentKind::arc : k == "elbow" ? SegmentKind::elbow : SegmentKind::line;
    s.a = vec_from(e.at("a"));
    s.b = vec_from(e.at("b"));
    s.radius = e.at("radius").as_num();
    s.elbow_deg = e.at("elbow_deg").as_num();
    s.arc_center = vec_from(e.at("arc_center"));
    out.push_back(s);
  }
  return out;
}

Json cmd_to_json(const CmdOut& out) {
  Json resp = Json::obj();
  resp.o["ok"] = Json::boolean(out.ok);
  resp.o["error"] = Json::str(out.error);
  resp.o["code"] = Json::str(out.code);
  resp.o["id"] = Json::str(out.id);
  resp.o["extra"] = out.extra.kind == Json::OBJ ? out.extra : Json::obj();
  return resp;
}

std::mutex g_session_mu;
std::mutex g_cancel_path_mu;
std::string g_worker_cancel_path;

void set_worker_cancel_path(std::string p) {
  std::lock_guard<std::mutex> lock(g_cancel_path_mu);
  g_worker_cancel_path = std::move(p);
}

void touch_worker_cancel() {
  request_solver_cancel();
  std::string p;
  {
    std::lock_guard<std::mutex> lock(g_cancel_path_mu);
    p = g_worker_cancel_path;
  }
  if (!p.empty()) {
    std::ofstream f(p);
    f << '1';
  }
}

#ifdef _WIN32
SolveResult spawn_solve(const std::string& exe, const std::string& in_path,
                        const std::string& out_path, uint32_t timeout_ms,
                        std::vector<SolveResult>* all, RankOut* rk = nullptr) {
  SolveResult sr;
  std::string cmd = "\"" + exe + "\" --solve \"" + in_path + "\" --solve-out \"" + out_path + "\"";
  std::vector<char> buf(cmd.begin(), cmd.end());
  buf.push_back(0);
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                      nullptr, &si, &pi)) {
    sr.code = "WORKER";
    sr.detail = "CreateProcess failed";
    return sr;
  }
  const ULONGLONG t0 = GetTickCount64();
  DWORD w = WAIT_TIMEOUT;
  for (;;) {
    const ULONGLONG elapsed = GetTickCount64() - t0;
    if (elapsed >= timeout_ms) break;
    DWORD slice = static_cast<DWORD>(timeout_ms - elapsed);
    if (slice > 50) slice = 50;
    w = WaitForSingleObject(pi.hProcess, slice);
    if (w == WAIT_OBJECT_0) break;
  }
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  if (w != WAIT_OBJECT_0) {
    TerminateProcess(pi.hProcess, 1);
    CloseHandle(pi.hProcess);
    sr.code = "TIMEOUT";
    sr.detail = "worker wait";
    return sr;
  }
  CloseHandle(pi.hProcess);
  if (code != 0) {
    sr.code = "WORKER";
    sr.detail = "worker exit " + std::to_string(code);
    return sr;
  }
  std::ifstream f(out_path);
  std::string src((std::istreambuf_iterator<char>(f)), {});
  std::string err;
  Json j = parse_json(src, &err);
  sr.ok = j.at("ok").as_bool(false);
  sr.code = j.at("code").as_str();
  sr.detail = j.at("error").as_str();
  sr.segs = segs_from(j.at("segs"));
  sr.solver = j.at("solver").as_str() == "pipe" ? SolverKind::pipe : SolverKind::cable;
  sr.via = j.at("via").as_str();
  sr.worker_pid = static_cast<unsigned>(j.at("worker_pid").as_num());
  if (all && j.at("candidates").kind == Json::ARR) {
    for (auto& e : j.at("candidates").a) {
      SolveResult c;
      c.ok = e.at("ok").as_bool(false);
      c.code = e.at("code").as_str();
      c.detail = e.at("error").as_str();
      c.fit_r = e.at("fit_r").as_num(0);
      c.segs = segs_from(e.at("segs"));
      c.solver = e.at("solver").as_str() == "pipe" ? SolverKind::pipe : SolverKind::cable;
      c.via = sr.via;
      c.worker_pid = sr.worker_pid;
      all->push_back(std::move(c));
    }
  }
  if (rk && j.at("ranked").kind == Json::OBJ) *rk = rank_from(j.at("ranked"));
  if (sr.ok && sr.segs.empty()) {
    sr.ok = false;
    sr.code = sr.code.empty() ? "NO_PATH" : sr.code;
  }
  return sr;
}
#else
SolveResult spawn_solve(const std::string& exe, const std::string& in_path,
                        const std::string& out_path, uint32_t timeout_ms,
                        std::vector<SolveResult>* all, RankOut* rk = nullptr) {
  (void)timeout_ms;
  SolveResult sr;
  std::string cmd = "\"" + exe + "\" --solve \"" + in_path + "\" --solve-out \"" + out_path + "\"";
  if (std::system(cmd.c_str()) != 0) {
    sr.code = "WORKER";
    return sr;
  }
  std::ifstream f(out_path);
  std::string src((std::istreambuf_iterator<char>(f)), {});
  Json j = parse_json(src, nullptr);
  sr.ok = j.at("ok").as_bool(false);
  sr.code = j.at("code").as_str();
  sr.segs = segs_from(j.at("segs"));
  sr.via = j.at("via").as_str();
  sr.worker_pid = static_cast<unsigned>(j.at("worker_pid").as_num());
  if (all && j.at("candidates").kind == Json::ARR) {
    for (auto& e : j.at("candidates").a) {
      SolveResult c;
      c.ok = e.at("ok").as_bool(false);
      c.code = e.at("code").as_str();
      c.fit_r = e.at("fit_r").as_num(0);
      c.segs = segs_from(e.at("segs"));
      all->push_back(std::move(c));
    }
  }
  if (rk && j.at("ranked").kind == Json::OBJ) *rk = rank_from(j.at("ranked"));
  return sr;
}
#endif

CmdOut worker_recommend(Session* s, const Json& payload, const std::string& exe,
                        const std::string& pack_path) {
  CmdOut o;
  if (exe.empty()) {
    o.ok = false;
    o.code = "WORKER";
    o.error = "no worker exe";
    return o;
  }
  {
    // The same early refusal as recommend_run. The worker runs the solver only, so it is done here first.
    std::lock_guard<std::mutex> lock(g_session_mu);
    CmdOut early = s->refuse_early(payload.at("a_port").as_str(), payload.at("b_port").as_str(),
                                   payload.at("spec_id").as_str());
    if (!early.ok) return early;
  }
  clear_solver_cancel();
#ifdef _WIN32
  char tmpd[MAX_PATH];
  GetTempPathA(MAX_PATH, tmpd);
  std::string uniq = std::to_string(GetCurrentProcessId());
  std::string in = std::string(tmpd) + "obrussa_solve_in_" + uniq + ".json";
  std::string outp = std::string(tmpd) + "obrussa_solve_out_" + uniq + ".json";
  std::string obrussa_snap = std::string(tmpd) + "obrussa_solve_" + uniq + ".obrussa";
#else
  std::string in = "/tmp/obrussa_solve_in.json";
  std::string outp = "/tmp/obrussa_solve_out.json";
  std::string obrussa_snap = "/tmp/obrussa_solve.obrussa";
#endif
  const std::string cpath = in + ".cancel";
  std::remove(cpath.c_str());
  set_worker_cancel_path(cpath);
  set_solver_cancel_file(cpath);
  Json snap = Json::obj();
  uint32_t ms = 8000;
  bool ranker = false;
  {
    std::lock_guard<std::mutex> lock(g_session_mu);
    ranker = s->ranker_on;
    snap.o["ranker"] = Json::boolean(ranker);
    snap.o["pack_path"] = Json::str(s->pack_file.empty() ? pack_path : s->pack_file);
    snap.o["doc"] = s->doc.to_json();
    snap.o["a_port"] = Json::str(payload.at("a_port").as_str());
    snap.o["b_port"] = Json::str(payload.at("b_port").as_str());
    snap.o["spec_id"] = Json::str(payload.at("spec_id").as_str());
    snap.o["seed"] = Json::number(payload.at("seed").as_num(0));
    std::string serr;
    if (!save_obrussa(*s, obrussa_snap, &serr)) {
      set_worker_cancel_path({});
      set_solver_cancel_file({});
      std::remove(cpath.c_str());
      o.ok = false;
      o.code = "SAVE";
      o.error = serr;
      return o;
    }
    snap.o["obrussa"] = Json::str(obrussa_snap);
    std::ofstream f(in);
    f << dump_json(snap);
    if (s->pack.solver_timeout_s > 0)
      ms = static_cast<uint32_t>(s->pack.solver_timeout_s * 1000.0 + 0.5);
  }
  if (ms < 1) ms = 1;
  // The ranked solve runs on its own clock (solve_candidates keeps it out of the budget), so the
  // worker may take up to twice the budget.
  if (ranker) ms *= 2;
  std::vector<SolveResult> all;
  RankOut rk;
  auto sr = spawn_solve(exe, in, outp, ms, &all, ranker ? &rk : nullptr);
  const bool cancelled = solver_cancelled();
  set_worker_cancel_path({});
  set_solver_cancel_file({});
  std::remove(cpath.c_str());
  if (cancelled || solver_cancelled()) {
    o.ok = false;
    o.code = "TIMEOUT";
    o.error = "cancelled";
    o.extra.o["via"] = Json::str(sr.via.empty() ? "solve_worker" : sr.via);
    if (sr.worker_pid) o.extra.o["worker_pid"] = Json::number(sr.worker_pid);
    return o;
  }
  if (all.empty()) {
    if (!sr.ok) {
      o.ok = false;
      o.code = sr.code.empty() ? "WORKER" : sr.code;
      o.error = sr.detail;
      o.extra.o["via"] = Json::str(sr.via.empty() ? "solve_worker" : sr.via);
      if (sr.worker_pid) o.extra.o["worker_pid"] = Json::number(sr.worker_pid);
      return o;
    }
    all.push_back(sr);
  }
  {
    std::lock_guard<std::mutex> lock(g_session_mu);
    if (solver_cancelled()) {
      o.ok = false;
      o.code = "TIMEOUT";
      o.error = "cancelled";
    } else {
      o = s->accept_candidates(payload.at("a_port").as_str(), payload.at("b_port").as_str(),
                               payload.at("spec_id").as_str(),
                               static_cast<uint64_t>(payload.at("seed").as_num(0)), all,
                               payload.at("group").as_str(), ranker ? &rk : nullptr);
    }
  }
  o.extra.o["via"] = Json::str(sr.via.empty() ? "solve_worker" : sr.via);
  if (sr.worker_pid) o.extra.o["worker_pid"] = Json::number(sr.worker_pid);
  return o;
}

std::atomic<bool> g_stopping{false};

void serve_client(Session* s, KernelListen opt, SOCKET c, SOCKET ls) {
  std::string buf;
  char tmp[4096];
  int n;
  while ((n = recv(c, tmp, sizeof(tmp), 0)) > 0) {
    buf.append(tmp, tmp + n);
    size_t pos;
    while ((pos = buf.find('\n')) != std::string::npos) {
      std::string line = buf.substr(0, pos);
      buf.erase(0, pos + 1);
      if (line.empty()) continue;
      std::string err;
      Json msg = parse_json(line, &err);
      std::string cmd = msg.at("cmd").as_str();
      if (cmd == "Quit") {
        const char* bye = "{\"ok\":true}\n";
        send_all(c, bye, strlen(bye));
        g_stopping.store(true);
        closesocket(c);
        closesocket(ls);
        return;
      }
      Json payload = msg.at("payload").kind == Json::OBJ ? msg.at("payload") : msg;
      if (cmd == "Cancel") {
        touch_worker_cancel();
        CmdOut out = s->apply("Cancel", Json::obj());
        auto dumped = dump_json(cmd_to_json(out)) + "\n";
        if (!send_all(c, dumped.c_str(), dumped.size())) {
          closesocket(c);
          return;
        }
        continue;
      }
      if (cmd == "GetTess") {
        std::lock_guard<std::mutex> lock(g_session_mu);
        ensure_display_tess(&s->doc, s->pack);
        std::string bin;
        tess_map_to_bin(s->doc.tess, &bin);
        CmdOut out;
        out.extra.o["bytes"] = Json::number(static_cast<double>(bin.size()));
        out.extra.o["n"] = Json::number(static_cast<double>(s->doc.tess.size()));
        auto dumped = dump_json(cmd_to_json(out)) + "\n";
        if (!send_all(c, dumped.c_str(), dumped.size())) break;
        if (!bin.empty() && !send_all(c, bin.data(), bin.size())) break;
        continue;
      }
      CmdOut out;
      if (cmd == "RecommendRun") {
        if (opt.worker_exe.empty()) {
          out.ok = false;
          out.code = "WORKER";
          out.error = "RecommendRun requires obrussa-kernel --solve worker";
        } else {
          out = worker_recommend(s, payload, opt.worker_exe, opt.pack_path);
        }
      } else {
        std::lock_guard<std::mutex> lock(g_session_mu);
        out = s->apply(cmd, payload);
      }
      auto dumped = dump_json(cmd_to_json(out)) + "\n";
      if (!send_all(c, dumped.c_str(), dumped.size())) break;
    }
  }
  closesocket(c);
}

}  // namespace

int run_solve_worker(const std::string& in_path, const std::string& out_path) {
  set_solver_cancel_file(in_path + ".cancel");
  std::ifstream f(in_path);
  if (!f) return 2;
  std::string src((std::istreambuf_iterator<char>(f)), {});
  std::string err;
  Json j = parse_json(src, &err);
  Session s;
  if (!s.load_pack_file(j.at("pack_path").as_str(), &err)) return 3;
  auto obrussa_path = j.at("obrussa").as_str();
  if (!obrussa_path.empty()) {
    if (!load_obrussa(&s, obrussa_path, &err, false)) return 3;
  } else {
    s.doc = Document::from_json(j.at("doc"), &err);
  }
  auto a = j.at("a_port").as_str();
  auto b = j.at("b_port").as_str();
  auto spec_id = j.at("spec_id").as_str();
  uint64_t seed = static_cast<uint64_t>(j.at("seed").as_num(0));
  Json out = Json::obj();
  auto pitA = s.doc.ports.find(a);
  auto pitB = s.doc.ports.find(b);
  auto sit = s.doc.specs.find(spec_id);
  if (pitA == s.doc.ports.end() || pitB == s.doc.ports.end() || sit == s.doc.specs.end()) {
    out.o["ok"] = Json::boolean(false);
    out.o["code"] = Json::str("BAD_REF");
  } else {
    const bool ranker = j.at("ranker").as_bool(false);
    RankOut rk;
    auto cands = solve_candidates(s.doc, s.pack, pitA->second, pitB->second, sit->second, seed,
                                  ranker ? &rk : nullptr);
    Json arr = Json::arr();
    SolveResult sr;
    sr.ok = false;
    sr.code = "NO_PATH";
    for (auto& c : cands) {
      Json e = Json::obj();
      e.o["ok"] = Json::boolean(c.ok);
      e.o["code"] = Json::str(c.code);
      if (c.code == "FIT") e.o["fit_r"] = Json::number(c.fit_r);  // Round SD: the dialog's R=
      e.o["segs"] = segs_json(c.segs);
      e.o["solver"] = Json::str(solver_name(c.solver));
      arr.a.push_back(std::move(e));
      if (c.ok && !sr.ok) sr = c;
      else if (!sr.ok) sr = c;
    }
    out.o["ok"] = Json::boolean(sr.ok);
    out.o["code"] = Json::str(sr.code);
    out.o["error"] = Json::str(sr.detail);
    out.o["solver"] = Json::str(solver_name(sr.solver));
    out.o["segs"] = segs_json(sr.segs);
    out.o["candidates"] = std::move(arr);
    out.o["candidate_n"] = Json::number(static_cast<double>(s.pack.candidate_n));
    out.o["via"] = Json::str("solve_worker");
    if (ranker) {
      Json r = rank_json(rk);
      if (rk.fired) {
        Json res = Json::obj();
        res.o["ok"] = Json::boolean(rk.res.ok);
        res.o["code"] = Json::str(rk.res.code);
        res.o["error"] = Json::str(rk.res.detail);
        res.o["segs"] = segs_json(rk.res.segs);
        res.o["solver"] = Json::str(solver_name(rk.res.solver));
        res.o["origin"] = Json::str(rk.res.origin);
        res.o["knees"] = Json::number(rk.res.knees);
        r.o["res"] = std::move(res);
      }
      out.o["ranked"] = std::move(r);
    }
#ifdef _WIN32
    out.o["worker_pid"] = Json::number(static_cast<double>(GetCurrentProcessId()));
#endif
  }
  std::ofstream o(out_path);
  if (!o) return 4;
  o << dump_json(out);
  return 0;
}

int run_kernel_server(Session* s, const KernelListen& opt) {
  wsa_once();
  SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (ls == INVALID_SOCKET) return 1;
  int so = 1;
  setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<char*>(&so), sizeof(so));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(opt.port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    closesocket(ls);
    return 2;
  }
  listen(ls, 8);
  sockaddr_in got{};
  socklen_t glen = sizeof(got);
  getsockname(ls, reinterpret_cast<sockaddr*>(&got), &glen);
  uint16_t bound = ntohs(got.sin_port);
  if (!opt.port_file.empty()) {
    std::ofstream pf(opt.port_file);
    pf << bound << '\n';
  }
  std::cerr << std::unitbuf << "obrussa-kernel 127.0.0.1:" << bound << "\n";
  for (;;) {
    SOCKET c = accept(ls, nullptr, nullptr);
    if (c == INVALID_SOCKET) {
      if (g_stopping.load()) break;
      continue;
    }
    std::thread(serve_client, s, opt, c, ls).detach();
  }
  return 0;
}

}  // namespace obrussa
