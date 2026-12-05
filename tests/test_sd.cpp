// Round SD (docs/orders/sd-small-order.md): small defects found while filming the intro video, and the g10 proof's
// FIT. A failed recommend whose fit fails (FIT) said "cornu/arc fitting failed" and no number; it now carries the
// largest bend radius whose fillets fit between the corners against the spec's minimum, as C-BEND carries R. A
// relation between a measurement and its limit is now read from the numbers as printed, so the dock no longer
// shows "72.0 < 72.0". ListRuns lists the runs in id order, not the map's.
//
// The red runner builds this file against the kernel before the round, which has no fit_r_max: the lines between
// the SD-NEW-API markers are left out there.
#include "catch_amalgamated.hpp"
#include "obrussa/geom.h"
#include "obrussa/ipc.h"
#include "obrussa/json.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include "obrussa/types.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace obrussa;

namespace {

std::string pack_path() { return std::string(OBRUSSA_PACKS_DIR) + "/automotive.v1.json"; }

bool env_on(const char* k) {
  const char* v = std::getenv(k);
  return v && *v && *v != '0';
}

Session fresh() {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(pack_path(), &err));
  REQUIRE(err.empty());
  s.new_document();
  return s;
}

// The g10 proof's second pair (and the golden "C-BEND fail text" case's): a 40 by 40 corner for a cable whose
// minimum bend radius is 80 mm.
constexpr double kFitR = 17.450470874890037;  // measured on the prototype, worker and in process alike
const char* const kFitText = "Code: FIT\nR=17.5 mm < 80.0 mm";

#ifdef _WIN32
struct SdServer {
  HANDLE h;
  ~SdServer() {
    if (WaitForSingleObject(h, 0) == WAIT_TIMEOUT) TerminateProcess(h, 1);
    CloseHandle(h);
  }
};
#endif

}  // namespace

TEST_CASE("SD a relation between a measurement and its limit is read from the numbers as printed", "[sd]") {
  CHECK(std::string(fail_rel(71.98, 72.0)) == "=");
  CHECK(std::string(fail_rel(192.04, 192.0)) == "=");
  CHECK(std::string(fail_rel(-0.04, 0.0)) == "=");
  CHECK(std::string(fail_rel(71.94, 72.0)) == "<");
  CHECK(std::string(fail_rel(72.06, 72.0)) == ">");
  CHECK(std::string(fail_rel(12.1, 15.0)) == "<");
  CHECK(format_fail("C-BEND", 14.96, 15.0) == "Code: C-BEND\nR=15.0 mm = 15.0 mm");
  CHECK(format_fail("C-STRAIGHT", 11.97, 12.0) == "Code: C-STRAIGHT\nL=12.0 mm = 12.0 mm");
  CHECK(format_fail("FIT", kFitR, 80.0) == kFitText);
}

TEST_CASE("SD a fit failure names the largest radius that fits against r_min", "[sd]") {
  auto s = fresh();
  Spec spec;
  spec.od_mm = 6;
  spec.r_min_mm = 80;
  spec.sys = SystemKind::lv_signal;
  spec.solver = SolverKind::cable;
  auto sid = s.add_spec(spec).id;
  Port a, b;
  a.p_local = {0, 0, 0};
  a.axis_local = {1, 0, 0};
  a.spec_id = sid;
  b.p_local = {40, 40, 0};
  b.axis_local = {0, 1, 0};
  b.spec_id = sid;
  auto rec = s.recommend_run(s.define_port(a).id, s.define_port(b).id, sid, 0);
  INFO(rec.code << " " << rec.error);
  REQUIRE_FALSE(rec.ok);
  REQUIRE(rec.code == "FIT");
  REQUIRE(rec.extra.has("meas"));
  REQUIRE(rec.extra.has("limit"));
  CHECK(rec.extra.at("meas").as_num() == Catch::Approx(kFitR).epsilon(1e-12));
  CHECK(rec.extra.at("limit").as_num() == 80.0);
  CHECK(rec.error == kFitText);
  CHECK(s.doc.runs.empty());
}

TEST_CASE("SD the kernel server's solve worker carries the fit radius back", "[sd]") {
#ifndef _WIN32
  SKIP("the kernel server test spawns a Windows process");
#else
  auto pf = std::filesystem::temp_directory_path() / "obrussa_sd_port.txt";
  std::error_code ec;
  std::filesystem::remove(pf, ec);
  std::string cmd = std::string("\"") + OBRUSSA_KERNEL_EXE + "\" --port 0 --port-file \"" + pf.string() +
                    "\" --pack \"" + pack_path() + "\"";
  std::vector<char> buf(cmd.begin(), cmd.end());
  buf.push_back(0);
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  REQUIRE(CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi));
  CloseHandle(pi.hThread);
  SdServer server{pi.hProcess};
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
  Json spec = Json::obj();
  spec.o["od_mm"] = Json::number(6);
  spec.o["r_min_mm"] = Json::number(80);
  spec.o["sys"] = Json::str("lv_signal");
  spec.o["solver"] = Json::str("cable");
  auto sid = cli.call("AddSpec", spec);
  REQUIRE(sid.ok);
  auto mkport = [&](double x, double y, double ax, double ay) {
    Json p = Json::obj();
    p.o["x"] = Json::number(x);
    p.o["y"] = Json::number(y);
    p.o["z"] = Json::number(0);
    p.o["ax"] = Json::number(ax);
    p.o["ay"] = Json::number(ay);
    p.o["az"] = Json::number(0);
    p.o["spec_id"] = Json::str(sid.id);
    return cli.call("DefinePort", p);
  };
  auto pa = mkport(0, 0, 1, 0);
  auto pb = mkport(40, 40, 0, 1);
  REQUIRE(pa.ok);
  REQUIRE(pb.ok);
  Json rec = Json::obj();
  rec.o["a_port"] = Json::str(pa.id);
  rec.o["b_port"] = Json::str(pb.id);
  rec.o["spec_id"] = Json::str(sid.id);
  rec.o["seed"] = Json::number(0);
  auto rr = cli.call("RecommendRun", rec);
  INFO(rr.code << " " << rr.error);
  REQUIRE_FALSE(rr.ok);
  REQUIRE(rr.extra.at("via").as_str() == "solve_worker");
  REQUIRE(rr.code == "FIT");
  REQUIRE(rr.extra.has("meas"));
  CHECK(rr.extra.at("meas").as_num() == Catch::Approx(kFitR).epsilon(1e-12));
  CHECK(rr.extra.at("limit").as_num() == 80.0);
  CHECK(rr.error == kFitText);
  cli.call("Quit");
#endif
}

TEST_CASE("SD ListRuns lists the runs in id order", "[sd]") {
  auto s = fresh();
  // Fixed ids put into the map out of order, so the map's own order is the same from one run of the test to the next.
  const std::vector<std::string> ids = {"01KSD0000000000000000000R5", "01KSD0000000000000000000R2",
                                        "01KSD0000000000000000000R7", "01KSD0000000000000000000R1",
                                        "01KSD0000000000000000000R6", "01KSD0000000000000000000R3",
                                        "01KSD0000000000000000000R4", "01KSD0000000000000000000R8"};
  for (const std::string& id : ids) {
    Run r;
    r.id = id;
    s.doc.runs[id] = r;
  }
  auto o = s.list_runs();
  REQUIRE(o.extra.at("runs").kind == Json::ARR);
  std::vector<std::string> got;
  for (auto& e : o.extra.at("runs").a) got.push_back(e.at("id").as_str());
  std::vector<std::string> want = ids;
  std::sort(want.begin(), want.end());
  CHECK(got == want);
}

// SD-NEW-API-BEGIN
TEST_CASE("SD fit_r_max is the radius at which the pure-arc fit stops fitting", "[sd]") {
  const std::vector<Vec3> l = {{0, 0, 0}, {40, 0, 0}, {40, 40, 0}};
  CHECK(fit_r_max(l) == Catch::Approx(0.999 * 40.0).epsilon(1e-12));
  const std::vector<Vec3> z = {{0, 0, 0}, {40, 0, 0}, {40, 30, 0}, {80, 30, 0}};
  const double r = fit_r_max(z);
  CHECK(r == Catch::Approx(0.999 * 30.0 / 2.0).epsilon(1e-12));
  CHECK(fit_diag(z, r).deficit == Catch::Approx(0.0).margin(1e-9));
  CHECK(fit_diag(z, r * 1.001).deficit < 0);
  CHECK(fit_diag(z, r * 0.999).deficit > 0);
  std::vector<Segment> segs;
  CHECK(fit_line_arc(z, r * 0.999, &segs));
  CHECK_FALSE(fit_line_arc(z, r * 1.001, &segs));
  CHECK(fit_r_max({{0, 0, 0}, {100, 0, 0}}) == 1e300);
  CHECK(fit_r_max({{0, 0, 0}, {50, 0, 0}, {100, 0.1, 0}}) == 1e300);  // a bend under 0.02 rad is simplified away
}
// SD-NEW-API-END
