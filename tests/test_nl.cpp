#include "catch_amalgamated.hpp"
#include "obrussa/demo_ui.h"
#include "obrussa/nl_command.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/session.h"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace obrussa;

namespace {

struct Gold {
  int row;
  const char* doc;
  const char* ctx;
  const char* text;
  const char* intent;
  const char* kind;  // RR CO VR SC CM RV LIST UNDO REDO GRP Q AMB ERR
  const char* arg;
  int flag;  // 1: message has "high end". 2: message has "coordinates" or "Numbers". 3: no command word,
             // reads as text + " recommend".
};

const Gold kGold[] = {
    {1, "demo", "", "recommend an HV cable from the generator HV terminal to the switchboard panel HV input", "recommend", "RR", "p0 p1 s0", 0},
    {2, "demo", "", "recommend from the generator to the switchboard", "recommend", "RR", "p0 p1 s0", 0},
    {3, "demo", "", "connect from the switchboard panel HV input to the generator HV terminal", "recommend", "RR", "p1 p0 s0", 0},
    {4, "demo", "", "connect the generator HV terminal and the switchboard panel HV input", "recommend", "RR", "p0 p1 s0", 0},
    {5, "demo", "", "wire a signal cable from the machinery control panel signal terminal to the emergency switchboard signal terminal", "recommend", "RR", "p2 p3 s1", 0},
    {6, "demo", "", "pipe from the fuel service tank outlet to the main engine fuel inlet", "recommend", "RR", "p4 p5 s2", 0},
    {7, "demo", "", "join the fresh water tank outlet to the fresh water pump suction", "recommend", "RR", "p6 p7 s3", 0},
    {8, "demo", "", "connect the signal", "recommend", "RR", "p2 p3 s1", 0},
    {9, "demo", "", "recommend the fresh water system", "recommend", "RR", "p6 p7 s3", 0},
    {10, "demo", "", "recommend an HV cable", "recommend", "RR", "p0 p1 s0", 0},
    {11, "demo", "", "connect the generator", "recommend", "RR", "p0 p1 s0", 0},
    {12, "demo", "", "connect the signal terminals", "recommend", "RR", "p2 p3 s1", 0},
    {13, "demo", "", "connect the switchboard", "recommend", "AMB", "port p1 p3", 0},
    {14, "demo", "", "connect the terminal", "recommend", "AMB", "port p0 p2 p3", 0},
    {15, "demo", "", "recommend", "recommend", "AMB", "pair p0 p1;p4 p5;p6 p7;p2 p3", 0},
    {16, "demo", "", "recommend from the generator to the machinery control panel signal terminal", "recommend", "ERR", "NL_SYS_MISMATCH", 0},
    {17, "demo", "", "wire an HV cable from the machinery control panel signal terminal to the emergency switchboard signal terminal", "recommend", "ERR", "NL_NO_MATCH", 0},
    {18, "demo", "", "recommend from the generator to the switchboard at coordinates (100, 200, 300)", "", "ERR", "NL_NUMERIC", 2},
    {19, "demo", "", "connect from the generator to the switchboard through the point x=1200", "", "ERR", "NL_NUMERIC", 2},
    {20, "demo", "", "recommend from the generator to the switchboard with a 50mm radius", "", "ERR", "NL_NUMERIC", 2},
    {21, "demo", "", "make the HV cable tray a preferred corridor", "prefer", "CO", "t0 1", 0},
    {22, "demo", "", "make the fuel pipe rack a forbidden zone", "forbid", "CO", "t2 0", 0},
    {23, "demo", "", "make the cable tray a preferred corridor", "prefer", "AMB", "solid t0 t1", 0},
    {24, "demo", "t1", "make it a forbidden zone", "forbid", "CO", "t1 0", 0},
    {25, "demo", "", "make it a preferred corridor", "prefer", "ERR", "NL_MISSING_ARG", 0},
    {26, "R", "", "check the generator run", "verify", "VR", "r0", 0},
    {27, "R", "", "commit the last run", "commit", "CM", "r2", 0},
    {28, "R", "", "score the second run", "score", "SC", "r1", 0},
    {29, "R", "r1", "why did it fail", "why", "VR", "r1", 0},
    {30, "R", "", "why did it fail", "why", "ERR", "NL_MISSING_ARG", 0},
    {31, "R", "", "reverify the signal run", "reverify", "RV", "r1", 0},
    {32, "R", "", "list the runs", "list", "LIST", "", 0},
    {33, "R", "", "undo", "undo", "UNDO", "", 0},
    {34, "R", "", "redo", "redo", "REDO", "", 0},
    {35, "R", "", "make the HV run and the signal run redundant", "group", "GRP", "r0 nl-r0 r1 nl-r0", 0},
    {36, "R", "", "check the first run", "verify", "VR", "r0", 0},
    {37, "R", "", "check the 3rd run", "verify", "VR", "r2", 0},
    {38, "R", "", "check the fourth run", "verify", "ERR", "NL_NO_MATCH", 0},
    {39, "U", "", "check run 01JQZX7M", "verify", "VR", "01JQZX7M3K8P2V9D4N6R5T0W1Y", 0},
    {40, "ship_tanker", "", "pipe from the cargo oil pump 1 discharge to the cargo oil pump 3 suction", "recommend", "RR", "p0 p1 s0", 0},
    {41, "ship_tanker", "", "connect pump 1 to pump 3", "recommend", "RR", "p0 p1 s0", 0},
    {42, "ship_tanker", "", "connect the pumps", "recommend", "AMB", "port p0 p1 p2 p3 p5", 0},
    {43, "ship_tanker", "", "recommend from the starter panel A HV output to the stripping pump motor terminal", "recommend", "RR", "p4 p5 s2", 0},
    {44, "bld_house", "", "pipe from the washing machine drain to the sewage sump inlet", "recommend", "RR", "p2 p3 s1", 0},
    {45, "bld_house", "", "pipe from the sewage sump inlet to the washing machine drain", "recommend", "RR", "p2 p3 s1", 1},
    {46, "bld_apt", "", "pipe from the new sewage riser top to the new sewage riser bottom", "recommend", "RR", "p0 p1 s0", 0},
    {47, "bld_apt", "", "connect the riser", "recommend", "AMB", "port p0 p1 p2", 0},
    {48, "bld_apt", "", "pipe from the water supply riser branch to the level 5 valve cabinet inlet", "recommend", "RR", "p2 p3 s1", 0},
    {49, "bld_factory", "", "pipe from the air compressor discharge to the air tank inlet", "recommend", "RR", "p2 p3 s1", 0},
    {50, "bld_factory", "", "connect the air", "recommend", "RR", "p2 p3 s1", 0},
    {51, "bld_office", "", "wire from the communication rack output to the printer network terminal", "recommend", "RR", "p0 p1 s0", 0},
    {52, "bld_office", "", "connect the lighting", "recommend", "RR", "p2 p3 s1", 0},
    {53, "car_sedan", "", "recommend from the HV inverter output to the transmission motor terminal", "recommend", "RR", "p0 p1 s0", 0},
    {54, "car_ev", "", "recommend from the battery pack HV output to the rear motor HV terminal", "recommend", "RR", "p0 p1 s0", 0},
    {55, "car_bus", "", "connect the left seat lighting terminal to the right seat lighting terminal", "recommend", "RR", "p2 p3 s1", 0},
    {56, "car_bus", "", "connect the lighting", "recommend", "RR", "p2 p3 s1", 0},
    {57, "ship_ferry", "", "wire from the corridor terminal cabinet A signal to the corridor terminal cabinet B signal", "recommend", "RR", "p2 p3 s1", 0},
    {58, "ship_workboat", "", "from the generator output terminal to the switchboard input terminal", "recommend", "RR", "p0 p1 s0", 3},
    {59, "ship_naval", "", "wire the signal from the radar signal terminal to the power converter signal terminal", "recommend", "RR", "p2 p3 s1", 0},
    {60, "ship_naval", "", "connect the radar", "recommend", "AMB", "port p0 p2", 0},
    {61, "car_truck", "", "pipe from the engine fuel inlet to the fuel tank outlet", "recommend", "RR", "p2 p3 s1", 0},
    {62, "demo", "", "connect all", "queue", "Q", "p0 p1 s0;p4 p5 s2;p6 p7 s3;p2 p3 s1", 0},
    {63, "demo", "", "connect all HV", "queue", "Q", "p0 p1 s0", 0},
    {64, "demo", "", "wire every signal cable", "queue", "Q", "p2 p3 s1", 0},
    {65, "demo", "", "", "", "ERR", "NL_NO_INTENT", 0},
    {66, "demo", "", "hello", "", "ERR", "NL_NO_INTENT", 0},
    {67, "S1", "", "recommend from the generator to the switchboard", "recommend", "ERR", "NL_NO_SPEC", 0},
    {68, "S2", "", "recommend from the generator to the switchboard", "recommend", "AMB", "spec s0 s9", 0},
    {69, "R", "", "connect from the generator", "recommend", "ERR", "NL_MISSING_ARG", 0},
    {70, "R", "", "connect all", "queue", "Q", "p6 p7 s3", 0},
    {71, "R", "", "why did the generator run fail", "why", "VR", "r0", 0},
    {72, "demo", "", "from the generator HV terminal to the switchboard panel HV input", "recommend", "RR", "p0 p1 s0", 3},
    {73, "demo", "", "from the generator to the switchboard", "recommend", "RR", "p0 p1 s0", 3},
    {74, "demo", "", "from the switchboard panel HV input to the generator HV terminal", "recommend", "RR", "p1 p0 s0", 3},
    {75, "demo", "", "a signal cable from the machinery control panel signal terminal to the emergency switchboard signal terminal", "recommend", "RR", "p2 p3 s1", 3},
    {76, "demo", "", "from the fresh water tank outlet into the fresh water pump suction", "recommend", "RR", "p6 p7 s3", 3},
    {77, "demo", "", "from p0 to p1", "recommend", "RR", "p0 p1 s0", 3},
    {78, "bld_house", "", "from the sewage sump inlet to the washing machine drain", "recommend", "RR", "p2 p3 s1", 3},
    {79, "ship_tanker", "", "from pump 1 to pump 3", "recommend", "RR", "p0 p1 s0", 3},
    {80, "demo", "", "from the generator to the machinery control panel signal terminal", "recommend", "ERR", "NL_SYS_MISMATCH", 3},
    {81, "demo", "", "from the switchboard to the terminal", "recommend", "AMB", "pair p1 p0;p3 p2", 3},
    {82, "S1", "", "from the generator to the switchboard", "recommend", "ERR", "NL_NO_SPEC", 3},
    {83, "demo", "", "from the generator", "", "ERR", "NL_NO_INTENT", 0},
    {84, "demo", "", "to the switchboard", "", "ERR", "NL_NO_INTENT", 0},
    {85, "demo", "", "the generator and the switchboard", "recommend", "RR", "p0 p1 s0", 3},
    {86, "demo", "", "generator switchboard", "", "ERR", "NL_NO_INTENT", 0},
    {87, "demo", "", "from Seoul to Busan", "", "ERR", "NL_NO_INTENT", 0},
    {88, "demo", "", "from HV to signal", "", "ERR", "NL_NO_INTENT", 0},
    {89, "R", "", "check from the generator to the switchboard", "verify", "VR", "r0", 0},
    {90, "demo", "", "connect everything", "queue", "Q", "p0 p1 s0;p4 p5 s2;p6 p7 s3;p2 p3 s1", 0},
    {91, "demo", "", "connect all the signal", "queue", "Q", "p2 p3 s1", 0},
    {92, "R", "", "link everything", "queue", "Q", "p6 p7 s3", 0},
    {93, "R", "", "connect all HV", "queue", "ERR", "NL_NO_MATCH", 0},
    {94, "demo", "", "connect again", "recommend", "AMB", "pair p0 p1;p4 p5;p6 p7;p2 p3", 0},
    {95, "demo", "", "all", "", "ERR", "NL_NO_INTENT", 0},
    {96, "R", "", "check all", "verify", "ERR", "NL_MISSING_ARG", 0},
    {97, "demo", "", "everything from the generator to the switchboard", "queue", "Q", "p0 p1 s0", 3},
    {98, "demo", "", "the generator with the switchboard panel HV input", "recommend", "RR", "p0 p1 s0", 3},
    {99, "demo", "", "the switchboard panel HV input and the generator HV terminal", "recommend", "RR", "p1 p0 s0", 3},
    {100, "demo", "", "the fresh water tank outlet and the fresh water pump suction", "recommend", "RR", "p6 p7 s3", 3},
    {101, "demo", "", "the generator and the machinery control panel signal terminal", "recommend", "ERR", "NL_SYS_MISMATCH", 3},
    {102, "demo", "", "the switchboard and the terminal", "recommend", "AMB", "pair p1 p0;p3 p2", 3},
    {103, "demo", "", "the generator and", "", "ERR", "NL_NO_INTENT", 0},
    {104, "demo", "", "the generator from the switchboard", "", "ERR", "NL_NO_INTENT", 0},
    {105, "demo", "", "do all", "queue", "Q", "p0 p1 s0;p4 p5 s2;p6 p7 s3;p2 p3 s1", 0},
    {106, "demo", "", "do all signal", "queue", "Q", "p2 p3 s1", 0},
    {107, "R", "", "please do everything", "queue", "Q", "p6 p7 s3", 0},
    {108, "demo", "", "do them all", "queue", "Q", "p0 p1 s0;p4 p5 s2;p6 p7 s3;p2 p3 s1", 0},
    {109, "demo", "", "do it all", "queue", "Q", "p0 p1 s0;p4 p5 s2;p6 p7 s3;p2 p3 s1", 0},
    {110, "demo", "", "do every pair", "queue", "Q", "p0 p1 s0;p4 p5 s2;p6 p7 s3;p2 p3 s1", 0},
    {111, "demo", "", "do", "", "ERR", "NL_NO_INTENT", 0},
    {112, "demo", "", "do the generator", "", "ERR", "NL_NO_INTENT", 0},
    {113, "demo", "", "all sea water", "", "ERR", "NL_NO_INTENT", 0},
    {114, "demo", "", "recommend everything from the generator to the switchboard", "queue", "Q", "p0 p1 s0", 0},
    {115, "demo", "", "connect all of the switchboard", "queue", "Q", "p0 p1 s0;p2 p3 s1", 0},
    {116, "demo", "", "everything from the terminal to the generator", "queue", "ERR", "NL_NO_MATCH", 3},
    {117, "demo", "", "connect all communication generator", "queue", "ERR", "NL_NO_MATCH", 0},
    {118, "ship_naval", "", "connect everything from the radar to the power converter", "queue", "Q", "p2 p3 s1", 0},
    {119, "R", "", "connect everything from the generator to the switchboard", "queue", "ERR", "NL_NO_MATCH", 0},
    {120, "demo", "", "the generator and the switchboard, all of them", "queue", "Q", "p0 p1 s0", 3},
    {121, "demo", "", "everything from p0 to p1", "queue", "Q", "p0 p1 s0", 3},
    {122, "demo", "", "connect all of the generator and the switchboard and the fresh water tank outlet", "queue", "AMB", "port p0 p1 p3 p6", 0},
    {123, "demo", "", "all generator", "", "ERR", "NL_NO_INTENT", 0},
    {124, "demo", "", "the generator and signal", "", "ERR", "NL_NO_INTENT", 0},
    {125, "demo", "", "do from the generator to the switchboard", "recommend", "RR", "p0 p1 s0", 3},
    {126, "C", "", "make the HV cable tray a preferred corridor", "prefer", "CO", "t0 1", 0},
    {127, "C", "", "make the corridor shelf a forbidden zone", "forbid", "CO", "x0 0", 0},
    {128, "car_sedan", "", "connect the fuse boxes", "recommend", "RR", "p2 p3 s1", 0},
    {129, "demo", "", "connect the outlet of the fuel service tank", "recommend", "RR", "p4 p5 s2", 0},
    {130, "demo", "", "the generator to the switchboard", "recommend", "RR", "p0 p1 s0", 3},
    {131, "V", "", "connect the check valve outlet to the check valve inlet", "recommend", "RR", "p4 p5 s2", 0},
    {132, "R", "r1", "check it again", "reverify", "RV", "r1", 0},
    {133, "demo", "", "connect all high voltage", "queue", "Q", "p0 p1 s0", 0},
    {134, "bld_house", "", "connect the waste water", "recommend", "RR", "p2 p3 s1", 0},
    {135, "bld_house", "", "connect the water", "recommend", "RR", "p0 p1 s0", 0},
};

bool mutates_of(const std::string& intent) {
  return intent == "redo" || intent == "undo" || intent == "reverify" || intent == "commit" ||
         intent == "forbid" || intent == "prefer" || intent == "group" || intent == "queue" ||
         intent == "recommend";
}

std::vector<std::string> split_ws(const std::string& s) {
  std::vector<std::string> o;
  std::string cur;
  for (char c : s) {
    if (c == ' ') {
      if (!cur.empty()) o.push_back(cur);
      cur.clear();
    } else
      cur.push_back(c);
  }
  if (!cur.empty()) o.push_back(cur);
  return o;
}

Json rr_json(const std::string& a, const std::string& b, const std::string& spec) {
  Json j = Json::obj();
  j.o["a_port"] = Json::str(a);
  j.o["b_port"] = Json::str(b);
  j.o["seed"] = Json::number(0);
  j.o["spec_id"] = Json::str(spec);
  return j;
}

NlRef ref_of(const std::string& role, const std::string& id) {
  NlRef r;
  r.role = role;
  r.id = id;
  r.label = id;
  return r;
}

std::string canon(const NlParse& p) {
  std::ostringstream o;
  o << (p.ok ? "ok" : "bad") << " intent=" << p.intent << " mut=" << (p.mutates ? 1 : 0)
    << " err=" << p.error_code << " cmds=";
  for (size_t i = 0; i < p.cmds.size(); ++i) {
    if (i) o << ";";
    o << p.cmds[i].cmd << dump_json(p.cmds[i].payload);
  }
  o << " alts=";
  for (size_t i = 0; i < p.alternatives.size(); ++i) {
    if (i) o << "|";
    o << "(";
    for (size_t k = 0; k < p.alternatives[i].refs.size(); ++k) {
      if (k) o << ",";
      o << p.alternatives[i].refs[k].id;
    }
    o << ")";
  }
  return o.str();
}

NlParse expect_parse(const Gold& g) {
  NlParse p;
  p.intent = g.intent ? g.intent : "";
  p.mutates = mutates_of(p.intent);
  p.message = "x";
  const std::string kind = g.kind;
  const std::string arg = g.arg ? g.arg : "";
  if (kind == "ERR") {
    p.error_code = arg;
    return p;
  }
  if (kind == "AMB") {
    p.error_code = "NL_AMBIGUOUS";
    auto bits = split_ws(arg);
    REQUIRE(bits.size() >= 2);
    const std::string mode = bits[0];
    if (mode == "pair") {
      std::string rest = arg.substr(mode.size());
      if (!rest.empty() && rest[0] == ' ') rest.erase(rest.begin());
      std::string cur;
      std::vector<std::string> pairs;
      for (char c : rest) {
        if (c == ';') {
          pairs.push_back(cur);
          cur.clear();
        } else
          cur.push_back(c);
      }
      if (!cur.empty()) pairs.push_back(cur);
      for (auto& pr : pairs) {
        auto ab = split_ws(pr);
        REQUIRE(ab.size() == 2);
        NlAlt alt;
        alt.label = pr;
        alt.refs.push_back(ref_of("a_port", ab[0]));
        alt.refs.push_back(ref_of("b_port", ab[1]));
        p.alternatives.push_back(std::move(alt));
      }
      return p;
    }
    const std::string role = mode == "port" ? "port" : mode == "spec" ? "spec" : mode == "solid" ? "solid" : "run";
    for (size_t i = 1; i < bits.size(); ++i) {
      NlAlt alt;
      alt.label = bits[i];
      alt.refs.push_back(ref_of(role, bits[i]));
      p.alternatives.push_back(std::move(alt));
    }
    return p;
  }
  p.ok = true;
  auto add_run = [&](const char* cmd, const std::string& id) {
    NlCmd c;
    c.cmd = cmd;
    c.payload = Json::obj();
    c.payload.o["run_id"] = Json::str(id);
    p.cmds.push_back(std::move(c));
  };
  if (kind == "RR") {
    auto t = split_ws(arg);
    REQUIRE(t.size() == 3);
    NlCmd c;
    c.cmd = "RecommendRun";
    c.payload = rr_json(t[0], t[1], t[2]);
    p.cmds.push_back(std::move(c));
  } else if (kind == "Q") {
    NlCmd c;
    c.cmd = "RecommendQueue";
    c.payload = Json::obj();
    c.payload.o["jobs"] = Json::arr();
    std::string cur;
    std::vector<std::string> jobs;
    for (char ch : arg) {
      if (ch == ';') {
        jobs.push_back(cur);
        cur.clear();
      } else
        cur.push_back(ch);
    }
    if (!cur.empty()) jobs.push_back(cur);
    for (auto& jb : jobs) {
      auto t = split_ws(jb);
      REQUIRE(t.size() == 3);
      c.payload.o["jobs"].a.push_back(rr_json(t[0], t[1], t[2]));
    }
    p.cmds.push_back(std::move(c));
  } else if (kind == "CO") {
    auto t = split_ws(arg);
    REQUIRE(t.size() == 2);
    NlCmd c;
    c.cmd = "SetCorridor";
    c.payload = Json::obj();
    c.payload.o["prefer"] = Json::boolean(t[1] == "1");
    c.payload.o["solid"] = Json::str(t[0]);
    p.cmds.push_back(std::move(c));
  } else if (kind == "VR")
    add_run("VerifyReport", arg);
  else if (kind == "SC")
    add_run("ScoreRun", arg);
  else if (kind == "CM")
    add_run("CommitRun", arg);
  else if (kind == "RV")
    add_run("Reverify", arg);
  else if (kind == "LIST" || kind == "UNDO" || kind == "REDO") {
    NlCmd c;
    c.cmd = kind == "LIST" ? "ListRuns" : kind == "UNDO" ? "Undo" : "Redo";
    c.payload = Json::obj();
    p.cmds.push_back(std::move(c));
  } else if (kind == "GRP") {
    auto t = split_ws(arg);
    REQUIRE(t.size() == 4);
    for (int i = 0; i < 4; i += 2) {
      NlCmd c;
      c.cmd = "SetRunGroup";
      c.payload = Json::obj();
      c.payload.o["group"] = Json::str(t[i + 1]);
      c.payload.o["run_id"] = Json::str(t[i]);
      p.cmds.push_back(std::move(c));
    }
  } else
    FAIL("bad gold kind " << kind);
  return p;
}

Document nl_demo_doc(const std::string& kind) {
  const DemoSceneUi* sc = find_demo_ui(kind);
  REQUIRE(sc != nullptr);
  Document d;
  std::map<SystemKind, std::string> spec_of;
  int si = 0;
  for (int i = 0; i < sc->nport; ++i) {
    const DemoUiPort& sp = sc->ports[i];
    if (!spec_of.count(sp.sys)) {
      Spec s;
      s.id = "s" + std::to_string(si);
      s.od_mm = sp.od_mm;
      s.r_min_mm = sp.r_min_mm;
      s.sys = sp.sys;
      s.solver = std::string(sp.solver) == "pipe" ? SolverKind::pipe : SolverKind::cable;
      spec_of[sp.sys] = s.id;
      d.specs[s.id] = s;
      ++si;
    }
    Port p;
    p.id = "p" + std::to_string(i);
    p.name = sp.name;
    p.sys = sp.sys;
    p.p_local = {sp.x, sp.y, sp.z};
    p.axis_local = {sp.ax, sp.ay, sp.az};
    p.instance_id = "";
    p.spec_id = spec_of[sp.sys];
    d.ports[p.id] = p;
  }
  for (int k = 0; k < sc->ntray; ++k) {
    Instance inst;
    inst.id = "t" + std::to_string(k);
    inst.name = sc->trays[k].name;
    d.instances[inst.id] = inst;
    Corridor c;
    c.id = "c" + std::to_string(k);
    c.solid_id = inst.id;
    c.prefer = true;
    d.corridors[c.id] = c;
  }
  return d;
}

void add_run(Document& d, const char* id, const char* a, const char* b, const char* spec, SystemKind sys,
             RunStatus st) {
  Run r;
  r.id = id;
  r.a_port = a;
  r.b_port = b;
  r.spec_id = spec;
  r.sys = sys;
  r.status = st;
  r.solver = is_pipe_system(sys) ? SolverKind::pipe : SolverKind::cable;
  d.runs[id] = r;
}

Document doc_named(const std::string& name) {
  if (name == "R") {
    Document d = nl_demo_doc("demo");
    add_run(d, "r0", "p0", "p1", "s0", SystemKind::hv, RunStatus::verified);
    add_run(d, "r1", "p2", "p3", "s1", SystemKind::lv_signal, RunStatus::draft);
    add_run(d, "r2", "p4", "p5", "s2", SystemKind::fuel, RunStatus::stale);
    return d;
  }
  if (name == "S1") {
    Document d = nl_demo_doc("demo");
    d.specs.erase("s0");
    d.ports.at("p0").spec_id.clear();
    d.ports.at("p1").spec_id.clear();
    return d;
  }
  if (name == "S2") {
    Document d = nl_demo_doc("demo");
    d.ports.at("p0").spec_id.clear();
    Spec s;
    s.id = "s9";
    s.od_mm = 20;
    s.r_min_mm = 160;
    s.sys = SystemKind::hv;
    s.solver = SolverKind::cable;
    d.specs["s9"] = s;
    return d;
  }
  if (name == "U") {
    Document d = nl_demo_doc("demo");
    add_run(d, "01JQZX7M3K8P2V9D4N6R5T0W1Y", "p0", "p1", "s0", SystemKind::hv, RunStatus::verified);
    return d;
  }
  if (name == "C") {
    Document d = nl_demo_doc("demo");
    Instance inst;
    inst.id = "x0";
    inst.name = "Corridor shelf";
    d.instances[inst.id] = inst;
    return d;
  }
  if (name == "V") {
    Document d = nl_demo_doc("demo");
    d.ports.at("p4").name = "Check valve outlet";
    d.ports.at("p5").name = "Check valve inlet";
    return d;
  }
  return nl_demo_doc(name);
}

template <class Map>
void refill_rev(Map& dst) {
  Map src = dst;
  dst.clear();
  dst.reserve(1024);
  std::vector<std::string> ids;
  for (auto& kv : src) ids.push_back(kv.first);
  std::sort(ids.begin(), ids.end(), std::greater<std::string>());
  for (auto& id : ids) dst.emplace(id, src.at(id));
}

Document scrambled(const Document& d) {
  Document o = d;
  refill_rev(o.bodies);
  refill_rev(o.instances);
  refill_rev(o.ports);
  refill_rev(o.specs);
  refill_rev(o.runs);
  refill_rev(o.segments);
  refill_rev(o.corridors);
  return o;
}

const char* kFuzzDocs[] = {"demo", "ship_tanker", "bld_house", "bld_apt", "ship_naval", "R"};
const char* kCoord[] = {"(100,", "200,", "300)", "x=1200", "z450", "r=50", "24mm", "2.5", "-300"};
const char* kNoise[] = {"um", "then", "some", "quickly", "please", "🙂", "coordinates", "position"};
// Every command word of the window.
const char* kIntentKw[] = {"redo",      "re-do",     "undo",       "revert",         "cancel",   "rollback",
                           "reverify",  "re-verify", "recheck",    "re-check",       "list",     "why",
                           "reason",    "cause",     "check",      "verify",         "inspect",  "score",
                           "rate",      "commit",    "confirm",    "accept",         "finalize", "finalise",
                           "forbid",    "forbidden", "ban",        "prohibit",       "keep-out", "no-go",
                           "exclude",   "prefer",    "preferred",  "favor",          "favour",   "redundant",
                           "redundancy", "all",      "every",      "everything",     "each",     "recommend",
                           "recommendation", "connect", "connection", "route",       "routing",  "wire",
                           "wiring",    "pipe",      "piping",     "link",           "join"};
// Words that are a command only beside another word: "do" with a queue word, "again" with a verify word.
const char* kHelpKw[] = {"do", "again"};
const char* kSysKw[] = {"hv",         "high-voltage", "high",   "voltage", "signal", "communication",
                        "comms",      "power",        "fuel",   "cargo",   "oil",    "water",
                        "freshwater", "seawater",     "potable", "waste",  "wastewater", "sewage",
                        "drain",      "drainage",     "air",    "pneumatic"};
// The words before and after a name word that tie names together.
const char* kBefore[] = {"from ", "to ", "into ", "onto ", "until ", "till ", "the ", "a ", "an ", "of ", "", ""};
const char* kAfter[] = {" and", " with", "", "", "", ""};

uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// The words of a sentence in lower case, cut at spaces and at , . ? ! ; : ( ) [ ] { } " '.
std::vector<std::string> words_of(const std::string& s) {
  std::vector<std::string> o;
  std::string cur;
  for (char c : s) {
    if (c == ' ' || std::string(",.?!;:()[]{}\"'").find(c) != std::string::npos) {
      if (!cur.empty()) o.push_back(cur);
      cur.clear();
    } else
      cur.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c);
  }
  if (!cur.empty()) o.push_back(cur);
  return o;
}

std::vector<std::string> doc_ids(const Document& d) {
  std::vector<std::string> ids;
  for (auto& kv : d.ports) ids.push_back(kv.first);
  for (auto& kv : d.specs) ids.push_back(kv.first);
  for (auto& kv : d.runs) ids.push_back(kv.first);
  for (auto& kv : d.instances) ids.push_back(kv.first);
  std::sort(ids.begin(), ids.end());
  return ids;
}

std::vector<std::string> name_toks(const Document& d) {
  std::set<std::string> s;
  auto take = [&](const std::string& name) {
    std::string cur;
    for (char c : name) {
      if (c == ' ') {
        if (!cur.empty()) s.insert(cur);
        cur.clear();
      } else
        cur.push_back(c);
    }
    if (!cur.empty()) s.insert(cur);
  };
  for (auto& kv : d.ports) take(kv.second.name);
  for (auto& kv : d.instances) take(kv.second.name);
  return std::vector<std::string>(s.begin(), s.end());
}

bool starts_with(const std::string& s, const char* pfx) {
  const size_t n = std::char_traits<char>::length(pfx);
  return s.size() >= n && s.compare(0, n, pfx) == 0;
}

void check_str_id(const std::string& key, const std::string& s, const Document& d) {
  if (key == "a_port" || key == "b_port" || key == "port") {
    REQUIRE(d.ports.count(s) == 1);
  } else if (key == "spec_id" || key == "spec") {
    REQUIRE(d.specs.count(s) == 1);
  } else if (key == "run_id" || key == "run") {
    REQUIRE(d.runs.count(s) == 1);
  } else if (key == "solid") {
    REQUIRE(d.instances.count(s) == 1);
  } else if (key == "group") {
    bool ok = false;
    if (starts_with(s, "nl-")) ok = d.runs.count(s.substr(3)) == 1;
    if (!ok)
      for (auto& kv : d.runs)
        if (kv.second.redundancy_group == s) ok = true;
    REQUIRE(ok);
  }
}

void check_json_val(const Json& j, const std::string& key, const Document& d) {
  if (j.kind == Json::NUM) {
    REQUIRE(key == "seed");
    REQUIRE(j.n == 0);
  } else if (j.kind == Json::BOOL) {
    REQUIRE(key == "prefer");
  } else if (j.kind == Json::STR) {
    check_str_id(key, j.s, d);
  } else if (j.kind == Json::ARR) {
    if (key == "jobs") {
      const auto& allow = nl_whitelist().at("RecommendRun");
      for (auto& e : j.a) {
        REQUIRE(e.kind == Json::OBJ);
        for (auto& kv : e.o) {
          REQUIRE(std::find(allow.begin(), allow.end(), kv.first) != allow.end());
          check_json_val(kv.second, kv.first, d);
        }
      }
    } else {
      for (auto& e : j.a) check_json_val(e, key, d);
    }
  } else if (j.kind == Json::OBJ) {
    for (auto& kv : j.o) check_json_val(kv.second, kv.first, d);
  }
}

const char* kErrs[] = {"NL_NUMERIC", "NL_NO_INTENT", "NL_NO_MATCH", "NL_AMBIGUOUS",
                       "NL_MISSING_ARG", "NL_SYS_MISMATCH", "NL_NO_SPEC"};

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

std::string pack_path() { return std::string(OBRUSSA_PACKS_DIR) + "/automotive.v1.json"; }

Session fresh() {
  Session s;
  std::string err;
  REQUIRE(s.load_pack_file(pack_path(), &err));
  REQUIRE(err.empty());
  s.new_document();
  return s;
}

}  // namespace

TEST_CASE("NL golden", "[nl]") {
  int nfail = 0;
  for (const Gold& g : kGold) {
    INFO("row " << g.row << " " << g.text);
    Document doc = doc_named(g.doc);
    NlContext ctx;
    ctx.selected_id = g.ctx ? g.ctx : "";
    NlParse got = parse_nl(doc, g.text, ctx);
    NlParse exp = expect_parse(g);
    const bool summary = canon(got) == canon(exp);
    CHECK(canon(got) == canon(exp));
    bool msg = true;
    if (g.flag == 1) {
      msg = got.message.find("high end") != std::string::npos;
      CHECK(msg);
    } else if (g.flag == 2) {
      msg = got.message.find("coordinates") != std::string::npos || got.message.find("Numbers") != std::string::npos;
      CHECK(msg);
    } else if (g.flag == 3) {
      msg = got.message.find("No command word") != std::string::npos;
      CHECK(msg);
      const bool same = canon(parse_nl(doc, std::string(g.text) + " recommend", ctx)) == canon(got);
      CHECK(same);
      msg = msg && same;
    }
    CHECK_FALSE(got.message.empty());
    if (!summary || !msg) ++nfail;
  }
  if (nfail) FAIL(nfail << " golden rows failed");
}

TEST_CASE("NL fuzz", "[nl]") {
  std::map<std::string, Document> docs;
  std::map<std::string, std::vector<std::string>> names;
  std::map<std::string, std::vector<std::string>> ids;
  for (const char* k : kFuzzDocs) {
    docs[k] = doc_named(k);
    names[k] = name_toks(docs[k]);
    ids[k] = doc_ids(docs[k]);
  }
  std::vector<std::string> pool_kw;
  for (auto* s : kIntentKw) pool_kw.push_back(s);
  for (auto* s : kSysKw) pool_kw.push_back(s);
  for (auto* s : kHelpKw) pool_kw.push_back(s);
  constexpr int N = 2000;
  int n_ok = 0;
  std::map<std::string, int> by_err, by_intent;
  int bad_inv = 0;
  int n_verbless = 0;
  int n_verbless_queue = 0;
  for (int i = 0; i < N; ++i) {
    INFO("fuzz " << i);
    uint64_t st = static_cast<uint64_t>(i);
    auto nxt = [&] { return splitmix64(st); };
    const char* dk = kFuzzDocs[nxt() % 6];
    const Document& doc = docs[dk];
    const auto& nt = names[dk];
    bool coord = false;
    std::string sentence;
    const int ntok = 1 + static_cast<int>(nxt() % 8);
    for (int t = 0; t < ntok; ++t) {
      if (t) sentence.push_back(' ');
      const int kind = static_cast<int>(nxt() % 10);
      if (kind < 4 && !nt.empty()) {
        sentence += kBefore[nxt() % (sizeof(kBefore) / sizeof(kBefore[0]))];
        sentence += nt[nxt() % nt.size()];
        sentence += kAfter[nxt() % (sizeof(kAfter) / sizeof(kAfter[0]))];
      } else if (kind < 7) {
        sentence += pool_kw[nxt() % pool_kw.size()];
      } else if (kind == 7) {
        sentence += kCoord[nxt() % (sizeof(kCoord) / sizeof(kCoord[0]))];
        coord = true;
      } else {
        sentence += kNoise[nxt() % (sizeof(kNoise) / sizeof(kNoise[0]))];
      }
    }
    if ((nxt() % 100) < 5) sentence.append("\xff\xfe", 2);
    NlContext ctx;
    if ((nxt() % 3) == 0 && !ids[dk].empty()) ctx.selected_id = ids[dk][nxt() % ids[dk].size()];
    NlParse p;
    REQUIRE_NOTHROW(p = parse_nl(doc, sentence, ctx));
    if (p.ok) {
      if (!p.error_code.empty() || p.cmds.empty()) ++bad_inv;
      REQUIRE(p.error_code.empty());
      REQUIRE_FALSE(p.cmds.empty());
      ++n_ok;
    } else {
      if (!p.cmds.empty()) ++bad_inv;
      REQUIRE(p.cmds.empty());
      bool known = false;
      for (auto* e : kErrs)
        if (p.error_code == e) known = true;
      if (!known) ++bad_inv;
      REQUIRE(known);
    }
    REQUIRE_FALSE(p.message.empty());
    for (auto& c : p.cmds) {
      auto wit = nl_whitelist().find(c.cmd);
      REQUIRE(wit != nl_whitelist().end());
      for (auto& kv : c.payload.o)
        REQUIRE(std::find(wit->second.begin(), wit->second.end(), kv.first) != wit->second.end());
      check_json_val(c.payload, "", doc);
    }
    const bool amb = p.error_code == "NL_AMBIGUOUS";
    if (amb != (p.alternatives.size() >= 2)) ++bad_inv;
    REQUIRE(amb == (p.alternatives.size() >= 2));
    if (coord) {
      if (p.error_code != "NL_NUMERIC") ++bad_inv;
      REQUIRE(p.error_code == "NL_NUMERIC");
    }
    bool has_kw = false;
    for (const std::string& w : words_of(sentence))
      for (auto* k : kIntentKw)
        if (w == k) has_kw = true;
    const bool verbless_msg = p.message.find("No command word") != std::string::npos;
    if ((!has_kw && p.error_code != "NL_NO_INTENT" && p.error_code != "NL_NUMERIC") || verbless_msg) {
      ++n_verbless;
      if (p.intent == "queue") ++n_verbless_queue;
      const bool same = canon(parse_nl(doc, sentence + " recommend", ctx)) == canon(p) && verbless_msg;
      if (!same) ++bad_inv;
      REQUIRE(same);
    }
    const std::string d1 = dump_json(nl_to_json(p));
    const std::string d2 = dump_json(nl_to_json(parse_nl(doc, sentence, ctx)));
    if (d1 != d2) ++bad_inv;
    REQUIRE(d1 == d2);
    if (p.ok)
      by_intent[p.intent.empty() ? "(empty)" : p.intent]++;
    else
      by_err[p.error_code]++;
  }
  std::ostringstream line;
  line << "NL fuzz n=" << N << " ok=" << n_ok << " ";
  for (auto& kv : by_err) line << kv.first << "=" << kv.second << " ";
  for (auto& kv : by_intent) line << "intent." << kv.first << "=" << kv.second << " ";
  line << "verbless=" << n_verbless << " verbless_queue=" << n_verbless_queue << " inv=" << bad_inv;
  WARN(line.str());
  std::printf("%s\n", line.str().c_str());
  REQUIRE(bad_inv == 0);
}

TEST_CASE("NL determinism", "[nl]") {
  for (const Gold& g : kGold) {
    INFO("row " << g.row);
    Document doc = doc_named(g.doc);
    Document rev = scrambled(doc);
    NlContext ctx;
    ctx.selected_id = g.ctx ? g.ctx : "";
    const std::string a = dump_json(nl_to_json(parse_nl(doc, g.text, ctx)));
    const std::string b = dump_json(nl_to_json(parse_nl(rev, g.text, ctx)));
    CHECK(a == b);
    std::string first = a;
    for (int i = 0; i < 100; ++i) {
      const std::string c = dump_json(nl_to_json(parse_nl(doc, g.text, ctx)));
      REQUIRE(c == first);
    }
  }
}

TEST_CASE("NL kernel demo recommend", "[nl]") {
  if (!require_occt("NL kernel demo recommend")) return;
  auto s = fresh();
  Json j = Json::obj();
  j.o["kind"] = Json::str("demo");
  REQUIRE(s.apply("LoadDemoScene", j).ok);
  const char* sentence = "recommend an HV cable from the generator HV terminal to the switchboard panel HV input";
  NlParse p = parse_nl(s.doc, sentence, {});
  REQUIRE(p.ok);
  REQUIRE(p.cmds.size() == 1);
  REQUIRE(p.cmds[0].cmd == "RecommendRun");
  const Json& payload = p.cmds[0].payload;
  const std::string a = payload.at("a_port").as_str();
  const std::string b = payload.at("b_port").as_str();
  REQUIRE(s.doc.ports.at(a).name == "Generator HV terminal");
  REQUIRE(s.doc.ports.at(b).name == "Switchboard panel HV input");
  REQUIRE(payload.at("spec_id").as_str() == s.doc.ports.at(a).spec_id);
  const auto before = s.doc.runs.size();
  auto o = s.apply("RecommendRun", payload);
  REQUIRE(o.ok);
  REQUIRE(s.doc.runs.size() == before + 1);
  REQUIRE(s.doc.runs.at(o.id).status == RunStatus::verified);
}
