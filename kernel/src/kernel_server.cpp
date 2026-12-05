#include "obrussa/ipc.h"
#include "obrussa/json.h"
#include "obrussa/session.h"
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  uint16_t port = 7420;
  std::string pack = OBRUSSA_PACKS_DIR "/automotive.v1.json";
  std::string port_file;
  std::string solve_in;
  std::string solve_out;
  std::string oneshot_cmd;
  std::string oneshot_json;
  std::string self = argc > 0 ? argv[0] : "";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--port" && i + 1 < argc) port = static_cast<uint16_t>(std::atoi(argv[++i]));
    else if (a == "--pack" && i + 1 < argc) pack = argv[++i];
    else if (a == "--port-file" && i + 1 < argc) port_file = argv[++i];
    else if (a == "--solve" && i + 1 < argc) solve_in = argv[++i];
    else if (a == "--solve-out" && i + 1 < argc) solve_out = argv[++i];
    else if (a == "--oneshot" && i + 2 < argc) {
      oneshot_cmd = argv[++i];
      oneshot_json = argv[++i];
    }
  }
  if (!solve_in.empty()) {
    if (solve_out.empty()) solve_out = solve_in + ".out.json";
    return obrussa::run_solve_worker(solve_in, solve_out);
  }
  obrussa::Session s;
  std::string err;
  if (!s.load_pack_file(pack, &err)) {
    std::cerr << err << "\n";
    return 1;
  }
  s.new_document();
  if (!oneshot_cmd.empty()) {
    std::string jerr;
    obrussa::Json payload = obrussa::parse_json(oneshot_json, &jerr);
    if (!jerr.empty()) {
      std::cerr << jerr << "\n";
      return 1;
    }
    auto out = s.apply(oneshot_cmd, payload);
    obrussa::Json resp = obrussa::Json::obj();
    resp.o["ok"] = obrussa::Json::boolean(out.ok);
    resp.o["error"] = obrussa::Json::str(out.error);
    resp.o["code"] = obrussa::Json::str(out.code);
    resp.o["id"] = obrussa::Json::str(out.id);
    resp.o["extra"] = out.extra.kind == obrussa::Json::OBJ ? out.extra : obrussa::Json::obj();
    std::cout << obrussa::dump_json(resp) << "\n";
    return out.ok ? 0 : 1;
  }
  obrussa::KernelListen opt;
  opt.port = port;
  opt.port_file = port_file;
  opt.worker_exe = self;
  opt.pack_path = pack;
  std::cerr << std::unitbuf << "obrussa-kernel starting pack=" << s.pack.id << "\n";
  return obrussa::run_kernel_server(&s, opt);
}
