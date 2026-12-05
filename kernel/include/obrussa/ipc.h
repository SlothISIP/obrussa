#pragma once
#include "obrussa/document.h"
#include "obrussa/json.h"
#include <cstdint>
#include <string>

namespace obrussa {

struct CmdOut {
  bool ok = true;
  std::string error;
  std::string code;
  std::string id;
  Json extra = Json::obj();
};

struct KernelListen {
  uint16_t port = 7420;
  std::string port_file;
  std::string worker_exe;
  std::string pack_path;
};

class Session;

// Line-delimited JSON over TCP 127.0.0.1. Same Command names as Session::apply.
// GetTess is the exception: JSON header then TES1 binary (not DumpDoc).
int run_kernel_server(Session* s, const KernelListen& opt);

// Worker: snapshot JSON in, SolveResult JSON out. Same solver as in-process (no RNG).
int run_solve_worker(const std::string& in_path, const std::string& out_path);

class IpcClient {
 public:
  IpcClient() = default;
  IpcClient(const IpcClient&) = delete;
  IpcClient& operator=(const IpcClient&) = delete;
  ~IpcClient() { close(); }

  bool connect_local(uint16_t port, std::string* err);
  CmdOut call(const std::string& cmd, const Json& payload = {});
  // GetTess: JSON line with extra.bytes, then that many TES1 bytes into d->tess.
  bool fetch_tess(Document* d, std::string* err = nullptr);
  void close();
  bool connected() const { return fd_ != -1; }

 private:
  bool write_all(const char* p, size_t n);
  bool read_line(std::string* line);
  bool read_exact(size_t n, std::string* out);

  intptr_t fd_ = -1;
  std::string rx_;
};

}  // namespace obrussa
