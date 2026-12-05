#include "obrussa/ipc.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#define SOCKET int
#define INVALID_SOCKET (-1)
#define closesocket close
#endif
#include <cstdint>
#include <string>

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

CmdOut cmd_from_json(const Json& resp) {
  CmdOut out;
  out.ok = resp.at("ok").as_bool(false);
  out.error = resp.at("error").as_str();
  out.code = resp.at("code").as_str();
  out.id = resp.at("id").as_str();
  if (resp.at("extra").kind == Json::OBJ) out.extra = resp.at("extra");
  return out;
}

}  // namespace

bool IpcClient::write_all(const char* p, size_t n) {
  SOCKET s = static_cast<SOCKET>(fd_);
  while (n > 0) {
    int chunk = n > 1u << 20 ? 1 << 20 : static_cast<int>(n);
    int k = send(s, p, chunk, 0);
    if (k <= 0) return false;
    p += k;
    n -= static_cast<size_t>(k);
  }
  return true;
}

bool IpcClient::read_line(std::string* line) {
  SOCKET s = static_cast<SOCKET>(fd_);
  for (;;) {
    auto pos = rx_.find('\n');
    if (pos != std::string::npos) {
      *line = rx_.substr(0, pos);
      rx_.erase(0, pos + 1);
      return true;
    }
    char tmp[4096];
    int n = recv(s, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    rx_.append(tmp, tmp + n);
  }
}

bool IpcClient::read_exact(size_t n, std::string* out) {
  SOCKET s = static_cast<SOCKET>(fd_);
  while (rx_.size() < n) {
    char tmp[65536];
    int k = recv(s, tmp, sizeof(tmp), 0);
    if (k <= 0) return false;
    rx_.append(tmp, tmp + k);
  }
  *out = rx_.substr(0, n);
  rx_.erase(0, n);
  return true;
}

bool IpcClient::connect_local(uint16_t port, std::string* err) {
  close();
  wsa_once();
  SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == INVALID_SOCKET) {
    if (err) *err = "socket";
    return false;
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (err) *err = "connect";
    closesocket(s);
    return false;
  }
  fd_ = static_cast<intptr_t>(s);
  return true;
}

CmdOut IpcClient::call(const std::string& cmd, const Json& payload) {
  CmdOut o;
  if (fd_ == -1) {
    o.ok = false;
    o.code = "IPC_DOWN";
    o.error = "not connected";
    return o;
  }
  Json msg = Json::obj();
  msg.o["cmd"] = Json::str(cmd);
  msg.o["payload"] = payload.kind == Json::OBJ ? payload : Json::obj();
  auto line = dump_json(msg) + "\n";
  if (!write_all(line.c_str(), line.size())) {
    o.ok = false;
    o.code = "IPC_DOWN";
    o.error = "send";
    return o;
  }
  std::string resp_line;
  if (!read_line(&resp_line)) {
    o.ok = false;
    o.code = "IPC_DOWN";
    o.error = "recv";
    return o;
  }
  std::string err;
  Json resp = parse_json(resp_line, &err);
  return cmd_from_json(resp);
}

bool IpcClient::fetch_tess(Document* d, std::string* err) {
  if (!d) {
    if (err) *err = "no doc";
    return false;
  }
  if (fd_ == -1) {
    if (err) *err = "not connected";
    return false;
  }
  Json msg = Json::obj();
  msg.o["cmd"] = Json::str("GetTess");
  msg.o["payload"] = Json::obj();
  auto line = dump_json(msg) + "\n";
  if (!write_all(line.c_str(), line.size())) {
    if (err) *err = "send";
    return false;
  }
  std::string resp_line;
  if (!read_line(&resp_line)) {
    if (err) *err = "recv";
    return false;
  }
  std::string perr;
  Json resp = parse_json(resp_line, &perr);
  CmdOut o = cmd_from_json(resp);
  if (!o.ok) {
    if (err) *err = o.error.empty() ? o.code : o.error;
    d->tess.clear();
    return false;
  }
  const auto n = static_cast<size_t>(o.extra.at("bytes").as_num(0));
  std::string bin;
  if (n > 0 && !read_exact(n, &bin)) {
    if (err) *err = "tess recv";
    d->tess.clear();
    return false;
  }
  return tess_map_from_bin(d, bin, err);
}

void IpcClient::close() {
  rx_.clear();
  if (fd_ == -1) return;
  closesocket(static_cast<SOCKET>(fd_));
  fd_ = -1;
}

}  // namespace obrussa
