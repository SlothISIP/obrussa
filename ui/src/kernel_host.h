#pragma once
#include "obrussa/ipc.h"
#include "obrussa/document.h"
#include "obrussa/rule_pack.h"
#include <QProcess>
#include <QString>
#include <cstdint>
#include <string>

class KernelHost {
 public:
  ~KernelHost() { stop(); }
  bool start(obrussa::RulePack* pack, obrussa::Document* doc, std::string* err);
  bool restart(std::string* err);
  void stop();
  obrussa::CmdOut call(const std::string& cmd, const obrussa::Json& payload = {}, bool sync = true);
  bool ok() const { return ipc_.connected(); }
  // Bumps on every pull: a reply read with the same value is about the same document (Round SD).
  uint64_t pulls() const { return pulls_; }
  void cancel();
  static QString packFile(const QString& id);

 private:
  void pull();
  QString kernelExe() const;

  obrussa::RulePack* pack_ = nullptr;
  obrussa::Document* doc_ = nullptr;
  obrussa::IpcClient ipc_;
  QProcess proc_;
  QString port_file_;
  uint16_t port_ = 0;
  uint64_t pulls_ = 0;
};
