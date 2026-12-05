#include "kernel_host.h"
#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QThread>
#include <fstream>

QString KernelHost::packFile(const QString& id) {
  QDir d(QCoreApplication::applicationDirPath());
  const QString beside = d.filePath(QStringLiteral("packs/") + id + QStringLiteral(".json"));
  if (QFileInfo::exists(beside)) return QDir::toNativeSeparators(beside);
  return QDir::toNativeSeparators(QString::fromUtf8(OBRUSSA_PACKS_DIR "/") + id +
                                 QStringLiteral(".json"));
}

QString KernelHost::kernelExe() const {
  QDir d(QCoreApplication::applicationDirPath());
  const QString same = d.filePath(QStringLiteral("obrussa-kernel.exe"));
  if (QFileInfo::exists(same)) return QDir::toNativeSeparators(same);
#ifdef OBRUSSA_KERNEL_EXE
  QString baked = QString::fromUtf8(OBRUSSA_KERNEL_EXE);
  if (QFileInfo::exists(baked)) return QDir::toNativeSeparators(baked);
#endif
  return QDir::toNativeSeparators(d.absoluteFilePath(QStringLiteral("../kernel/obrussa-kernel.exe")));
}

bool KernelHost::start(obrussa::RulePack* pack, obrussa::Document* doc, std::string* err) {
  pack_ = pack;
  doc_ = doc;
  if (!pack_ || !doc_) {
    if (err) *err = "no replica";
    return false;
  }
  std::string perr;
  const QString pack_path = packFile(QStringLiteral("automotive.v1"));
  *pack_ = obrussa::RulePack::load_file(pack_path.toStdString(), &perr);
  if (!perr.empty()) {
    if (err) *err = perr;
    return false;
  }
  const QString exe = kernelExe();
  if (!QFileInfo::exists(exe)) {
    if (err) *err = "obrussa-kernel.exe missing: " + exe.toStdString();
    return false;
  }
  port_file_ = QDir::temp().filePath(QStringLiteral("obrussa_port_%1.txt").arg(QCoreApplication::applicationPid()));
  QFile::remove(port_file_);
  proc_.setProcessChannelMode(QProcess::MergedChannels);
  proc_.start(exe, {QStringLiteral("--port"), QStringLiteral("0"), QStringLiteral("--port-file"),
                    port_file_, QStringLiteral("--pack"), pack_path});
  if (!proc_.waitForStarted(8000)) {
    if (err) *err = "kernel start failed";
    return false;
  }
  uint16_t port = 0;
  for (int i = 0; i < 200; ++i) {
    std::ifstream f(port_file_.toStdString());
    unsigned p = 0;
    if (f >> p && p > 0 && p < 65536) {
      port = static_cast<uint16_t>(p);
      break;
    }
    QThread::msleep(20);
  }
  if (port == 0) {
    if (err) *err = "kernel port file empty";
    stop();
    return false;
  }
  port_ = port;
  std::string cerr;
  if (!ipc_.connect_local(port, &cerr)) {
    if (err) *err = cerr.empty() ? "ipc connect" : cerr;
    stop();
    return false;
  }
  pull();
  return ipc_.connected();
}

bool KernelHost::restart(std::string* err) {
  stop();
  return start(pack_, doc_, err);
}

void KernelHost::stop() {
  port_ = 0;
  if (ipc_.connected()) {
    ipc_.call("Quit", {});
    ipc_.close();
  }
  if (proc_.state() != QProcess::NotRunning) {
    proc_.waitForFinished(3000);
    if (proc_.state() != QProcess::NotRunning) proc_.kill();
  }
  if (!port_file_.isEmpty()) QFile::remove(port_file_);
}

void KernelHost::pull() {
  ++pulls_;
  if (!doc_ || !ipc_.connected()) return;
  auto d = ipc_.call("DumpDoc", {});
  if (!d.ok) return;
  std::string err;
  if (pack_ && d.extra.has("pack_id")) {
    const auto pid = d.extra.at("pack_id").as_str();
    if (!pid.empty() && pid != pack_->id) {
      std::string perr;
      auto np = obrussa::RulePack::load_file(packFile(QString::fromStdString(pid)).toStdString(), &perr);
      if (perr.empty()) *pack_ = std::move(np);
    }
  }
  *doc_ = obrussa::Document::from_json(d.extra.at("doc"), &err);
  if (!ipc_.fetch_tess(doc_, &err)) doc_->tess.clear();
}

obrussa::CmdOut KernelHost::call(const std::string& cmd, const obrussa::Json& payload, bool sync) {
  obrussa::CmdOut o;
  if (!ipc_.connected()) {
    o.ok = false;
    o.code = "IPC_DOWN";
    o.error = "kernel process down";
    return o;
  }
  o = ipc_.call(cmd, payload);
  if (sync && cmd != "Quit") pull();
  return o;
}

void KernelHost::cancel() {
  if (port_ == 0) return;
  obrussa::IpcClient side;
  std::string err;
  if (!side.connect_local(port_, &err)) return;
  side.call("Cancel");
}
