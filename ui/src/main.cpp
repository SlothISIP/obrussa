#include "kernel_host.h"
#include "mainwindow.h"
#include "tour.h"
#include "viewport.h"
#include <QApplication>
#include <QStringList>
#include <QHostAddress>
#include <QTcpServer>
#include <QTcpSocket>
#include <memory>
#include <map>
#include <sstream>
#include <string_view>
#include "obrussa/json.h"
#include <QDir>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QMouseEvent>
#include <QOffscreenSurface>
#include <QOpenGLContext>
#include <QOpenGLFramebufferObject>
#include <QOpenGLFunctions>
#include <QSurfaceFormat>
#include <QTimer>
#include <QVector3D>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef _WIN32
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

namespace {

bool has_flag(int argc, char** argv, const char* f) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], f) == 0) return true;
  return false;
}

double median_of(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int run_fps_bench() {
  obrussa::Document doc;
  obrussa::RulePack pack;
  KernelHost host;
  std::string err;
  std::fprintf(stderr, "fps_bench start\n");
  if (!host.start(&pack, &doc, &err)) {
    std::fprintf(stderr, "fps_bench kernel: %s\n", err.c_str());
    return 2;
  }
  const QString step = QDir::temp().filePath(QStringLiteral("obrussa_g10_fps.step"));
  obrussa::Json w = obrussa::Json::obj();
  w.o["path"] = obrussa::Json::str(step.toStdString());
  auto wo = host.call("WriteG10Step", w);
  if (!wo.ok) {
    std::fprintf(stderr, "fps_bench WriteG10Step: %s %s\n", wo.code.c_str(), wo.error.c_str());
    return 2;
  }
  std::fprintf(stderr, "fps_bench importing\n");
  auto io = host.call("ImportStep", w);
  if (!io.ok) {
    std::fprintf(stderr, "fps_bench ImportStep: %s %s\n", io.code.c_str(), io.error.c_str());
    return 2;
  }
  std::fprintf(stderr, "fps_bench imported n_face=%g\n", io.extra.at("n_face").as_num());
  size_t nidx = 0;
  for (auto& kv : doc.tess) nidx += kv.second.idx.size();
  const size_t ntri = nidx / 3;
  std::fprintf(stderr, "fps_bench n_tri=%zu creating offscreen GL\n", ntri);

  auto make_fmt = [](int maj, int min) {
    QSurfaceFormat f;
    f.setDepthBufferSize(24);
    f.setProfile(QSurfaceFormat::CompatibilityProfile);
    f.setRenderableType(QSurfaceFormat::OpenGL);
    f.setVersion(maj, min);
    f.setSamples(0);
    f.setSwapInterval(0);
    return f;
  };
  QString vendor = QStringLiteral("?"), renderer = QStringLiteral("?"), version = QStringLiteral("?");
  {
    QOpenGLContext probe;
    probe.setFormat(make_fmt(4, 6));
    if (probe.create()) {
      QOffscreenSurface ps;
      ps.setFormat(probe.format());
      ps.create();
      if (ps.isValid() && probe.makeCurrent(&ps)) {
        auto* gf = probe.functions();
        gf->initializeOpenGLFunctions();
        auto take = [&](const GLubyte* s) {
          return s ? QString::fromLatin1(reinterpret_cast<const char*>(s)) : QStringLiteral("?");
        };
        vendor = take(gf->glGetString(GL_VENDOR));
        renderer = take(gf->glGetString(GL_RENDERER));
        version = take(gf->glGetString(GL_VERSION));
        std::fprintf(stderr, "fps_bench probe4.6 vendor=%s renderer=%s version=%s\n",
                     vendor.toUtf8().constData(), renderer.toUtf8().constData(),
                     version.toUtf8().constData());
        probe.doneCurrent();
      }
    } else {
      std::fprintf(stderr, "fps_bench 4.6 create failed\n");
    }
  }

  // Viewport path is Compatibility immediate-mode (glMatrixMode / client arrays).
  QOpenGLContext ctx;
  ctx.setFormat(make_fmt(2, 1));
  if (!ctx.create()) {
    std::fprintf(stderr, "fps_bench 2.1 context failed\n");
    return 3;
  }
  QOffscreenSurface surf;
  surf.setFormat(ctx.format());
  surf.create();
  if (!surf.isValid() || !ctx.makeCurrent(&surf)) {
    std::fprintf(stderr, "fps_bench offscreen makeCurrent failed\n");
    return 3;
  }
  QOpenGLFunctions* gl = ctx.functions();
  gl->initializeOpenGLFunctions();
  {
    auto take = [&](const GLubyte* s) {
      return s ? QString::fromLatin1(reinterpret_cast<const char*>(s)) : QStringLiteral("?");
    };
    vendor = take(gl->glGetString(GL_VENDOR));
    renderer = take(gl->glGetString(GL_RENDERER));
    version = take(gl->glGetString(GL_VERSION));
  }
  std::fprintf(stderr, "fps_bench drawctx vendor=%s renderer=%s version=%s\n",
               vendor.toUtf8().constData(), renderer.toUtf8().constData(), version.toUtf8().constData());

  std::fprintf(stderr, "fps_bench profile=%d before FBO\n", int(ctx.format().profile()));
  QOpenGLFramebufferObject fbo(1280, 800);
  std::fprintf(stderr, "fps_bench FBO valid=%d\n", fbo.isValid() ? 1 : 0);
  if (!fbo.isValid()) {
    std::fprintf(stderr, "fps_bench FBO invalid\n");
    return 3;
  }
  fbo.bind();
  std::fprintf(stderr, "fps_bench FBO bound — clear\n");
  gl->glClear(GL_COLOR_BUFFER_BIT);
  gl->glFinish();
  std::fprintf(stderr, "fps_bench first renderDoc\n");
  Viewport::renderDoc(&doc, 1280, 800, 0.6f, 0.4f, 1800.f, QVector3D(500, 0, 0), false, 0);
  gl->glFinish();
  std::fprintf(stderr, "fps_bench renderDoc ok\n");
  constexpr int warm = 10, n = 60;
  auto one = [&]() {
    Viewport::renderDoc(&doc, 1280, 800, 0.6f, 0.4f, 1800.f, QVector3D(500, 0, 0), false, 0);
    gl->glFinish();
  };
  for (int i = 0; i < warm; ++i) one();
  std::vector<double> draw_s;
  draw_s.reserve(n);
  for (int i = 0; i < n; ++i) {
    QElapsedTimer t;
    t.start();
    one();
    draw_s.push_back(t.nsecsElapsed() / 1e9);
  }
  fbo.release();
  ctx.doneCurrent();
  const double med_draw = median_of(draw_s);
  const double draw_fps = med_draw > 0 ? 1.0 / med_draw : 0;
  const auto got = ctx.format();
  QByteArray line =
      QByteArray("fps_bench vendor=") + vendor.toUtf8() + " renderer=" + renderer.toUtf8() +
      " version=" + version.toUtf8() +
      QByteArray(" gl=") + QByteArray::number(got.majorVersion()) + "." +
      QByteArray::number(got.minorVersion()) + " swap=" + QByteArray::number(got.swapInterval()) +
      " n_tri=" + QByteArray::number(static_cast<qint64>(ntri)) +
      " n_mesh=" + QByteArray::number(static_cast<qint64>(doc.tess.size())) +
      " median_draw_fps=" + QByteArray::number(draw_fps, 'f', 2) +
      " med_draw_ms=" + QByteArray::number(med_draw * 1e3, 'f', 3) + " path=offscreen_fbo\n";
  std::fprintf(stdout, "%s", line.constData());
  std::fflush(stdout);
  const QString logp = QDir(QCoreApplication::applicationDirPath()).absoluteFilePath(QStringLiteral("../fps_bench.log"));
  QFile log(logp);
  if (log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) log.write(line);
  host.stop();
  return ntri >= 101000 ? 0 : 4;
}

#ifdef _WIN32
LONG WINAPI live_uef(EXCEPTION_POINTERS* ep) {
  if (ep && ep->ExceptionRecord) {
    // Module + offset: a bare address in a DLL cannot be traced after the process is gone.
    char mod[MAX_PATH] = "?";
    HMODULE hm = nullptr;
    const auto* addr = static_cast<const char*>(ep->ExceptionRecord->ExceptionAddress);
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           addr, &hm))
      GetModuleFileNameA(hm, mod, MAX_PATH);
    std::fprintf(stderr, "live_prove exception code=0x%lx addr=%p module=%s+0x%llx\n",
                 static_cast<unsigned long>(ep->ExceptionRecord->ExceptionCode),
                 ep->ExceptionRecord->ExceptionAddress, mod,
                 hm ? static_cast<unsigned long long>(addr - reinterpret_cast<const char*>(hm)) : 0ull);
    std::fflush(stderr);
  }
  return EXCEPTION_CONTINUE_SEARCH;
}
#endif

int run_live_prove() {
#ifdef _WIN32
  SetUnhandledExceptionFilter(live_uef);
#endif
  std::fprintf(stderr, "live_prove start SESSIONNAME=%s\n", qgetenv("SESSIONNAME").constData());
  std::fflush(stderr);
  MainWindow w;
  std::fprintf(stderr, "live_prove show\n");
  std::fflush(stderr);
  w.show();
  QApplication::processEvents();
  Viewport* v = w.viewport();
  if (!v) {
    std::fprintf(stderr, "live_prove no viewport\n");
    return 2;
  }
  if (v->glInfo().isEmpty()) {
    QEventLoop wait;
    QObject::connect(v, &Viewport::glReady, &wait, &QEventLoop::quit);
    QTimer::singleShot(20000, &wait, &QEventLoop::quit);
    wait.exec();
  }
  if (v->glInfo().isEmpty()) {
    std::fprintf(stderr, "live_prove no GL after show — window dead or no context\n");
    return 3;
  }
  std::fprintf(stderr, "live_prove window alive vendor=%s info=%s\n",
               v->glVendor().toUtf8().constData(), v->glInfo().toUtf8().constData());
  std::fflush(stderr);

  QString err;
  int n_face = 0;
  std::fprintf(stderr, "live_prove ImportStep G10\n");
  std::fflush(stderr);
  if (!w.loadGeneratedG10(&err, &n_face)) {
    std::fprintf(stderr, "live_prove load fail %s\n", err.toUtf8().constData());
    return 4;
  }
  std::fprintf(stderr, "live_prove loaded n_face=%d n_inst=%zu n_tri=%zu\n", n_face,
               w.instanceCount(), w.tessTriangles());
  std::fflush(stderr);

  std::vector<double> fps_s;
  QEventLoop loop;
  QTimer spin;
  int n = 0;
  QObject::connect(&spin, &QTimer::timeout, [&] {
    v->update();
    w.refreshHud();
    QApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
    ++n;
    if (n > 15 && v->fps() > 0) fps_s.push_back(v->fps());
    if (n >= 60) {
      spin.stop();
      loop.quit();
    }
  });
  spin.start(0);
  QTimer::singleShot(30000, &loop, &QEventLoop::quit);
  loop.exec();

  const double fps = fps_s.empty() ? v->fps() : median_of(fps_s);
  w.refreshHud();
  QApplication::processEvents();
  const QString marine = w.selectRulePack(QStringLiteral("marine.v1"));
  const double cpair = w.lvPowerSignalMm();
  QApplication::processEvents();
  const QString build = QString::fromUtf8(OBRUSSA_BUILD_DIR);
  const QString png = build + QStringLiteral("/live_prove_g10.png");
  const QString logp = build + QStringLiteral("/live_prove.log");
  const bool shot = w.grab().save(png);
  QByteArray line = QByteArray("live_prove path=QOpenGLWidget camera=g10_grid_22x20x19 session=") +
                    qgetenv("SESSIONNAME") +
                    " vendor=" + v->glVendor().toUtf8() + " renderer_version=" + v->glInfo().toUtf8() +
                    QByteArray(" fps=") + QByteArray::number(fps, 'f', 2) +
                    " hud_fps=" + w.hudFps().toUtf8() +
                    " n_face=" + QByteArray::number(n_face) +
                    " n_inst=" + QByteArray::number(static_cast<qint64>(w.instanceCount())) +
                    " n_tri=" + QByteArray::number(static_cast<qint64>(w.tessTriangles())) +
                    " pack_id=" + w.packId().toUtf8() +
                    " select_pack=" + marine.toUtf8() +
                    " lv_power_lv_signal=" + QByteArray::number(cpair, 'f', 0) +
                    " png=" + png.toUtf8() + " shot=" + (shot ? "1" : "0") + "\n";
  QFile log(logp);
  if (log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) log.write(line);
  std::fprintf(stdout, "%s", line.constData());
  std::fflush(stdout);
  return (n_face >= 50000 && w.tessTriangles() > 0 && shot && marine == QLatin1String("marine.v1"))
             ? 0
             : 5;
}

int run_queue_prove() {
#ifdef _WIN32
  SetUnhandledExceptionFilter(live_uef);
#endif
  std::fprintf(stderr, "queue_prove start SESSIONNAME=%s\n", qgetenv("SESSIONNAME").constData());
  std::fflush(stderr);
  MainWindow w;
  w.show();
  QApplication::processEvents();
  Viewport* v = w.viewport();
  if (!v) {
    std::fprintf(stderr, "queue_prove no viewport\n");
    return 2;
  }
  if (v->glInfo().isEmpty()) {
    QEventLoop wait;
    QObject::connect(v, &Viewport::glReady, &wait, &QEventLoop::quit);
    QTimer::singleShot(20000, &wait, &QEventLoop::quit);
    wait.exec();
  }
  if (v->glInfo().isEmpty()) {
    std::fprintf(stderr, "queue_prove no GL after show\n");
    return 3;
  }
  std::fprintf(stderr, "queue_prove window alive vendor=%s\n", v->glVendor().toUtf8().constData());
  std::fflush(stderr);

  const QString summary = w.proveRecommendQueue();
  QApplication::processEvents();
  std::fprintf(stdout, "%s\n", summary.toUtf8().constData());
  std::fflush(stdout);

  const QString hud = w.proveHudRunStatus();
  QApplication::processEvents();
  const QString hudt = w.hudText();
  std::fprintf(stdout, "hud_run_status=%s\nhud_text=%s\n", hud.toUtf8().constData(),
               hudt.toUtf8().constData());
  std::fflush(stdout);

  const QString dir = QCoreApplication::applicationDirPath();
  const QString png = dir + QStringLiteral("/queue_prove.png");
  const QString logp = dir + QStringLiteral("/queue_prove.log");
  const bool shot = w.grab().save(png);
  QFile log(logp);
  if (log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
    log.write(summary.toUtf8());
    log.write("\nshot=");
    log.write(shot ? "1" : "0");
    log.write(" png=");
    log.write(png.toUtf8());
    log.write("\nhud_run_status=");
    log.write(hud.toUtf8());
    log.write("\nhud_text=");
    log.write(hudt.toUtf8());
    log.write("\n");
  }
  const bool has_cmd = summary.contains(QString::fromUtf8("Command: Recommend all"));
  const bool has_order =
      summary.contains(QString::fromUtf8("Order: HV → Fuel → Waste water → Water → LV signal"));
  const bool has_fail = summary.contains(QString::fromUtf8(": failed "));
  const bool has_ok = summary.contains(QString::fromUtf8(": verified"));
  const bool has_waste = summary.contains(QString::fromUtf8("Waste water"));
  const bool has_blocked = summary.contains(QString::fromUtf8("runs holding the space"));
  const bool hud_st = hud == QString::fromUtf8("verified") || hud == QString::fromUtf8("draft") ||
                      hud == QString::fromUtf8("stale") || hud == QString::fromUtf8("failed");
  const bool palette = w.systemPaletteCount() == 8;
  return (has_cmd && has_order && has_fail && has_ok && has_waste && has_blocked && hud_st &&
          palette && shot)
             ? 0
             : 5;
}

int run_onscreen_fps() {
#ifdef _WIN32
  SetUnhandledExceptionFilter(live_uef);
#endif
  std::fprintf(stderr, "onscreen_fps start SESSIONNAME=%s\n", qgetenv("SESSIONNAME").constData());
  std::fflush(stderr);
  MainWindow w;
  w.show();
  QApplication::processEvents();
  Viewport* v = w.viewport();
  if (!v) return 2;
  if (v->glInfo().isEmpty()) {
    QEventLoop wait;
    QObject::connect(v, &Viewport::glReady, &wait, &QEventLoop::quit);
    QTimer::singleShot(20000, &wait, &QEventLoop::quit);
    wait.exec();
  }
  if (v->glInfo().isEmpty()) {
    std::fprintf(stderr, "onscreen_fps no GL after show\n");
    return 3;
  }
  w.fillOnscreenFpsTess(5000000);
  // Grid lies in the XY plane; Z-up camera needs a steep pitch to keep it filling the frame.
  if (v) v->setCamera(0.35f, 1.2f, 1100.f, QVector3D(450.f, 220.f, 0.f));
  QApplication::processEvents();
  std::fprintf(stderr, "onscreen_fps bench_tri=%zu vendor=%s swap=%d\n", v->benchTriangles(),
               v->glVendor().toUtf8().constData(), v->format().swapInterval());
  std::fflush(stderr);

  // Only the fps label per tick: refreshHud pulls the document, and a pull used to wipe the grid
  // so the old loop timed an empty viewport.
  std::vector<double> fps_s;
  size_t min_drawn = static_cast<size_t>(-1);
  QEventLoop loop;
  QTimer spin;
  int n = 0;
  QObject::connect(&spin, &QTimer::timeout, [&] {
    v->update();
    w.refreshFps();
    QApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
    ++n;
    if (n > 20 && v->fps() > 0) {
      fps_s.push_back(v->fps());
      min_drawn = std::min(min_drawn, v->drawnTriangles());
    }
    if (n >= 80) {
      spin.stop();
      loop.quit();
    }
  });
  spin.start(0);
  QTimer::singleShot(30000, &loop, &QEventLoop::quit);
  loop.exec();

  const double fps = fps_s.empty() ? v->fps() : median_of(fps_s);
  // Triangles actually drawn in the slowest-covered sampled frame, not the mesh we meant to draw.
  const size_t ntri = fps_s.empty() ? 0 : min_drawn;
  w.refreshFps();
  QApplication::processEvents();
  const QString build = QString::fromUtf8(OBRUSSA_BUILD_DIR);
  const QString png = build + QStringLiteral("/onscreen_fps.png");
  const QString logp = build + QStringLiteral("/onscreen_fps.log");
  const bool shot = w.grab().save(png);
  QByteArray line =
      QByteArray("onscreen_fps path=QOpenGLWidget not_fbo=1 session=") + qgetenv("SESSIONNAME") +
      " vendor=" + v->glVendor().toUtf8() + " renderer_version=" + v->glInfo().toUtf8() +
      " swap=" + QByteArray::number(v->format().swapInterval()) +
      " n_tri=" + QByteArray::number(static_cast<qint64>(ntri)) +
      " median_fps=" + QByteArray::number(fps, 'f', 2) +
      " hud_fps=" + w.hudFps().toUtf8() +
      " png=" + png.toUtf8() + " shot=" + (shot ? "1" : "0") + "\n";
  QFile log(logp);
  if (log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) log.write(line);
  std::fprintf(stdout, "%s", line.constData());
  std::fflush(stdout);
  return (ntri >= 4500000 && shot && fps >= 60) ? 0 : 5;
}

int run_obrussa_roundtrip() {
#ifdef _WIN32
  SetUnhandledExceptionFilter(live_uef);
#endif
  MainWindow w;
  w.show();
  QApplication::processEvents();
  Viewport* v = w.viewport();
  if (!v) return 2;
  if (v->glInfo().isEmpty()) {
    QEventLoop wait;
    QObject::connect(v, &Viewport::glReady, &wait, &QEventLoop::quit);
    QTimer::singleShot(20000, &wait, &QEventLoop::quit);
    wait.exec();
  }
  const QString summary = w.proveSaveOpenRoundtrip();
  QApplication::processEvents();
  const QString build = QString::fromUtf8(OBRUSSA_BUILD_DIR);
  const QString png = build + QStringLiteral("/obrussa_roundtrip.png");
  const QString logp = build + QStringLiteral("/obrussa_roundtrip.log");
  w.grab().save(png);
  QFile log(logp);
  if (log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
    log.write(summary.toUtf8());
    log.write("\n");
  }
  std::fprintf(stdout, "%s\n", summary.toUtf8().constData());
  std::fflush(stdout);
  return summary.startsWith(QLatin1String("PROVED")) ? 0 : 5;
}

int run_cand_prove() {
  MainWindow w;
  w.show();
  QApplication::processEvents();
  const QString summary = w.proveCandidateN();
  const QString logp = QString::fromUtf8(OBRUSSA_BUILD_DIR "/cand_prove.log");
  QFile log(logp);
  if (log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text))
    log.write(summary.toUtf8());
  std::fprintf(stdout, "%s\n", summary.toUtf8().constData());
  return summary.startsWith(QLatin1String("PROVED")) ? 0 : 5;
}

int run_pick_prove() {
  MainWindow w;
  w.show();
  QApplication::processEvents();
  const QString summary = w.provePickFilter();
  const QString logp = QString::fromUtf8(OBRUSSA_BUILD_DIR "/pick_prove.log");
  QFile log(logp);
  if (log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text))
    log.write(summary.toUtf8());
  std::fprintf(stdout, "%s\n", summary.toUtf8().constData());
  return summary.startsWith(QLatin1String("PROVED")) ? 0 : 5;
}

int run_sketch_prove() {
  MainWindow w;
  w.show();
  QApplication::processEvents();
  const QString summary = w.proveSketch();
  std::fprintf(stdout, "%s\n", summary.toUtf8().constData());
  std::fflush(stdout);
  return summary.startsWith(QLatin1String("PROVED")) ? 0 : 5;
}

// A stand-in for the model, for the proofs only. It reads the catalog rows in the request the way a
// model would, and turns every string "@<name>" in a canned Messages body into the id of the port or
// solid with that name. Anything else in the body is passed through untouched.
QByteArray mock_model(const QByteArray& canned, const QByteArray& request) {
  std::string err;
  const obrussa::Json req = obrussa::parse_json(std::string_view(request.constData(), static_cast<size_t>(request.size())), &err);
  std::map<std::string, std::string> id_of;
  const obrussa::Json& msgs = req.at("messages");
  if (msgs.kind == obrussa::Json::ARR && !msgs.a.empty()) {
    std::istringstream rows(msgs.a[0].at("content").as_str());
    std::string line;
    while (std::getline(rows, line)) {
      std::vector<std::string> f;
      size_t from = 0;
      for (;;) {
        const size_t bar = line.find('|', from);
        f.push_back(line.substr(from, bar == std::string::npos ? std::string::npos : bar - from));
        if (bar == std::string::npos) break;
        from = bar + 1;
      }
      if (f.size() >= 3 && (f[0] == "port" || f[0] == "solid")) id_of[f[2]] = f[1];
    }
  }
  std::function<void(obrussa::Json&)> walk = [&](obrussa::Json& j) {
    if (j.kind == obrussa::Json::STR && !j.s.empty() && j.s[0] == '@') {
      auto it = id_of.find(j.s.substr(1));
      if (it != id_of.end()) j.s = it->second;
    }
    for (auto& e : j.a) walk(e);
    for (auto& kv : j.o) walk(kv.second);
  };
  obrussa::Json body = obrussa::parse_json(std::string_view(canned.constData(), static_cast<size_t>(canned.size())), &err);
  walk(body);
  const std::string out = obrussa::dump_json(body);
  return QByteArray(out.data(), static_cast<int>(out.size()));
}

int run_nl_prove() {
  const QStringList args = QCoreApplication::arguments();
  QString sentence =
      QString::fromUtf8("recommend an HV cable from the generator HV terminal to the switchboard panel HV input");
  QString kind = QStringLiteral("demo");
  QByteArray canned;
  for (int i = 1; i < args.size(); ++i) {
    if (args[i] == QLatin1String("--llm-canned") && i + 1 < args.size()) {
      QFile f(args[i + 1]);
      if (f.open(QIODevice::ReadOnly)) canned = f.readAll();
      else {
        std::fprintf(stdout, "FAIL nl code=LLM_CANNED cannot read %s\n", args[i + 1].toUtf8().constData());
        return 5;
      }
      ++i;
    } else if (args[i] == QLatin1String("--nl-prove")) {
      if (i + 1 < args.size() && !args[i + 1].startsWith(QLatin1String("--")))
        sentence = args[i + 1];
    } else if (args[i] == QLatin1String("--kind") && i + 1 < args.size()) {
      kind = args[i + 1];
    }
  }
  MainWindow w;
  w.show();
  QApplication::processEvents();
  if (!canned.isEmpty())
    w.setLlmResponder([canned](const QByteArray& req) { return mock_model(canned, req); });
  const QString summary = w.proveNl(kind, sentence);
  std::fprintf(stdout, "%s\n", summary.toUtf8().constData());
  std::fflush(stdout);
  if (summary.startsWith(QLatin1String("PROVED"))) return 0;
  if (summary.contains(QLatin1String("code=NL_AMBIGUOUS"))) return 6;
  if (summary.contains(QLatin1String("code=NL_"))) return 7;
  return 5;
}

// --llm-http-prove: the real Qt6::Network client against a loopback stand-in for the API. Four cases:
// an honest tool_use reading, an API error body, a reading with a number smuggled in, and a dead port.
// No key leaves the process and no name goes anywhere but 127.0.0.1.
int run_llm_http_prove() {
  struct Seen {
    QByteArray method, path, key, version, ctype, body;
    int hits = 0;
    int mode = 0;  // 0 honest, 1 API error, 2 smuggled number
  } seen;
  QTcpServer server;
  if (!server.listen(QHostAddress::LocalHost, 0)) {
    std::fprintf(stdout, "FAIL llm-http listen\n");
    return 5;
  }
  const quint16 port = server.serverPort();
  const QByteArray key = "test-key-not-a-real-key";
  qputenv("OBRUSSA_LLM_URL", "http://127.0.0.1:" + QByteArray::number(port) + "/v1/messages");
  qputenv("ANTHROPIC_API_KEY", key);
  QObject::connect(&server, &QTcpServer::newConnection, &server, [&] {
    while (QTcpSocket* s = server.nextPendingConnection()) {
      auto buf = std::make_shared<QByteArray>();
      QObject::connect(s, &QTcpSocket::readyRead, s, [s, buf, &seen] {
        buf->append(s->readAll());
        const int he = buf->indexOf("\r\n\r\n");
        if (he < 0) return;
        const QList<QByteArray> lines = buf->left(he).split('\n');
        qint64 clen = 0;
        QByteArray method, path, k, ver, ct;
        for (int i = 0; i < lines.size(); ++i) {
          const QByteArray ln = lines[i].trimmed();
          if (i == 0) {
            const QList<QByteArray> parts = ln.split(' ');
            if (parts.size() >= 2) { method = parts[0]; path = parts[1]; }
            continue;
          }
          const int c = ln.indexOf(':');
          if (c < 0) continue;
          const QByteArray name = ln.left(c).trimmed().toLower(), val = ln.mid(c + 1).trimmed();
          if (name == "content-length") clen = val.toLongLong();
          else if (name == "x-api-key") k = val;
          else if (name == "anthropic-version") ver = val;
          else if (name == "content-type") ct = val;
        }
        if (buf->size() < he + 4 + clen) return;
        seen.method = method; seen.path = path; seen.key = k; seen.version = ver; seen.ctype = ct;
        seen.body = buf->mid(he + 4, static_cast<int>(clen));
        ++seen.hits;
        QByteArray resp;
        int status = 200;
        if (seen.mode == 1) {
          status = 529;
          resp = R"({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}})";
        } else if (seen.mode == 2) {
          resp = mock_model(QByteArray(R"({"type":"message","role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"read_command","input":{"intent":"recommend","slots":[{"role":"a_port","id":"@Generator HV terminal"},{"role":"b_port","id":"@Switchboard panel HV input"}],"a_port":[100,200,300]}}]})"), seen.body);
        } else {
          resp = mock_model(QByteArray(R"({"type":"message","role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"read_command","input":{"intent":"recommend","slots":[{"role":"a_port","id":"@Generator HV terminal"},{"role":"b_port","id":"@Switchboard panel HV input"}]}}]})"), seen.body);
        }
        QByteArray head = "HTTP/1.1 " + QByteArray::number(status) + (status == 200 ? " OK" : " Error") +
                          "\r\nContent-Type: application/json\r\nContent-Length: " +
                          QByteArray::number(resp.size()) + "\r\nConnection: close\r\n\r\n";
        s->write(head + resp);
        s->disconnectFromHost();
      });
      QObject::connect(s, &QTcpSocket::disconnected, s, &QObject::deleteLater);
    }
  });
  MainWindow w;
  w.show();
  QApplication::processEvents();
  // a sentence the rule parser cannot read: no intent word at all
  const QString sentence = QString::fromUtf8("please lay some cable for the generator");
  int bad = 0;
  auto note = [&](const char* what, bool ok, const QString& line) {
    std::fprintf(stdout, "%s %s | %s\n", ok ? "OK  " : "FAIL", what, line.toUtf8().constData());
    if (!ok) ++bad;
  };
  // 1 honest
  seen.mode = 0;
  QString r = w.proveNl(QStringLiteral("demo"), sentence);
  note("honest reading runs", r.startsWith(QLatin1String("PROVED nl intent=recommend")) && r.endsWith(QLatin1String(" via=llm")) && seen.hits == 1, r);
  // what went over the wire
  std::string err;
  const obrussa::Json req = obrussa::parse_json(std::string_view(seen.body.constData(), static_cast<size_t>(seen.body.size())), &err);
  int nums = 0;
  std::function<void(const obrussa::Json&)> count = [&](const obrussa::Json& j) {
    if (j.kind == obrussa::Json::NUM) ++nums;
    for (const auto& e : j.a) count(e);
    for (const auto& kv : j.o) count(kv.second);
  };
  count(req);
  note("request is a POST to /v1/messages", seen.method == "POST" && seen.path == "/v1/messages", QString::fromLatin1(seen.method + " " + seen.path));
  note("key only in x-api-key", seen.key == key && !seen.body.contains(key), QStringLiteral("header=%1 in_body=%2").arg(seen.key == key).arg(seen.body.contains(key)));
  note("anthropic-version header", seen.version == "2023-06-01", QString::fromLatin1(seen.version));
  note("content type json", seen.ctype.startsWith("application/json"), QString::fromLatin1(seen.ctype));
  note("request parses and has one number (max_tokens)", err.empty() && nums == 1 && req.has("max_tokens"), QStringLiteral("err=%1 numbers=%2").arg(QString::fromStdString(err)).arg(nums));
  note("request forces read_command", req.at("tool_choice").at("name").as_str() == "read_command", QString::fromStdString(obrussa::dump_json(req.at("tool_choice"))));
  // 2 the API answers with an error body
  seen.mode = 1;
  r = w.proveNl(QStringLiteral("demo"), sentence);
  note("API error is unavailable, nothing runs", r.startsWith(QLatin1String("FAIL nl code=NL_LLM_UNAVAILABLE")) && seen.hits == 2, r);
  // 3 a reading with a number smuggled in
  seen.mode = 2;
  r = w.proveNl(QStringLiteral("demo"), sentence);
  note("smuggled number is refused", r.startsWith(QLatin1String("FAIL nl code=NL_LLM_FORMAT")) && seen.hits == 3, r);
  // 4 nothing listens
  server.close();
  r = w.proveNl(QStringLiteral("demo"), sentence);
  note("dead port is unavailable", r.startsWith(QLatin1String("FAIL nl code=NL_LLM_UNAVAILABLE")) && seen.hits == 3, r);
  // 5 a sentence the rule parser reads never asks
  qputenv("OBRUSSA_LLM_URL", "http://127.0.0.1:1/never");
  const int before = seen.hits;
  r = w.proveNl(QStringLiteral("demo"), QString::fromUtf8("recommend an HV cable from the generator HV terminal to the switchboard panel HV input"));
  note("a rule reading never asks", r.startsWith(QLatin1String("PROVED nl intent=recommend")) && !r.contains(QLatin1String("via=llm")) && seen.hits == before, r);
  std::fprintf(stdout, "%s llm-http bad=%d hits=%d\n", bad == 0 ? "PROVED" : "FAILED", bad, seen.hits);
  std::fflush(stdout);
  return bad == 0 ? 0 : 5;
}

int run_g10_ui_prove() {
#ifdef _WIN32
  SetUnhandledExceptionFilter(live_uef);
#endif
  std::fprintf(stderr, "g10_ui_prove start SESSIONNAME=%s\n", qgetenv("SESSIONNAME").constData());
  std::fflush(stderr);
  MainWindow w;
  w.show();
  QApplication::processEvents();
  Viewport* v = w.viewport();
  if (!v) {
    std::fprintf(stderr, "g10_ui_prove no viewport\n");
    return 2;
  }
  if (v->glInfo().isEmpty()) {
    QEventLoop wait;
    QObject::connect(v, &Viewport::glReady, &wait, &QEventLoop::quit);
    QTimer::singleShot(20000, &wait, &QEventLoop::quit);
    wait.exec();
  }
  if (v->glInfo().isEmpty()) {
    std::fprintf(stderr, "g10_ui_prove no GL after show\n");
    return 3;
  }
  const QString summary = w.proveG10UiSoak();
  QApplication::processEvents();
  const QString build = QString::fromUtf8(OBRUSSA_BUILD_DIR);
  const QString png = build + QStringLiteral("/g10_ui_prove.png");
  const QString logp = build + QStringLiteral("/g10_ui_prove.log");
  const bool shot = w.grab().save(png);
  QFile log(logp);
  if (log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
    log.write(summary.toUtf8());
    log.write("\nshot=");
    log.write(shot ? "1" : "0");
    log.write(" png=");
    log.write(png.toUtf8());
    log.write("\n");
  }
  std::fprintf(stdout, "%s\nshot=%d png=%s\n", summary.toUtf8().constData(), shot ? 1 : 0,
               png.toUtf8().constData());
  std::fflush(stdout);
  return summary.startsWith(QLatin1String("PROVED")) && shot ? 0 : 5;
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = has_flag(argc, argv, "--fps-bench");
  const bool prove = has_flag(argc, argv, "--live-prove");
  const bool qprove = has_flag(argc, argv, "--queue-prove");
  const bool onscreen = has_flag(argc, argv, "--onscreen-fps");
  const bool roundtrip = has_flag(argc, argv, "--obrussa-roundtrip");
  const bool cand = has_flag(argc, argv, "--cand-prove");
  const bool pickp = has_flag(argc, argv, "--pick-prove");
  const bool sketchp = has_flag(argc, argv, "--sketch-prove");
  const bool panelp = has_flag(argc, argv, "--panel-prove");
  const bool g10ui = has_flag(argc, argv, "--g10-ui-prove");
  const bool nlprove = has_flag(argc, argv, "--nl-prove");
  const bool llmhttp = has_flag(argc, argv, "--llm-http-prove");
  QCoreApplication::setAttribute(Qt::AA_UseDesktopOpenGL);
  QSurfaceFormat fmt;
  fmt.setDepthBufferSize(24);
  fmt.setProfile(QSurfaceFormat::CompatibilityProfile);
  fmt.setRenderableType(QSurfaceFormat::OpenGL);
  // RDP HWND + NVIDIA MSAA FBO is the QOpenGLWidget::show() AV sibling. samples=0.
  // Swap 0: do not invent 60 with vsync.
  const QString session = qEnvironmentVariable("SESSIONNAME");
  const bool rdp = session.startsWith(QLatin1String("RDP"), Qt::CaseInsensitive);
  if (bench) {
    fmt.setVersion(4, 6);
    fmt.setSamples(0);
    fmt.setSwapInterval(0);
  } else if (rdp) {
    fmt.setVersion(2, 1);
    fmt.setSamples(0);
    fmt.setSwapInterval(0);
  } else {
    fmt.setVersion(4, 6);
    fmt.setSamples(4);
    fmt.setSwapInterval(0);
  }
  QSurfaceFormat::setDefaultFormat(fmt);
  QApplication app(argc, argv);
  app.setApplicationName("obrussa-cad");
  if (bench) return run_fps_bench();
  if (prove) return run_live_prove();
  if (qprove) return run_queue_prove();
  if (onscreen) return run_onscreen_fps();
  if (roundtrip) return run_obrussa_roundtrip();
  if (cand) return run_cand_prove();
  if (pickp) return run_pick_prove();
  if (sketchp) return run_sketch_prove();
  if (panelp) {
    MainWindow w;
    w.show();
    QApplication::processEvents();
    const QString summary = w.provePanel();
    std::fprintf(stdout, "%s\n", summary.toUtf8().constData());
    return summary.startsWith(QLatin1String("PROVED")) ? 0 : 2;
  }
  if (g10ui) return run_g10_ui_prove();
  if (llmhttp) return run_llm_http_prove();
  if (nlprove) return run_nl_prove();
  // --tour <script.json> <outdir>: the window driven from a screenplay and its frames saved, for a video (tour.h).
  {
    const QStringList args = QCoreApplication::arguments();
    for (int k = 1; k + 2 < args.size(); ++k)
      if (args[k] == QLatin1String("--tour")) return run_tour(args[k + 1], args[k + 2]);
  }
  // --obrussa-shot <file.obrussa> <png>: a saved document opened as Open document does (no dialog), captured; the runs show as they were
  // saved and the rule pack combo shows the pack the file names. Non-ASCII paths come from QCoreApplication::arguments(), as with --focus.
  {
    const QStringList args = QCoreApplication::arguments();
    for (int k = 1; k + 2 < args.size(); ++k) {
      if (args[k] != QLatin1String("--obrussa-shot")) continue;
      MainWindow w;
      w.resize(1600, 1000);
      w.show();
      QApplication::processEvents();
      Viewport* v = w.viewport();
      if (v && v->glInfo().isEmpty()) {
        QEventLoop wait;
        QObject::connect(v, &Viewport::glReady, &wait, &QEventLoop::quit);
        QTimer::singleShot(20000, &wait, &QEventLoop::quit);
        wait.exec();
      }
      const QString summary = w.proveOpenObrussa(args[k + 1]);
      for (int t = 0; t < 10; ++t) QApplication::processEvents();
      const bool shot = w.grab().save(args[k + 2]);
      std::fprintf(stdout, "%s shot=%d\n", summary.toUtf8().constData(), shot ? 1 : 0);
      std::fflush(stdout);
      return summary.startsWith(QLatin1String("obrussa=")) && shot ? 0 : 2;
    }
  }
  // --demo-shot <kind> <png> [--route] [--pick] [--focus <name>]: the menu's demo scene,
  // captured for a visual check. --pick selects the first run (else the first part) and rests
  // the cursor mid-view for a hover; --focus frames a named part to inspect its detail.
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--demo-shot") != 0 || i + 2 >= argc) continue;
    MainWindow w;
    w.resize(1600, 1000);
    w.show();
    QApplication::processEvents();
    const QString summary =
        w.proveDemoScene(QString::fromUtf8(argv[i + 1]), has_flag(argc, argv, "--route"));
    for (int k = 0; k < 10; ++k) QApplication::processEvents();
    // argv is the console codepage on Windows; a non-ASCII part name only survives via Qt, which
    // decodes the wide command line itself.
    const QStringList args = QCoreApplication::arguments();
    for (int k = 1; k + 1 < args.size(); ++k)
      if (args[k] == QLatin1String("--focus")) {
        w.focusNamed(args[k + 1]);
        for (int t = 0; t < 10; ++t) QApplication::processEvents();
      }
    if (has_flag(argc, argv, "--pick")) {
      Viewport* v = w.viewport();
      const QPoint mid(v->width() / 2, v->height() / 2);
      QMouseEvent move(QEvent::MouseMove, QPointF(mid), QPointF(v->mapToGlobal(mid)), Qt::NoButton,
                       Qt::NoButton, Qt::NoModifier);
      QApplication::sendEvent(v, &move);
      w.pickFirstForShot();
      QElapsedTimer t;
      t.start();
      while (t.elapsed() < 300) QApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    const bool shot = w.grab().save(QString::fromUtf8(argv[i + 2]));
    std::fprintf(stdout, "%s shot=%d\n", summary.toUtf8().constData(), shot ? 1 : 0);
    std::fflush(stdout);
    return summary.startsWith(QLatin1String("demo=")) && shot ? 0 : 2;
  }
  MainWindow w;
  w.show();
  return app.exec();
}
