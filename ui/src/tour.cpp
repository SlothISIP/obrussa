#include "tour.h"

#include "mainwindow.h"
#include "viewport.h"
#include <QAction>
#include <QApplication>
#include <QComboBox>
#include <QDateTime>
#include <QDialog>
#include <QDir>
#include <QDockWidget>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPainter>
#include <QPixmap>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QStatusBar>
#include <QTableWidget>
#include <QThread>
#include <QThreadPool>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QTreeWidget>
#include <QVector3D>
#include <QWindow>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef Q_OS_WIN
#include <qt_windows.h>
#endif

namespace {

QString str(const QJsonObject& o, const char* k, const QString& def = {}) {
  const QJsonValue v = o.value(QLatin1String(k));
  return v.isString() ? v.toString() : def;
}

double num(const QJsonObject& o, const char* k, double def = 0) {
  const QJsonValue v = o.value(QLatin1String(k));
  return v.isDouble() ? v.toDouble() : def;
}

bool has(const QJsonObject& o, const char* k) { return o.contains(QLatin1String(k)); }

void put(QJsonObject* o, const char* k, const QJsonValue& v) { o->insert(QLatin1String(k), v); }

QJsonArray rect_json(const QRect& r) { return QJsonArray{r.x(), r.y(), r.width(), r.height()}; }

// Cubic in and out: a camera move starts and stops without a jerk.
double ease(double x) { return x < 0.5 ? 4 * x * x * x : 1 - std::pow(-2 * x + 2, 3) / 2; }

// How long each key of a typed text waits after the one before it, as a share of the even beat. The shares add
// up to the text's length, so a text takes as long as it would at an even beat and "cps" stays its speed. A hand
// does not type on a clock: a word starts late (now and then later still), its letters run, a doubled letter is
// quick, and a digit, a capital or a bracket takes a look at the keys. The unevenness comes from the text and a
// key's place in it, not from a random source, so a screenplay films the same way every time.
std::vector<double> key_beats(const QString& text) {
  std::vector<double> w(size_t(text.size()), 1.0);
  double sum = 0;
  for (int i = 0; i < text.size(); ++i) {
    const QChar c = text.at(i);
    uint32_t h = 2166136261u;  // FNV-1a over the key, its place and the text's length
    for (const uint32_t v : {uint32_t(c.unicode()), uint32_t(i), uint32_t(text.size())}) h = (h ^ v) * 16777619u;
    h ^= h >> 15;
    double f = 0.65 + 0.7 * double(h & 0xffffu) / 65535.0;
    if (i > 0 && c == text.at(i - 1)) {
      f *= 0.6;
    } else if (i > 0 && text.at(i - 1).isSpace()) {
      f *= (h >> 16) % 4 == 0 ? 2.4 : 1.5;
    }
    if (c.isSpace()) f *= 0.8;
    if (c.isDigit() || c.isUpper() || c.isPunct() || c.isSymbol()) f *= 1.5;
    w[size_t(i)] = f;
    sum += f;
  }
  if (sum > 0)
    for (double& f : w) f *= double(w.size()) / sum;
  return w;
}

bool same_pixels(const QImage& a, const QImage& b) {
  if (a.isNull() || b.isNull() || a.size() != b.size() || a.format() != b.format()) return false;
  const size_t n = size_t(a.width()) * 3;  // RGB888; a row's padding is not pixel data
  for (int y = 0; y < a.height(); ++y)
    if (std::memcmp(a.constScanLine(y), b.constScanLine(y), n) != 0) return false;
  return true;
}

struct Shot {
  double t = 0;
  QString file;
  QJsonArray dialogs;  // where a pasted dialog sits, window coordinates
};

// Nobody but the screenplay drives a tour, and a tour takes nothing from the desktop it runs on.
//
// A dialog the program opens would come up in the middle of the screen (Qt moves a dialog whose parent sits off
// the screen onto it) and take the keyboard; when it closed, Windows would hand the keyboard to its owner, the
// tour window. Measured on 2026-11-13: one progress dialog held the desktop's foreground for 1.6 s and the tour
// window for 0.3 s after it. So a dialog is put over the tour window, where it opens on a desktop that holds the
// window, and its window is shown without activation. The Show event reaches a widget before its window is
// shown; "_q_showWithoutActivating" is what Qt::WA_ShowWithoutActivating sets on a window when it is created
// (the attribute itself would also change which button a QDialog gives the focus).
//
// Keys and mouse buttons that come from the window system are dropped: the tour's own are sent, not spontaneous.
class Guard : public QObject {
 public:
  explicit Guard(QWidget* w) : w_(w) {}
  int placed() const { return placed_; }
  int dropped() const { return dropped_; }

 protected:
  bool eventFilter(QObject* o, QEvent* e) override {
    switch (e->type()) {
      case QEvent::Show:
        if (auto* d = qobject_cast<QDialog*>(o); d && d->isWindow() && !e->spontaneous()) {
          d->move(w_->x() + (w_->width() - d->width()) / 2, w_->y() + (w_->height() - d->height()) / 2);
          if (QWindow* h = d->windowHandle()) h->setProperty("_q_showWithoutActivating", true);
          ++placed_;
        }
        return false;
      case QEvent::KeyPress:
      case QEvent::KeyRelease:
      case QEvent::ShortcutOverride:
      case QEvent::MouseButtonPress:
      case QEvent::MouseButtonRelease:
      case QEvent::MouseButtonDblClick:
      case QEvent::MouseMove:
      case QEvent::Wheel:
        if (!e->spontaneous()) return false;
        ++dropped_;
        return true;
      default:
        return false;
    }
  }

 private:
  QWidget* w_ = nullptr;
  int placed_ = 0;
  int dropped_ = 0;
};

class Tour {
 public:
  Tour(MainWindow* w, const Guard* guard, const QString& out_dir, const QString& base_dir, int fps)
      : w_(w), v_(w->viewport()), guard_(guard), out_(out_dir), base_(base_dir), fps_(std::clamp(fps, 1, 120)) {
    during_.setInterval(100);
    during_.callOnTimeout([this] { duringTick(); });
    watch_.setInterval(150);
    watch_.callOnTimeout([this] { watchTick(); });
  }

  bool bind(QString* err);
  bool play(const QJsonArray& steps, bool keep_going);
  bool write(bool ok, double wall_s, const QJsonObject& script);
  QString failure() const { return fail_; }
  int shots() const { return int(shots_.size()); }
  int grabs() const { return grabs_; }
  double videoSeconds() const { return t_; }
  double grabMsMean() const { return grabs_ ? grab_ms_ / grabs_ : 0; }

 private:
  bool step(const QJsonObject& s, QJsonObject* ev);
  bool expect(const QJsonObject& s);
  void state(QJsonObject* ev, bool with_log) const;
  QJsonArray checkRows() const;
  static QString rowText(const QTableWidget* t, int row);
  QRect cellsRect(const QTableWidget* t, int row, int col) const;
  bool fail(const QString& why) {
    fail_ = why;
    return false;
  }

  QImage grabWindow(QJsonArray* dialogs);
  void giveBackKeyboard();
  void snap(bool pump = true);
  void save(const QImage& img, const QString& path);
  void duringTick();
  void watchTick();
  void activate();
  void focusInput();
  void key(QWidget* to, int k, const QString& text);
  void glide(const Viewport::Camera& a, const Viewport::Camera& b, double ms, bool linear);
  QRect rectOf(const QWidget* x) const;
  QRect region(const QString& name) const;
  QJsonObject regions() const;
  QString path(const QString& p) const { return QDir::isAbsolutePath(p) ? p : QDir(base_).absoluteFilePath(p); }

  // A step whose length is the program's own. The video shows it for as long as it took; show_ms may shorten
  // a long wait (never lengthen), and the frames grabbed while it ran are squeezed with it.
  template <class F>
  double timed(const QJsonObject& s, QJsonObject* ev, F&& work) {
    snap();
    const double t0 = t_;
    const size_t first = shots_.size();
    QElapsedTimer clock;
    clock.start();
    during_t0_ = t0;
    during_clock_ = &clock;
    during_.start();
    work();
    during_.stop();
    during_clock_ = nullptr;
    const double wall = clock.nsecsElapsed() / 1e9;
    double show = std::max(wall, 1.0 / fps_);
    if (has(s, "show_ms")) show = std::min(show, std::max(num(s, "show_ms") / 1000.0, 1.0 / fps_));
    const double k = wall > 0 ? std::min(1.0, show / wall) : 1.0;
    for (size_t i = first; i < shots_.size(); ++i) shots_[i].t = t0 + (shots_[i].t - t0) * k;
    t_ = t0 + show;
    put(ev, "wall_ms", wall * 1000.0);
    put(ev, "shown_ms", show * 1000.0);
    snap();
    return wall;
  }

  MainWindow* w_ = nullptr;
  Viewport* v_ = nullptr;
  const Guard* guard_ = nullptr;
  QString out_;
  QString base_;
  int fps_ = 30;
  double t_ = 0;  // the video's clock, seconds
  std::vector<Shot> shots_;
  QJsonArray events_;
  QImage last_;
  QImage view_keep_;        // the viewport's pixels in the last grab made while its updates were on
  bool view_gone_ = false;  // a dialog came up while they were off: a screen has lost the viewport's picture
  int held_ = 0;            // grabs that put view_keep_ back
  int lost_ = 0;            // grabs that came out without the viewport's picture (updates off behind a dialog)
  int lost0_ = 0;           // lost_ when the current step began (expect "view_lost", Round SD)
  QHash<QString, int> calls0_;  // MainWindow::kernelCalls when the current step began (expect "calls", Round SD)
  uint64_t pulls0_ = 0;         // MainWindow::kernelPulls then (expect "pulls")
#ifdef Q_OS_WIN
  HWND their_window_ = nullptr;  // the desktop's foreground window, the last time it was somebody else's
#endif
  int returned_ = 0;  // times the keyboard went back to it
  bool in_snap_ = false;
  QWidget* dialog_ = nullptr;  // the message box or input dialog being held up, if any
  QElapsedTimer dialog_clock_;
  int dialog_hold_ms_ = 1600;  // a step's "hold_ms": how long a message box stays up; an input dialog's OK if later
  QString answer_;             // what the step types into an input dialog its action opens (a step's "answer")
  bool answered_ = false;
  int answer_keys_ = 0;        // how many of the answer's keys are in
  bool answer_rest_ = false;   // the next tick types nothing: a hand rests after a space
  qint64 answered_ms_ = 0;     // when the last key went in, on the dialog's clock
  QString last_dialog_;        // the text of the message box the current step raised, if it raised one
  int grabs_ = 0;
  double grab_ms_ = 0;
  std::atomic<int> pending_{0};
  std::atomic<bool> save_failed_{false};
  QString fail_;
  QTimer during_;
  QTimer watch_;
  double during_t0_ = 0;
  QElapsedTimer* during_clock_ = nullptr;
  bool fps_hidden_ = false;

  QDockWidget* nl_dock_ = nullptr;
  QDockWidget* runs_dock_ = nullptr;
  QDockWidget* checks_dock_ = nullptr;
  QDockWidget* tree_dock_ = nullptr;
  QLineEdit* nl_input_ = nullptr;
  QPushButton* nl_btn_ = nullptr;
  QPlainTextEdit* nl_log_ = nullptr;
  QLabel* nl_preview_ = nullptr;
  QTreeWidget* tree_ = nullptr;
  QTableWidget* runs_ = nullptr;
  QTableWidget* checks_ = nullptr;
  QLabel* checks_sum_ = nullptr;
  QLabel* hint_label_ = nullptr;
  QLabel* hud_label_ = nullptr;
  QComboBox* pack_ = nullptr;
  QLineEdit* mm_[3] = {nullptr, nullptr, nullptr};  // the status bar's X, Y, Z
  QPushButton* mm_go_ = nullptr;                    // its Apply
};

bool Tour::bind(QString* err) {
  const auto dock = [this](const char* title_utf8) -> QDockWidget* {
    const QString title = QString::fromUtf8(title_utf8);
    const auto docks = w_->findChildren<QDockWidget*>();
    for (QDockWidget* d : docks)
      if (d->windowTitle() == title) return d;
    return nullptr;
  };
  nl_dock_ = dock("AI command");
  runs_dock_ = dock("Runs");
  checks_dock_ = dock("Checks");
  tree_dock_ = dock("Model");
  if (!nl_dock_ || !runs_dock_ || !checks_dock_ || !tree_dock_ || !nl_dock_->widget() || !checks_dock_->widget()) {
    *err = QStringLiteral("a dock is missing (AI command, Runs, Checks, Model)");
    return false;
  }
  nl_input_ = nl_dock_->widget()->findChild<QLineEdit*>();
  nl_btn_ = nl_dock_->widget()->findChild<QPushButton*>();
  nl_log_ = nl_dock_->widget()->findChild<QPlainTextEdit*>();
  nl_preview_ = nl_dock_->widget()->findChild<QLabel*>();
  tree_ = tree_dock_->findChild<QTreeWidget*>();
  runs_ = runs_dock_->findChild<QTableWidget*>();
  checks_ = checks_dock_->findChild<QTableWidget*>();
  checks_sum_ = checks_dock_->widget()->findChild<QLabel*>(QString(), Qt::FindDirectChildrenOnly);
  const auto combos = w_->findChildren<QComboBox*>();
  for (QComboBox* c : combos)
    if (c->findData(QStringLiteral("marine.v1")) >= 0) pack_ = c;
  // Status bar, in the order the window adds them: hint, counts, fps, "mm".
  const auto labels = w_->statusBar()->findChildren<QLabel*>(QString(), Qt::FindDirectChildrenOnly);
  if (labels.size() >= 3) {
    hint_label_ = labels[0];
    hud_label_ = labels[1];
    // The window marks the fps label with the GL string once the context is up; hide only that one.
    if (labels[2]->toolTip().startsWith(QLatin1String("GL "))) {
      labels[2]->hide();
      fps_hidden_ = true;
    }
  }
  const auto edits = w_->statusBar()->findChildren<QLineEdit*>(QString(), Qt::FindDirectChildrenOnly);
  for (QLineEdit* e : edits)
    for (int i = 0; i < 3; ++i)
      if (e->placeholderText() == QString(QLatin1Char("XYZ"[i]))) mm_[i] = e;
  const auto gos = w_->statusBar()->findChildren<QPushButton*>(QString(), Qt::FindDirectChildrenOnly);
  for (QPushButton* b : gos)
    if (b->text() == QString::fromUtf8("Apply")) mm_go_ = b;
  if (!nl_input_ || !nl_btn_ || !nl_log_ || !nl_preview_ || !tree_ || !runs_ || !checks_ || !checks_sum_ ||
      !pack_ || !hint_label_ || !hud_label_ || !mm_[0] || !mm_[1] || !mm_[2] || !mm_go_) {
    *err = QStringLiteral("a widget the tour drives is missing");
    return false;
  }
  return true;
}

QRect Tour::rectOf(const QWidget* x) const {
  if (!x || !x->isVisible()) return {};
  return QRect(x->mapTo(w_, QPoint(0, 0)), x->size());
}

QRect Tour::region(const QString& name) const {
  if (name == QLatin1String("full")) return w_->rect();
  if (name == QLatin1String("view")) return rectOf(v_);
  if (name == QLatin1String("nl")) return rectOf(nl_dock_);
  if (name == QLatin1String("nl_input")) return rectOf(nl_input_);
  if (name == QLatin1String("nl_log")) return rectOf(nl_log_);
  if (name == QLatin1String("nl_preview")) return rectOf(nl_preview_);
  if (name == QLatin1String("nl_run")) return rectOf(nl_btn_);
  if (name == QLatin1String("runs")) return rectOf(runs_dock_);
  if (name == QLatin1String("checks")) return rectOf(checks_dock_);
  if (name == QLatin1String("side")) return rectOf(runs_dock_).united(rectOf(checks_dock_));
  if (name == QLatin1String("tree")) return rectOf(tree_dock_);
  if (name == QLatin1String("status")) return rectOf(w_->statusBar());
  if (name == QLatin1String("hud")) return rectOf(hud_label_);
  if (name == QLatin1String("hint")) return rectOf(hint_label_);
  if (name == QLatin1String("pack")) return rectOf(pack_);
  if (name == QLatin1String("mm")) return rectOf(mm_[0]).united(rectOf(mm_go_));
  if (name == QLatin1String("toolbar")) {
    QRect r;
    const auto bars = w_->findChildren<QToolBar*>();
    for (const QToolBar* tb : bars) r = r.united(rectOf(tb));
    return r;
  }
  return {};
}

QJsonObject Tour::regions() const {
  QJsonObject o;
  for (const char* n : {"full", "view", "nl", "nl_input", "nl_log", "nl_preview", "nl_run", "runs", "checks", "side",
                        "tree", "status", "hud", "hint", "pack", "mm", "toolbar"})
    o.insert(QLatin1String(n), rect_json(region(QLatin1String(n))));
  return o;
}

// The window as it is, plus any dialog the program opened. A dialog is pasted at the window's centre, where it
// opens on a desktop that holds the window (Guard puts it there too, but before its size is final, so the centre
// is worked out again here).
//
// One thing QWidget::grab gets wrong, and this puts right. Until Round SD a route command held the viewport's
// updates off (MainWindow: setUpdatesEnabled(false) around RecommendRun and the queue), and grab() skips such a
// widget: its rectangle comes out as the window's plain background. A screen keeps the viewport's last picture
// instead, until a dialog comes up: the window repaints behind it and the picture is gone for the rest of the
// command. Measured on 2026-11-13 with the window on the desktop and the screen read back while a tour ran:
// during a route the viewport's pixels were those of the grab taken just before it (0 of 734,844 differ), and
// from the queue's progress dialog on they were the background grab() gives. So the viewport's pixels of the
// last grab made with its updates on are put back until a dialog shows, and the grabs after that count as lost
// (expect "view_lost"). Round SD keeps the updates on, so a tour of this window neither holds nor loses a grab;
// the repair stays for a tour of an older build.
QImage Tour::grabWindow(QJsonArray* dialogs) {
  QImage img = w_->grab().toImage().convertToFormat(QImage::Format_RGB888);
  img.setDevicePixelRatio(w_->devicePixelRatioF());
  QList<QWidget*> up;
  const auto tops = QApplication::topLevelWidgets();
  for (QWidget* tl : tops)
    if (tl != w_ && tl->isVisible() && qobject_cast<QDialog*>(tl)) up.push_back(tl);

  const qreal dpr = img.devicePixelRatio();
  const QRect vr = rectOf(v_);
  const QRect px = QRect(qRound(vr.x() * dpr), qRound(vr.y() * dpr), qRound(vr.width() * dpr), qRound(vr.height() * dpr))
                       .intersected(img.rect());
  if (v_->updatesEnabled()) {
    view_keep_ = img.copy(px);
    view_gone_ = false;
  } else {
    if (!up.isEmpty()) view_gone_ = true;
    if (view_gone_) ++lost_;
    if (!view_gone_ && !px.isEmpty() && view_keep_.size() == px.size()) {
      const size_t n = size_t(px.width()) * 3;  // RGB888
      for (int y = 0; y < px.height(); ++y)
        std::memcpy(img.scanLine(px.y() + y) + size_t(px.x()) * 3, view_keep_.constScanLine(y), n);
      ++held_;
    }
  }

  for (QWidget* tl : up) {
    const QPoint at((w_->width() - tl->width()) / 2, (w_->height() - tl->height()) / 2);
    const QPixmap pm = tl->grab();
    QPainter p(&img);
    p.drawPixmap(at, pm);
    dialogs->append(rect_json(QRect(at, tl->size())));
  }
  return img;
}

void Tour::save(const QImage& img, const QString& file) {
  while (pending_.load() > 12) QThread::msleep(4);  // a frame is tens of MB; do not queue them without bound
  pending_.fetch_add(1);
  QThreadPool::globalInstance()->start([this, img, file] {
    // Quality 80 is zlib level 1 in Qt's PNG writer: lossless, and several times faster than the default.
    if (!img.save(file, "PNG", 80)) save_failed_.store(true);
    pending_.fetch_sub(1);
  });
}

// One frame at the video clock's now. A frame equal to the last one is not written: the last one simply lasts.
void Tour::snap(bool pump) {
  if (in_snap_) return;
  in_snap_ = true;
  if (pump)
    for (int i = 0; i < 2; ++i) QApplication::processEvents();
  activate();
  QElapsedTimer c;
  c.start();
  QJsonArray dialogs;
  const QImage img = grabWindow(&dialogs);
  grab_ms_ += c.nsecsElapsed() / 1e6;
  ++grabs_;
  if (!same_pixels(img, last_)) {
    Shot sh;
    sh.t = t_;
    sh.file = QStringLiteral("f%1.png").arg(int(shots_.size()), 6, 10, QLatin1Char('0'));
    sh.dialogs = dialogs;
    save(img, out_ + QStringLiteral("/frames/") + sh.file);
    shots_.push_back(sh);
    last_ = img;
  }
  in_snap_ = false;
}

// While the program works inside a step its own event loop may spin (a route does, a file load does not); what
// the window shows meanwhile, a progress dialog say, is grabbed on the wall clock.
void Tour::duringTick() {
  if (!during_clock_ || in_snap_) return;
  t_ = during_t0_ + during_clock_->nsecsElapsed() / 1e9;
  snap(false);
}

// A message box would wait for a click that never comes. Record it, leave it up long enough to read (the step
// it interrupts is timed on the wall clock, so that is real time), then answer it. An input dialog gets the
// step's "answer" after a beat, a key a tick (150 ms) over the old value the dialog shows selected, with a tick
// of rest after a space; OK comes a beat after the last key, or at "hold_ms" if later. With no answer it is
// cancelled.
void Tour::watchTick() {
  if (in_snap_) return;
  giveBackKeyboard();
  QWidget* modal = QApplication::activeModalWidget();
  if (auto* in = qobject_cast<QInputDialog*>(modal)) {
    if (dialog_ != in) {
      dialog_ = in;
      dialog_clock_.start();
      answered_ = false;
      answer_keys_ = 0;
      answer_rest_ = false;
      answered_ms_ = 0;
      QJsonObject ev;
      put(&ev, "op", QStringLiteral("input"));
      put(&ev, "t", t_);
      put(&ev, "title", in->windowTitle());
      put(&ev, "label", in->labelText());
      put(&ev, "was", in->textValue());
      put(&ev, "answer", answer_);
      put(&ev, "held_ms", qMax(1900, dialog_hold_ms_));  // at least; the answer's keys may take longer
      events_.append(ev);
      return;
    }
    if (!answered_ && dialog_clock_.elapsed() >= 700) {
      if (answer_.isEmpty()) {
        answered_ = true;
        dialog_ = nullptr;
        in->reject();
        return;
      }
      if (answer_rest_) {
        answer_rest_ = false;
        return;
      }
      ++answer_keys_;
      in->setTextValue(answer_.left(answer_keys_));
      answer_rest_ = answer_.at(answer_keys_ - 1).isSpace();
      if (answer_keys_ >= answer_.size()) {
        answered_ = true;
        answered_ms_ = dialog_clock_.elapsed();
      }
      return;
    }
    if (answered_ && dialog_clock_.elapsed() >= qMax<qint64>(qMax(1900, dialog_hold_ms_), answered_ms_ + 600)) {
      dialog_ = nullptr;
      in->accept();
    }
    return;
  }
  auto* mb = qobject_cast<QMessageBox*>(modal);
  if (!mb) {
    dialog_ = nullptr;
    return;
  }
  if (dialog_ != mb) {
    dialog_ = mb;
    dialog_clock_.start();
    QJsonObject ev;
    put(&ev, "op", QStringLiteral("dialog"));
    put(&ev, "t", t_);
    put(&ev, "title", mb->windowTitle());
    put(&ev, "text", mb->text());
    put(&ev, "held_ms", dialog_hold_ms_);
    events_.append(ev);
    last_dialog_ = mb->windowTitle() + QLatin1Char('\n') + mb->text();
    std::fprintf(stdout, "dialog: %s: %s\n", mb->windowTitle().toUtf8().constData(), mb->text().toUtf8().constData());
    std::fflush(stdout);
    return;
  }
  if (dialog_clock_.elapsed() < dialog_hold_ms_) return;
  dialog_ = nullptr;
  mb->done(QMessageBox::Ok);
}

// The tour's windows are shown without activation (run_tour, Guard), so the desktop's keyboard stays where it
// was. Should one of them have it all the same (a click on its taskbar button, say), it goes back to the window
// that had it: what the person at the machine types next belongs there.
void Tour::giveBackKeyboard() {
#ifdef Q_OS_WIN
  const HWND fg = GetForegroundWindow();
  if (!fg) return;
  DWORD pid = 0;
  GetWindowThreadProcessId(fg, &pid);
  if (pid != GetCurrentProcessId()) {
    their_window_ = fg;
    return;
  }
  if (!their_window_ || !IsWindow(their_window_)) return;
  if (SetForegroundWindow(their_window_)) ++returned_;
#endif
}

// No tour window has the desktop's focus. Qt is told which one is in use, the dialog on top or else the window,
// so focus, the caret, the default button and the selection colours are those of a window in use, and the window
// under a dialog looks as it does under one.
void Tour::activate() {
  QWidget* top = QApplication::activeModalWidget();
  if (!top) top = w_;
  if (QApplication::activeWindow() == top) return;
  QT_WARNING_PUSH
  QT_WARNING_DISABLE_DEPRECATED
  QApplication::setActiveWindow(top);
  QT_WARNING_POP
}

void Tour::focusInput() {
  activate();
  if (!nl_input_->hasFocus()) nl_input_->setFocus(Qt::OtherFocusReason);
}

void Tour::key(QWidget* to, int k, const QString& text) {
  QKeyEvent press(QEvent::KeyPress, k, Qt::NoModifier, text);
  QApplication::sendEvent(to, &press);
  QKeyEvent release(QEvent::KeyRelease, k, Qt::NoModifier, text);
  QApplication::sendEvent(to, &release);
}

void Tour::glide(const Viewport::Camera& a, const Viewport::Camera& b, double ms, bool linear) {
  snap();
  const int n = int(std::lround(ms / 1000.0 * fps_));
  if (n <= 0) {
    v_->setCamera(b.yaw, b.pitch, b.dist, b.target);
    return;
  }
  for (int i = 1; i <= n; ++i) {
    const double x = double(i) / n;
    const double k = linear ? x : ease(x);
    const float yaw = float(a.yaw + (b.yaw - a.yaw) * k);
    const float pitch = float(a.pitch + (b.pitch - a.pitch) * k);
    // Distance in ratio, so a zoom moves at one speed on the screen.
    const float dist = float(a.dist * std::pow(double(b.dist) / std::max(1e-3, double(a.dist)), k));
    v_->setCamera(yaw, pitch, dist, a.target + (b.target - a.target) * float(k));
    t_ += 1.0 / fps_;
    snap();
  }
}

void Tour::state(QJsonObject* ev, bool with_log) const {
  put(ev, "hud", w_->hudText());
  put(ev, "hint", hint_label_->toolTip());       // the whole hint; after a queue, its per-system summary
  put(ev, "hint_shown", hint_label_->text());    // what the status bar shows, cut to its width
  put(ev, "pack", w_->packId());
  put(ev, "runs", runs_->rowCount());
  // The run table's own numbers, summed: its Length (mm) column and its hidden Bends column.
  double len_mm = 0, bends = 0;
  for (int r = 0; r < runs_->rowCount(); ++r) {
    if (runs_->item(r, 3)) len_mm += runs_->item(r, 3)->text().toDouble();
    if (runs_->item(r, 4)) bends += runs_->item(r, 4)->text().toDouble();
  }
  put(ev, "len_mm", len_mm);
  put(ev, "bends", bends);
  // The run table's order (Round SD): its first row, and its rows' names in order as one hash, so two takes can be
  // compared row for row without writing 85 names into every step.
  QStringList names;
  for (int r = 0; r < runs_->rowCount(); ++r) names << (runs_->item(r, 0) ? runs_->item(r, 0)->text() : QString());
  put(ev, "run_first", names.isEmpty() ? QString() : names.front());
  uint64_t fnv = 1469598103934665603ull;  // FNV-1a over the names' UTF-8, a newline after each
  for (const QString& n : names)
    for (const char c : n.toUtf8() + '\n') fnv = (fnv ^ uint8_t(c)) * 1099511628211ull;
  put(ev, "run_order", QString::number(fnv, 16));
  const auto tsel = tree_->selectedItems();
  put(ev, "tree_sel", tsel.isEmpty() ? QString() : tsel.front()->text(0));
  put(ev, "mm_fields", mm_[0]->text() + QLatin1Char(',') + mm_[1]->text() + QLatin1Char(',') + mm_[2]->text());
  put(ev, "checks", checks_sum_->text());
  put(ev, "check_rows", checkRows());
  put(ev, "armed", nl_btn_->isEnabled());
  put(ev, "preview", nl_preview_->text());
  put(ev, "selected", v_->selectedId());
  if (!with_log) return;
  const QStringList lines = nl_log_->toPlainText().split(QLatin1Char('\n'));
  QJsonArray tail;
  for (int i = std::max<int>(0, int(lines.size()) - 8); i < lines.size(); ++i) tail.append(lines[i]);
  put(ev, "log_tail", tail);
  put(ev, "log_lines", int(lines.size()));
}

// The checks dock's rows as it shows them, a row's cells joined: code and its gloss, verdict, measured against
// the limit, subject. A caption that quotes a number from there names the row in the step's "expect".
QJsonArray Tour::checkRows() const {
  QJsonArray rows;
  for (int r = 0; r < checks_->rowCount() && r < 64; ++r) rows.append(rowText(checks_, r));
  return rows;
}

QString Tour::rowText(const QTableWidget* t, int row) {
  QStringList cells;
  for (int c = 0; c < t->columnCount(); ++c)
    cells << (t->item(row, c) ? t->item(row, c)->text().simplified() : QString());
  return cells.join(QStringLiteral(" | "));
}

// Where a table shows a row (row >= 0: its cells), a column (col >= 0: that column's cell in every row) or one
// cell, in window coordinates; empty if it is scrolled out of sight. A highlight names what a row says and the
// window says where that is, so an outline cannot sit on the wrong row.
QRect Tour::cellsRect(const QTableWidget* t, int row, int col) const {
  QRect r;
  for (int y = 0; y < t->rowCount(); ++y) {
    if (row >= 0 && y != row) continue;
    for (int x = 0; x < t->columnCount(); ++x) {
      if ((col >= 0 && x != col) || t->isColumnHidden(x) || !t->item(y, x)) continue;
      r = r.united(t->visualItemRect(t->item(y, x)));
    }
  }
  r = r.intersected(t->viewport()->rect());
  return r.isEmpty() ? QRect() : QRect(t->viewport()->mapTo(w_, r.topLeft()), r.size());
}

bool Tour::expect(const QJsonObject& s) {
  if (!has(s, "expect")) return true;
  const QJsonObject e = s.value(QLatin1String("expect")).toObject();
  const auto want = [this, &e](const char* k, const QString& got) {
    if (!has(e, k) || got.contains(str(e, k))) return true;
    fail_ = QStringLiteral("expect %1: wanted \"%2\" in \"%3\"").arg(QLatin1String(k), str(e, k), got);
    return false;
  };
  if (!want("hud", w_->hudText())) return false;
  if (!want("log", nl_log_->toPlainText())) return false;
  if (!want("preview", nl_preview_->text())) return false;
  if (!want("checks", checks_sum_->text())) return false;
  if (has(e, "check_row")) {
    bool found = false;
    const QJsonArray rows = checkRows();
    for (const QJsonValue& r : rows) found = found || r.toString().contains(str(e, "check_row"));
    if (!found) return fail(QStringLiteral("expect check_row: no row of the checks dock holds \"%1\"").arg(str(e, "check_row")));
  }
  if (has(e, "dialog") && !last_dialog_.contains(str(e, "dialog")))
    return fail(QStringLiteral("expect dialog: wanted \"%1\" in \"%2\"").arg(str(e, "dialog"), last_dialog_));
  // Round SD's checks, each an equality: the whole message box (title, a newline, its text); how many times the
  // window sent a kernel command, and read the document back, during the step; grabs of the step that lost the
  // viewport's picture; the model tree's selected row; the run table's first row; the status bar's X,Y,Z as typed.
  if (has(e, "dialog_is") && last_dialog_ != str(e, "dialog_is"))
    return fail(QStringLiteral("expect dialog_is: wanted \"%1\", got \"%2\"").arg(str(e, "dialog_is"), last_dialog_));
  if (has(e, "calls")) {
    const QJsonObject c = e.value(QLatin1String("calls")).toObject();
    const QHash<QString, int> now = w_->kernelCalls();
    for (auto it = c.begin(); it != c.end(); ++it) {
      const int got = now.value(it.key()) - calls0_.value(it.key());
      if (got != it.value().toInt())
        return fail(QStringLiteral("expect calls: %1 sent %2 times, wanted %3").arg(it.key()).arg(got).arg(it.value().toInt()));
    }
  }
  if (has(e, "pulls") && int(w_->kernelPulls() - pulls0_) != int(num(e, "pulls")))
    return fail(QStringLiteral("expect pulls: the window read the document back %1 times, wanted %2")
                    .arg(int(w_->kernelPulls() - pulls0_))
                    .arg(int(num(e, "pulls"))));
  if (has(e, "view_lost") && lost_ - lost0_ != int(num(e, "view_lost")))
    return fail(QStringLiteral("expect view_lost: %1 grabs without the viewport's picture, wanted %2")
                    .arg(lost_ - lost0_)
                    .arg(int(num(e, "view_lost"))));
  if (has(e, "tree_sel")) {
    const auto sel = tree_->selectedItems();
    const QString got = sel.isEmpty() ? QString() : sel.front()->text(0);
    if (got != str(e, "tree_sel"))
      return fail(QStringLiteral("expect tree_sel: the model tree's selected row is \"%1\", wanted \"%2\"").arg(got, str(e, "tree_sel")));
  }
  if (has(e, "run_first") && (runs_->rowCount() == 0 || !runs_->item(0, 0) || runs_->item(0, 0)->text() != str(e, "run_first")))
    return fail(QStringLiteral("expect run_first: the run table's first row is \"%1\", wanted \"%2\"")
                    .arg(runs_->rowCount() && runs_->item(0, 0) ? runs_->item(0, 0)->text() : QString(), str(e, "run_first")));
  if (has(e, "mm_fields")) {
    const QString got = mm_[0]->text() + QLatin1Char(',') + mm_[1]->text() + QLatin1Char(',') + mm_[2]->text();
    if (got != str(e, "mm_fields"))
      return fail(QStringLiteral("expect mm_fields: X,Y,Z read \"%1\", wanted \"%2\"").arg(got, str(e, "mm_fields")));
  }
  if (has(e, "pack") && w_->packId() != str(e, "pack"))
    return fail(QStringLiteral("expect pack: wanted %1, got %2").arg(str(e, "pack"), w_->packId()));
  if (has(e, "armed") && nl_btn_->isEnabled() != e.value(QLatin1String("armed")).toBool())
    return fail(QStringLiteral("expect armed: 'Execute' is %1").arg(nl_btn_->isEnabled() ? "enabled" : "disabled"));
  return true;
}

bool Tour::step(const QJsonObject& s, QJsonObject* ev) {
  const QString op = str(s, "op");
  dialog_hold_ms_ = int(num(s, "hold_ms", 1600));
  last_dialog_.clear();

  // Notes for the video's editor. They change nothing in the window and take no time.
  if (op == QLatin1String("caption") || op == QLatin1String("view") || op == QLatin1String("highlight") ||
      op == QLatin1String("note")) {
    const QJsonValue on = s.value(QLatin1String("on"));
    if (on.isString()) {
      const QRect r = region(on.toString());
      if (r.isEmpty()) return fail(QStringLiteral("no region named %1").arg(on.toString()));
      put(ev, "rect", rect_json(r));
    }
    // A table's row by what it says, as the window shows it now: "check_row" in the checks dock, "run_row" in
    // the run list; "run_col" is a column of the run list by its header, over every row.
    const auto row_rect = [&](const QTableWidget* t, const char* key, const char* what) {
      if (!has(s, key)) return true;
      QRect rc;
      for (int r = 0; r < t->rowCount() && rc.isEmpty(); ++r)
        if (rowText(t, r).contains(str(s, key))) rc = cellsRect(t, r, -1);
      if (rc.isEmpty()) return fail(QStringLiteral("no row of %1 shows \"%2\"").arg(QLatin1String(what), str(s, key)));
      put(ev, "rect", rect_json(rc));
      return true;
    };
    if (!row_rect(checks_, "check_row", "the checks dock") || !row_rect(runs_, "run_row", "the run list")) return false;
    if (has(s, "run_col")) {
      int col = -1;
      for (int c = 0; c < runs_->columnCount(); ++c)
        if (runs_->horizontalHeaderItem(c) && runs_->horizontalHeaderItem(c)->text() == str(s, "run_col")) col = c;
      const QRect rc = col < 0 ? QRect() : cellsRect(runs_, -1, col);
      if (rc.isEmpty()) return fail(QStringLiteral("no column \"%1\" in the run list").arg(str(s, "run_col")));
      put(ev, "rect", rect_json(rc));
    }
    return true;
  }

  if (op == QLatin1String("wait")) {
    snap();
    t_ += num(s, "ms", 500) / 1000.0;
    return true;
  }

  if (op == QLatin1String("layout")) {
    w_->resizeDocks({nl_dock_}, {int(num(s, "nl_h", nl_dock_->height()))}, Qt::Vertical);
    for (int i = 0; i < 4; ++i) QApplication::processEvents();
    put(ev, "regions", regions());
    return true;
  }

  // File > Demo > <scene>: a new document, then the scene, as the menu entry does.
  if (op == QLatin1String("demo")) {
    const QByteArray kind = str(s, "kind", QStringLiteral("demo")).toUtf8();
    QString err;
    bool ok = false;
    timed(s, ev, [&] {
      QMetaObject::invokeMethod(w_, "newDoc", Qt::DirectConnection);
      ok = w_->loadDemoScene(kind.constData(), &err);
    });
    if (!ok) return fail(QStringLiteral("demo scene %1: %2").arg(QString::fromUtf8(kind), err));
    return true;
  }

  // File > Open…, without the file dialog.
  if (op == QLatin1String("open")) {
    const QString file = path(str(s, "path"));
    if (!QFileInfo::exists(file)) return fail(QStringLiteral("no such document: %1").arg(file));
    QString summary;
    timed(s, ev, [&] { summary = w_->proveOpenObrussa(file); });
    put(ev, "summary", summary);
    if (!summary.startsWith(QLatin1String("obrussa="))) return fail(summary);
    return true;
  }

  // Keys into the AI command line. "cps" is the speed over the whole text; the beat between two keys is a hand's
  // (key_beats).
  if (op == QLatin1String("type")) {
    const QString text = str(s, "text");
    const double beat = 1.0 / std::max(1.0, num(s, "cps", 11));
    const std::vector<double> beats = key_beats(text);
    focusInput();
    snap();
    for (int k = 0; k < text.size(); ++k) {
      const QChar c = text.at(k);
      t_ += beat * beats[size_t(k)];
      key(nl_input_, c.unicode() < 0x80 ? int(c.toUpper().unicode()) : int(Qt::Key_unknown), QString(c));
      snap();
    }
    put(ev, "typed", nl_input_->text());
    return true;
  }

  if (op == QLatin1String("clear")) {
    focusInput();
    nl_input_->selectAll();
    key(nl_input_, Qt::Key_Backspace, QString());
    return true;
  }

  // Enter in the AI command line: the parser reads the sentence; a reading that changes nothing runs at once.
  if (op == QLatin1String("enter")) {
    focusInput();
    put(ev, "press_t", t_);
    timed(s, ev, [&] { key(nl_input_, Qt::Key_Return, QStringLiteral("\r")); });
    return true;
  }

  // Execute: the button goes down for a beat, then its click.
  if (op == QLatin1String("run")) {
    if (!nl_btn_->isEnabled()) return fail(QStringLiteral("'Execute' is disabled: nothing waits to run"));
    activate();
    snap();
    put(ev, "rect", rect_json(rectOf(nl_btn_)));
    put(ev, "press_t", t_);
    nl_btn_->setDown(true);
    snap();
    t_ += 0.2;
    nl_btn_->setDown(false);
    timed(s, ev, [&] { nl_btn_->click(); });
    return true;
  }

  // Runs: the first row whose name holds "name", selected as a click on it selects it.
  if (op == QLatin1String("select_run")) {
    int row = -1;
    for (int r = 0; r < runs_->rowCount() && row < 0; ++r)
      if (runs_->item(r, 0) && runs_->item(r, 0)->text().contains(str(s, "name"))) row = r;
    if (row < 0) return fail(QStringLiteral("no run row named %1").arg(str(s, "name")));
    activate();
    put(ev, "press_t", t_);
    timed(s, ev, [&] {
      runs_->clearSelection();
      runs_->scrollToItem(runs_->item(row, 0), QAbstractItemView::PositionAtCenter);
      runs_->selectRow(row);
    });
    // The row is looked up again: selecting refreshes the table, and the run may sit on another row now.
    for (int r = 0; r < runs_->rowCount(); ++r) {
      if (!runs_->item(r, 0) || !runs_->item(r, 0)->isSelected()) continue;
      row = r;
      QRect rr;
      for (int c = 0; c < runs_->columnCount(); ++c)
        if (runs_->item(r, c)) rr = rr.united(runs_->visualItemRect(runs_->item(r, c)));
      put(ev, "rect", rect_json(QRect(runs_->viewport()->mapTo(w_, rr.topLeft()), rr.size())));
      break;
    }
    put(ev, "run_name", runs_->item(row, 0) ? runs_->item(row, 0)->text() : QString());
    put(ev, "run_status", runs_->item(row, 2) ? runs_->item(row, 2)->text() : QString());
    return true;
  }

  if (op == QLatin1String("deselect")) {
    runs_->clearSelection();
    v_->clearSelection();
    return true;
  }

  // 3D view: the entity with this id selected, the way a click on it ends (Viewport::pickAt sets the id and sends
  // selectionChanged). The script names the id: a saved document keeps its ids.
  if (op == QLatin1String("view_select")) {
    const QString id = str(s, "id");
    activate();
    put(ev, "press_t", t_);
    timed(s, ev, [&] { v_->setSelectedId(id); });
    if (v_->selectedId() != id) return fail(QStringLiteral("the view did not select %1").arg(id));
    return true;
  }

  if (op == QLatin1String("pack")) {
    const QString id = str(s, "id");
    QString got;
    put(ev, "rect", rect_json(rectOf(pack_)));
    put(ev, "press_t", t_);
    timed(s, ev, [&] { got = w_->selectRulePack(id); });
    if (w_->packId() != id) return fail(QStringLiteral("rule pack %1 was not taken (%2)").arg(id, got));
    return true;
  }

  // A toolbar or menu action by its text (the menu's, or the shorter one under its toolbar button); the
  // toolbar button goes down for a beat first. "answer" is what goes into an input dialog the action opens.
  if (op == QLatin1String("tool")) {
    const QString text = str(s, "text");
    answer_ = str(s, "answer");
    QAction* act = nullptr;
    const auto acts = w_->findChildren<QAction*>();
    for (QAction* a : acts)
      if (a->text() == text || a->iconText() == text) {
        act = a;
        break;
      }
    if (!act || !act->isEnabled()) return fail(QStringLiteral("no enabled action \"%1\"").arg(text));
    QToolButton* btn = nullptr;
    const auto bars = w_->findChildren<QToolBar*>();
    for (QToolBar* tb : bars)
      if (auto* x = qobject_cast<QToolButton*>(tb->widgetForAction(act))) btn = x;
    activate();
    if (btn) {
      snap();
      put(ev, "rect", rect_json(rectOf(btn)));
      put(ev, "press_t", t_);
      btn->setDown(true);
      snap();
      t_ += 0.2;
      btn->setDown(false);
    }
    timed(s, ev, [&] { act->trigger(); });
    return true;
  }

  // Model tree: the check box of a row, set the way a click on it sets it. Unticking a group hides its entities.
  if (op == QLatin1String("tree_check")) {
    const QString text = str(s, "text");
    QTreeWidgetItem* it = nullptr;
    for (int i = 0; i < tree_->topLevelItemCount() && !it; ++i)
      if (tree_->topLevelItem(i)->text(0) == text) it = tree_->topLevelItem(i);
    if (!it) {
      const auto found = tree_->findItems(text, Qt::MatchExactly | Qt::MatchRecursive, 0);
      if (!found.isEmpty()) it = found.front();
    }
    if (!it || !(it->flags() & Qt::ItemIsUserCheckable)) return fail(QStringLiteral("no check box named %1").arg(text));
    tree_->scrollToItem(it);
    const bool on = s.value(QLatin1String("on")).toBool(true);
    put(ev, "press_t", t_);
    timed(s, ev, [&] { it->setCheckState(0, on ? Qt::Checked : Qt::Unchecked); });
    const QRect r = tree_->visualItemRect(it);
    put(ev, "rect", rect_json(QRect(tree_->viewport()->mapTo(w_, r.topLeft()), r.size())));
    return true;
  }

  // Model tree: the one row that starts with "starts", made current as a click on it does; the window selects that
  // entity. A part placed during the tour has no name the script can know: its row reads "Box ·" and four
  // characters of its id.
  if (op == QLatin1String("pick")) {
    const QString text = str(s, "starts");
    const auto found = tree_->findItems(text, Qt::MatchStartsWith | Qt::MatchRecursive, 0);
    if (found.size() != 1)
      return fail(QStringLiteral("%1 rows start with %2 in the model tree").arg(found.size()).arg(text));
    QTreeWidgetItem* it = found.front();
    activate();
    tree_->scrollToItem(it, QAbstractItemView::PositionAtCenter);
    put(ev, "press_t", t_);
    timed(s, ev, [&] { tree_->setCurrentItem(it); });
    if (v_->selectedId().isEmpty()) return fail(QStringLiteral("the row %1 selected nothing").arg(text));
    const QRect r = tree_->visualItemRect(it);
    put(ev, "rect", rect_json(QRect(tree_->viewport()->mapTo(w_, r.topLeft()), r.size())));
    return true;
  }

  // The status bar's X Y Z and Apply: in Move mode that puts the selected part there. x, y, z are mm; one left
  // out stays where the selected part is. The numbers are typed, then the button is pressed.
  if (op == QLatin1String("mm")) {
    double to[3] = {num(s, "x"), num(s, "y"), num(s, "z")};
    const auto& insts = w_->document().instances;
    const auto f = insts.find(v_->selectedId().toStdString());
    if (f != insts.end()) {
      if (!has(s, "x")) to[0] = f->second.xform.t.x;
      if (!has(s, "y")) to[1] = f->second.xform.t.y;
      if (!has(s, "z")) to[2] = f->second.xform.t.z;
    } else if (!has(s, "x") || !has(s, "y") || !has(s, "z")) {
      return fail(QStringLiteral("mm: no part is selected to take the missing coordinate from"));
    }
    const double beat = 1.0 / std::max(1.0, num(s, "cps", 9));
    QJsonArray typed;
    activate();
    for (int i = 0; i < 3; ++i) {
      QString text = QString::number(to[i], 'f', 3);
      while (text.contains(QLatin1Char('.')) && (text.endsWith(QLatin1Char('0')) || text.endsWith(QLatin1Char('.'))))
        text.chop(1);
      mm_[i]->setFocus(Qt::OtherFocusReason);
      mm_[i]->selectAll();
      if (!mm_[i]->text().isEmpty()) key(mm_[i], Qt::Key_Backspace, QString());
      snap();
      const std::vector<double> beats = key_beats(text);
      for (int k = 0; k < text.size(); ++k) {
        const QChar c = text.at(k);
        t_ += beat * beats[size_t(k)];
        key(mm_[i], c.isDigit() ? Qt::Key_0 + c.digitValue() : c == QLatin1Char('-') ? Qt::Key_Minus : Qt::Key_Period,
            QString(c));
        snap();
      }
      typed.append(mm_[i]->text());
      if (i < 2) t_ += 0.15;  // on to the next field
    }
    put(ev, "typed", typed);
    // The last key is in ("keys_t"). The hand leaves the keys and takes the mouse to Apply.
    put(ev, "keys_t", t_);
    t_ += 0.9;
    put(ev, "rect", rect_json(rectOf(mm_go_)));
    snap();
    put(ev, "press_t", t_);
    mm_go_->setDown(true);
    snap();
    t_ += 0.2;
    mm_go_->setDown(false);
    timed(s, ev, [&] { mm_go_->click(); });
    return true;
  }

  // Camera: yaw, pitch, dist, target (the four Viewport::setCamera takes); one left out stays. Glides over ms.
  if (op == QLatin1String("camera")) {
    const Viewport::Camera a = v_->camera();
    Viewport::Camera b = a;
    if (has(s, "yaw")) b.yaw = float(num(s, "yaw"));
    if (has(s, "pitch")) b.pitch = float(num(s, "pitch"));
    if (has(s, "dist")) b.dist = float(num(s, "dist"));
    const QJsonArray tg = s.value(QLatin1String("target")).toArray();
    if (tg.size() == 3) b.target = QVector3D(float(tg[0].toDouble()), float(tg[1].toDouble()), float(tg[2].toDouble()));
    glide(a, b, num(s, "ms", 0), s.value(QLatin1String("linear")).toBool(false));
    return true;
  }

  return fail(QStringLiteral("unknown op \"%1\"").arg(op));
}

// keep_going (the screenplay's "keep_going", Round SD): an expect that does not hold is written down and the next
// step runs, so one take of an older build shows every check it fails. A step that cannot be done still stops, and
// the end names every miss as "step i: …", that step last.
bool Tour::play(const QJsonArray& steps, bool keep_going) {
  QStringList missed;
  activate();
  watch_.start();
  for (int i = 0; i < steps.size(); ++i) {
    const QJsonObject s = steps.at(i).toObject();
    const QString op = str(s, "op");
    QJsonObject ev = s;
    put(&ev, "i", i);
    put(&ev, "t", t_);
    QElapsedTimer c;
    c.start();
    lost0_ = lost_;
    calls0_ = w_->kernelCalls();
    pulls0_ = w_->kernelPulls();
    bool ok = step(s, &ev);
    put(&ev, "t_end", t_);
    const bool note = op == QLatin1String("caption") || op == QLatin1String("view") ||
                      op == QLatin1String("highlight") || op == QLatin1String("note");
    const bool done = ok;
    if (!note) {
      state(&ev, op == QLatin1String("enter") || op == QLatin1String("run"));
      // What the step cost the kernel: the commands the window sent and its reads of the whole document.
      QJsonObject calls;
      const QHash<QString, int> now = w_->kernelCalls();
      for (auto it = now.begin(); it != now.end(); ++it)
        if (it.value() != calls0_.value(it.key())) calls.insert(it.key(), it.value() - calls0_.value(it.key()));
      put(&ev, "calls", calls);
      put(&ev, "pulls", int(w_->kernelPulls() - pulls0_));
      put(&ev, "lost", lost_ - lost0_);
    }
    if (ok) ok = expect(s);
    if (!ok) put(&ev, "fail", fail_);
    events_.append(ev);
    std::fprintf(stdout, "step %d %s t=%.2f..%.2f took=%.0fms shots=%d%s%s\n", i, op.toUtf8().constData(),
                 ev.value(QLatin1String("t")).toDouble(), t_, c.nsecsElapsed() / 1e6, int(shots_.size()),
                 ok ? "" : " FAIL ", ok ? "" : fail_.toUtf8().constData());
    std::fflush(stdout);
    if (ok) continue;
    missed << QStringLiteral("step %1: %2").arg(i).arg(fail_);
    if (!keep_going || !done) break;
    fail_.clear();
  }
  snap();
  watch_.stop();
  // keep_going: the end names every miss, the step that could not be done last.
  if (keep_going && !missed.isEmpty()) fail_ = missed.join(QStringLiteral(" | "));
  return fail_.isEmpty();
}

bool Tour::write(bool ok, double wall_s, const QJsonObject& script) {
  QThreadPool::globalInstance()->waitForDone();
  QJsonArray frames;
  for (const Shot& sh : shots_) {
    QJsonObject f;
    put(&f, "t", sh.t);
    put(&f, "file", sh.file);
    if (!sh.dialogs.isEmpty()) put(&f, "dialogs", sh.dialogs);
    frames.append(f);
  }
  QJsonObject info;
  put(&info, "gl_vendor", v_->glVendor());
  put(&info, "gl", v_->glInfo());
  put(&info, "shaded", v_->shaded());
  put(&info, "scale_factor", qEnvironmentVariable("QT_SCALE_FACTOR"));
  put(&info, "session", qEnvironmentVariable("SESSIONNAME"));
  put(&info, "llm_key_set", qEnvironmentVariableIsSet("ANTHROPIC_API_KEY"));
  put(&info, "fps_label_hidden", fps_hidden_);
  put(&info, "written", QDateTime::currentDateTime().toString(Qt::ISODate));
  put(&info, "wall_s", wall_s);
  put(&info, "grabs", grabs_);
  put(&info, "grab_ms_mean", grabMsMean());
  put(&info, "viewport_held", held_);          // grabs that kept the viewport's last picture (see grabWindow)
  put(&info, "viewport_lost", lost_);          // grabs without it: its updates off behind a dialog (Round SD)
  put(&info, "keyboard_returned", returned_);  // times the desktop's keyboard went back to its window
  put(&info, "dialogs_placed", guard_ ? guard_->placed() : 0);  // dialogs opened over the tour window, not activated
  put(&info, "input_dropped", guard_ ? guard_->dropped() : 0);  // keys and mouse events of the desktop, not taken
  put(&info, "pos", QJsonArray{w_->x(), w_->y()});
  QJsonObject root;
  put(&root, "ok", ok && !save_failed_.load());
  if (!fail_.isEmpty()) put(&root, "fail", fail_);
  if (save_failed_.load()) put(&root, "save_failed", true);
  put(&root, "title", str(script, "title"));
  put(&root, "fps", fps_);
  put(&root, "size", QJsonArray{w_->width(), w_->height()});
  put(&root, "dpr", w_->devicePixelRatioF());
  put(&root, "pixels", last_.isNull() ? QJsonArray{} : QJsonArray{last_.width(), last_.height()});
  put(&root, "duration", t_);
  put(&root, "info", info);
  put(&root, "regions", regions());
  put(&root, "frames", frames);
  put(&root, "events", events_);
  QFile f(out_ + QStringLiteral("/timeline.json"));
  if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) return false;
  f.write(QJsonDocument(root).toJson(QJsonDocument::Indented));
  return !save_failed_.load();
}

}  // namespace

int run_tour(const QString& script_path, const QString& out_dir) {
  const auto die = [](const QString& why) {
    std::fprintf(stdout, "TOUR FAIL %s\n", why.toUtf8().constData());
    std::fflush(stdout);
    return 2;
  };
  QFile sf(script_path);
  if (!sf.open(QIODevice::ReadOnly)) return die(QStringLiteral("cannot read ") + script_path);
  QJsonParseError pe;
  const QJsonDocument jd = QJsonDocument::fromJson(sf.readAll(), &pe);
  if (!jd.isObject()) return die(QStringLiteral("script is not a JSON object: ") + pe.errorString());
  const QJsonObject script = jd.object();
  if (qEnvironmentVariableIsSet("ANTHROPIC_API_KEY") && !script.value(QLatin1String("allow_llm")).toBool(false))
    return die(QStringLiteral("ANTHROPIC_API_KEY is set: a tour would send its sentences out. Unset it, or say \"allow_llm\": true"));
  if (!QDir().mkpath(out_dir + QStringLiteral("/frames"))) return die(QStringLiteral("cannot make ") + out_dir);

  QElapsedTimer wall;
  wall.start();
  QApplication::setCursorFlashTime(0);  // a caret that does not blink: equal frames stay equal
  MainWindow w;
  Guard guard(&w);
  qApp->installEventFilter(&guard);
  // No frame: Windows holds a framed window to the screen's size, and the grab leaves the title bar out anyway.
  w.setWindowFlags(Qt::Window | Qt::FramelessWindowHint);
  w.setAttribute(Qt::WA_ShowWithoutActivating);
  const QJsonArray size = script.value(QLatin1String("size")).toArray();
  w.resize(size.size() == 2 ? size[0].toInt(1920) : 1920, size.size() == 2 ? size[1].toInt(960) : 960);
  const QJsonArray pos = script.value(QLatin1String("pos")).toArray();
  if (pos.size() == 2) w.move(pos[0].toInt(), pos[1].toInt());
  w.show();
  QApplication::processEvents();
  Viewport* v = w.viewport();
  if (v && v->glInfo().isEmpty()) {
    QEventLoop wait;
    QObject::connect(v, &Viewport::glReady, &wait, &QEventLoop::quit);
    QTimer::singleShot(20000, &wait, &QEventLoop::quit);
    wait.exec();
  }
  if (!v || v->glInfo().isEmpty()) return die(QStringLiteral("the viewport has no GL context"));
  for (int i = 0; i < 4; ++i) QApplication::processEvents();

  Tour tour(&w, &guard, out_dir, QFileInfo(script_path).absolutePath(), script.value(QLatin1String("fps")).toInt(30));
  QString err;
  if (!tour.bind(&err)) return die(err);
  const bool played = tour.play(script.value(QLatin1String("steps")).toArray(),
                                script.value(QLatin1String("keep_going")).toBool(false));
  const bool written = tour.write(played, wall.nsecsElapsed() / 1e9, script);
  std::fprintf(stdout, "TOUR %s frames=%d grabs=%d grab_ms=%.1f video_s=%.2f wall_s=%.1f size=%dx%d dpr=%.2f%s%s\n",
               played && written ? "ok" : "FAIL", tour.shots(), tour.grabs(), tour.grabMsMean(), tour.videoSeconds(),
               wall.nsecsElapsed() / 1e9, w.width(), w.height(), w.devicePixelRatioF(),
               tour.failure().isEmpty() ? "" : " ", tour.failure().toUtf8().constData());
  std::fflush(stdout);
  return played && written ? 0 : 2;
}
