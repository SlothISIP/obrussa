#pragma once
#include <QMainWindow>
#include "obrussa/document.h"
#include "obrussa/nl_command.h"
#include <QByteArray>
#include <QHash>
#include <QMutex>
#include <functional>
#include "kernel_host.h"
#include "viewport.h"

class Viewport;
class ModelTree;
class QLabel;
class QComboBox;
class QAction;
class QLineEdit;
class QTableWidget;
class QDockWidget;
class QMenu;
class QPlainTextEdit;
class QPushButton;
class LlmClient;

QString cmd_fail_text(const obrussa::CmdOut& o, const obrussa::Document* doc = nullptr);

class MainWindow : public QMainWindow {
  Q_OBJECT
 public:
  explicit MainWindow(QWidget* parent = nullptr);
  ~MainWindow() override;
  Viewport* viewport() const { return view_; }
  bool loadGeneratedG10(QString* err, int* n_face = nullptr);
  bool loadDemoCompartment(QString* err = nullptr);
  bool loadDemoScene(const char* kind, QString* err = nullptr);
  QString proveSaveOpenRoundtrip();
  void fillOnscreenFpsTess(size_t ntri_target);
  void frameG10Grid();
  void refreshHud() { refreshStatus(); }
  // fps label only: refreshStatus pulls the document, which a frame-rate loop must not do.
  void refreshFps();
  size_t tessTriangles() const;
  size_t instanceCount() const { return doc_.instances.size(); }
  // The window's copy of the document, read-only: --tour looks a part's position up in it.
  const obrussa::Document& document() const { return doc_; }
  // How many times the window sent each kernel command, and how many times it read the whole document
  // back (a pull: DumpDoc and every mesh). --tour checks what picking a run costs (Round SD). The route
  // commands send from a worker thread, so the count is behind a mutex.
  QHash<QString, int> kernelCalls() const {
    QMutexLocker lock(&calls_mu_);
    return kernel_calls_;
  }
  uint64_t kernelPulls() const { return host_.pulls(); }
  QString proveRecommendQueue();
  QString formatVerifiedCandidates(const obrussa::CmdOut& o) const;
  QString proveCandidateN();
  QString selectRulePack(const QString& id);
  QString hudFps() const;
  QString hudText() const;
  QString provePickFilter();
  QString proveG10UiSoak();
  QString packId() const;
  double lvPowerSignalMm() const;
  int systemPaletteCount() const;
  QString proveHudRunStatus();
  QString provePanel();
  // Demo scene as the menu builds it, optionally routed with Recommend all; one summary line.
  QString proveDemoScene(const QString& kind, bool route);
  // --obrussa-shot: a saved file opened as Open document does, without the dialog; one summary line (run statuses, rule pack combo).
  QString proveOpenObrussa(const QString& path);
  // --nl-prove: the AI-command dock path, one summary line.
  QString proveNl(const QString& kind, const QString& sentence);
  // Proof flags: answer every LLM ask from its request body and send nothing out.
  void setLlmResponder(std::function<QByteArray(const QByteArray&)> r);
  // --sketch-prove: headless proof of the sketch tool.
  QString proveSketch();
  // --demo-shot --pick: selects the first run by id, else the first part, as a click would.
  void pickFirstForShot();
  // --demo-shot --focus <name>: frames the first part whose name contains it, to inspect detail.
  bool focusNamed(const QString& needle);

 protected:
  void resizeEvent(QResizeEvent* e) override;
  void showEvent(QShowEvent* e) override;

 private slots:
  void newDoc();
  void loadDemoKind();
  void openDoc();
  void saveDoc();
  void importStep();
  void undo();
  void redo();
  void onFilter(int idx);
  void onSelection(const QString& id);
  void onWorldClick(obrussa::Vec3 p, const QString& entity, Qt::MouseButton button);
  void toolSelect();
  void toolPlace();
  void toolMove();
  void toolPort();
  void toolSketch();
  void toolRecommend();
  void toolRecommendQueue();
  void toolMeasure();
  void toolClash();
  void boxSize();
  void cylSize();
  void deleteSelected();
  void commitSelected();
  void reverifySelected();
  void corridorPrefer();
  void corridorForbid();
  void clashVsRest();
  void hideSelected();
  void isolateSelected();
  void showAll();
  void applyMm();
  void onPackChosen(int idx);

 private:
  enum class Tool { Select, Place, Move, Port, Sketch, Recommend, Measure, Clash };

  void syncPackCombo();
  void shareDockWidth();
  void refreshStatus();
  // Counts, selection and hidden line only: no kernel round trip.
  void updateStatusText();
  void fillRunsTable();
  void fillChecksTable(const QString& run_id);
  void showCmdFail(const obrussa::CmdOut& o, const QString& title);
  void setTool(Tool t);
  void hint(const QString& s);
  std::string ensureSpec(obrussa::SystemKind sys = obrussa::SystemKind::lv_signal);
  // spec_id empty: pick the port's spec, or ensureSpec. interactive false: no dialogs.
  obrussa::CmdOut runRecommend(const std::string& a, const std::string& b,
                             const std::string& spec_id = {}, bool interactive = true);
  void presentVerifiedCandidates(const obrussa::CmdOut& o);
  obrussa::CmdOut runRecommendQueue(bool interactive);
  obrussa::CmdOut runRecommendQueue(bool interactive, const obrussa::Json& jobs);
  void initNlDock(QMenu* viewm);
  void nlSubmit();
  void nlRun();
  // The LLM window: only for a vocabulary gap the rule parser reports, and its reading always waits
  // on Execute. The reading passes through obrussa::llm_read_response, i.e. parse_nl again.
  void nlAskLlm(const QString& sentence, const obrussa::NlContext& ctx);
  void nlLlmAnswered(quint64 serial, const QByteArray& body, const QString& error_en);
  obrussa::CmdOut nlExecute(const obrussa::NlParse& parsed, bool interactive);
  QString nlPreview(const obrussa::NlParse& parsed) const;
  QString formatQueueResult(const obrussa::CmdOut& o) const;
  obrussa::CmdOut finishSketch();
  obrussa::CmdOut loadDocFile(const QString& path);
  void resetToolState();
  void setCorridor(bool prefer);
  void showClash(const obrussa::CmdOut& o);
  obrussa::CmdOut cmd(const std::string& name, const obrussa::Json& payload = {}, bool sync = true);

  KernelHost host_;
  obrussa::RulePack pack_;
  obrussa::Document doc_;
  Viewport* view_ = nullptr;
  ModelTree* tree_ = nullptr;
  QTableWidget* runs_tbl_ = nullptr;
  QTableWidget* checks_tbl_ = nullptr;
  QLabel* checks_sum_ = nullptr;  // the verdict in one line; the table is the evidence under it
  QString checks_run_id_;
  // The last VerifyReport and the document it read (host_.pulls()): picking the run the dock already
  // shows, or refreshing with nothing changed, reuses it instead of asking again (Round SD).
  QString checks_cached_id_;
  uint64_t checks_cached_pulls_ = 0;
  obrussa::CmdOut checks_cache_;
  QHash<QString, int> kernel_calls_;
  mutable QMutex calls_mu_;
  // The constructor sizes the docks against a pre-show default width, so they land on the lower
  // clamp whatever the real window is. Re-share once, when the first real width arrives.
  QDockWidget* tree_dock_ = nullptr;
  QDockWidget* side_dock_ = nullptr;
  bool docks_shared_ = false;
  QLabel* hint_ = nullptr;    // what to do next; refreshStatus never overwrites it
  QString hint_full_;         // hint_ shows this elided to the width the status bar spares it
  QLabel* status_ = nullptr;  // document counts and selection (hudText)
  QLabel* fps_lab_ = nullptr;
  bool status_pending_ = false;
  QComboBox* filter_ = nullptr;
  QComboBox* sys_combo_ = nullptr;
  QComboBox* pack_combo_ = nullptr;
  QLineEdit* mm_x_ = nullptr;
  QLineEdit* mm_y_ = nullptr;
  QLineEdit* mm_z_ = nullptr;
  QAction* act_sel_ = nullptr;
  QAction* act_place_ = nullptr;
  QAction* act_move_ = nullptr;
  QAction* act_port_ = nullptr;
  QAction* act_sketch_ = nullptr;
  QAction* act_rec_ = nullptr;
  QAction* act_meas_ = nullptr;
  QAction* act_clash_ = nullptr;
  Tool tool_ = Tool::Select;
  obrussa::Vec3 box_size_{80, 80, 80};
  double cyl_r_ = 20;
  double cyl_h_ = 80;
  bool place_cyl_ = false;
  std::string move_id_;
  std::string meas_a_;
  bool meas_have_ = false;
  obrussa::Vec3 meas_p_{};
  std::string clash_a_;
  bool port_have_p_ = false;
  obrussa::Vec3 port_p_{};
  QString port_inst_;
  std::string sketch_a_, sketch_b_;
  std::vector<obrussa::Vec3> sketch_pts_;
  std::string rec_a_;
  QPlainTextEdit* nl_log_ = nullptr;
  QLabel* nl_preview_ = nullptr;
  QLineEdit* nl_input_ = nullptr;
  QPushButton* nl_run_btn_ = nullptr;
  obrussa::NlParse nl_last_{};
  obrussa::NlParse nl_pending_{};
  obrussa::CmdOut nl_out_{};
  bool nl_armed_ = false;
  bool nl_ran_ = false;
  LlmClient* llm_ = nullptr;
  quint64 nl_llm_serial_ = 0;  // the ask whose answer is still wanted; 0 = none
  bool nl_from_llm_ = false;
  obrussa::NlContext nl_llm_ctx_{};
};
