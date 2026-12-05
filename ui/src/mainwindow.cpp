#include "mainwindow.h"
#include "viewport.h"
#include "obrussa/occ_bridge.h"
#include "entity_label.h"
#include "icons.h"
#include "model_tree.h"
#include <QAbstractItemView>
#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QColor>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDockWidget>
#include <QEventLoop>
#include <QElapsedTimer>
#include <QDir>
#include <QFileInfo>
#include <QMap>
#include <QFileDialog>
#include <QGuiApplication>
#include <QHeaderView>
#include <QInputDialog>
#include <QKeySequence>
#include <QLabel>
#include <QListWidget>
#include <QDoubleValidator>
#include <QLineEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QProgressDialog>
#include <QScreen>
#include <QShortcut>
#include <QSignalBlocker>
#include <QSlider>
#include <QStatusBar>
#include <QStringList>
#include <QTableWidget>
#include <QTimer>
#include <QToolBar>
#include <QVBoxLayout>
#include <algorithm>
#include <atomic>
#include <map>
#include <thread>
#include <unordered_set>

namespace {
constexpr int kRunIdRole = Qt::UserRole + 1;
const char* kRouteBanner = "Press Recommend all on the toolbar to draw the pipes and cables";
}  // namespace

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
  setWindowTitle(QString::fromUtf8("obrussa — CAD routing"));
  if (auto* scr = QGuiApplication::primaryScreen()) {
    const QRect g = scr->availableGeometry();
    resize(qMin(1280, g.width() - 40), qMin(800, g.height() - 80));
    move(g.x() + 20, g.y() + 40);
  } else {
    resize(1280, 800);
  }
  std::string err;
  if (!host_.start(&pack_, &doc_, &err)) {
    QMessageBox::critical(this, QString::fromUtf8("Kernel"),
                          QString::fromUtf8("Could not connect to the kernel process.\n%1")
                              .arg(QString::fromStdString(err)));
  }
  view_ = new Viewport(&doc_, this);
  setCentralWidget(view_);

  auto* tree_dock = new QDockWidget(QString::fromUtf8("Model"), this);
  tree_dock->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
  tree_ = new ModelTree(tree_dock);
  tree_->setToolTip(QString::fromUtf8("Click: select · double-click: zoom · uncheck: hide"));
  tree_dock->setWidget(tree_);
  addDockWidget(Qt::LeftDockWidgetArea, tree_dock);
  connect(tree_, &ModelTree::picked, this, [this](const QString& id) {
    if (view_) view_->setSelectedId(id);
  });
  connect(tree_, &ModelTree::focusRequested, this, [this](const QString& id) {
    if (!view_) return;
    view_->setSelectedId(id);
    view_->frameSelected();
  });
  connect(tree_, &ModelTree::visibilityChanged, this, [this](const QString& id, bool visible) {
    if (!view_) return;
    view_->setHidden(id, !visible);
    // A group box toggles every child in one go: one status line for all of them.
    if (status_pending_) return;
    status_pending_ = true;
    QTimer::singleShot(0, this, [this] {
      status_pending_ = false;
      updateStatusText();
    });
  });

  auto* runs_dock = new QDockWidget(QString::fromUtf8("Runs"), this);
  runs_dock->setAllowedAreas(Qt::RightDockWidgetArea);
  runs_tbl_ = new QTableWidget(0, 6, runs_dock);
  runs_tbl_->setHorizontalHeaderLabels({QString::fromUtf8("Name"), QString::fromUtf8("System"),
                                         QString::fromUtf8("Status"), QString::fromUtf8("Length (mm)"),
                                         QString::fromUtf8("Bends"), QString::fromUtf8("Score")});
  runs_tbl_->setSelectionBehavior(QAbstractItemView::SelectRows);
  runs_tbl_->setSelectionMode(QAbstractItemView::SingleSelection);
  runs_tbl_->setEditTriggers(QAbstractItemView::NoEditTriggers);
  runs_tbl_->verticalHeader()->hide();
  runs_tbl_->horizontalHeader()->setStretchLastSection(false);
  runs_tbl_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
  runs_tbl_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
  // Bends and score live in the name's tooltip; the panel is too narrow to spend on them.
  runs_tbl_->setColumnHidden(4, true);
  runs_tbl_->setColumnHidden(5, true);
  runs_dock->setWidget(runs_tbl_);
  addDockWidget(Qt::RightDockWidgetArea, runs_dock);

  auto* checks_dock = new QDockWidget(QString::fromUtf8("Checks"), this);
  checks_dock->setAllowedAreas(Qt::RightDockWidgetArea);
  auto* checks_box = new QWidget(checks_dock);
  auto* checks_lay = new QVBoxLayout(checks_box);
  checks_lay->setContentsMargins(6, 4, 6, 4);
  checks_lay->setSpacing(4);
  // The verdict is the product. Read it without counting rows.
  checks_sum_ = new QLabel(checks_box);
  checks_sum_->setWordWrap(true);
  checks_lay->addWidget(checks_sum_);
  // Measured and limit share one column: the panel is narrow and the pair only reads together.
  checks_tbl_ = new QTableWidget(0, 4, checks_box);
  checks_tbl_->setHorizontalHeaderLabels({QString::fromUtf8("Code"), QString::fromUtf8("Verdict"),
                                           QString::fromUtf8("Measured · limit"),
                                           QString::fromUtf8("Target")});
  checks_tbl_->setEditTriggers(QAbstractItemView::NoEditTriggers);
  // The target column is the one that gets squeezed; let it elide instead of wrapping into a
  // row ten lines tall. The code cell's own newline still breaks.
  checks_tbl_->setWordWrap(false);
  checks_tbl_->verticalHeader()->hide();
  checks_tbl_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
  checks_tbl_->horizontalHeader()->setStretchLastSection(true);
  checks_lay->addWidget(checks_tbl_, 1);
  checks_dock->setWidget(checks_box);
  addDockWidget(Qt::RightDockWidgetArea, checks_dock);
  splitDockWidget(runs_dock, checks_dock, Qt::Vertical);
  tree_dock_ = tree_dock;
  side_dock_ = runs_dock;
  shareDockWidth();

  connect(runs_tbl_, &QTableWidget::itemSelectionChanged, this, [this] {
    if (!runs_tbl_) return;
    const auto rows = runs_tbl_->selectionModel()->selectedRows();
    if (rows.isEmpty()) return;
    const QTableWidgetItem* id_item = runs_tbl_->item(rows.front().row(), 0);
    if (!id_item) return;
    const QString rid = id_item->data(kRunIdRole).toString();
    if (view_) view_->setSelectedId(rid);
    fillChecksTable(rid);
  });

  auto* file = menuBar()->addMenu(QString::fromUtf8("File"));
  file->addAction(QString::fromUtf8("New document"), this, &MainWindow::newDoc);
  file->addAction(QString::fromUtf8("Open…"), this, &MainWindow::openDoc);
  file->addAction(QString::fromUtf8("Save…"), this, &MainWindow::saveDoc);
  file->addAction(QString::fromUtf8("Import STEP…"), this, &MainWindow::importStep);
  auto* demo = file->addMenu(QString::fromUtf8("Demo"));
  QMenu* m_ship = nullptr;
  QMenu* m_car = nullptr;
  QMenu* m_bld = nullptr;
  for (int i = 0; i < obrussa::demo_scene_count(); ++i) {
    const auto& sc = obrussa::demo_scene_at(i);
    QMenu* parent = demo;
    const QByteArray g = QByteArray(sc.group);
    if (g == QByteArray("Ship")) {
      if (!m_ship) m_ship = demo->addMenu(QString::fromUtf8("Ship"));
      parent = m_ship;
    } else if (g == QByteArray("Vehicle")) {
      if (!m_car) m_car = demo->addMenu(QString::fromUtf8("Vehicle"));
      parent = m_car;
    } else if (g == QByteArray("Building")) {
      if (!m_bld) m_bld = demo->addMenu(QString::fromUtf8("Building"));
      parent = m_bld;
    }
    auto* a = parent->addAction(QString::fromUtf8(sc.title), this, &MainWindow::loadDemoKind);
    a->setData(QString::fromUtf8(sc.kind));
  }

  auto* cmd = menuBar()->addMenu(QString::fromUtf8("Commands"));
  auto* grp = new QActionGroup(this);
  grp->setExclusive(true);
  // Menu and toolbar share one action: a short word under the icon, the whole story in the tooltip.
  auto dress = [](QAction* a, const char* icon, const char* short_text, const char* tip_text) {
    a->setIcon(tool_icon(icon));
    a->setIconText(QString::fromUtf8(short_text));
    a->setToolTip(QString::fromUtf8(tip_text));
    a->setStatusTip(QString::fromUtf8(tip_text));
    return a;
  };
  auto mk = [&](const QString& title, void (MainWindow::*slot)()) {
    auto* a = cmd->addAction(title, this, slot);
    a->setCheckable(true);
    a->setActionGroup(grp);
    return a;
  };
  act_sel_ = dress(mk(QString::fromUtf8("Select"), &MainWindow::toolSelect), "select", "Select",
                   "Select: click a part, port or run to pick it. Left drag rotates, middle drag pans, the wheel zooms");
  act_place_ = dress(mk(QString::fromUtf8("Place instance"), &MainWindow::toolPlace), "place", "Place",
                     "Place instance: puts a box or a cylinder where you click. With a part selected, places a copy of it");
  act_move_ = dress(mk(QString::fromUtf8("Move"), &MainWindow::toolMove), "move", "Move",
                    "Move: pick a part, then click its new position. Runs that passed through it become stale");
  act_port_ = dress(mk(QString::fromUtf8("Define port"), &MainWindow::toolPort), "port", "Port",
                    "Define port: click the position, then click the axis direction. Pick the system in the second row");
  act_sketch_ = dress(mk(QString::fromUtf8("Sketch path"), &MainWindow::toolSketch), "sketch", "Sketch",
                      "Sketch path: click port A → port B → way points, and right-click to finish");
  act_rec_ = dress(mk(QString::fromUtf8("Recommend route"), &MainWindow::toolRecommend), "recommend", "Recommend",
                   "Recommend route: click two ports to see route candidates that passed verification");
  auto* act_queue = dress(cmd->addAction(QString::fromUtf8("Recommend all"), this, &MainWindow::toolRecommendQueue),
                          "queue", "Recommend all",
                          "Recommend all: routes every open port pair of one system, in the order HV → fuel → waste water → water → LV");
  act_meas_ = dress(mk(QString::fromUtf8("Measure distance"), &MainWindow::toolMeasure), "measure", "Measure",
                    "Measure distance: the shortest distance between two targets (mm). The document does not change");
  act_clash_ = dress(mk(QString::fromUtf8("Clash query"), &MainWindow::toolClash), "clash", "Clash",
                     "Clash query: shows whether two targets come within the clearance limit. The document does not change");
  cmd->addSeparator();
  auto* act_del = dress(cmd->addAction(QString::fromUtf8("Delete"), this, &MainWindow::deleteSelected),
                        "delete", "Delete", "Delete (Delete): removes the selected part, port or run");
  auto* act_commit = dress(cmd->addAction(QString::fromUtf8("Commit run"), this, &MainWindow::commitSelected),
                           "commit", "Commit", "Commit run: verifies a draft run and makes it verified. If a check fails, it is not committed");
  auto* act_reverify = dress(cmd->addAction(QString::fromUtf8("Reverify"), this, &MainWindow::reverifySelected),
                             "reverify", "Reverify", "Reverify: checks a committed run (stale, verified or failed) again against the present shapes");
  cmd->addAction(QString::fromUtf8("Preferred corridor"), this, &MainWindow::corridorPrefer);
  cmd->addAction(QString::fromUtf8("Forbidden zone"), this, &MainWindow::corridorForbid);
  cmd->addAction(QString::fromUtf8("Clash: selection vs the rest…"), this, &MainWindow::clashVsRest);
  cmd->addAction(QString::fromUtf8("Box size…"), this, &MainWindow::boxSize);
  cmd->addAction(QString::fromUtf8("Cylinder size…"), this, &MainWindow::cylSize);
  cmd->addSeparator();
  auto* act_undo = dress(cmd->addAction(QString::fromUtf8("Undo"), this, &MainWindow::undo), "undo",
                         "Undo", "Undo (Ctrl+Z)");
  auto* act_redo = dress(cmd->addAction(QString::fromUtf8("Redo"), this, &MainWindow::redo), "redo",
                         "Redo", "Redo (Ctrl+Y)");

  auto* viewm = menuBar()->addMenu(QString::fromUtf8("View"));
  auto* act_frame = dress(viewm->addAction(QString::fromUtf8("Fit all"), QKeySequence(Qt::Key_F), this,
                                           [this] {
                                             if (view_) view_->frameAll();
                                           }),
                          "frame", "Fit all", "Fit all (F): fits everything visible into the view");
  viewm->addAction(QString::fromUtf8("Zoom to selection"), QKeySequence(Qt::SHIFT | Qt::Key_F), this, [this] {
    if (view_) view_->frameSelected();
  });
  auto* act_walls = viewm->addAction(QString::fromUtf8("See-through walls"));
  act_walls->setCheckable(true);
  act_walls->setChecked(view_->seeThroughWalls());
  act_walls->setToolTip(QString::fromUtf8("Draws large thin plates such as walls, bulkheads and shell plating half transparent to show the inside"));
  connect(act_walls, &QAction::toggled, this, [this](bool on) {
    if (view_) view_->setSeeThroughWalls(on);
  });
  viewm->addSeparator();
  viewm->addAction(QString::fromUtf8("Hide"), QKeySequence(Qt::Key_H), this,
                   &MainWindow::hideSelected);
  viewm->addAction(QString::fromUtf8("Isolate"), QKeySequence(Qt::Key_I), this,
                   &MainWindow::isolateSelected);
  viewm->addAction(QString::fromUtf8("Show all"), QKeySequence(Qt::SHIFT | Qt::Key_H), this,
                   &MainWindow::showAll);
  viewm->addSeparator();
  viewm->addAction(QString::fromUtf8("Apply coordinates"), this, &MainWindow::applyMm);
  viewm->addSeparator();
  viewm->addAction(tree_dock->toggleViewAction());
  viewm->addAction(runs_dock->toggleViewAction());
  viewm->addAction(checks_dock->toggleViewAction());
  initNlDock(viewm);

  auto* tb = addToolBar(QString::fromUtf8("Commands"));
  tb->setObjectName(QStringLiteral("tb_commands"));
  tb->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
  tb->setIconSize(QSize(22, 22));
  tb->addActions({act_sel_, act_place_, act_move_, act_port_, act_sketch_});
  tb->addSeparator();
  tb->addActions({act_rec_, act_queue});
  tb->addSeparator();
  tb->addActions({act_meas_, act_clash_});
  tb->addSeparator();
  tb->addActions({act_del, act_commit, act_reverify});
  tb->addSeparator();
  tb->addActions({act_undo, act_redo});
  tb->addSeparator();
  tb->addAction(act_frame);
  addToolBarBreak();
  tb = addToolBar(QString::fromUtf8("View and settings"));
  tb->setObjectName(QStringLiteral("tb_settings"));
  auto* clip = new QCheckBox(QString::fromUtf8("Section"), this);
  clip->setToolTip(QString::fromUtf8("When on, cuts away everything below the slider height (Z) to show the inside"));
  auto* zsl = new QSlider(Qt::Horizontal, this);
  zsl->setRange(-2000, 2000);
  zsl->setValue(0);
  zsl->setMaximumWidth(140);
  zsl->setEnabled(false);
  zsl->setToolTip(QString::fromUtf8("Section Z (mm)"));
  connect(clip, &QCheckBox::toggled, this, [this, zsl](bool on) {
    zsl->setEnabled(on);
    if (view_) view_->setSection(on, zsl->value());
  });
  connect(zsl, &QSlider::valueChanged, this, [this, clip](int z) {
    if (view_) view_->setSection(clip->isChecked(), z);
  });
  tb->addWidget(clip);
  tb->addWidget(zsl);
  auto* del_sc = new QShortcut(QKeySequence::Delete, this);
  connect(del_sc, &QShortcut::activated, this, &MainWindow::deleteSelected);
  auto* undo_sc = new QShortcut(QKeySequence::Undo, this);
  connect(undo_sc, &QShortcut::activated, this, &MainWindow::undo);
  auto* redo_sc = new QShortcut(QKeySequence::Redo, this);
  connect(redo_sc, &QShortcut::activated, this, &MainWindow::redo);
  tb->addSeparator();
  filter_ = new QComboBox(this);
  filter_->setToolTip(QString::fromUtf8("What a click can pick"));
  filter_->addItem(QString::fromUtf8("Pick: all"));
  filter_->addItem(QString::fromUtf8("Pick: bodies"));
  filter_->addItem(QString::fromUtf8("Pick: ports"));
  filter_->addItem(QString::fromUtf8("Pick: segments"));
  tb->addWidget(filter_);
  connect(filter_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
          &MainWindow::onFilter);
  sys_combo_ = new QComboBox(this);
  auto add_sys = [this](const char* id, const QString& ko) {
    sys_combo_->addItem(ko, QString::fromUtf8(id));
  };
  add_sys("lv_power", QString::fromUtf8("LV power"));
  add_sys("lv_signal", QString::fromUtf8("LV signal"));
  add_sys("hv", QString::fromUtf8("HV"));
  add_sys("water_potable", QString::fromUtf8("Water"));
  add_sys("water_waste", QString::fromUtf8("Waste water"));
  add_sys("fuel", QString::fromUtf8("Fuel"));
  add_sys("air", QString::fromUtf8("Air"));
  add_sys("other", QString::fromUtf8("Other"));
  sys_combo_->setCurrentIndex(1);  // lv_signal
  sys_combo_->setToolTip(QString::fromUtf8("The system of a port made with the Define port tool"));
  for (int i = 0; i < sys_combo_->count(); ++i) {
    obrussa::SystemKind k;
    if (!obrussa::parse_system(sys_combo_->itemData(i).toString().toStdString(), &k)) continue;
    const auto c = obrussa::system_rgb(k);
    QPixmap pm(12, 12);
    pm.fill(QColor::fromRgbF(c[0], c[1], c[2]));
    sys_combo_->setItemIcon(i, QIcon(pm));
  }
  tb->addSeparator();
  tb->addWidget(new QLabel(QString::fromUtf8(" New port system "), this));
  tb->addWidget(sys_combo_);
  auto* pack_lab = new QLabel(QString::fromUtf8(" Rule pack "), this);
  tb->addWidget(pack_lab);
  pack_combo_ = new QComboBox(this);
  pack_combo_->addItem(QStringLiteral("automotive.v1"), QStringLiteral("automotive.v1"));
  pack_combo_->addItem(QStringLiteral("marine.v1"), QStringLiteral("marine.v1"));
  pack_combo_->addItem(QStringLiteral("marine.dnv.v1"), QStringLiteral("marine.dnv.v1"));
  pack_combo_->setCurrentIndex(0);
  pack_combo_->setToolTip(QString::fromUtf8("The set of check limits such as clearance, bend radius and support spacing (vehicle / ship / ship, derived from DNV and IEC)"));
  connect(pack_combo_, QOverload<int>::of(&QComboBox::activated), this, &MainWindow::onPackChosen);
  tb->addWidget(pack_combo_);
  tb->addSeparator();
  auto* walls_box = new QCheckBox(QString::fromUtf8("See-through walls"), this);
  walls_box->setChecked(act_walls->isChecked());
  walls_box->setToolTip(act_walls->toolTip());
  connect(walls_box, &QCheckBox::toggled, act_walls, &QAction::setChecked);
  connect(act_walls, &QAction::toggled, walls_box, &QCheckBox::setChecked);
  tb->addWidget(walls_box);
  connect(view_, &Viewport::selectionChanged, this, &MainWindow::onSelection);
  connect(view_, &Viewport::worldClicked, this, &MainWindow::onWorldClick);

  hint_ = new QLabel(this);
  hint_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);  // a long hint clips, never widens
  hint_->setMinimumWidth(220);
  statusBar()->addWidget(hint_, 1);
  status_ = new QLabel(this);
  status_->setContentsMargins(8, 0, 4, 0);
  statusBar()->addWidget(status_);
  fps_lab_ = new QLabel(this);
  statusBar()->addPermanentWidget(fps_lab_);
  auto* mm_lab = new QLabel(QString::fromUtf8("mm"), this);
  statusBar()->addPermanentWidget(mm_lab);
  auto mk_mm = [this](const QString& ph) {
    auto* e = new QLineEdit(this);
    e->setPlaceholderText(ph);
    e->setMaximumWidth(72);
    e->setValidator(new QDoubleValidator(-1e7, 1e7, 3, e));
    connect(e, &QLineEdit::returnPressed, this, &MainWindow::applyMm);
    statusBar()->addPermanentWidget(e);
    return e;
  };
  mm_x_ = mk_mm(QStringLiteral("X"));
  mm_y_ = mk_mm(QStringLiteral("Y"));
  mm_z_ = mk_mm(QStringLiteral("Z"));
  auto* mm_go = new QPushButton(QString::fromUtf8("Apply"), this);
  connect(mm_go, &QPushButton::clicked, this, &MainWindow::applyMm);
  statusBar()->addPermanentWidget(mm_go);
  connect(view_, &Viewport::glReady, this, &MainWindow::refreshStatus);
  refreshStatus();
}

MainWindow::~MainWindow() { host_.stop(); }

void MainWindow::hint(const QString& s) {
  if (!hint_) return;
  hint_full_ = s;
  hint_->setToolTip(s);
  // The status bar clips whatever does not fit, which reads as a bug mid-word. Say it is cut.
  hint_->setText(hint_->fontMetrics().elidedText(s, Qt::ElideRight, std::max(40, hint_->width())));
}

// Side panels take a share of the window, so a small screen still leaves the view most of it.
void MainWindow::shareDockWidth() {
  if (!tree_dock_ || !side_dock_) return;
  resizeDocks({tree_dock_, side_dock_},
              {std::clamp(width() / 5, 180, 300), std::clamp(width() / 4, 260, 440)},
              Qt::Horizontal);
}

// The constructor runs before any resize, so the share it computes is against the default width.
// Redo it here, where the window finally knows how wide it is; after that the split is the
// user's to drag.
void MainWindow::showEvent(QShowEvent* e) {
  QMainWindow::showEvent(e);
  if (docks_shared_) return;
  docks_shared_ = true;
  shareDockWidth();
}

void MainWindow::resizeEvent(QResizeEvent* e) {
  QMainWindow::resizeEvent(e);
  if (hint_ && !hint_full_.isEmpty())
    hint_->setText(
        hint_->fontMetrics().elidedText(hint_full_, Qt::ElideRight, std::max(40, hint_->width())));
}

void MainWindow::resetToolState() {
  port_have_p_ = false;
  port_inst_.clear();
  sketch_a_.clear();
  sketch_b_.clear();
  sketch_pts_.clear();
  rec_a_.clear();
  move_id_.clear();
  meas_a_.clear();
  meas_have_ = false;
  clash_a_.clear();
  if (view_) view_->setPreview({});
}

void MainWindow::setTool(Tool t) {
  tool_ = t;
  resetToolState();
  // A new tool starts with empty X Y Z: the last tool's numbers, applied by habit, put a part or a
  // port where nobody typed it (Round SD).
  for (QLineEdit* e : {mm_x_, mm_y_, mm_z_})
    if (e) e->clear();
  if (act_sel_) act_sel_->setChecked(t == Tool::Select);
  if (act_place_) act_place_->setChecked(t == Tool::Place);
  if (act_move_) act_move_->setChecked(t == Tool::Move);
  if (act_port_) act_port_->setChecked(t == Tool::Port);
  if (act_sketch_) act_sketch_->setChecked(t == Tool::Sketch);
  if (act_rec_) act_rec_->setChecked(t == Tool::Recommend);
  if (act_meas_) act_meas_->setChecked(t == Tool::Measure);
  if (act_clash_) act_clash_->setChecked(t == Tool::Clash);
  switch (t) {
    case Tool::Place:
      hint(place_cyl_ ? QString::fromUtf8("Click to place a cylinder (snaps to end points, axes, faces and the grid). With a body selected, places a copy.")
                      : QString::fromUtf8("Click to place an instance (snaps to end points, axes, faces and the grid). With a body selected, places a copy."));
      break;
    case Tool::Move:
      if (view_) {
        const std::string sel = view_->selectedId().toStdString();
        if (doc_.instances.count(sel)) {
          move_id_ = sel;
          hint(QString::fromUtf8("Click the new position (snaps to end points, axes, faces and the grid)."));
          break;
        }
      }
      hint(QString::fromUtf8("Click the instance to move, then click its new position."));
      break;
    case Tool::Port:
      hint(QString::fromUtf8("Click: port position → click again: axis. With a body selected, the port is attached to that instance."));
      break;
    case Tool::Sketch:
      hint(QString::fromUtf8("Click port A → port B → way points. Right-click to finish."));
      break;
    case Tool::Recommend:
      hint(QString::fromUtf8("Click port A and port B to get a recommendation (limit 8 s)."));
      break;
    case Tool::Measure:
      hint(QString::fromUtf8("Click two targets to show the distance (mm). The document does not change."));
      break;
    case Tool::Clash:
      hint(QString::fromUtf8("Click two targets to query a clash. The document does not change."));
      break;
    default:
      hint(QString::fromUtf8("Click: select · left drag: rotate · middle drag: pan · wheel: zoom · F: fit all"));
      refreshStatus();
      break;
  }
}

void MainWindow::toolSelect() { setTool(Tool::Select); }
void MainWindow::toolPlace() { setTool(Tool::Place); }
void MainWindow::toolMove() { setTool(Tool::Move); }
void MainWindow::toolPort() { setTool(Tool::Port); }
void MainWindow::toolSketch() { setTool(Tool::Sketch); }
void MainWindow::toolRecommend() { setTool(Tool::Recommend); }
void MainWindow::toolRecommendQueue() { runRecommendQueue(true); }
void MainWindow::toolMeasure() { setTool(Tool::Measure); }
void MainWindow::toolClash() { setTool(Tool::Clash); }

void MainWindow::boxSize() {
  bool ok = false;
  QString s = QInputDialog::getText(this, QString::fromUtf8("Box size"),
                                    QString::fromUtf8("X Y Z (mm)"), QLineEdit::Normal,
                                    QStringLiteral("%1 %2 %3")
                                        .arg(box_size_.x)
                                        .arg(box_size_.y)
                                        .arg(box_size_.z),
                                    &ok);
  if (!ok) return;
  auto parts = s.split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
  if (parts.size() >= 3) {
    box_size_ = {parts[0].toDouble(), parts[1].toDouble(), parts[2].toDouble()};
    if (box_size_.x <= 0 || box_size_.y <= 0 || box_size_.z <= 0) box_size_ = {80, 80, 80};
  }
  place_cyl_ = false;
}

void MainWindow::cylSize() {
  bool ok = false;
  QString s = QInputDialog::getText(this, QString::fromUtf8("Cylinder size"),
                                    QString::fromUtf8("Radius height (mm)"), QLineEdit::Normal,
                                    QStringLiteral("%1 %2").arg(cyl_r_).arg(cyl_h_), &ok);
  if (!ok) return;
  auto parts = s.split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
  if (parts.size() >= 2) {
    cyl_r_ = parts[0].toDouble();
    cyl_h_ = parts[1].toDouble();
    if (cyl_r_ <= 0 || cyl_h_ <= 0) {
      cyl_r_ = 20;
      cyl_h_ = 80;
    }
  }
  place_cyl_ = true;
}

void MainWindow::syncPackCombo() {
  if (!pack_combo_) return;
  const QString id = QString::fromStdString(pack_.id);
  if (id.isEmpty()) return;
  const QSignalBlocker block(pack_combo_);
  int i = pack_combo_->findData(id);
  if (i < 0) {  // a document names a pack the combo does not list: show it, not the previous one
    pack_combo_->addItem(id, id);
    i = pack_combo_->count() - 1;
  }
  pack_combo_->setCurrentIndex(i);
}

void MainWindow::refreshStatus() {
  updateStatusText();
  if (fps_lab_) {
    fps_lab_->setText(view_ && view_->fps() > 0
                          ? QString::fromUtf8("%1 fps").arg(view_->fps(), 0, 'f', 1)
                          : QString());
    if (view_ && !view_->glVendor().isEmpty())
      fps_lab_->setToolTip(QString::fromUtf8("GL %1 · %2").arg(view_->glVendor(), view_->glInfo()));
  }
  if (tree_) {
    tree_->sync(doc_, [this](const QString& id) { return view_ && view_->isHidden(id); });
    if (view_) tree_->selectId(view_->selectedId());
  }
  if (view_) {
    if (!doc_.runs.empty() || doc_.ports.empty()) view_->setBanner({});
    view_->update();
  }
  fillRunsTable();
  fillChecksTable(checks_run_id_);
}

void MainWindow::updateStatusText() {
  if (!status_) return;
  QString t = QString::fromUtf8("Parts %1 · ports %2 · runs %3")
                  .arg(doc_.instances.size())
                  .arg(doc_.ports.size())
                  .arg(doc_.runs.size());
  int n_draft = 0, n_stale = 0, n_ver = 0, n_fail = 0;
  for (auto& kv : doc_.runs) {
    switch (kv.second.status) {
      case obrussa::RunStatus::draft: ++n_draft; break;
      case obrussa::RunStatus::stale: ++n_stale; break;
      case obrussa::RunStatus::verified: ++n_ver; break;
      case obrussa::RunStatus::failed: ++n_fail; break;
    }
  }
  t += QString::fromUtf8(" (draft %1 · stale %2 · verified %3 · failed %4)")
           .arg(n_draft)
           .arg(n_stale)
           .arg(n_ver)
           .arg(n_fail);
  QString tip = QString::fromUtf8("Rule pack %1 · journal %2")
                    .arg(QString::fromStdString(pack_.id))
                    .arg(doc_.journal_seq);
  if (view_ && !view_->selectedId().isEmpty()) {
    const std::string sid = view_->selectedId().toStdString();
    QString name = entity_name(doc_, sid);
    if (name.size() > 24) name = name.left(23) + QString::fromUtf8("…");  // whole name in the tooltip
    t += QString::fromUtf8(" · selected %1").arg(name);
    tip += QStringLiteral("\n") + entity_detail(doc_, sid) + QStringLiteral("\n") + view_->selectedId();
    const obrussa::Run* run = nullptr;
    auto rit = doc_.runs.find(sid);
    if (rit != doc_.runs.end())
      run = &rit->second;
    else {
      auto sit = doc_.segments.find(sid);
      if (sit != doc_.segments.end()) {
        auto rr = doc_.runs.find(sit->second.run_id);
        if (rr != doc_.runs.end()) run = &rr->second;
      }
    }
    if (run) t += QString::fromUtf8(" · status %1").arg(status_label(run->status));
  }
  if (view_ && view_->hiddenCount() > 0)
    t += QString::fromUtf8(" · hidden %1").arg(view_->hiddenCount());
  status_->setText(t);
  status_->setToolTip(tip);
}

void MainWindow::fillRunsTable() {
  if (!runs_tbl_) return;
  const QString keep = checks_run_id_;
  const QSignalBlocker block(runs_tbl_);
  runs_tbl_->setRowCount(0);
  if (!host_.ok()) return;
  auto o = cmd("ListRuns", {}, false);  // a read: no pull (Round SD)
  if (!o.ok || o.extra.at("runs").kind != obrussa::Json::ARR) return;
  int restore = -1;
  for (auto& e : o.extra.at("runs").a) {
    const int row = runs_tbl_->rowCount();
    runs_tbl_->insertRow(row);
    const std::string sid = e.at("id").as_str();
    const QString id = QString::fromStdString(sid);
    const QString st = QString::fromStdString(e.at("status").as_str());
    auto* name_item = new QTableWidgetItem(entity_name(doc_, sid));
    name_item->setData(kRunIdRole, id);
    name_item->setToolTip(id);
    runs_tbl_->setItem(row, 0, name_item);
    auto* sys_item = new QTableWidgetItem(sys_label(e.at("sys").as_str()));
    obrussa::SystemKind sk;
    if (obrussa::parse_system(e.at("sys").as_str(), &sk)) {
      const auto c = obrussa::system_rgb(sk);
      QPixmap pm(10, 10);
      pm.fill(QColor::fromRgbF(c[0], c[1], c[2]));
      sys_item->setIcon(QIcon(pm));
    }
    runs_tbl_->setItem(row, 1, sys_item);
    auto* st_item = new QTableWidgetItem(status_label(e.at("status").as_str()));
    QColor bg(180, 180, 180);
    if (st == QLatin1String("verified"))
      bg = QColor(140, 210, 140);
    else if (st == QLatin1String("stale"))
      bg = QColor(230, 210, 90);
    else if (st == QLatin1String("failed"))
      bg = QColor(230, 110, 110);
    st_item->setBackground(bg);
    st_item->setForeground(QColor(20, 20, 20));
    runs_tbl_->setItem(row, 2, st_item);
    runs_tbl_->setItem(row, 3, new QTableWidgetItem(QString::number(e.at("length_mm").as_num(), 'f', 1)));
    runs_tbl_->setItem(row, 4, new QTableWidgetItem(QString::number(e.at("bends").as_num(), 'f', 0)));
    runs_tbl_->setItem(row, 5, new QTableWidgetItem(QString::number(e.at("score").as_num(), 'f', 1)));
    name_item->setToolTip(QString::fromUtf8("%1\nLength %2 mm · bends %3 · score %4\n%5")
                              .arg(name_item->text())
                              .arg(e.at("length_mm").as_num(), 0, 'f', 1)
                              .arg(e.at("bends").as_num(), 0, 'f', 0)
                              .arg(e.at("score").as_num(), 0, 'f', 1)
                              .arg(id));
    if (id == keep) restore = row;
  }
  if (restore < 0 && runs_tbl_->rowCount() > 0) restore = 0;
  if (restore >= 0) {
    if (auto* id_item = runs_tbl_->item(restore, 0)) checks_run_id_ = id_item->data(kRunIdRole).toString();
    runs_tbl_->selectRow(restore);
  }
}

void MainWindow::fillChecksTable(const QString& run_id) {
  checks_run_id_ = run_id;
  if (!checks_tbl_) return;
  checks_tbl_->setRowCount(0);
  if (checks_sum_) checks_sum_->clear();
  if (run_id.isEmpty() || !host_.ok()) return;
  // A read, so no pull; and the same run on the same document (no pull since) is the same report.
  // Picking a run used to send it twice, and an 85-run document took 29-40 s a pick (Round SD).
  if (run_id != checks_cached_id_ || host_.pulls() != checks_cached_pulls_) {
    obrussa::Json j = obrussa::Json::obj();
    j.o["run_id"] = obrussa::Json::str(run_id.toStdString());
    checks_cache_ = cmd("VerifyReport", j, false);
    checks_cached_id_ = run_id;
    checks_cached_pulls_ = host_.pulls();
  }
  const obrussa::CmdOut& o = checks_cache_;
  if (!o.ok || o.extra.at("checks").kind != obrussa::Json::ARR) return;

  // One check per segment × solid, so a clean run is 140 rows that all say the same thing.
  // Failures stay one row each — each names a different place to fix. Passes collapse to one
  // row per predicate carrying the tightest margin, the only passing number worth reading.
  struct Group {
    const obrussa::Json* hi = nullptr;  // largest meas
    const obrussa::Json* lo = nullptr;  // smallest meas
    int n = 0, above = 0, below = 0;
  };
  std::vector<const obrussa::Json*> fails;
  std::vector<std::string> order;
  std::map<std::string, Group> passes;
  for (const auto& c : o.extra.at("checks").a) {
    if (!c.at("pass").as_bool()) {
      fails.push_back(&c);
      continue;
    }
    const std::string code = c.at("id").as_str();
    auto it = passes.find(code);
    if (it == passes.end()) {
      order.push_back(code);
      it = passes.emplace(code, Group{}).first;
    }
    Group& g = it->second;
    ++g.n;
    const double m = c.at("meas").as_num(), l = c.at("limit").as_num();
    if (m > l) ++g.above;
    if (m < l) ++g.below;
    if (!g.hi || m > g.hi->at("meas").as_num()) g.hi = &c;
    if (!g.lo || m < g.lo->at("meas").as_num()) g.lo = &c;
  }

  // Ids in the verifier's detail read as the entity names the rest of the UI shows.
  auto named = [this](const std::string& raw) {
    const QString detail = QString::fromStdString(raw);
    static const QRegularExpression ulid(QStringLiteral("[0-9A-HJKMNP-TV-Z]{26}"));
    QString shown;
    qsizetype last = 0;
    for (auto m = ulid.globalMatch(detail); m.hasNext();) {
      const auto hit = m.next();
      shown += detail.mid(last, hit.capturedStart() - last) + entity_name(doc_, hit.captured().toStdString());
      last = hit.capturedEnd();
    }
    return shown + detail.mid(last);
  };
  auto add_row = [&](const std::string& code, const QString& verdict, const QColor& bg, double meas,
                     double limit, const std::string& detail, const QString& verdict_tip) {
    const int row = checks_tbl_->rowCount();
    checks_tbl_->insertRow(row);
    // Code over gloss on two lines: side by side they cost the width the numbers need.
    const QString gloss = code_label(code);
    auto* code_item =
        new QTableWidgetItem(gloss.isEmpty()
                                 ? QString::fromStdString(code)
                                 : QString::fromUtf8("%1\n%2").arg(QString::fromStdString(code), gloss));
    code_item->setToolTip(QString::fromUtf8("%1 %2").arg(QString::fromStdString(code), gloss));
    checks_tbl_->setItem(row, 0, code_item);
    auto* pitem = new QTableWidgetItem(verdict);
    pitem->setBackground(bg);
    pitem->setForeground(QColor(20, 20, 20));
    if (!verdict_tip.isEmpty()) pitem->setToolTip(verdict_tip);
    checks_tbl_->setItem(row, 1, pitem);
    checks_tbl_->setItem(row, 2,
                         new QTableWidgetItem(QString::fromUtf8("%1 %2 %3")
                                                   .arg(meas, 0, 'f', 1)
                                                   .arg(QString::fromUtf8(obrussa::fail_rel(meas, limit)))
                                                   .arg(limit, 0, 'f', 1)));
    auto* detail_item = new QTableWidgetItem(named(detail));
    detail_item->setToolTip(QString::fromStdString(detail));
    checks_tbl_->setItem(row, 3, detail_item);
  };

  // Failures on top: a run with 140 passing clash checks should not bury the one that failed.
  for (const obrussa::Json* c : fails)
    add_row(c->at("id").as_str(), QString::fromUtf8("failed"), QColor(230, 110, 110),
            c->at("meas").as_num(), c->at("limit").as_num(), c->at("detail").as_str(), {});
  int n_pass = 0;
  for (const std::string& code : order) {
    const Group& g = passes.at(code);
    n_pass += g.n;
    // Which side passes decides which sample is the tightest: a floor predicate is worst at its
    // smallest measurement, a ceiling predicate at its largest.
    const obrussa::Json* t = g.above > g.below ? g.lo : g.hi;
    add_row(code, g.n == 1 ? QString::fromUtf8("passed") : QString::fromUtf8("passed ×%1").arg(g.n),
            QColor(196, 230, 196), t->at("meas").as_num(), t->at("limit").as_num(),
            t->at("detail").as_str(),
            g.n == 1 ? QString() : QString::fromUtf8("The one closest to its limit, of %1").arg(g.n));
  }

  checks_tbl_->resizeRowsToContents();

  if (!checks_sum_) return;
  std::unordered_set<std::string> codes(order.begin(), order.end());
  QStringList bad;
  for (const obrussa::Json* c : fails) {
    codes.insert(c->at("id").as_str());
    const QString code = QString::fromStdString(c->at("id").as_str());
    if (!bad.contains(code)) bad << code;
  }
  // The run the verdict is about: the dock follows the last run picked, and said so nowhere (Round SD).
  checks_sum_->setText(
      entity_name(doc_, run_id.toStdString()).toHtmlEscaped() + QString::fromUtf8(" — ") +
      (fails.empty() ? QString::fromUtf8("<b style='color:#1d7a3a'>All passed</b> — %1 predicates · %2 checks")
                          .arg(static_cast<int>(codes.size()))
                          .arg(n_pass)
                    : QString::fromUtf8("<b style='color:#b32020'>%1 failed</b> — %2 · %3 passed")
                          .arg(static_cast<int>(fails.size()))
                          .arg(bad.join(QString::fromUtf8(", ")))
                          .arg(n_pass)));
}

void MainWindow::onPackChosen(int idx) {
  if (!pack_combo_) return;
  const QString id = pack_combo_->itemData(idx).toString();
  const QString path = KernelHost::packFile(id);
  obrussa::Json j = obrussa::Json::obj();
  j.o["path"] = obrussa::Json::str(path.toStdString());
  auto o = cmd("LoadPack", j);
  if (!o.ok) {
    showCmdFail(o, QString::fromUtf8("Rule pack"));
    return;
  }
  std::string perr;
  pack_ = obrussa::RulePack::load_file(path.toStdString(), &perr);
  const double c = pack_.clearance(obrussa::SystemKind::lv_power, obrussa::SystemKind::lv_signal);
  hint(QString::fromUtf8("Rule pack %1 · lv_power↔lv_signal %2 mm")
           .arg(QString::fromStdString(pack_.id))
           .arg(c));
  refreshStatus();
}

QString MainWindow::selectRulePack(const QString& id) {
  if (!pack_combo_) return {};
  const int i = pack_combo_->findData(id);
  if (i < 0) return {};
  pack_combo_->setCurrentIndex(i);
  onPackChosen(i);
  return QString::fromStdString(pack_.id);
}

QString MainWindow::hudFps() const { return fps_lab_ ? fps_lab_->text() : QString(); }

QString MainWindow::hudText() const { return status_ ? status_->text() : QString(); }

int MainWindow::systemPaletteCount() const { return sys_combo_ ? sys_combo_->count() : 0; }

QString MainWindow::proveHudRunStatus() {
  // Ids first: refreshStatus pulls the document, which frees the map a range-for would still walk.
  std::vector<std::string> ids;
  for (auto& kv : doc_.runs) ids.push_back(kv.first);
  for (const std::string& id : ids) {
    if (view_) view_->setSelectedId(QString::fromStdString(id));
    refreshStatus();
    auto it = doc_.runs.find(id);
    if (it == doc_.runs.end()) continue;
    const QString st = status_label(it->second.status);
    if (hudText().contains(QString::fromUtf8("status ") + st)) return st;
  }
  return {};
}

QString MainWindow::packId() const { return QString::fromStdString(pack_.id); }

double MainWindow::lvPowerSignalMm() const {
  return pack_.clearance(obrussa::SystemKind::lv_power, obrussa::SystemKind::lv_signal);
}

void MainWindow::onFilter(int idx) {
  if (!view_) return;
  view_->setFilter(static_cast<Viewport::Filter>(idx));
}

void MainWindow::onSelection(const QString& id) {
  if (tree_) tree_->selectId(id);
  // A run picked in the view or the tree shows its checks, as a click in the runs table does.
  if (runs_tbl_ && doc_.runs.count(id.toStdString()) && id != checks_run_id_) {
    for (int row = 0; row < runs_tbl_->rowCount(); ++row) {
      const auto* it = runs_tbl_->item(row, 0);
      if (!it || it->data(kRunIdRole).toString() != id) continue;
      const QSignalBlocker block(runs_tbl_);
      runs_tbl_->selectRow(row);
      break;
    }
    fillChecksTable(id);
  }
  if (tool_ == Tool::Select)
    refreshStatus();
  else
    updateStatusText();
}

// doc names the failing entities when given; ids stay in the text only when no name is known.
QString cmd_fail_text(const obrussa::CmdOut& o, const obrussa::Document* doc) {
  // One code line, one number line. The kernel's error for a verifier or fit failure is the same
  // format_fail text, so it is written once (Round SD: the box read the code and the numbers twice).
  QString msg = QString::fromUtf8("Code: %1").arg(QString::fromStdString(o.code));
  const QString gloss = code_label(o.code);
  if (!gloss.isEmpty()) msg += QString::fromUtf8(" (%1)").arg(gloss);
  std::string nums;
  if (o.extra.has("meas") && o.extra.has("limit")) {
    nums = obrussa::format_fail(o.code, o.extra.at("meas").as_num(), o.extra.at("limit").as_num());
    const size_t nl = nums.find('\n');
    msg += QString::fromUtf8("\n%1").arg(QString::fromStdString(nl == std::string::npos ? nums : nums.substr(nl + 1)));
  } else if (o.extra.has("meas")) {
    msg += QString::fromUtf8("\nMeasured %1 mm").arg(o.extra.at("meas").as_num(), 0, 'f', 1);
  }
  if (!o.error.empty() && o.error != nums) msg += QString::fromUtf8("\n%1").arg(QString::fromStdString(o.error));
  if (o.extra.at("fails").kind == obrussa::Json::ARR) {
    for (auto& f : o.extra.at("fails").a) {
      const std::string ent = f.at("entity").as_str();
      const std::string code = f.at("code").as_str();
      QString who = doc && !ent.empty() ? entity_name(*doc, ent) : QString::fromStdString(ent);
      QString what = QString::fromStdString(code);
      const QString gloss = code_label(code);
      if (!gloss.isEmpty()) what += QString::fromUtf8(" (%1)").arg(gloss);
      msg += QString::fromUtf8("\n%1 %2 %3").arg(who, what, QString::fromStdString(f.at("message").as_str()));
    }
  }
  return msg;
}

void MainWindow::showCmdFail(const obrussa::CmdOut& o, const QString& title) {
  QMessageBox::warning(this, title, cmd_fail_text(o, &doc_));
}

obrussa::CmdOut MainWindow::cmd(const std::string& name, const obrussa::Json& payload, bool sync) {
  {
    QMutexLocker lock(&calls_mu_);
    ++kernel_calls_[QString::fromStdString(name)];
  }
  return host_.call(name, payload, sync);
}

std::string MainWindow::ensureSpec(obrussa::SystemKind sys) {
  for (auto& kv : doc_.specs)
    if (kv.second.sys == sys) return kv.first;
  obrussa::Spec spec;
  spec.od_mm = 6;
  spec.r_min_mm = 33;
  spec.sys = sys;
  spec.solver = obrussa::is_pipe_system(sys) ? obrussa::SolverKind::pipe : obrussa::SolverKind::cable;
  obrussa::Json j = obrussa::Json::obj();
  j.o["od_mm"] = obrussa::Json::number(spec.od_mm);
  j.o["r_min_mm"] = obrussa::Json::number(spec.r_min_mm);
  j.o["sys"] = obrussa::Json::str(obrussa::system_name(sys));
  j.o["solver"] = obrussa::Json::str(obrussa::solver_name(spec.solver));
  return cmd("AddSpec", j).id;
}

obrussa::CmdOut MainWindow::runRecommend(const std::string& a, const std::string& b,
                                         const std::string& spec_id, bool interactive) {
  auto pa = doc_.ports.find(a);
  auto pb = doc_.ports.find(b);
  if (pa == doc_.ports.end() || pb == doc_.ports.end()) {
    if (interactive)
      QMessageBox::warning(this, QString::fromUtf8("Recommend failed"),
                           QString::fromUtf8("Two ports are needed."));
    obrussa::CmdOut miss;
    miss.ok = false;
    miss.code = "BAD_REF";
    miss.error = "ports";
    return miss;
  }
  const std::string sid =
      !spec_id.empty() ? spec_id
                       : (pa->second.spec_id.empty() ? ensureSpec(pa->second.sys) : pa->second.spec_id);

  QProgressDialog* dlg = nullptr;
  if (interactive) {
    dlg = new QProgressDialog(QString::fromUtf8("Recommending a route… (limit 8 s)"), QString::fromUtf8("Cancel"),
                              0, 0, this);
    dlg->setWindowTitle(QString::fromUtf8("RecommendRun"));
    dlg->setMinimumDuration(0);
    dlg->setWindowModality(Qt::ApplicationModal);
    QObject::connect(dlg, &QProgressDialog::canceled, [this] { host_.cancel(); });
    dlg->show();
    QApplication::processEvents();
  }
  // The viewport keeps painting while the kernel routes: the worker thread only calls the kernel
  // (cmd(..., false) does not pull), so doc_ is the main thread's until DumpDoc below. With its
  // updates held off the view went blank behind the progress dialog (Round SD).

  obrussa::CmdOut o;
  std::atomic<bool> done{false};
  std::thread th([&] {
    try {
      obrussa::Json j = obrussa::Json::obj();
      j.o["a_port"] = obrussa::Json::str(a);
      j.o["b_port"] = obrussa::Json::str(b);
      j.o["spec_id"] = obrussa::Json::str(sid);
      j.o["seed"] = obrussa::Json::number(0);
      o = cmd("RecommendRun", j, false);
    } catch (...) {
      o.ok = false;
      o.code = "SWEEP";
      o.error = "exception";
    }
    done = true;
  });
  while (!done) QApplication::processEvents(QEventLoop::AllEvents, 50);
  th.join();
  cmd("DumpDoc", {}, true);
  if (dlg) {
    dlg->close();
    delete dlg;
  }
  if (interactive) {
    if (!o.ok)
      showCmdFail(o, QString::fromUtf8("Recommend failed"));
    else
      presentVerifiedCandidates(o);
    resetToolState();
  }
  refreshStatus();
  return o;
}

QString MainWindow::formatQueueResult(const obrussa::CmdOut& o) const {
  QStringList lines;
  lines << QString::fromUtf8("Command: Recommend all");
  lines << QStringLiteral("IPC: RecommendQueue");
  QStringList order;
  if (o.extra.at("order").kind == obrussa::Json::ARR)
    for (auto& e : o.extra.at("order").a) order << sys_label(e.as_str());
  lines << QString::fromUtf8("Order: %1").arg(order.join(QStringLiteral(" → ")));
  if (o.extra.at("results").kind == obrussa::Json::ARR) {
    for (auto& r : o.extra.at("results").a) {
      const QString sys = sys_label(r.at("sys").as_str());
      // Which pair: port names from the result, so a failure says where, not which job id.
      QString pair;
      const std::string a = r.at("a_port").as_str(), b = r.at("b_port").as_str();
      if (!a.empty() && !b.empty())
        pair = QString::fromUtf8(" (%1 → %2)").arg(entity_name(doc_, a), entity_name(doc_, b));
      if (r.at("ok").as_bool()) {
        lines << QString::fromUtf8("%1: verified%2").arg(sys, pair);
        continue;
      }
      const std::string code = r.at("code").as_str();
      QString row = QString::fromUtf8("%1: failed %2").arg(sys, QString::fromStdString(code));
      const QString gloss = code_label(code);
      if (!gloss.isEmpty()) row += QString::fromUtf8(" · %1").arg(gloss);
      row += pair;
      if (r.at("meas").kind == obrussa::Json::NUM)
        row += QString::fromUtf8(" measured %1").arg(r.at("meas").as_num(), 0, 'f', 2);
      if (r.at("blocked_by").kind == obrussa::Json::ARR && !r.at("blocked_by").a.empty()) {
        QStringList who;
        for (auto& bl : r.at("blocked_by").a) who << entity_name(doc_, bl.at("id").as_str());
        row += QString::fromUtf8(" · runs holding the space: %1").arg(who.join(QStringLiteral(", ")));
      }
      lines << row;
    }
  }
  if (o.extra.at("n_fail").as_num() > 0)
    lines << QString::fromUtf8("A system that failed was not verified. The other systems went on.");
  return lines.join(QLatin1Char('\n'));
}

obrussa::CmdOut MainWindow::runRecommendQueue(bool interactive) {
  obrussa::Json jobs = obrussa::Json::arr();
  for (auto& pr : obrussa::open_port_pairs(doc_)) {
    const auto& pa = doc_.ports.at(pr.first);
    std::string sid = pa.spec_id.empty() ? ensureSpec(pa.sys) : pa.spec_id;
    obrussa::Json j = obrussa::Json::obj();
    j.o["a_port"] = obrussa::Json::str(pr.first);
    j.o["b_port"] = obrussa::Json::str(pr.second);
    j.o["spec_id"] = obrussa::Json::str(sid);
    j.o["seed"] = obrussa::Json::number(0);
    jobs.a.push_back(std::move(j));
  }
  return runRecommendQueue(interactive, jobs);
}

obrussa::CmdOut MainWindow::runRecommendQueue(bool interactive, const obrussa::Json& jobs) {
  if (jobs.a.empty()) {
    const QString msg = QString::fromUtf8("There is no port pair of one system. Two ports of the same system are needed.");
    if (interactive) QMessageBox::warning(this, QString::fromUtf8("Recommend all"), msg);
    hint(msg);
    obrussa::CmdOut miss;
    miss.ok = false;
    miss.code = "BAD_REF";
    miss.error = "no jobs";
    return miss;
  }

  QProgressDialog dlg(QString::fromUtf8("Recommending all… (limit 8 s per system)"), QString::fromUtf8("Cancel"),
                      0, 0, this);
  dlg.setWindowTitle(QString::fromUtf8("Recommend all"));
  dlg.setMinimumDuration(0);
  dlg.setWindowModality(Qt::ApplicationModal);
  QObject::connect(&dlg, &QProgressDialog::canceled, [this] { host_.cancel(); });
  QStringList job_lines;
  for (size_t i = 0; i < jobs.a.size(); ++i) {
    const std::string a = jobs.a[i].at("a_port").as_str();
    job_lines << QString::fromUtf8("%1. %2 %3 → %4")
                     .arg(i + 1)
                     .arg(sys_label(doc_.ports.at(a).sys), entity_name(doc_, a),
                          entity_name(doc_, jobs.a[i].at("b_port").as_str()));
  }
  const QString job_label = QString::fromUtf8("Recommend all: %1 pairs\n%2")
                                .arg(jobs.a.size())
                                .arg(job_lines.join(QLatin1Char('\n')));
  if (interactive) {
    dlg.setLabelText(job_label);
    dlg.show();
    QApplication::processEvents();
  }
  // The viewport keeps painting while the kernel routes: the worker thread only calls the kernel
  // (cmd(..., false) does not pull), so doc_ is the main thread's until DumpDoc below. With its
  // updates held off the view went blank behind the progress dialog (Round SD).

  obrussa::CmdOut o;
  std::atomic<bool> done{false};
  std::thread th([&] {
    try {
      obrussa::Json payload = obrussa::Json::obj();
      payload.o["jobs"] = jobs;
      o = cmd("RecommendQueue", payload, false);
    } catch (...) {
      o.ok = false;
      o.code = "SWEEP";
      o.error = "exception";
    }
    done = true;
  });
  QElapsedTimer clock;
  clock.start();
  while (!done) {
    if (interactive)
      dlg.setLabelText(job_label + QString::fromUtf8("\nElapsed %1 s").arg(clock.elapsed() / 1000.0, 0, 'f', 1));
    QApplication::processEvents(QEventLoop::AllEvents, 50);
  }
  th.join();
  cmd("DumpDoc", {}, true);
  if (interactive) dlg.close();

  const QString summary = formatQueueResult(o);
  if (interactive) QMessageBox::information(this, QString::fromUtf8("Recommend all"), summary);
  refreshStatus();
  hint(QString::fromUtf8("Recommend all done: verified %1 · failed %2 — pick a run in the list to see its checks")
           .arg(static_cast<int>(o.extra.at("n_ok").as_num()))
           .arg(static_cast<int>(o.extra.at("n_fail").as_num())));
  if (hint_) hint_->setToolTip(summary);
  return o;
}

QString MainWindow::proveRecommendQueue() {
  cmd("NewDocument");
  auto add_spec = [this](obrussa::SystemKind sys, double od, double rmin, const char* solver,
                         double slope = 0) {
    obrussa::Json j = obrussa::Json::obj();
    j.o["od_mm"] = obrussa::Json::number(od);
    j.o["r_min_mm"] = obrussa::Json::number(rmin);
    j.o["sys"] = obrussa::Json::str(obrussa::system_name(sys));
    j.o["solver"] = obrussa::Json::str(solver);
    j.o["slope_min"] = obrussa::Json::number(slope);
    return cmd("AddSpec", j).id;
  };
  auto add_port = [this](double x, double y, double z, double ax, const std::string& spec,
                         const char* sys) {
    obrussa::Json p = obrussa::Json::obj();
    p.o["x"] = obrussa::Json::number(x);
    p.o["y"] = obrussa::Json::number(y);
    p.o["z"] = obrussa::Json::number(z);
    p.o["ax"] = obrussa::Json::number(ax);
    p.o["ay"] = obrussa::Json::number(0);
    p.o["az"] = obrussa::Json::number(0);
    p.o["spec_id"] = obrussa::Json::str(spec);
    p.o["sys"] = obrussa::Json::str(sys);
    return cmd("DefinePort", p).id;
  };
  const auto hid = add_spec(obrussa::SystemKind::hv, 10, 85, "cable");
  const auto fid = add_spec(obrussa::SystemKind::fuel, 20, 40, "pipe");
  const auto eid = add_spec(obrussa::SystemKind::water_waste, 25, 40, "pipe", 0.02);
  const auto wid = add_spec(obrussa::SystemKind::water_potable, 20, 40, "pipe");
  const auto lid = add_spec(obrussa::SystemKind::lv_signal, 6, 33, "cable");
  add_port(0, 0, 0, 1, hid, "hv");
  add_port(800, 0, 0, -1, hid, "hv");
  obrussa::Json box = obrussa::Json::obj();
  box.o["x"] = obrussa::Json::number(80);
  box.o["y"] = obrussa::Json::number(80);
  box.o["z"] = obrussa::Json::number(80);
  box.o["tx"] = obrussa::Json::number(0);
  box.o["ty"] = obrussa::Json::number(2000);
  box.o["tz"] = obrussa::Json::number(0);
  cmd("AddBox", box);
  add_port(0, 2000, 0, 1, fid, "fuel");
  add_port(1000, 2000, 0, -1, fid, "fuel");
  add_port(0, 840, 200, 1, eid, "water_waste");
  add_port(500, 840, 0, -1, eid, "water_waste");
  add_port(0, 280, 300, 1, wid, "water_potable");
  add_port(800, 280, 300, -1, wid, "water_potable");
  add_port(0, 560, 0, 1, lid, "lv_signal");
  add_port(800, 560, 0, -1, lid, "lv_signal");
  auto o = runRecommendQueue(false);
  return formatQueueResult(o);
}

obrussa::CmdOut MainWindow::finishSketch() {
  if (sketch_a_.empty() || sketch_b_.empty()) {
    obrussa::CmdOut o;
    o.ok = false;
    o.code = "NO_SKETCH";
    return o;
  }
  auto pa = doc_.ports.find(sketch_a_);
  auto pb = doc_.ports.find(sketch_b_);
  if (pa == doc_.ports.end() || pb == doc_.ports.end()) {
    obrussa::CmdOut o;
    o.ok = false;
    o.code = "NO_SKETCH";
    return o;
  }
  std::vector<obrussa::Vec3> pts;
  pts.push_back(obrussa::port_world_p(doc_, pa->second));
  pts.insert(pts.end(), sketch_pts_.begin(), sketch_pts_.end());
  pts.push_back(obrussa::port_world_p(doc_, pb->second));
  std::string sid = pa->second.spec_id.empty() ? ensureSpec(pa->second.sys) : pa->second.spec_id;
  auto o = cmd("SketchRun", [&] {
    obrussa::Json j = obrussa::Json::obj();
    j.o["a_port"] = obrussa::Json::str(sketch_a_);
    j.o["b_port"] = obrussa::Json::str(sketch_b_);
    j.o["spec_id"] = obrussa::Json::str(sid);
    j.o["fillet"] = obrussa::Json::boolean(true);
    obrussa::Json ptsj = obrussa::Json::arr();
    for (auto& q : pts)
      ptsj.a.push_back(obrussa::Json::arr(
          {obrussa::Json::number(q.x), obrussa::Json::number(q.y), obrussa::Json::number(q.z)}));
    j.o["pts"] = std::move(ptsj);
    return j;
  }());
  if (!o.ok) showCmdFail(o, QString::fromUtf8("Sketch failed"));
  resetToolState();
  if (o.ok && o.extra.at("fillet").as_str() == "none")
    hint(QString::fromUtf8(
        "The minimum bend radius arc does not fit in a corner, so the path was saved with sharp corners. A check fails it with C-BEND."));
  refreshStatus();
  return o;
}

QString MainWindow::proveSketch() {
  newDoc();
  const std::string sid = ensureSpec();
  auto port = [&](double x, double y, double z, double ax, double ay, double az) {
    obrussa::Json p = obrussa::Json::obj();
    p.o["x"] = obrussa::Json::number(x);
    p.o["y"] = obrussa::Json::number(y);
    p.o["z"] = obrussa::Json::number(z);
    p.o["ax"] = obrussa::Json::number(ax);
    p.o["ay"] = obrussa::Json::number(ay);
    p.o["az"] = obrussa::Json::number(az);
    p.o["spec_id"] = obrussa::Json::str(sid);
    return cmd("DefinePort", p);
  };
  auto A = port(0, 0, 0, 1, 0, 0);
  auto B = port(120, 120, 0, 0, -1, 0);
  setTool(Tool::Sketch);
  sketch_a_ = A.id;
  sketch_b_ = B.id;
  sketch_pts_ = {{120, 0, 0}};
  auto o1 = finishSketch();
  auto run_field = [](const obrussa::CmdOut& lr, const std::string& id, int* nseg, std::string* status) {
    const auto& runs = lr.extra.at("runs");
    if (runs.kind != obrussa::Json::ARR) return;
    for (auto& e : runs.a) {
      if (e.at("id").as_str() != id) continue;
      if (nseg) *nseg = static_cast<int>(e.at("n_seg").as_num(-1));
      if (status) *status = e.at("status").as_str();
    }
  };
  int nseg1 = -1;
  run_field(cmd("ListRuns"), o1.id, &nseg1, nullptr);
  obrussa::Json cj = obrussa::Json::obj();
  cj.o["run_id"] = obrussa::Json::str(o1.id);
  auto commit = cmd("CommitRun", cj);
  std::string status1;
  run_field(cmd("ListRuns"), o1.id, nullptr, &status1);
  hint(QString());
  sketch_a_ = A.id;
  sketch_b_ = B.id;
  sketch_pts_ = {{60, 0, 0}, {60, 30, 0}};
  auto o2 = finishSketch();
  int nseg2 = -1;
  run_field(cmd("ListRuns"), o2.id, &nseg2, nullptr);
  const bool hinted = hint_full_.contains(QLatin1String("C-BEND"));
  setTool(Tool::Select);
  refreshStatus();
  const QString fillet1 = QString::fromStdString(o1.extra.at("fillet").as_str());
  const QString fillet2 = QString::fromStdString(o2.extra.at("fillet").as_str());
  const QString body = QStringLiteral("fillet=%1 n_seg=%2 commit=%3 status=%4 tight=%5 n_seg=%6 hint=%7")
                           .arg(fillet1)
                           .arg(nseg1)
                           .arg(commit.ok ? 1 : 0)
                           .arg(QString::fromStdString(status1))
                           .arg(fillet2)
                           .arg(nseg2)
                           .arg(hinted ? 1 : 0);
  const bool proved = o1.ok && fillet1 == QLatin1String("ok") && nseg1 == 3 && commit.ok &&
                      status1 == "verified" && o2.ok && fillet2 == QLatin1String("none") && nseg2 == 3 &&
                      hinted;
  if (proved) return QStringLiteral("PROVED ") + body;
  return QStringLiteral("FAIL ") + body + QLatin1Char(' ') + QString::fromStdString(commit.code) +
         QLatin1Char(' ') + QString::fromStdString(commit.error);
}

void MainWindow::onWorldClick(obrussa::Vec3 p, const QString& entity, Qt::MouseButton button) {
  if (button == Qt::RightButton) {
    if (tool_ == Tool::Sketch && !sketch_a_.empty() && !sketch_b_.empty()) {
      finishSketch();
      return;
    }
    setTool(Tool::Select);
    return;
  }
  if (button != Qt::LeftButton) return;
  const std::string eid = entity.toStdString();

  if (tool_ == Tool::Place) {
    obrussa::Xform xf;
    xf.t = p;
    std::string body;
    QString sel = view_ ? view_->selectedId() : QString();
    auto it = doc_.instances.find(sel.toStdString());
    if (it != doc_.instances.end()) body = it->second.body_id;
    obrussa::CmdOut o;
    if (body.empty() && place_cyl_) {
      obrussa::Json j = obrussa::Json::obj();
      j.o["r"] = obrussa::Json::number(cyl_r_);
      j.o["h"] = obrussa::Json::number(cyl_h_);
      j.o["tx"] = obrussa::Json::number(xf.t.x);
      j.o["ty"] = obrussa::Json::number(xf.t.y);
      j.o["tz"] = obrussa::Json::number(xf.t.z);
      o = cmd("AddCyl", j);
    } else {
      obrussa::Json j = obrussa::Json::obj();
      j.o["body_id"] = obrussa::Json::str(body);
      j.o["tx"] = obrussa::Json::number(xf.t.x);
      j.o["ty"] = obrussa::Json::number(xf.t.y);
      j.o["tz"] = obrussa::Json::number(xf.t.z);
      j.o["sx"] = obrussa::Json::number(box_size_.x);
      j.o["sy"] = obrussa::Json::number(box_size_.y);
      j.o["sz"] = obrussa::Json::number(box_size_.z);
      o = cmd("PlaceInstance", j);
    }
    if (!o.ok) showCmdFail(o, QString::fromUtf8("Place failed"));
    refreshStatus();
    hint(QString::fromUtf8("Placed. Click again, or right-click for select mode."));
    return;
  }

  if (tool_ == Tool::Move) {
    if (move_id_.empty()) {
      if (doc_.instances.count(eid))
        move_id_ = eid;
      else if (view_ && doc_.instances.count(view_->selectedId().toStdString()))
        move_id_ = view_->selectedId().toStdString();
      else {
        hint(QString::fromUtf8("Click the instance to move."));
        return;
      }
      if (eid == move_id_) {
        hint(QString::fromUtf8("Click the new position (snaps to end points, axes, faces and the grid)."));
        return;
      }
    }
    auto it = doc_.instances.find(move_id_);
    if (it == doc_.instances.end()) {
      move_id_.clear();
      hint(QString::fromUtf8("Click the instance to move."));
      return;
    }
    obrussa::Xform xf = it->second.xform;
    xf.t = p;
    obrussa::Json j = obrussa::Json::obj();
    j.o["id"] = obrussa::Json::str(move_id_);
    j.o["tx"] = obrussa::Json::number(xf.t.x);
    j.o["ty"] = obrussa::Json::number(xf.t.y);
    j.o["tz"] = obrussa::Json::number(xf.t.z);
    obrussa::Json r = obrussa::Json::arr();
    for (double v : xf.r) r.a.push_back(obrussa::Json::number(v));
    j.o["r"] = std::move(r);
    auto o = cmd("MoveInstance", j);
    if (!o.ok) showCmdFail(o, QString::fromUtf8("Move failed"));
    hint(QString::fromUtf8("Moved. Go on, or right-click for select mode."));
    refreshStatus();
    return;
  }

  if (tool_ == Tool::Port) {
    if (!port_have_p_) {
      port_have_p_ = true;
      port_p_ = p;
      port_inst_.clear();
      QString sel = view_ ? view_->selectedId() : QString();
      if (doc_.instances.count(sel.toStdString())) port_inst_ = sel;
      else if (doc_.instances.count(eid)) port_inst_ = entity;
      hint(QString::fromUtf8("Click the end point of the axis (a click close by means +X)."));
      if (view_) view_->setPreview({port_p_});
      return;
    }
    obrussa::Port port;
    obrussa::Vec3 axis = p - port_p_;
    if (axis.length() < 1.0) axis = {1, 0, 0};
    port.axis_local = axis.normalized();
    port.p_local = port_p_;
    if (!port_inst_.isEmpty()) {
      auto inst = doc_.instances.at(port_inst_.toStdString());
      port.instance_id = inst.id;
      port.p_local = inst.xform.inverse_apply(port_p_);
      port.axis_local = inst.xform.inverse_apply(port_p_ + axis.normalized()) - port.p_local;
      if (port.axis_local.length2() < 1e-12) port.axis_local = {1, 0, 0};
      port.axis_local = port.axis_local.normalized();
    }
    port.sys = obrussa::SystemKind::lv_signal;
    if (sys_combo_) {
      obrussa::parse_system(sys_combo_->currentData().toString().toStdString(), &port.sys);
    }
    port.spec_id = ensureSpec(port.sys);
    auto o = cmd("DefinePort", [&] {
      obrussa::Json j = obrussa::Json::obj();
      j.o["x"] = obrussa::Json::number(port.p_local.x);
      j.o["y"] = obrussa::Json::number(port.p_local.y);
      j.o["z"] = obrussa::Json::number(port.p_local.z);
      j.o["ax"] = obrussa::Json::number(port.axis_local.x);
      j.o["ay"] = obrussa::Json::number(port.axis_local.y);
      j.o["az"] = obrussa::Json::number(port.axis_local.z);
      j.o["sys"] = obrussa::Json::str(obrussa::system_name(port.sys));
      j.o["spec_id"] = obrussa::Json::str(port.spec_id);
      j.o["instance_id"] = obrussa::Json::str(port.instance_id);
      return j;
    }());
    if (!o.ok) showCmdFail(o, QString::fromUtf8("Port failed"));
    port_have_p_ = false;
    if (view_) view_->setPreview({});
    hint(QString::fromUtf8("Port defined. Go on, or right-click to finish."));
    refreshStatus();
    return;
  }

  if (tool_ == Tool::Sketch) {
    if (sketch_a_.empty()) {
      if (!doc_.ports.count(eid)) {
        hint(QString::fromUtf8("Click port A."));
        return;
      }
      sketch_a_ = eid;
      hint(QString::fromUtf8("Click port B."));
      return;
    }
    if (sketch_b_.empty()) {
      if (!doc_.ports.count(eid) || eid == sketch_a_) {
        hint(QString::fromUtf8("Click another port as port B."));
        return;
      }
      sketch_b_ = eid;
      hint(QString::fromUtf8("Click way points, and right-click to finish."));
      auto pa = doc_.ports.at(sketch_a_);
      if (view_) view_->setPreview({obrussa::port_world_p(doc_, pa)});
      return;
    }
    sketch_pts_.push_back(p);
    std::vector<obrussa::Vec3> prev;
    prev.push_back(obrussa::port_world_p(doc_, doc_.ports.at(sketch_a_)));
    prev.insert(prev.end(), sketch_pts_.begin(), sketch_pts_.end());
    if (view_) view_->setPreview(std::move(prev));
    return;
  }

  if (tool_ == Tool::Recommend) {
    if (!doc_.ports.count(eid)) {
      hint(QString::fromUtf8("Click a port."));
      return;
    }
    if (rec_a_.empty()) {
      rec_a_ = eid;
      hint(QString::fromUtf8("Click port B."));
      return;
    }
    if (eid == rec_a_) return;
    runRecommend(rec_a_, eid);
    return;
  }

  if (tool_ == Tool::Measure) {
    if (!meas_have_) {
      if (eid.empty()) {
        hint(QString::fromUtf8("Click an instance, port or run, or apply mm coordinates."));
        return;
      }
      meas_have_ = true;
      meas_a_ = eid;
      meas_p_ = p;
      if (view_) view_->setPreview({p});
      hint(QString::fromUtf8("Click the second target, or apply mm coordinates."));
      return;
    }
    if (!meas_a_.empty() && !eid.empty()) {
      auto o = cmd("MeasureDist", [&] {
        obrussa::Json j = obrussa::Json::obj();
        j.o["a"] = obrussa::Json::str(meas_a_);
        j.o["b"] = obrussa::Json::str(eid);
        return j;
      }());
      if (!o.ok) {
        showCmdFail(o, QString::fromUtf8("Measure failed"));
      } else {
        QString msg = QString::fromUtf8("Distance %1 mm").arg(o.extra.at("meas").as_num(), 0, 'f', 2);
        if (o.extra.at("inner").as_bool()) msg += QString::fromUtf8(" (penetrating)");
        hint(msg);
        QMessageBox::information(this, QString::fromUtf8("Measure distance"), msg);
      }
    } else {
      const double dist = (p - meas_p_).length();
      QString msg = QString::fromUtf8("Distance %1 mm").arg(dist, 0, 'f', 2);
      hint(msg);
      QMessageBox::information(this, QString::fromUtf8("Measure distance"), msg);
    }
    meas_have_ = false;
    meas_a_.clear();
    if (view_) view_->setPreview({});
    return;
  }

  if (tool_ == Tool::Clash) {
    if (clash_a_.empty()) {
      if (eid.empty()) {
        hint(QString::fromUtf8("Click an instance, port or run."));
        return;
      }
      clash_a_ = eid;
      hint(QString::fromUtf8("Click the second target."));
      return;
    }
    bool ok = false;
    double cl = QInputDialog::getDouble(this, QString::fromUtf8("Clash query"),
                                        QString::fromUtf8("Clearance limit (mm)"), 0, 0, 1e6, 1, &ok);
    if (!ok) {
      clash_a_.clear();
      return;
    }
    auto o = cmd("ClashQuery", [&] {
      obrussa::Json j = obrussa::Json::obj();
      j.o["a"] = obrussa::Json::str(clash_a_);
      j.o["b"] = obrussa::Json::str(eid);
      j.o["clearance"] = obrussa::Json::number(cl);
      return j;
    }());
    clash_a_.clear();
    if (!o.ok)
      showCmdFail(o, QString::fromUtf8("Clash query failed"));
    else
      showClash(o);
    return;
  }
}

void MainWindow::newDoc() {
  cmd("NewDocument");
  if (view_) {
    view_->showAll();
    view_->setBanner({});
  }
  setTool(Tool::Select);
  refreshStatus();
}

void MainWindow::loadDemoKind() {
  auto* a = qobject_cast<QAction*>(sender());
  if (!a) return;
  newDoc();
  QString err;
  if (!loadDemoScene(a->data().toString().toStdString().c_str(), &err)) {
    QMessageBox::warning(this, QString::fromUtf8("Demo"), err);
    return;
  }
}

QString MainWindow::proveDemoScene(const QString& kind, bool route) {
  newDoc();
  QString err;
  if (!loadDemoScene(kind.toUtf8().constData(), &err)) return QStringLiteral("FAIL load ") + err;
  QApplication::processEvents();
  int n_ok = 0, n_fail = 0;
  if (route) {
    const auto o = runRecommendQueue(false);
    if (o.extra.at("results").kind == obrussa::Json::ARR)
      for (auto& r : o.extra.at("results").a) (r.at("ok").as_bool() ? n_ok : n_fail)++;
    QApplication::processEvents();
  }
  return QStringLiteral("demo=%1 n_inst=%2 n_port=%3 n_run=%4 queue_ok=%5 queue_fail=%6")
      .arg(kind)
      .arg(doc_.instances.size())
      .arg(doc_.ports.size())
      .arg(doc_.runs.size())
      .arg(n_ok)
      .arg(n_fail);
}

void MainWindow::pickFirstForShot() {
  if (!view_) return;
  std::string id;
  for (auto& kv : doc_.runs)
    if (id.empty() || kv.first < id) id = kv.first;
  if (id.empty())
    for (auto& kv : doc_.instances)
      if (id.empty() || kv.first < id) id = kv.first;
  view_->setSelectedId(QString::fromStdString(id));
}

bool MainWindow::focusNamed(const QString& needle) {
  if (!view_) return false;
  std::string best;
  for (auto& kv : doc_.instances) {
    const QString n = QString::fromStdString(kv.second.name);
    if (!n.contains(needle)) continue;
    if (best.empty() || kv.first < best) best = kv.first;
  }
  if (best.empty()) return false;
  view_->setSelectedId(QString::fromStdString(best));
  view_->frameSelected();
  return true;
}

bool MainWindow::loadDemoCompartment(QString* err) {
  return loadDemoScene("demo", err);
}

bool MainWindow::loadDemoScene(const char* kind, QString* err) {
  const auto* sc = obrussa::find_demo_scene(kind);
  if (!sc) {
    if (err) *err = QString::fromUtf8("Unknown demo.");
    return false;
  }
  const QString pack = QString::fromUtf8(sc->pack_id);
  if (selectRulePack(pack) != pack) {
    if (err) *err = QString::fromUtf8("The rule pack cannot be opened.");
    return false;
  }
  const QString step = QDir::temp().filePath(QStringLiteral("obrussa_demo_") +
                                             QString::fromUtf8(sc->kind) + QStringLiteral(".step"));
  // One kernel command: named STEP, prefer trays, specs and named ports (demo_ui).
  obrussa::Json j = obrussa::Json::obj();
  j.o["path"] = obrussa::Json::str(step.toStdString());
  j.o["kind"] = obrussa::Json::str(sc->kind);
  auto lo = cmd("LoadDemoScene", j);
  if (!lo.ok) {
    if (err) *err = QString::fromStdString(lo.code + " " + lo.error);
    return false;
  }
  hint(QString::fromUtf8(sc->hint));
  refreshStatus();
  if (view_) {
    // The scene table gives the viewing direction; the distance comes from what was really built.
    view_->setCamera(sc->yaw, sc->pitch, sc->dist, QVector3D(sc->tx, sc->ty, sc->tz));
    view_->frameAll();
    if (doc_.runs.empty() && !obrussa::open_port_pairs(doc_).empty())
      view_->setBanner(QString::fromUtf8(kRouteBanner));
  }
  return true;
}

void MainWindow::openDoc() {
  auto p = QFileDialog::getOpenFileName(this, QString::fromUtf8("Open document"), {},
                                        QString::fromUtf8("obrussa (*.obrussa)"));
  if (p.isEmpty()) return;
  const auto o = loadDocFile(p);
  if (!o.ok)
    QMessageBox::warning(this, "obrussa", QString::fromStdString(o.error));
}

obrussa::CmdOut MainWindow::loadDocFile(const QString& p) {
  obrussa::Json j = obrussa::Json::obj();
  j.o["path"] = obrussa::Json::str(p.toStdString());
  auto o = cmd("LoadObrussa", j);
  syncPackCombo();
  if (view_) view_->showAll();
  setTool(Tool::Select);
  refreshStatus();
  return o;
}

QString MainWindow::proveOpenObrussa(const QString& path) {
  const auto o = loadDocFile(path);
  if (!o.ok) return QStringLiteral("FAIL open ") + QString::fromStdString(o.code + " " + o.error);
  if (view_) view_->frameAll();
  QApplication::processEvents();
  QMap<QString, int> by_status;
  for (auto& kv : doc_.runs) by_status[QString::fromUtf8(obrussa::status_name(kv.second.status))]++;
  QStringList st;
  for (auto it = by_status.begin(); it != by_status.end(); ++it) st << QStringLiteral("%1=%2").arg(it.key()).arg(it.value());
  return QStringLiteral("obrussa=%1 n_inst=%2 n_port=%3 n_run=%4 status[%5] pack=%6")
      .arg(QFileInfo(path).fileName())
      .arg(doc_.instances.size())
      .arg(doc_.ports.size())
      .arg(doc_.runs.size())
      .arg(st.join(QLatin1Char(' ')))
      .arg(pack_combo_ ? pack_combo_->currentData().toString() : QString());
}

void MainWindow::saveDoc() {
  auto p = QFileDialog::getSaveFileName(this, QString::fromUtf8("Save document"), {},
                                        QString::fromUtf8("obrussa (*.obrussa)"));
  if (p.isEmpty()) return;
  obrussa::Json j = obrussa::Json::obj();
  j.o["path"] = obrussa::Json::str(p.toStdString());
  auto o = cmd("SaveObrussa", j);
  if (!o.ok)
    QMessageBox::warning(this, "obrussa", QString::fromStdString(o.error));
}

void MainWindow::importStep() {
  auto p = QFileDialog::getOpenFileName(this, QString::fromUtf8("Import STEP"), {},
                                        QString::fromUtf8("STEP (*.step *.stp)"));
  if (p.isEmpty()) return;
  obrussa::Json j = obrussa::Json::obj();
  j.o["path"] = obrussa::Json::str(p.toStdString());
  auto o = cmd("ImportStep", j);
  if (!o.ok || (o.extra.at("fails").kind == obrussa::Json::ARR && !o.extra.at("fails").a.empty()))
    showCmdFail(o, QString::fromUtf8("Import STEP"));
  refreshStatus();
}

bool MainWindow::loadGeneratedG10(QString* err, int* n_face) {
  const QString step = QDir::temp().filePath(QStringLiteral("obrussa_g10_live.step"));
  obrussa::Json j = obrussa::Json::obj();
  j.o["path"] = obrussa::Json::str(step.toStdString());
  auto wo = cmd("WriteG10Step", j);
  if (!wo.ok) {
    if (err) *err = QString::fromStdString(wo.code + " " + wo.error);
    return false;
  }
  auto io = cmd("ImportStep", j);
  if (!io.ok) {
    if (err) *err = QString::fromStdString(io.code + " " + io.error);
    return false;
  }
  if (n_face) *n_face = static_cast<int>(io.extra.at("n_face").as_num(0));
  refreshStatus();
  if (view_) {
    view_->frameG10Grid();
    view_->update();
  }
  return true;
}

void MainWindow::fillOnscreenFpsTess(size_t ntri_target) {
  if (view_) view_->fillOnscreenFpsTess(ntri_target);
}

void MainWindow::refreshFps() {
  if (!fps_lab_) return;
  fps_lab_->setText(view_ && view_->fps() > 0
                        ? QString::fromUtf8("%1 fps").arg(view_->fps(), 0, 'f', 1)
                        : QString());
}

void MainWindow::frameG10Grid() {
  if (view_) view_->frameG10Grid();
}

QString MainWindow::proveSaveOpenRoundtrip() {
  QString err;
  int n_face0 = 0;
  if (!loadGeneratedG10(&err, &n_face0))
    return QString::fromUtf8("Open failed ") + err;
  const size_t n_inst0 = instanceCount();
  const size_t n_tri0 = tessTriangles();
  const std::string sid = ensureSpec();
  auto mkport = [&](double x, double ax) {
    obrussa::Json p = obrussa::Json::obj();
    p.o["x"] = obrussa::Json::number(x);
    p.o["y"] = obrussa::Json::number(600);
    p.o["z"] = obrussa::Json::number(600);
    p.o["ax"] = obrussa::Json::number(ax);
    p.o["ay"] = obrussa::Json::number(0);
    p.o["az"] = obrussa::Json::number(0);
    p.o["spec_id"] = obrussa::Json::str(sid);
    return cmd("DefinePort", p);
  };
  auto pa = mkport(-100, 1);
  auto pb = mkport(200, -1);
  if (!pa.ok || !pb.ok)
    return QString::fromUtf8("Port failed");
  const QString saved_pack = selectRulePack(QStringLiteral("marine.v1"));
  if (saved_pack != QLatin1String("marine.v1"))
    return QString::fromUtf8("Switching the rule pack before saving failed");
  const QString path = QDir::temp().filePath(QStringLiteral("obrussa_ui_roundtrip.obrussa"));
  obrussa::Json sv = obrussa::Json::obj();
  sv.o["path"] = obrussa::Json::str(path.toStdString());
  auto so = cmd("SaveObrussa", sv);
  if (!so.ok)
    return QString::fromUtf8("Save failed ") + QString::fromStdString(so.error);
  std::string herr;
  if (!host_.restart(&herr))
    return QString::fromUtf8("Kernel restart failed ") + QString::fromStdString(herr);
  auto lo = cmd("LoadObrussa", sv);
  if (!lo.ok)
    return QString::fromUtf8("Open failed ") + QString::fromStdString(lo.error);
  syncPackCombo();
  const int n_face1 = static_cast<int>(lo.extra.at("n_face").as_num(0));
  const size_t n_tri1 = tessTriangles();
  const bool pack_ok_first = packId() == QLatin1String("marine.v1") &&
                             pack_combo_ && pack_combo_->currentData().toString() == QLatin1String("marine.v1");
  obrussa::Json rec = obrussa::Json::obj();
  rec.o["a_port"] = obrussa::Json::str(pa.id);
  rec.o["b_port"] = obrussa::Json::str(pb.id);
  rec.o["spec_id"] = obrussa::Json::str(sid);
  rec.o["seed"] = obrussa::Json::number(0);
  auto rr = cmd("RecommendRun", rec);
  refreshStatus();
  // The ship documents name marine.dnv.v1. The combo did not list it, and a kernel restarted on automotive.v1 marked every run of
  // such a file stale before it had loaded the file's own pack: the run signed under that pack must come back verified.
  QString dnv = QStringLiteral("skipped");
  bool dnv_ok = false;
  if (rr.ok && selectRulePack(QStringLiteral("marine.dnv.v1")) == QLatin1String("marine.dnv.v1")) {
    obrussa::Json rv = obrussa::Json::obj();
    rv.o["run_id"] = obrussa::Json::str(rr.id);
    const auto vo = cmd("Reverify", rv);  // LoadPack staled the run; sign it again under this pack
    const QString path2 = QDir::temp().filePath(QStringLiteral("obrussa_ui_roundtrip_dnv.obrussa"));
    obrussa::Json sv2 = obrussa::Json::obj();
    sv2.o["path"] = obrussa::Json::str(path2.toStdString());
    const bool saved = vo.ok && cmd("SaveObrussa", sv2).ok && host_.restart(&herr);
    const bool opened = saved && cmd("LoadObrussa", sv2).ok;
    syncPackCombo();
    const auto it = doc_.runs.find(rr.id);
    const QString st = it == doc_.runs.end() ? QStringLiteral("missing")
                                              : QString::fromUtf8(obrussa::status_name(it->second.status));
    dnv_ok = opened && st == QLatin1String("verified") && packId() == QLatin1String("marine.dnv.v1") &&
             pack_combo_ && pack_combo_->currentData().toString() == QLatin1String("marine.dnv.v1");
    dnv = QStringLiteral("reverify=%1 saved=%2 opened=%3 run=%4 pack_id=%5 combo=%6")
              .arg(vo.ok ? 1 : 0).arg(saved ? 1 : 0).arg(opened ? 1 : 0).arg(st).arg(packId())
              .arg(pack_combo_ ? pack_combo_->currentData().toString() : QString());
    // A pack the combo does not list (strict.v1) must show as itself, not as the pack before it.
    obrussa::Json lp = obrussa::Json::obj();
    lp.o["path"] = obrussa::Json::str(KernelHost::packFile(QStringLiteral("strict.v1")).toStdString());
    const bool strict_loaded = cmd("LoadPack", lp).ok;
    syncPackCombo();
    const bool strict_ok = strict_loaded && pack_combo_ && pack_combo_->currentData().toString() == QLatin1String("strict.v1");
    dnv += QStringLiteral(" unlisted=%1").arg(strict_ok ? QStringLiteral("strict.v1") : QStringLiteral("not shown"));
    dnv_ok = dnv_ok && strict_ok;
  }
  if (view_) view_->frameG10Grid();
  QString line = QString::fromUtf8(
                     "roundtrip menu=File>Save/Open restart=1 n_face0=%1 n_face1=%2 n_inst0=%3 "
                     "n_inst1=%4 n_tri0=%5 n_tri1=%6 rec_ok=%7 rec_via=%8 rec_code=%9 path=%10 "
                     "pack_id=%11 combo=%12")
                     .arg(n_face0)
                     .arg(n_face1)
                     .arg(n_inst0)
                     .arg(instanceCount())
                     .arg(n_tri0)
                     .arg(n_tri1)
                     .arg(rr.ok ? 1 : 0)
                     .arg(QString::fromStdString(rr.extra.at("via").as_str()))
                     .arg(QString::fromStdString(rr.code + " " + rr.error))
                     .arg(path)
                     .arg(packId())
                     .arg(pack_combo_ ? pack_combo_->currentData().toString() : QString());
  line += QStringLiteral(" dnv[%1]").arg(dnv);
  const bool pack_ok = pack_ok_first && dnv_ok;
  const bool ok = n_face0 >= 50000 && n_face0 == n_face1 && n_tri1 > 0 && rr.ok && pack_ok;
  return ok ? QStringLiteral("PROVED ") + line : QStringLiteral("FAIL ") + line;
}

QString MainWindow::proveCandidateN() {
  newDoc();
  const std::string sid = ensureSpec();
  auto mk = [&](double x, double ax) {
    obrussa::Json p = obrussa::Json::obj();
    p.o["x"] = obrussa::Json::number(x);
    p.o["y"] = obrussa::Json::number(0);
    p.o["z"] = obrussa::Json::number(0);
    p.o["ax"] = obrussa::Json::number(ax);
    p.o["ay"] = obrussa::Json::number(0);
    p.o["az"] = obrussa::Json::number(0);
    p.o["spec_id"] = obrussa::Json::str(sid);
    return cmd("DefinePort", p);
  };
  auto pa = mk(0, 1);
  auto pb = mk(800, -1);
  if (!pa.ok || !pb.ok) return QString::fromUtf8("FAIL port");
  // 800 mm > 2·clip_end + clip_span: without a tray every candidate fails C-CLIP (502 > 400).
  obrussa::Json tray = obrussa::Json::obj();
  tray.o["x"] = obrussa::Json::number(900);
  tray.o["y"] = obrussa::Json::number(80);
  tray.o["z"] = obrussa::Json::number(80);
  tray.o["tx"] = obrussa::Json::number(400);
  tray.o["ty"] = obrussa::Json::number(0);
  tray.o["tz"] = obrussa::Json::number(0);
  auto to = cmd("AddBox", tray);
  if (!to.ok) return QString::fromUtf8("FAIL tray");
  obrussa::Json cor = obrussa::Json::obj();
  cor.o["solid"] = obrussa::Json::str(to.id);
  cor.o["prefer"] = obrussa::Json::boolean(true);
  if (!cmd("SetCorridor", cor).ok) return QString::fromUtf8("FAIL corridor");
  obrussa::Json j = obrussa::Json::obj();
  j.o["a_port"] = obrussa::Json::str(pa.id);
  j.o["b_port"] = obrussa::Json::str(pb.id);
  j.o["spec_id"] = obrussa::Json::str(sid);
  j.o["seed"] = obrussa::Json::number(0);
  auto o = cmd("RecommendRun", j);
  const QString text = formatVerifiedCandidates(o);
  const int n = static_cast<int>(o.extra.at("n_verified").as_num());
  const bool ok = o.ok && n >= 1 && o.extra.at("candidates").kind == obrussa::Json::ARR &&
                  static_cast<int>(o.extra.at("candidates").a.size()) == n &&
                  text.contains(QString::fromUtf8("pass Verify"));
  QString line = QString::fromUtf8("n_verified=%1 candidate_n=%2\n%3")
                     .arg(n)
                     .arg(static_cast<int>(o.extra.at("candidate_n").as_num()))
                     .arg(text);
  return ok ? QStringLiteral("PROVED ") + line : QStringLiteral("FAIL ") + line +
                                                    QString::fromStdString(" " + o.code + " " + o.error);
}

QString MainWindow::provePanel() {
  QString err;
  if (!loadDemoCompartment(&err))
    return QString::fromUtf8("FAIL demo ") + err;
  // The first pair the queue would route (HV along its tray) — not unordered_map order.
  const auto pairs = obrussa::open_port_pairs(doc_);
  if (pairs.empty()) return QStringLiteral("FAIL ports");
  const std::string a = pairs[0].first, b = pairs[0].second;
  const std::string spec = doc_.ports.at(a).spec_id;
  obrussa::Json rec = obrussa::Json::obj();
  rec.o["a_port"] = obrussa::Json::str(a);
  rec.o["b_port"] = obrussa::Json::str(b);
  rec.o["spec_id"] = obrussa::Json::str(spec);
  rec.o["seed"] = obrussa::Json::number(0);
  auto rr = cmd("RecommendRun", rec);
  refreshStatus();
  auto lr = cmd("ListRuns");
  const int nrun = (lr.extra.at("runs").kind == obrussa::Json::ARR)
                       ? static_cast<int>(lr.extra.at("runs").a.size())
                       : 0;
  QString rid;
  if (nrun >= 1) rid = QString::fromStdString(lr.extra.at("runs").a[0].at("id").as_str());
  obrussa::Json vj = obrussa::Json::obj();
  if (!rid.isEmpty()) vj.o["run_id"] = obrussa::Json::str(rid.toStdString());
  auto vr = rid.isEmpty() ? obrussa::CmdOut{} : cmd("VerifyReport", vj);
  const int nchk = (vr.extra.at("checks").kind == obrussa::Json::ARR)
                        ? static_cast<int>(vr.extra.at("checks").a.size())
                        : 0;
  const int chk_rows = checks_tbl_ ? checks_tbl_->rowCount() : -1;
  const bool summed = checks_sum_ && !checks_sum_->text().isEmpty();
  QString line = QString::fromUtf8("n_run=%1 n_check=%2 rec_ok=%3 tbl=%4/%5 sum=%6")
                     .arg(nrun)
                     .arg(nchk)
                     .arg(rr.ok ? 1 : 0)
                     .arg(runs_tbl_ ? runs_tbl_->rowCount() : -1)
                     .arg(chk_rows)
                     .arg(summed ? 1 : 0);
  // Whether it folds by predicate: if it does not, the panel is 140 identical lines again. This scene has more
  // than 100 checks and a single-digit number of predicates, so a row count equal to the check count is the regression.
  const bool ok = rr.ok && nrun >= 1 && nchk >= 4 && runs_tbl_ && runs_tbl_->rowCount() >= 1 &&
                  chk_rows >= 1 && chk_rows < nchk && summed;
  return ok ? QStringLiteral("PROVED ") + line : QStringLiteral("FAIL ") + line +
                                                    QString::fromStdString(" " + rr.code + " " + rr.error);
}

QString MainWindow::provePickFilter() {
  newDoc();
  obrussa::Json box = obrussa::Json::obj();
  box.o["x"] = obrussa::Json::number(80);
  box.o["y"] = obrussa::Json::number(80);
  box.o["z"] = obrussa::Json::number(80);
  auto bo = cmd("AddBox", box);
  if (!bo.ok || !view_) return QStringLiteral("FAIL AddBox");
  const std::string body = bo.id;
  obrussa::Json p = obrussa::Json::obj();
  p.o["x"] = obrussa::Json::number(800);
  p.o["y"] = obrussa::Json::number(0);
  p.o["z"] = obrussa::Json::number(0);
  p.o["ax"] = obrussa::Json::number(1);
  p.o["ay"] = obrussa::Json::number(0);
  p.o["az"] = obrussa::Json::number(0);
  auto po = cmd("DefinePort", p);
  if (!po.ok) return QStringLiteral("FAIL port");
  const std::string sid = ensureSpec();
  obrussa::Json pb = p;
  pb.o["x"] = obrussa::Json::number(1200);
  pb.o["ax"] = obrussa::Json::number(-1);
  pb.o["spec_id"] = obrussa::Json::str(sid);
  p.o["spec_id"] = obrussa::Json::str(sid);
  auto pa = cmd("DefinePort", p);
  auto pbb = cmd("DefinePort", pb);
  obrussa::Json rec = obrussa::Json::obj();
  rec.o["a_port"] = obrussa::Json::str(pa.id);
  rec.o["b_port"] = obrussa::Json::str(pbb.id);
  rec.o["spec_id"] = obrussa::Json::str(sid);
  rec.o["seed"] = obrussa::Json::number(0);
  cmd("RecommendRun", rec);
  cmd("DumpDoc");
  if (filter_) filter_->setCurrentIndex(static_cast<int>(obrussa::PickFilter::Port));
  onFilter(static_cast<int>(obrussa::PickFilter::Port));
  view_->setCamera(0.f, 0.f, 250.f, QVector3D(0, 0, 0));
  view_->resize(400, 400);
  QApplication::processEvents();
  const QString port_hit = view_->pickProbe(QPoint(200, 200));
  const bool port_ok = port_hit.toStdString() != po.id && port_hit.toStdString() != pa.id &&
                       port_hit.toStdString() != pbb.id &&
                       !obrussa::pick_allows(obrussa::PickFilter::Port, obrussa::PickKind::Body);
  if (filter_) filter_->setCurrentIndex(static_cast<int>(obrussa::PickFilter::Segment));
  onFilter(static_cast<int>(obrussa::PickFilter::Segment));
  const QString seg_hit = view_->pickProbe(QPoint(200, 200));
  const bool seg_ok = seg_hit.toStdString() != body &&
                      obrussa::pick_allows(obrussa::PickFilter::Segment, obrussa::PickKind::Segment) &&
                      !obrussa::pick_allows(obrussa::PickFilter::Segment, obrussa::PickKind::Body);
  QString line = QString::fromUtf8("port_filter_hit=%1 seg_filter_hit=%2 body=%3")
                     .arg(port_hit, seg_hit, QString::fromStdString(body));
  if (port_ok && seg_ok) return QStringLiteral("PROVED ") + line;
  return QStringLiteral("FAIL ") + line;
}

QString MainWindow::proveG10UiSoak() {
  QString err;
  int n_face = 0;
  if (!loadGeneratedG10(&err, &n_face) || n_face < 50000)
    return QStringLiteral("FAIL load ") + err +
           QStringLiteral(" n_face=") + QString::number(n_face);
  if (!view_) return QStringLiteral("FAIL no viewport");

  obrussa::Json spec = obrussa::Json::obj();
  spec.o["od_mm"] = obrussa::Json::number(6);
  spec.o["r_min_mm"] = obrussa::Json::number(33);
  spec.o["sys"] = obrussa::Json::str("lv_signal");
  spec.o["solver"] = obrussa::Json::str("cable");
  const std::string sid = cmd("AddSpec", spec).id;
  if (sid.empty()) return QStringLiteral("FAIL AddSpec");

  auto mkport = [&](double x, double y, double z, double ax, double ay, const std::string& spec_id) {
    obrussa::Json p = obrussa::Json::obj();
    p.o["x"] = obrussa::Json::number(x);
    p.o["y"] = obrussa::Json::number(y);
    p.o["z"] = obrussa::Json::number(z);
    p.o["ax"] = obrussa::Json::number(ax);
    p.o["ay"] = obrussa::Json::number(ay);
    p.o["az"] = obrussa::Json::number(0);
    p.o["spec_id"] = obrussa::Json::str(spec_id);
    return cmd("DefinePort", p);
  };
  // Same A–B as kernel G10: hole at YZ mid of 50×180×180 bulkhead.
  auto pa = mkport(-20, 90, 90, 1, 0, sid);
  auto pb = mkport(70, 90, 90, -1, 0, sid);
  if (!pa.ok || !pb.ok) return QStringLiteral("FAIL G10 ports");
  obrussa::Json rec = obrussa::Json::obj();
  rec.o["a_port"] = obrussa::Json::str(pa.id);
  rec.o["b_port"] = obrussa::Json::str(pb.id);
  rec.o["spec_id"] = obrussa::Json::str(sid);
  rec.o["seed"] = obrussa::Json::number(0);
  auto rr = cmd("RecommendRun", rec);
  if (!rr.ok)
    return QStringLiteral("FAIL RecommendRun ") + QString::fromStdString(rr.code + " " + rr.error);
  auto rit = doc_.runs.find(rr.id);
  if (rit == doc_.runs.end() || rit->second.status != obrussa::RunStatus::verified)
    return QStringLiteral("FAIL not verified ") + QString::fromStdString(rr.id);

  auto segs = obrussa::run_segments(doc_, rr.id);
  if (segs.empty()) return QStringLiteral("FAIL no segments");
  const obrussa::Vec3 mid = (segs.front().a + segs.front().b) * 0.5;

  const QSize view_sz = view_->size();
  view_->resize(400, 400);
  auto look = [&](obrussa::Vec3 p, float dist) {
    view_->setCamera(0.f, 0.f, dist, QVector3D(float(p.x), float(p.y), float(p.z)));
    QApplication::processEvents();
  };
  auto filt = [&](obrussa::PickFilter f) {
    if (filter_) filter_->setCurrentIndex(static_cast<int>(f));
    onFilter(static_cast<int>(f));
    QApplication::processEvents();
  };
  const QPoint c(200, 200);

  look({209, 9, 9}, 80.f);
  filt(obrussa::PickFilter::Body);
  const QString body_hit = view_->pickProbe(c);
  const bool body_ok = doc_.instances.count(body_hit.toStdString()) != 0;

  look({-20, 90, 90}, 80.f);
  filt(obrussa::PickFilter::Port);
  const QString port_hit = view_->pickProbe(c);
  const bool port_ok = port_hit.toStdString() == pa.id;
  filt(obrussa::PickFilter::Body);
  const QString body_on_port = view_->pickProbe(c);
  const bool port_not_as_body = body_on_port.toStdString() != pa.id;

  look({209, 9, 9}, 80.f);
  filt(obrussa::PickFilter::Port);
  const QString port_on_body = view_->pickProbe(c);
  const bool body_not_port = doc_.ports.count(port_on_body.toStdString()) == 0;

  look(mid, 120.f);
  filt(obrussa::PickFilter::Segment);
  const QString seg_hit = view_->pickProbe(c);
  const bool seg_ok = seg_hit.toStdString() == rr.id;
  filt(obrussa::PickFilter::Port);
  const QString port_on_seg = view_->pickProbe(c);
  const bool seg_not_port = port_on_seg.toStdString() != rr.id;

  obrussa::Json bad = obrussa::Json::obj();
  bad.o["od_mm"] = obrussa::Json::number(6);
  bad.o["r_min_mm"] = obrussa::Json::number(80);
  bad.o["sys"] = obrussa::Json::str("lv_signal");
  bad.o["solver"] = obrussa::Json::str("cable");
  const std::string bid = cmd("AddSpec", bad).id;
  auto fa = mkport(-400, 90, 90, 1, 0, bid);
  auto fb = mkport(-360, 130, 90, 0, 1, bid);
  if (!fa.ok || !fb.ok) return QStringLiteral("FAIL fail-ports");
  obrussa::Json frec = obrussa::Json::obj();
  frec.o["a_port"] = obrussa::Json::str(fa.id);
  frec.o["b_port"] = obrussa::Json::str(fb.id);
  frec.o["spec_id"] = obrussa::Json::str(bid);
  frec.o["seed"] = obrussa::Json::number(0);
  auto fo = cmd("RecommendRun", frec);
  const QString dlg = cmd_fail_text(fo);
  // r_min 80 does not fit between these corners: the solver's fit fails (FIT) before any verifier
  // predicate runs. FIT carries the largest radius that fits against r_min, as C-BEND carries R
  // (Round SD, docs/orders/sd-small-order.md); the proof wants the code and both numbers shown.
  const bool fail_code = fo.code == "C-BEND" || fo.code == "C-STRAIGHT" || fo.code == "FIT";
  const bool fail_nums = fo.extra.has("meas") && fo.extra.has("limit") &&
                         (fo.code != "FIT" || fo.extra.at("meas").as_num() < fo.extra.at("limit").as_num()) &&
                         dlg.contains(QString::number(fo.extra.at("meas").as_num(), 'f', 1)) &&
                         dlg.contains(QString::number(fo.extra.at("limit").as_num(), 'f', 1));
  const bool fail_ok = !fo.ok && fail_code && fail_nums && dlg.contains(QString::fromStdString(fo.code));
  const bool rec_still = doc_.runs.count(rr.id) &&
                         doc_.runs.at(rr.id).status == obrussa::RunStatus::verified;

  view_->resize(view_sz);
  view_->frameG10Grid();
  refreshStatus();
  QApplication::processEvents();
  const QString hud = hudText();
  const bool hud_ok = hud.contains(QString::fromUtf8("draft")) &&
                      hud.contains(QString::fromUtf8("stale")) &&
                      hud.contains(QString::fromUtf8("verified")) &&
                      hud.contains(QString::fromUtf8("failed"));

  QString line = QString::fromUtf8(
      "n_face=%1 rec=%2 body_hit=%3 port_hit=%4 port_on_body=%5 seg_hit=%6 "
      "body_on_port=%7 fail_code=%8 fail_dlg=%9")
                     .arg(n_face)
                     .arg(QString::fromStdString(rr.id))
                     .arg(body_hit, port_hit, port_on_body, seg_hit, body_on_port)
                     .arg(QString::fromStdString(fo.code), dlg.simplified());
  line += QString::fromUtf8(" hud=%1").arg(hud);
  const bool ok = body_ok && port_ok && port_not_as_body && body_not_port && seg_ok &&
                  seg_not_port && fail_ok && rec_still && hud_ok;
  return ok ? QStringLiteral("PROVED ") + line : QStringLiteral("FAIL ") + line;
}

size_t MainWindow::tessTriangles() const {
  size_t n = 0;
  for (auto& kv : doc_.tess) n += kv.second.idx.size() / 3;
  return n;
}

void MainWindow::hideSelected() {
  if (!view_ || view_->selectedId().isEmpty()) {
    hint(QString::fromUtf8("Select the items to hide."));
    return;
  }
  view_->hideSelected();
  refreshStatus();
}

void MainWindow::isolateSelected() {
  if (!view_ || view_->selectedId().isEmpty()) {
    hint(QString::fromUtf8("Select the items to isolate."));
    return;
  }
  view_->isolateSelected();
  refreshStatus();
}

void MainWindow::showAll() {
  if (view_) view_->showAll();
  refreshStatus();
}

void MainWindow::applyMm() {
  if (!mm_x_ || !mm_y_ || !mm_z_) return;
  bool ox = false, oy = false, oz = false;
  const obrussa::Vec3 p{mm_x_->text().toDouble(&ox), mm_y_->text().toDouble(&oy),
                      mm_z_->text().toDouble(&oz)};
  if (!ox || !oy || !oz) {
    hint(QString::fromUtf8("Enter X Y Z in mm as numbers."));
    return;
  }
  if (tool_ == Tool::Measure) {
    if (!meas_have_) {
      meas_have_ = true;
      meas_a_.clear();
      meas_p_ = p;
      if (view_) view_->setPreview({p});
      hint(QString::fromUtf8("Click the second target, or apply mm coordinates."));
      return;
    }
    onWorldClick(p, QString(), Qt::LeftButton);
    return;
  }
  if (tool_ == Tool::Place || tool_ == Tool::Move || tool_ == Tool::Port) {
    onWorldClick(p, QString(), Qt::LeftButton);
    return;
  }
  hint(QString::fromUtf8("Coordinates apply in place, move, port and measure modes."));
}

void MainWindow::undo() {
  cmd("Undo");
  resetToolState();
  refreshStatus();
}

void MainWindow::redo() {
  auto o = cmd("Redo");
  if (!o.ok) {
    hint(QString::fromUtf8("There is nothing to redo."));
    return;
  }
  resetToolState();
  refreshStatus();
}

void MainWindow::setCorridor(bool prefer) {
  if (!view_) return;
  const std::string id = view_->selectedId().toStdString();
  if (!doc_.instances.count(id) && !doc_.bodies.count(id)) {
    hint(QString::fromUtf8("Select the instance to set as a corridor."));
    return;
  }
  obrussa::Json j = obrussa::Json::obj();
  j.o["solid"] = obrussa::Json::str(id);
  j.o["prefer"] = obrussa::Json::boolean(prefer);
  j.o["scale"] = obrussa::Json::number(0.4);
  auto o = cmd("SetCorridor", j);
  if (!o.ok) {
    showCmdFail(o, QString::fromUtf8("Corridor failed"));
    return;
  }
  refreshStatus();
  hint(prefer ? QString::fromUtf8("Set as a preferred corridor.") : QString::fromUtf8("Set as a forbidden zone."));
}

void MainWindow::corridorPrefer() { setCorridor(true); }
void MainWindow::corridorForbid() { setCorridor(false); }

void MainWindow::showClash(const obrussa::CmdOut& o) {
  const int n = static_cast<int>(o.extra.at("n_clash").as_num());
  QString msg = QString::fromUtf8("%1 clashes (limit %2 mm)")
                    .arg(n)
                    .arg(o.extra.at("clearance").as_num(), 0, 'f', 1);
  if (o.extra.at("hits").kind == obrussa::Json::ARR) {
    int shown = 0;
    for (auto& h : o.extra.at("hits").a) {
      if (shown >= 8) break;
      msg += QString::fromUtf8("\n%1 ↔ %2  %3 mm")
                 .arg(entity_name(doc_, h.at("a").as_str()), entity_name(doc_, h.at("b").as_str()))
                 .arg(h.at("meas").as_num(), 0, 'f', 2);
      ++shown;
    }
  }
  if (n == 0)
    QMessageBox::information(this, QString::fromUtf8("Clash query"), msg);
  else
    QMessageBox::warning(this, QString::fromUtf8("Clash query"), msg);
}

void MainWindow::clashVsRest() {
  if (!view_) return;
  const std::string id = view_->selectedId().toStdString();
  if (id.empty() ||
      (!doc_.instances.count(id) && !doc_.runs.count(id))) {
    hint(QString::fromUtf8("Select the instance or run to compare."));
    return;
  }
  bool ok = false;
  double cl = QInputDialog::getDouble(this, QString::fromUtf8("Selection vs the rest"),
                                      QString::fromUtf8("Clearance limit (mm)"), 0, 0, 1e6, 1, &ok);
  if (!ok) return;
  auto o = cmd("ClashQuery", [&] {
    obrussa::Json j = obrussa::Json::obj();
    j.o["a"] = obrussa::Json::str(id);
    j.o["clearance"] = obrussa::Json::number(cl);
    return j;
  }());
  if (!o.ok)
    showCmdFail(o, QString::fromUtf8("Clash query failed"));
  else
    showClash(o);
}

void MainWindow::deleteSelected() {
  if (!view_) return;
  const std::string id = view_->selectedId().toStdString();
  if (id.empty()) {
    hint(QString::fromUtf8("Select the instance, port or run to delete."));
    return;
  }
  obrussa::Json j = obrussa::Json::obj();
  j.o["id"] = obrussa::Json::str(id);
  auto o = cmd("Delete", j);
  if (!o.ok) {
    showCmdFail(o, QString::fromUtf8("Delete failed"));
    return;
  }
  view_->clearSelection();
  refreshStatus();
  hint(QString::fromUtf8("Deleted."));
}

void MainWindow::commitSelected() {
  if (!view_) return;
  const std::string id = view_->selectedId().toStdString();
  auto it = doc_.runs.find(id);
  if (it == doc_.runs.end()) {
    hint(QString::fromUtf8("Select the draft run to commit."));
    return;
  }
  if (it->second.status != obrussa::RunStatus::draft) {
    hint(QString::fromUtf8("Only a draft run can be committed."));
    return;
  }
  obrussa::Json j = obrussa::Json::obj();
  j.o["run_id"] = obrussa::Json::str(id);
  auto o = cmd("CommitRun", j);
  if (!o.ok) {
    showCmdFail(o, QString::fromUtf8("Commit run failed"));
    refreshStatus();
    return;
  }
  refreshStatus();
  hint(QString::fromUtf8("Run committed."));
}

QString MainWindow::formatVerifiedCandidates(const obrussa::CmdOut& o) const {
  QStringList lines;
  lines << QString::fromUtf8("Only candidates that pass Verify are shown");
  const auto& c = o.extra.at("candidates");
  if (c.kind != obrussa::Json::ARR) return lines.join(QLatin1Char('\n'));
  for (size_t i = 0; i < c.a.size(); ++i) {
    lines << QString::fromUtf8("Candidate %1  segments %2  %3")
                 .arg(i + 1)
                 .arg(static_cast<int>(c.a[i].at("n_seg").as_num()))
                 .arg(QString::fromStdString(c.a[i].at("hash").as_str()));
  }
  if (c.a.empty())
    lines << QString::fromStdString(o.code.empty() ? "NO_PATH" : o.code);
  return lines.join(QLatin1Char('\n'));
}

void MainWindow::presentVerifiedCandidates(const obrussa::CmdOut& o) {
  const auto& c = o.extra.at("candidates");
  if (c.kind != obrussa::Json::ARR || c.a.empty()) return;
  auto polyline = [](const obrussa::Json& cand) {
    std::vector<obrussa::Vec3> pts;
    const auto& p = cand.at("pts");
    if (p.kind != obrussa::Json::ARR) return pts;
    for (auto& v : p.a) {
      if (v.kind != obrussa::Json::ARR || v.a.size() < 3) continue;
      pts.push_back({v.a[0].as_num(), v.a[1].as_num(), v.a[2].as_num()});
    }
    return pts;
  };
  if (view_) {
    view_->clearGhostPaths();
    for (size_t i = 0; i < c.a.size(); ++i) view_->setGhostPath(static_cast<int>(i), polyline(c.a[i]));
  }
  QDialog dlg(this);
  dlg.setWindowTitle(QString::fromUtf8("Candidate routes"));
  auto* lay = new QVBoxLayout(&dlg);
  auto* list = new QListWidget(&dlg);
  for (size_t i = 0; i < c.a.size(); ++i) {
    list->addItem(QString::fromUtf8("Candidate %1  segments %2")
                       .arg(i + 1)
                       .arg(static_cast<int>(c.a[i].at("n_seg").as_num())));
  }
  list->setCurrentRow(0);
  lay->addWidget(new QLabel(formatVerifiedCandidates(o), &dlg));
  lay->addWidget(list);
  auto* btns = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dlg);
  lay->addWidget(btns);
  QObject::connect(btns, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
  QObject::connect(btns, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
  QObject::connect(list, &QListWidget::currentRowChanged, this, [this, polyline, &c](int row) {
    if (!view_ || row < 0 || row >= static_cast<int>(c.a.size())) return;
    view_->clearGhostPaths();
    view_->setGhostPath(row, polyline(c.a[static_cast<size_t>(row)]));
  });
  const int rc = dlg.exec();
  if (view_) view_->clearGhostPaths();
  if (rc != QDialog::Accepted) return;
  const int idx = list->currentRow();
  if (idx <= 0) return;
  obrussa::Json j = obrussa::Json::obj();
  j.o["index"] = obrussa::Json::number(idx);
  auto p = cmd("RecommendPick", j);
  if (!p.ok) showCmdFail(p, QString::fromUtf8("Candidate selection failed"));
  refreshStatus();
}

void MainWindow::reverifySelected() {
  if (!view_) return;
  const std::string id = view_->selectedId().toStdString();
  auto it = doc_.runs.find(id);
  if (it == doc_.runs.end()) {
    hint(QString::fromUtf8("Select the run to reverify."));
    return;
  }
  obrussa::Json j = obrussa::Json::obj();
  j.o["run_id"] = obrussa::Json::str(id);
  auto o = cmd("Reverify", j);
  if (!o.ok) showCmdFail(o, QString::fromUtf8("Reverify failed"));
  else hint(QString::fromUtf8("Reverify: verified."));
  refreshStatus();
}
