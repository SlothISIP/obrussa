#include "model_tree.h"
#include "entity_label.h"
#include <QColor>
#include <QFont>
#include <QHeaderView>
#include <QIcon>
#include <QPainter>
#include <QPixmap>
#include <QRegularExpression>
#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr int kIdRole = Qt::UserRole + 1;
// A 22×20×19 lattice is 8k boxes. A longer group is cut into rows of this many ("1–400", "401–800", …)
// whose entries are made when the row is opened, so every entity has a row and a rebuild stays cheap
// (Round SD; before, a group listed 400 and "… and N more" left the rest out of reach).
constexpr int kMaxChildren = 400;

QIcon dot_icon(const QColor& c) {
  QPixmap pm(14, 14);
  pm.fill(Qt::transparent);
  QPainter p(&pm);
  p.setRenderHint(QPainter::Antialiasing);
  p.setPen(QColor(40, 40, 44));
  p.setBrush(c);
  p.drawEllipse(QRectF(2, 2, 10, 10));
  return QIcon(pm);
}

// Repeated names are numbered on write ("Pipe support port side 1".."8"), and an imported STEP numbers
// its instances the same way. Group by the stem, or eight supports are eight rows to scroll past.
QString name_stem(const QString& n) {
  static const QRegularExpression tail(QStringLiteral("\\s+\\d+$"));
  QString s = n;
  s.remove(tail);
  return s.isEmpty() ? n : s;
}

QColor sys_color(obrussa::SystemKind k) {
  const auto c = obrussa::system_rgb(k);
  return QColor::fromRgbF(c[0], c[1], c[2]);
}

QColor status_color(obrussa::RunStatus s) {
  switch (s) {
    case obrussa::RunStatus::verified: return QColor(40, 140, 60);
    case obrussa::RunStatus::stale: return QColor(170, 130, 0);
    case obrussa::RunStatus::failed: return QColor(200, 50, 50);
    case obrussa::RunStatus::draft: break;
  }
  return QColor(110, 110, 110);
}

bool corridor_is(const obrussa::Document& d, const obrussa::Instance& inst, bool prefer) {
  for (auto& kv : d.corridors)
    if ((kv.second.solid_id == inst.id || kv.second.solid_id == inst.body_id) &&
        kv.second.prefer == prefer)
      return true;
  return false;
}

// Order-free: pulls rebuild the maps, so iteration order is not stable between them.
uint64_t entity_sig(const obrussa::Document& d) {
  const std::hash<std::string> h;
  uint64_t s = d.instances.size() * 1000003ull + d.ports.size() * 10007ull + d.runs.size() * 101ull +
               d.corridors.size();
  for (auto& kv : d.instances) s += h(kv.first) ^ (h(kv.second.name) << 1);
  for (auto& kv : d.ports) s += h(kv.first) ^ (h(kv.second.name) << 1);
  for (auto& kv : d.runs) s += h(kv.first) ^ (static_cast<uint64_t>(kv.second.status) << 3);
  for (auto& kv : d.corridors) s += h(kv.second.solid_id) ^ (kv.second.prefer ? 7u : 0u);
  return s;
}

}  // namespace

ModelTree::ModelTree(QWidget* parent) : QTreeWidget(parent) {
  setColumnCount(2);
  setHeaderLabels({QString::fromUtf8("Name"), QString::fromUtf8("Info")});
  header()->setStretchLastSection(false);
  header()->setSectionResizeMode(0, QHeaderView::Stretch);
  header()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
  setSelectionMode(QAbstractItemView::SingleSelection);
  setUniformRowHeights(true);
  connect(this, &QTreeWidget::itemSelectionChanged, this, [this] {
    if (quiet_) return;
    const auto sel = selectedItems();
    if (sel.isEmpty()) return;
    const QString id = sel.front()->data(0, kIdRole).toString();
    if (!id.isEmpty()) emit picked(id);
  });
  connect(this, &QTreeWidget::itemExpanded, this, [this](QTreeWidgetItem* it) { fill(it); });
  connect(this, &QTreeWidget::itemDoubleClicked, this, [this](QTreeWidgetItem* it, int) {
    const QString id = it ? it->data(0, kIdRole).toString() : QString();
    if (!id.isEmpty()) emit focusRequested(id);
  });
  // Group boxes are auto-tristate: ticking one re-ticks every child, and each child reports here.
  connect(this, &QTreeWidget::itemChanged, this, [this](QTreeWidgetItem* it, int col) {
    if (quiet_ || col != 0 || !it) return;
    const QString id = it->data(0, kIdRole).toString();
    if (!id.isEmpty()) emit visibilityChanged(id, it->checkState(0) != Qt::Unchecked);
    // A row of a long group not opened yet stands for its entries: ticking it (or its group) sets them all.
    auto lz = lazy_.find(it);
    if (lz != lazy_.end() && it->checkState(0) != Qt::PartiallyChecked)
      for (const std::string& e : lz->ids)
        emit visibilityChanged(QString::fromStdString(e), it->checkState(0) == Qt::Checked);
  });
}

QTreeWidgetItem* ModelTree::addLeaf(QTreeWidgetItem* parent, const std::string& id, Info info) {
  const obrussa::Document& d = *doc_;
  QString text;
  const auto po = d.ports.find(id);
  const auto ru = d.runs.find(id);
  if (info == Info::port_od && po != d.ports.end()) {
    auto sp = d.specs.find(po->second.spec_id);
    if (sp != d.specs.end()) text = QString::fromUtf8("OD %1").arg(sp->second.od_mm);
  } else if (info == Info::run_status && ru != d.runs.end()) {
    text = status_label(ru->second.status);
  }
  auto* it = new QTreeWidgetItem(parent);
  const QString qid = QString::fromStdString(id);
  it->setText(0, entity_name(d, id));
  it->setText(1, text);
  it->setToolTip(0, entity_detail(d, id) + QStringLiteral("\n") + qid);
  it->setData(0, kIdRole, qid);
  it->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
  it->setCheckState(0, hidden_ && hidden_(qid) ? Qt::Unchecked : Qt::Checked);
  if (info == Info::run_status && ru != d.runs.end()) it->setForeground(1, status_color(ru->second.status));
  items_.insert(qid, it);
  return it;
}

void ModelTree::fill(QTreeWidgetItem* row) {
  auto lz = lazy_.find(row);
  if (lz == lazy_.end()) return;
  const Lazy z = *lz;
  lazy_.erase(lz);
  const bool was = quiet_;
  quiet_ = true;
  for (const std::string& id : z.ids) {
    addLeaf(row, id, z.info);
    lazy_of_.remove(QString::fromStdString(id));
  }
  quiet_ = was;
}

void ModelTree::rebuild(const obrussa::Document& d) {
  QString keep;
  if (!selectedItems().isEmpty()) keep = selectedItems().front()->data(0, kIdRole).toString();
  clear();
  items_.clear();
  lazy_.clear();
  lazy_of_.clear();
  QFont bold = font();
  bold.setBold(true);

  auto group = [&](QTreeWidgetItem* parent, const QString& title, size_t n) {
    auto* g = parent ? new QTreeWidgetItem(parent) : new QTreeWidgetItem(this);
    g->setText(0, title);
    g->setText(1, QString::number(n));
    g->setFont(0, bold);
    g->setFlags(Qt::ItemIsEnabled | Qt::ItemIsUserCheckable | Qt::ItemIsAutoTristate);
    g->setCheckState(0, Qt::Checked);
    return g;
  };
  auto capped = [&](QTreeWidgetItem* parent, const std::vector<std::string>& ids, Info info) {
    const size_t n = ids.size();
    if (n <= static_cast<size_t>(kMaxChildren)) {
      for (const std::string& id : ids) addLeaf(parent, id, info);
      return;
    }
    for (size_t k = 0; k < n; k += kMaxChildren) {
      const size_t e = std::min(n, k + kMaxChildren);
      auto* row = group(parent, QString::fromUtf8("%1–%2").arg(k + 1).arg(e), e - k);
      row->setFont(0, font());
      row->setChildIndicatorPolicy(QTreeWidgetItem::ShowIndicator);
      Lazy z{std::vector<std::string>(ids.begin() + static_cast<std::ptrdiff_t>(k),
                                      ids.begin() + static_cast<std::ptrdiff_t>(e)),
             info};
      for (const std::string& id : z.ids) lazy_of_.insert(QString::fromStdString(id), row);
      lazy_.insert(row, std::move(z));
    }
  };
  const Info no_info = Info::none;

  // Parts by name: same-named parts ("Wheel" ×4) share a sub-group.
  std::map<QString, std::vector<std::string>> parts;
  std::vector<std::string> trays, zones;
  for (auto& kv : d.instances) {
    if (corridor_is(d, kv.second, true))
      trays.push_back(kv.first);
    else if (corridor_is(d, kv.second, false))
      zones.push_back(kv.first);
    else
      parts[kv.second.name.empty() ? entity_kind(d, kv.first)
                                   : name_stem(QString::fromStdString(kv.second.name))]
          .push_back(kv.first);
  }
  auto by_name = [&](std::vector<std::string>* ids) {
    std::sort(ids->begin(), ids->end(), [&](const std::string& a, const std::string& b) {
      const QString na = entity_name(d, a), nb = entity_name(d, b);
      return na == nb ? a < b : na < nb;
    });
  };
  if (!d.instances.empty() && d.instances.size() > trays.size() + zones.size()) {
    auto* g = group(nullptr, QString::fromUtf8("Parts"), d.instances.size() - trays.size() - zones.size());
    for (auto& kv : parts) {
      std::sort(kv.second.begin(), kv.second.end());
      if (kv.second.size() == 1) {
        addLeaf(g, kv.second.front(), Info::none);
        continue;
      }
      auto* sub = group(g, kv.first, kv.second.size());
      sub->setFont(0, font());
      capped(sub, kv.second, no_info);
    }
    g->setExpanded(parts.size() <= 60);
  }
  if (!trays.empty()) {
    by_name(&trays);
    auto* g = group(nullptr, QString::fromUtf8("Trays and corridors"), trays.size());
    g->setIcon(0, dot_icon(QColor(115, 189, 140)));
    capped(g, trays, no_info);
    g->setExpanded(true);
  }
  if (!zones.empty()) {
    by_name(&zones);
    auto* g = group(nullptr, QString::fromUtf8("Forbidden zones"), zones.size());
    g->setIcon(0, dot_icon(QColor(230, 77, 77)));
    capped(g, zones, no_info);
    g->setExpanded(true);
  }

  // Ports and runs by system, in routing-queue order.
  auto by_sys = [](const std::vector<std::pair<obrussa::SystemKind, std::string>>& v) {
    std::map<int, std::pair<obrussa::SystemKind, std::vector<std::string>>> m;
    for (auto& e : v) {
      auto& slot = m[obrussa::system_route_rank(e.first) * 16 + static_cast<int>(e.first)];
      slot.first = e.first;
      slot.second.push_back(e.second);
    }
    return m;
  };
  if (!d.ports.empty()) {
    std::vector<std::pair<obrussa::SystemKind, std::string>> v;
    for (auto& kv : d.ports) v.push_back({kv.second.sys, kv.first});
    auto* g = group(nullptr, QString::fromUtf8("Ports"), d.ports.size());
    for (auto& kv : by_sys(v)) {
      auto ids = kv.second.second;
      by_name(&ids);
      auto* sub = group(g, sys_label(kv.second.first), ids.size());
      sub->setIcon(0, dot_icon(sys_color(kv.second.first)));
      capped(sub, ids, Info::port_od);
      sub->setExpanded(true);
    }
    g->setExpanded(true);
  }
  if (!d.runs.empty()) {
    std::vector<std::pair<obrussa::SystemKind, std::string>> v;
    for (auto& kv : d.runs) v.push_back({kv.second.sys, kv.first});
    auto* g = group(nullptr, QString::fromUtf8("Runs"), d.runs.size());
    for (auto& kv : by_sys(v)) {
      auto ids = kv.second.second;
      by_name(&ids);
      auto* sub = group(g, sys_label(kv.second.first), ids.size());
      sub->setIcon(0, dot_icon(sys_color(kv.second.first)));
      capped(sub, ids, Info::run_status);
      sub->setExpanded(true);
    }
    g->setExpanded(true);
  }
  if (auto* it = items_.value(keep)) it->setSelected(true);
}

void ModelTree::sync(const obrussa::Document& d, const std::function<bool(const QString&)>& hidden) {
  quiet_ = true;
  doc_ = &d;
  hidden_ = hidden;
  const uint64_t s = entity_sig(d);
  if (s != sig_) {
    sig_ = s;
    rebuild(d);
  }
  for (auto it = items_.begin(); it != items_.end(); ++it) {
    const Qt::CheckState want = hidden(it.key()) ? Qt::Unchecked : Qt::Checked;
    if (it.value()->checkState(0) != want) it.value()->setCheckState(0, want);
  }
  for (auto it = lazy_.begin(); it != lazy_.end(); ++it) {
    size_t n_hid = 0;
    for (const std::string& id : it.value().ids) n_hid += hidden(QString::fromStdString(id)) ? 1 : 0;
    const Qt::CheckState want = n_hid == 0                      ? Qt::Checked
                                : n_hid == it.value().ids.size() ? Qt::Unchecked
                                                                 : Qt::PartiallyChecked;
    if (it.key()->checkState(0) != want) it.key()->setCheckState(0, want);
  }
  quiet_ = false;
}

void ModelTree::selectId(const QString& id) {
  quiet_ = true;
  clearSelection();
  // An entity in a row not opened yet: open it, so a part picked in the view is found here too.
  if (!items_.contains(id))
    if (QTreeWidgetItem* row = lazy_of_.value(id)) {
      fill(row);
      for (QTreeWidgetItem* p = row; p; p = p->parent()) p->setExpanded(true);
    }
  if (auto* it = items_.value(id)) {
    setCurrentItem(it);
    it->setSelected(true);
    scrollToItem(it);
  }
  quiet_ = false;
}
