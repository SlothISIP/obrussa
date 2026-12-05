#pragma once
#include <QHash>
#include <QString>
#include <QTreeWidget>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "obrussa/document.h"

// Left dock: what is in the document, by kind and system, with names instead of ids.
// Read-only view of the pulled Document; picking and hiding go through signals.
class ModelTree : public QTreeWidget {
  Q_OBJECT
 public:
  explicit ModelTree(QWidget* parent = nullptr);
  // Rebuilds when the entity set or run statuses changed; otherwise only refreshes check marks.
  void sync(const obrussa::Document& d, const std::function<bool(const QString&)>& hidden);
  // Follows the viewport's selection without echoing it back.
  void selectId(const QString& id);

 signals:
  void picked(const QString& id);
  void focusRequested(const QString& id);
  void visibilityChanged(const QString& id, bool visible);

 private:
  enum class Info { none, port_od, run_status };  // the second column of an entity's row
  // A row of a long group whose entries are made when it opens (kMaxChildren, Round SD).
  struct Lazy {
    std::vector<std::string> ids;
    Info info = Info::none;
  };
  void rebuild(const obrussa::Document& d);
  QTreeWidgetItem* addLeaf(QTreeWidgetItem* parent, const std::string& id, Info info);
  void fill(QTreeWidgetItem* row);
  QHash<QString, QTreeWidgetItem*> items_;
  QHash<QTreeWidgetItem*, Lazy> lazy_;
  QHash<QString, QTreeWidgetItem*> lazy_of_;  // id -> its unopened row
  const obrussa::Document* doc_ = nullptr;      // the window's document, the one sync last saw
  std::function<bool(const QString&)> hidden_;
  uint64_t sig_ = 0;
  bool quiet_ = false;
};
