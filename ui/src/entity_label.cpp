#include "entity_label.h"
#include <cmath>
#include <utility>

namespace {

QString short_id(const std::string& id) {
  return QString::fromStdString(id.size() > 4 ? id.substr(id.size() - 4) : id);
}

const obrussa::Corridor* corridor_of(const obrussa::Document& d, const obrussa::Instance& inst) {
  for (auto& kv : d.corridors)
    if (kv.second.solid_id == inst.id || kv.second.solid_id == inst.body_id) return &kv.second;
  return nullptr;
}

QString mm(double v) { return QString::number(std::lround(v)); }

}  // namespace

QString sys_label(obrussa::SystemKind k) {
  switch (k) {
    case obrussa::SystemKind::hv: return QString::fromUtf8("HV");
    case obrussa::SystemKind::fuel: return QString::fromUtf8("Fuel");
    case obrussa::SystemKind::water_waste: return QString::fromUtf8("Waste water");
    case obrussa::SystemKind::water_potable: return QString::fromUtf8("Water");
    case obrussa::SystemKind::lv_power: return QString::fromUtf8("LV power");
    case obrussa::SystemKind::lv_signal: return QString::fromUtf8("LV signal");
    case obrussa::SystemKind::air: return QString::fromUtf8("Air");
    case obrussa::SystemKind::other: return QString::fromUtf8("Other");
  }
  return QString::fromUtf8("Other");
}

QString sys_label(const std::string& sys) {
  obrussa::SystemKind k;
  if (obrussa::parse_system(sys, &k)) return sys_label(k);
  return QString::fromStdString(sys);
}

QString status_label(obrussa::RunStatus s) {
  switch (s) {
    case obrussa::RunStatus::draft: return QString::fromUtf8("draft");
    case obrussa::RunStatus::stale: return QString::fromUtf8("stale");
    case obrussa::RunStatus::verified: return QString::fromUtf8("verified");
    case obrussa::RunStatus::failed: return QString::fromUtf8("failed");
  }
  return QString::fromUtf8("draft");
}

QString status_label(const std::string& status) {
  obrussa::RunStatus s;
  if (obrussa::parse_status(status, &s)) return status_label(s);
  return QString::fromStdString(status);
}

QString entity_kind(const obrussa::Document& d, const std::string& id) {
  if (auto it = d.instances.find(id); it != d.instances.end()) {
    if (const auto* c = corridor_of(d, it->second))
      return c->prefer ? QString::fromUtf8("Preferred corridor") : QString::fromUtf8("Forbidden zone");
    auto b = d.bodies.find(it->second.body_id);
    if (b != d.bodies.end() && b->second.origin == obrussa::BodyOrigin::primitive)
      return b->second.cyl_r > 0 ? QString::fromUtf8("Cylinder") : QString::fromUtf8("Box");
    return QString::fromUtf8("Part");
  }
  if (d.ports.count(id)) return QString::fromUtf8("Port");
  if (d.runs.count(id)) return QString::fromUtf8("Run");
  if (d.segments.count(id)) return QString::fromUtf8("Segment");
  return {};
}

QString entity_name(const obrussa::Document& d, const std::string& id) {
  if (auto it = d.instances.find(id); it != d.instances.end()) {
    if (!it->second.name.empty()) return QString::fromStdString(it->second.name);
    return entity_kind(d, id) + QString::fromUtf8(" ·") + short_id(id);
  }
  if (auto it = d.ports.find(id); it != d.ports.end()) {
    if (!it->second.name.empty()) return QString::fromStdString(it->second.name);
    return sys_label(it->second.sys) + QString::fromUtf8(" port ·") + short_id(id);
  }
  if (auto it = d.runs.find(id); it != d.runs.end()) {
    const auto& r = it->second;
    const auto pa = d.ports.find(r.a_port), pb = d.ports.find(r.b_port);
    if (pa != d.ports.end() && pb != d.ports.end() && !pa->second.name.empty() &&
        !pb->second.name.empty())
      return sys_label(r.sys) + QString::fromUtf8(" run %1 → %2")
                                 .arg(QString::fromStdString(pa->second.name),
                                      QString::fromStdString(pb->second.name));
    return sys_label(r.sys) + QString::fromUtf8(" run ·") + short_id(id);
  }
  if (auto it = d.segments.find(id); it != d.segments.end())
    return entity_name(d, it->second.run_id) + QString::fromUtf8(" · segment %1").arg(it->second.i + 1);
  return QString::fromStdString(id);
}

QString entity_detail(const obrussa::Document& d, const std::string& id) {
  const QString name = entity_name(d, id);
  const QString sep = QString::fromUtf8(" · ");
  if (auto it = d.instances.find(id); it != d.instances.end()) {
    const obrussa::Aabb b = obrussa::instance_aabb(d, it->second);
    QString s = name + sep + entity_kind(d, id);
    if (b.mn.x <= b.mx.x)
      s += sep + QString::fromUtf8("%1×%2×%3 mm")
                     .arg(mm(b.mx.x - b.mn.x), mm(b.mx.y - b.mn.y), mm(b.mx.z - b.mn.z));
    return s;
  }
  if (auto it = d.ports.find(id); it != d.ports.end()) {
    QString s = name + sep + sys_label(it->second.sys) + QString::fromUtf8(" port");
    if (auto sp = d.specs.find(it->second.spec_id); sp != d.specs.end())
      s += sep + QString::fromUtf8("OD %1 mm").arg(sp->second.od_mm);
    bool used = false;
    for (auto& r : d.runs)
      if (r.second.a_port == id || r.second.b_port == id) used = true;
    s += sep + (used ? QString::fromUtf8("connected") : QString::fromUtf8("not connected"));
    return s;
  }
  if (auto it = d.runs.find(id); it != d.runs.end()) {
    QString s = name + sep + status_label(it->second.status);
    if (auto sp = d.specs.find(it->second.spec_id); sp != d.specs.end())
      s += sep + QString::fromUtf8("OD %1 mm").arg(sp->second.od_mm);
    return s;
  }
  return name;
}

QString code_label(const std::string& code) {
  static const std::pair<const char*, const char*> kTable[] = {
      {"NO_SUPPORT", "No tray or corridor in reach"},
      {"START_BLOCKED", "Blocked in front of the start port"},
      {"GOAL_BLOCKED", "Blocked in front of the end port"},
      {"NO_PATH", "No path found"},
      {"TIMEOUT", "Time limit exceeded"},
      {"CANCEL", "Cancelled"},
      {"VERIFY", "Verification failed"},
      {"C-CLASH", "Clash"},
      {"C-CLIP", "Support spacing"},
      {"C-SEP", "Redundancy separation"},
      {"C-FILL", "Tray fill"},
      {"C-BEND", "Bend radius"},
      {"C-STRAIGHT", "Straight length"},
      {"C-SLOPE", "Slope"},
      {"C-ZONE", "Forbidden zone"},
      {"C-ORTHO", "Pipe axis alignment"},
      {"C-ELBOW", "Elbow angle"},
      {"C-SPEC", "Spec"},
      // C-SEG is the clearance to another run (verifier cross_run_checks), C-SEP the distance between
      // the runs of one redundancy group, C-SEGMENTS the path's own count and joints (Round SD).
      {"C-SEG", "Clearance between runs"},
      {"C-SEGMENTS", "Segment continuity"},
      {"FIT", "Bend radius does not fit between the corners"},
  };
  for (auto& e : kTable)
    if (code == e.first) return QString::fromUtf8(e.second);
  return {};
}
