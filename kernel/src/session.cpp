#include "obrussa/session.h"
#include "obrussa/clip_bound.h"
#include "obrussa/demo_ui.h"
#include "obrussa/geom.h"
#include "obrussa/occ_bridge.h"
#include "obrussa/pipenet.h"
#include "obrussa/ranker.h"
#include "obrussa/snap.h"
#include "obrussa/solver.h"
#include "obrussa/construct.h"
#include "obrussa/store.h"
#include "obrussa/traynet.h"
#include "obrussa/ulid.h"
#include "obrussa/verifier.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <unordered_set>
#include <utility>

namespace obrussa {

std::vector<Aabb> usable_tray_aabbs(const Document& d, const RulePack& pack, const Spec& spec) {
  const double limit = spec.fill_max < 1.0 ? spec.fill_max : pack.tray_fill_max;
  const double need = cable_area(spec);
  const double eps = pack.eps_mm;
  std::vector<Aabb> trays;
  for (auto& kv : d.instances) {
    if (!is_prefer_corridor(d, kv.second)) continue;
    auto bit = d.bodies.find(kv.second.body_id);
    if (bit == d.bodies.end()) continue;
    const double A = tray_area(bit->second);
    if (A <= 0 || need / A > limit + eps) continue;
    Aabb box = instance_aabb(d, kv.second);
    if (!box.valid()) continue;
    trays.push_back(box);
  }
  return trays;
}

Json vec3_json(Vec3 p) {
  return Json::arr({Json::number(p.x), Json::number(p.y), Json::number(p.z)});
}

Vec3 vec3_from_json(const Json& j) {
  if (j.kind != Json::ARR || j.a.size() < 3) return {};
  return {j.a[0].as_num(), j.a[1].as_num(), j.a[2].as_num()};
}

void fill_via_geom(Json* row, Vec3 pA, Vec3 pB, Vec3 s0, Vec3 s1, Vec3 va, Vec3 vb, double r_min,
                   bool taken) {
  const Vec3 pts[6] = {pA, s0, va, vb, s1, pB};
  Json legs = Json::arr();
  for (int i = 0; i < 5; ++i) legs.a.push_back(Json::number((pts[i + 1] - pts[i]).length()));
  row->o["via_legs"] = std::move(legs);
  std::vector<double> T(6, 0);
  Json tj = Json::arr();
  for (int i = 1; i < 5; ++i) {
    Vec3 u = pts[i] - pts[i - 1];
    Vec3 v = pts[i + 1] - pts[i];
    if (u.length2() < 1e-16 || v.length2() < 1e-16) {
      tj.a.push_back(Json::number(0));
      continue;
    }
    const double ang = std::acos(clampd(u.normalized().dot(v.normalized()), -1, 1));
    if (ang < 0.02) {
      tj.a.push_back(Json::number(0));
      continue;
    }
    const double Lc = std::min(r_min, ang * r_min);
    T[static_cast<size_t>(i)] = cornu_T(r_min, Lc, ang);
    tj.a.push_back(Json::number(T[static_cast<size_t>(i)]));
  }
  row->o["via_T"] = std::move(tj);
  int overflow = -1;
  for (int e = 0; e < 5; ++e) {
    const double L = (pts[e + 1] - pts[e]).length();
    if (T[static_cast<size_t>(e)] + T[static_cast<size_t>(e + 1)] > L * 0.999) {
      overflow = e;
      break;
    }
  }
  row->o["via_overflow"] = Json::number(static_cast<double>(overflow));
  row->o["via_taken"] = Json::boolean(taken);
}

double clip_port_bound_mm(const Document& d, const RulePack& pack, const Spec& spec, Vec3 p,
                          Vec3 ax, int mode) {
  const auto trays = usable_tray_aabbs(d, pack, spec);
  if (trays.empty()) return 1e300;
  const double end = pack.clip_end_mm;
  const Vec3 axis = ax.normalized();
  const double Ls = std::max(2.0 * spec.od_mm + spec.r_min_mm, 10.0);
  const double step = std::max(spec.od_mm * 2, 8.0);
  auto one = [&](Vec3 o) {
    double best = 1e300;
    if (mode == 0) {
      for (const auto& box : trays) best = std::min(best, segment_aabb_dist(p, p, box) - end);
      return best;
    }
    const Vec3 w = axis * Ls + o;
    const double Lstub = w.length();
    for (const auto& box : trays) {
      double v;
      if (Lstub >= end) {
        const Vec3 e = Lstub > 0 ? p + w * (end / Lstub) : p;
        v = segment_aabb_dist(e, e, box);
      } else {
        const Vec3 e = p + w;
        v = std::max(0.0, segment_aabb_dist(e, e, box) - (end - Lstub));
      }
      best = std::min(best, v);
    }
    return best;
  };
  if (mode == 0) return one({0, 0, 0});
  const std::vector<Vec3> offs =
      mode == 1 ? std::vector<Vec3>{{0, 0, 0}} : port_resample_offsets(axis, step, 0);
  double best = 1e300;
  for (const auto& o : offs) best = std::min(best, one(o));
  return best;
}

namespace {

std::recursive_mutex g_doc_write_mu;

int n_prefer_trays(const Document& d) {
  int n = 0;
  for (auto& kv : d.instances)
    if (is_prefer_corridor(d, kv.second)) ++n;
  return n;
}

bool spec_has_usable_tray(const Document& d, const RulePack& pack, const Spec& spec) {
  const double limit = spec.fill_max < 1.0 ? spec.fill_max : pack.tray_fill_max;
  const double need = cable_area(spec);
  const double eps = pack.eps_mm;
  for (auto& kv : d.instances) {
    if (!is_prefer_corridor(d, kv.second)) continue;
    auto bit = d.bodies.find(kv.second.body_id);
    if (bit == d.bodies.end()) continue;
    const double A = tray_area(bit->second);
    if (A > 0 && need / A <= limit + eps) return true;
  }
  return false;
}

const char* tray_kind_of(Vec3 sz) {
  auto near = [](double a, double b) { return std::abs(a - b) < 0.5; };
  if (near(sz.x, 480) && near(sz.y, 80) && near(sz.z, 80)) return "air_tray";
  if (near(sz.y, 40) && near(sz.z, 40)) return "slab";
  return "other";
}

Vec3 point_at_s(const std::vector<Segment>& segs, double s) {
  double acc = 0;
  for (size_t i = 0; i < segs.size(); ++i) {
    const Vec3 dir = segs[i].b - segs[i].a;
    const double L = dir.length();
    if (acc + L >= s - 1e-12 || i + 1 == segs.size()) {
      const double t = L > 0 ? (s - acc) / L : 0;
      return segs[i].a + dir * clampd(t, 0, 1);
    }
    acc += L;
  }
  return {};
}

Json clip_in_tray_detail(const Document& d, const RulePack& pack, const Spec& spec,
                         const std::vector<Segment>& segs) {
  Vec3 wa, wb;
  double s0 = 0, s1 = 0;
  const double L_max = clip_unsupported_mm(d, pack, spec, segs, &wa, &wb, &s0, &s1);
  const double path_L = path_length_mm(segs);
  const Vec3 mid = point_at_s(segs, 0.5 * (s0 + s1));
  // same ds=10 sampling as path_in_prefer_tray
  const double ds = 10;
  std::vector<std::pair<Vec3, double>> samples;
  {
    double s = 0;
    for (auto& seg : segs) {
      Vec3 dir = seg.b - seg.a;
      double L = dir.length();
      if (L < kEpsGeom) continue;
      int n = std::max(1, static_cast<int>(std::ceil(L / ds)));
      for (int i = 0; i < n; ++i) {
        double t = i / static_cast<double>(n);
        samples.push_back({seg.a + dir * t, s + t * L});
      }
      s += L;
    }
    if (!segs.empty()) samples.push_back({segs.back().b, s});
  }
  Json trays = Json::arr();
  std::string near_id, near_kind;
  double near_dist = 1e300;
  for (auto& kv : d.instances) {
    if (!is_prefer_corridor(d, kv.second)) continue;
    auto bit = d.bodies.find(kv.second.body_id);
    if (bit == d.bodies.end()) continue;
    const Vec3 sz = bit->second.box_size;
    const char* kind = tray_kind_of(sz);
    double overlap = 0;
    for (auto& sm : samples)
      if (brep_contains_point(d, kv.second, sm.first)) overlap += ds;
    const double dist = segment_aabb_dist(mid, mid, instance_aabb(d, kv.second));
    if (dist < near_dist) {
      near_dist = dist;
      near_id = kv.first;
      near_kind = kind;
    }
    if (overlap <= 0) continue;
    Json t = Json::obj();
    t.o["id"] = Json::str(kv.first);
    t.o["kind"] = Json::str(kind);
    t.o["size"] = Json::arr({Json::number(sz.x), Json::number(sz.y), Json::number(sz.z)});
    t.o["overlap_mm"] = Json::number(overlap);
    trays.a.push_back(std::move(t));
  }
  Json j = Json::obj();
  j.o["path_L"] = Json::number(path_L);
  j.o["worst_L"] = Json::number(L_max);
  j.o["worst_a"] = Json::arr({Json::number(wa.x), Json::number(wa.y), Json::number(wa.z)});
  j.o["worst_b"] = Json::arr({Json::number(wb.x), Json::number(wb.y), Json::number(wb.z)});
  j.o["worst_s0"] = Json::number(s0);
  j.o["worst_s1"] = Json::number(s1);
  j.o["s0_frac"] = Json::number(path_L > 0 ? s0 / path_L : 0);
  j.o["trays"] = std::move(trays);
  j.o["nearest_id"] = Json::str(near_id);
  j.o["nearest_kind"] = Json::str(near_kind);
  j.o["nearest_dist_mm"] = Json::number(near_dist >= 1e300 ? 0 : near_dist);
  return j;
}

void stale_all_runs(Document* d);

void fill_verify_fail(CmdOut* o, const Check& c) {
  o->code = c.id;
  o->error = format_fail(c.id, c.meas, c.limit);
  o->extra.o["meas"] = Json::number(c.meas);
  o->extra.o["limit"] = Json::number(c.limit);
}

Json path_score_json(const std::vector<Segment>& segs, const RulePack& pack) {
  Json j = Json::obj();
  j.o["length_mm"] = Json::number(path_true_length_mm(segs));
  j.o["bends"] = Json::number(path_bend_count(segs));
  j.o["score"] = Json::number(path_score(segs, pack));
  return j;
}

double tess_defl(const RulePack& pack) {
  double c = pack.min_positive_clearance();
  return pack.tess_deflection(c > 0 ? c : 1e9);
}

uint64_t xs64(uint64_t* s) {
  uint64_t x = *s;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return *s = x;
}

uint64_t rng_init(uint64_t seed) {
  uint64_t s = seed ^ 0x9E3779B97F4A7C15ULL;
  return s ? s : 1;
}

// One corpus tray of gen_ver 2 (gen_scene). attempt 0 is the v1 spot; -1 means no draw found a
// clear slice.
struct GenTray {
  int attempt = -1;
  bool drop = true;
  bool full = false;  // clear over the whole v1 length: gen_scene keeps the v1 box
  double y = 0, z = 0, x0 = 0, x1 = 0;
  Aabb box() const {
    Aabb b;
    b.expand(Vec3{x0, y - 20, z - 20});
    b.expand(Vec3{x1, y + 20, z + 20});
    return b;
  }
};

// Longest run of X slices at (y, z) whose whole 40x40 section is clear of equipment. A slice
// asks 5x5 points (10 mm pitch) at 5 mm steps with a 7.5 mm ball, which reaches every point of
// the slab between samples, plus 2 mm of clearance: a clear run is clear as a solid.
// Returns x1 < x0 when no slice is clear.
std::pair<double, double> clear_run_x(const Document& d, double eps, double x_lo, double x_hi,
                                      double y, double z) {
  const double step = 5.0, rad = 7.5 + 2.0;
  const int n = static_cast<int>(std::ceil((x_hi - x_lo) / step)) + 1;
  double b0 = 0, b1 = -1, r0 = 0;
  bool run = false;
  for (int k = 0; k < n; ++k) {
    const double x = k + 1 == n ? x_hi : x_lo + step * k;
    bool clear = true;
    for (int i = 0; i < 5 && clear; ++i)
      for (int j = 0; j < 5 && clear; ++j)
        clear = !equip_hits_point(d, Vec3{x, y - 20 + 10.0 * i, z - 20 + 10.0 * j}, rad, eps);
    if (!clear) {
      run = false;
      continue;
    }
    if (!run) r0 = x;
    run = true;
    if (x - r0 > b1 - b0) {
      b0 = r0;
      b1 = x;
    }
  }
  return {b0, b1};
}

// Keeps a gen_ver 2 tray out of the equipment: a tray inside an engine is no support, since the
// verifier exempts prefer solids from C-CLASH only (docs/orders/c-clip-island-order.md §2). The v1 spot
// comes first; a clear run shorter than need redraws (y, z) from the tray's own stream, up to 32
// times, so the main stream and every v1 tray that was already clear stay put. A tray shrinks to
// one run and never splits. After the draws the longest run wins if it reaches 120 mm (3 x 40,
// the least prefer_axis_of reads as a tray); otherwise the tray is dropped.
GenTray place_gen_tray(const Document& d, double eps, const Aabb& w, double y, double z,
                       const std::vector<Aabb>& placed, uint64_t sub) {
  const double x_lo = w.mn.x - 40, x_hi = w.mx.x + 40;
  const double need = std::max(120.0, std::min(800.0, 0.5 * w.size().x));
  GenTray best;
  for (int k = 0; k <= 32; ++k) {
    if (k > 0) {
      y = w.mn.y + 80 + (xs64(&sub) % 1000) * 0.001 * std::max(1.0, w.size().y - 160);
      z = w.mn.z + 40 + (xs64(&sub) % 1000) * 0.001 * std::max(1.0, w.size().z - 80);
    }
    const auto [x0, x1] = clear_run_x(d, eps, x_lo, x_hi, y, z);
    if (x1 < x0) continue;
    GenTray g;
    g.attempt = k;
    g.drop = false;
    g.full = x0 == x_lo && x1 == x_hi;
    g.y = y;
    g.z = z;
    g.x0 = x0;
    g.x1 = x1;
    const Aabb b = g.box();
    bool hit = false;
    for (const Aabb& p : placed)
      hit = hit || (b.mn.x < p.mx.x && p.mn.x < b.mx.x && b.mn.y < p.mx.y && p.mn.y < b.mx.y &&
                    b.mn.z < p.mx.z && p.mn.z < b.mx.z);
    if (hit) continue;
    if (x1 - x0 >= need) return g;
    if (best.attempt < 0 || x1 - x0 > best.x1 - best.x0) best = g;
  }
  if (best.x1 - best.x0 < 120) best.drop = true;
  return best;
}

Json gen_tray_json(const GenTray& g) {
  Json j = Json::obj();
  j.o["attempt"] = Json::number(g.attempt);
  j.o["drop"] = Json::boolean(g.drop);
  j.o["full"] = Json::boolean(g.full);
  j.o["y"] = Json::number(g.y);
  j.o["z"] = Json::number(g.z);
  j.o["x0"] = Json::number(g.x0);
  j.o["x1"] = Json::number(g.x1);
  return j;
}

double median_of(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  if (n % 2) return v[n / 2];
  return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double axis_get(Vec3 v, int i) { return i == 0 ? v.x : i == 1 ? v.y : v.z; }

Vec3 axis_add(Vec3 v, int i, double t) {
  if (i == 0) v.x += t;
  else if (i == 1) v.y += t;
  else v.z += t;
  return v;
}

CmdOut reject_scale() {
  CmdOut o;
  o.ok = false;
  o.code = "SCALE";
  o.error = "det(R)≈1 required; no scale";
  return o;
}

std::string iso8601_now() {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
#ifdef _WIN32
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buf;
}

Json fails_json(const std::vector<FailReport>& fs) {
  Json a = Json::arr();
  for (auto& f : fs) {
    Json e = Json::obj();
    e.o["entity"] = Json::str(f.entity);
    e.o["code"] = Json::str(f.code);
    e.o["message"] = Json::str(f.message);
    a.a.push_back(std::move(e));
  }
  return a;
}

std::string verify_fail_code(const VerifyResult& vr) {
  for (auto& c : vr.checks)
    if (!c.pass) {
      if (c.detail == "EXTREMA_TIMEOUT") return "VERIFY_TIMEOUT";
      if (c.id.size() > 2 && c.id[0] == 'C' && c.id[1] == '-')
        return std::string("VERIFY_") + c.id.substr(2);
      return std::string("VERIFY_") + c.id;
    }
  return "VERIFY";
}

void commit_journal(Session* s, const std::string& name, const Json& undo, const Json& redo,
                    std::unordered_map<std::string, std::string> brep = {}) {
  JournalEntry e;
  // A restored document may have an older counter than either retained history stack.
  for (const auto& entry : s->undo_stack)
    s->doc.journal_seq = std::max(s->doc.journal_seq, entry.seq);
  for (const auto& entry : s->redo_stack)
    s->doc.journal_seq = std::max(s->doc.journal_seq, entry.seq);
  e.seq = ++s->doc.journal_seq;
  e.cmd_name = name;
  e.payload = dump_json(redo);
  e.inverse = dump_json(undo);
  e.brep = std::move(brep);
  s->undo_stack.push_back(std::move(e));
  s->redo_stack.clear();
}

Json op_erase(std::vector<std::string> ids) {
  Json o = Json::obj();
  o.o["op"] = Json::str("erase");
  Json a = Json::arr();
  for (auto& id : ids) a.a.push_back(Json::str(id));
  o.o["ids"] = std::move(a);
  return o;
}

Json op_restore(const Json& docj) {
  Json o = Json::obj();
  o.o["op"] = Json::str("restore");
  o.o["doc"] = docj;
  return o;
}

Json op_move(const std::string& id, const Xform& xf) {
  Json o = Json::obj();
  o.o["op"] = Json::str("move");
  o.o["id"] = Json::str(id);
  Json r = Json::arr();
  for (double v : xf.r) r.a.push_back(Json::number(v));
  Json x = Json::obj();
  x.o["r"] = std::move(r);
  x.o["t"] = Json::arr({Json::number(xf.t.x), Json::number(xf.t.y), Json::number(xf.t.z)});
  o.o["xform"] = std::move(x);
  return o;
}

Json op_pack(const std::string& id, const std::string& hash, const std::string& path) {
  Json o = Json::obj();
  o.o["op"] = Json::str("pack");
  o.o["id"] = Json::str(id);
  o.o["hash"] = Json::str(hash);
  o.o["path"] = Json::str(path);
  return o;
}

Json op_new() {
  Json o = Json::obj();
  o.o["op"] = Json::str("new");
  return o;
}

void erase_id(Document* d, const std::string& id) {
  if (!d) return;
  if (d->runs.count(id)) {
    std::vector<std::string> kill;
    for (auto& kv : d->segments)
      if (kv.second.run_id == id) kill.push_back(kv.first);
    for (auto& k : kill) d->segments.erase(k);
  }
  d->bodies.erase(id);
  d->instances.erase(id);
  d->ports.erase(id);
  d->specs.erase(id);
  d->runs.erase(id);
  d->segments.erase(id);
  d->corridors.erase(id);
  d->tess.erase(id);
  d->brep.erase(id);
}

Document slice_ids(const Document& d, const std::vector<std::string>& ids) {
  Document p;
  p.schema_ver = d.schema_ver;
  p.units = d.units;
  p.rule_pack_id = d.rule_pack_id;
  p.rule_pack_hash = d.rule_pack_hash;
  std::unordered_set<std::string> want(ids.begin(), ids.end());
  for (auto& id : ids) {
    if (d.instances.count(id)) want.insert(d.instances.at(id).body_id);
    if (d.runs.count(id)) {
      for (auto& kv : d.segments)
        if (kv.second.run_id == id) want.insert(kv.first);
    }
  }
  for (auto& id : want) {
    if (d.bodies.count(id)) p.bodies[id] = d.bodies.at(id);
    if (d.instances.count(id)) p.instances[id] = d.instances.at(id);
    if (d.ports.count(id)) p.ports[id] = d.ports.at(id);
    if (d.specs.count(id)) p.specs[id] = d.specs.at(id);
    if (d.runs.count(id)) p.runs[id] = d.runs.at(id);
    if (d.segments.count(id)) p.segments[id] = d.segments.at(id);
    if (d.corridors.count(id)) p.corridors[id] = d.corridors.at(id);
    if (d.brep.count(id)) p.brep[id] = d.brep.at(id);
  }
  return p;
}

void merge_doc(Document* d, const Document& p) {
  if (!d) return;
  for (auto& kv : p.bodies) d->bodies[kv.first] = kv.second;
  for (auto& kv : p.instances) d->instances[kv.first] = kv.second;
  for (auto& kv : p.ports) d->ports[kv.first] = kv.second;
  for (auto& kv : p.specs) d->specs[kv.first] = kv.second;
  for (auto& kv : p.runs) d->runs[kv.first] = kv.second;
  for (auto& kv : p.segments) d->segments[kv.first] = kv.second;
  for (auto& kv : p.corridors) d->corridors[kv.first] = kv.second;
  for (auto& kv : p.brep) d->brep[kv.first] = kv.second;
}

Xform xf_from_op(const Json& j) {
  Xform x;
  const Json& r = j.at("r");
  if (r.kind == Json::ARR) {
    for (size_t i = 0; i < 9 && i < r.a.size(); ++i) x.r[i] = r.a[i].as_num(x.r[i]);
  }
  const Json& t = j.at("t");
  if (t.kind == Json::ARR && t.a.size() >= 3)
    x.t = {t.a[0].as_num(), t.a[1].as_num(), t.a[2].as_num()};
  return x;
}

void apply_op(Session* s, const Json& op, const std::unordered_map<std::string, std::string>& brep) {
  auto kind = op.at("op").as_str();
  if (kind == "erase") {
    if (op.at("ids").kind == Json::ARR)
      for (auto& e : op.at("ids").a) erase_id(&s->doc, e.as_str());
    return;
  }
  if (kind == "restore") {
    std::string err;
    Document part = Document::from_json(op.at("doc"), &err);
    merge_doc(&s->doc, part);
    for (auto& kv : brep) s->doc.brep[kv.first] = kv.second;
    return;
  }
  if (kind == "move") {
    auto id = op.at("id").as_str();
    auto it = s->doc.instances.find(id);
    if (it == s->doc.instances.end()) return;
    it->second.xform = xf_from_op(op.at("xform"));
    stale_all_runs(&s->doc);
    return;
  }
  if (kind == "pack") {
    std::string err;
    auto path = op.at("path").as_str();
    if (!path.empty()) s->load_pack_file(path, &err);
    s->doc.rule_pack_id = op.at("id").as_str(s->pack.id);
    s->doc.rule_pack_hash = op.at("hash").as_str(s->pack.hash);
    stale_all_runs(&s->doc);
    return;
  }
  if (kind == "corridor") {
    auto id = op.at("id").as_str();
    if (op.at("drop").as_bool(false)) {
      s->doc.corridors.erase(id);
      return;
    }
    Corridor c;
    c.id = id;
    c.solid_id = op.at("solid").as_str();
    c.prefer = op.at("prefer").as_bool(true);
    c.cost_scale = op.at("scale").as_num(0.4);
    s->doc.corridors[id] = c;
    return;
  }
  if (kind == "new") {
    const auto journal_seq = s->doc.journal_seq;
    s->doc = Document{};
    s->doc.journal_seq = journal_seq;
    s->doc.rule_pack_id = s->pack.id;
    s->doc.rule_pack_hash = s->pack.hash;
    s->doc.created = iso8601_now();
    return;
  }
  if (kind == "status") {
    auto id = op.at("id").as_str();
    auto it = s->doc.runs.find(id);
    if (it != s->doc.runs.end()) parse_status(op.at("status").as_str("draft"), &it->second.status);
    return;
  }
  if (kind == "run_fields") {
    if (op.at("runs").kind != Json::ARR) return;
    for (auto& e : op.at("runs").a) {
      auto id = e.at("id").as_str();
      auto it = s->doc.runs.find(id);
      if (it == s->doc.runs.end()) continue;
      it->second.redundancy_group = e.at("group").as_str();
      parse_status(e.at("status").as_str(status_name(it->second.status)), &it->second.status);
    }
  }
}

std::unordered_map<std::string, std::string> slice_brep(const Document& d,
                                                        const std::vector<std::string>& ids) {
  std::unordered_map<std::string, std::string> out;
  Document sl = slice_ids(d, ids);
  out = sl.brep;
  return out;
}

void journal_created(Session* s, const std::string& name, const std::vector<std::string>& ids) {
  auto sl = slice_ids(s->doc, ids);
  commit_journal(s, name, op_erase(ids), op_restore(sl.to_json()), sl.brep);
}

void attach_segs(Document* d, Run* run, std::vector<Segment> segs) {
  std::vector<std::string> kill;
  for (auto& kv : d->segments)
    if (kv.second.run_id == run->id) kill.push_back(kv.first);
  for (auto& id : kill) d->segments.erase(id);
  for (size_t i = 0; i < segs.size(); ++i) {
    segs[i].run_id = run->id;
    segs[i].i = static_cast<int>(i);
    if (segs[i].id.empty()) segs[i].id = make_ulid();
    d->segments[segs[i].id] = segs[i];
  }
}

void stale_all_runs(Document* d) {
  for (auto& kv : d->runs)
    if (kv.second.status == RunStatus::verified) kv.second.status = RunStatus::stale;
}

TessMesh color_for(SystemKind k, TessMesh m) {
  tint_sys(&m, k);
  return m;
}

TessMesh tess_body_fallback(const SolidBody& b, const Xform& xf) {
  if (b.cyl_r > 0) return tess_cyl(b.cyl_r, b.box_size.z, xf);
  return tess_box(b.box_size, xf, b.tess_rev);
}

double aabb_sep(Aabb a, Aabb b) {
  double dx = std::max(0.0, std::max(a.mn.x - b.mx.x, b.mn.x - a.mx.x));
  double dy = std::max(0.0, std::max(a.mn.y - b.mx.y, b.mn.y - a.mx.y));
  double dz = std::max(0.0, std::max(a.mn.z - b.mx.z, b.mn.z - a.mx.z));
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double point_aabb_sep(Vec3 p, Aabb b) {
  double dx = std::max(0.0, std::max(b.mn.x - p.x, p.x - b.mx.x));
  double dy = std::max(0.0, std::max(b.mn.y - p.y, p.y - b.mx.y));
  double dz = std::max(0.0, std::max(b.mn.z - p.z, p.z - b.mx.z));
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

struct PairDist {
  bool ok = false;
  double mm = 0;
  bool inner = false;
  std::string how;
};

PairDist pair_dist(const Document& d, const std::string& a, const std::string& b) {
  if (a == b) return {true, 0, false, "self"};
  const bool pa = d.ports.count(a) != 0, pb = d.ports.count(b) != 0;
  const bool ia = d.instances.count(a) != 0, ib = d.instances.count(b) != 0;
  const bool ra = d.runs.count(a) != 0, rb = d.runs.count(b) != 0;
  if (pa && pb) {
    Vec3 u = port_world_p(d, d.ports.at(a)), v = port_world_p(d, d.ports.at(b));
    return {true, (u - v).length(), false, "point"};
  }
  if (ia && ib) {
    auto ex = inst_inst_dist(d, d.instances.at(a), d.instances.at(b));
    if (ex.ok) return {true, ex.inner ? 0.0 : ex.mm, ex.inner, "brep"};
    return {true, aabb_sep(instance_aabb(d, d.instances.at(a)), instance_aabb(d, d.instances.at(b))),
            false, "aabb"};
  }
  auto port_inst = [&](const std::string& pid, const std::string& iid) -> PairDist {
    Vec3 p = port_world_p(d, d.ports.at(pid));
    auto cap = capsule_brep_dist(d, d.instances.at(iid), p, p, 0);
    if (cap.ok) return {true, cap.surface_mm, cap.surface_mm < 0, "brep"};
    return {true, point_aabb_sep(p, instance_aabb(d, d.instances.at(iid))), false, "aabb"};
  };
  if (pa && ib) return port_inst(a, b);
  if (ia && pb) return port_inst(b, a);
  if (ra && ib) {
    auto ex = brep_inst_dist(d, a, d.instances.at(b));
    if (ex.ok) return {true, ex.inner ? 0.0 : ex.mm, ex.inner, "brep"};
  }
  if (rb && ia) {
    auto ex = brep_inst_dist(d, b, d.instances.at(a));
    if (ex.ok) return {true, ex.inner ? 0.0 : ex.mm, ex.inner, "brep"};
  }
  if (ra && rb) {
    auto ex = brep_brep_dist(d, a, b);
    if (ex.ok) return {true, ex.inner ? 0.0 : ex.mm, ex.inner, "brep"};
  }
  if (ra && pb) {
    Vec3 p = port_world_p(d, d.ports.at(b));
    if (d.tess.count(a)) {
      Aabb box;
      auto& m = d.tess.at(a);
      for (size_t i = 0; i + 2 < m.xyz.size(); i += 3)
        box.expand({m.xyz[i], m.xyz[i + 1], m.xyz[i + 2]});
      if (box.valid()) return {true, point_aabb_sep(p, box), false, "aabb"};
    }
  }
  if (rb && pa) return pair_dist(d, b, a);
  return {};
}

std::vector<std::string> json_ids(const Json& j) {
  std::vector<std::string> v;
  if (j.kind == Json::STR && !j.s.empty()) v.push_back(j.s);
  if (j.kind == Json::ARR) {
    for (auto& e : j.a)
      if (e.kind == Json::STR && !e.s.empty()) v.push_back(e.s);
  }
  return v;
}

// require_sweep: Recommend/Commit fail-closed when OCCT cannot build a solid.
bool stamp_run_geom(Document* d, const Run& run, const Spec& spec, const RulePack& pack,
                    bool require_sweep, std::string* code) {
  auto segs = run_segments(*d, run.id);
  if (occ_available()) {
    auto sw = sweep_run_solid(segs, spec.od_mm);
    if (sw.ok) {
      d->brep[run.id] = std::move(sw.brep);
      TessMesh mesh = tessellate_brep_id(*d, run.id, tess_defl(pack));
      mesh.entity_id = run.id;
      d->tess[run.id] = color_for(run.sys, std::move(mesh));
      return true;
    }
    if (require_sweep) {
      if (code) *code = sw.code.empty() ? "SWEEP" : sw.code;
      return false;
    }
  }
  TessMesh mesh = color_for(run.sys, tess_capsule_run(segs, spec.od_mm));
  mesh.entity_id = run.id;
  d->tess[run.id] = std::move(mesh);
  return true;
}

// The bench's name for a recommend's outcome (solved, fail:..., illegal:C-...), defined with the bench.
std::string pair_outcome_of(const CmdOut& rec);
}  // namespace

bool Session::load_pack_file(const std::string& path, std::string* err) {
  if (err) err->clear();
  pack_file = path;
  pack = RulePack::load_file(path, err);
  return err == nullptr || err->empty();
}

std::string Session::pack_path_of(const std::string& id) const {
  if (!pack_file.empty()) {
    const auto beside = std::filesystem::path(pack_file).parent_path() / (id + ".json");
    std::error_code ec;
    if (std::filesystem::exists(beside, ec)) return beside.string();
  }
  return std::string(OBRUSSA_PACKS_DIR) + "/" + id + ".json";
}

CmdOut Session::new_document() {
  CmdOut o;
  if (pack.id.empty() || pack.hash.empty()) {
    o.ok = false;
    o.code = "PACK";
    o.error = pack.id.empty() ? "rule_pack_id missing" : "pack hash empty";
    return o;
  }
  std::lock_guard<std::recursive_mutex> lock(g_doc_write_mu);
  clear_solver_cancel();
  auto prev = doc;
  auto prev_brep = doc.brep;
  doc = Document{};
  doc.journal_seq = prev.journal_seq;
  doc.rule_pack_id = pack.id;
  doc.rule_pack_hash = pack.hash;
  doc.created = iso8601_now();
  Json undo = op_restore(prev.to_json());
  commit_journal(this, "NewDocument", undo, op_new(), std::move(prev_brep));
  o.id = "doc";
  return o;
}

CmdOut Session::add_box(Vec3 size, Xform xf, const std::string& name) {
  if (size.x <= 0 || size.y <= 0 || size.z <= 0) {
    CmdOut o;
    o.ok = false;
    o.code = "BAD_SIZE";
    o.error = "box size must be > 0";
    return o;
  }
  Json p = Json::obj();
  p.o["size"] = Json::arr({Json::number(size.x), Json::number(size.y), Json::number(size.z)});
  SolidBody b;
  b.id = make_ulid();
  b.origin = BodyOrigin::primitive;
  b.box_size = size;
  b.occ_shape_id = b.id;
  Instance inst;
  inst.id = make_ulid();
  inst.body_id = b.id;
  inst.xform = xf;
  inst.name = clean_name(name);
  doc.bodies[b.id] = b;
  doc.instances[inst.id] = inst;
  if (occ_available()) {
    auto blob = box_brep_local(size);
    if (!blob.empty()) doc.brep[b.id] = std::move(blob);
  }
  TessMesh mesh;
  if (doc.brep.count(b.id))
    mesh = tessellate_body(doc, b, inst, tess_defl(pack));
  if (mesh.xyz.empty()) mesh = tess_box(size, xf, 0);
  mesh.entity_id = inst.id;
  doc.tess[inst.id] = mesh;
  journal_created(this, "AddBox", {inst.id, b.id});
  stale_all_runs(&doc);
  CmdOut o;
  o.id = inst.id;
  o.extra.o["body_id"] = Json::str(b.id);
  return o;
}

CmdOut Session::add_cyl(double r, double h, Xform xf, const std::string& name) {
  if (r <= 0 || h <= 0) {
    CmdOut o;
    o.ok = false;
    o.code = "BAD_SIZE";
    o.error = "cyl r,h must be > 0";
    return o;
  }
  Json p = Json::obj();
  p.o["r"] = Json::number(r);
  p.o["h"] = Json::number(h);
  SolidBody b;
  b.id = make_ulid();
  b.origin = BodyOrigin::primitive;
  b.cyl_r = r;
  b.box_size = {2 * r, 2 * r, h};
  b.occ_shape_id = b.id;
  Instance inst;
  inst.id = make_ulid();
  inst.body_id = b.id;
  inst.xform = xf;
  inst.name = clean_name(name);
  doc.bodies[b.id] = b;
  doc.instances[inst.id] = inst;
  if (occ_available()) {
    auto blob = cyl_brep_local(r, h);
    if (!blob.empty()) doc.brep[b.id] = std::move(blob);
  }
  TessMesh mesh;
  if (doc.brep.count(b.id))
    mesh = tessellate_body(doc, b, inst, tess_defl(pack));
  if (mesh.xyz.empty()) mesh = tess_cyl(r, h, xf);
  mesh.entity_id = inst.id;
  doc.tess[inst.id] = mesh;
  journal_created(this, "AddCyl", {inst.id, b.id});
  stale_all_runs(&doc);
  CmdOut o;
  o.id = inst.id;
  o.extra.o["body_id"] = Json::str(b.id);
  return o;
}

CmdOut Session::place_instance(const std::string& body_id, Xform xf, Vec3 size,
                               const std::string& name) {
  if (!xform_rigid(xf)) return reject_scale();
  if (body_id.empty() || !doc.bodies.count(body_id)) {
    Vec3 sz = (size.x > 0 && size.y > 0 && size.z > 0) ? size : Vec3{80, 80, 80};
    return add_box(sz, xf, name);
  }
  Json p = Json::obj();
  p.o["body_id"] = Json::str(body_id);
  pin_import_placement(&doc, body_id);
  Instance inst;
  inst.id = make_ulid();
  inst.body_id = body_id;
  inst.xform = xf;
  inst.name = clean_name(name);
  doc.instances[inst.id] = inst;
  const SolidBody& b = doc.bodies[body_id];
  TessMesh mesh = tessellate_body(doc, b, inst, tess_defl(pack));
  if (mesh.xyz.empty()) mesh = tess_body_fallback(b, xf);
  mesh.entity_id = inst.id;
  doc.tess[inst.id] = std::move(mesh);
  journal_created(this, "PlaceInstance", {inst.id});
  stale_all_runs(&doc);
  CmdOut o;
  o.id = inst.id;
  o.extra.o["body_id"] = Json::str(body_id);
  return o;
}

CmdOut Session::add_spec(const Spec& s0) {
  Spec s = s0;
  if (s.id.empty()) s.id = make_ulid();
  if (s.solver == SolverKind::cable && is_pipe_system(s.sys)) s.solver = SolverKind::pipe;
  doc.specs[s.id] = s;
  journal_created(this, "AddSpec", {s.id});
  CmdOut o;
  o.id = s.id;
  return o;
}

CmdOut Session::define_port(const Port& p0) {
  if (p0.axis_local.length2() < 1e-12) {
    CmdOut o;
    o.ok = false;
    o.code = "AXIS_ZERO";
    o.error = "axis=0";
    return o;
  }
  Json p = Json::obj();
  p.o["sys"] = Json::str(system_name(p0.sys));
  Port port = p0;
  port.name = clean_name(p0.name);
  port.axis_local = p0.axis_local.normalized();
  if (port.id.empty()) port.id = make_ulid();
  doc.ports[port.id] = port;
  journal_created(this, "DefinePort", {port.id});
  CmdOut o;
  o.id = port.id;
  return o;
}

namespace {

// Port side first. The next point off the axis ray gets a stub end 2·OD + r_min out, so a
// later fillet still leaves 2·OD of straight axis. Fewer than two points: leave q alone.
void sketch_axis_stub(std::vector<Vec3>* q, const Document& doc, const RulePack& pack, const Port& port,
                      bool front, double reach) {
  if (q->size() < 2) return;
  const Vec3 p = port_world_p(doc, port);
  const Vec3 ah = port_world_axis(doc, port).normalized();
  const Vec3 end = front ? q->front() : q->back();
  if ((end - p).length() > pack.eps_mm) return;
  const Vec3 w = (front ? (*q)[1] : (*q)[q->size() - 2]) - p;
  const double along = w.dot(ah);
  if (along > 0 && (w - ah * along).length() <= 1e-6 * along) return;
  const Vec3 stub = p + ah * reach;
  if (front)
    q->insert(q->begin() + 1, stub);
  else
    q->insert(q->end() - 1, stub);
}

}  // namespace

CmdOut Session::sketch_run(const std::string& a_port, const std::string& b_port,
                           const std::string& spec_id, const std::vector<Vec3>& pts,
                           const std::string& group, bool fillet) {
  CmdOut o;
  if (pts.size() < 2) {
    o.ok = false;
    o.code = "BAD_POLY";
    o.error = "need ≥2 points";
    return o;
  }
  auto sit = doc.specs.find(spec_id);
  if (sit == doc.specs.end()) {
    o.ok = false;
    o.code = "NO_SPEC";
    return o;
  }
  Json p = Json::obj();
  p.o["spec_id"] = Json::str(spec_id);
  Run run;
  run.id = make_ulid();
  run.spec_id = spec_id;
  run.sys = sit->second.sys;
  run.a_port = a_port;
  run.b_port = b_port;
  run.status = RunStatus::draft;
  run.rule_pack_id = pack.id;
  run.solver = sit->second.solver;
  run.redundancy_group = group;
  std::vector<Segment> segs;
  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    Segment s;
    s.kind = SegmentKind::line;
    s.a = pts[i];
    s.b = pts[i + 1];
    segs.push_back(s);
  }
  const double rad = sit->second.od_mm / 2.0;
  for (size_t i = 0; i < segs.size(); ++i) {
    for (size_t j = i + 2; j < segs.size(); ++j) {
      if (capsule_surface_dist(segs[i].a, segs[i].b, rad, segs[j].a, segs[j].b, rad) <
          -pack.eps_mm) {
        o.ok = false;
        o.code = "SELF_CLASH";
        o.error = "self-penetration";
        return o;
      }
    }
  }
  if (fillet && sit->second.solver == SolverKind::cable) {
    std::vector<Vec3> q = pts;
    const double reach = 2.0 * sit->second.od_mm + sit->second.r_min_mm;
    auto pitA = doc.ports.find(a_port);
    auto pitB = doc.ports.find(b_port);
    if (pitA != doc.ports.end()) sketch_axis_stub(&q, doc, pack, pitA->second, true, reach);
    if (pitB != doc.ports.end()) sketch_axis_stub(&q, doc, pack, pitB->second, false, reach);
    std::vector<Segment> arcs;
    if (fit_pure_arc(q, sit->second.r_min_mm, &arcs)) {
      segs = std::move(arcs);
      o.extra.o["fillet"] = Json::str("ok");
    } else {
      o.extra.o["fillet"] = Json::str("none");
    }
  }
  attach_segs(&doc, &run, segs);
  doc.runs[run.id] = run;
  stamp_run_geom(&doc, run, sit->second, pack, false, nullptr);  // draft: capsule if sweep fails
  journal_created(this, "SketchRun", {run.id});
  o.id = run.id;
  return o;
}

CmdOut Session::refuse_early(const std::string& a_port, const std::string& b_port,
                             const std::string& spec_id) const {
  CmdOut o;
  auto pitA = doc.ports.find(a_port);
  auto pitB = doc.ports.find(b_port);
  auto sit = doc.specs.find(spec_id);
  if (pitA == doc.ports.end() || pitB == doc.ports.end() || sit == doc.specs.end()) return o;
  const Vec3 pa = port_world_p(doc, pitA->second), axa = port_world_axis(doc, pitA->second);
  const Vec3 pb = port_world_p(doc, pitB->second), axb = port_world_axis(doc, pitB->second);
  // When the tray is outside the budget, or the cable bent at r_min cannot reach the tray within the budget, the
  // run dies on C-CLIP after A*, the sweep and the verification have all run. The result is the same and the user is
  // left without a "why". Refuse here first, with the reason. This says that no run can be made, not that an illegal
  // path was made, so it is not solver.illegal. The lower bound is measured with the verifier's numbers
  // (clip_bound.h): a pair that has a run the verifier would pass is not refused here.
  const ClipUnsat cu = clip_unsat(doc, pack, sit->second, pa, axa, pb, axb);
  if (cu.why) {
    o.ok = false;
    o.code = "NO_SUPPORT";
    o.error = cu.why;
    const EndBound* e = o.error == "bend_a" ? &cu.a : o.error == "bend_b" ? &cu.b : nullptr;
    if (e) {
      o.extra.o["meas"] = Json::number(e->lb);
      o.extra.o["limit"] = Json::number(cu.budget);
      o.extra.o["bound"] = Json::str(e->term);
    }
    return o;
  }
  // When the port point, or the place where the straight stub in front of the port (C-STRAIGHT) ends, is closer to
  // equipment than rad − eps, no run can pass C-CLASH. This too says that no run can be made (clip_bound.h
  // stub_clash). The detail follows the solver's names: IN_SOLID when the port point is buried, else STUB_CLASH.
  const StubClash sc = stub_clash(doc, pack, sit->second, pa, axa, pb, axb);
  if (sc.port) {
    o.ok = false;
    o.code = sc.port[0] == 'a' ? "START_BLOCKED" : "GOAL_BLOCKED";
    o.error = sc.at_port ? "IN_SOLID" : "STUB_CLASH";
    o.extra.o["stub"] = Json::str(sc.at_port ? "port" : "cap");
    o.extra.o["meas"] = Json::number(sc.sd + sc.reach);
    o.extra.o["limit"] = Json::number(sc.limit);
    o.extra.o["inst"] = Json::str(sc.inst);
  }
  return o;
}

CmdOut Session::recommend_run(const std::string& a_port, const std::string& b_port,
                              const std::string& spec_id, uint64_t seed, const std::string& group) {
  std::lock_guard<std::recursive_mutex> lock(g_doc_write_mu);
  clear_solver_cancel();
  CmdOut o;
  auto pitA = doc.ports.find(a_port);
  auto pitB = doc.ports.find(b_port);
  auto sit = doc.specs.find(spec_id);
  if (pitA == doc.ports.end() || pitB == doc.ports.end() || sit == doc.specs.end()) {
    o.ok = false;
    o.code = "BAD_REF";
    o.error = "missing port or spec";
    return o;
  }
  CmdOut early = refuse_early(a_port, b_port, spec_id);
  if (!early.ok) return early;
  RankOut rk;
  auto cands = solve_candidates(doc, pack, pitA->second, pitB->second, sit->second, seed,
                                ranker_on ? &rk : nullptr);
  CmdOut rec = accept_candidates(a_port, b_port, spec_id, seed, cands, group, ranker_on ? &rk : nullptr);
  if (!rec.ok && pn_fallback && sit->second.solver == SolverKind::pipe)
    return pn_fallback_run(a_port, b_port, spec_id, seed, group, std::move(rec));
  if (rec.ok || !tn_fallback) return rec;
  return tn_fallback_run(a_port, b_port, spec_id, seed, group, std::move(rec));
}

namespace {

// The fallback's k and pop cap. TrayNetEnum's own default pop_cap is the same.
constexpr int kTnFallbackK = 8;
constexpr int kTnFallbackPops = 200000;

// A bool set for one scope and put back after, as bench_corpus does for the ranker.
struct FlagScope {
  bool* flag;
  bool prev;
  FlagScope(bool* f, bool on) : flag(f), prev(*f) { *f = on; }
  ~FlagScope() { *flag = prev; }
};

// The same for an int.
struct IntScope {
  int* v;
  int prev;
  IntScope(int* p, int x) : v(p), prev(*p) { *p = x; }
  ~IntScope() { *v = prev; }
};

// ER-3: lane slot k is k x this to the right of travel, tried in the order 0, +1, -1, +2, -2, ...
constexpr double kTnLanePitchMm = 40.0;

// N-1 (docs/orders/n1-slots-order.md): pool layer k of a cable is k x this above its lane, in the same order. A 100 mm
// tray holds layers -1, 0, +1 of every cable the ship has (OD up to 22.5) with their centrelines inside it.
constexpr double kTnLayerPitchMm = 30.0;
// N-1: pool lane k of a pipe is k x (OD + this) above its route, in the same order: two pipes of one spec in
// neighbouring lanes have this much air between them.
constexpr double kPnLaneGapMm = 10.0;

// Slot, layer and lane j of the order 0, +1, -1, +2, -2, ...
int pool_nth(int j) { return j == 0 ? 0 : (j % 2 == 1 ? (j + 1) / 2 : -(j / 2)); }

// P-1b: how many rack-network routes the pipe fallback offers.
constexpr int kPnFallbackK = 8;

}  // namespace

CmdOut Session::tn_fallback_run(const std::string& a_port, const std::string& b_port,
                                const std::string& spec_id, uint64_t seed, const std::string& group,
                                CmdOut failed) {
  const auto pitA = doc.ports.find(a_port);
  const auto pitB = doc.ports.find(b_port);
  const auto sit = doc.specs.find(spec_id);
  if (pitA == doc.ports.end() || pitB == doc.ports.end() || sit == doc.specs.end() ||
      sit->second.solver != SolverKind::cable || solver_cancelled())
    return failed;
  const Port& PA = pitA->second;
  const Port& PB = pitB->second;
  const Spec& SP = sit->second;
  const TnGraph g = tn_with_ports(tn_island_graph(doc, pack, SP), pack, SP, port_world_p(doc, PA),
                                  port_world_axis(doc, PA), port_world_p(doc, PB), port_world_axis(doc, PB));
  const auto list = tn_kshortest(g, pack, SP, kTnFallbackK, kTnFallbackPops, nullptr, true);
  const Occupancy occ = via_occupancy(doc, pack, PA, PB, SP, tn_lanes > 0);
  // No sequence is "no_seq". Else sequence 0's outcome names the miss, as candidate 0 names a default failure.
  // Sequence-major: a sequence's slots 0, +1, -1, ... before the next sequence.
  std::string why = "no_seq";
  const int n_slot = 2 * std::max(0, tn_lanes) + 1;
  // With lanes on, every failed try's code, for the report (solver.tn_lane_why).
  std::map<std::string, int> codes;
  auto stamp_codes = [&](CmdOut* o) {
    if (tn_lanes <= 0) return;
    Json c = Json::obj();
    for (const auto& kv : codes) c.o[kv.first] = Json::number(kv.second);
    o->extra.o["tn_fallback_codes"] = c;
  };
  for (size_t i = 0; i < list.size() && !solver_cancelled(); ++i)
    for (int j = 0; j < n_slot && !solver_cancelled(); ++j) {
      const int slot = j == 0 ? 0 : (j % 2 == 1 ? (j + 1) / 2 : -(j / 2));
      const std::vector<Vec3> pts =
          slot == 0 ? list[i].pts : tn_lane_pts(list[i].pts, slot * kTnLanePitchMm, SP, pack);
      const SolveResult sr = solve_via_waypoints(occ, doc, pack, SP, pts);
      CmdOut r = ingest_solve(a_port, b_port, spec_id, seed, sr, group, {});
      if (r.ok) {
        last_cands.assign(1, sr);
        last_cand_run = r.id;
        last_cand_ranker.clear();
        r.extra.o["tn_fallback"] = Json::str("took");
        r.extra.o["tn_fallback_i"] = Json::number(static_cast<double>(i));
        r.extra.o["tn_fallback_n"] = Json::number(static_cast<double>(list.size()));
        r.extra.o["tn_fallback_was"] = Json::str(pair_outcome_of(failed));
        if (tn_lanes > 0) r.extra.o["tn_fallback_lane"] = Json::number(slot);
        stamp_codes(&r);
        return r;
      }
      ++codes[r.code];
      if (i == 0 && j == 0) why = pair_outcome_of(r);
    }
  failed.extra.o["tn_fallback"] = Json::str("none:" + why);
  stamp_codes(&failed);
  return failed;
}

CmdOut Session::pn_fallback_run(const std::string& a_port, const std::string& b_port,
                                const std::string& spec_id, uint64_t seed, const std::string& group,
                                CmdOut failed) {
  const auto pitA = doc.ports.find(a_port);
  const auto pitB = doc.ports.find(b_port);
  const auto sit = doc.specs.find(spec_id);
  if (pitA == doc.ports.end() || pitB == doc.ports.end() || sit == doc.specs.end() ||
      sit->second.solver != SolverKind::pipe || solver_cancelled())
    return failed;
  const std::vector<PnResult> list =
      pn_routes(doc, pack, pitA->second, pitB->second, sit->second, kPnFallbackK);
  // No route at all is named by the planner's code; else route 0's outcome names the miss.
  if (list.empty() || !list.front().sr.ok) {
    failed.extra.o["pn_fallback"] = Json::str("none:" + (list.empty() ? std::string("no_route") : list.front().sr.code));
    return failed;
  }
  std::string why = "no_route";
  for (size_t i = 0; i < list.size() && !solver_cancelled(); ++i) {
    const SolveResult& sr = list[i].sr;
    CmdOut r = ingest_solve(a_port, b_port, spec_id, seed, sr, group, {});
    if (r.ok) {
      last_cands.assign(1, sr);
      last_cand_run = r.id;
      last_cand_ranker.clear();
      r.extra.o["pn_fallback"] = Json::str("took");
      r.extra.o["pn_fallback_i"] = Json::number(static_cast<double>(i));
      r.extra.o["pn_fallback_n"] = Json::number(static_cast<double>(list.size()));
      r.extra.o["pn_fallback_was"] = Json::str(pair_outcome_of(failed));
      return r;
    }
    if (i == 0) why = pair_outcome_of(r);
  }
  failed.extra.o["pn_fallback"] = Json::str("none:" + why);
  return failed;
}

CmdOut Session::ingest_solve(const std::string& a_port, const std::string& b_port,
                             const std::string& spec_id, uint64_t seed, const SolveResult& sr,
                             const std::string& group, const std::string& ranker_id) {
  CmdOut o;
  auto pitA = doc.ports.find(a_port);
  auto pitB = doc.ports.find(b_port);
  auto sit = doc.specs.find(spec_id);
  if (pitA == doc.ports.end() || pitB == doc.ports.end() || sit == doc.specs.end()) {
    o.ok = false;
    o.code = "BAD_REF";
    o.error = "missing port or spec";
    return o;
  }
  if (!sr.ok) {
    o.ok = false;
    o.code = sr.code.empty() ? "NO_PATH" : sr.code;
    o.error = sr.detail;
    return o;
  }
  // Tentative run for verifier — not yet in document.
  Run tmp;
  tmp.id = make_ulid();
  tmp.spec_id = spec_id;
  tmp.sys = sit->second.sys;
  tmp.a_port = a_port;
  tmp.b_port = b_port;
  tmp.status = RunStatus::draft;
  tmp.rule_pack_id = pack.id;
  tmp.seed = seed;
  tmp.solver = sr.solver;
  tmp.redundancy_group = group;
  tmp.ranker_id = ranker_id;
  Document probe = doc;
  probe.runs[tmp.id] = tmp;
  attach_segs(&probe, &tmp, sr.segs);
  if (!stamp_run_geom(&probe, tmp, sit->second, pack, occ_available(), &o.code)) {
    o.ok = false;
    o.error = "sweep solid failed";
    return o;
  }
  auto vr = verify_run(probe, pack, tmp);
  if (!vr.ok) {
    o.ok = false;
    o.code = "VERIFY";
    for (auto& c : vr.checks)
      if (!c.pass) {
        fill_verify_fail(&o, c);
        break;
      }
    return o;  // fail-closed: no record
  }
  std::lock_guard<std::recursive_mutex> lock(g_doc_write_mu);
  Json p = Json::obj();
  p.o["a"] = Json::str(a_port);
  p.o["b"] = Json::str(b_port);
  tmp.status = RunStatus::verified;
  attach_segs(&doc, &tmp, sr.segs);
  if (auto it = probe.brep.find(tmp.id); it != probe.brep.end()) doc.brep[tmp.id] = it->second;
  if (auto it = probe.tess.find(tmp.id); it != probe.tess.end()) doc.tess[tmp.id] = it->second;
  doc.runs[tmp.id] = tmp;
  journal_created(this, "RecommendRun", {tmp.id});
  last_path_hash = path_hash(doc, tmp.id);
  o.id = tmp.id;
  o.extra.o["hash"] = Json::str(last_path_hash);
  o.extra.o["solver"] = Json::str(solver_name(tmp.solver));
  o.extra.o["score"] = path_score_json(sr.segs, pack);
  return o;
}

CmdOut Session::accept_candidates(const std::string& a_port, const std::string& b_port,
                                  const std::string& spec_id, uint64_t seed,
                                  const std::vector<SolveResult>& cands, const std::string& group,
                                  const RankOut* rk) {
  CmdOut last;
  last.ok = false;
  last.code = "NO_PATH";
  last_cands.clear();
  last_cand_a = a_port;
  last_cand_b = b_port;
  last_cand_spec = spec_id;
  last_cand_seed = seed;
  last_cand_run.clear();
  last_cand_group = group;
  last_cand_ranker = rk ? ranker_id() : "";
  auto sit = doc.specs.find(spec_id);
  if (sit == doc.specs.end()) {
    last.code = "BAD_REF";
    last.error = "missing spec";
    return last;
  }
  Json arr = Json::arr();
  int ok_i = -1;
  int cand_i = 0;
  // The pair fails with candidate 0's code. How many candidates the 1 s cut lets through must not
  // change it (docs/orders/verifier-physics-v2-order.md §10.3), so later failures leave last alone.
  for (auto& sr : cands) {
    const int i_now = cand_i++;
    const bool first = i_now == 0;
    if (!sr.ok) {
      if (first) {
        last.code = sr.code.empty() ? "NO_PATH" : sr.code;
        last.error = sr.detail;
        // A fit failure names its numbers the way a verifier failure does: the largest radius that
        // fits between the corners against the spec's minimum (Round SD). fit_line_arc fails exactly
        // when its pure arcs do (its transitions halve to zero), so the radius is below r_min; a value
        // that is not would contradict the failure and is left out.
        if (last.code == "FIT" && sr.fit_r > 0 && sr.fit_r < sit->second.r_min_mm) {
          last.error = format_fail("FIT", sr.fit_r, sit->second.r_min_mm);
          last.extra.o["meas"] = Json::number(sr.fit_r);
          last.extra.o["limit"] = Json::number(sit->second.r_min_mm);
        }
      }
      continue;
    }
    Run tmp;
    tmp.id = make_ulid();
    tmp.spec_id = spec_id;
    tmp.sys = sit->second.sys;
    tmp.a_port = a_port;
    tmp.b_port = b_port;
    tmp.status = RunStatus::draft;
    tmp.rule_pack_id = pack.id;
    tmp.seed = seed;
    tmp.solver = sr.solver;
    tmp.redundancy_group = group;
    Document probe = doc;
    probe.runs[tmp.id] = tmp;
    attach_segs(&probe, &tmp, sr.segs);
    std::string sc;
    if (!stamp_run_geom(&probe, tmp, sit->second, pack, occ_available(), &sc)) {
      if (first) last.code = sc.empty() ? "SWEEP" : sc;
      continue;
    }
    auto vr = verify_run(probe, pack, tmp);
    if (!vr.ok) {
      if (first) {
        last.code = verify_fail_code(vr);
        for (auto& c : vr.checks)
          if (!c.pass) {
            fill_verify_fail(&last, c);
            break;
          }
      }
      continue;
    }
    if (ok_i < 0) ok_i = i_now;
    last_cands.push_back(sr);
    Json e = Json::obj();
    e.o["ok"] = Json::boolean(true);
    e.o["n_seg"] = Json::number(static_cast<double>(sr.segs.size()));
    e.o["hash"] = Json::str(segs_hash(sr.segs));
    e.o["solver"] = Json::str(solver_name(sr.solver));
    Json pts = Json::arr();
    if (!sr.segs.empty()) {
      pts.a.push_back(Json::arr({Json::number(sr.segs[0].a.x), Json::number(sr.segs[0].a.y),
                                 Json::number(sr.segs[0].a.z)}));
      for (auto& seg : sr.segs)
        pts.a.push_back(Json::arr({Json::number(seg.b.x), Json::number(seg.b.y), Json::number(seg.b.z)}));
    }
    e.o["pts"] = std::move(pts);
    arr.a.push_back(std::move(e));
  }
  last.extra.o["candidate_n"] = Json::number(static_cast<double>(pack.candidate_n));
  last.extra.o["n_tried"] = Json::number(static_cast<double>(cands.size()));
  last.extra.o["n_verified"] = Json::number(static_cast<double>(last_cands.size()));
  last.extra.o["candidates"] = arr;
  bool construct_ran = false, construct_took = false;
  ConstructResult construct_res;
  int construct_i = -1;
  std::string construct_fail;
  auto stamp_via = [&](CmdOut* dst) {
    if (cands.empty()) return;
    dst->extra.o["solve_via"] = Json::boolean(cands[0].via_ride);
    dst->extra.o["solve_via_dip"] = Json::boolean(cands[0].via_dip);
    dst->extra.o["solve_via_miss"] = Json::str(cands[0].via_miss);
    dst->extra.o["solve_via_pts"] = Json::boolean(cands[0].via_pts);
    dst->extra.o["solve_aim"] = Json::str(cands[0].aim);
    dst->extra.o["solve_aimed_exit"] = Json::boolean(cands[0].aimed_exit);
    if (cands[0].via_pts) {
      dst->extra.o["solve_via_s0"] = vec3_json(cands[0].via_s0);
      dst->extra.o["solve_via_s1"] = vec3_json(cands[0].via_s1);
      dst->extra.o["solve_via_va"] = vec3_json(cands[0].via_va);
      dst->extra.o["solve_via_vb"] = vec3_json(cands[0].via_vb);
    }
    if (!solver_probe()) return;
    const SolveResult& src = ok_i >= 0 ? cands[static_cast<size_t>(ok_i)] : cands[0];
    dst->extra.o["solve_origin"] = Json::str(src.origin.empty() ? "none" : src.origin);
    dst->extra.o["solve_cand_i"] = Json::number(static_cast<double>(ok_i));
    dst->extra.o["solve_time_cut"] = Json::boolean(cands[0].time_cut);
    dst->extra.o["solve_knees"] = Json::number(static_cast<double>(src.knees));
    if (construct_took) {
      dst->extra.o["solve_origin"] = Json::str("construct");
      dst->extra.o["solve_cand_i"] = Json::number(-1);
      dst->extra.o["solve_knees"] = Json::number(-1);
    }
    if (construct_ran) {
      std::string tag;
      if (construct_i >= 0) tag = "verified";
      else if (!construct_res.finals.empty()) tag = "fail:" + construct_fail;
      else tag = "none:" + construct_res.why;
      dst->extra.o["construct"] = Json::str(tag);
      dst->extra.o["construct_kind"] =
          Json::str(construct_res.finals.empty() ? "" : construct_res.finals[0].kind);
      dst->extra.o["construct_n_final"] = Json::number(static_cast<double>(construct_res.finals.size()));
      dst->extra.o["construct_i"] = Json::number(static_cast<double>(construct_i));
      if (!construct_res.finals.empty()) {
        const auto& f = construct_res.finals[0];
        dst->extra.o["construct_L"] = Json::number(f.L);
        dst->extra.o["construct_clip"] = Json::number(f.clip);
        dst->extra.o["construct_clip_true"] = Json::number(f.clip_true);
        dst->extra.o["construct_clear"] = Json::number(std::min(f.clear, 1e6));
      }
      dst->extra.o["construct_n_entry_a"] = Json::number(static_cast<double>(construct_res.n_entry_a));
      dst->extra.o["construct_n_entry_b"] = Json::number(static_cast<double>(construct_res.n_entry_b));
      dst->extra.o["construct_n_cand"] = Json::number(static_cast<double>(construct_res.n_cand));
      if (construct_res.lane_ran) {
        dst->extra.o["construct_lane"] =
            Json::str(construct_res.lane_why.empty() ? "found" : "none:" + construct_res.lane_why);
        dst->extra.o["construct_n_lane_a"] = Json::number(static_cast<double>(construct_res.n_lane_a));
        dst->extra.o["construct_n_lane_b"] = Json::number(static_cast<double>(construct_res.n_lane_b));
        dst->extra.o["construct_n_lane_cand"] =
            Json::number(static_cast<double>(construct_res.n_lane_cand));
      }
    }
  };
  const std::string& final_code = last.code;
  const bool gate = !cands.empty() && last_cands.empty() && sit->second.solver == SolverKind::cable &&
                    !solver_cancelled() && doc.ports.count(a_port) && doc.ports.count(b_port) &&
                    (final_code.rfind("C-", 0) == 0 || final_code == "FIT" || final_code == "NO_PATH");
  if (gate) {
    construct_ran = true;
    construct_res = construct_entry(doc, pack, doc.ports.at(a_port), doc.ports.at(b_port), sit->second);
    for (int fi = 0; fi < static_cast<int>(construct_res.finals.size()); ++fi) {
      const auto& fin = construct_res.finals[static_cast<size_t>(fi)];
      Run tmp;
      tmp.id = make_ulid();
      tmp.spec_id = spec_id;
      tmp.sys = sit->second.sys;
      tmp.a_port = a_port;
      tmp.b_port = b_port;
      tmp.status = RunStatus::draft;
      tmp.rule_pack_id = pack.id;
      tmp.seed = seed;
      tmp.solver = SolverKind::cable;
      tmp.redundancy_group = group;
      Document probe = doc;
      probe.runs[tmp.id] = tmp;
      attach_segs(&probe, &tmp, fin.segs);
      std::string sc;
      std::string code;
      bool pass = false;
      if (!stamp_run_geom(&probe, tmp, sit->second, pack, occ_available(), &sc)) {
        code = sc.empty() ? "SWEEP" : sc;
      } else {
        auto vr = verify_run(probe, pack, tmp);
        if (!vr.ok) {
          CmdOut local;
          local.code = verify_fail_code(vr);
          for (auto& c : vr.checks)
            if (!c.pass) {
              fill_verify_fail(&local, c);
              break;
            }
          code = local.code;
        } else {
          pass = true;
        }
      }
      if (fi == 0) construct_fail = pass ? std::string() : code;
      if (pass) {
        construct_i = fi;
        break;
      }
    }
    if (construct_i >= 0 && !solver_cancelled()) {
      SolveResult sr;
      sr.ok = true;
      sr.segs = construct_res.finals[static_cast<size_t>(construct_i)].segs;
      sr.solver = SolverKind::cable;
      sr.origin = "construct";
      last_cands.push_back(sr);
      Json e = Json::obj();
      e.o["ok"] = Json::boolean(true);
      e.o["n_seg"] = Json::number(static_cast<double>(sr.segs.size()));
      e.o["hash"] = Json::str(segs_hash(sr.segs));
      e.o["solver"] = Json::str(solver_name(sr.solver));
      Json pts = Json::arr();
      if (!sr.segs.empty()) {
        pts.a.push_back(Json::arr({Json::number(sr.segs[0].a.x), Json::number(sr.segs[0].a.y),
                                   Json::number(sr.segs[0].a.z)}));
        for (auto& seg : sr.segs)
          pts.a.push_back(
              Json::arr({Json::number(seg.b.x), Json::number(seg.b.y), Json::number(seg.b.z)}));
        }
      e.o["pts"] = std::move(pts);
      arr.a.push_back(std::move(e));
      construct_took = true;
    }
  }
  // R-2: the ranker's solved choice replaces the run about to be committed only when it verifies and
  // scores lower (docs/orders/rl-ranker-order.md). With nothing to commit, a verified choice is taken.
  std::string rk_alt = "none";
  double rk_gain = 0;
  if (rk && rk->fired) {
    const double s_now = last_cands.empty() ? std::numeric_limits<double>::infinity()
                                            : path_score(last_cands[0].segs, pack);
    // A failed solve or check is named the way the bench names a pair's outcome (fail:..., illegal:C-...).
    if (rk->res.ok && !(path_score(rk->res.segs, pack) < s_now - 1e-6)) {
      rk_alt = "worse";
    } else if (const CmdOut v = verify_candidate(a_port, b_port, spec_id, seed, rk->res); !v.ok) {
      rk_alt = pair_outcome_of(v);
    } else {
      rk_alt = "took";
      rk_gain = last_cands.empty() ? 0.0 : s_now - path_score(rk->res.segs, pack);
      SolveResult sr = rk->res;
      sr.origin = "ranked:" + (sr.origin.empty() ? std::string("none") : sr.origin);
      last_cands.insert(last_cands.begin(), sr);
      Json e = Json::obj();
      e.o["ok"] = Json::boolean(true);
      e.o["n_seg"] = Json::number(static_cast<double>(sr.segs.size()));
      e.o["hash"] = Json::str(segs_hash(sr.segs));
      e.o["solver"] = Json::str(solver_name(sr.solver));
      Json pts = Json::arr();
      if (!sr.segs.empty()) {
        pts.a.push_back(Json::arr({Json::number(sr.segs[0].a.x), Json::number(sr.segs[0].a.y),
                                   Json::number(sr.segs[0].a.z)}));
        for (auto& seg : sr.segs)
          pts.a.push_back(Json::arr({Json::number(seg.b.x), Json::number(seg.b.y), Json::number(seg.b.z)}));
      }
      e.o["pts"] = std::move(pts);
      arr.a.insert(arr.a.begin(), std::move(e));
    }
  }
  auto stamp_rank = [&](CmdOut* dst) {
    if (!rk) return;
    dst->extra.o["ranker"] = Json::str(ranker_id());
    dst->extra.o["ranker_ran"] = Json::boolean(rk->ran);
    if (!rk->ran || rk->top < 0) return;
    const RankChoice& t = rk->choices[static_cast<size_t>(rk->top)];
    static const char* const kKind[] = {"off", "aim", "aim2"};
    dst->extra.o["ranker_choice"] = Json::str(std::string(1, "AB2"[t.side]) + "/" + kKind[t.kind] + "/" +
                                              std::to_string(t.index));
    dst->extra.o["ranker_margin"] = Json::number(std::isfinite(rk->margin) ? rk->margin : -1e300);
    dst->extra.o["ranker_fired"] = Json::boolean(rk->fired);
    dst->extra.o["ranker_alt"] = Json::str(rk_alt);
    dst->extra.o["ranker_gain"] = Json::number(rk_gain);
    if (rk_alt == "took" && solver_probe()) {
      dst->extra.o["solve_origin"] = Json::str(last_cands[0].origin);
      dst->extra.o["solve_cand_i"] = Json::number(-2);
      dst->extra.o["solve_knees"] = Json::number(static_cast<double>(last_cands[0].knees));
    }
  };
  stamp_via(&last);
  stamp_rank(&last);
  if (last_cands.empty()) {
    if (!cands.empty() && cands[0].ok) {
      last.extra.o["solve_los"] = Json::boolean(cands[0].los_shortcut);
      const bool in_tray = path_in_prefer_tray(doc, cands[0].segs);
      last.extra.o["solve_in_tray"] = Json::boolean(in_tray);
      if (in_tray && last.code == "C-CLIP")
        last.extra.o["clip_why_detail"] = clip_in_tray_detail(doc, pack, sit->second, cands[0].segs);
    }
    return last;
  }
  auto o = ingest_solve(a_port, b_port, spec_id, seed, last_cands[0], group, last_cand_ranker);
  o.extra.o["candidate_n"] = Json::number(static_cast<double>(pack.candidate_n));
  o.extra.o["n_tried"] = Json::number(static_cast<double>(cands.size()));
  o.extra.o["n_verified"] = Json::number(static_cast<double>(last_cands.size()));
  o.extra.o["candidates"] = std::move(arr);
  stamp_via(&o);
  stamp_rank(&o);
  last_cand_run = o.id;
  return o;
}

CmdOut Session::verify_candidate(const std::string& a_port, const std::string& b_port,
                                 const std::string& spec_id, uint64_t seed,
                                 const SolveResult& sr) const {
  CmdOut o;
  auto sit = doc.specs.find(spec_id);
  if (sit == doc.specs.end()) {
    o.ok = false;
    o.code = "BAD_REF";
    return o;
  }
  if (!sr.ok) {
    o.ok = false;
    o.code = sr.code.empty() ? "NO_PATH" : sr.code;
    o.error = sr.detail;
    return o;
  }
  Run tmp;
  tmp.id = make_ulid();
  tmp.spec_id = spec_id;
  tmp.sys = sit->second.sys;
  tmp.a_port = a_port;
  tmp.b_port = b_port;
  tmp.status = RunStatus::draft;
  tmp.rule_pack_id = pack.id;
  tmp.seed = seed;
  tmp.solver = sr.solver;
  Document probe = doc;
  probe.runs[tmp.id] = tmp;
  attach_segs(&probe, &tmp, sr.segs);
  std::string sc;
  if (!stamp_run_geom(&probe, tmp, sit->second, pack, occ_available(), &sc)) {
    o.ok = false;
    o.code = sc.empty() ? "SWEEP" : sc;
    return o;
  }
  auto vr = verify_run(probe, pack, tmp);
  if (!vr.ok) {
    o.ok = false;
    o.code = verify_fail_code(vr);
    for (auto& c : vr.checks)
      if (!c.pass) {
        fill_verify_fail(&o, c);
        break;
      }
  }
  return o;
}

CmdOut Session::recommend_pick(int index) {
  CmdOut o;
  if (index < 0 || index >= static_cast<int>(last_cands.size())) {
    o.ok = false;
    o.code = "BAD_REF";
    o.error = "candidate index";
    return o;
  }
  if (index == 0 && !last_cand_run.empty() && doc.runs.count(last_cand_run)) {
    o.id = last_cand_run;
    o.extra.o["n_verified"] = Json::number(static_cast<double>(last_cands.size()));
    return o;
  }
  if (!last_cand_run.empty()) delete_entity(last_cand_run);
  o = ingest_solve(last_cand_a, last_cand_b, last_cand_spec, last_cand_seed, last_cands[static_cast<size_t>(index)],
                  last_cand_group, last_cand_ranker);
  last_cand_run = o.id;
  o.extra.o["n_verified"] = Json::number(static_cast<double>(last_cands.size()));
  o.extra.o["picked"] = Json::number(static_cast<double>(index));
  return o;
}

CmdOut Session::reverify(const std::string& run_id) {
  CmdOut o;
  auto it = doc.runs.find(run_id);
  if (it == doc.runs.end()) {
    o.ok = false;
    o.code = "NO_RUN";
    return o;
  }
  // Any committed run is checked again (stale, verified or failed); a draft goes through CommitRun.
  if (it->second.status == RunStatus::draft) {
    o.ok = false;
    o.code = "NOT_STALE";
    o.error = status_name(it->second.status);
    return o;
  }
  auto sit = doc.specs.find(it->second.spec_id);
  if (sit == doc.specs.end()) {
    o.ok = false;
    o.code = "NO_SPEC";
    return o;
  }
  const RunStatus before = it->second.status;
  // Journals only a change. Undo never brings back a verified that this check has just refused: it goes to stale.
  auto set_status = [&](RunStatus to) {
    if (to == before) return;
    Json undo = Json::obj();
    undo.o["op"] = Json::str("status");
    undo.o["id"] = Json::str(run_id);
    undo.o["status"] = Json::str(status_name(before == RunStatus::verified ? RunStatus::stale : before));
    Json redo = undo;
    redo.o["status"] = Json::str(status_name(to));
    commit_journal(this, "Reverify", undo, redo);
    it->second.status = to;
  };
  Document probe = doc;
  if (!stamp_run_geom(&probe, it->second, sit->second, pack, occ_available(), &o.code)) {
    set_status(RunStatus::failed);
    o.ok = false;
    if (o.error.empty()) o.error = "sweep solid failed";
    o.id = run_id;
    return o;
  }
  auto vr = verify_run(probe, pack, it->second);
  if (vr.ok) {
    set_status(RunStatus::verified);
    if (auto bit = probe.brep.find(run_id); bit != probe.brep.end()) doc.brep[run_id] = bit->second;
    if (auto tit = probe.tess.find(run_id); tit != probe.tess.end()) doc.tess[run_id] = tit->second;
    o.id = run_id;
    return o;
  }
  set_status(RunStatus::failed);
  o.ok = false;
  o.code = "VERIFY";
  for (auto& c : vr.checks)
    if (!c.pass) {
      fill_verify_fail(&o, c);
      break;
    }
  o.id = run_id;
  return o;
}

CmdOut Session::recommend_queue(const Json& jobs) {
  clear_solver_cancel();
  CmdOut o;
  if (jobs.kind != Json::ARR || jobs.a.empty()) {
    o.ok = false;
    o.code = "BAD_REF";
    o.error = "jobs array required";
    return o;
  }
  struct Job {
    std::string a, b, spec;
    uint64_t seed = 0;
    int rank = 99;
    std::string sys;
  };
  std::vector<Job> q;
  for (auto& e : jobs.a) {
    Job j;
    j.a = e.at("a_port").as_str();
    j.b = e.at("b_port").as_str();
    j.spec = e.at("spec_id").as_str();
    j.seed = static_cast<uint64_t>(e.at("seed").as_num(0));
    auto sit = doc.specs.find(j.spec);
    auto pit = doc.ports.find(j.a);
    SystemKind sys = sit != doc.specs.end() ? sit->second.sys
                                            : (pit != doc.ports.end() ? pit->second.sys : SystemKind::other);
    j.rank = pack.queue_rank(sys);
    j.sys = system_name(sys);
    q.push_back(std::move(j));
  }
  std::stable_sort(q.begin(), q.end(), [](const Job& a, const Job& b) { return a.rank < b.rank; });
  Json order = Json::arr();
  Json ids = Json::arr();
  Json results = Json::arr();
  Json fails = Json::arr();
  int n_ok = 0;
  this->jobs.clear();
  Json queued = Json::arr();
  for (auto& j : q) {
    JobRec rec;
    rec.id = make_ulid();
    rec.kind = "RecommendQueue";
    rec.status = "queued";
    rec.log = j.a + " " + j.b;
    queued.a.push_back(Json::str(rec.id));
    this->jobs.push_back(std::move(rec));
  }
  auto blocked_now = [&]() {
    Json a = Json::arr();
    for (auto& kv : doc.runs) {
      if (kv.second.status != RunStatus::verified) continue;
      Json b = Json::obj();
      b.o["id"] = Json::str(kv.first);
      b.o["sys"] = Json::str(system_name(kv.second.sys));
      a.a.push_back(std::move(b));
    }
    return a;
  };
  auto jobs_json = [&]() {
    Json a = Json::arr();
    for (auto& rec : this->jobs) {
      Json e = Json::obj();
      e.o["id"] = Json::str(rec.id);
      e.o["kind"] = Json::str(rec.kind);
      e.o["status"] = Json::str(rec.status);
      e.o["log"] = Json::str(rec.log);
      a.a.push_back(std::move(e));
    }
    return a;
  };
  for (size_t i = 0; i < q.size(); ++i) {
    auto& j = q[i];
    this->jobs[i].status = "running";
    if (solver_cancelled()) {
      this->jobs[i].status = "fail";
      this->jobs[i].log = "TIMEOUT";
      Json item = Json::obj();
      item.o["ok"] = Json::boolean(false);
      item.o["code"] = Json::str("TIMEOUT");
      item.o["error"] = Json::str("cancelled");
      item.o["job_id"] = Json::str(this->jobs[i].id);
      item.o["a_port"] = Json::str(j.a);
      item.o["b_port"] = Json::str(j.b);
      results.a.push_back(item);
      fails.a.push_back(item);
      continue;
    }
    CmdOut r;
    r = recommend_run(j.a, j.b, j.spec, j.seed);
    this->jobs[i].status = r.ok ? "done" : "fail";
    if (!r.id.empty()) this->jobs[i].id = r.id;
    this->jobs[i].log = r.code + (r.error.empty() ? "" : (" " + r.error));
    order.a.push_back(Json::str(j.sys));
    Json item = Json::obj();
    item.o["sys"] = Json::str(j.sys);
    item.o["ok"] = Json::boolean(r.ok);
    item.o["code"] = Json::str(r.code);
    item.o["error"] = Json::str(r.error);
    item.o["id"] = Json::str(r.id);
    item.o["job_id"] = Json::str(this->jobs[i].id);
    item.o["a_port"] = Json::str(j.a);
    item.o["b_port"] = Json::str(j.b);
    if (r.extra.has("meas")) item.o["meas"] = r.extra.at("meas");
    if (r.extra.has("limit")) item.o["limit"] = r.extra.at("limit");
    if (r.extra.has("score")) item.o["score"] = r.extra.at("score");
    if (r.extra.has("solve_via_miss")) item.o["via_miss"] = r.extra.at("solve_via_miss");
    if (!r.ok) item.o["blocked_by"] = blocked_now();
    results.a.push_back(item);
    if (r.ok) {
      ids.a.push_back(Json::str(r.id));
      o.id = r.id;
      o.extra.o["job_id"] = Json::str(this->jobs[i].id);
      ++n_ok;
    } else {
      fails.a.push_back(item);
    }
  }
  o.ok = true;
  o.extra.o["order"] = std::move(order);
  o.extra.o["run_ids"] = std::move(ids);
  o.extra.o["results"] = std::move(results);
  o.extra.o["queued"] = std::move(queued);
  o.extra.o["jobs"] = jobs_json();
  o.extra.o["n"] = Json::number(static_cast<double>(q.size()));
  o.extra.o["n_ok"] = Json::number(static_cast<double>(n_ok));
  o.extra.o["n_fail"] = Json::number(static_cast<double>(q.size() - static_cast<size_t>(n_ok)));
  if (!fails.a.empty()) {
    o.extra.o["failed_sys"] = Json::str(fails.a[0].at("sys").as_str());
    o.code = fails.a[0].at("code").as_str();
    o.error = fails.a[0].at("error").as_str();
    if (fails.a[0].has("blocked_by")) o.extra.o["blocked_by"] = fails.a[0].at("blocked_by");
    if (fails.a[0].has("job_id")) o.extra.o["job_id"] = fails.a[0].at("job_id");
  }
  o.extra.o["fails"] = std::move(fails);
  return o;
}

CmdOut Session::score_run(const std::string& run_id) {
  CmdOut o;
  auto it = doc.runs.find(run_id);
  if (it == doc.runs.end()) {
    o.ok = false;
    o.code = "NO_RUN";
    return o;
  }
  o.id = run_id;
  o.extra.o["score"] = path_score_json(run_segments(doc, run_id), pack);
  o.extra.o["status"] = Json::str(status_name(it->second.status));
  return o;
}

CmdOut Session::set_run_group(const std::string& run_id, const std::string& group) {
  CmdOut o;
  auto it = doc.runs.find(run_id);
  if (it == doc.runs.end()) {
    o.ok = false;
    o.code = "NO_RUN";
    return o;
  }
  auto snap = [](const Run& r) {
    Json e = Json::obj();
    e.o["id"] = Json::str(r.id);
    e.o["group"] = Json::str(r.redundancy_group);
    e.o["status"] = Json::str(status_name(r.status));
    return e;
  };
  Json undo_runs = Json::arr();
  undo_runs.a.push_back(snap(it->second));
  std::vector<std::string> sib;
  if (!group.empty()) {
    for (auto& kv : doc.runs) {
      if (kv.first == run_id) continue;
      if (kv.second.redundancy_group == group) {
        undo_runs.a.push_back(snap(kv.second));
        sib.push_back(kv.first);
      }
    }
  }
  it->second.redundancy_group = group;
  if (it->second.status == RunStatus::verified) it->second.status = RunStatus::stale;
  for (auto& id : sib) {
    auto& r = doc.runs[id];
    if (r.status == RunStatus::verified) r.status = RunStatus::stale;
  }
  Json redo_runs = Json::arr();
  redo_runs.a.push_back(snap(it->second));
  for (auto& id : sib) redo_runs.a.push_back(snap(doc.runs[id]));
  Json undo = Json::obj();
  undo.o["op"] = Json::str("run_fields");
  undo.o["runs"] = std::move(undo_runs);
  Json redo = Json::obj();
  redo.o["op"] = Json::str("run_fields");
  redo.o["runs"] = std::move(redo_runs);
  commit_journal(this, "SetRunGroup", undo, redo);
  o.id = run_id;
  o.extra.o["group"] = Json::str(group);
  return o;
}

CmdOut Session::list_runs() {
  CmdOut o;
  Json runs = Json::arr();
  // Id order (a ULID begins with its creation time), not the map's hash order, so the runs table keeps its rows
  // from one take to the next (Round SD).
  std::vector<const Run*> order;
  order.reserve(doc.runs.size());
  for (auto& kv : doc.runs) order.push_back(&kv.second);
  std::sort(order.begin(), order.end(), [](const Run* a, const Run* b) { return a->id < b->id; });
  for (const Run* rp : order) {
    const Run& r = *rp;
    auto segs = run_segments(doc, r.id);
    Json sc = path_score_json(segs, pack);
    Json e = Json::obj();
    e.o["id"] = Json::str(r.id);
    e.o["sys"] = Json::str(system_name(r.sys));
    e.o["status"] = Json::str(status_name(r.status));
    e.o["spec_id"] = Json::str(r.spec_id);
    e.o["n_seg"] = Json::number(static_cast<double>(segs.size()));
    e.o["length_mm"] = sc.at("length_mm");
    e.o["bends"] = sc.at("bends");
    e.o["score"] = sc.at("score");
    e.o["a_port"] = Json::str(r.a_port);
    e.o["b_port"] = Json::str(r.b_port);
    e.o["group"] = Json::str(r.redundancy_group);
    runs.a.push_back(std::move(e));
  }
  o.extra.o["runs"] = std::move(runs);
  return o;
}

CmdOut Session::verify_report(const std::string& run_id) {
  CmdOut o;
  auto it = doc.runs.find(run_id);
  if (it == doc.runs.end()) {
    o.ok = false;
    o.code = "NO_RUN";
    return o;
  }
  auto vr = verify_run(doc, pack, it->second, /*every_instance=*/true);
  o.extra.o["ok"] = Json::boolean(vr.ok);
  Json checks = Json::arr();
  for (auto& c : vr.checks) {
    Json e = Json::obj();
    e.o["id"] = Json::str(c.id);
    e.o["pass"] = Json::boolean(c.pass);
    e.o["meas"] = Json::number(c.meas);
    e.o["limit"] = Json::number(c.limit);
    e.o["detail"] = Json::str(c.detail);
    checks.a.push_back(std::move(e));
  }
  o.extra.o["checks"] = std::move(checks);
  return o;
}

CmdOut Session::snap_query(Vec3 p, bool on_face) {
  auto h = snap_world(doc, p, on_face);
  CmdOut o;
  o.extra.o["x"] = Json::number(h.p.x);
  o.extra.o["y"] = Json::number(h.p.y);
  o.extra.o["z"] = Json::number(h.p.z);
  o.extra.o["entity"] = Json::str(h.entity);
  o.extra.o["kind"] = Json::str(h.kind);
  return o;
}

CmdOut Session::gen_scene(const std::string& kind, uint64_t seed, const std::string& out_path,
                          int gen_ver, bool overwrite) {
  CmdOut o;
  if (!occ_available()) {
    o.ok = false;
    o.code = "OCCT_DISABLED";
    return o;
  }
  const DemoScene* sc = find_demo_scene(kind.c_str());
  if (!sc || kind == "demo") {
    o.ok = false;
    o.code = "BAD_KIND";
    o.error = "need catalog kind (not demo)";
    return o;
  }
  if (out_path.empty()) {
    o.ok = false;
    o.code = "BAD_PATH";
    return o;
  }
  if (gen_ver != 1 && gen_ver != 2) {
    o.ok = false;
    o.code = "BAD_GEN_VER";
    return o;
  }
  // A regenerated scene never reproduces its ULIDs, and every bench report compares against the
  // corpus on disk. Only bench/gen_corpus.ps1 passes overwrite.
  {
    std::error_code xec;
    if (!overwrite && (std::filesystem::exists(out_path, xec) ||
                       std::filesystem::exists(out_path + ".pairs.json", xec))) {
      o.ok = false;
      o.code = "EXISTS";
      o.error = out_path;
      return o;
    }
  }
  std::string pack_path = std::string(OBRUSSA_PACKS_DIR) + "/" + sc->pack_id + ".json";
  std::string perr;
  if (!load_pack_file(pack_path, &perr) || !perr.empty()) {
    o.ok = false;
    o.code = "PACK";
    o.error = perr;
    return o;
  }
  new_document();
  auto step = out_path + ".step";
  std::string serr;
  if (!write_demo_scene_step(step, kind, &serr, seed)) {
    o.ok = false;
    o.code = "WRITE";
    o.error = serr;
    return o;
  }
  auto ir = import_step(&doc, step, pack);
  persist_doc_breps(&doc);
  std::error_code ec;
  std::filesystem::remove(step, ec);
  if (!ir.ok) {
    o.ok = false;
    o.code = ir.fails.empty() ? "IMPORT" : ir.fails[0].code;
    if (!ir.fails.empty()) o.error = ir.fails[0].message;
    o.extra.o["fails"] = fails_json(ir.fails);
    return o;
  }
  Aabb w;
  for (auto& kv : doc.instances) w.expand(instance_aabb(doc, kv.second));
  Json pairs = Json::arr();
  Json trays = Json::arr();
  int trays_dropped = 0;
  if (w.valid()) {
    // A prefer corridor that covered the whole world used to be here. It was removed. With it,
    //   C-CLIP  : every sample is inside a tray, so the unsupported stretch is 0 -> it can never fail
    //   C-FILL  : the section is the world's (millions of mm^2), so the fill goes to 0 -> it can never fail
    //   solver  : the millicost discount is uniform everywhere -> the corridor has no effect on the path
    // That is, two predicates were structurally dead on the bench corpus. The slab trays below are the
    // real corridors (section 40x40 = 1600 mm^2). rng_init stays below this point, so the random
    // sequence that places the slabs does not change.
    uint64_t rng = rng_init(seed);
    const int n_tray = 1 + static_cast<int>(xs64(&rng) % 2);
    std::vector<Aabb> placed;
    for (int i = 0; i < n_tray; ++i) {
      double y = w.mn.y + 80 + (xs64(&rng) % 1000) * 0.001 * std::max(1.0, w.size().y - 160);
      double z = w.mn.z + 40 + (xs64(&rng) % 1000) * 0.001 * std::max(1.0, w.size().z - 80);
      Xform t2;
      t2.t = {(w.mn.x + w.mx.x) * 0.5, y, z};
      Vec3 size{w.size().x + 80, 40, 40};
      if (gen_ver >= 2) {
        const GenTray g = place_gen_tray(doc, pack.eps_mm, w, y, z, placed,
                                         rng_init(seed * 1000 + 101 + static_cast<uint64_t>(i)));
        trays.a.push_back(gen_tray_json(g));
        if (g.drop) {
          ++trays_dropped;
          continue;
        }
        t2.t = {g.full ? (w.mn.x + w.mx.x) * 0.5 : (g.x0 + g.x1) * 0.5, g.y, g.z};
        if (!g.full) size = {g.x1 - g.x0, 40, 40};
        placed.push_back(g.box());
      }
      auto slab = add_box(size, t2);
      if (slab.ok) set_corridor(slab.id, true, 0.4);
    }
  }
  std::unordered_map<std::string, std::string> spec_ids;
  for (int i = 0; i + 1 < sc->nport; i += 2) {
    const DemoPortSpec& pa = sc->ports[i];
    const DemoPortSpec& pb = sc->ports[i + 1];
    std::string skey = std::string(system_name(pa.sys)) + "_" + pa.solver + "_" +
                       std::to_string(static_cast<int>(pa.od_mm));
    if (!spec_ids.count(skey)) {
      Spec sp;
      sp.id = "s_" + skey;
      sp.od_mm = pa.od_mm;
      sp.r_min_mm = pa.r_min_mm;
      sp.sys = pa.sys;
      sp.solver = std::string(pa.solver) == "pipe" ? SolverKind::pipe : SolverKind::cable;
      add_spec(sp);
      spec_ids[skey] = sp.id;
    }
    Port a;
    a.id = "p" + std::to_string(i);
    a.p_local = {pa.x, pa.y, pa.z};
    a.axis_local = {pa.ax, pa.ay, pa.az};
    a.sys = pa.sys;
    a.spec_id = spec_ids[skey];
    Port b;
    b.id = "p" + std::to_string(i + 1);
    b.p_local = {pb.x, pb.y, pb.z};
    b.axis_local = {pb.ax, pb.ay, pb.az};
    b.sys = pb.sys;
    b.spec_id = spec_ids[skey];
    auto da = define_port(a);
    auto db = define_port(b);
    Json e = Json::obj();
    e.o["a"] = Json::str(da.id);
    e.o["b"] = Json::str(db.id);
    e.o["spec_id"] = Json::str(spec_ids[skey]);
    e.o["seed"] = Json::number(static_cast<double>(seed * 100 + static_cast<uint64_t>(i / 2)));
    pairs.a.push_back(std::move(e));
  }
  if (w.valid()) {
    Spec airs;
    airs.id = "s_open_pipe";
    airs.od_mm = 25;
    airs.r_min_mm = 50;
    airs.sys = SystemKind::water_potable;
    airs.solver = SolverKind::pipe;
    add_spec(airs);
    Port oa, ob;
    oa.id = "p_open_a";
    ob.id = "p_open_b";
    oa.p_local = {w.mn.x + 80, (w.mn.y + w.mx.y) * 0.5, w.mx.z + 250};
    ob.p_local = {oa.p_local.x + 400, oa.p_local.y, oa.p_local.z};
    oa.axis_local = {1, 0, 0};
    ob.axis_local = {-1, 0, 0};
    oa.sys = ob.sys = SystemKind::water_potable;
    oa.spec_id = ob.spec_id = airs.id;
    Xform at;
    at.t = {(oa.p_local.x + ob.p_local.x) * 0.5, oa.p_local.y, oa.p_local.z};
    auto air_tray = add_box({480, 80, 80}, at);
    if (air_tray.ok) set_corridor(air_tray.id, true, 0.4);
    auto da = define_port(oa);
    auto db = define_port(ob);
    Json pe = Json::obj();
    pe.o["a"] = Json::str(da.id);
    pe.o["b"] = Json::str(db.id);
    pe.o["spec_id"] = Json::str(airs.id);
    pe.o["seed"] = Json::number(static_cast<double>(seed * 100 + 99));
    pairs.a.push_back(std::move(pe));
    Port ta, tb;
    ta.id = "p_trap_a";
    tb.id = "p_trap_b";
    ta.p_local = {oa.p_local.x, oa.p_local.y + 250, oa.p_local.z};
    tb.p_local = {ob.p_local.x, ob.p_local.y + 250, ob.p_local.z};
    ta.axis_local = {1, 0, 0};
    tb.axis_local = {-1, 0, 0};
    ta.sys = tb.sys = SystemKind::water_potable;
    ta.spec_id = tb.spec_id = airs.id;
    Xform wall;
    wall.t = {(ta.p_local.x + tb.p_local.x) * 0.5, ta.p_local.y, ta.p_local.z};
    add_box({40, 120, 80}, wall);  // not prefer: manhattan must clash
    auto dta = define_port(ta);
    auto dtb = define_port(tb);
    Json te = Json::obj();
    te.o["a"] = Json::str(dta.id);
    te.o["b"] = Json::str(dtb.id);
    te.o["spec_id"] = Json::str(airs.id);
    te.o["seed"] = Json::number(static_cast<double>(seed * 100 + 98));
    pairs.a.push_back(std::move(te));
  }
  std::filesystem::path outp(out_path);
  std::filesystem::create_directories(outp.parent_path(), ec);
  if (!save_obrussa(*this, out_path, &serr)) {
    o.ok = false;
    o.code = "SAVE";
    o.error = serr;
    return o;
  }
  Json side = Json::obj();
  side.o["kind"] = Json::str(kind);
  side.o["seed"] = Json::number(static_cast<double>(seed));
  side.o["gen_ver"] = Json::number(gen_ver);
  if (gen_ver >= 2) {
    side.o["trays"] = trays;
    side.o["trays_dropped"] = Json::number(trays_dropped);
  }
  side.o["pairs"] = std::move(pairs);
  auto side_path = outp.string() + ".pairs.json";
  std::ofstream sf(side_path, std::ios::binary);
  if (!sf) {
    o.ok = false;
    o.code = "SIDECAR";
    return o;
  }
  sf << dump_json(side);
  o.id = out_path;
  o.extra.o["n_inst"] = Json::number(static_cast<double>(doc.instances.size()));
  o.extra.o["n_pair"] = Json::number(static_cast<double>(side.o["pairs"].a.size()));
  o.extra.o["pairs"] = side.o["pairs"];
  o.extra.o["gen_ver"] = Json::number(gen_ver);
  o.extra.o["trays"] = std::move(trays);
  o.extra.o["trays_dropped"] = Json::number(trays_dropped);
  return o;
}

namespace {

bool scene_vec3(const Json& v, Vec3* out) {
  if (v.kind != Json::ARR || v.a.size() != 3) return false;
  for (auto& x : v.a)
    if (x.kind != Json::NUM) return false;
  *out = {v.a[0].n, v.a[1].n, v.a[2].n};
  return true;
}

// pack names a file under OBRUSSA_PACKS_DIR and kind lands in report keys: letters, digits, '.', '_', '-'.
bool scene_word(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s)
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
          c == '-'))
      return false;
  return true;
}

// "" when build_scene can build every entry, else "<where>: <what>". Nothing is built before this passes.
std::string check_scene(const Json& sc) {
  if (sc.at("format").as_str() != "obrussa-scene") return "format: not obrussa-scene";
  if (sc.at("version").as_num(0) != 1) return "version: not 1";
  if (sc.at("units").as_str() != "mm") return "units: not mm";
  if (!scene_word(sc.at("pack").as_str())) return "pack: name";
  if (!scene_word(sc.at("kind").as_str())) return "kind: name";
  for (const char* k : {"boxes", "specs", "ports", "cables"})
    if (sc.at(k).kind != Json::ARR || sc.at(k).a.empty()) return std::string(k) + ": empty";
  std::unordered_set<std::string> boxes;
  for (size_t i = 0; i < sc.at("boxes").a.size(); ++i) {
    const Json& b = sc.at("boxes").a[i];
    const std::string n = b.at("name").as_str();
    const std::string w = "box " + (n.empty() ? std::to_string(i) : n);
    Vec3 at, size;
    if (n.empty()) return w + ": name";
    if (!boxes.insert(n).second) return w + ": duplicate";
    if (!scene_vec3(b.at("at"), &at)) return w + ": at";
    if (!scene_vec3(b.at("size"), &size) || size.x <= 0 || size.y <= 0 || size.z <= 0) return w + ": size";
    if (b.has("tray") && b.at("tray").kind != Json::BOOL) return w + ": tray";
  }
  std::unordered_set<std::string> specs;
  for (size_t i = 0; i < sc.at("specs").a.size(); ++i) {
    const Json& s = sc.at("specs").a[i];
    const std::string n = s.at("name").as_str();
    const std::string w = "spec " + (n.empty() ? std::to_string(i) : n);
    SystemKind sys;
    if (n.empty()) return w + ": name";
    if (!specs.insert(n).second) return w + ": duplicate";
    if (s.at("od_mm").as_num(0) <= 0) return w + ": od_mm";
    if (s.at("r_min_mm").as_num(0) <= 0) return w + ": r_min_mm";
    if (s.has("id_mm") && !(s.at("id_mm").kind == Json::NUM && s.at("id_mm").n >= 0)) return w + ": id_mm";
    if (s.has("slope_min") && s.at("slope_min").kind != Json::NUM) return w + ": slope_min";
    if (!parse_system(s.at("sys").as_str(), &sys)) return w + ": sys";
    if (s.at("solver").as_str() != "cable" && s.at("solver").as_str() != "pipe") return w + ": solver";
  }
  std::map<std::string, std::string> port_spec;
  for (size_t i = 0; i < sc.at("ports").a.size(); ++i) {
    const Json& p = sc.at("ports").a[i];
    const std::string n = p.at("name").as_str();
    const std::string w = "port " + (n.empty() ? std::to_string(i) : n);
    const std::string sp = p.at("spec").as_str();
    Vec3 at, ax;
    if (n.empty()) return w + ": name";
    if (port_spec.count(n)) return w + ": duplicate";
    if (!specs.count(sp)) return w + ": no spec " + sp;
    if (!scene_vec3(p.at("p"), &at)) return w + ": p";
    if (!scene_vec3(p.at("ax"), &ax) || ax.length2() < 1e-12) return w + ": axis";
    port_spec[n] = sp;
  }
  std::unordered_set<std::string> tags;
  for (size_t i = 0; i < sc.at("cables").a.size(); ++i) {
    const Json& c = sc.at("cables").a[i];
    const std::string t = c.at("tag").as_str();
    const std::string w = "cable " + (t.empty() ? std::to_string(i) : t);
    const std::string a = c.at("a").as_str(), b = c.at("b").as_str(), sp = c.at("spec").as_str();
    if (t.empty()) return w + ": tag";
    if (!tags.insert(t).second) return w + ": duplicate";
    if (!specs.count(sp)) return w + ": no spec " + sp;
    if (!port_spec.count(a)) return w + ": no port " + a;
    if (!port_spec.count(b)) return w + ": no port " + b;
    if (a == b) return w + ": same port";
    if (port_spec.at(a) != sp || port_spec.at(b) != sp) return w + ": spec";
  }
  return {};
}

}  // namespace

CmdOut Session::build_scene(const std::string& scene_path, const std::string& out_path) {
  CmdOut o;
  auto refuse = [&o](const char* code, const std::string& msg) {
    o.ok = false;
    o.code = code;
    o.error = msg;
    return o;
  };
  if (!occ_available()) return refuse("OCCT_DISABLED", "");
  if (scene_path.empty() || out_path.empty()) return refuse("BAD_PATH", "");
  {
    std::error_code xec;
    if (std::filesystem::exists(out_path, xec) || std::filesystem::exists(out_path + ".pairs.json", xec))
      return refuse("EXISTS", out_path);
  }
  std::ifstream in(scene_path, std::ios::binary);
  if (!in) return refuse("SCENE", scene_path + ": cannot read");
  std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  raw.erase(std::remove(raw.begin(), raw.end(), '\r'), raw.end());  // a CRLF checkout hashes the same
  std::string jerr;
  const Json sc = parse_json(raw, &jerr);
  if (!jerr.empty()) return refuse("SCENE", "json: " + jerr);
  const std::string bad = check_scene(sc);
  if (!bad.empty()) return refuse("SCENE", bad);
  const std::string pack_name = sc.at("pack").as_str();
  std::string perr;
  if (!load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + pack_name + ".json", &perr) || !perr.empty())
    return refuse("PACK", perr.empty() ? pack_name : perr);
  new_document();
  // The calls and their order are AddBox (SetCorridor after a tray), AddSpec, DefinePort over IPC.
  int n_tray = 0;
  for (auto& b : sc.at("boxes").a) {
    Vec3 at, size;
    scene_vec3(b.at("at"), &at);
    scene_vec3(b.at("size"), &size);
    Xform xf;
    xf.t = {at.x + size.x / 2, at.y + size.y / 2, at.z + size.z / 2};  // add_box centres the box on t
    const CmdOut bo = add_box(size, xf, b.at("name").as_str());
    if (!bo.ok) return bo;
    if (b.at("tray").as_bool(false)) {
      set_corridor(bo.id, true, 0.4);
      ++n_tray;
    }
  }
  std::map<std::string, std::string> spec_id, port_id;
  for (auto& j : sc.at("specs").a) {
    Spec sp;
    sp.od_mm = j.at("od_mm").n;
    sp.id_mm = j.at("id_mm").as_num(0);
    sp.r_min_mm = j.at("r_min_mm").n;
    sp.slope_min = j.at("slope_min").as_num(0);
    parse_system(j.at("sys").as_str(), &sp.sys);
    sp.solver = j.at("solver").as_str() == "pipe" ? SolverKind::pipe : SolverKind::cable;
    spec_id[j.at("name").as_str()] = add_spec(sp).id;
  }
  for (auto& j : sc.at("ports").a) {
    const Spec& sp = doc.specs.at(spec_id.at(j.at("spec").as_str()));
    Port p;
    scene_vec3(j.at("p"), &p.p_local);
    scene_vec3(j.at("ax"), &p.axis_local);
    p.sys = sp.sys;
    p.spec_id = sp.id;
    p.name = j.at("name").as_str();
    const CmdOut po = define_port(p);
    if (!po.ok) return po;
    port_id[p.name] = po.id;
  }
  Json pairs = Json::arr();
  for (auto& c : sc.at("cables").a) {
    Json e = Json::obj();
    e.o["a"] = Json::str(port_id.at(c.at("a").as_str()));
    e.o["b"] = Json::str(port_id.at(c.at("b").as_str()));
    e.o["spec_id"] = Json::str(spec_id.at(c.at("spec").as_str()));
    e.o["seed"] = Json::number(static_cast<double>(pairs.a.size()));
    e.o["tag"] = c.at("tag");
    pairs.a.push_back(std::move(e));
  }
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(out_path).parent_path(), ec);
  std::string serr;
  if (!save_obrussa(*this, out_path, &serr)) return refuse("SAVE", serr);
  // TrayNetEnum, TrayNetEval and TrayNetGraph read gen "scene" as they read GenTrayNet's gen "traynet".
  Json side = Json::obj();
  side.o["family"] = sc.at("kind");
  side.o["gen"] = Json::str("scene");
  side.o["kind"] = sc.at("kind");
  side.o["pack"] = sc.at("pack");
  side.o["pairs"] = pairs;
  side.o["scene_fnv"] = Json::str(fnv1a_hex(raw));
  side.o["split"] = Json::str("none");
  std::ofstream sf(out_path + ".pairs.json", std::ios::binary);
  if (!sf) return refuse("SIDECAR", out_path + ".pairs.json");
  sf << dump_json(side);
  o.id = out_path;
  o.extra.o["kind"] = sc.at("kind");
  o.extra.o["pack"] = sc.at("pack");
  o.extra.o["scene_fnv"] = side.o["scene_fnv"];
  o.extra.o["n_box"] = Json::number(static_cast<double>(sc.at("boxes").a.size()));
  o.extra.o["n_tray"] = Json::number(n_tray);
  o.extra.o["n_spec"] = Json::number(static_cast<double>(doc.specs.size()));
  o.extra.o["n_port"] = Json::number(static_cast<double>(doc.ports.size()));
  o.extra.o["n_pair"] = Json::number(static_cast<double>(pairs.a.size()));
  return o;
}

CmdOut Session::load_demo_scene(const std::string& kind, const std::string& step_path) {
  CmdOut o;
  const std::string k = kind.empty() ? std::string("demo") : kind;
  const DemoScene* sc = find_demo_scene(k.c_str());
  const DemoSceneUi* ui = find_demo_ui(k);
  if (!sc || !ui) {
    o.ok = false;
    o.code = "UNKNOWN_DEMO";
    o.error = k;
    return o;
  }
  if (pack.id != sc->pack_id) {
    Json lp = Json::obj();
    lp.o["path"] = Json::str(std::string(OBRUSSA_PACKS_DIR) + "/" + sc->pack_id + ".json");
    CmdOut po = apply("LoadPack", lp);
    if (!po.ok) return po;
  }
  const std::string path =
      step_path.empty()
          ? (std::filesystem::temp_directory_path() / ("obrussa_demo_" + k + ".step")).string()
          : step_path;
  std::string err;
  if (!write_demo_scene_step(path, k, &err, 0, true)) {
    o.ok = false;
    o.code = "WRITE";
    o.error = err;
    return o;
  }
  Json ij = Json::obj();
  ij.o["path"] = Json::str(path);
  CmdOut io = apply("ImportStep", ij);
  if (!io.ok) return io;
  Json trays = Json::arr();
  for (int i = 0; i < ui->ntray; ++i) {
    const DemoUiTray& t = ui->trays[i];
    Xform xf;
    xf.t = {(t.x0 + t.x1) * 0.5, (t.y0 + t.y1) * 0.5, (t.z0 + t.z1) * 0.5};
    CmdOut bo = add_box({t.x1 - t.x0, t.y1 - t.y0, t.z1 - t.z0}, xf, t.name);
    if (!bo.ok) return bo;
    CmdOut co = set_corridor(bo.id, true, 0.4);
    if (!co.ok) return co;
    trays.a.push_back(Json::str(bo.id));
  }
  std::map<int, std::string> spec_of;
  Json specs = Json::arr();
  Json ports = Json::arr();
  for (int i = 0; i < ui->nport; ++i) {
    const DemoUiPort& dp = ui->ports[i];
    std::string& sid = spec_of[static_cast<int>(dp.sys)];
    if (sid.empty()) {
      Spec s;
      s.od_mm = dp.od_mm;
      s.r_min_mm = dp.r_min_mm;
      s.sys = dp.sys;
      s.solver = std::string(dp.solver) == "pipe" ? SolverKind::pipe : SolverKind::cable;
      sid = add_spec(s).id;
      specs.a.push_back(Json::str(sid));
    }
    Port p;
    p.p_local = {dp.x, dp.y, dp.z};
    p.axis_local = {dp.ax, dp.ay, dp.az};
    p.sys = dp.sys;
    p.spec_id = sid;
    p.name = dp.name;
    CmdOut po = define_port(p);
    if (!po.ok) return po;
    ports.a.push_back(Json::str(po.id));
  }
  o.id = k;
  o.extra.o["pack_id"] = Json::str(pack.id);
  o.extra.o["n_inst"] = Json::number(static_cast<double>(doc.instances.size()));
  o.extra.o["trays"] = std::move(trays);
  o.extra.o["specs"] = std::move(specs);
  o.extra.o["ports"] = std::move(ports);
  return o;
}

CmdOut Session::baseline_run(const std::string& a_port, const std::string& b_port,
                             const std::string& spec_id) {
  CmdOut o;
  auto pitA = doc.ports.find(a_port);
  auto pitB = doc.ports.find(b_port);
  auto sit = doc.specs.find(spec_id);
  if (pitA == doc.ports.end() || pitB == doc.ports.end() || sit == doc.specs.end()) {
    o.ok = false;
    o.code = "BAD_REF";
    return o;
  }
  const double stub = 2.0 * sit->second.od_mm;
  Vec3 pa = port_world_p(doc, pitA->second);
  Vec3 aa = port_world_axis(doc, pitA->second);
  Vec3 pb = port_world_p(doc, pitB->second);
  Vec3 ba = port_world_axis(doc, pitB->second);
  Vec3 a1 = pa + aa * stub;
  Vec3 b1 = pb + ba * stub;
  Vec3 d = b1 - a1;
  const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  std::vector<Vec3> best;
  double bestL = 1e99;
  for (int p = 0; p < 6; ++p) {
    std::vector<Vec3> pts{pa, a1};
    Vec3 cur = a1;
    for (int k = 0; k < 3; ++k) {
      double t = axis_get(d, perm[p][k]);
      if (std::abs(t) < kEpsGeom) continue;
      Vec3 nxt = axis_add(cur, perm[p][k], t);
      pts.push_back(nxt);
      cur = nxt;
    }
    if ((pts.back() - b1).length2() > kEpsGeom) pts.push_back(b1);
    pts.push_back(pb);
    double L = 0;
    for (size_t i = 0; i + 1 < pts.size(); ++i) L += (pts[i + 1] - pts[i]).length();
    if (L + kEpsGeom < bestL) {
      bestL = L;
      best = std::move(pts);
    }
  }
  return sketch_run(a_port, b_port, spec_id, best);
}

namespace {

struct F1Gap {
  int n = 0, arc_over = 0, kinked = 0, tan_jump = 0, exit_arc = 0;
  int skew_1e6 = 0, skew_1e3 = 0, skew_2e2 = 0;
  int clash_risk = 0, clash_deep = 0, clash_deep_timeout = 0, clash_inexact = 0;
  int arc_degenerate = 0, exit_elbow = 0, any_n = 0, any_loose = 0, fillet_fail = 0;
  double tan_jump_max = 0;
};

struct F1Delta {
  int cable = 0, n_short = 0, unsat = 0, eligible = 0, would_reject = 0;
  int solved = 0, illegal = 0, fail = 0, solved_gap = 0, solved_clean = 0;
};

struct F1Sound {
  int ends = 0, viol_tray = 0, viol_island = 0;
  double min_margin_tray = 0, min_margin_island = 0;
};

struct F1S3 {
  std::map<std::string, int> adopt;
};

struct F1Acc {
  F1Gap cable, pipe, base_cable, base_pipe;
  std::vector<std::string> gap_at, bend_at, sound_at;
  std::vector<Json> bend_bound;
  F1Delta delta;
  F1Sound sound;
  F1S3 s3;
};

struct F1End {
  bool valid = false;
  double s_enter = -1, jumps = 0, L_first = 0;
};

double f1_ang(Vec3 u, Vec3 v) {
  if (u.length2() < 1e-24 || v.length2() < 1e-24) return 0;
  return std::acos(clampd(u.normalized().dot(v.normalized()), -1, 1));
}

double f1_sagitta(const Segment& s) {
  if (s.kind != SegmentKind::arc) return 0;
  bool deg = false;
  seg_true_length(s, &deg);
  if (deg) return 0;
  Vec3 u = s.a - s.arc_center, w = s.b - s.arc_center;
  const double theta = std::atan2(u.cross(w).length(), u.dot(w));
  return u.length() * (1.0 - std::cos(theta * 0.5));
}

double f1_tilt(const std::vector<Segment>& segs, Vec3 axA, Vec3 axB) {
  if (segs.empty()) return 0;
  const double ta = f1_ang(seg_true_tangent(segs[0], 0), axA);
  auto rev = reversed_segs(segs);
  const double tb = f1_ang(seg_true_tangent(rev[0], 0), axB);
  return std::max(ta, tb);
}

std::vector<Vec3> f1_simp(const std::vector<Vec3>& pts_in) {
  std::vector<Vec3> pts;
  for (auto& p : pts_in)
    if (pts.empty() || (p - pts.back()).length2() > 1e-12) pts.push_back(p);
  if (pts.size() < 2) return pts;
  std::vector<Vec3> simp;
  simp.push_back(pts.front());
  for (size_t i = 1; i + 1 < pts.size(); ++i) {
    Vec3 u = pts[i] - simp.back();
    Vec3 v = pts[i + 1] - pts[i];
    if (u.length2() < 1e-16 || v.length2() < 1e-16) continue;
    const double c = clampd(u.normalized().dot(v.normalized()), -1, 1);
    if (std::acos(c) < 0.02) continue;
    simp.push_back(pts[i]);
  }
  simp.push_back(pts.back());
  return simp;
}

bool f1_fillet_fail(const std::vector<Vec3>& pts_in, double r, double need) {
  if (fit_diag(pts_in, r).deficit < 0) return true;
  auto simp = f1_simp(pts_in);
  if (simp.size() < 2) return true;
  const size_t n = simp.size();
  auto T_at = [&](size_t i) {
    if (i == 0 || i + 1 >= n || r <= 0) return 0.0;
    Vec3 u = simp[i] - simp[i - 1];
    Vec3 v = simp[i + 1] - simp[i];
    if (u.length2() < 1e-16 || v.length2() < 1e-16) return 0.0;
    const double ang = std::acos(clampd(u.normalized().dot(v.normalized()), -1, 1));
    if (ang < 0.02) return 0.0;
    return r * std::tan(ang * 0.5);
  };
  const double L0 = (simp[1] - simp[0]).length();
  const double Llast = (simp[n - 1] - simp[n - 2]).length();
  const double t_first = n >= 3 ? T_at(1) : 0.0;
  const double t_last = n >= 3 ? T_at(n - 2) : 0.0;
  return L0 - t_first < need || Llast - t_last < need;
}

std::vector<Aabb> f1_prefer_boxes(const Document& d) {
  std::vector<Aabb> out;
  for (auto& kv : d.instances) {
    if (!is_prefer_corridor(d, kv.second)) continue;
    Aabb box = instance_aabb(d, kv.second);
    if (box.valid()) out.push_back(box);
  }
  return out;
}

struct F1Clash {
  bool risk = false, deep = false, timeout = false, inexact = false;
};

F1Clash f1_clash(const Document& d, const RulePack& pack, const Run& run, const Spec& spec,
                 const std::vector<Segment>& segs) {
  F1Clash c;
  const double eps = pack.eps_mm;
  const double rad = spec.od_mm * 0.5;
  const bool sweep = d.brep.count(run.id) && !d.brep.at(run.id).empty();
  for (auto& ik : d.instances) {
    const Instance& inst = ik.second;
    if (is_prefer_corridor(d, inst)) continue;
    Aabb box = instance_aabb(d, inst);
    double sample_min = 1e300;
    for (auto& seg : segs)
      sample_min = std::min(sample_min, segment_aabb_dist(seg.a, seg.b, box));
    if (!(sample_min - rad > eps)) continue;
    double true_min = 1e300;
    bool saw = false;
    for (auto& seg : segs) {
      const double sample = segment_aabb_dist(seg.a, seg.b, box);
      const double L = (seg.b - seg.a).length();
      if (sample - rad > eps + L / 32.0 + f1_sagitta(seg)) continue;
      saw = true;
      true_min = std::min(true_min, seg_true_aabb_dist(seg, box));
    }
    if (!saw || !(true_min - rad <= eps)) continue;
    c.risk = true;
    const bool ib = d.brep.count(inst.body_id) && !d.brep.at(inst.body_id).empty();
    if (!sweep || !ib) c.inexact = true;
    Check ck = clash_instance_exact(d, pack, run, inst);
    if (!ck.pass) {
      c.deep = true;
      if (ck.detail == "EXTREMA_TIMEOUT") c.timeout = true;
    }
  }
  return c;
}

F1End f1_end(const Document& d, const RulePack& pack, const Spec& spec,
             const std::vector<Segment>& segs, Vec3 axis) {
  F1End e;
  if (segs.empty() || segs[0].kind != SegmentKind::line) return e;
  if (f1_ang(seg_true_tangent(segs[0], 0), axis) > 1e-6) return e;
  e.L_first = seg_true_length(segs[0]);
  if (e.L_first < 2.0 * spec.od_mm - pack.eps_mm) return e;
  e.s_enter = first_support_true_mm(d, pack, spec, segs);
  if (e.s_enter < 0) return e;
  double s = 0;
  for (size_t i = 0; i < segs.size(); ++i) {
    if (s < e.s_enter && segs[i].kind == SegmentKind::arc) {
      bool deg = false;
      seg_true_length(segs[i], &deg);
      const double rho = (segs[i].a - segs[i].arc_center).length();
      if (deg || rho + pack.eps_mm < spec.r_min_mm) return e;
    }
    const double L = seg_true_length(segs[i]);
    if (i + 1 < segs.size() && s + L < e.s_enter) {
      const double ang = f1_ang(seg_true_tangent(segs[i], 1), seg_true_tangent(segs[i + 1], 0));
      if (ang > 0.02) return e;
      e.jumps += ang;
    }
    s += L;
  }
  e.valid = true;
  return e;
}

void f1_note_margin(F1Sound* s, double tray, double island) {
  if (s->ends == 0) {
    s->min_margin_tray = tray;
    s->min_margin_island = island;
  } else {
    s->min_margin_tray = std::min(s->min_margin_tray, tray);
    s->min_margin_island = std::min(s->min_margin_island, island);
  }
  ++s->ends;
}

Json f1_n(int n) { return Json::number(static_cast<double>(n)); }

Json f1_strs(const std::vector<std::string>& v) {
  Json a = Json::arr();
  for (auto& s : v) a.a.push_back(Json::str(s));
  return a;
}

void f1_measure(F1Acc* acc, const Document& doc, const RulePack& pack, const std::string& scene,
                const std::string& a, const std::string& b, const std::string& spec_id,
                const CmdOut& rec, const CmdOut& br, bool base_legal) {
  auto pa_it = doc.ports.find(a);
  auto pb_it = doc.ports.find(b);
  auto sp_it = doc.specs.find(spec_id);
  if (pa_it == doc.ports.end() || pb_it == doc.ports.end() || sp_it == doc.specs.end()) return;
  const Spec& sp = sp_it->second;
  const bool cable = sp.solver != SolverKind::pipe;
  const Vec3 pA = port_world_p(doc, pa_it->second);
  const Vec3 pB = port_world_p(doc, pb_it->second);
  const Vec3 axA = port_world_axis(doc, pa_it->second);
  const Vec3 axB = port_world_axis(doc, pb_it->second);
  const double eps = pack.eps_mm;
  const double ds = clip_sample_step_mm(pack, sp);
  const double S = pack.clip_span(sp.solver);
  const double E = pack.clip_end_mm;
  const double budget = S + E + 2 * eps + ds;
  const double short_lim = S + 2 * E + 3 * eps + ds;
  const bool solved = rec.ok && doc.runs.count(rec.id);
  std::vector<Segment> segs;
  bool arc_over = false, run_any = false;
  F1End endA, endB;
  if (solved) {
    const Run& run = doc.runs.at(rec.id);
    segs = run_segments(doc, rec.id);
    const double lim = S + eps;
    arc_over = clip_unsupported_true_mm(doc, pack, sp, segs) > lim;
    double max_j = 0;
    bool any_j = false;
    for (size_t i = 0; i + 1 < segs.size(); ++i) {
      const double ang = f1_ang(seg_true_tangent(segs[i], 1), seg_true_tangent(segs[i + 1], 0));
      any_j = true;
      max_j = std::max(max_j, ang);
      if (cable && ang <= 0.02) acc->cable.tan_jump_max = std::max(acc->cable.tan_jump_max, ang);
    }
    const bool kinked = max_j > 0.02;
    const bool tan_jump = any_j && max_j > 1e-6 && max_j <= 0.02;
    const bool exit_arc = !segs.empty() && (segs.front().kind == SegmentKind::arc ||
                                            segs.back().kind == SegmentKind::arc);
    const bool exit_elbow = !segs.empty() && (segs.front().kind == SegmentKind::elbow ||
                                              segs.back().kind == SegmentKind::elbow);
    bool deg = false;
    for (auto& s : segs) {
      bool one = false;
      seg_true_length(s, &one);
      if (one) deg = true;
    }
    const double tilt = f1_tilt(segs, axA, axB);
    const bool sk6 = tilt > 1e-6, sk3 = tilt > 1e-3, sk2 = tilt > 0.02;
    const F1Clash cl = f1_clash(doc, pack, run, sp, segs);
    std::vector<const char*> holes;
    if (cable) {
      F1Gap& g = acc->cable;
      ++g.n;
      if (arc_over) {
        ++g.arc_over;
        holes.push_back("arc_over");
      }
      if (kinked) {
        ++g.kinked;
        holes.push_back("kinked");
      }
      if (tan_jump) {
        ++g.tan_jump;
        holes.push_back("tan_jump");
      }
      if (exit_arc) {
        ++g.exit_arc;
        holes.push_back("exit_arc");
      }
      if (sk6) {
        ++g.skew_1e6;
        holes.push_back("skew_1e6");
      }
      if (sk3) {
        ++g.skew_1e3;
        holes.push_back("skew_1e3");
      }
      if (sk2) {
        ++g.skew_2e2;
        holes.push_back("skew_2e2");
      }
      if (cl.risk) {
        ++g.clash_risk;
        holes.push_back("clash_risk");
      }
      if (cl.deep) {
        ++g.clash_deep;
        holes.push_back("clash_deep");
      }
      if (cl.timeout) {
        ++g.clash_deep_timeout;
        holes.push_back("clash_deep_timeout");
      }
      if (cl.inexact) {
        ++g.clash_inexact;
        holes.push_back("clash_inexact");
      }
      if (deg) {
        ++g.arc_degenerate;
        holes.push_back("arc_degenerate");
      }
      run_any = arc_over || kinked || exit_arc || sk6 || cl.deep || deg;
      const bool loose = arc_over || kinked || exit_arc || sk2 || cl.deep || deg;
      if (run_any) ++g.any_n;
      if (loose) ++g.any_loose;
    } else {
      F1Gap& g = acc->pipe;
      ++g.n;
      if (exit_elbow) {
        ++g.exit_elbow;
        holes.push_back("exit_elbow");
      }
      if (sk6) {
        ++g.skew_1e6;
        holes.push_back("skew_1e6");
      }
      if (sk3) {
        ++g.skew_1e3;
        holes.push_back("skew_1e3");
      }
      if (sk2) {
        ++g.skew_2e2;
        holes.push_back("skew_2e2");
      }
      if (cl.risk) {
        ++g.clash_risk;
        holes.push_back("clash_risk");
      }
      if (cl.deep) {
        ++g.clash_deep;
        holes.push_back("clash_deep");
      }
      if (cl.timeout) {
        ++g.clash_deep_timeout;
        holes.push_back("clash_deep_timeout");
      }
      if (cl.inexact) {
        ++g.clash_inexact;
        holes.push_back("clash_inexact");
      }
      run_any = sk6 || cl.deep;
      const bool loose = sk2 || cl.deep;
      if (run_any) ++g.any_n;
      if (loose) ++g.any_loose;
    }
    if (run_any) {
      std::string hole;
      for (auto* h : holes) {
        if (!hole.empty()) hole += ',';
        hole += h;
      }
      acc->gap_at.push_back(scene + " " + a + " " + b + " " + spec_id + " " +
                            (cable ? "cable " : "pipe ") + hole);
    }
  }
  if (base_legal && doc.runs.count(br.id)) {
    auto bsegs = run_segments(doc, br.id);
    const double tilt = f1_tilt(bsegs, axA, axB);
    if (cable) {
      ++acc->base_cable.n;
      bool kink = false;
      for (size_t i = 0; i + 1 < bsegs.size(); ++i) {
        if (bsegs[i].kind != SegmentKind::line || bsegs[i + 1].kind != SegmentKind::line) continue;
        if (f1_ang(seg_true_tangent(bsegs[i], 1), seg_true_tangent(bsegs[i + 1], 0)) > 0.02)
          kink = true;
      }
      if (kink) ++acc->base_cable.kinked;
      std::vector<Vec3> pts;
      if (!bsegs.empty()) {
        pts.push_back(bsegs.front().a);
        for (auto& s : bsegs) pts.push_back(s.b);
      }
      if (f1_fillet_fail(pts, sp.r_min_mm, 2.0 * sp.od_mm - eps)) ++acc->base_cable.fillet_fail;
      if (tilt > 1e-6) ++acc->base_cable.skew_1e6;
    } else {
      ++acc->base_pipe.n;
      if (tilt > 1e-6) ++acc->base_pipe.skew_1e6;
    }
  }
  if (cable && solved) {
    auto islands = clip_support_islands(doc, pack, sp);
    auto trays = f1_prefer_boxes(doc);
    endA = f1_end(doc, pack, sp, segs, axA);
    endB = f1_end(doc, pack, sp, reversed_segs(segs), axB);
    auto note = [&](const F1End& e, Vec3 p, Vec3 axis, const char* which) {
      if (!e.valid) return;
      const double straight = std::min(2.0 * sp.od_mm, e.L_first);
      const double R = sp.r_min_mm - eps;
      auto tr = bend_lower_bound(p, axis, R, straight, trays);
      auto is = bend_lower_bound(p, axis, R, straight, islands);
      f1_note_margin(&acc->sound, e.s_enter - tr.lb, e.s_enter - is.lb);
      const bool vt = tr.lb > e.s_enter + 1e-6;
      const bool vi = is.lb > e.s_enter + 1e-6;
      if (vt) ++acc->sound.viol_tray;
      if (vi) ++acc->sound.viol_island;
      if (!vt && !vi) return;
      char buf[640];
      std::snprintf(buf, sizeof(buf),
                    "%s %s %s %s %s s_enter=%.2f lb_tray=%.2f lb_island=%.2f jumps=%.4f",
                    scene.c_str(), a.c_str(), b.c_str(), spec_id.c_str(), which, e.s_enter, tr.lb,
                    is.lb, e.jumps);
      acc->sound_at.push_back(buf);
    };
    note(endA, pA, axA, "A");
    note(endB, pB, axB, "B");
  }
  BendLb lbA, lbB, lbAt, lbBt;
  double eucA = 1e300, eucB = 1e300;
  bool have_lb = false;
  bool eligible = false;
  const bool cclip = !rec.ok && rec.code == "C-CLIP";
  if (cable) {
    ++acc->delta.cable;
    if ((pB - pA).length() <= short_lim) {
      ++acc->delta.n_short;
    } else if (clip_unsat(doc, pack, sp, pA, axA, pB, axB).why) {
      ++acc->delta.unsat;
    } else {
      ++acc->delta.eligible;
      eligible = true;
    }
  }
  if (eligible || cclip) {
    auto islands = clip_support_islands(doc, pack, sp);
    lbA = bend_lower_bound(pA, axA, sp.r_min_mm, 2.0 * sp.od_mm, islands);
    lbB = bend_lower_bound(pB, axB, sp.r_min_mm, 2.0 * sp.od_mm, islands);
    for (auto& box : islands) {
      eucA = std::min(eucA, segment_aabb_dist_exact(pA, pA, box));
      eucB = std::min(eucB, segment_aabb_dist_exact(pB, pB, box));
    }
    if (cclip) {
      auto trays = f1_prefer_boxes(doc);
      lbAt = bend_lower_bound(pA, axA, sp.r_min_mm, 2.0 * sp.od_mm, trays);
      lbBt = bend_lower_bound(pB, axB, sp.r_min_mm, 2.0 * sp.od_mm, trays);
    }
    have_lb = true;
  }
  if (eligible && have_lb && (lbA.lb > budget || lbB.lb > budget)) {
    ++acc->delta.would_reject;
    if (rec.ok) ++acc->delta.solved;
    else if (rec.code.rfind("C-", 0) == 0) ++acc->delta.illegal;
    else ++acc->delta.fail;
    if (rec.ok && run_any) ++acc->delta.solved_gap;
    if (rec.ok && !arc_over) {
      const bool a_rej = lbA.lb > budget;
      const bool b_rej = lbB.lb > budget;
      bool clean = true;
      if (a_rej) clean = endA.valid;
      if (b_rej) clean = clean && endB.valid;
      if (clean) ++acc->delta.solved_clean;
    }
    char buf[640];
    std::snprintf(buf, sizeof(buf), "%s %s %s %s %s lbA=%.2f(%s) lbB=%.2f(%s) budget=%.2f",
                  scene.c_str(), a.c_str(), b.c_str(), spec_id.c_str(),
                  rec.ok ? "solved" : rec.code.rfind("C-", 0) == 0 ? "illegal" : "fail", lbA.lb,
                  lbA.term, lbB.lb, lbB.term, budget);
    acc->bend_at.push_back(buf);
  }
  if (cclip && have_lb) {
    Json row = Json::obj();
    row.o["at"] = Json::str(scene + " " + a + " " + b);
    row.o["spec"] = Json::str(spec_id);
    row.o["lbA"] = Json::number(lbA.lb);
    row.o["termA"] = Json::str(lbA.term);
    row.o["lbB"] = Json::number(lbB.lb);
    row.o["termB"] = Json::str(lbB.term);
    row.o["lbA_tray"] = Json::number(lbAt.lb);
    row.o["lbB_tray"] = Json::number(lbBt.lb);
    row.o["eucA"] = Json::number(eucA);
    row.o["eucB"] = Json::number(eucB);
    row.o["budget"] = Json::number(budget);
    row.o["reject"] = Json::boolean(lbA.lb > budget || lbB.lb > budget);
    acc->bend_bound.push_back(std::move(row));
  }
  const bool stamped = rec.extra.has("solve_origin");
  std::string adopt = "none/fail";
  if (stamped) {
    std::string origin = rec.extra.at("solve_origin").as_str("none");
    if (origin.empty()) origin = "none";
    const int ci = static_cast<int>(rec.extra.at("solve_cand_i").as_num(-1));
    const char* kind = rec.ok ? "solved" : rec.code.rfind("C-", 0) == 0 ? "illegal" : "fail";
    if (rec.ok && ci > 0) adopt = "c" + std::to_string(ci) + ":";
    else adopt.clear();
    adopt += origin;
    adopt += "/";
    adopt += kind;
  }
  ++acc->s3.adopt[adopt];
}

Json f1_gap_json(const F1Acc& acc) {
  auto cable = [](const F1Gap& g) {
    Json j = Json::obj();
    j.o["n"] = f1_n(g.n);
    j.o["arc_over"] = f1_n(g.arc_over);
    j.o["kinked"] = f1_n(g.kinked);
    j.o["tan_jump"] = f1_n(g.tan_jump);
    j.o["tan_jump_max"] = Json::number(g.tan_jump_max);
    j.o["exit_arc"] = f1_n(g.exit_arc);
    j.o["skew_1e6"] = f1_n(g.skew_1e6);
    j.o["skew_1e3"] = f1_n(g.skew_1e3);
    j.o["skew_2e2"] = f1_n(g.skew_2e2);
    j.o["clash_risk"] = f1_n(g.clash_risk);
    j.o["clash_deep"] = f1_n(g.clash_deep);
    j.o["clash_deep_timeout"] = f1_n(g.clash_deep_timeout);
    j.o["clash_inexact"] = f1_n(g.clash_inexact);
    j.o["arc_degenerate"] = f1_n(g.arc_degenerate);
    j.o["any"] = f1_n(g.any_n);
    j.o["any_loose"] = f1_n(g.any_loose);
    return j;
  };
  auto pipe = [](const F1Gap& g) {
    Json j = Json::obj();
    j.o["n"] = f1_n(g.n);
    j.o["exit_elbow"] = f1_n(g.exit_elbow);
    j.o["skew_1e6"] = f1_n(g.skew_1e6);
    j.o["skew_1e3"] = f1_n(g.skew_1e3);
    j.o["skew_2e2"] = f1_n(g.skew_2e2);
    j.o["clash_risk"] = f1_n(g.clash_risk);
    j.o["clash_deep"] = f1_n(g.clash_deep);
    j.o["clash_deep_timeout"] = f1_n(g.clash_deep_timeout);
    j.o["clash_inexact"] = f1_n(g.clash_inexact);
    j.o["any"] = f1_n(g.any_n);
    j.o["any_loose"] = f1_n(g.any_loose);
    return j;
  };
  Json j = Json::obj();
  j.o["cable"] = cable(acc.cable);
  j.o["pipe"] = pipe(acc.pipe);
  Json bc = Json::obj();
  bc.o["n"] = f1_n(acc.base_cable.n);
  bc.o["kinked"] = f1_n(acc.base_cable.kinked);
  bc.o["fillet_fail"] = f1_n(acc.base_cable.fillet_fail);
  bc.o["skew_1e6"] = f1_n(acc.base_cable.skew_1e6);
  j.o["baseline_cable"] = std::move(bc);
  Json bp = Json::obj();
  bp.o["n"] = f1_n(acc.base_pipe.n);
  bp.o["skew_1e6"] = f1_n(acc.base_pipe.skew_1e6);
  j.o["baseline_pipe"] = std::move(bp);
  return j;
}

Json f1_delta_json(const F1Delta& d) {
  Json j = Json::obj();
  j.o["cable"] = f1_n(d.cable);
  j.o["short"] = f1_n(d.n_short);
  j.o["unsat"] = f1_n(d.unsat);
  j.o["eligible"] = f1_n(d.eligible);
  j.o["would_reject"] = f1_n(d.would_reject);
  j.o["would_reject_solved"] = f1_n(d.solved);
  j.o["would_reject_illegal"] = f1_n(d.illegal);
  j.o["would_reject_fail"] = f1_n(d.fail);
  j.o["would_reject_solved_gap"] = f1_n(d.solved_gap);
  j.o["would_reject_solved_clean"] = f1_n(d.solved_clean);
  return j;
}

Json f1_hist(const std::map<std::string, int>& m) {
  Json j = Json::obj();
  for (auto& kv : m) j.o[kv.first] = f1_n(kv.second);
  return j;
}

std::string pair_outcome_of(const CmdOut& rec) {
  if (rec.ok) return "solved";
  if (rec.code.rfind("C-", 0) == 0) return "illegal:" + rec.code;
  std::string code = rec.code.empty() ? "UNKNOWN" : rec.code;
  if (!rec.error.empty() && (code == "START_BLOCKED" || code == "GOAL_BLOCKED")) code += ":" + rec.error;
  return "fail:" + code;
}

Json f1_sound_json(const F1Sound& s) {
  Json j = Json::obj();
  j.o["ends"] = f1_n(s.ends);
  j.o["viol_tray"] = f1_n(s.viol_tray);
  j.o["viol_island"] = f1_n(s.viol_island);
  j.o["min_margin_tray"] = Json::number(s.min_margin_tray);
  j.o["min_margin_island"] = Json::number(s.min_margin_island);
  return j;
}

// One half of the frozen split. Counted at the same sites as the headline, so the halves add up.
struct BenchHalf {
  int n_scene = 0, n_pair = 0, solved = 0, illegal = 0;
  int base_solved = 0, base_illegal = 0, base_legal = 0;
  std::map<std::string, int> fail, clip_aim;
  std::vector<double> jsL, jsB, jbL, jbB;
};

Json bench_half_json(const BenchHalf& h) {
  auto hist = [](const std::map<std::string, int>& m) {
    Json j = Json::obj();
    for (auto& kv : m) j.o[kv.first] = Json::number(static_cast<double>(kv.second));
    return j;
  };
  Json base = Json::obj();
  base.o["solved"] = Json::number(static_cast<double>(h.base_solved));
  base.o["illegal"] = Json::number(static_cast<double>(h.base_illegal));
  base.o["legal"] = Json::number(static_cast<double>(h.base_legal));
  Json compared = Json::obj();
  compared.o["n_pair"] = Json::number(static_cast<double>(h.jsL.size()));
  compared.o["solver_median_length_mm"] = Json::number(median_of(h.jsL));
  compared.o["baseline_median_length_mm"] = Json::number(median_of(h.jbL));
  compared.o["solver_median_bends"] = Json::number(median_of(h.jsB));
  compared.o["baseline_median_bends"] = Json::number(median_of(h.jbB));
  compared.o["solver_missed"] =
      Json::number(static_cast<double>(h.base_legal - static_cast<int>(h.jsL.size())));
  Json j = Json::obj();
  j.o["baseline"] = std::move(base);
  j.o["clip_aim"] = hist(h.clip_aim);
  j.o["compared"] = std::move(compared);
  j.o["fail"] = hist(h.fail);
  j.o["illegal"] = Json::number(static_cast<double>(h.illegal));
  j.o["n_pair"] = Json::number(static_cast<double>(h.n_pair));
  j.o["n_scene"] = Json::number(static_cast<double>(h.n_scene));
  j.o["solved"] = Json::number(static_cast<double>(h.solved));
  return j;
}

}  // namespace

CmdOut Session::bench_corpus(const std::string& dir, const std::string& split_only, bool ranker,
                             bool tn_fallback_on, int lanes) {
  struct ProbeOn {
    bool prev;
    ProbeOn() : prev(solver_probe()) { set_solver_probe(true); }
    ~ProbeOn() { set_solver_probe(prev); }
  } probe_on;
  struct RankerOn {
    bool* flag;
    bool prev;
    RankerOn(bool* f, bool on) : flag(f), prev(*f) { *f = on; }
    ~RankerOn() { *flag = prev; }
  } ranker_on_(&ranker_on, ranker);
  FlagScope tn_fallback_scope(&tn_fallback, tn_fallback_on);
  IntScope tn_lanes_scope(&tn_lanes, tn_fallback_on ? std::max(0, lanes) : 0);
  std::map<std::string, int> tn_fallback_hist;
  std::map<std::string, int> tn_lane_hist;
  std::map<std::string, int> tn_lane_why;
  std::map<std::string, int> tn_lane_recheck;
  CmdOut o;
  if (!split_only.empty() && split_only != "train" && split_only != "test") {
    o.ok = false;
    o.code = "BAD_ARG";
    o.error = "split: train or test";
    return o;
  }
  int n_scene_run = 0;
  std::map<std::string, int> rk_alt, rk_choice_kind;
  std::vector<std::string> rk_took_at;
  int rk_ran = 0, rk_fired = 0;
  double rk_gain_sum = 0;
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) {
    o.ok = false;
    o.code = "BAD_DIR";
    return o;
  }
  std::vector<fs::path> files;
  for (auto& e : fs::directory_iterator(dir))
    if (e.path().extension() == ".obrussa") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  std::vector<double> slen, sben, blen, bben, jsL, jsB, jbL, jbB;
  // Cables and pipes differ structurally in what they can achieve. For a cable, finish() pulls the line with
  // simplify() and it can come out shorter than Manhattan; a pipe is forced to the axes by ortho_bridge(), so in
  // free space its length can only equal Manhattan. Mixing the two in one median lets the pipes' ties cover
  // the cables' advantage (the corpus is 680 pipes : 320 cables).
  std::vector<double> cabsL, cabsB, cabbL, cabbB, pipsL, pipsB, pipbL, pipbB;
  int n_pair = 0, solver_solved = 0, solver_illegal = 0, base_solved = 0, base_illegal = 0;
  int base_legal_n = 0;
  // Counting the failures as one lump mixes "there is no path" with "a rule was hit". They are different defects.
  std::map<std::string, int> solver_fail, base_fail, missed_fail, clip_class, clip_why, fit_why,
      clip_via_miss, waste_via, clip_fit, clip_n_tray, clip_aim;
  std::vector<std::string> clash_at, clip_at, fill_at;
  std::map<std::string, int> clip_construct;
  // The 1 s wall-clock cut sets the number of candidates (solver.cpp). Only a pair whose c0 is not verified depends
  // on load. time_cut_at holds those where the cut fired (cut=1) or two or more candidates came out. The rest have
  // one candidate whatever the clock: a later one is blocked at the exit the earlier one occupies, or has no path.
  std::map<std::string, int> cand_n_tried, cand_i, cand_cut, exit_knees;
  std::vector<std::string> clip_construct_at, pair_outcome, time_cut_at, exit_knees_at;
  // Why recommend_run refused before the solver. bend_a/bend_b leave the lower bound and the budget as rows.
  std::map<std::string, int> no_support;
  std::vector<std::string> no_support_at;
  // Pairs refused before the solver: equipment blocks the port's straight stub (stub_clash). Rows keep bound and limit.
  std::map<std::string, int> stub_refused;
  std::vector<std::string> stub_refused_at;
  std::vector<Json> clip_why_detail, clip_bound, clip_island, stub_clash_rows;
  int would_reject_solved = 0, would_reject_illegal = 0, would_reject_fail = 0;
  int stub_reject_solved = 0, stub_reject_illegal = 0, stub_reject_fail = 0;
  std::vector<std::string> pair_hash;
  F1Acc f1;
  BenchHalf half_train, half_test, half_none;
  int n_v1 = 0, n_v2 = 0;
  int tray_n = 0, tray_same = 0, tray_shrunk = 0, tray_moved = 0, tray_moved_shrunk = 0, tray_dropped = 0;
  const std::string split_path = OBRUSSA_SPLIT_FILE;
  std::ifstream split_in(split_path, std::ios::binary);
  if (!split_in) {
    o.ok = false;
    o.code = "SPLIT";
    o.error = split_path;
    return o;
  }
  std::string split_raw((std::istreambuf_iterator<char>(split_in)), std::istreambuf_iterator<char>());
  split_raw.erase(std::remove(split_raw.begin(), split_raw.end(), '\r'), split_raw.end());
  std::string split_jerr;
  Json split_doc = parse_json(split_raw, &split_jerr);
  if (!split_jerr.empty() || split_doc.at("train").kind != Json::ARR || split_doc.at("test").kind != Json::ARR) {
    o.ok = false;
    o.code = "SPLIT";
    o.error = split_jerr.empty() ? split_path : split_path + " " + split_jerr;
    return o;
  }
  const std::string split_id = split_doc.at("id").as_str();
  const std::string split_fnv = fnv1a_hex(split_raw);
  std::unordered_set<std::string> split_test, split_train;
  for (auto& k : split_doc.at("test").a) split_test.insert(k.as_str());
  for (auto& k : split_doc.at("train").a) split_train.insert(k.as_str());
  for (auto& fp : files) {
    std::string err;
    if (!load_obrussa(this, fp.string(), &err)) {
      o.ok = false;
      o.code = "LOAD";
      o.error = fp.string() + " " + err;
      return o;
    }
    if (!doc.rule_pack_id.empty()) {
      std::string ppath = std::string(OBRUSSA_PACKS_DIR) + "/" + doc.rule_pack_id + ".json";
      std::string perr;
      load_pack_file(ppath, &perr);
    }
    auto sidep = fp.string() + ".pairs.json";
    std::ifstream sf(sidep);
    if (!sf) {
      o.ok = false;
      o.code = "SIDECAR";
      o.error = sidep;
      return o;
    }
    std::string raw((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    std::string jerr;
    Json side = parse_json(raw, &jerr);
    if (!jerr.empty() || side.at("pairs").kind != Json::ARR) {
      o.ok = false;
      o.code = "SIDECAR";
      o.error = jerr;
      return o;
    }
    const std::string skind = side.at("kind").as_str();
    BenchHalf* half = split_test.count(skind) ? &half_test : split_train.count(skind) ? &half_train : &half_none;
    if (!split_only.empty() && half != (split_only == "train" ? &half_train : &half_test)) continue;
    ++n_scene_run;
    ++half->n_scene;
    if (side.has("gen_ver") && side.at("gen_ver").as_num(0) >= 2) {
      ++n_v2;
      if (side.at("trays").kind == Json::ARR) {
        for (auto& t : side.at("trays").a) {
          ++tray_n;
          if (t.at("drop").as_bool(false))
            ++tray_dropped;
          else if (t.at("attempt").as_num(0) > 0)
            ++(t.at("full").as_bool(false) ? tray_moved : tray_moved_shrunk);
          else if (t.at("attempt").as_num(0) == 0)
            ++(t.at("full").as_bool(false) ? tray_same : tray_shrunk);
        }
      }
    } else {
      ++n_v1;
    }
    for (auto& e : side.at("pairs").a) {
      ++n_pair;
      ++half->n_pair;
      const auto a = e.at("a").as_str();
      const auto b = e.at("b").as_str();
      const auto spec = e.at("spec_id").as_str();
      const auto seed = static_cast<uint64_t>(e.at("seed").as_num(0));
      auto br = baseline_run(a, b, spec);
      bool base_legal = false;
      double bL = 0, bBd = 0;
      if (!br.ok) {
        ++base_fail[br.code.empty() ? "UNKNOWN" : br.code];
      } else {
        ++base_solved;
        ++half->base_solved;
        auto it = doc.runs.find(br.id);
        if (it != doc.runs.end()) {
          auto segs = run_segments(doc, br.id);
          bL = path_true_length_mm(segs);
          bBd = static_cast<double>(path_bend_count(segs));
          blen.push_back(bL);
          bben.push_back(bBd);
          auto vr = verify_run(doc, pack, it->second);
          if (!vr.ok) {
            ++base_illegal;
            ++half->base_illegal;
          } else {
            base_legal = true;
            ++base_legal_n;
            ++half->base_legal;
          }
        }
      }
      auto rec = recommend_run(a, b, spec, seed);
      if (tn_fallback_on && rec.extra.has("tn_fallback"))
        ++tn_fallback_hist[rec.extra.at("tn_fallback").as_str()];
      if (tn_lanes > 0 && rec.extra.has("tn_fallback_lane")) {
        char key[24];
        std::snprintf(key, sizeof key, "%+d", static_cast<int>(rec.extra.at("tn_fallback_lane").as_num(0)));
        ++tn_lane_hist[key];
      }
      if (tn_lanes > 0 && rec.extra.has("tn_fallback_codes"))
        for (const auto& kv : rec.extra.at("tn_fallback_codes").o)
          tn_lane_why[kv.first] += static_cast<int>(kv.second.as_num(0));
      if (ranker && rec.extra.at("ranker_ran").as_bool(false)) {
        ++rk_ran;
        if (rec.extra.has("ranker_choice")) {
          const std::string ch = rec.extra.at("ranker_choice").as_str();
          ++rk_choice_kind[ch.substr(0, ch.rfind('/'))];
        }
        if (rec.extra.at("ranker_fired").as_bool(false)) {
          ++rk_fired;
          ++rk_alt[rec.extra.at("ranker_alt").as_str()];
        }
        if (rec.extra.at("ranker_alt").as_str() == "took") {
          const double gain = rec.extra.at("ranker_gain").as_num(0);
          rk_gain_sum += gain;
          char buf[1024];
          std::snprintf(buf, sizeof buf, "%s %s %s %s gain=%.4f margin=%.6f", fp.filename().string().c_str(),
                        a.c_str(), b.c_str(), rec.extra.at("ranker_choice").as_str().c_str(), gain,
                        rec.extra.at("ranker_margin").as_num(0));
          rk_took_at.push_back(buf);
        }
      }
      ++clip_aim[rec.extra.at("solve_aim").as_str("aimed_none")];
      ++half->clip_aim[rec.extra.at("solve_aim").as_str("aimed_none")];
      pair_outcome.push_back(fp.filename().string() + " " + a + " " + b + " " + pair_outcome_of(rec));
      if (rec.code == "NO_SUPPORT") {
        ++no_support[rec.error];
        if (rec.extra.has("bound")) {
          char buf[4096];
          std::snprintf(buf, sizeof(buf), "%s %s %s %s %s lb=%.4f budget=%.4f bound=%s",
                        fp.filename().string().c_str(), a.c_str(), b.c_str(), spec.c_str(),
                        rec.error.c_str(), rec.extra.at("meas").as_num(), rec.extra.at("limit").as_num(),
                        rec.extra.at("bound").as_str().c_str());
          no_support_at.push_back(buf);
        }
      }
      if (rec.extra.has("stub")) {
        ++stub_refused[rec.code + ":" + rec.error];
        char buf[4096];
        std::snprintf(buf, sizeof(buf), "%s %s %s %s %s:%s stub=%s meas=%.6f limit=%.6f inst=%s",
                      fp.filename().string().c_str(), a.c_str(), b.c_str(), spec.c_str(), rec.code.c_str(),
                      rec.error.c_str(), rec.extra.at("stub").as_str().c_str(), rec.extra.at("meas").as_num(),
                      rec.extra.at("limit").as_num(), rec.extra.at("inst").as_str().c_str());
        stub_refused_at.push_back(buf);
      }
      if (rec.extra.has("n_tried")) {
        const int nt = static_cast<int>(rec.extra.at("n_tried").as_num(0));
        const int ci = static_cast<int>(rec.extra.at("solve_cand_i").as_num(-1));
        const bool cut = rec.extra.at("solve_time_cut").as_bool(false);
        const std::string ck = rec.extra.at("solve_origin").as_str("") == "construct" ? "construct"
                               : ci == -2 ? "ranked"
                               : ci < 0   ? "none"
                                          : "c" + std::to_string(ci);
        ++cand_n_tried[std::to_string(nt)];
        ++cand_i[ck];
        ++cand_cut[cut ? "cut" : "no_cut"];
        const int kn = static_cast<int>(rec.extra.at("solve_knees").as_num(0));
        const std::string kt = kn < 0 ? "construct" : kn == 1 ? "a" : kn == 2 ? "b" : kn == 3 ? "ab" : "none";
        ++exit_knees[kt + (rec.ok ? ":ok" : ":fail")];
        if (kn > 0)
          exit_knees_at.push_back(fp.filename().string() + " " + a + " " + b + " knees=" + kt + " " +
                                  pair_outcome_of(rec));
        if (ck != "c0" && (cut || nt > 1))
          time_cut_at.push_back(fp.filename().string() + " " + a + " " + b + " n_tried=" +
                                std::to_string(nt) + " cut=" + (cut ? "1" : "0") + " cand=" + ck +
                                " " + pair_outcome_of(rec));
      }
      if (rec.extra.has("construct")) {
        ++clip_construct["gate"];
        ++clip_construct[rec.extra.at("construct").as_str()];
        if (rec.extra.has("construct_lane"))
          ++clip_construct["lane:" + rec.extra.at("construct_lane").as_str()];
        const double nfin = rec.extra.at("construct_n_final").as_num(0);
        if (nfin > 0) {
          ++clip_construct["found"];
          ++clip_construct[std::string("kind:") + rec.extra.at("construct_kind").as_str()];
        }
        const bool has_fin = nfin > 0;
        char line[512];
        std::snprintf(
            line, sizeof line,
            "%s %s %s %s %s kind=%s n_final=%d i=%d L=%.2f clip=%.2f clip_true=%.2f clear=%.3f ea=%d eb=%d cand=%d",
            fp.filename().string().c_str(), a.c_str(), b.c_str(), spec.c_str(),
            rec.extra.at("construct").as_str().c_str(), rec.extra.at("construct_kind").as_str().c_str(),
            static_cast<int>(nfin), static_cast<int>(rec.extra.at("construct_i").as_num(-1)),
            has_fin ? rec.extra.at("construct_L").as_num(0) : 0.0,
            has_fin ? rec.extra.at("construct_clip").as_num(0) : 0.0,
            has_fin ? rec.extra.at("construct_clip_true").as_num(0) : 0.0,
            has_fin ? rec.extra.at("construct_clear").as_num(0) : 0.0,
            static_cast<int>(rec.extra.at("construct_n_entry_a").as_num(0)),
            static_cast<int>(rec.extra.at("construct_n_entry_b").as_num(0)),
            static_cast<int>(rec.extra.at("construct_n_cand").as_num(0)));
        std::string row = line;
        if (rec.extra.has("construct_lane")) {
          auto n = [&](const char* k) {
            return std::to_string(static_cast<int>(rec.extra.at(k).as_num(0)));
          };
          row += " lane=" + rec.extra.at("construct_lane").as_str() + " la=" + n("construct_n_lane_a") +
                 " lb=" + n("construct_n_lane_b") + " lc=" + n("construct_n_lane_cand");
        }
        clip_construct_at.push_back(row);
      }
      {
        auto pa_it = doc.ports.find(a);
        auto pb_it = doc.ports.find(b);
        auto sp_it = doc.specs.find(spec);
        if (pa_it != doc.ports.end() && pb_it != doc.ports.end() && sp_it != doc.specs.end()) {
          const Vec3 pa = port_world_p(doc, pa_it->second);
          const Vec3 pb = port_world_p(doc, pb_it->second);
          const std::string cur = rec.code == "NO_SUPPORT" ? rec.error : "";
          // recommend_run gates on clip_unsat since V-b: a row here means the gate and the bound
          // disagree.
          const ClipUnsat cu = clip_unsat(doc, pack, sp_it->second, pa, port_world_axis(doc, pa_it->second),
                                          pb, port_world_axis(doc, pb_it->second));
          const std::string neu = cu.why ? cu.why : "";
          const std::string outcome = pair_outcome_of(rec);
          const std::string scene = fp.filename().string();
          if (cur != neu) {
            const auto islands = clip_superset_islands(doc, pack, sp_it->second);
            double dA = 1e300, dB = 1e300;
            for (const auto& isl : islands) {
              dA = std::min(dA, segment_aabb_dist(pa, pa, isl));
              dB = std::min(dB, segment_aabb_dist(pb, pb, isl));
            }
            Json row = Json::obj();
            row.o["at"] = Json::str(scene + " " + a + " " + b);
            row.o["spec"] = Json::str(spec);
            row.o["outcome"] = Json::str(outcome);
            row.o["cur"] = Json::str(cur);
            row.o["new"] = Json::str(neu);
            row.o["n_island"] = Json::number(static_cast<double>(islands.size()));
            row.o["dA"] = Json::number(dA >= 1e300 ? 0 : dA);
            row.o["dB"] = Json::number(dB >= 1e300 ? 0 : dB);
            row.o["budget"] = Json::number(cu.budget);
            if (cu.a.box >= 0) {
              row.o["lbA"] = Json::number(cu.a.lb);
              row.o["termA"] = Json::str(cu.a.term);
              row.o["lbB"] = Json::number(cu.b.lb);
              row.o["termB"] = Json::str(cu.b.term);
            }
            clip_island.push_back(std::move(row));
          }
          if (cur.empty() && !neu.empty()) {
            if (outcome == "solved") ++would_reject_solved;
            else if (outcome.rfind("illegal:", 0) == 0)
              ++would_reject_illegal;
            else
              ++would_reject_fail;
          }
          // recommend_run gates on stub_clash after clip_unsat since V-c: a row here means the gate
          // and the bound disagree.
          const StubClash sc = stub_clash(doc, pack, sp_it->second, pa,
                                          port_world_axis(doc, pa_it->second), pb,
                                          port_world_axis(doc, pb_it->second));
          const std::string cur_s =
              rec.extra.has("stub") ? (rec.code == "START_BLOCKED" ? "a" : "b") : "";
          const std::string neu_s = (cu.why || !sc.port) ? "" : sc.port;
          if (cur_s != neu_s) {
            Json row = Json::obj();
            row.o["at"] = Json::str(scene + " " + a + " " + b);
            row.o["spec"] = Json::str(spec);
            row.o["outcome"] = Json::str(outcome);
            row.o["cur"] = Json::str(cur_s);
            row.o["new"] = Json::str(neu_s);
            row.o["at_port"] = Json::boolean(sc.at_port);
            row.o["inst"] = Json::str(sc.inst);
            row.o["sd"] = Json::number(sc.sd);
            row.o["reach"] = Json::number(sc.reach);
            row.o["limit"] = Json::number(sc.limit);
            stub_clash_rows.push_back(std::move(row));
          }
          if (cur_s.empty() && !neu_s.empty()) {
            if (outcome == "solved") ++stub_reject_solved;
            else if (outcome.rfind("illegal:", 0) == 0)
              ++stub_reject_illegal;
            else
              ++stub_reject_fail;
          }
        }
      }
      auto sp_end = doc.specs.find(spec);
      if (sp_end != doc.specs.end() && sp_end->second.sys == SystemKind::water_waste) {
        std::string end = rec.ok ? "ok" : (rec.code.empty() ? "UNKNOWN" : rec.code);
        if (!rec.ok && !rec.error.empty() && (rec.code == "START_BLOCKED" || rec.code == "GOAL_BLOCKED"))
          end += ":" + rec.error;
        const char* kind = rec.extra.at("solve_via_dip").as_bool(false) ? "dip"
                           : rec.extra.at("solve_via").as_bool(false)   ? "ride"
                                                                       : "none";
        ++waste_via["n"];
        ++waste_via[kind];
        ++waste_via[std::string(kind) + "/" + end];
      }
      if (!rec.ok) {
        // ingest_solve leaves no record at all when verification fails ("fail-closed: no record").
        // So an illegal path from the solver is observed only here, as VERIFY.
        std::string code = rec.code.empty() ? "UNKNOWN" : rec.code;
        // START_BLOCKED is a code that lumps three causes together. detail says which one it is.
        if (!rec.error.empty() && (code == "START_BLOCKED" || code == "GOAL_BLOCKED"))
          code += ":" + rec.error;
        ++solver_fail[code];
        ++half->fail[code];
        // fill_verify_fail overwrites o.code, "VERIFY", with the name of the predicate that failed.
        // So a verification failure is observed only as a code that starts with "C-".
        if (code.rfind("C-", 0) == 0) {
          ++solver_illegal;
          ++half->illegal;
        }
        // Two different things are mixed in the C-CLIP failures. The corpus has 1~2 tray bars of 40x40,
        // so when a port is outside span+clip_end no path can pass. That is not a defect of the solver;
        // the scene is impossible, and the right behaviour then is an early refusal, not "refuse after
        // routing". So only TRAY_REACHABLE and SHORT_ENOUGH can be rescued by fixing the solver.
        // The AABB distance is shorter than the distance to the real solid, so the UNSAT verdict is conservative.
        auto pa_it = doc.ports.find(a);
        auto pb_it = doc.ports.find(b);
        auto sp_it = doc.specs.find(spec);
        if (code == "C-CLIP" && pa_it != doc.ports.end() && pb_it != doc.ports.end() &&
            sp_it != doc.specs.end()) {
          const double span = pack.clip_span(sp_it->second.solver);
          const Vec3 pa = port_world_p(doc, pa_it->second);
          const Vec3 pb = port_world_p(doc, pb_it->second);
          // recommend_run refuses UNSAT first, as NO_SUPPORT, so UNSAT_PORT_FAR must be 0.
          // If it is not 0, the two verdicts disagree.
          const char* cls =
              (pb - pa).length() <= 2 * pack.clip_end_mm + span ? "SHORT_ENOUGH"
              : clip_unsat(doc, pack, sp_it->second, pa, port_world_axis(doc, pa_it->second), pb,
                           port_world_axis(doc, pb_it->second))
                      .why
                  ? "UNSAT_PORT_FAR"
                  : "TRAY_REACHABLE";
          ++clip_class[cls];
          ++clip_why[sp_it->second.solver == SolverKind::pipe ? "pipe" : "cable"];
          ++clip_why[rec.extra.at("solve_los").as_bool(false) ? "los" : "astar"];
          ++clip_why[rec.extra.at("solve_in_tray").as_bool(false) ? "in_tray" : "no_tray"];
          std::string vm = rec.extra.at("solve_via_miss").as_str("");
          if (vm.empty()) vm = rec.extra.at("solve_via").as_bool(false) ? "rode" : "none";
          ++clip_via_miss[vm];
          const char* kind = sp_it->second.solver == SolverKind::pipe ? "pipe" : "cable";
          const char* tray = rec.extra.at("solve_in_tray").as_bool(false) ? "in_tray" : "no_tray";
          clip_at.push_back(fp.filename().string() + " " + a + " " + b + " " + spec + " " + kind +
                            " " + tray + " " + vm + " " +
                            std::to_string(rec.extra.at("meas").as_num()) + "/" +
                            std::to_string(rec.extra.at("limit").as_num()));
          ++clip_fit[spec_has_usable_tray(doc, pack, sp_it->second) ? "usable_tray" : "no_usable_tray"];
          ++clip_n_tray[std::to_string(n_prefer_trays(doc))];
          if (rec.extra.at("solve_in_tray").as_bool(false) && rec.extra.has("clip_why_detail")) {
            Json row = rec.extra.at("clip_why_detail");
            row.o["at"] = Json::str(fp.filename().string() + " " + a + " " + b + " " + spec);
            clip_why_detail.push_back(std::move(row));
          }
          const Vec3 axA = port_world_axis(doc, pa_it->second);
          const Vec3 axB = port_world_axis(doc, pb_it->second);
          Json brow = Json::obj();
          brow.o["at"] = Json::str(fp.filename().string() + " " + a + " " + b);
          brow.o["spec"] = Json::str(spec);
          brow.o["via"] = Json::str(vm);
          brow.o["meas"] = Json::number(rec.extra.at("meas").as_num());
          brow.o["A_str"] = Json::number(clip_port_bound_mm(doc, pack, sp_it->second, pa, axA, 0));
          brow.o["A_st0"] = Json::number(clip_port_bound_mm(doc, pack, sp_it->second, pa, axA, 1));
          brow.o["A_stX"] = Json::number(clip_port_bound_mm(doc, pack, sp_it->second, pa, axA, 2));
          brow.o["B_str"] = Json::number(clip_port_bound_mm(doc, pack, sp_it->second, pb, axB, 0));
          brow.o["B_st0"] = Json::number(clip_port_bound_mm(doc, pack, sp_it->second, pb, axB, 1));
          brow.o["B_stX"] = Json::number(clip_port_bound_mm(doc, pack, sp_it->second, pb, axB, 2));
          if (rec.extra.at("solve_via_pts").as_bool(false)) {
            fill_via_geom(&brow, pa, pb, vec3_from_json(rec.extra.at("solve_via_s0")),
                          vec3_from_json(rec.extra.at("solve_via_s1")),
                          vec3_from_json(rec.extra.at("solve_via_va")),
                          vec3_from_json(rec.extra.at("solve_via_vb")), sp_it->second.r_min_mm,
                          rec.extra.at("solve_via").as_bool(false) || vm == "rode");
          } else {
            const double Ls = std::max(2.0 * sp_it->second.od_mm + sp_it->second.r_min_mm, 10.0);
            Vec3 va, vb;
            if (prefer_ride(doc, pa + axA * Ls, pb + axB * Ls, &va, &vb)) {
              fill_via_geom(&brow, pa, pb, pa + axA * Ls, pb + axB * Ls, va, vb,
                            sp_it->second.r_min_mm, false);
            } else {
              brow.o["via_why"] = Json::str("prefer_ride none");
            }
          }
          clip_bound.push_back(std::move(brow));
        }
        if (code == "FIT")
          ++fit_why[rec.extra.at("solve_via").as_bool(false) ? "via" : "no_via"];
        if (code == "C-CLASH")
          clash_at.push_back(fp.filename().string() + " " + a + " " + b);
        if (code == "C-FILL")
          fill_at.push_back(fp.filename().string() + " " + a + " " + b + " " + spec + " " +
                            std::to_string(rec.extra.at("meas").as_num()) + "/" +
                            std::to_string(rec.extra.at("limit").as_num()));
        // Pairs where the naive Manhattan path is legal but the solver produced none. That is a defect of the
        // solver, not the difficulty of the scene, and the code it dies with is what to fix.
        if (base_legal) ++missed_fail[code];
      } else {
        ++solver_solved;
        ++half->solved;
        auto it = doc.runs.find(rec.id);
        if (it != doc.runs.end()) {
          auto segs = run_segments(doc, rec.id);
          double sL = path_true_length_mm(segs);
          double sB = static_cast<double>(path_bend_count(segs));
          slen.push_back(sL);
          sben.push_back(sB);
          if (base_legal) {
            jsL.push_back(sL);
            jsB.push_back(sB);
            jbL.push_back(bL);
            jbB.push_back(bBd);
            half->jsL.push_back(sL);
            half->jsB.push_back(sB);
            half->jbL.push_back(bL);
            half->jbB.push_back(bBd);
            auto sp = doc.specs.find(spec);
            const bool is_pipe = sp != doc.specs.end() && sp->second.solver == SolverKind::pipe;
            if (is_pipe) {
              pipsL.push_back(sL);
              pipsB.push_back(sB);
              pipbL.push_back(bL);
              pipbB.push_back(bBd);
            } else {
              cabsL.push_back(sL);
              cabsB.push_back(sB);
              cabbL.push_back(bL);
              cabbB.push_back(bBd);
            }
          }
        }
      }
      f1_measure(&f1, doc, pack, fp.filename().string(), a, b, spec, rec, br, base_legal);
      {
        const std::string scene = fp.filename().string();
        std::string ph = "-";
        if (rec.ok && doc.runs.count(rec.id)) ph = segs_hash(run_segments(doc, rec.id));
        pair_hash.push_back(scene + " " + a + " " + b + " " + ph);
      }
    }
    // ER-3: with lanes on, the finished document once more: every verified run against every other.
    if (tn_lanes > 0)
      for (const auto& kv : doc.runs)
        if (kv.second.status == RunStatus::verified) {
          ++tn_lane_recheck["n"];
          tn_lane_recheck["ok"] += verify_run(doc, pack, kv.second).ok ? 1 : 0;
        }
  }
  const double med_jsL = median_of(jsL), med_jbL = median_of(jbL);
  const double med_jsB = median_of(jsB), med_jbB = median_of(jbB);
  // Not comparable is "no signal", not a pass. 2 = the fail-closed sentinel.
  // Folding 0/0 into 1 would let the bend gate pass for free (a corpus of straight lines only does that).
  const double ratio_l = jsL.empty() ? 2 : (med_jbL > 0 ? med_jsL / med_jbL : 2);
  const double ratio_b = jsB.empty() ? 2 : (med_jbB > 0 ? med_jsB / med_jbB : 2);
  auto r4 = [](double v) { return std::round(v * 10000.0) / 10000.0; };
  Json solver = Json::obj();
  solver.o["solved"] = Json::number(static_cast<double>(solver_solved));
  solver.o["illegal"] = Json::number(static_cast<double>(solver_illegal));
  solver.o["median_length_mm"] = Json::number(median_of(slen));
  solver.o["median_bends"] = Json::number(median_of(sben));
  Json baseline = Json::obj();
  baseline.o["solved"] = Json::number(static_cast<double>(base_solved));
  baseline.o["illegal"] = Json::number(static_cast<double>(base_illegal));
  baseline.o["median_length_mm"] = Json::number(median_of(blen));
  baseline.o["median_bends"] = Json::number(median_of(bben));
  baseline.o["legal"] = Json::number(static_cast<double>(base_legal_n));
  // The population of the paired comparison. The solver/baseline medians above are over each side's own
  // successes, so their populations differ. ratio_* comes from this compared block only.
  Json compared = Json::obj();
  compared.o["n_pair"] = Json::number(static_cast<double>(jsL.size()));
  compared.o["solver_median_length_mm"] = Json::number(med_jsL);
  compared.o["baseline_median_length_mm"] = Json::number(med_jbL);
  compared.o["solver_median_bends"] = Json::number(med_jsB);
  compared.o["baseline_median_bends"] = Json::number(med_jbB);
  // Pairs where the baseline is legal but the solver produced no path. Where the naive straight line passes,
  // NO_PATH from the solver is a defect of the solver, not the difficulty of the scene.
  compared.o["solver_missed"] =
      Json::number(static_cast<double>(base_legal_n - static_cast<int>(jsL.size())));
  auto cmp_block = [&](const std::vector<double>& sL, const std::vector<double>& sB,
                       const std::vector<double>& bL, const std::vector<double>& bB) {
    const double ms = median_of(sL), mb = median_of(bL);
    const double msb = median_of(sB), mbb = median_of(bB);
    Json j = Json::obj();
    j.o["n_pair"] = Json::number(static_cast<double>(sL.size()));
    j.o["solver_median_length_mm"] = Json::number(ms);
    j.o["baseline_median_length_mm"] = Json::number(mb);
    j.o["solver_median_bends"] = Json::number(msb);
    j.o["baseline_median_bends"] = Json::number(mbb);
    j.o["ratio_length"] = Json::number(r4(sL.empty() ? 2 : (mb > 0 ? ms / mb : 2)));
    j.o["ratio_bends"] = Json::number(r4(sB.empty() ? 2 : (mbb > 0 ? msb / mbb : 2)));
    return j;
  };
  compared.o["cable"] = cmp_block(cabsL, cabsB, cabbL, cabbB);
  compared.o["pipe"] = cmp_block(pipsL, pipsB, pipbL, pipbB);
  auto hist = [](const std::map<std::string, int>& m) {
    Json j = Json::obj();
    for (auto& kv : m) j.o[kv.first] = Json::number(static_cast<double>(kv.second));
    return j;
  };
  solver.o["fail"] = hist(solver_fail);
  solver.o["clip_class"] = hist(clip_class);
  solver.o["clip_why"] = hist(clip_why);
  solver.o["fit_why"] = hist(fit_why);
  solver.o["clip_via_miss"] = hist(clip_via_miss);
  solver.o["clip_aim"] = hist(clip_aim);
  solver.o["waste_via"] = hist(waste_via);
  solver.o["clip_fit"] = hist(clip_fit);
  solver.o["clip_n_tray"] = hist(clip_n_tray);
  Json clash_j = Json::arr();
  for (auto& s : clash_at) clash_j.a.push_back(Json::str(s));
  solver.o["clash_at"] = std::move(clash_j);
  Json clip_j = Json::arr();
  for (auto& s : clip_at) clip_j.a.push_back(Json::str(s));
  solver.o["clip_at"] = std::move(clip_j);
  Json fill_j = Json::arr();
  for (auto& s : fill_at) fill_j.a.push_back(Json::str(s));
  solver.o["fill_at"] = std::move(fill_j);
  Json why_j = Json::arr();
  for (auto& s : clip_why_detail) why_j.a.push_back(std::move(s));
  solver.o["clip_why_detail"] = std::move(why_j);
  Json bound_j = Json::arr();
  for (auto& s : clip_bound) bound_j.a.push_back(std::move(s));
  solver.o["clip_bound"] = std::move(bound_j);
  Json island_j = Json::arr();
  for (auto& s : clip_island) island_j.a.push_back(std::move(s));
  solver.o["clip_island"] = std::move(island_j);
  Json island_delta = Json::obj();
  island_delta.o["would_reject_solved"] = Json::number(static_cast<double>(would_reject_solved));
  island_delta.o["would_reject_illegal"] = Json::number(static_cast<double>(would_reject_illegal));
  island_delta.o["would_reject_fail"] = Json::number(static_cast<double>(would_reject_fail));
  solver.o["clip_island_delta"] = std::move(island_delta);
  Json stub_j = Json::arr();
  for (auto& s : stub_clash_rows) stub_j.a.push_back(std::move(s));
  solver.o["stub_clash"] = std::move(stub_j);
  Json stub_delta = Json::obj();
  stub_delta.o["would_reject_solved"] = Json::number(static_cast<double>(stub_reject_solved));
  stub_delta.o["would_reject_illegal"] = Json::number(static_cast<double>(stub_reject_illegal));
  stub_delta.o["would_reject_fail"] = Json::number(static_cast<double>(stub_reject_fail));
  solver.o["stub_clash_delta"] = std::move(stub_delta);
  solver.o["clip_gap"] = f1_gap_json(f1);
  solver.o["clip_gap_at"] = f1_strs(f1.gap_at);
  solver.o["clip_bend_bound"] = [&] {
    Json a = Json::arr();
    for (auto& row : f1.bend_bound) a.a.push_back(row);
    return a;
  }();
  solver.o["clip_bend_delta"] = f1_delta_json(f1.delta);
  solver.o["clip_bend_at"] = f1_strs(f1.bend_at);
  solver.o["clip_bend_sound"] = f1_sound_json(f1.sound);
  solver.o["clip_bend_sound_at"] = f1_strs(f1.sound_at);
  solver.o["adopt"] = f1_hist(f1.s3.adopt);
  solver.o["clip_construct"] = f1_hist(clip_construct);
  solver.o["clip_construct_at"] = f1_strs(clip_construct_at);
  solver.o["pair_outcome"] = f1_strs(pair_outcome);
  solver.o["pair_hash"] = f1_strs(pair_hash);
  solver.o["n_tried"] = f1_hist(cand_n_tried);
  solver.o["cand_i"] = f1_hist(cand_i);
  solver.o["time_cut"] = f1_hist(cand_cut);
  solver.o["time_cut_at"] = f1_strs(time_cut_at);
  solver.o["exit_knees"] = f1_hist(exit_knees);
  solver.o["exit_knees_at"] = f1_strs(exit_knees_at);
  solver.o["no_support"] = f1_hist(no_support);
  solver.o["no_support_at"] = f1_strs(no_support_at);
  solver.o["stub_refused"] = f1_hist(stub_refused);
  solver.o["stub_refused_at"] = f1_strs(stub_refused_at);
  if (tn_fallback_on) solver.o["tn_fallback"] = f1_hist(tn_fallback_hist);
  if (tn_lanes > 0) {
    solver.o["tn_lane"] = f1_hist(tn_lane_hist);
    solver.o["tn_lane_why"] = f1_hist(tn_lane_why);
    solver.o["tn_lane_recheck"] = f1_hist(tn_lane_recheck);
  }
  baseline.o["fail"] = hist(base_fail);
  compared.o["solver_missed_fail"] = hist(missed_fail);
  Json report = Json::obj();
  report.o["n_scene"] = Json::number(static_cast<double>(n_scene_run));
  report.o["n_pair"] = Json::number(static_cast<double>(n_pair));
  report.o["solver"] = std::move(solver);
  report.o["baseline"] = std::move(baseline);
  report.o["compared"] = std::move(compared);
  report.o["ratio_length"] = Json::number(r4(ratio_l));
  report.o["ratio_bends"] = Json::number(r4(ratio_b));
  Json split = Json::obj();
  split.o["id"] = Json::str(split_id);
  split.o["fnv"] = Json::str(split_fnv);
  if (half_train.n_scene) split.o["train"] = bench_half_json(half_train);
  if (half_test.n_scene) split.o["test"] = bench_half_json(half_test);
  if (half_none.n_scene) split.o["none"] = bench_half_json(half_none);
  Json trays = Json::obj();
  auto nz = [&](const char* k, int v) {
    if (v) trays.o[k] = Json::number(static_cast<double>(v));
  };
  nz("dropped", tray_dropped);
  nz("moved", tray_moved);
  nz("moved_shrunk", tray_moved_shrunk);
  nz("n", tray_n);
  nz("same", tray_same);
  nz("shrunk", tray_shrunk);
  Json corpus = Json::obj();
  corpus.o["n_v1"] = Json::number(static_cast<double>(n_v1));
  corpus.o["n_v2"] = Json::number(static_cast<double>(n_v2));
  corpus.o["trays"] = std::move(trays);
  corpus.o["ver"] = Json::str(n_v2 == 0 ? "v1" : n_v1 == 0 ? "v2" : "mixed");
  report.o["split"] = std::move(split);
  report.o["corpus"] = std::move(corpus);
  if (!split_only.empty()) report.o["split_only"] = Json::str(split_only);
  if (ranker) {
    Json rj = Json::obj();
    rj.o["id"] = Json::str(ranker_id());
    rj.o["tau"] = Json::number(ranker_tau());
    rj.o["ran"] = Json::number(rk_ran);
    rj.o["fired"] = Json::number(rk_fired);
    rj.o["alt"] = f1_hist(rk_alt);
    rj.o["choice"] = f1_hist(rk_choice_kind);
    rj.o["gain_sum"] = Json::number(r4(rk_gain_sum));
    rj.o["took_at"] = f1_strs(rk_took_at);
    report.o["ranker"] = std::move(rj);
  }
  auto rpath = (fs::path(dir) / "report.json").string();
  std::ofstream rf(rpath, std::ios::binary);
  if (!rf) {
    o.ok = false;
    o.code = "REPORT";
    return o;
  }
  rf << dump_json(report);
  o.extra = report;
  o.extra.o["path"] = Json::str(rpath);
  return o;
}

namespace {

// dump_json with every number that is not an integer at %.17g, so a row reads back to the same double.
void dump17(const Json& j, std::string* o) {
  char buf[40];
  switch (j.kind) {
    case Json::NUM:
      if (!std::isfinite(j.n))
        std::snprintf(buf, sizeof buf, "null");
      else if (std::floor(j.n) == j.n && std::abs(j.n) < 1e15)
        std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(j.n));
      else
        std::snprintf(buf, sizeof buf, "%.17g", j.n);
      *o += buf;
      return;
    case Json::ARR:
      *o += '[';
      for (size_t i = 0; i < j.a.size(); ++i) {
        if (i) *o += ',';
        dump17(j.a[i], o);
      }
      *o += ']';
      return;
    case Json::OBJ: {
      *o += '{';
      bool first = true;
      for (auto& kv : j.o) {
        if (!first) *o += ',';
        first = false;
        *o += dump_json(Json::str(kv.first));
        *o += ':';
        dump17(kv.second, o);
      }
      *o += '}';
      return;
    }
    default:
      *o += dump_json(j);
  }
}

void put_score(Json* j, const std::vector<Segment>& segs, const RulePack& pack) {
  j->o["L"] = Json::number(path_true_length_mm(segs));
  j->o["B"] = Json::number(static_cast<double>(path_bend_count(segs)));
  j->o["S"] = Json::number(path_score(segs, pack));
  j->o["h"] = Json::str(segs_hash(segs));
}

}  // namespace

CmdOut Session::rl_enum(const Json& payload) {
  struct ProbeOn {
    bool prev;
    ProbeOn() : prev(solver_probe()) { set_solver_probe(true); }
    ~ProbeOn() { set_solver_probe(prev); }
  } probe_on;
  CmdOut o;
  namespace fs = std::filesystem;
  const std::string dir = payload.at("dir").as_str();
  const std::string out_path = payload.at("out").as_str();
  const int n_shard = std::max(1, static_cast<int>(payload.at("n_shard").as_num(1)));
  const int shard = static_cast<int>(payload.at("shard").as_num(0));
  std::unordered_set<std::string> only;
  if (payload.at("scenes").kind == Json::ARR)
    for (auto& s : payload.at("scenes").a) only.insert(s.as_str());
  std::error_code ec;
  if (!fs::is_directory(dir, ec) || shard < 0 || shard >= n_shard || out_path.empty()) {
    o.ok = false;
    o.code = "BAD_ARG";
    return o;
  }
  // The shards split the scenes left after the filter, so a filtered run spreads over them too.
  std::vector<fs::path> files;
  for (auto& e : fs::directory_iterator(dir))
    if (e.path().extension() == ".obrussa" && (only.empty() || only.count(e.path().filename().string())))
      files.push_back(e.path());
  std::sort(files.begin(), files.end());
  if (files.size() < only.size()) {
    o.ok = false;
    o.code = "BAD_ARG";
    o.error = "scenes: a name is not in dir";
    return o;
  }
  std::ifstream split_in(OBRUSSA_SPLIT_FILE, std::ios::binary);
  std::string split_raw((std::istreambuf_iterator<char>(split_in)), std::istreambuf_iterator<char>());
  split_raw.erase(std::remove(split_raw.begin(), split_raw.end(), '\r'), split_raw.end());
  std::string split_jerr;
  const Json split_doc = parse_json(split_raw, &split_jerr);
  if (!split_in || !split_jerr.empty() || split_doc.at("train").kind != Json::ARR ||
      split_doc.at("test").kind != Json::ARR) {
    o.ok = false;
    o.code = "SPLIT";
    return o;
  }
  std::unordered_set<std::string> split_test, split_train;
  for (auto& k : split_doc.at("test").a) split_test.insert(k.as_str());
  for (auto& k : split_doc.at("train").a) split_train.insert(k.as_str());
  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    o.ok = false;
    o.code = "OUT";
    return o;
  }
  int n_scene = 0, n_pair = 0, n_try = 0;
  for (size_t fi = 0; fi < files.size(); ++fi) {
    const std::string scene = files[fi].filename().string();
    if (static_cast<int>(fi % static_cast<size_t>(n_shard)) != shard) continue;
    std::string err;
    if (!load_obrussa(this, files[fi].string(), &err)) {
      o.ok = false;
      o.code = "LOAD";
      o.error = scene + " " + err;
      return o;
    }
    if (!doc.rule_pack_id.empty()) {
      std::string perr;
      load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + doc.rule_pack_id + ".json", &perr);
    }
    std::ifstream sf(files[fi].string() + ".pairs.json");
    std::string raw((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    std::string jerr;
    const Json side = parse_json(raw, &jerr);
    if (!sf || !jerr.empty() || side.at("pairs").kind != Json::ARR) {
      o.ok = false;
      o.code = "SIDECAR";
      o.error = scene;
      return o;
    }
    const std::string skind = side.at("kind").as_str();
    const char* half = split_test.count(skind) ? "test" : split_train.count(skind) ? "train" : "none";
    ++n_scene;
    int pi = 0;
    for (auto& e : side.at("pairs").a) {
      const auto a = e.at("a").as_str();
      const auto b = e.at("b").as_str();
      const auto spec = e.at("spec_id").as_str();
      const auto seed = static_cast<uint64_t>(e.at("seed").as_num(0));
      baseline_run(a, b, spec);
      Json row = Json::obj();
      row.o["scene"] = Json::str(scene);
      row.o["kind"] = Json::str(skind);
      row.o["split"] = Json::str(half);
      row.o["pair"] = Json::number(pi++);
      row.o["a"] = Json::str(a);
      row.o["b"] = Json::str(b);
      row.o["spec"] = Json::str(spec);
      row.o["seed"] = Json::number(static_cast<double>(seed));
      Json tries = Json::arr();
      const CmdOut early = refuse_early(a, b, spec);
      if (early.ok && doc.ports.count(a) && doc.ports.count(b) && doc.specs.count(spec)) {
        const ExitEnum en =
            enumerate_exits(doc, pack, doc.ports.at(a), doc.ports.at(b), doc.specs.at(spec), seed);
        if (!en.code.empty()) row.o["enum_code"] = Json::str(en.code);
        row.o["pick_a"] = Json::number(en.pick_a);
        row.o["pick_b"] = Json::number(en.pick_b);
        row.o["tray"] = Json::boolean(en.tray);
        row.o["feat_ver"] = Json::number(kFeatVer);
        for (auto& t : en.tries) {
          Json tj = Json::obj();
          tj.o["side"] = Json::number(t.side);
          tj.o["kind"] = Json::number(t.kind);
          tj.o["i"] = Json::number(t.index);
          if (!t.status.empty()) {
            tj.o["st"] = Json::str(t.status);
            tries.a.push_back(std::move(tj));
            continue;
          }
          ++n_try;
          tj.o["t"] = Json::number(t.solve_s);
          if (!t.f.empty()) {
            Json fa = Json::arr();
            for (double x : t.f) fa.a.push_back(Json::number(x));
            tj.o["f"] = std::move(fa);
          }
          tj.o["origin"] = Json::str(t.res.origin);
          const CmdOut v = verify_candidate(a, b, spec, seed, t.res);
          tj.o["out"] = Json::str(pair_outcome_of(v));
          if (v.extra.has("meas")) {
            tj.o["meas"] = v.extra.at("meas");
            tj.o["limit"] = v.extra.at("limit");
          }
          if (t.res.ok) put_score(&tj, t.res.segs, pack);
          tries.a.push_back(std::move(tj));
        }
      }
      const CmdOut rec = recommend_run(a, b, spec, seed);
      row.o["out"] = Json::str(pair_outcome_of(rec));
      if (rec.ok && doc.runs.count(rec.id)) put_score(&row, run_segments(doc, rec.id), pack);
      else row.o["h"] = Json::str("-");
      for (const char* k : {"solve_origin", "solve_cand_i", "solve_aim", "solve_time_cut"})
        if (rec.extra.has(k)) row.o[k + 6] = rec.extra.at(k);
      row.o["tries"] = std::move(tries);
      std::string line;
      dump17(row, &line);
      out << line << '\n';
      ++n_pair;
    }
  }
  o.extra.o["n_scene"] = Json::number(n_scene);
  o.extra.o["n_pair"] = Json::number(n_pair);
  o.extra.o["n_try"] = Json::number(n_try);
  o.extra.o["path"] = Json::str(out_path);
  return o;
}

namespace {

const char* tn_role_name(int r) {
  switch (r) {
    case kTnTray: return "tray";
    case kTnCabinet: return "cabinet";
    case kTnPillar: return "pillar";
    case kTnDuct: return "duct";
    case kTnSide: return "side";
    default: return "wall";
  }
}

std::string hex64(uint64_t v) {
  char buf[24];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

Spec tn_spec(double od, double r) {
  Spec s;
  s.id = "s_hv_cable_" + std::to_string(static_cast<int>(od));
  s.od_mm = od;
  s.r_min_mm = r;
  s.sys = SystemKind::hv;
  s.solver = SolverKind::cable;
  return s;
}

}  // namespace

CmdOut Session::gen_tray_net(const Json& payload) {
  CmdOut o;
  const int family = static_cast<int>(payload.at("family").as_num(0));
  const uint64_t seed = static_cast<uint64_t>(payload.at("seed").as_num(0));
  const int n_tray = static_cast<int>(payload.at("n_tray").as_num(0));
  const std::string out_path = payload.at("out").as_str();
  const std::string split = payload.at("split").as_str();
  if (!occ_available()) {
    o.ok = false;
    o.code = "OCCT_DISABLED";
    return o;
  }
  if (out_path.empty()) {
    o.ok = false;
    o.code = "BAD_PATH";
    return o;
  }
  // As GenScene: a regenerated scene never has the same ULIDs, and the labels are keyed on them.
  {
    std::error_code xec;
    if (!payload.at("overwrite").as_bool(false) &&
        (std::filesystem::exists(out_path, xec) || std::filesystem::exists(out_path + ".pairs.json", xec))) {
      o.ok = false;
      o.code = "EXISTS";
      o.error = out_path;
      return o;
    }
  }
  TnLayout lay;
  std::string lerr;
  if (!tn_layout(family, seed, n_tray, &lay, &lerr)) {
    o.ok = false;
    o.code = "BAD_ARG";
    o.error = lerr;
    return o;
  }
  std::string perr;
  if (!load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/marine.v1.json", &perr) || !perr.empty()) {
    o.ok = false;
    o.code = "PACK";
    o.error = perr;
    return o;
  }
  new_document();
  int n_role[6] = {0, 0, 0, 0, 0, 0};
  for (auto& b : lay.boxes) {
    Xform xf;
    xf.t = b.c;
    const CmdOut r = add_box(b.size, xf, std::string(tn_role_name(b.role)) + std::to_string(n_role[b.role]++));
    if (!r.ok) return r;
    if (b.role == kTnTray) set_corridor(r.id, true, 0.4);
  }
  const Spec s24 = tn_spec(24, 192), s16 = tn_spec(16, 128);
  add_spec(s24);
  add_spec(s16);
  const TnGraph g = tn_island_graph(doc, pack, s24);
  const TnGraph g16 = tn_island_graph(doc, pack, s16);
  std::vector<std::vector<int>> attach;
  for (auto& p : lay.ports) attach.push_back(tn_port_islands(g, pack, s24, p.p, p.axis));
  // One spec in three is hv16, drawn per candidate pair so a rejected pair does not shift the rest.
  auto spec_of = [&](int i, int j) -> const Spec& {
    uint64_t r = rng_init(seed * 1000003 + static_cast<uint64_t>(std::min(i, j)) * 1009 +
                          static_cast<uint64_t>(std::max(i, j)));
    return xs64(&r) % 3 == 0 ? s16 : s24;
  };
  // A pair is kept only when its spec's graph has a sequence whose corners all take r_min arcs.
  auto feasible = [&](int i, int j) {
    const Spec& sp = spec_of(i, j);
    const TnPort& pa = lay.ports[static_cast<size_t>(i)];
    const TnPort& pb = lay.ports[static_cast<size_t>(j)];
    const TnGraph gp = tn_with_ports(&sp == &s16 ? g16 : g, pack, sp, pa.p, pa.axis, pb.p, pb.axis);
    return !tn_kshortest(gp, pack, sp, 1, 20000).empty();
  };
  const auto picked = tn_pick_pairs(g, attach, seed, 6, 3, 5, feasible);
  if (picked.empty()) {
    o.ok = false;
    o.code = "NO_PAIR";
    return o;
  }
  Json pairs = Json::arr();
  for (size_t k = 0; k < picked.size(); ++k) {
    const Spec& sp = spec_of(picked[k].first, picked[k].second);
    const TnPort& pa = lay.ports[static_cast<size_t>(picked[k].first)];
    const TnPort& pb = lay.ports[static_cast<size_t>(picked[k].second)];
    Port a, b;
    a.id = "p" + std::to_string(2 * k);
    b.id = "p" + std::to_string(2 * k + 1);
    a.p_local = pa.p;
    a.axis_local = pa.axis;
    b.p_local = pb.p;
    b.axis_local = pb.axis;
    a.sys = b.sys = SystemKind::hv;
    a.spec_id = b.spec_id = sp.id;
    const CmdOut da = define_port(a), db = define_port(b);
    if (!da.ok) return da;
    if (!db.ok) return db;
    Json e = Json::obj();
    e.o["a"] = Json::str(da.id);
    e.o["b"] = Json::str(db.id);
    e.o["spec_id"] = Json::str(sp.id);
    e.o["seed"] = Json::number(static_cast<double>(seed * 100 + k));
    e.o["hops"] = Json::number(tn_island_hops(g, attach[static_cast<size_t>(picked[k].first)],
                                              attach[static_cast<size_t>(picked[k].second)]));
    pairs.a.push_back(std::move(e));
  }
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(out_path).parent_path(), ec);
  std::string serr;
  if (!save_obrussa(*this, out_path, &serr)) {
    o.ok = false;
    o.code = "SAVE";
    o.error = serr;
    return o;
  }
  Json side = Json::obj();
  side.o["gen"] = Json::str("traynet");
  side.o["gen_ver"] = Json::number(1);
  side.o["family"] = Json::number(family);
  side.o["seed"] = Json::number(static_cast<double>(seed));
  side.o["n_tray"] = Json::number(n_tray);
  side.o["n_tray_actual"] = Json::number(lay.n_tray);
  side.o["split"] = Json::str(split);
  side.o["layout_fp"] = Json::str(hex64(tn_layout_fp(lay)));
  side.o["graph_fp"] = Json::str(hex64(g.fp));
  side.o["n_island"] = Json::number(g.n_island);
  side.o["n_edge"] = Json::number(static_cast<double>(g.edges.size()));
  side.o["n_cand"] = Json::number(static_cast<double>(lay.ports.size()));
  Json roles = Json::obj();
  for (int r = 0; r < 6; ++r) roles.o[tn_role_name(r)] = Json::number(n_role[r]);
  side.o["roles"] = std::move(roles);
  side.o["pairs"] = std::move(pairs);
  std::ofstream sf(out_path + ".pairs.json", std::ios::binary);
  if (!sf) {
    o.ok = false;
    o.code = "SIDECAR";
    return o;
  }
  sf << dump_json(side);
  o.id = out_path;
  o.extra = side;
  return o;
}

// One sequence of a tray-net row, shared by TrayNetEnum and TrayNetEval. bad != nullptr skips the solve
// (out is bad:<why>, clocks and n_astar stay 0) and counts as a miss for first_ok.
void tn_emit_seq(Session* s, const Occupancy& occ, const std::string& a, const std::string& b,
                 const std::string& spec, uint64_t seed, const Spec& SP, int i, const std::vector<int>& edges,
                 const TnSeq* q, const char* bad, std::map<std::string, CmdOut>& vmemo, Json* seqs, int* first_ok,
                 int* n_ok) {
  using Clock = std::chrono::steady_clock;
  auto secs = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  Json qj = Json::obj();
  qj.o["i"] = Json::number(static_cast<double>(i));
  Json ej = Json::arr();
  for (int x : edges) ej.a.push_back(Json::number(x));
  qj.o["edges"] = std::move(ej);
  if (bad) {
    qj.o["nodes"] = Json::arr();
    qj.o["len"] = Json::number(0);
    qj.o["cost"] = Json::number(0);
    qj.o["corners"] = Json::number(0);
    qj.o["n_astar"] = Json::number(0);
    qj.o["t_solve"] = Json::number(0);
    qj.o["t_verify"] = Json::number(0);
    qj.o["out"] = Json::str(std::string("bad:") + bad);
    seqs->a.push_back(std::move(qj));
    return;
  }
  qj.o["cost"] = Json::number(q->cost);
  qj.o["len"] = Json::number(q->len);
  qj.o["corners"] = Json::number(q->corners);
  Json nj = Json::arr();
  for (int x : q->nodes) nj.a.push_back(Json::number(x));
  qj.o["nodes"] = std::move(nj);
  auto t0 = Clock::now();
  ViaStat vs;
  const SolveResult sr = solve_via_waypoints(occ, s->doc, s->pack, SP, q->pts, &vs);
  qj.o["t_solve"] = Json::number(secs(t0));
  qj.o["n_astar"] = Json::number(vs.n_astar);
  if (vs.blocked_leg >= 0) qj.o["blocked_leg"] = Json::number(vs.blocked_leg);
  if (vs.timeout) qj.o["timeout"] = Json::boolean(true);
  t0 = Clock::now();
  CmdOut v;
  if (sr.ok) {
    const std::string h = segs_hash(sr.segs);
    auto mit = vmemo.find(h);
    if (mit == vmemo.end()) mit = vmemo.emplace(h, s->verify_candidate(a, b, spec, seed, sr)).first;
    v = mit->second;
    put_score(&qj, sr.segs, s->pack);
  } else {
    v = s->verify_candidate(a, b, spec, seed, sr);
  }
  qj.o["t_verify"] = Json::number(secs(t0));
  qj.o["out"] = Json::str(pair_outcome_of(v));
  if (v.extra.has("meas")) {
    qj.o["meas"] = v.extra.at("meas");
    qj.o["limit"] = v.extra.at("limit");
  }
  if (v.ok) {
    ++*n_ok;
    if (*first_ok < 0) *first_ok = i;
  }
  seqs->a.push_back(std::move(qj));
}

namespace {

// GenTrayNet writes gen "traynet" and BuildScene gen "scene". Both sidecars carry family, split and pairs.
bool tn_sidecar(const Json& side) {
  const std::string g = side.at("gen").as_str();
  return (g == "traynet" || g == "scene") && side.at("pairs").kind == Json::ARR;
}

}  // namespace

CmdOut Session::tray_net_enum(const Json& payload) {
  // Base keeps the solver's origin, winning candidate and wall-clock cut, as rl_enum's rows do.
  struct ProbeOn {
    bool prev;
    ProbeOn() : prev(solver_probe()) { set_solver_probe(true); }
    ~ProbeOn() { set_solver_probe(prev); }
  } probe_on;
  using Clock = std::chrono::steady_clock;
  auto secs = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  CmdOut o;
  namespace fs = std::filesystem;
  const std::string dir = payload.at("dir").as_str();
  const std::string out_path = payload.at("out").as_str();
  const int n_shard = std::max(1, static_cast<int>(payload.at("n_shard").as_num(1)));
  const int shard = static_cast<int>(payload.at("shard").as_num(0));
  const int k = std::clamp(static_cast<int>(payload.at("k").as_num(32)), 1, 256);
  const int pop_cap = std::max(1, static_cast<int>(payload.at("pop_cap").as_num(200000)));
  const bool base = payload.at("base").as_bool(true);
  const int max_pair = static_cast<int>(payload.at("max_pair").as_num(0));  // per scene; 0 = all
  const bool open_tail = payload.at("open_tail").as_bool(false);
  FlagScope tn_fallback_scope(&tn_fallback, payload.at("tn_fallback").as_bool(false));
  IntScope tn_lanes_scope(&tn_lanes, tn_fallback ? std::max(0, static_cast<int>(payload.at("lanes").as_num(0))) : 0);
  std::unordered_set<std::string> only;
  if (payload.at("scenes").kind == Json::ARR)
    for (auto& s : payload.at("scenes").a) only.insert(s.as_str());
  std::error_code ec;
  if (!fs::is_directory(dir, ec) || shard < 0 || shard >= n_shard || out_path.empty()) {
    o.ok = false;
    o.code = "BAD_ARG";
    return o;
  }
  std::vector<fs::path> files;
  for (auto& e : fs::directory_iterator(dir))
    if (e.path().extension() == ".obrussa" && (only.empty() || only.count(e.path().filename().string())))
      files.push_back(e.path());
  std::sort(files.begin(), files.end());
  if (files.size() < only.size()) {
    o.ok = false;
    o.code = "BAD_ARG";
    o.error = "scenes: a name is not in dir";
    return o;
  }
  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    o.ok = false;
    o.code = "OUT";
    return o;
  }
  int n_scene = 0, n_pair = 0, n_seq = 0;
  for (size_t fi = 0; fi < files.size(); ++fi) {
    if (static_cast<int>(fi % static_cast<size_t>(n_shard)) != shard) continue;
    const std::string scene = files[fi].filename().string();
    std::string err;
    if (!load_obrussa(this, files[fi].string(), &err)) {
      o.ok = false;
      o.code = "LOAD";
      o.error = scene + " " + err;
      return o;
    }
    if (!doc.rule_pack_id.empty()) {
      std::string perr;
      load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + doc.rule_pack_id + ".json", &perr);
    }
    std::ifstream sf(files[fi].string() + ".pairs.json", std::ios::binary);
    std::string raw((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    std::string jerr;
    const Json side = parse_json(raw, &jerr);
    if (!sf || !jerr.empty() || !tn_sidecar(side)) {
      o.ok = false;
      o.code = "SIDECAR";
      o.error = scene;
      return o;
    }
    ++n_scene;
    std::map<std::string, TnGraph> g0_of;  // per spec: the island graph does not depend on the pair
    int pi = 0;
    for (auto& e : side.at("pairs").a) {
      if (max_pair > 0 && pi >= max_pair) break;
      const auto a = e.at("a").as_str();
      const auto b = e.at("b").as_str();
      const auto spec = e.at("spec_id").as_str();
      const auto seed = static_cast<uint64_t>(e.at("seed").as_num(0));
      Json row = Json::obj();
      row.o["scene"] = Json::str(scene);
      row.o["family"] = side.at("family");
      row.o["split"] = side.at("split");
      row.o["pair"] = Json::number(pi++);
      row.o["a"] = Json::str(a);
      row.o["b"] = Json::str(b);
      row.o["spec"] = Json::str(spec);
      row.o["seed"] = Json::number(static_cast<double>(seed));
      row.o["hops"] = e.at("hops");
      Json seqs = Json::arr();
      int first_ok = -1, n_ok = 0;
      const CmdOut early = refuse_early(a, b, spec);
      if (!early.ok) {
        row.o["early"] = Json::str(pair_outcome_of(early));
      } else if (doc.ports.count(a) && doc.ports.count(b) && doc.specs.count(spec)) {
        const Port& PA = doc.ports.at(a);
        const Port& PB = doc.ports.at(b);
        const Spec& SP = doc.specs.at(spec);
        auto t0 = Clock::now();
        auto git = g0_of.find(spec);
        if (git == g0_of.end()) git = g0_of.emplace(spec, tn_island_graph(doc, pack, SP)).first;
        const TnGraph g = tn_with_ports(git->second, pack, SP, port_world_p(doc, PA), port_world_axis(doc, PA),
                                        port_world_p(doc, PB), port_world_axis(doc, PB));
        TnKStat kst;
        const auto list = tn_kshortest(g, pack, SP, k, pop_cap, &kst, open_tail);
        row.o["t_graph"] = Json::number(secs(t0));
        row.o["n_island"] = Json::number(g.n_island);
        row.o["n_edge"] = Json::number(static_cast<double>(g.edges.size()));
        row.o["graph_fp"] = Json::str(hex64(g.fp));
        row.o["pops"] = Json::number(kst.pops);
        row.o["pushed"] = Json::number(kst.pushed);
        row.o["cut_fit"] = Json::number(kst.cut_fit);
        row.o["dup"] = Json::number(kst.dup);
        row.o["cap"] = Json::boolean(kst.cap);
        t0 = Clock::now();
        const Occupancy occ = via_occupancy(doc, pack, PA, PB, SP);
        row.o["t_occ"] = Json::number(secs(t0));
        row.o["cell"] = Json::number(occ.cell);
        std::map<std::string, CmdOut> vmemo;  // segs hash: two sequences can reach the same run
        for (size_t i = 0; i < list.size(); ++i) {
          tn_emit_seq(this, occ, a, b, spec, seed, SP, static_cast<int>(i), list[i].edges, &list[i], nullptr,
                      vmemo, &seqs, &first_ok, &n_ok);
          ++n_seq;
        }
      }
      row.o["n_seq"] = Json::number(static_cast<double>(seqs.a.size()));
      row.o["first_ok"] = Json::number(first_ok);
      row.o["n_ok"] = Json::number(n_ok);
      row.o["seqs"] = std::move(seqs);
      if (base) {
        // Baseline runs, history and candidate diagnostics belong to a temporary session.
        Session baseline = *this;
        const auto t0 = Clock::now();
        const CmdOut rec = baseline.recommend_run(a, b, spec, seed);
        Json bj = Json::obj();
        bj.o["out"] = Json::str(pair_outcome_of(rec));
        bj.o["t"] = Json::number(secs(t0));
        if (rec.ok && baseline.doc.runs.count(rec.id))
          put_score(&bj, run_segments(baseline.doc, rec.id), baseline.pack);
        for (const char* key : {"solve_origin", "solve_cand_i", "solve_time_cut"})
          if (rec.extra.has(key)) bj.o[key + 6] = rec.extra.at(key);
        if (rec.extra.has("tn_fallback")) bj.o["tn_fallback"] = rec.extra.at("tn_fallback");
        if (rec.extra.has("tn_fallback_lane")) bj.o["tn_fallback_lane"] = rec.extra.at("tn_fallback_lane");
        row.o["base"] = std::move(bj);
      }
      std::string line;
      dump17(row, &line);
      out << line << '\n';
      out.flush();
      ++n_pair;
    }
  }
  o.extra.o["n_scene"] = Json::number(n_scene);
  o.extra.o["n_pair"] = Json::number(n_pair);
  o.extra.o["n_seq"] = Json::number(n_seq);
  o.extra.o["path"] = Json::str(out_path);
  return o;
}

// "" on success, else LOAD / SIDECAR / BAD_ARG. The island graph in the sidecar is the pre-port graph.
std::string open_tn_scene(Session* s, const std::string& path, Json* side) {
  if (path.empty()) return "BAD_ARG";
  std::string err;
  if (!load_obrussa(s, path, &err)) return "LOAD";
  if (!s->doc.rule_pack_id.empty()) {
    std::string perr;
    s->load_pack_file(std::string(OBRUSSA_PACKS_DIR) + "/" + s->doc.rule_pack_id + ".json", &perr);
  }
  std::ifstream sf(path + ".pairs.json", std::ios::binary);
  std::string raw((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
  std::string jerr;
  *side = parse_json(raw, &jerr);
  if (!sf || !jerr.empty() || !tn_sidecar(*side)) return "SIDECAR";
  return {};
}

CmdOut Session::tray_net_eval(const Json& payload) {
  struct ProbeOn {
    bool prev;
    ProbeOn() : prev(solver_probe()) { set_solver_probe(true); }
    ~ProbeOn() { set_solver_probe(prev); }
  } probe_on;
  using Clock = std::chrono::steady_clock;
  auto secs = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  CmdOut o;
  const std::string path = payload.at("path").as_str();
  const std::string out_path = payload.at("out").as_str();
  const bool base = payload.at("base").as_bool(false);
  if (out_path.empty() || payload.at("items").kind != Json::ARR) {
    o.ok = false;
    o.code = "BAD_ARG";
    return o;
  }
  Json side;
  const std::string lerr = open_tn_scene(this, path, &side);
  if (!lerr.empty()) {
    o.ok = false;
    o.code = lerr;
    o.error = path;
    return o;
  }
  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    o.ok = false;
    o.code = "OUT";
    return o;
  }
  const std::string scene = std::filesystem::path(path).filename().string();
  const auto& pairs = side.at("pairs").a;
  std::map<std::string, TnGraph> g0_of;
  int n_pair = 0, n_seq = 0;
  for (auto& item : payload.at("items").a) {
    const int pi = static_cast<int>(item.at("pair").as_num(-1));
    if (pi < 0 || pi >= static_cast<int>(pairs.size()) || item.at("seqs").kind != Json::ARR) {
      o.ok = false;
      o.code = "BAD_ARG";
      return o;
    }
    const Json& e = pairs[static_cast<size_t>(pi)];
    const auto a = e.at("a").as_str();
    const auto b = e.at("b").as_str();
    const auto spec = e.at("spec_id").as_str();
    const auto seed = static_cast<uint64_t>(e.at("seed").as_num(0));
    Json row = Json::obj();
    row.o["scene"] = Json::str(scene);
    row.o["family"] = side.at("family");
    row.o["split"] = side.at("split");
    row.o["pair"] = Json::number(pi);
    row.o["a"] = Json::str(a);
    row.o["b"] = Json::str(b);
    row.o["spec"] = Json::str(spec);
    row.o["seed"] = Json::number(static_cast<double>(seed));
    row.o["hops"] = e.at("hops");
    Json seqs = Json::arr();
    int first_ok = -1, n_ok = 0;
    const CmdOut early = refuse_early(a, b, spec);
    if (!early.ok) {
      row.o["early"] = Json::str(pair_outcome_of(early));
    } else if (doc.ports.count(a) && doc.ports.count(b) && doc.specs.count(spec)) {
      const Port& PA = doc.ports.at(a);
      const Port& PB = doc.ports.at(b);
      const Spec& SP = doc.specs.at(spec);
      auto t0 = Clock::now();
      auto git = g0_of.find(spec);
      if (git == g0_of.end()) git = g0_of.emplace(spec, tn_island_graph(doc, pack, SP)).first;
      const TnGraph g = tn_with_ports(git->second, pack, SP, port_world_p(doc, PA), port_world_axis(doc, PA),
                                      port_world_p(doc, PB), port_world_axis(doc, PB));
      struct Job {
        std::vector<int> edges;
        TnSeq seq;
        const char* bad = nullptr;
      };
      std::vector<Job> jobs;
      for (auto& sq : item.at("seqs").a) {
        if (sq.kind != Json::ARR) {
          o.ok = false;
          o.code = "BAD_ARG";
          return o;
        }
        Job job;
        for (auto& x : sq.a) job.edges.push_back(static_cast<int>(x.as_num(0)));
        const TnSeqOf so = tn_seq_of(g, pack, SP, job.edges);
        if (!so.ok) job.bad = so.why == "ROOM" ? "ROOM" : "PATH";
        else job.seq = so.seq;
        jobs.push_back(std::move(job));
      }
      row.o["t_graph"] = Json::number(secs(t0));
      row.o["n_island"] = Json::number(g.n_island);
      row.o["n_edge"] = Json::number(static_cast<double>(g.edges.size()));
      row.o["graph_fp"] = Json::str(hex64(g.fp));
      t0 = Clock::now();
      const Occupancy occ = via_occupancy(doc, pack, PA, PB, SP);
      row.o["t_occ"] = Json::number(secs(t0));
      row.o["cell"] = Json::number(occ.cell);
      std::map<std::string, CmdOut> vmemo;
      for (size_t i = 0; i < jobs.size(); ++i) {
        tn_emit_seq(this, occ, a, b, spec, seed, SP, static_cast<int>(i), jobs[i].edges,
                    jobs[i].bad ? nullptr : &jobs[i].seq, jobs[i].bad, vmemo, &seqs, &first_ok, &n_ok);
        ++n_seq;
      }
    }
    row.o["n_seq"] = Json::number(static_cast<double>(seqs.a.size()));
    row.o["first_ok"] = Json::number(first_ok);
    row.o["n_ok"] = Json::number(n_ok);
    row.o["seqs"] = std::move(seqs);
    if (base) {
      Session baseline = *this;
      const auto t0 = Clock::now();
      const CmdOut rec = baseline.recommend_run(a, b, spec, seed);
      Json bj = Json::obj();
      bj.o["out"] = Json::str(pair_outcome_of(rec));
      bj.o["t"] = Json::number(secs(t0));
      if (rec.ok && baseline.doc.runs.count(rec.id))
        put_score(&bj, run_segments(baseline.doc, rec.id), baseline.pack);
      for (const char* key : {"solve_origin", "solve_cand_i", "solve_time_cut"})
        if (rec.extra.has(key)) bj.o[key + 6] = rec.extra.at(key);
      row.o["base"] = std::move(bj);
    }
    std::string line;
    dump17(row, &line);
    out << line << '\n';
    out.flush();
    ++n_pair;
  }
  o.extra.o["n_pair"] = Json::number(n_pair);
  o.extra.o["n_seq"] = Json::number(n_seq);
  o.extra.o["path"] = Json::str(out_path);
  return o;
}

CmdOut Session::tray_net_graph(const Json& payload) {
  CmdOut o;
  const std::string path = payload.at("path").as_str();
  const std::string out_path = payload.at("out").as_str();
  if (out_path.empty()) {
    o.ok = false;
    o.code = "BAD_ARG";
    return o;
  }
  Json side;
  const std::string lerr = open_tn_scene(this, path, &side);
  if (!lerr.empty()) {
    o.ok = false;
    o.code = lerr;
    o.error = path;
    return o;
  }
  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    o.ok = false;
    o.code = "OUT";
    return o;
  }
  std::unordered_set<int> only;
  const bool filter = payload.at("pairs").kind == Json::ARR && !payload.at("pairs").a.empty();
  if (filter)
    for (auto& x : payload.at("pairs").a) only.insert(static_cast<int>(x.as_num(-1)));
  const std::string scene = std::filesystem::path(path).filename().string();
  auto jv = [](Vec3 p) {
    Json a = Json::arr();
    a.a.push_back(Json::number(p.x));
    a.a.push_back(Json::number(p.y));
    a.a.push_back(Json::number(p.z));
    return a;
  };
  std::map<std::string, TnGraph> g0_of;
  const auto& pairs = side.at("pairs").a;
  int n_pair = 0;
  for (int pi = 0; pi < static_cast<int>(pairs.size()); ++pi) {
    if (filter && !only.count(pi)) continue;
    const Json& e = pairs[static_cast<size_t>(pi)];
    const auto a = e.at("a").as_str();
    const auto b = e.at("b").as_str();
    const auto spec = e.at("spec_id").as_str();
    const auto seed = static_cast<uint64_t>(e.at("seed").as_num(0));
    if (!doc.ports.count(a) || !doc.ports.count(b) || !doc.specs.count(spec)) {
      o.ok = false;
      o.code = "BAD_ARG";
      o.error = scene;
      return o;
    }
    const Port& PA = doc.ports.at(a);
    const Port& PB = doc.ports.at(b);
    const Spec& SP = doc.specs.at(spec);
    auto git = g0_of.find(spec);
    if (git == g0_of.end()) git = g0_of.emplace(spec, tn_island_graph(doc, pack, SP)).first;
    const TnGraph g = tn_with_ports(git->second, pack, SP, port_world_p(doc, PA), port_world_axis(doc, PA),
                                    port_world_p(doc, PB), port_world_axis(doc, PB));
    const Occupancy occ = via_occupancy(doc, pack, PA, PB, SP);
    const int nA = g.n_island, nB = g.n_island + 1;
    const Vec3 pA = g.nodes[static_cast<size_t>(nA)].c0;
    const Vec3 sA = g.nodes[static_cast<size_t>(nA)].c1;
    const Vec3 pB = g.nodes[static_cast<size_t>(nB)].c0;
    const Vec3 sB = g.nodes[static_cast<size_t>(nB)].c1;
    auto rel = [&](Vec3 p) { return p - pA; };
    Json row = Json::obj();
    row.o["scene"] = Json::str(scene);
    row.o["family"] = side.at("family");
    row.o["split"] = side.at("split");
    row.o["pair"] = Json::number(pi);
    row.o["a"] = Json::str(a);
    row.o["b"] = Json::str(b);
    row.o["spec"] = Json::str(spec);
    row.o["seed"] = Json::number(static_cast<double>(seed));
    row.o["hops"] = e.at("hops");
    row.o["graph_fp"] = Json::str(hex64(g.fp));
    row.o["n_island"] = Json::number(g.n_island);
    int n_edge = 0;
    for (auto& E : g.edges)
      if (E.kind != kTnPortEdge) ++n_edge;
    row.o["n_edge"] = Json::number(n_edge);
    row.o["cell"] = Json::number(occ.cell);
    row.o["R"] = Json::number(SP.r_min_mm);
    row.o["keep"] = Json::number(2.0 * SP.od_mm - 0.5 * pack.eps_mm);
    row.o["od"] = Json::number(SP.od_mm);
    row.o["eps"] = Json::number(pack.eps_mm);
    row.o["bend_extra"] = Json::number(pack.cable_bend_extra);
    row.o["span"] = Json::number(pack.clip_span(SolverKind::cable));
    row.o["clip_end"] = Json::number(pack.clip_end_mm);
    auto portj = [&](Vec3 p, Vec3 s) {
      Json j = Json::obj();
      j.o["p"] = jv(rel(p));
      j.o["s"] = jv(rel(s));
      j.o["dir"] = jv((s - p).normalized());
      return j;
    };
    Json ports = Json::obj();
    ports.o["a"] = portj(pA, sA);
    ports.o["b"] = portj(pB, sB);
    row.o["ports"] = std::move(ports);
    Json nodes = Json::arr();
    for (int i = 0; i < static_cast<int>(g.nodes.size()); ++i) {
      const TnNode& n = g.nodes[static_cast<size_t>(i)];
      Json nj = Json::obj();
      nj.o["i"] = Json::number(i);
      nj.o["kind"] = Json::str(i < g.n_island ? "island" : i == nA ? "port_a" : "port_b");
      const Vec3 lo = i >= g.n_island ? n.c0 : n.box.mn;
      const Vec3 hi = i >= g.n_island ? n.c0 : n.box.mx;
      nj.o["lo"] = jv(rel(lo));
      nj.o["hi"] = jv(rel(hi));
      nodes.a.push_back(std::move(nj));
    }
    row.o["nodes"] = std::move(nodes);
    auto on_v = [](const TnEdge& E, int v) { return E.a == v ? E.pa : E.pb; };
    Json edges = Json::arr();
    for (int i = 0; i < static_cast<int>(g.edges.size()); ++i) {
      const TnEdge& E = g.edges[static_cast<size_t>(i)];
      Json ej = Json::obj();
      ej.o["i"] = Json::number(i);
      ej.o["a"] = Json::number(E.a);
      ej.o["b"] = Json::number(E.b);
      ej.o["kind"] = Json::str(E.kind == kTnContact ? "contact" : E.kind == kTnHop ? "hop" : "port");
      ej.o["pa"] = jv(rel(E.pa));
      ej.o["pb"] = jv(rel(E.pb));
      ej.o["u_est"] = Json::number(E.u_est);
      Vec3 la, lb;
      if (E.kind == kTnPortEdge && E.b == nA) {
        la = sA;
        lb = E.pa;
      } else if (E.kind == kTnPortEdge && E.b == nB) {
        la = E.pa;
        lb = sB;
      } else {
        la = E.pa;
        lb = E.pb;
      }
      ej.o["los"] = Json::number(grid_los(occ, la, lb) ? 1 : 0);
      edges.a.push_back(std::move(ej));
    }
    row.o["edges"] = std::move(edges);
    Json legs = Json::arr();
    for (int v = 0; v < g.n_island; ++v) {
      const auto& adj = g.adj[static_cast<size_t>(v)];
      for (size_t i = 0; i < adj.size(); ++i)
        for (size_t j = i + 1; j < adj.size(); ++j) {
          int e1 = adj[i], e2 = adj[j];
          if (e1 > e2) std::swap(e1, e2);
          const Vec3 p1 = on_v(g.edges[static_cast<size_t>(e1)], v);
          const Vec3 p2 = on_v(g.edges[static_cast<size_t>(e2)], v);
          Json leg = Json::arr();
          leg.a.push_back(Json::number(v));
          leg.a.push_back(Json::number(e1));
          leg.a.push_back(Json::number(e2));
          leg.a.push_back(Json::number(grid_los(occ, p1, p2) ? 1 : 0));
          leg.a.push_back(Json::number((p1 - p2).length()));
          legs.a.push_back(std::move(leg));
        }
    }
    row.o["legs"] = std::move(legs);
    std::string line;
    dump17(row, &line);
    out << line << '\n';
    ++n_pair;
  }
  o.extra.o["n_pair"] = Json::number(n_pair);
  o.extra.o["path"] = Json::str(out_path);
  return o;
}

// ---- K-1 (docs/orders/k1-pool-order.md) --------------------------------------------------------------
// A pool of candidates, each solved alone on a run-free grid and verified alone; the verdict of two
// candidates together (verify_run_pair, the verifier's own loop bodies); the real ingest and whole-document
// recheck of an assignment. The candidates' coordinates are the solver's, read from the pool file.

namespace {

Json seg_json17(const Segment& s) {
  Json j = Json::obj();
  j.o["kind"] = Json::str(seg_kind_name(s.kind));
  j.o["a"] = vec3_json(s.a);
  j.o["b"] = vec3_json(s.b);
  j.o["radius"] = Json::number(s.radius);
  j.o["elbow_deg"] = Json::number(s.elbow_deg);
  j.o["arc_center"] = vec3_json(s.arc_center);
  return j;
}

std::vector<Segment> segs_from_json17(const Json& a) {
  std::vector<Segment> out;
  if (a.kind != Json::ARR) return out;
  for (auto& e : a.a) {
    Segment s;
    const std::string k = e.at("kind").as_str("line");
    s.kind = k == "arc" ? SegmentKind::arc : k == "elbow" ? SegmentKind::elbow : SegmentKind::line;
    s.a = vec3_from_json(e.at("a"));
    s.b = vec3_from_json(e.at("b"));
    s.radius = e.at("radius").as_num();
    s.elbow_deg = e.at("elbow_deg").as_num();
    s.arc_center = vec3_from_json(e.at("arc_center"));
    out.push_back(s);
  }
  return out;
}

std::string key17(double v) {
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

// A candidate's segments as one string: two candidates are the same run when these are equal.
std::string segs_key(const std::vector<Segment>& segs) {
  Json a = Json::arr();
  for (auto& s : segs) a.a.push_back(seg_json17(s));
  std::string o;
  dump17(a, &o);
  return o;
}

struct PoolPair {
  std::string a, b, spec;
  uint64_t seed = 0;
};

struct PoolCand {
  int pair = 0;
  std::vector<Segment> segs;
};

struct PoolFile {
  Json root;
  std::vector<PoolPair> pairs;
  std::vector<PoolCand> cands;
};

// "" on success, else BAD_ARG (unreadable or not a pool).
std::string load_pool(const std::string& path, PoolFile* pf) {
  std::ifstream f(path, std::ios::binary);
  std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string jerr;
  pf->root = parse_json(raw, &jerr);
  if (!f || !jerr.empty() || pf->root.at("format").as_str() != "obrussa-pool" ||
      pf->root.at("pairs").kind != Json::ARR || pf->root.at("cands").kind != Json::ARR)
    return "BAD_ARG";
  for (auto& e : pf->root.at("pairs").a) {
    PoolPair p;
    p.a = e.at("a").as_str();
    p.b = e.at("b").as_str();
    p.spec = e.at("spec").as_str();
    p.seed = static_cast<uint64_t>(e.at("seed").as_num(0));
    pf->pairs.push_back(std::move(p));
  }
  for (auto& e : pf->root.at("cands").a) {
    PoolCand c;
    c.pair = static_cast<int>(e.at("pair").as_num(-1));
    if (c.pair < 0 || c.pair >= static_cast<int>(pf->pairs.size())) return "BAD_ARG";
    c.segs = segs_from_json17(e.at("segs"));
    pf->cands.push_back(std::move(c));
  }
  return {};
}

Run pool_run(const Session& s, const PoolPair& p, const std::string& id, const std::string& group) {
  Run r;
  r.id = id;
  r.spec_id = p.spec;
  r.sys = s.doc.specs.at(p.spec).sys;
  r.a_port = p.a;
  r.b_port = p.b;
  r.status = RunStatus::verified;
  r.rule_pack_id = s.pack.id;
  r.seed = p.seed;
  r.solver = s.doc.specs.at(p.spec).solver;
  r.redundancy_group = group;
  return r;
}

void drop_run(Document* d, const std::string& id) {
  d->runs.erase(id);
  d->brep.erase(id);
  d->tess.erase(id);
  for (auto it = d->segments.begin(); it != d->segments.end();)
    it = it->second.run_id == id ? d->segments.erase(it) : std::next(it);
}

// The first failing check of a verdict: {check, id, meas, limit}, or an empty object.
Json first_fail_json(const VerifyResult& vr) {
  Json j = Json::obj();
  for (auto& c : vr.checks)
    if (!c.pass) {
      j.o["check"] = Json::str(c.id);
      j.o["detail"] = Json::str(c.detail);
      j.o["meas"] = Json::number(c.meas);
      j.o["limit"] = Json::number(c.limit);
      break;
    }
  return j;
}

// payload[key] as is, or read from the file payload[key + "_file"] (a command line holds 32 KB). A Json of
// kind NIL when neither is there or the file does not parse.
Json payload_list(const Json& payload, const std::string& key) {
  if (payload.at(key).kind == Json::ARR) return payload.at(key);
  const std::string file = payload.at(key + "_file").as_str();
  if (file.empty()) return {};
  std::ifstream f(file, std::ios::binary);
  std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string jerr;
  Json j = parse_json(raw, &jerr);
  return f && jerr.empty() ? j : Json();
}

// A double set for one scope and put back after.
struct DoubleScope {
  double* v;
  double prev;
  DoubleScope(double* p, double x) : v(p), prev(*p) { *p = x; }
  ~DoubleScope() { *v = prev; }
};

// The far tiers' margin over the clearance, mm.
constexpr double kPairFarMm = 1.0;
// The deep tier's margin: how far past touching (sag included) the capsules must overlap, mm.
constexpr double kPairDeepMm = 0.5;

}  // namespace

CmdOut Session::candidate_pool(const Json& payload) {
  using Clock = std::chrono::steady_clock;
  auto secs = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  CmdOut o;
  namespace fs = std::filesystem;
  const std::string path = payload.at("path").as_str();
  const std::string out_path = payload.at("out").as_str();
  const int k = std::clamp(static_cast<int>(payload.at("k").as_num(4)), 1, 64);
  const int lanes = std::clamp(static_cast<int>(payload.at("lanes").as_num(2)), 0, 8);
  // S-1a: > 0 gives every via leg a grid of its own, this many mm wider than the leg, in place of the grid of the
  // pair (solve_via_waypoints_windowed). 0 is the pool as it always was, key for key.
  const double via_window = std::clamp(payload.at("via_window_mm").as_num(0), 0.0, 20000.0);
  // The finest cell a leg grid uses, mm; 0 is the pack's coarsest (what the grid of a ship is coarsened to).
  const double via_cell = std::clamp(payload.at("via_cell_mm").as_num(0), 0.0, 100.0);
  // P-1d: a waste pipe is planned with heights that give every leg its fall (pn_routes) in place of the PN_WASTE refusal.
  const bool grade_waste = payload.at("grade_waste").as_bool(false);
  // N-1: layers > 0 lays every cable lane again that many layer pitches above and below it (tn_lane_pts' rise), and
  // pipe_lanes > 0 every pipe route that many lanes above and below it (pn_lane). Each is solved and verified alone
  // like any candidate, after all of layer 0, so a pair's candidates of layer 0 are the pool it always had. 0 is the
  // pool as it always was, key for key.
  const int layers = std::clamp(static_cast<int>(payload.at("layers").as_num(0)), 0, 2);
  const double layer_pitch = std::clamp(payload.at("layer_pitch_mm").as_num(kTnLayerPitchMm), 1.0, 200.0);
  const int pipe_lanes = std::clamp(static_cast<int>(payload.at("pipe_lanes").as_num(0)), 0, 2);
  const double pipe_gap = std::clamp(payload.at("pipe_lane_gap_mm").as_num(kPnLaneGapMm), 0.0, 200.0);
  const bool has_only = payload.at("pairs").kind == Json::ARR;
  std::unordered_set<int> only;
  if (has_only)
    for (auto& e : payload.at("pairs").a) only.insert(static_cast<int>(e.as_num(-1)));
  // N-6: slots names [pair, seq, slot, layer] keys and the pool builds those only, each solved and verified alone as the
  // full pool does, in the full pool's order; a pair it names no key of is skipped. The root's "slots" says of every key,
  // in the listed order, the id it took or the code it has none for: the solver's or the verifier's, DUP for a path this
  // call took already, the pair's early refusal, NO_SLOT for a key the pool's options and the pair's sequences do not
  // have. Without slots the pool is the pool it always was.
  using SlotKey = std::array<int, 4>;
  const Json& slots_in = payload.at("slots");
  const bool has_slots = !slots_in.is_null();
  std::map<SlotKey, size_t> slot_at;
  std::vector<SlotKey> slot_keys;
  std::unordered_set<int> slot_pairs;
  if (has_slots) {
    bool bad = has_only || slots_in.kind != Json::ARR;
    for (auto& e : slots_in.a) {
      if (bad) break;
      if (e.kind != Json::ARR || e.a.size() != 4) {
        bad = true;
        break;
      }
      SlotKey key{};
      for (size_t t = 0; t < 4 && !bad; ++t) {
        const double v = e.a[t].as_num(0.5);
        bad = e.a[t].kind != Json::NUM || v != std::floor(v) || std::fabs(v) > 1e6;
        key[t] = bad ? 0 : static_cast<int>(v);
      }
      if (!bad && !slot_at.emplace(key, slot_keys.size()).second) bad = true;
      if (!bad) {
        slot_keys.push_back(key);
        slot_pairs.insert(key[0]);
      }
    }
    if (bad) {
      o.ok = false;
      o.code = "BAD_ARG";
      o.error = "slots";
      return o;
    }
  }
  std::vector<std::pair<int, std::string>> slot_res(slot_keys.size(), {-1, std::string()});
  std::map<int, std::string> early_of;
  std::error_code ec;
  if (out_path.empty() || fs::exists(out_path, ec)) {
    o.ok = false;
    o.code = out_path.empty() ? "BAD_ARG" : "EXISTS";
    return o;
  }
  Json side;
  const std::string lerr = open_tn_scene(this, path, &side);
  if (!lerr.empty()) {
    o.ok = false;
    o.code = lerr;
    o.error = path;
    return o;
  }
  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    o.ok = false;
    o.code = "OUT";
    return o;
  }
  struct ProbeOn {
    bool prev;
    ProbeOn() : prev(solver_probe()) { set_solver_probe(true); }
    ~ProbeOn() { set_solver_probe(prev); }
  } probe_on;
  // The pack's tray fill limit for this pool, as given: a tighter one makes C-FILL bind on a scene whose trays
  // are roomy. The pool records it and AssignCheck reads it back.
  DoubleScope fill_scope(&pack.tray_fill_max, payload.at("fill_max").as_num(pack.tray_fill_max));
  Json root = Json::obj();
  root.o["tray_fill_max"] = Json::number(pack.tray_fill_max);
  root.o["format"] = Json::str("obrussa-pool");
  root.o["ver"] = Json::number(1);
  root.o["scene"] = Json::str(fs::path(path).filename().string());
  root.o["k"] = Json::number(k);
  root.o["lanes"] = Json::number(lanes);
  if (via_window > 0) {
    root.o["via_window_mm"] = Json::number(via_window);
    root.o["via_cell_mm"] = Json::number(via_cell > 0 ? via_cell : pack.cell_mm_max);
  }
  if (grade_waste) root.o["grade_waste"] = Json::boolean(true);
  if (layers > 0) {
    root.o["layers"] = Json::number(layers);
    root.o["layer_pitch_mm"] = Json::number(layer_pitch);
  }
  if (pipe_lanes > 0) {
    root.o["pipe_lanes"] = Json::number(pipe_lanes);
    root.o["pipe_lane_gap_mm"] = Json::number(pipe_gap);
  }
  root.o["pitch_mm"] = Json::number(kTnLanePitchMm);
  root.o["eps"] = Json::number(pack.eps_mm);
  // What the surrogate needs of the scene: per spec the cable area, the sample step key and the fill limit;
  // per prefer corridor the tray area.
  std::vector<double> ds_all;
  Json specs = Json::obj();
  for (auto& kv : doc.specs) {
    const double ds = clip_sample_step_mm(pack, kv.second);
    if (std::find(ds_all.begin(), ds_all.end(), ds) == ds_all.end()) ds_all.push_back(ds);
    Json sj = Json::obj();
    sj.o["area"] = Json::number(cable_area(kv.second));
    sj.o["ds"] = Json::str(key17(ds));
    sj.o["limit"] = Json::number(fill_limit(pack, kv.second));
    sj.o["od"] = Json::number(kv.second.od_mm);
    specs.o[kv.first] = std::move(sj);
  }
  root.o["specs"] = std::move(specs);
  Json trays = Json::obj();
  for (auto& ck : doc.corridors) {
    if (!ck.second.prefer) continue;
    const Instance* inst = nullptr;
    auto it = doc.instances.find(ck.second.solid_id);
    if (it != doc.instances.end()) inst = &it->second;
    else
      for (auto& ik : doc.instances)
        if (ik.second.body_id == ck.second.solid_id) inst = &ik.second;
    if (!inst) continue;
    auto bit = doc.bodies.find(inst->body_id);
    if (bit != doc.bodies.end()) trays.o[ck.second.id] = Json::number(tray_area(bit->second));
  }
  root.o["trays"] = std::move(trays);

  Json pairs_out = Json::arr();
  Json cands = Json::arr();
  double t_graph = 0, t_occ = 0, t_solve = 0, t_verify = 0, t_fill = 0, t_plan = 0;
  double t_isl = 0, t_ports = 0, t_ksp = 0;  // t_graph, taken apart (only a windowed pool reports them)
  int n_try = 0, n_solved = 0, n_ok = 0, n_dup = 0, n_pipe = 0;
  int n_win = 0;
  long long cells_max = 0;
  OccIndex occ_ix;
  if (via_window > 0) {
    occ_ix = make_occ_index(doc);
    occ_ix.min_cell = via_cell > 0 ? via_cell : pack.cell_mm_max;
  }
  // What the planners derive from the document and the spec alone is derived once per spec, not once per pair:
  // the island graph (tray_islands samples every tray every 10 mm against the equipment) and the pipe racks.
  std::map<std::string, TnGraph> island_graphs;
  PnCache pn_cache;
  const auto& pairs = side.at("pairs").a;
  for (size_t pi = 0; pi < pairs.size(); ++pi) {
    const Json& e = pairs[pi];
    const std::string a = e.at("a").as_str(), b = e.at("b").as_str(), spec = e.at("spec_id").as_str();
    const auto seed = static_cast<uint64_t>(e.at("seed").as_num(0));
    Json pj = Json::obj();
    pj.o["pair"] = Json::number(static_cast<double>(pi));
    pj.o["a"] = Json::str(a);
    pj.o["b"] = Json::str(b);
    pj.o["spec"] = Json::str(spec);
    pj.o["seed"] = Json::number(static_cast<double>(seed));
    if ((has_only && !only.count(static_cast<int>(pi))) || (has_slots && !slot_pairs.count(static_cast<int>(pi)))) {
      pj.o["early"] = Json::str("skipped");
      pairs_out.a.push_back(std::move(pj));
      continue;
    }
    const CmdOut early = refuse_early(a, b, spec);
    if (!early.ok) {
      early_of[static_cast<int>(pi)] = pair_outcome_of(early);
      pj.o["early"] = Json::str(pair_outcome_of(early));
      pairs_out.a.push_back(std::move(pj));
      continue;
    }
    if (!doc.ports.count(a) || !doc.ports.count(b) || !doc.specs.count(spec)) {
      early_of[static_cast<int>(pi)] = "NOT_CABLE";
      pj.o["early"] = Json::str("NOT_CABLE");
      pairs_out.a.push_back(std::move(pj));
      continue;
    }
    const Port& PA = doc.ports.at(a);
    const Port& PB = doc.ports.at(b);
    const Spec& SP = doc.specs.at(spec);
    const double ds_own = clip_sample_step_mm(pack, SP);
    std::map<std::string, int> fail;
    std::unordered_set<std::string> seen;
    int pair_ok = 0;
    size_t n_seq = 0;
    // N-6: the index of the key (pi, seq, slot, layer) in slots, -1 for a key slots does not name, -2 with no slots.
    auto want = [&](size_t seq, int slot, int layer) -> long {
      if (!has_slots) return -2;
      const auto it = slot_at.find(SlotKey{static_cast<int>(pi), static_cast<int>(seq), slot, layer});
      return it == slot_at.end() ? -1 : static_cast<long>(it->second);
    };
    auto settle = [&](long w, const std::string& code) {
      if (w >= 0) slot_res[static_cast<size_t>(w)] = {code.empty() ? static_cast<int>(cands.a.size()) - 1 : -1, code};
    };
    // A candidate the solver or the planner gave: verified alone, kept once per run, put in the pool with its fill.
    // A cable's and a pipe's go through these lines, so a pipe's rows read as a cable's. layered: the pool lays its
    // kind in layers (N-1), and the candidate says which.
    auto take = [&](const SolveResult& sr, size_t seq, int slot, double ts, int layer, bool layered) -> std::string {
      ++n_solved;
      auto t0 = Clock::now();
      const CmdOut v = verify_candidate(a, b, spec, seed, sr);
      const double tv = secs(t0);
      t_verify += tv;
      if (!v.ok) {
        const std::string why = pair_outcome_of(v);
        ++fail[why];
        return why;
      }
      if (!seen.insert(segs_key(sr.segs)).second) {
        ++n_dup;
        return "DUP";
      }
      ++n_ok;
      ++pair_ok;
      Json cj = Json::obj();
      cj.o["id"] = Json::number(static_cast<double>(cands.a.size()));
      cj.o["pair"] = Json::number(static_cast<double>(pi));
      cj.o["seq"] = Json::number(static_cast<double>(seq));
      cj.o["slot"] = Json::number(slot);
      if (layered) cj.o["layer"] = Json::number(layer);
      cj.o["t_solve"] = Json::number(ts);
      cj.o["t_verify"] = Json::number(tv);
      put_score(&cj, sr.segs, pack);
      Json sj = Json::arr();
      for (auto& s : sr.segs) sj.a.push_back(seg_json17(s));
      cj.o["segs"] = std::move(sj);
      t0 = Clock::now();
      Json own = Json::arr();
      for (const FillEntry& en : fill_entries(doc, ds_own, sr.segs)) {
        Json ej = Json::obj();
        ej.o["c"] = Json::str(en.corridor);
        ej.o["A"] = Json::number(en.tray_area);
        ej.o["closed"] = Json::boolean(en.closed);
        own.a.push_back(std::move(ej));
      }
      Json mem = Json::obj();
      for (double ds : ds_all) {
        Json ids = Json::arr();
        for (const std::string& id : fill_members(doc, ds, sr.segs)) ids.a.push_back(Json::str(id));
        mem.o[key17(ds)] = std::move(ids);
      }
      t_fill += secs(t0);
      Json fj = Json::obj();
      fj.o["own"] = std::move(own);
      fj.o["mem"] = std::move(mem);
      cj.o["fill"] = std::move(fj);
      cands.a.push_back(std::move(cj));
      return std::string();
    };
    if (SP.solver == SolverKind::pipe) {
      // P-1c: a pipe's candidates are the rack network's routes, best first (pn_routes, P-1b), each verified alone.
      // The network has no lanes, so every route is slot 0 and two pipes on one rack clash: the pair table says so.
      // t_solve of a route is the planner's time for the pair shared evenly, the planner being one call.
      auto t0 = Clock::now();
      const std::vector<PnResult> routes = pn_routes(doc, pack, PA, PB, SP, k, {}, &pn_cache, grade_waste);
      const double plan = secs(t0);
      t_plan += plan;
      ++n_pipe;
      pj.o["kind"] = Json::str("pipe");
      for (size_t i = 0; i < routes.size(); ++i) {
        const SolveResult& sr = routes[i].sr;
        if (sr.ok) ++n_seq;
        const long w = want(i, 0, 0);
        if (w == -1) continue;
        ++n_try;
        if (!sr.ok) {
          const std::string why = sr.code.empty() ? "NO_PATH" : sr.code;
          ++fail[why];
          settle(w, why);
          continue;
        }
        settle(w, take(sr, i, 0, plan / static_cast<double>(routes.size()), 0, pipe_lanes > 0));
      }
      // N-1: the routes again, a lane up and a lane down, ... (a route the planner missed is counted once, above).
      for (int jl = 1; jl < 2 * pipe_lanes + 1; ++jl) {
        const int layer = pool_nth(jl);
        for (size_t i = 0; i < routes.size(); ++i) {
          const long w = want(i, 0, layer);
          if (w == -1) continue;
          if (!routes[i].sr.ok) {
            settle(w, routes[i].sr.code.empty() ? "NO_PATH" : routes[i].sr.code);
            continue;
          }
          ++n_try;
          const PnResult l = pn_lane(routes[i], layer * (SP.od_mm + pipe_gap), SP);
          if (!l.sr.ok) {
            ++fail[l.sr.code];
            settle(w, l.sr.code.empty() ? "NO_PATH" : l.sr.code);
            continue;
          }
          settle(w, take(l.sr, i, 0, 0.0, layer, true));
        }
      }
    } else {
      auto t0 = Clock::now();
      auto git = island_graphs.find(spec);
      if (git == island_graphs.end()) git = island_graphs.emplace(spec, tn_island_graph(doc, pack, SP)).first;
      t_isl += secs(t0);
      const auto t1 = Clock::now();
      const TnGraph g = tn_with_ports(git->second, pack, SP, port_world_p(doc, PA), port_world_axis(doc, PA),
                                      port_world_p(doc, PB), port_world_axis(doc, PB));
      t_ports += secs(t1);
      const auto t2 = Clock::now();
      const auto list = tn_kshortest(g, pack, SP, k, kTnFallbackPops, nullptr, true);
      t_ksp += secs(t2);
      t_graph += secs(t0);
      t0 = Clock::now();
      Occupancy occ;
      if (via_window <= 0) occ = via_occupancy(doc, pack, PA, PB, SP, lanes > 0);
      t_occ += secs(t0);
      n_seq = list.size();
      const int n_slot = 2 * lanes + 1;
      for (int jl = 0; jl < 2 * layers + 1; ++jl) {
        const int layer = pool_nth(jl);
        for (size_t i = 0; i < list.size(); ++i)
          for (int j = 0; j < n_slot; ++j) {
            const int slot = pool_nth(j);
            const long w = want(i, slot, layer);
            if (w == -1) continue;
            const std::vector<Vec3> pts = slot == 0 && layer == 0
                                              ? list[i].pts
                                              : tn_lane_pts(list[i].pts, slot * kTnLanePitchMm, SP, pack,
                                                            layer * layer_pitch);
            ++n_try;
            t0 = Clock::now();
            ViaWinStat ws;
            const SolveResult sr = via_window > 0
                                       ? solve_via_waypoints_windowed(doc, pack, occ_ix, SP, PA, PB, pts, via_window,
                                                                      lanes > 0, nullptr, &ws)
                                       : solve_via_waypoints(occ, doc, pack, SP, pts);
            const double ts = secs(t0);
            if (via_window > 0) {  // the grids are built inside the call: their time is the occupancy's, not the solve's
              t_occ += ws.t_win;
              t_solve += ts - ws.t_win;
              n_win += ws.n_win;
              cells_max = std::max(cells_max, ws.cells_max);
            } else {
              t_solve += ts;
            }
            if (!sr.ok) {
              const std::string why = sr.code.empty() ? "NO_PATH" : sr.code;
              ++fail[why];
              settle(w, why);
              continue;
            }
            settle(w, take(sr, i, slot, ts, layer, layers > 0));
          }
      }
    }
    pj.o["n_seq"] = Json::number(static_cast<double>(n_seq));
    pj.o["n_ok"] = Json::number(pair_ok);
    Json fj = Json::obj();
    for (auto& kv : fail) fj.o[kv.first] = Json::number(kv.second);
    pj.o["fail"] = std::move(fj);
    pairs_out.a.push_back(std::move(pj));
  }
  Json cost = Json::obj();
  cost.o["n_try"] = Json::number(n_try);
  cost.o["n_solved"] = Json::number(n_solved);
  cost.o["n_ok"] = Json::number(n_ok);
  cost.o["n_dup"] = Json::number(n_dup);
  cost.o["t_graph"] = Json::number(t_graph);
  cost.o["t_occ"] = Json::number(t_occ);
  cost.o["t_solve"] = Json::number(t_solve);
  cost.o["t_verify"] = Json::number(t_verify);
  cost.o["t_fill"] = Json::number(t_fill);
  if (n_pipe > 0) {  // a pool with no pipe pair has the cost block it always had
    cost.o["n_pipe"] = Json::number(n_pipe);
    cost.o["t_plan"] = Json::number(t_plan);
  }
  if (via_window > 0) {  // only a windowed pool counts its grids
    cost.o["n_win"] = Json::number(n_win);
    cost.o["t_isl"] = Json::number(t_isl);
    cost.o["t_ports"] = Json::number(t_ports);
    cost.o["t_ksp"] = Json::number(t_ksp);
    cost.o["cells_max"] = Json::number(static_cast<double>(cells_max));
  }
  if (has_slots) {
    Json sl = Json::arr();
    int n_took = 0;
    for (size_t t = 0; t < slot_keys.size(); ++t) {
      auto& r = slot_res[t];
      if (r.first < 0 && r.second.empty()) {
        const auto it = early_of.find(slot_keys[t][0]);
        r.second = it != early_of.end() ? it->second : "NO_SLOT";
      }
      Json sj = Json::obj();
      Json kj = Json::arr();
      for (int v : slot_keys[t]) kj.a.push_back(Json::number(v));
      sj.o["key"] = std::move(kj);
      if (r.first >= 0) {
        sj.o["id"] = Json::number(r.first);
        ++n_took;
      } else {
        sj.o["code"] = Json::str(r.second);
      }
      sl.a.push_back(std::move(sj));
    }
    root.o["slots"] = std::move(sl);
    cost.o["n_slots"] = Json::number(static_cast<double>(slot_keys.size()));
    cost.o["n_took"] = Json::number(n_took);
  }
  root.o["cost"] = cost;
  root.o["pairs"] = std::move(pairs_out);
  root.o["cands"] = std::move(cands);
  std::string text;
  dump17(root, &text);
  out << text << '\n';
  o.extra = cost;
  o.extra.o["path"] = Json::str(out_path);
  return o;
}

CmdOut Session::pairwise_candidates(const Json& payload) {
  using Clock = std::chrono::steady_clock;
  auto secs = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  CmdOut o;
  namespace fs = std::filesystem;
  const std::string path = payload.at("path").as_str();
  const std::string pool_path = payload.at("pool").as_str();
  const std::string out_path = payload.at("out").as_str();
  const bool all = payload.at("all").as_bool(false);
  const bool exact_only = payload.at("exact").as_bool(false);  // no far tier: every pair through verify_run_pair
  const Json pair_list = all ? Json() : payload_list(payload, "pairs");
  std::error_code ec;
  const bool bad = out_path.empty() || (!all && pair_list.kind != Json::ARR);
  if (bad || fs::exists(out_path, ec)) {
    o.ok = false;
    o.code = bad ? "BAD_ARG" : "EXISTS";
    return o;
  }
  Json side;
  const std::string lerr = open_tn_scene(this, path, &side);
  if (!lerr.empty()) {
    o.ok = false;
    o.code = lerr;
    o.error = path;
    return o;
  }
  PoolFile pf;
  if (load_pool(pool_path, &pf) != "") {
    o.ok = false;
    o.code = "BAD_ARG";
    o.error = pool_path;
    return o;
  }
  // The groups of candidates for this call (C-SEP), default none.
  std::map<int, std::string> group_of;
  if (payload.at("groups").kind == Json::OBJ)
    for (auto& kv : payload.at("groups").o) group_of[std::atoi(kv.first.c_str())] = kv.second.as_str();
  const int n_cand = static_cast<int>(pf.cands.size());
  std::vector<std::pair<int, int>> want;
  if (all) {
    for (int n = 0; n < n_cand; ++n)
      for (int q = 0; q < n_cand; ++q)
        if (pf.cands[static_cast<size_t>(n)].pair != pf.cands[static_cast<size_t>(q)].pair) want.emplace_back(n, q);
  } else {
    for (auto& e : pair_list.a) {
      const int n = static_cast<int>(e.a.size() > 0 ? e.a[0].as_num(-1) : -1);
      const int q = static_cast<int>(e.a.size() > 1 ? e.a[1].as_num(-1) : -1);
      if (n < 0 || q < 0 || n >= n_cand || q >= n_cand || n == q) {
        o.ok = false;
        o.code = "BAD_ARG";
        o.error = "pair index";
        return o;
      }
      want.emplace_back(n, q);
    }
  }
  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    o.ok = false;
    o.code = "OUT";
    return o;
  }
  // Per candidate: its bounds (whole and per segment) for the far tiers, and (when the exact tier needs
  // it) its sweep.
  struct Box {
    Aabb box;
    std::vector<Aabb> seg;
    bool ready = false;
  };
  std::vector<Box> boxes(pf.cands.size());
  auto box_of = [&](int n) -> const Box& {
    Box& bx = boxes[static_cast<size_t>(n)];
    if (bx.ready) return bx;
    const PoolCand& c = pf.cands[static_cast<size_t>(n)];
    const double rad = doc.specs.at(pf.pairs[static_cast<size_t>(c.pair)].spec).od_mm * 0.5;
    for (auto& s : c.segs) {
      const double m = rad + seg_piece_sag(s);
      Aabb sb;
      for (auto& p : seg_pieces(s)) {
        sb.expand(p.first);
        sb.expand(p.second);
      }
      sb.mn = sb.mn - Vec3{m, m, m};
      sb.mx = sb.mx + Vec3{m, m, m};
      bx.seg.push_back(sb);
      bx.box.expand(sb.mn);
      bx.box.expand(sb.mx);
    }
    bx.ready = true;
    return bx;
  };
  std::unordered_map<int, std::string> sweeps;
  Document w = doc;  // the scratch document: the scene and, while a pair is checked, its two runs
  Json rows = Json::arr();
  constexpr int kTiers = 5;
  int n_tier[kTiers] = {};
  double t_tier[kTiers] = {};
  int n_fail = 0, n_timeout = 0;
  const double eps = pack.eps_mm;
  for (auto& pr : want) {
    const int n = pr.first, q = pr.second;
    const PoolCand& cn = pf.cands[static_cast<size_t>(n)];
    const PoolCand& cq = pf.cands[static_cast<size_t>(q)];
    const PoolPair& pn = pf.pairs[static_cast<size_t>(cn.pair)];
    const PoolPair& pq = pf.pairs[static_cast<size_t>(cq.pair)];
    const std::string gn = group_of.count(n) ? group_of[n] : std::string();
    const std::string gq = group_of.count(q) ? group_of[q] : std::string();
    const Run rn = pool_run(*this, pn, "K1_NEW", gn);
    const Run rq = pool_run(*this, pq, "K1_OTHER", gq);
    const bool sep = !gn.empty() && gn == gq;
    bool pass = true;
    std::string check;
    int tier = 4;
    auto t0 = Clock::now();
    const double need = pack.clearance(rn.sys, rq.sys);
    const double far = need + eps + kPairFarMm;  // gaps at or beyond this pass C-CLASH and C-SEG's distance
    const Box& bn = box_of(n);
    const Box& bq = box_of(q);
    // Waste over potable (C-SEG's z rule) reads the plan-view gap, which the 3D gap above does not bound (a pipe
    // 500 mm straight above another is far in 3D and touching in plan): a pair with a water run goes to the verifier.
    const bool water = rn.sys == SystemKind::water_waste || rn.sys == SystemKind::water_potable ||
                       rq.sys == SystemKind::water_waste || rq.sys == SystemKind::water_potable;
    if (!sep && !exact_only && !water) {
      if (aabb_sep(bn.box, bq.box) >= far) {
        tier = 0;
      } else {
        bool clear = true;
        for (size_t x = 0; x < bn.seg.size() && clear; ++x)
          for (size_t y = 0; y < bq.seg.size() && clear; ++y)
            if (aabb_sep(bn.seg[x], bq.seg[y]) < far) clear = false;
        if (clear) {
          tier = 1;
        } else {
          const double rad_n = doc.specs.at(pn.spec).od_mm * 0.5, rad_q = doc.specs.at(pq.spec).od_mm * 0.5;
          clear = true;
          bool deep = false;
          for (size_t x = 0; x < cn.segs.size() && !deep; ++x)
            for (size_t y = 0; y < cq.segs.size() && !deep; ++y) {
              if (aabb_sep(bn.seg[x], bq.seg[y]) >= far) continue;
              const double pg = piece_gap(cn.segs[x], rad_n, cq.segs[y], rad_q);
              if (pg < far) clear = false;
              // Deep: the chord capsules overlap by more than both sagittas and the margin, so the true tubes
              // overlap (the sweeps' extrema read inner or contact) and verify_run_pair's capsule fallback
              // finds this segment pair's gap below -eps: C-CLASH fails.
              const double sags = seg_piece_sag(cn.segs[x]) + seg_piece_sag(cq.segs[y]);
              if (pg < -eps - kPairDeepMm && pg + 2 * sags <= -kPairDeepMm) deep = true;
            }
          if (deep) {
            tier = 3;
            pass = false;
            check = "C-CLASH";
          } else if (clear) {
            tier = 2;
          }
        }
      }
    }
    if (tier >= 4) {
      for (int idx : {n, q}) {
        if (sweeps.count(idx)) continue;
        const PoolCand& c = pf.cands[static_cast<size_t>(idx)];
        auto sw = sweep_run_solid(c.segs, doc.specs.at(pf.pairs[static_cast<size_t>(c.pair)].spec).od_mm);
        sweeps[idx] = sw.ok ? std::move(sw.brep) : std::string();
      }
      w.runs["K1_NEW"] = rn;
      w.runs["K1_OTHER"] = rq;
      Run* pn_run = &w.runs["K1_NEW"];
      Run* pq_run = &w.runs["K1_OTHER"];
      attach_segs(&w, pn_run, cn.segs);
      attach_segs(&w, pq_run, cq.segs);
      if (!sweeps[n].empty()) w.brep["K1_NEW"] = sweeps[n];
      if (!sweeps[q].empty()) w.brep["K1_OTHER"] = sweeps[q];
      const VerifyResult vr = verify_run_pair(w, pack, *pn_run, *pq_run);
      pass = vr.ok;
      for (auto& c : vr.checks)
        if (!c.pass) {
          check = c.id;
          if (c.detail == "EXTREMA_TIMEOUT") ++n_timeout;
          break;
        }
      drop_run(&w, "K1_NEW");
      drop_run(&w, "K1_OTHER");
    }
    const double dt = secs(t0);
    ++n_tier[tier];
    t_tier[tier] += dt;
    if (!pass) ++n_fail;
    Json row = Json::arr();
    row.a.push_back(Json::number(n));
    row.a.push_back(Json::number(q));
    row.a.push_back(Json::number(pass ? 1 : 0));
    row.a.push_back(Json::number(tier));
    row.a.push_back(Json::str(check));
    row.a.push_back(Json::number(dt));
    rows.a.push_back(std::move(row));
  }
  Json res = Json::obj();
  res.o["format"] = Json::str("obrussa-pairs");
  res.o["ver"] = Json::number(1);
  for (int t = 0; t < kTiers; ++t) {
    res.o["n_t" + std::to_string(t)] = Json::number(n_tier[t]);
    res.o["t_t" + std::to_string(t)] = Json::number(t_tier[t]);
  }
  res.o["n_fail"] = Json::number(n_fail);
  res.o["n_timeout"] = Json::number(n_timeout);
  res.o["rows"] = std::move(rows);
  std::string text;
  dump17(res, &text);
  out << text << '\n';
  o.extra = res;
  o.extra.o.erase("rows");
  o.extra.o["path"] = Json::str(out_path);
  return o;
}

CmdOut Session::ingest_candidate(const Json& payload) {
  SolveResult sr;
  sr.segs = segs_from_json17(payload.at("segs"));
  const auto sit = doc.specs.find(payload.at("spec").as_str());
  sr.ok = !sr.segs.empty();
  sr.code = sr.ok ? "" : "NO_PATH";
  sr.solver = sit == doc.specs.end() ? SolverKind::cable : sit->second.solver;
  return ingest_solve(payload.at("a").as_str(), payload.at("b").as_str(), payload.at("spec").as_str(),
                      static_cast<uint64_t>(payload.at("seed").as_num(0)), sr, payload.at("group").as_str());
}

CmdOut Session::pipe_net_route(const Json& payload) {
  const std::string a = payload.at("a").as_str(), b = payload.at("b").as_str(), spec_id = payload.at("spec").as_str();
  auto pa = doc.ports.find(a);
  auto pb = doc.ports.find(b);
  auto sit = doc.specs.find(spec_id);
  if (pa == doc.ports.end() || pb == doc.ports.end() || sit == doc.specs.end()) {
    CmdOut o;
    o.ok = false;
    o.code = "BAD_REF";
    o.error = "missing port or spec";
    return o;
  }
  std::vector<std::string> racks;
  if (payload.has("racks"))
    for (const Json& r : payload.at("racks").a) racks.push_back(r.as_str());
  const bool grade_waste = payload.at("grade_waste").as_bool(false);
  const PnResult pr = pn_route(doc, pack, pa->second, pb->second, sit->second, racks, grade_waste);
  Json pn = Json::obj();
  pn.o["n_island"] = Json::number(pr.st.n_island);
  pn.o["n_rack"] = Json::number(pr.st.n_rack);
  pn.o["n_chain"] = Json::number(pr.st.n_chain);
  pn.o["n_node"] = Json::number(pr.st.n_node);
  pn.o["n_leg"] = Json::number(pr.st.n_leg);
  pn.o["n_conn_a"] = Json::number(pr.st.n_conn_a);
  pn.o["n_conn_b"] = Json::number(pr.st.n_conn_b);
  pn.o["n_pop"] = Json::number(pr.st.n_pop);
  pn.o["build_ms"] = Json::number(pr.st.build_ms);
  pn.o["search_ms"] = Json::number(pr.st.search_ms);
  if (grade_waste) {  // a flag-off answer has the keys it always had
    pn.o["n_search"] = Json::number(pr.st.n_search);
    pn.o["n_soft"] = Json::number(pr.st.n_soft);
  }
  Json used = Json::arr();
  for (const std::string& r : pr.racks) used.a.push_back(Json::str(r));
  pn.o["racks"] = used;
  CmdOut o;
  if (!pr.sr.ok) {
    o.ok = false;
    o.code = pr.sr.code;
    o.error = pr.sr.detail;
  } else {
    o = ingest_solve(a, b, spec_id, static_cast<uint64_t>(payload.at("seed").as_num(0)), pr.sr,
                     payload.at("group").as_str());
  }
  o.extra.o["pn"] = pn;
  return o;
}

CmdOut Session::assign_check(const Json& payload) {
  using Clock = std::chrono::steady_clock;
  auto secs = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  CmdOut o;
  namespace fs = std::filesystem;
  const std::string path = payload.at("path").as_str();
  const std::string pool_path = payload.at("pool").as_str();
  const std::string out_path = payload.at("out").as_str();
  const Json assign_list = payload_list(payload, "assigns");
  std::error_code ec;
  const bool bad = out_path.empty() || assign_list.kind != Json::ARR;
  if (bad || fs::exists(out_path, ec)) {
    o.ok = false;
    o.code = bad ? "BAD_ARG" : "EXISTS";
    return o;
  }
  Json side;
  const std::string lerr = open_tn_scene(this, path, &side);
  if (!lerr.empty()) {
    o.ok = false;
    o.code = lerr;
    o.error = path;
    return o;
  }
  PoolFile pf;
  if (load_pool(pool_path, &pf) != "") {
    o.ok = false;
    o.code = "BAD_ARG";
    o.error = pool_path;
    return o;
  }
  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    o.ok = false;
    o.code = "OUT";
    return o;
  }
  DoubleScope fill_scope(&pack.tray_fill_max, pf.root.at("tray_fill_max").as_num(pack.tray_fill_max));
  const Document keep = doc;
  int n_assign = 0;
  for (auto& as : assign_list.a) {
    if (as.kind != Json::ARR) {
      o.ok = false;
      o.code = "BAD_ARG";
      return o;
    }
    std::vector<std::string> run_ids;
    Json items = Json::arr();
    auto t0 = Clock::now();
    for (auto& it : as.a) {
      const int c = static_cast<int>(it.at("c").as_num(-1));
      if (c < 0 || c >= static_cast<int>(pf.cands.size())) {
        o.ok = false;
        o.code = "BAD_ARG";
        o.error = "cand index";
        return o;
      }
      const PoolCand& pc = pf.cands[static_cast<size_t>(c)];
      const PoolPair& pp = pf.pairs[static_cast<size_t>(pc.pair)];
      SolveResult sr;
      sr.ok = true;
      sr.segs = pc.segs;
      sr.solver = doc.specs.at(pp.spec).solver;
      const CmdOut r = ingest_solve(pp.a, pp.b, pp.spec, pp.seed, sr, it.at("g").as_str());
      Json ij = Json::obj();
      ij.o["c"] = Json::number(c);
      ij.o["ok"] = Json::boolean(r.ok);
      if (r.ok) run_ids.push_back(r.id);
      else {
        ij.o["code"] = Json::str(r.code);
        if (r.extra.has("meas")) ij.o["meas"] = r.extra.at("meas");
        if (r.extra.has("limit")) ij.o["limit"] = r.extra.at("limit");
      }
      items.a.push_back(std::move(ij));
    }
    const double t_ingest = secs(t0);
    // The whole-document recheck: every accepted run verified again against all the others.
    t0 = Clock::now();
    Json rechecks = Json::arr();
    size_t at = 0;
    for (auto& ij : items.a) {
      if (!ij.at("ok").as_bool(false)) continue;
      const Run& run = doc.runs.at(run_ids[at++]);
      const VerifyResult vr = verify_run(doc, pack, run);
      Json rj = Json::obj();
      rj.o["c"] = ij.at("c");
      rj.o["ok"] = Json::boolean(vr.ok);
      if (!vr.ok) rj.o["why"] = first_fail_json(vr);
      rechecks.a.push_back(std::move(rj));
    }
    const double t_recheck = secs(t0);
    Json row = Json::obj();
    row.o["i"] = Json::number(n_assign++);
    row.o["items"] = std::move(items);
    row.o["recheck"] = std::move(rechecks);
    row.o["t_ingest"] = Json::number(t_ingest);
    row.o["t_recheck"] = Json::number(t_recheck);
    std::string line;
    dump17(row, &line);
    out << line << '\n';
    out.flush();
    doc = keep;
    undo_stack.clear();
    redo_stack.clear();
  }
  o.extra.o["n_assign"] = Json::number(n_assign);
  o.extra.o["path"] = Json::str(out_path);
  return o;
}

CmdOut Session::commit_run(const std::string& run_id) {
  CmdOut o;
  auto it = doc.runs.find(run_id);
  if (it == doc.runs.end()) {
    o.ok = false;
    o.code = "NO_RUN";
    return o;
  }
  if (it->second.status == RunStatus::stale || it->second.status == RunStatus::failed) {
    o.ok = false;
    o.code = "NOT_COMMITTING";
    o.error = "stale/failed";
    return o;
  }
  auto vr = verify_run(doc, pack, it->second);
  if (!vr.ok) {
    o.ok = false;
    o.code = "VERIFY";
    for (auto& c : vr.checks)
      if (!c.pass) {
        fill_verify_fail(&o, c);
        break;
      }
    return o;
  }
  auto sit = doc.specs.find(it->second.spec_id);
  if (sit == doc.specs.end()) {
    o.ok = false;
    o.code = "NO_SPEC";
    return o;
  }
  Document probe = doc;
  if (!stamp_run_geom(&probe, it->second, sit->second, pack, occ_available(), &o.code)) {
    o.ok = false;
    if (o.error.empty()) o.error = "sweep solid failed";
    return o;
  }
  auto vr2 = verify_run(probe, pack, it->second);
  if (!vr2.ok) {
    o.ok = false;
    o.code = "VERIFY";
    for (auto& c : vr2.checks)
      if (!c.pass) {
        fill_verify_fail(&o, c);
        break;
      }
    return o;
  }
  Json p = Json::obj();
  p.o["run_id"] = Json::str(run_id);
  Json undo = Json::obj();
  undo.o["op"] = Json::str("status");
  undo.o["id"] = Json::str(run_id);
  undo.o["status"] = Json::str(status_name(it->second.status));
  Json redo = undo;
  redo.o["status"] = Json::str("verified");
  commit_journal(this, "CommitRun", undo, redo);
  it->second.status = RunStatus::verified;
  if (auto bit = probe.brep.find(run_id); bit != probe.brep.end()) doc.brep[run_id] = bit->second;
  if (auto tit = probe.tess.find(run_id); tit != probe.tess.end()) doc.tess[run_id] = tit->second;
  o.id = run_id;
  return o;
}

CmdOut Session::move_instance(const std::string& inst_id, Xform xf) {
  CmdOut o;
  auto it = doc.instances.find(inst_id);
  if (it == doc.instances.end()) {
    o.ok = false;
    o.code = "NO_INST";
    return o;
  }
  if (!xform_rigid(xf)) return reject_scale();
  Json p = Json::obj();
  p.o["id"] = Json::str(inst_id);
  pin_import_placement(&doc, it->second.body_id);
  Xform old = it->second.xform;
  it->second.xform = xf;
  commit_journal(this, "MoveInstance", op_move(inst_id, old), op_move(inst_id, xf));
  auto bit = doc.bodies.find(it->second.body_id);
  if (bit != doc.bodies.end()) {
    ++bit->second.tess_rev;
    TessMesh mesh = tessellate_body(doc, bit->second, it->second, tess_defl(pack));
    if (mesh.xyz.empty()) mesh = tess_body_fallback(bit->second, xf);
    mesh.entity_id = inst_id;
    doc.tess[inst_id] = mesh;
  }
  stale_all_runs(&doc);
  o.id = inst_id;
  return o;
}

CmdOut Session::delete_entity(const std::string& id) {
  CmdOut o;
  if (id.empty()) {
    o.ok = false;
    o.code = "NO_ID";
    return o;
  }
  if (doc.runs.count(id)) {
    auto sl = slice_ids(doc, {id});
    commit_journal(this, "Delete", op_restore(sl.to_json()), op_erase({id}), sl.brep);
    std::vector<std::string> kill;
    for (auto& kv : doc.segments)
      if (kv.second.run_id == id) kill.push_back(kv.first);
    for (auto& k : kill) doc.segments.erase(k);
    doc.tess.erase(id);
    doc.brep.erase(id);
    doc.runs.erase(id);
    o.id = id;
    return o;
  }
  if (doc.ports.count(id)) {
    for (auto& kv : doc.runs)
      if (kv.second.a_port == id || kv.second.b_port == id) {
        o.ok = false;
        o.code = "DANGLING";
        o.error = "port referenced by run";
        return o;
      }
    Json p = Json::obj();
    p.o["id"] = Json::str(id);
    auto sl = slice_ids(doc, {id});
    commit_journal(this, "Delete", op_restore(sl.to_json()), op_erase({id}), sl.brep);
    doc.ports.erase(id);
    o.id = id;
    return o;
  }
  if (doc.instances.count(id)) {
    for (auto& kv : doc.ports)
      if (kv.second.instance_id == id) {
        o.ok = false;
        o.code = "DANGLING";
        o.error = "instance has ports";
        return o;
      }
    const std::string body = doc.instances.at(id).body_id;
    for (auto& kv : doc.corridors)
      if (kv.second.solid_id == id || kv.second.solid_id == body) {
        o.ok = false;
        o.code = "DANGLING";
        o.error = "instance used by corridor";
        return o;
      }
    Json p = Json::obj();
    p.o["id"] = Json::str(id);
    bool used = false;
    for (auto& kv : doc.instances)
      if (kv.first != id && kv.second.body_id == body) used = true;
    std::vector<std::string> kill = {id};
    if (!used) kill.push_back(body);
    auto sl = slice_ids(doc, kill);
    commit_journal(this, "Delete", op_restore(sl.to_json()), op_erase(kill), sl.brep);
    doc.tess.erase(id);
    doc.instances.erase(id);
    if (!used) {
      doc.bodies.erase(body);
      doc.brep.erase(body);
    }
    stale_all_runs(&doc);
    o.id = id;
    return o;
  }
  o.ok = false;
  o.code = "NO_ENT";
  o.error = id;
  return o;
}

CmdOut Session::set_corridor(const std::string& solid, bool prefer, double scale) {
  CmdOut o;
  if (solid.empty() || (!doc.instances.count(solid) && !doc.bodies.count(solid))) {
    o.ok = false;
    o.code = "NO_SOLID";
    o.error = solid;
    return o;
  }
  Json p = Json::obj();
  p.o["solid"] = Json::str(solid);
  p.o["prefer"] = Json::boolean(prefer);
  for (auto& kv : doc.corridors) {
    if (kv.second.solid_id == solid) {
      Json undo = Json::obj();
      undo.o["op"] = Json::str("corridor");
      undo.o["id"] = Json::str(kv.first);
      undo.o["solid"] = Json::str(kv.second.solid_id);
      undo.o["prefer"] = Json::boolean(kv.second.prefer);
      undo.o["scale"] = Json::number(kv.second.cost_scale);
      kv.second.prefer = prefer;
      if (scale > 0) kv.second.cost_scale = scale;
      Json redo = undo;
      redo.o["prefer"] = Json::boolean(kv.second.prefer);
      redo.o["scale"] = Json::number(kv.second.cost_scale);
      commit_journal(this, "SetCorridor", undo, redo);
      stale_all_runs(&doc);
      o.id = kv.first;
      return o;
    }
  }
  Corridor c;
  c.id = make_ulid();
  c.solid_id = solid;
  c.prefer = prefer;
  c.cost_scale = scale > 0 ? scale : 0.4;
  doc.corridors[c.id] = c;
  Json undo = Json::obj();
  undo.o["op"] = Json::str("corridor");
  undo.o["id"] = Json::str(c.id);
  undo.o["drop"] = Json::boolean(true);
  Json redo = Json::obj();
  redo.o["op"] = Json::str("corridor");
  redo.o["id"] = Json::str(c.id);
  redo.o["solid"] = Json::str(solid);
  redo.o["prefer"] = Json::boolean(prefer);
  redo.o["scale"] = Json::number(c.cost_scale);
  commit_journal(this, "SetCorridor", undo, redo);
  stale_all_runs(&doc);
  o.id = c.id;
  return o;
}

CmdOut Session::measure_dist(const std::string& a, const std::string& b) {
  CmdOut o;
  if (a.empty() || b.empty()) {
    o.ok = false;
    o.code = "NO_ID";
    return o;
  }
  auto pd = pair_dist(doc, a, b);
  if (!pd.ok) {
    o.ok = false;
    o.code = "NO_ENT";
    o.error = a + " " + b;
    return o;
  }
  o.extra.o["meas"] = Json::number(pd.mm);
  o.extra.o["inner"] = Json::boolean(pd.inner);
  o.extra.o["how"] = Json::str(pd.how);
  o.extra.o["a"] = Json::str(a);
  o.extra.o["b"] = Json::str(b);
  return o;
}

CmdOut Session::clash_query(const std::vector<std::string>& set_a, const std::vector<std::string>& set_b,
                            double clearance) {
  CmdOut o;
  if (set_a.empty()) {
    o.ok = false;
    o.code = "NO_SET";
    return o;
  }
  std::vector<std::string> b = set_b;
  if (b.empty()) {
    for (auto& kv : doc.instances)
      if (std::find(set_a.begin(), set_a.end(), kv.first) == set_a.end()) b.push_back(kv.first);
    for (auto& kv : doc.runs)
      if (std::find(set_a.begin(), set_a.end(), kv.first) == set_a.end()) b.push_back(kv.first);
  }
  Json hits = Json::arr();
  int n_clash = 0;
  for (auto& ia : set_a) {
    for (auto& ib : b) {
      if (ia == ib) continue;
      auto pd = pair_dist(doc, ia, ib);
      if (!pd.ok) continue;
      bool clash = pd.inner || pd.mm < clearance || (clearance <= 0 && pd.mm <= 0);
      if (!clash) continue;
      ++n_clash;
      Json h = Json::obj();
      h.o["a"] = Json::str(ia);
      h.o["b"] = Json::str(ib);
      h.o["meas"] = Json::number(pd.mm);
      h.o["inner"] = Json::boolean(pd.inner);
      hits.a.push_back(std::move(h));
    }
  }
  o.extra.o["hits"] = std::move(hits);
  o.extra.o["n_clash"] = Json::number(n_clash);
  o.extra.o["clearance"] = Json::number(clearance);
  return o;
}

CmdOut Session::undo() {
  CmdOut o;
  if (undo_stack.empty()) {
    o.ok = false;
    o.code = "EMPTY";
    return o;
  }
  auto e = undo_stack.back();
  undo_stack.pop_back();
  std::string err;
  Json op = parse_json(e.inverse, &err);
  if (!err.empty()) {
    o.ok = false;
    o.error = err;
    undo_stack.push_back(std::move(e));
    return o;
  }
  apply_op(this, op, e.brep);
  rebuild_display_tess(&doc, pack);
  redo_stack.push_back(std::move(e));
  o.id = std::to_string(redo_stack.back().seq);
  return o;
}

CmdOut Session::redo() {
  CmdOut o;
  if (redo_stack.empty()) {
    o.ok = false;
    o.code = "EMPTY";
    return o;
  }
  auto e = redo_stack.back();
  redo_stack.pop_back();
  std::string err;
  Json op = parse_json(e.payload, &err);
  if (!err.empty()) {
    o.ok = false;
    o.error = err;
    redo_stack.push_back(std::move(e));
    return o;
  }
  apply_op(this, op, e.brep);
  rebuild_display_tess(&doc, pack);
  undo_stack.push_back(std::move(e));
  o.id = std::to_string(undo_stack.back().seq);
  return o;
}

CmdOut Session::apply(const std::string& cmd, const Json& payload) {
  if (cmd == "Ping") {
    CmdOut o;
    o.id = "pong";
    return o;
  }
  if (cmd == "DumpDoc") {
    CmdOut o;
    o.extra.o["doc"] = doc.to_json();
    o.extra.o["pack_id"] = Json::str(pack.id);
    o.extra.o["hash"] = Json::str(last_path_hash);
    o.extra.o["tess_n"] = Json::number(static_cast<double>(doc.tess.size()));
    Json ja = Json::arr();
    for (auto& rec : jobs) {
      Json e = Json::obj();
      e.o["id"] = Json::str(rec.id);
      e.o["kind"] = Json::str(rec.kind);
      e.o["status"] = Json::str(rec.status);
      e.o["log"] = Json::str(rec.log);
      ja.a.push_back(std::move(e));
    }
    o.extra.o["jobs"] = std::move(ja);
    o.id = std::to_string(doc.journal_seq);
    return o;
  }
  if (cmd == "NewDocument") return new_document();
  if (cmd == "Undo") return undo();
  if (cmd == "Redo") return redo();
  if (cmd == "Cancel") {
    request_solver_cancel();
    CmdOut o;
    o.code = "CANCEL";
    return o;
  }
  if (cmd == "AddBox") {
    Vec3 sz{payload.at("x").as_num(10), payload.at("y").as_num(10), payload.at("z").as_num(10)};
    if (payload.at("size").kind == Json::ARR && payload.at("size").a.size() >= 3)
      sz = {payload.at("size").a[0].as_num(), payload.at("size").a[1].as_num(),
            payload.at("size").a[2].as_num()};
    Xform xf;
    xf.t = {payload.at("tx").as_num(), payload.at("ty").as_num(), payload.at("tz").as_num()};
    return add_box(sz, xf, payload.at("name").as_str());
  }
  if (cmd == "AddCyl") {
    Xform xf;
    xf.t = {payload.at("tx").as_num(), payload.at("ty").as_num(), payload.at("tz").as_num()};
    return add_cyl(payload.at("r").as_num(), payload.at("h").as_num(), xf,
                   payload.at("name").as_str());
  }
  if (cmd == "SetCorridor") {
    bool prefer = true;
    if (payload.at("prefer").kind == Json::BOOL)
      prefer = payload.at("prefer").as_bool(true);
    else {
      auto s = payload.at("prefer").as_str(payload.at("mode").as_str("prefer"));
      prefer = (s != "forbid" && s != "false");
    }
    return set_corridor(payload.at("solid").as_str(), prefer, payload.at("scale").as_num(0.4));
  }
  if (cmd == "MeasureDist")
    return measure_dist(payload.at("a").as_str(), payload.at("b").as_str());
  if (cmd == "ClashQuery") {
    auto A = json_ids(payload.at("a"));
    if (A.empty()) A = json_ids(payload.at("setA"));
    auto B = json_ids(payload.at("b"));
    if (B.empty()) B = json_ids(payload.at("setB"));
    return clash_query(A, B, payload.at("clearance").as_num(0));
  }
  if (cmd == "PlaceInstance") {
    Xform xf;
    xf.t = {payload.at("tx").as_num(), payload.at("ty").as_num(), payload.at("tz").as_num()};
    if (payload.at("r").kind == Json::ARR) {
      for (size_t i = 0; i < 9 && i < payload.at("r").a.size(); ++i)
        xf.r[i] = payload.at("r").a[i].as_num(xf.r[i]);
    }
    Vec3 sz{payload.at("sx").as_num(80), payload.at("sy").as_num(80), payload.at("sz").as_num(80)};
    if (payload.at("size").kind == Json::ARR && payload.at("size").a.size() >= 3)
      sz = {payload.at("size").a[0].as_num(), payload.at("size").a[1].as_num(),
            payload.at("size").a[2].as_num()};
    return place_instance(payload.at("body_id").as_str(), xf, sz, payload.at("name").as_str());
  }
  if (cmd == "DefinePort") {
    Port p;
    p.p_local = {payload.at("x").as_num(), payload.at("y").as_num(), payload.at("z").as_num()};
    p.axis_local = {payload.at("ax").as_num(1), payload.at("ay").as_num(), payload.at("az").as_num()};
    parse_system(payload.at("sys").as_str("lv_signal"), &p.sys);
    p.spec_id = payload.at("spec_id").as_str();
    p.instance_id = payload.at("instance_id").as_str();
    p.name = payload.at("name").as_str();
    return define_port(p);
  }
  if (cmd == "RecommendRun")
    return recommend_run(payload.at("a_port").as_str(), payload.at("b_port").as_str(),
                         payload.at("spec_id").as_str(),
                         static_cast<uint64_t>(payload.at("seed").as_num(0)),
                         payload.at("group").as_str());
  if (cmd == "RecommendPick")
    return recommend_pick(static_cast<int>(payload.at("index").as_num(0)));
  if (cmd == "Reverify") return reverify(payload.at("run_id").as_str());
  if (cmd == "ScoreRun") return score_run(payload.at("run_id").as_str());
  if (cmd == "ListRuns") return list_runs();
  if (cmd == "VerifyReport") return verify_report(payload.at("run_id").as_str());
  if (cmd == "RecommendQueue") {
    Json jobs = payload.at("jobs").kind == Json::ARR ? payload.at("jobs") : payload;
    return recommend_queue(jobs);
  }
  if (cmd == "SnapQuery")
    return snap_query(
        {payload.at("x").as_num(), payload.at("y").as_num(), payload.at("z").as_num()},
        payload.at("on_face").as_bool(false));
  if (cmd == "CommitRun") return commit_run(payload.at("run_id").as_str());
  if (cmd == "SketchRun") {
    std::vector<Vec3> pts;
    if (payload.at("pts").kind == Json::ARR) {
      for (auto& e : payload.at("pts").a) {
        if (e.kind == Json::ARR && e.a.size() >= 3)
          pts.push_back({e.a[0].as_num(), e.a[1].as_num(), e.a[2].as_num()});
      }
    }
    return sketch_run(payload.at("a_port").as_str(), payload.at("b_port").as_str(),
                      payload.at("spec_id").as_str(), pts, payload.at("group").as_str(),
                      payload.at("fillet").as_bool(false));
  }
  if (cmd == "MoveInstance") {
    Xform xf;
    xf.t = {payload.at("tx").as_num(), payload.at("ty").as_num(), payload.at("tz").as_num()};
    if (payload.at("r").kind == Json::ARR) {
      for (size_t i = 0; i < 9 && i < payload.at("r").a.size(); ++i)
        xf.r[i] = payload.at("r").a[i].as_num(xf.r[i]);
    }
    return move_instance(payload.at("id").as_str(), xf);
  }
  if (cmd == "Delete") return delete_entity(payload.at("id").as_str());
  if (cmd == "WriteG10Step") {
    CmdOut o;
    std::string err;
    const auto kind = payload.at("kind").as_str();
    o.ok = kind.empty() ? write_compound_step(payload.at("path").as_str(), &err)
                        : write_demo_scene_step(payload.at("path").as_str(), kind, &err, 0,
                                                payload.at("ui").as_bool(true));
    if (!o.ok) {
      o.code = "WRITE";
      o.error = err;
    }
    return o;
  }
  if (cmd == "ImportStep") {
    auto ir = import_step(&doc, payload.at("path").as_str(), pack);
    persist_doc_breps(&doc);
    if (!ir.instance_ids.empty()) stale_all_runs(&doc);
    CmdOut o;
    o.ok = ir.ok;
    o.code = ir.ok ? "" : (ir.fails.empty() ? "IMPORT" : ir.fails[0].code);
    if (!ir.fails.empty()) o.error = ir.fails[0].message;
    if (!ir.instance_ids.empty()) o.id = ir.instance_ids.front();
    o.extra.o["n_body"] = Json::number(static_cast<double>(ir.body_ids.size()));
    o.extra.o["n_face"] = Json::number(static_cast<double>(ir.n_face));
    o.extra.o["fails"] = fails_json(ir.fails);
    o.extra.o["n_fail"] = Json::number(static_cast<double>(ir.fails.size()));
    if (ir.ok) {
      std::vector<std::string> ids = ir.body_ids;
      ids.insert(ids.end(), ir.instance_ids.begin(), ir.instance_ids.end());
      journal_created(this, "ImportStep", ids);
    }
    std::string asp = payload.at("autosave").as_str();
    if (asp.empty())
      asp = (std::filesystem::temp_directory_path() / "obrussa_import_autosave.obrussa").string();
    std::string serr;
    if (ir.ok && !save_obrussa(*this, asp, &serr)) {
      o.ok = false;
      o.code = "AUTOSAVE";
      o.error = serr;
      return o;
    }
    o.extra.o["autosave"] = Json::str(asp);
    return o;
  }
  if (cmd == "LoadPack") {
    CmdOut o;
    std::string err;
    const std::string old_id = pack.id;
    const std::string old_hash = pack.hash;
    const std::string old_path = pack_file;
    if (!load_pack_file(payload.at("path").as_str(), &err) || !err.empty()) {
      o.ok = false;
      o.code = "PACK";
      o.error = err.empty() ? "load_pack_file" : err;
      return o;
    }
    doc.rule_pack_id = pack.id;
    doc.rule_pack_hash = pack.hash;
    stale_all_runs(&doc);
    commit_journal(this, "LoadPack", op_pack(old_id, old_hash, old_path),
                   op_pack(pack.id, pack.hash, pack_file));
    o.extra.o["pack_id"] = Json::str(pack.id);
    o.extra.o["lv_power_lv_signal"] =
        Json::number(pack.clearance(SystemKind::lv_power, SystemKind::lv_signal));
    return o;
  }
  if (cmd == "AddSpec") {
    Spec s;
    s.od_mm = payload.at("od_mm").as_num(6);
    s.id_mm = payload.at("id_mm").as_num(0);
    s.r_min_mm = payload.at("r_min_mm").as_num(18);
    s.slope_min = payload.at("slope_min").as_num(0);
    parse_system(payload.at("sys").as_str("lv_signal"), &s.sys);
    s.solver = payload.at("solver").as_str() == "pipe" ? SolverKind::pipe : SolverKind::cable;
    return add_spec(s);
  }
  if (cmd == "SetRunGroup")
    return set_run_group(payload.at("run_id").as_str(), payload.at("group").as_str());
  if (cmd == "SaveObrussa") {
    CmdOut o;
    std::string err;
    o.ok = save_obrussa(*this, payload.at("path").as_str(), &err);
    if (!o.ok) {
      o.code = "SAVE";
      o.error = err;
    }
    return o;
  }
  if (cmd == "LoadObrussa") {
    CmdOut o;
    std::string err;
    o.ok = load_obrussa(this, payload.at("path").as_str(), &err);
    if (!o.ok) {
      o.code = (err == "UNITS") ? "UNITS" : "LOAD";
      o.error = err;
    } else {
      if (!doc.rule_pack_id.empty()) {
        std::string perr;
        load_pack_file(pack_path_of(doc.rule_pack_id), &perr);
      }
      if (!pack.hash.empty() && !doc.rule_pack_hash.empty() && pack.hash != doc.rule_pack_hash)
        stale_all_runs(&doc);
      ensure_display_tess(&doc, pack);
      o.extra.o["n_face"] = Json::number(static_cast<double>(count_doc_faces(doc)));
      o.extra.o["n_inst"] = Json::number(static_cast<double>(doc.instances.size()));
      o.extra.o["tess_n"] = Json::number(static_cast<double>(doc.tess.size()));
      o.extra.o["pack_id"] = Json::str(pack.id.empty() ? doc.rule_pack_id : pack.id);
    }
    return o;
  }
  if (cmd == "GenScene")
    return gen_scene(payload.at("kind").as_str(), static_cast<uint64_t>(payload.at("seed").as_num(0)),
                     payload.at("out_path").as_str(), static_cast<int>(payload.at("gen_ver").as_num(2)),
                     payload.at("overwrite").as_bool(false));
  if (cmd == "BuildScene") return build_scene(payload.at("scene").as_str(), payload.at("out").as_str());
  if (cmd == "BaselineRun")
    return baseline_run(payload.at("a_port").as_str(), payload.at("b_port").as_str(),
                        payload.at("spec_id").as_str());
  if (cmd == "BenchCorpus")
    return bench_corpus(payload.at("dir").as_str(), payload.at("split").as_str(),
                        payload.at("ranker").as_bool(false), payload.at("tn_fallback").as_bool(false),
                        static_cast<int>(payload.at("lanes").as_num(0)));
  if (cmd == "SetRanker") {
    CmdOut o;
    if (payload.at("on").kind == Json::BOOL) ranker_on = payload.at("on").as_bool(false);
    o.extra.o["on"] = Json::boolean(ranker_on);
    o.extra.o["id"] = Json::str(ranker_id());
    o.extra.o["tau"] = Json::number(ranker_tau());
    return o;
  }
  if (cmd == "SetPipeNetFallback") {
    CmdOut o;
    if (payload.at("on").kind == Json::BOOL) pn_fallback = payload.at("on").as_bool(false);
    o.extra.o["on"] = Json::boolean(pn_fallback);
    return o;
  }
  if (cmd == "RlEnum") return rl_enum(payload);
  if (cmd == "GenTrayNet") return gen_tray_net(payload);
  if (cmd == "TrayNetEnum") return tray_net_enum(payload);
  if (cmd == "TrayNetEval") return tray_net_eval(payload);
  if (cmd == "TrayNetGraph") return tray_net_graph(payload);
  if (cmd == "CandidatePool") return candidate_pool(payload);
  if (cmd == "PairwiseCandidates") return pairwise_candidates(payload);
  if (cmd == "IngestCandidate") return ingest_candidate(payload);
  if (cmd == "PipeNetRoute") return pipe_net_route(payload);
  if (cmd == "AssignCheck") return assign_check(payload);
  if (cmd == "LoadDemoScene")
    return load_demo_scene(payload.at("kind").as_str(), payload.at("path").as_str());
  CmdOut o;
  o.ok = false;
  o.code = "UNKNOWN_CMD";
  o.error = cmd;
  return o;
}

}  // namespace obrussa
