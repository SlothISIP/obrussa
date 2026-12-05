#include "obrussa/document.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace obrussa {
namespace {

Json vec_json(Vec3 v) {
  return Json::arr({Json::number(v.x), Json::number(v.y), Json::number(v.z)});
}
Vec3 vec_from(const Json& j) {
  if (j.kind != Json::ARR || j.a.size() < 3) return {};
  return {j.a[0].as_num(), j.a[1].as_num(), j.a[2].as_num()};
}
Json xf_json(const Xform& x) {
  Json a = Json::arr();
  for (double v : x.r) a.a.push_back(Json::number(v));
  Json o = Json::obj();
  o.o["r"] = a;
  o.o["t"] = vec_json(x.t);
  return o;
}
Xform xf_from(const Json& j) {
  Xform x;
  const Json& r = j.at("r");
  if (r.kind == Json::ARR) {
    for (size_t i = 0; i < 9 && i < r.a.size(); ++i) x.r[i] = r.a[i].as_num(x.r[i]);
  }
  x.t = vec_from(j.at("t"));
  return x;
}

}  // namespace

Vec3 port_world_p(const Document& d, const Port& p) {
  if (p.instance_id.empty()) return p.p_local;
  auto it = d.instances.find(p.instance_id);
  if (it == d.instances.end()) return p.p_local;
  return it->second.xform.apply(p.p_local);
}

Vec3 port_world_axis(const Document& d, const Port& p) {
  Vec3 a = p.axis_local.normalized();
  if (p.instance_id.empty()) return a;
  auto it = d.instances.find(p.instance_id);
  if (it == d.instances.end()) return a;
  return it->second.xform.apply_vec(a).normalized();
}

Xform body_shape_xform(const SolidBody& b, const Xform& inst_xf) {
  if (b.origin != BodyOrigin::imported) return inst_xf;
  if (!b.has_brep_at) return Xform{};
  const Xform& p = b.brep_at;
  // R = R_x * R_p^T, t = t_x - R * t_p (rotations are rigid: MoveInstance and PlaceInstance refuse scale).
  Xform out;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      out.r[3 * i + j] = inst_xf.r[3 * i] * p.r[3 * j] + inst_xf.r[3 * i + 1] * p.r[3 * j + 1] +
                         inst_xf.r[3 * i + 2] * p.r[3 * j + 2];
  out.t = inst_xf.t - out.apply_vec(p.t);
  return out;
}

bool pin_import_placement(Document* d, const std::string& body_id) {
  if (!d) return false;
  auto bit = d->bodies.find(body_id);
  if (bit == d->bodies.end() || bit->second.origin != BodyOrigin::imported || bit->second.has_brep_at)
    return false;
  const Instance* only = nullptr;
  int n = 0;
  for (auto& kv : d->instances)
    if (kv.second.body_id == body_id) {
      only = &kv.second;
      ++n;
    }
  if (n != 1) return false;
  bit->second.has_brep_at = true;
  bit->second.brep_at = only->xform;
  return true;
}

Aabb instance_aabb(const Document& d, const Instance& inst) {
  Aabb b;
  auto bit = d.bodies.find(inst.body_id);
  Vec3 s = bit == d.bodies.end() ? Vec3{1.0, 1.0, 1.0} : bit->second.box_size;
  Vec3 h = s * 0.5;
  for (int i = 0; i < 8; ++i) {
    Vec3 c{(i & 1) ? h.x : -h.x, (i & 2) ? h.y : -h.y, (i & 4) ? h.z : -h.z};
    b.expand(inst.xform.apply(c));
  }
  return b;
}

bool is_prefer_corridor(const Document& d, const Instance& inst) {
  for (auto& c : d.corridors)
    if (c.second.prefer && (c.second.solid_id == inst.id || c.second.solid_id == inst.body_id))
      return true;
  return false;
}

std::vector<std::pair<std::string, std::string>> open_port_pairs(const Document& d) {
  std::unordered_set<std::string> used;
  for (auto& kv : d.runs) {
    used.insert(kv.second.a_port);
    used.insert(kv.second.b_port);
  }
  std::map<int, std::vector<std::string>> by_rank;
  for (auto& kv : d.ports)
    if (!used.count(kv.first)) by_rank[system_route_rank(kv.second.sys)].push_back(kv.first);
  std::vector<std::pair<std::string, std::string>> out;
  for (auto& g : by_rank) {
    std::sort(g.second.begin(), g.second.end());
    for (size_t i = 0; i + 1 < g.second.size(); i += 2) {
      std::string a = g.second[i], b = g.second[i + 1];
      const Port& pa = d.ports.at(a);
      if (pa.sys == SystemKind::water_waste &&
          port_world_p(d, pa).z < port_world_p(d, d.ports.at(b)).z)
        std::swap(a, b);
      out.emplace_back(std::move(a), std::move(b));
    }
  }
  return out;
}

std::vector<Segment> run_segments(const Document& d, const std::string& run_id) {
  std::vector<Segment> out;
  for (auto& kv : d.segments)
    if (kv.second.run_id == run_id) out.push_back(kv.second);
  std::sort(out.begin(), out.end(), [](const Segment& a, const Segment& b) { return a.i < b.i; });
  return out;
}

std::string segs_hash(const std::vector<Segment>& segs) {
  std::ostringstream o;
  o.setf(std::ios::fixed);
  o.precision(3);
  for (auto& s : segs) {
    o << seg_kind_name(s.kind) << ' ' << s.a.x << ',' << s.a.y << ',' << s.a.z << ' '
      << s.b.x << ',' << s.b.y << ',' << s.b.z << ' ' << s.radius << ' ' << s.elbow_deg << ';';
  }
  return fnv1a_hex(o.str());
}

std::string path_hash(const Document& d, const std::string& run_id) {
  return segs_hash(run_segments(d, run_id));
}

Json Document::to_json() const {
  Json o = Json::obj();
  o.o["schema_ver"] = Json::number(schema_ver);
  o.o["units"] = Json::str(units);
  o.o["rule_pack_id"] = Json::str(rule_pack_id);
  o.o["rule_pack_hash"] = Json::str(rule_pack_hash);
  o.o["created"] = Json::str(created);
  o.o["journal_seq"] = Json::number(static_cast<double>(journal_seq));
  auto dump_map = [](auto& m, auto fn) {
    Json a = Json::arr();
    for (auto& kv : m) a.a.push_back(fn(kv.second));
    return a;
  };
  o.o["bodies"] = dump_map(bodies, [](const SolidBody& b) {
    Json j = Json::obj();
    j.o["id"] = Json::str(b.id);
    j.o["occ_shape_id"] = Json::str(b.occ_shape_id);
    j.o["origin"] = Json::number(static_cast<int>(b.origin));
    j.o["tess_rev"] = Json::number(b.tess_rev);
    j.o["box_size"] = vec_json(b.box_size);
    j.o["cyl_r"] = Json::number(b.cyl_r);
    if (b.has_brep_at) j.o["brep_at"] = xf_json(b.brep_at);
    return j;
  });
  o.o["instances"] = dump_map(instances, [](const Instance& i) {
    Json j = Json::obj();
    j.o["id"] = Json::str(i.id);
    j.o["body_id"] = Json::str(i.body_id);
    j.o["xform"] = xf_json(i.xform);
    j.o["layer"] = Json::str(i.layer);
    j.o["frozen"] = Json::boolean(i.frozen);
    if (!i.name.empty()) j.o["name"] = Json::str(i.name);
    if (i.has_color)
      j.o["color"] = Json::arr(
          {Json::number(i.color[0]), Json::number(i.color[1]), Json::number(i.color[2])});
    return j;
  });
  o.o["ports"] = dump_map(ports, [](const Port& p) {
    Json j = Json::obj();
    j.o["id"] = Json::str(p.id);
    j.o["instance_id"] = Json::str(p.instance_id);
    j.o["p_local"] = vec_json(p.p_local);
    j.o["axis_local"] = vec_json(p.axis_local);
    j.o["sys"] = Json::str(system_name(p.sys));
    j.o["spec_id"] = Json::str(p.spec_id);
    j.o["mate"] = Json::str(p.mate);
    if (!p.name.empty()) j.o["name"] = Json::str(p.name);
    return j;
  });
  o.o["specs"] = dump_map(specs, [](const Spec& s) {
    Json j = Json::obj();
    j.o["id"] = Json::str(s.id);
    j.o["od_mm"] = Json::number(s.od_mm);
    j.o["id_mm"] = Json::number(s.id_mm);
    j.o["r_min_mm"] = Json::number(s.r_min_mm);
    j.o["slope_min"] = Json::number(s.slope_min);
    j.o["sys"] = Json::str(system_name(s.sys));
    j.o["solver"] = Json::str(solver_name(s.solver));
    return j;
  });
  o.o["runs"] = dump_map(runs, [](const Run& r) {
    Json j = Json::obj();
    j.o["id"] = Json::str(r.id);
    j.o["spec_id"] = Json::str(r.spec_id);
    j.o["sys"] = Json::str(system_name(r.sys));
    j.o["a_port"] = Json::str(r.a_port);
    j.o["b_port"] = Json::str(r.b_port);
    j.o["status"] = Json::str(status_name(r.status));
    j.o["rule_pack_id"] = Json::str(r.rule_pack_id);
    j.o["seed"] = Json::number(static_cast<double>(r.seed));
    j.o["solver"] = Json::str(solver_name(r.solver));
    j.o["redundancy_group"] = Json::str(r.redundancy_group);
    // Only when set, so a document without the ranker keeps its bytes (docs/orders/rl-ranker-order.md).
    if (!r.ranker_id.empty()) j.o["ranker_id"] = Json::str(r.ranker_id);
    return j;
  });
  o.o["segments"] = dump_map(segments, [](const Segment& s) {
    Json j = Json::obj();
    j.o["id"] = Json::str(s.id);
    j.o["run_id"] = Json::str(s.run_id);
    j.o["i"] = Json::number(s.i);
    j.o["kind"] = Json::str(seg_kind_name(s.kind));
    j.o["a"] = vec_json(s.a);
    j.o["b"] = vec_json(s.b);
    j.o["radius"] = Json::number(s.radius);
    j.o["elbow_deg"] = Json::number(s.elbow_deg);
    j.o["arc_center"] = vec_json(s.arc_center);
    return j;
  });
  o.o["corridors"] = dump_map(corridors, [](const Corridor& c) {
    Json j = Json::obj();
    j.o["id"] = Json::str(c.id);
    j.o["solid_id"] = Json::str(c.solid_id);
    j.o["prefer"] = Json::boolean(c.prefer);
    j.o["cost_scale"] = Json::number(c.cost_scale);
    return j;
  });
  return o;
}

Document Document::from_json(const Json& j, std::string* err) {
  Document d;
  d.schema_ver = static_cast<int>(j.at("schema_ver").as_num(0));
  if (d.schema_ver != kSchemaVer) {
    if (err) *err = "schema_ver mismatch";
    return {};
  }
  d.units = j.at("units").as_str("mm");
  d.rule_pack_id = j.at("rule_pack_id").as_str();
  d.rule_pack_hash = j.at("rule_pack_hash").as_str();
  d.created = j.at("created").as_str();
  d.journal_seq = static_cast<uint64_t>(j.at("journal_seq").as_num(0));
  auto each = [](const Json& a, auto fn) {
    if (a.kind != Json::ARR) return;
    for (auto& e : a.a) fn(e);
  };
  each(j.at("bodies"), [&](const Json& e) {
    SolidBody b;
    b.id = e.at("id").as_str();
    b.occ_shape_id = e.at("occ_shape_id").as_str();
    b.origin = static_cast<BodyOrigin>(static_cast<int>(e.at("origin").as_num(0)));
    b.tess_rev = static_cast<int>(e.at("tess_rev").as_num(0));
    b.box_size = vec_from(e.at("box_size"));
    b.cyl_r = e.at("cyl_r").as_num(0);
    if (e.at("brep_at").kind == Json::OBJ) {
      b.has_brep_at = true;
      b.brep_at = xf_from(e.at("brep_at"));
    }
    d.bodies[b.id] = b;
  });
  each(j.at("instances"), [&](const Json& e) {
    Instance i;
    i.id = e.at("id").as_str();
    i.body_id = e.at("body_id").as_str();
    i.xform = xf_from(e.at("xform"));
    i.layer = e.at("layer").as_str("0");
    i.frozen = e.at("frozen").as_bool(false);
    i.name = clean_name(e.at("name").as_str());
    const Json& col = e.at("color");
    if (col.kind == Json::ARR && col.a.size() >= 3) {
      i.has_color = true;
      for (int k = 0; k < 3; ++k)
        i.color[k] = static_cast<float>(std::clamp(col.a[k].as_num(0.7), 0.0, 1.0));
    }
    d.instances[i.id] = i;
  });
  each(j.at("ports"), [&](const Json& e) {
    Port p;
    p.id = e.at("id").as_str();
    p.instance_id = e.at("instance_id").as_str();
    p.p_local = vec_from(e.at("p_local"));
    p.axis_local = vec_from(e.at("axis_local"));
    parse_system(e.at("sys").as_str("other"), &p.sys);
    p.spec_id = e.at("spec_id").as_str();
    p.mate = e.at("mate").as_str();
    p.name = clean_name(e.at("name").as_str());
    d.ports[p.id] = p;
  });
  each(j.at("specs"), [&](const Json& e) {
    Spec s;
    s.id = e.at("id").as_str();
    s.od_mm = e.at("od_mm").as_num();
    s.id_mm = e.at("id_mm").as_num();
    s.r_min_mm = e.at("r_min_mm").as_num();
    s.slope_min = e.at("slope_min").as_num();
    parse_system(e.at("sys").as_str("other"), &s.sys);
    s.solver = e.at("solver").as_str() == "pipe" ? SolverKind::pipe : SolverKind::cable;
    d.specs[s.id] = s;
  });
  each(j.at("runs"), [&](const Json& e) {
    Run r;
    r.id = e.at("id").as_str();
    r.spec_id = e.at("spec_id").as_str();
    parse_system(e.at("sys").as_str("other"), &r.sys);
    r.a_port = e.at("a_port").as_str();
    r.b_port = e.at("b_port").as_str();
    parse_status(e.at("status").as_str("draft"), &r.status);
    r.rule_pack_id = e.at("rule_pack_id").as_str();
    r.seed = static_cast<uint64_t>(e.at("seed").as_num(0));
    r.solver = e.at("solver").as_str() == "pipe" ? SolverKind::pipe : SolverKind::cable;
    r.redundancy_group = e.at("redundancy_group").as_str();
    r.ranker_id = e.at("ranker_id").as_str();
    d.runs[r.id] = r;
  });
  each(j.at("segments"), [&](const Json& e) {
    Segment s;
    s.id = e.at("id").as_str();
    s.run_id = e.at("run_id").as_str();
    s.i = static_cast<int>(e.at("i").as_num(0));
    auto k = e.at("kind").as_str("line");
    s.kind = k == "arc" ? SegmentKind::arc : k == "elbow" ? SegmentKind::elbow : SegmentKind::line;
    s.a = vec_from(e.at("a"));
    s.b = vec_from(e.at("b"));
    s.radius = e.at("radius").as_num();
    s.elbow_deg = e.at("elbow_deg").as_num();
    s.arc_center = vec_from(e.at("arc_center"));
    d.segments[s.id] = s;
  });
  each(j.at("corridors"), [&](const Json& e) {
    Corridor c;
    c.id = e.at("id").as_str();
    c.solid_id = e.at("solid_id").as_str();
    c.prefer = e.at("prefer").as_bool(true);
    c.cost_scale = e.at("cost_scale").as_num(0.4);
    d.corridors[c.id] = c;
  });
  return d;
}

namespace {

constexpr uint32_t kTessMagic = 0x31534554u;  // 'TES1' LE

void put_u32(std::string* o, uint32_t v) {
  char b[4] = {char(v), char(v >> 8), char(v >> 16), char(v >> 24)};
  o->append(b, 4);
}

bool get_u32(std::string_view s, size_t* i, uint32_t* v) {
  if (*i + 4 > s.size()) return false;
  const auto* p = reinterpret_cast<const unsigned char*>(s.data() + *i);
  *v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  *i += 4;
  return true;
}

bool get_bytes(std::string_view s, size_t* i, size_t n, void* dst) {
  if (*i + n > s.size()) return false;
  std::memcpy(dst, s.data() + *i, n);
  *i += n;
  return true;
}

}  // namespace

void tess_map_to_bin(const std::unordered_map<std::string, TessMesh>& tess, std::string* out) {
  if (!out) return;
  out->clear();
  put_u32(out, kTessMagic);
  put_u32(out, static_cast<uint32_t>(tess.size()));
  for (auto& kv : tess) {
    const TessMesh& m = kv.second;
    const std::string& id = kv.first.empty() ? m.entity_id : kv.first;
    put_u32(out, static_cast<uint32_t>(id.size()));
    out->append(id);
    put_u32(out, static_cast<uint32_t>(m.xyz.size()));
    if (!m.xyz.empty())
      out->append(reinterpret_cast<const char*>(m.xyz.data()), m.xyz.size() * sizeof(float));
    put_u32(out, static_cast<uint32_t>(m.nrm.size()));
    if (!m.nrm.empty())
      out->append(reinterpret_cast<const char*>(m.nrm.data()), m.nrm.size() * sizeof(float));
    put_u32(out, static_cast<uint32_t>(m.idx.size()));
    if (!m.idx.empty())
      out->append(reinterpret_cast<const char*>(m.idx.data()), m.idx.size() * sizeof(uint32_t));
    out->append(reinterpret_cast<const char*>(m.color.data()), 3 * sizeof(float));
  }
}

bool tess_map_from_bin(Document* d, std::string_view bytes, std::string* err) {
  if (!d) {
    if (err) *err = "no doc";
    return false;
  }
  d->tess.clear();
  if (bytes.empty()) return true;
  size_t i = 0;
  uint32_t magic = 0, n = 0;
  if (!get_u32(bytes, &i, &magic) || magic != kTessMagic) {
    if (err) *err = "bad tess magic";
    return false;
  }
  if (!get_u32(bytes, &i, &n)) {
    if (err) *err = "bad tess count";
    return false;
  }
  for (uint32_t k = 0; k < n; ++k) {
    uint32_t idn = 0, nxyz = 0, nnrm = 0, nidx = 0;
    if (!get_u32(bytes, &i, &idn) || idn > (1u << 20) || i + idn > bytes.size()) {
      if (err) *err = "bad tess id";
      d->tess.clear();
      return false;
    }
    TessMesh m;
    m.entity_id.assign(bytes.data() + i, idn);
    i += idn;
    if (!get_u32(bytes, &i, &nxyz) || nxyz > (1u << 26)) {
      if (err) *err = "bad tess xyz";
      d->tess.clear();
      return false;
    }
    m.xyz.resize(nxyz);
    if (nxyz && !get_bytes(bytes, &i, nxyz * sizeof(float), m.xyz.data())) {
      if (err) *err = "short tess xyz";
      d->tess.clear();
      return false;
    }
    if (!get_u32(bytes, &i, &nnrm) || nnrm > (1u << 26)) {
      if (err) *err = "bad tess nrm";
      d->tess.clear();
      return false;
    }
    m.nrm.resize(nnrm);
    if (nnrm && !get_bytes(bytes, &i, nnrm * sizeof(float), m.nrm.data())) {
      if (err) *err = "short tess nrm";
      d->tess.clear();
      return false;
    }
    if (!get_u32(bytes, &i, &nidx) || nidx > (1u << 26)) {
      if (err) *err = "bad tess idx";
      d->tess.clear();
      return false;
    }
    m.idx.resize(nidx);
    if (nidx && !get_bytes(bytes, &i, nidx * sizeof(uint32_t), m.idx.data())) {
      if (err) *err = "short tess idx";
      d->tess.clear();
      return false;
    }
    if (!get_bytes(bytes, &i, 3 * sizeof(float), m.color.data())) {
      if (err) *err = "short tess color";
      d->tess.clear();
      return false;
    }
    std::string id = m.entity_id;
    if (id.empty()) continue;
    d->tess[id] = std::move(m);
  }
  return true;
}

}  // namespace obrussa
