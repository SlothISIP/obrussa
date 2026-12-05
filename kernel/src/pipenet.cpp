#include "obrussa/pipenet.h"
#include "obrussa/geom.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <queue>
#include <set>

namespace obrussa {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double at(Vec3 v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }
void put(Vec3* v, int k, double x) { (k == 0 ? v->x : k == 1 ? v->y : v->z) = x; }

// Directions as the solver numbers them: 0 +x, 1 -x, 2 +y, 3 -y, 4 +z, 5 -z.
int opposite(int h) { return h ^ 1; }

// The heading of a unit vector along a world axis, else -1.
int dir_of(Vec3 v, double tol = 1e-9) {
  for (int k = 0; k < 3; ++k) {
    if (std::abs(at(v, k)) < 1.0 - tol) continue;
    for (int m = 0; m < 3; ++m)
      if (m != k && std::abs(at(v, m)) > tol) return -1;
    return 2 * k + (at(v, k) < 0 ? 1 : 0);
  }
  return -1;
}

struct Nodes {
  std::vector<Vec3> p;
  std::map<std::array<long long, 3>, int> ix;
  int get(Vec3 v) {
    const std::array<long long, 3> k{std::llround(v.x * 1000.0), std::llround(v.y * 1000.0),
                                     std::llround(v.z * 1000.0)};
    auto it = ix.find(k);
    if (it != ix.end()) return it->second;
    ix[k] = static_cast<int>(p.size());
    p.push_back(v);
    return static_cast<int>(p.size()) - 1;
  }
};

// A straight stretch along one world axis. c holds the two coordinates across it; c[ax] is 0.
struct Chain {
  int ax = 0;
  Vec3 c{};
  double lo = 0, hi = 0;
  std::vector<int> nodes;
  struct Piece {
    std::string inst;
    double lo, hi;
  };
  std::vector<Piece> pieces;
  void add_node(int n) {
    if (std::find(nodes.begin(), nodes.end(), n) == nodes.end()) nodes.push_back(n);
  }
};

Vec3 chain_pt(const Chain& c, double s) {
  Vec3 v = c.c;
  put(&v, c.ax, s);
  return v;
}

// A straight or bent way from one node to another. pts run in the direction of travel.
struct Edge {
  int from = 0, to = 0;
  std::vector<Vec3> pts;
  int first = 0, last = 0;  // headings of the first and last leg
  double cost = 0;          // length plus the elbows inside
  int chain = -1;           // the chain a straight leg runs along
  bool up = false;          // some leg of it climbs (+z); a waste pipe never does
};

// P-1d: a margin so that a leg's fall is a clear step inside [need, tan(ortho)], and one so that a height sits clear
// of the faces of the tray that carries it. mm and slope.
constexpr double kGradeSlopeLo = 0.002;
constexpr double kGradeSlopeHi = 0.003;
constexpr double kGradeZMargin = 20.0;
constexpr double kBig = 1e15;

}  // namespace

bool pn_grade_z(const std::vector<PnGradeLeg>& legs, const std::vector<PnZBand>& band, const std::vector<double>& want,
                double slope_lo, double slope_hi, std::vector<double>* z, int* bad_vertex) {
  const size_t n = legs.size();
  if (band.size() != n + 1 || want.size() != n + 1) return false;
  auto dmin = [&](size_t i) { return legs[i].run > 0 ? slope_lo * legs[i].run : legs[i].min_len; };
  auto dmax = [&](size_t i) { return legs[i].run > 0 ? slope_hi * legs[i].run : kBig; };
  // F[i]: the heights vertex i can have, given the pinned start and every band and leg before it.
  std::vector<PnZBand> F(n + 1);
  F[0] = band[0];
  if (F[0].lo > F[0].hi) {
    if (bad_vertex) *bad_vertex = 0;
    return false;
  }
  for (size_t i = 0; i < n; ++i) {
    F[i + 1].lo = std::max(band[i + 1].lo, F[i].lo - dmax(i));
    F[i + 1].hi = std::min(band[i + 1].hi, F[i].hi - dmin(i));
    if (F[i + 1].lo > F[i + 1].hi + 1e-9) {
      if (bad_vertex) *bad_vertex = static_cast<int>(i + 1);
      return false;
    }
  }
  z->assign(n + 1, 0.0);
  (*z)[n] = band[n].lo == band[n].hi ? band[n].lo : clampd(want[n], F[n].lo, std::max(F[n].lo, F[n].hi));
  for (size_t i = n; i-- > 0;) {
    const double lo = std::max(F[i].lo, (*z)[i + 1] + dmin(i));
    const double hi = std::min(F[i].hi, (*z)[i + 1] + dmax(i));
    (*z)[i] = lo <= hi ? clampd(want[i], lo, hi) : 0.5 * (lo + hi);
  }
  return true;
}

PnResult pn_route(const Document& d, const RulePack& pack, const Port& a, const Port& b, const Spec& spec,
                  const std::vector<std::string>& only, bool grade_waste) {
  std::vector<PnResult> v = pn_routes(d, pack, a, b, spec, 1, only, nullptr, grade_waste);
  return v.empty() ? PnResult() : std::move(v.front());
}

std::vector<PnResult> pn_routes(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                                const Spec& spec, int k, const std::vector<std::string>& only, PnCache* cache,
                                bool grade_waste) {
  PnResult R;
  R.sr.solver = SolverKind::pipe;
  R.sr.origin = "pipenet";
  std::vector<PnResult> outv;
  auto fail = [&](const char* code, const std::string& detail) {
    R.sr.ok = false;
    R.sr.code = code;
    R.sr.detail = detail;
    R.sr.segs.clear();
    outv.assign(1, R);
    return outv;
  };
  if (spec.solver != SolverKind::pipe) return fail("PN_NOT_PIPE", "spec is not a pipe");
  const bool grade = grade_waste && spec.sys == SystemKind::water_waste;
  if (spec.sys == SystemKind::water_waste && !grade) return fail("PN_WASTE", "waste needs a graded fall; not in P-1a");

  const Vec3 pa = port_world_p(d, a), pb = port_world_p(d, b);
  const int ha = dir_of(port_world_axis(d, a).normalized());
  const int hb = dir_of(port_world_axis(d, b).normalized());
  if (ha < 0 || hb < 0) return fail("PN_PORT_AXIS", "a port axis is not along a world axis");
  // A graded pipe never climbs: a stub that leaves port A upward, or enters port B from below, cannot be fixed.
  if (grade && ha == 4) return fail("PN_WASTE_SLOPE", "the stub of port A climbs");
  if (grade && opposite(hb) == 4) return fail("PN_WASTE_SLOPE", "the stub of port B climbs into the port");

  const double rad = spec.od_mm * 0.5;
  const double eps = pack.eps_mm;
  const double r = spec.r_min_mm > 0 ? spec.r_min_mm : 0;
  const double min_leg = 2.25 * r;  // the sweep trims r from each end of a leg at most 0.45 of its length
  const double Ls = std::max(2.0 * spec.od_mm + r + eps, 2.25 * r);  // port stub: 2×OD straight past the trim
  const double span = pack.clip_span(SolverKind::pipe);
  const double conn_max = span + pack.clip_end_mm;
  const double elbow = pack.pipe_elbow_extra;
  // A graded leg is longer than its plan run by at most this factor; the unsupported stretches below allow for it.
  const double ortho_tan = std::tan(pack.pipe_ortho_deg * 3.14159265358979323846 / 180.0);
  const double tilt_f = grade ? std::sqrt(1.0 + ortho_tan * ortho_tan) : 1.0;
  const auto t0 = Clock::now();

  std::vector<Aabb> eq;
  for (auto& kv : d.instances) {
    if (is_prefer_corridor(d, kv.second)) continue;
    Aabb box = instance_aabb(d, kv.second);
    if (box.valid()) eq.push_back(box);
  }
  auto leg_free = [&](Vec3 p, Vec3 q) {
    for (const Aabb& box : eq)
      if (segment_aabb_dist(p, q, box) - rad < -eps) return false;
    return true;
  };

  // Racks: axis trays for this spec, split where the centreline itself meets equipment.
  using Rack = PnRack;
  std::vector<Rack> racks_own;
  const std::set<std::string> want(only.begin(), only.end());
  std::string ckey = spec.id + "|" + std::to_string(rad) + "|" + std::to_string(eps);
  for (const std::string& o : want) ckey += "|" + o;
  const std::vector<Rack>* racks_ptr = &racks_own;
  const bool cached = cache && cache->by_key.count(ckey);
  if (cached) {
    racks_ptr = &cache->by_key[ckey].racks;
    R.st.n_island = cache->by_key[ckey].n_island;
  }
  std::vector<Rack>& racks_fill = racks_own;
  const auto isl = cached ? std::vector<TrayIsland>() : tray_islands(d, pack, spec);
  const EquipIndex eq_ix = cached ? EquipIndex() : make_equip_index(d);
  if (!cached) R.st.n_island = static_cast<int>(isl.size());
  for (const TrayIsland& t : isl) {
    if (t.long_ax < 0) continue;
    if (!want.empty() && !want.count(t.inst)) continue;
    const int h = dir_of(t.u.normalized());
    if (h < 0) continue;
    const int ax = h / 2;
    const double s0 = std::min(at(t.c0, ax), at(t.c1, ax)), s1 = std::max(at(t.c0, ax), at(t.c1, ax));
    if (s1 - s0 < 1e-6) continue;
    Vec3 c = t.c0;
    put(&c, ax, 0);
    // How far a vertical line through the centreline goes inside the section before it leaves the tray.
    double hz = 1e15;
    if (std::abs(t.v.z) > 1e-9) hz = std::min(hz, t.hv / std::abs(t.v.z));
    if (std::abs(t.w.z) > 1e-9) hz = std::min(hz, t.hw / std::abs(t.w.z));
    std::vector<double> ts;
    for (double s = s0; s < s1 - 1e-9; s += 10.0) ts.push_back(s);
    ts.push_back(s1);
    auto blocked = [&](double s) {
      Vec3 p = c;
      put(&p, ax, s);
      return equip_hits_point(d, eq_ix, p, rad, eps);
    };
    size_t i = 0;
    while (i < ts.size()) {
      if (blocked(ts[i])) {
        ++i;
        continue;
      }
      size_t j = i;
      while (j + 1 < ts.size() && !blocked(ts[j + 1])) ++j;
      if (ts[j] - ts[i] >= 1e-6) racks_fill.push_back({t.inst, ax, ts[i], ts[j], c, hz});
      i = j + 1;
    }
  }
  if (cache && !cached) {
    PnCache::Entry& en = cache->by_key[ckey];
    en.racks = racks_own;
    en.n_island = R.st.n_island;
    racks_ptr = &en.racks;
  }
  const std::vector<Rack>& racks = *racks_ptr;
  R.st.n_rack = static_cast<int>(racks.size());
  if (racks.empty()) return fail("PN_NO_RACK", "no axis rack fits this spec");

  // Chains: stretches on one line, joined across gaps of at most one support span that hold no equipment.
  std::map<std::array<long long, 3>, std::vector<int>> lines;
  for (size_t i = 0; i < racks.size(); ++i) {
    const Rack& k = racks[i];
    lines[{k.ax, std::llround(at(k.c, (k.ax + 1) % 3) * 1000.0), std::llround(at(k.c, (k.ax + 2) % 3) * 1000.0)}]
        .push_back(static_cast<int>(i));
  }
  std::vector<Chain> chains;
  for (auto& kv : lines) {
    auto& ix = kv.second;
    std::sort(ix.begin(), ix.end(), [&](int x, int y) {
      return racks[static_cast<size_t>(x)].lo < racks[static_cast<size_t>(y)].lo;
    });
    for (int i : ix) {
      const Rack& k = racks[static_cast<size_t>(i)];
      if (!chains.empty() && chains.back().ax == k.ax && at(chains.back().c, (k.ax + 1) % 3) == at(k.c, (k.ax + 1) % 3) &&
          at(chains.back().c, (k.ax + 2) % 3) == at(k.c, (k.ax + 2) % 3)) {
        Chain& ch = chains.back();
        const double gap = k.lo - ch.hi;
        if (gap <= 1e-6 || (gap * tilt_f <= span && leg_free(chain_pt(ch, ch.hi), chain_pt(ch, k.lo)))) {
          ch.hi = std::max(ch.hi, k.hi);
          ch.pieces.push_back({k.inst, k.lo, k.hi});
          continue;
        }
      }
      Chain ch;
      ch.ax = k.ax;
      ch.c = k.c;
      ch.lo = k.lo;
      ch.hi = k.hi;
      ch.pieces.push_back({k.inst, k.lo, k.hi});
      chains.push_back(std::move(ch));
    }
  }
  R.st.n_chain = static_cast<int>(chains.size());

  Nodes nodes;
  std::vector<Edge> edges;
  auto add_edge = [&](Edge e) { edges.push_back(std::move(e)); };
  auto leg_edge = [&](int u, int v, int chain, int dir) {
    Edge e;
    e.from = u;
    e.to = v;
    e.pts = {nodes.p[static_cast<size_t>(u)], nodes.p[static_cast<size_t>(v)]};
    e.first = e.last = dir;
    e.cost = (e.pts[1] - e.pts[0]).length();
    e.chain = chain;
    e.up = dir == 4;
    add_edge(std::move(e));
  };

  // Crossings: a chain meets another along a third axis, directly or over a short hop.
  int n_hop = 0;
  for (size_t i = 0; i < chains.size(); ++i)
    for (size_t j = i + 1; j < chains.size(); ++j) {
      Chain &ci = chains[i], &cj = chains[j];
      if (ci.ax == cj.ax) continue;
      const int w = 3 - ci.ax - cj.ax;
      const double qi = at(cj.c, ci.ax), qj = at(ci.c, cj.ax);
      if (qi < ci.lo - 1e-6 || qi > ci.hi + 1e-6 || qj < cj.lo - 1e-6 || qj > cj.hi + 1e-6) continue;
      Vec3 Pi = ci.c, Pj = cj.c;
      put(&Pi, ci.ax, qi);
      put(&Pj, cj.ax, qj);
      const double hop = at(Pj, w) - at(Pi, w);
      if (std::abs(hop) <= 1e-6) {
        const int n = nodes.get(Pi);
        ci.add_node(n);
        cj.add_node(n);
        continue;
      }
      if (std::abs(hop) < min_leg - 1e-9 || std::abs(hop) * tilt_f > span || !leg_free(Pi, Pj)) continue;
      const int ni = nodes.get(Pi), nj = nodes.get(Pj);
      ci.add_node(ni);
      cj.add_node(nj);
      leg_edge(ni, nj, -1, 2 * w + (hop < 0 ? 1 : 0));
      leg_edge(nj, ni, -1, 2 * w + (hop < 0 ? 0 : 1));
      ++n_hop;
    }

  // Port ends: the stub, then connectors of at most three legs to each chain in reach.
  auto stub_end = [&](Vec3 p, int h) {
    Vec3 v = p;
    put(&v, h / 2, at(p, h / 2) + ((h & 1) ? -Ls : Ls));
    return v;
  };
  const Vec3 sA = stub_end(pa, ha), sB = stub_end(pb, hb);
  if (!leg_free(pa, sA)) return fail("PN_NO_ROUTE", "the stub of port A meets equipment");
  if (!leg_free(pb, sB)) return fail("PN_NO_ROUTE", "the stub of port B meets equipment");
  const int nsA = nodes.get(sA), nsB = nodes.get(sB);

  auto connectors = [&](Vec3 s, int ns, int h, bool side_a) {
    int n = 0;
    for (Chain& c : chains) {
      Vec3 q = c.c;
      put(&q, c.ax, clampd(at(s, c.ax), c.lo, c.hi));
      int axl[3], m = 0;
      for (int k = 0; k < 3; ++k)
        if (std::abs(at(q, k) - at(s, k)) > 1e-6) axl[m++] = k;
      if (m == 0) {
        c.add_node(ns);
        continue;
      }
      std::sort(axl, axl + m);
      do {
        std::vector<Vec3> pts{s};
        std::vector<int> dirs;
        Vec3 cur = s;
        double len = 0;
        bool ok = true;
        for (int t = 0; t < m && ok; ++t) {
          const int k = axl[t];
          const double dk = at(q, k) - at(s, k);
          const int dr = 2 * k + (dk < 0 ? 1 : 0);
          if (t == 0 && dr == opposite(h)) ok = false;
          const bool merged = t == 0 && dr == h;  // it lengthens the stub
          if (!merged && std::abs(dk) < min_leg - 1e-9) ok = false;
          Vec3 nx = cur;
          put(&nx, k, at(q, k));
          if (ok && !leg_free(cur, nx)) ok = false;
          pts.push_back(nx);
          dirs.push_back(dr);
          len += std::abs(dk);
          cur = nx;
        }
        if (!ok || (Ls + len) * tilt_f > conn_max + eps) continue;
        const int nq = nodes.get(q);
        c.add_node(nq);
        Edge e;
        e.cost = len + elbow * (m - 1);
        for (int dr : dirs)
          if (dr == (side_a ? 4 : 5)) e.up = true;
        if (side_a) {
          e.from = ns;
          e.to = nq;
          e.pts = pts;
          e.first = dirs.front();
          e.last = dirs.back();
        } else {
          e.from = nq;
          e.to = ns;
          e.pts.assign(pts.rbegin(), pts.rend());
          e.first = opposite(dirs.back());
          e.last = opposite(dirs.front());
        }
        add_edge(std::move(e));
        ++n;
      } while (std::next_permutation(axl, axl + m));
    }
    return n;
  };
  R.st.n_conn_a = connectors(sA, nsA, ha, true);
  R.st.n_conn_b = connectors(sB, nsB, hb, false);

  // Straight legs between any two nodes on a chain that are at least an elbow's room apart.
  for (size_t ci = 0; ci < chains.size(); ++ci) {
    Chain& c = chains[ci];
    std::sort(c.nodes.begin(), c.nodes.end(), [&](int x, int y) {
      return at(nodes.p[static_cast<size_t>(x)], c.ax) < at(nodes.p[static_cast<size_t>(y)], c.ax);
    });
    for (size_t x = 0; x < c.nodes.size(); ++x)
      for (size_t y = x + 1; y < c.nodes.size(); ++y) {
        const int u = c.nodes[x], v = c.nodes[y];
        const double L = at(nodes.p[static_cast<size_t>(v)], c.ax) - at(nodes.p[static_cast<size_t>(u)], c.ax);
        if (L < min_leg - 1e-9) continue;
        leg_edge(u, v, static_cast<int>(ci), 2 * c.ax);
        leg_edge(v, u, static_cast<int>(ci), 2 * c.ax + 1);
      }
  }
  R.st.n_node = static_cast<int>(nodes.p.size());
  int n_leg = 0;
  for (const Edge& e : edges)
    if (e.pts.size() == 2 && e.chain >= 0) ++n_leg;
  R.st.n_leg = n_leg / 2 + n_hop;
  R.st.build_ms = ms_since(t0);

  // Search: Dijkstra over (node, heading in). A turn costs pipe_elbow_extra and a U-turn is not allowed. banned
  // holds rack instance ids: a straight leg along one of them is skipped. The graph is the one built above.
  const int N = static_cast<int>(nodes.p.size());
  std::vector<std::vector<int>> adj(static_cast<size_t>(N));
  for (size_t i = 0; i < edges.size(); ++i) adj[static_cast<size_t>(edges[i].from)].push_back(static_cast<int>(i));
  // The racks each straight leg along a chain runs beside. A connector or hop leg is a part of its own, "#<index>".
  std::vector<std::vector<std::string>> edge_racks(edges.size());
  std::vector<std::string> edge_tag(edges.size());
  for (size_t i = 0; i < edges.size(); ++i) {
    const Edge& e = edges[i];
    if (e.chain < 0) {
      edge_tag[i] = "#" + std::to_string(i);
      continue;
    }
    const Chain& c = chains[static_cast<size_t>(e.chain)];
    const double lo = std::min(at(e.pts[0], c.ax), at(e.pts[1], c.ax)), hi = std::max(at(e.pts[0], c.ax), at(e.pts[1], c.ax));
    for (const auto& pc : c.pieces)
      if (pc.hi >= lo - 1e-6 && pc.lo <= hi + 1e-6) edge_racks[i].push_back(pc.inst);
  }
  const double INF = 1e300;
  // soft: the route exists on the graph and its parts are in units and sig, but no heights grade it (grade only).
  auto search = [&](const std::set<std::string>& banned, PnResult* res, std::vector<std::string>* units,
                    std::string* sig, std::string* code, std::string* detail, bool* soft) {
    *soft = false;
    const auto t1 = Clock::now();
    *res = PnResult();
    res->sr.solver = SolverKind::pipe;
    res->sr.origin = "pipenet";
    res->st = R.st;
    std::vector<double> dist(static_cast<size_t>(N) * 6, INF);
    std::vector<int> prev_state(static_cast<size_t>(N) * 6, -1), prev_edge(static_cast<size_t>(N) * 6, -1);
    using QE = std::pair<double, int>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
    const int s0 = nsA * 6 + ha;
    dist[static_cast<size_t>(s0)] = 0;
    pq.push({0.0, s0});
    int pops = 0;
    while (!pq.empty()) {
      const auto [dc, st] = pq.top();
      pq.pop();
      if (dc > dist[static_cast<size_t>(st)]) continue;
      ++pops;
      const int u = st / 6, din = st % 6;
      for (int ei : adj[static_cast<size_t>(u)]) {
        const Edge& e = edges[static_cast<size_t>(ei)];
        if (e.first == opposite(din)) continue;
        if (grade && e.up) continue;
        if (!banned.empty()) {
          bool hit = e.chain < 0 && banned.count(edge_tag[static_cast<size_t>(ei)]) > 0;
          for (const std::string& rk : edge_racks[static_cast<size_t>(ei)])
            if (banned.count(rk)) hit = true;
          if (hit) continue;
        }
        const double nd = dc + e.cost + (e.first != din ? elbow : 0.0);
        const int ns2 = e.to * 6 + e.last;
        if (nd < dist[static_cast<size_t>(ns2)] - 1e-9) {
          dist[static_cast<size_t>(ns2)] = nd;
          prev_state[static_cast<size_t>(ns2)] = st;
          prev_edge[static_cast<size_t>(ns2)] = ei;
          pq.push({nd, ns2});
        }
      }
    }
    res->st.n_pop = pops;
    res->st.search_ms = ms_since(t1);
    const int tB = opposite(hb);  // heading of the last stub, from sB into port B
    int best = -1;
    double best_c = INF;
    for (int dd = 0; dd < 6; ++dd) {
      if (dd == opposite(tB)) continue;
      const double c = dist[static_cast<size_t>(nsB * 6 + dd)];
      if (c >= INF) continue;
      const double tot = c + (dd != tB ? elbow : 0.0);
      if (tot < best_c - 1e-9) {
        best_c = tot;
        best = nsB * 6 + dd;
      }
    }
    if (best < 0) {
      *code = "PN_NO_ROUTE";
      *detail = "no chain of racks joins the two ports";
      return false;
    }

    res->cost = best_c;
    std::vector<int> path;
    for (int st = best; st != s0 && st >= 0; st = prev_state[static_cast<size_t>(st)]) path.push_back(prev_edge[static_cast<size_t>(st)]);
    std::reverse(path.begin(), path.end());

    std::vector<Vec3> raw{pa, sA};
    std::set<std::string> seen;
    for (int ei : path) {
      const Edge& e = edges[static_cast<size_t>(ei)];
      if ((e.pts.front() - raw.back()).length() > 1e-6) {
        *code = "PN_LEG";
        *detail = "an edge does not start where the last one ended";
        return false;
      }
      for (size_t q = 1; q < e.pts.size(); ++q) raw.push_back(e.pts[q]);
      for (const std::string& rk : edge_racks[static_cast<size_t>(ei)])
        if (seen.insert(rk).second) {
          res->racks.push_back(rk);
          units->push_back(rk);
        }
      if (e.chain < 0) units->push_back(edge_tag[static_cast<size_t>(ei)]);
    }
    if ((sB - raw.back()).length() > 1e-6) {
      *code = "PN_LEG";
      *detail = "the route does not reach the stub of port B";
      return false;
    }
    raw.push_back(pb);

    // Straight runs become one leg. Every joint left is a 90° turn.
    std::vector<Vec3> pts;
    for (const Vec3& p : raw) {
      if (!pts.empty() && (p - pts.back()).length() < 1e-9) continue;
      if (pts.size() >= 2) {
        const Vec3 u = (pts.back() - pts[pts.size() - 2]).normalized();
        const Vec3 v = (p - pts.back()).normalized();
        if (u.dot(v) > 1.0 - 1e-9) {
          pts.back() = p;
          continue;
        }
      }
      pts.push_back(p);
    }
    for (const Vec3& q : pts)
      *sig += std::to_string(std::llround(q.x * 1000.0)) + "," + std::to_string(std::llround(q.y * 1000.0)) + "," +
              std::to_string(std::llround(q.z * 1000.0)) + ";";
    if (grade) {
      // Heights. Every leg of pts runs along a world axis; a vertex keeps its plan position and takes a new z.
      const size_t nv = pts.size();
      std::vector<PnGradeLeg> legs(nv - 1);
      std::vector<PnZBand> band(nv);
      std::vector<double> want(nv);
      for (size_t i = 0; i < nv; ++i) want[i] = pts[i].z;
      band[0].lo = band[0].hi = pts[0].z;
      band[nv - 1].lo = band[nv - 1].hi = pts[nv - 1].z;
      for (size_t i = 0; i + 1 < nv; ++i) {
        const Vec3 p = pts[i], q = pts[i + 1];
        const int h = dir_of((q - p).normalized());
        if (h < 0) {
          *code = "PN_LEG";
          *detail = "a leg is not along a world axis";
          return false;
        }
        const int ax = h / 2;
        if (ax == 2) {
          if (h == 4) {  // the graph has no such leg; a route that climbs is not graded
            *soft = true;
            *code = "PN_WASTE_SLOPE";
            *detail = "a vertical leg climbs";
            return false;
          }
          legs[i].min_len = (i == 0 || i + 2 == nv) ? Ls : min_leg;
          continue;
        }
        legs[i].run = (q - p).length();
        // The tray under a leg holds its heights: every rack on the leg's line that it overlaps bounds both ends.
        const int a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
        const double s0 = std::min(at(p, ax), at(q, ax)), s1 = std::max(at(p, ax), at(q, ax));
        for (const Rack& rk : racks) {
          if (rk.ax != ax || std::abs(at(rk.c, a1) - at(p, a1)) > 1e-6 || std::abs(at(rk.c, a2) - at(p, a2)) > 1e-6) continue;
          if (std::min(s1, rk.hi) - std::max(s0, rk.lo) <= 1e-6) continue;
          const double lo = rk.c.z - rk.hz + kGradeZMargin, hi = rk.c.z + rk.hz - kGradeZMargin;
          for (size_t j : {i, i + 1}) {
            band[j].lo = std::max(band[j].lo, lo);
            band[j].hi = std::min(band[j].hi, hi);
          }
        }
      }
      const double need = spec.slope_min > 0 ? spec.slope_min : 0.02;
      std::vector<double> zs;
      int bad = -1;
      if (!pn_grade_z(legs, band, want, need + kGradeSlopeLo, ortho_tan - kGradeSlopeHi, &zs, &bad)) {
        *soft = true;
        *code = "PN_WASTE_SLOPE";
        *detail = "no heights give every leg its fall (vertex " + std::to_string(bad) + " of " + std::to_string(nv) + ")";
        return false;
      }
      for (size_t i = 0; i < nv; ++i) pts[i].z = zs[i];
      for (size_t i = 0; i + 1 < nv; ++i)
        if (!leg_free(pts[i], pts[i + 1])) {
          *soft = true;
          *code = "PN_WASTE_SLOPE";
          *detail = "a graded leg meets equipment";
          return false;
        }
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
      const double L = (pts[i + 1] - pts[i]).length();
      const bool end = i == 0 || i + 2 == pts.size();
      if (L < (end ? 2.0 * spec.od_mm : min_leg) - 1e-6) {
        *code = "PN_LEG";
        *detail = "a leg is shorter than its bend or stub needs";
        return false;
      }
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
      Segment sg;
      sg.kind = SegmentKind::line;
      sg.i = static_cast<int>(i);
      sg.a = pts[i];
      sg.b = pts[i + 1];
      if (i > 0) {
        const Vec3 u = (pts[i] - pts[i - 1]).normalized();
        const Vec3 v = (pts[i + 1] - pts[i]).normalized();
        const double deg = std::acos(clampd(u.dot(v), -1, 1)) * 180.0 / 3.14159265358979323846;
        if (deg > 10) {
          sg.kind = SegmentKind::elbow;
          sg.elbow_deg = std::abs(deg - 45) < std::abs(deg - 90) ? 45 : 90;
          sg.radius = r;
        }
      }
      res->sr.segs.push_back(sg);
    }
    res->sr.ok = !res->sr.segs.empty();
    return res->sr.ok;
  };

  PnResult first;
  std::vector<std::string> first_units;
  std::string first_sig, code, detail;
  bool first_soft = false;
  if (!search({}, &first, &first_units, &first_sig, &code, &detail, &first_soft) && !first_soft) {
    R.st = first.st;
    R.racks = first.racks;
    return fail(code.c_str(), detail);
  }
  const std::string soft_code = code, soft_detail = detail;
  int n_soft = first_soft ? 1 : 0;

  // More routes: best first over ban sets. A route's children ban one part it uses, each once.
  struct Cand {
    PnResult r;
    std::vector<std::string> units;
    std::string sig;
    std::set<std::string> ban;
  };
  auto key_of = [](const std::set<std::string>& b) {
    std::string s;
    for (const std::string& x : b) s += x + "\n";
    return s;
  };
  std::vector<Cand> cands;
  using Key = std::pair<std::pair<double, std::string>, size_t>;
  std::priority_queue<Key, std::vector<Key>, std::greater<Key>> heap;
  std::set<std::string> seen_ban{key_of({})};
  std::set<std::string> seen_sig;
  cands.push_back({first, first_units, first_sig, {}});
  heap.push({{first.cost, std::string()}, 0});
  constexpr int kMaxSearch = 64;
  int searches = 1;
  k = std::max(1, k);
  while (!heap.empty() && static_cast<int>(outv.size()) < k) {
    const size_t ci = heap.top().second;
    heap.pop();
    const PnResult route = cands[ci].r;
    const std::vector<std::string> units = cands[ci].units;
    const std::set<std::string> ban = cands[ci].ban;
    if (route.sr.ok && seen_sig.insert(cands[ci].sig).second) outv.push_back(route);
    for (const std::string& part : units) {
      if (searches >= kMaxSearch) break;
      std::set<std::string> b2 = ban;
      b2.insert(part);
      if (!seen_ban.insert(key_of(b2)).second) continue;
      ++searches;
      PnResult r2;
      std::vector<std::string> u2;
      std::string sig2, c2, d2;
      bool soft2 = false;
      if (!search(b2, &r2, &u2, &sig2, &c2, &d2, &soft2) && !soft2) continue;
      if (soft2) ++n_soft;
      cands.push_back({r2, u2, sig2, b2});
      heap.push({{r2.cost, key_of(b2)}, cands.size() - 1});
    }
  }
  if (outv.empty()) {  // only a graded search gets here: every route on the graph, up to the search limit, failed to grade
    R.st = first.st;
    R.racks = first.racks;
    R.st.n_search = searches;
    R.st.n_soft = n_soft;
    return fail(soft_code.c_str(), soft_detail);
  }
  for (PnResult& r : outv) {
    r.st.n_search = searches;
    r.st.n_soft = n_soft;
  }
  return outv;
}

PnResult pn_lane(const PnResult& r, double dz, const Spec& spec) {
  if (dz == 0 || !r.sr.ok) return r;
  PnResult out = r;
  auto fail = [&](const char* code, const char* detail) {
    out.sr.ok = false;
    out.sr.code = code;
    out.sr.detail = detail;
    out.sr.segs.clear();
    return out;
  };
  std::vector<Segment>& sg = out.sr.segs;
  const size_t n = sg.size();
  if (n < 2) return fail("PN_LEG", "a route of one leg has no vertex between its ports");
  auto vertical = [](const Segment& s) {
    const Vec3 d = s.b - s.a;
    const double L = d.length();
    return L > 1e-9 && std::abs(d.z) >= L * (1.0 - 1e-9);
  };
  if (!vertical(sg.front()) || !vertical(sg.back())) return fail("PN_LANE_AXIS", "an end leg is not vertical");
  const Vec3 up{0, 0, dz};
  for (size_t i = 0; i < n; ++i) {
    if (i > 0) sg[i].a = sg[i].a + up;
    if (i + 1 < n) sg[i].b = sg[i].b + up;
  }
  for (size_t i : {size_t{0}, n - 1}) {
    const Vec3 was = r.sr.segs[i].b - r.sr.segs[i].a, now = sg[i].b - sg[i].a;
    if (now.dot(was) <= 0 || now.length() < 2.0 * spec.od_mm - 1e-6)
      return fail("PN_LEG", "an end leg would turn round or come out shorter than 2 OD");
  }
  return out;
}

}  // namespace obrussa
