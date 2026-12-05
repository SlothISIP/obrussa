#include "obrussa/construct.h"
#include "obrussa/geom.h"
#include "obrussa/solver.h"
#include "obrussa/verifier.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace obrussa {
namespace {

struct Isle {
  Aabb box;
  int k = 0;
  Vec3 c;
  double lo = 0, hi = 0;
};

struct Entry {
  int isl = 0, k = 0, sgn = 1;
  double t = 0, Ls = 0, Ts = 0, Tv = 0, streak = 0;
  Vec3 s, v;
};

struct Dip {
  int m = 0;
  double side = 1, D = 0, b = 0, a0 = 0, a1 = 0;
  double x1 = 0, x2 = 0, x3 = 0, x4 = 0, gclip = 0;
};

struct Cand {
  std::vector<Vec3> pts;
  std::vector<Segment> segs;
  std::string kind;
  double L = 0;
};

struct OtherRun {
  double orad = 3, need = 0;
  std::vector<Segment> segs;
  std::vector<std::pair<Vec3, Vec3>> chords;
};

double comp(Vec3 v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }

void setc(Vec3* v, int k, double x) {
  if (k == 0) v->x = x;
  else if (k == 1) v->y = x;
  else v->z = x;
}

Vec3 axis_of(int k, double sgn) {
  Vec3 e;
  setc(&e, k, sgn);
  return e;
}

double ang_between(Vec3 a, Vec3 b) {
  const double la = a.length(), lb = b.length();
  if (!(la > 0) || !(lb > 0)) return 0;
  return std::acos(clampd(a.dot(b) / (la * lb), -1.0, 1.0));
}

double boxdist(Vec3 q, const Aabb& b) {
  const double dx = q.x < b.mn.x ? b.mn.x - q.x : (q.x > b.mx.x ? q.x - b.mx.x : 0);
  const double dy = q.y < b.mn.y ? b.mn.y - q.y : (q.y > b.mx.y ? q.y - b.mx.y : 0);
  const double dz = q.z < b.mn.z ? b.mn.z - q.z : (q.z > b.mx.z ? q.z - b.mx.z : 0);
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bool overlap_aabb(const Aabb& a, const Aabb& b) {
  return a.mn.x <= b.mx.x && a.mx.x >= b.mn.x && a.mn.y <= b.mx.y && a.mx.y >= b.mn.y &&
         a.mn.z <= b.mx.z && a.mx.z >= b.mn.z;
}

bool inside_box(Vec3 p, const Aabb& b) {
  return p.x >= b.mn.x && p.x <= b.mx.x && p.y >= b.mn.y && p.y <= b.mx.y && p.z >= b.mn.z &&
         p.z <= b.mx.z;
}

int longest_axis(const Aabb& b) {
  const double e0 = b.mx.x - b.mn.x, e1 = b.mx.y - b.mn.y, e2 = b.mx.z - b.mn.z;
  int k = 0;
  if (e1 > e0) k = 1;
  if (e2 > (k == 0 ? e0 : e1)) k = 2;
  return k;
}

void true_samples(const std::vector<Segment>& ss, double step,
                  std::vector<std::pair<Vec3, double>>* out) {
  out->clear();
  double s = 0;
  for (auto& seg : ss) {
    const double L = seg_true_length(seg);
    if (L < kEpsGeom) continue;
    const int n = std::max(1, static_cast<int>(std::ceil(L / step)));
    for (int i = 0; i < n; ++i) {
      const double t = i / static_cast<double>(n);
      out->push_back({seg_true_point(seg, t), s + t * L});
    }
    s += L;
  }
  if (!ss.empty()) out->push_back({ss.back().b, s});
}

struct Ctx {
  const Document* doc = nullptr;
  const RulePack* pack = nullptr;
  const Spec* spec = nullptr;
  double R = 0, od = 0, rad = 0, eps = 0, E = 0, ds = 0, lim = 0, budget = 0;
  Vec3 pA, axA, pB, axB;
  std::vector<Aabb> P, Q, empty_brep;
  std::vector<Isle> isles;
  std::vector<std::pair<Vec3, double>> samples;

  bool supported(Vec3 q) const {
    for (auto& b : P)
      if (q.x >= b.mn.x - 1e-9 && q.x <= b.mx.x + 1e-9 && q.y >= b.mn.y - 1e-9 &&
          q.y <= b.mx.y + 1e-9 && q.z >= b.mn.z - 1e-9 && q.z <= b.mx.z + 1e-9)
        return true;
    return false;
  }

  double gclip(const std::vector<Segment>& segs) {
    true_samples(segs, ds, &samples);
    const double path_L = path_true_length_mm(segs);
    double L_max = 0, streak0 = -1;
    for (auto& sm : samples) {
      const bool end_ok = sm.second <= E + eps || sm.second + E + eps >= path_L;
      const bool unsup = !end_ok && !supported(sm.first);
      if (unsup) {
        if (streak0 < 0) streak0 = sm.second;
      } else if (streak0 >= 0) {
        L_max = std::max(L_max, sm.second - streak0);
        streak0 = -1;
      }
    }
    if (streak0 >= 0) L_max = std::max(L_max, path_L - streak0);
    return L_max;
  }

  bool entry_streak(const std::vector<Segment>& segs, double* streak) {
    true_samples(segs, ds, &samples);
    double s_enter = -1;
    for (auto& sm : samples)
      if (supported(sm.first)) {
        s_enter = sm.second;
        break;
      }
    if (s_enter < 0) return false;
    double first_unsup = -1;
    for (auto& sm : samples)
      if (sm.second > E + eps) {
        first_unsup = sm.second;
        break;
      }
    *streak = first_unsup >= 0 ? std::max(0.0, s_enter - first_unsup) : 0.0;
    return true;
  }

  bool clear_of_q(const std::vector<Segment>& segs) {
    true_samples(segs, 2.0, &samples);
    if (samples.empty()) return true;
    Aabb bb;
    for (auto& sm : samples) bb.expand(sm.first);
    bb.mn = bb.mn - Vec3{50, 50, 50};
    bb.mx = bb.mx + Vec3{50, 50, 50};
    for (auto& box : Q) {
      if (!overlap_aabb(bb, box)) continue;
      for (auto& sm : samples)
        if (boxdist(sm.first, box) - rad < -eps) return false;
    }
    return true;
  }
};

// Tier 2 lanes: a grid across the island, kLaneInset in from its faces. The centre line alone finds
// no entry when the island's clear side runs beside equipment, or when an entry crosses the near
// face too late and only a lane by the far face enters within the budget.
constexpr int kLanes = 5;
constexpr double kLaneInset = 1.0;

std::vector<Vec3> lane_points(const Isle& isle) {
  const int m0 = isle.k == 0 ? 1 : 0, m1 = isle.k == 2 ? 1 : 2;
  auto at = [&](int m, int u) {
    const double lo = comp(isle.box.mn, m) + kLaneInset, hi = comp(isle.box.mx, m) - kLaneInset;
    if (!(hi > lo)) return comp(isle.c, m);
    return lo + (hi - lo) * u / (kLanes - 1);
  };
  std::vector<Vec3> out;
  for (int i = 0; i < kLanes; ++i) {
    for (int j = 0; j < kLanes; ++j) {
      Vec3 v = isle.c;
      setc(&v, m0, at(m0, i));
      setc(&v, m1, at(m1, j));
      out.push_back(v);
    }
  }
  return out;
}

bool refit_entry(Ctx& cx, Vec3 p, Vec3 ax, const Entry& e, std::vector<Segment>* segs) {
  const Isle& isle = cx.isles[static_cast<size_t>(e.isl)];
  const double room = e.sgn > 0 ? isle.hi - e.t : e.t - isle.lo;
  const Vec3 d = axis_of(e.k, e.sgn);
  const double ext = std::max(e.Tv + 1, std::min(room, e.Tv + 200));
  const Vec3 w = e.v + d * ext;
  return fit_pure_arc({p, e.s, e.v, w}, cx.R, segs);
}

std::vector<Entry> build_entries(Ctx& cx, Vec3 p, Vec3 ax, bool lanes) {
  std::vector<Entry> all;
  for (int ii = 0; ii < static_cast<int>(cx.isles.size()); ++ii) {
    const Isle& isle = cx.isles[static_cast<size_t>(ii)];
    if (bend_lower_bound(p, ax, cx.R, 2 * cx.od, {isle.box}).lb > cx.budget) continue;
    const std::vector<Vec3> vs = lanes ? lane_points(isle) : std::vector<Vec3>{isle.c};
    // Lanes keep t within budget + 2R of the port along the island (tier 1 walks all of it).
    const double tl = comp(p, isle.k) - cx.budget - 2 * cx.R;
    const double th = comp(p, isle.k) + cx.budget + 2 * cx.R;
    for (int sgn : {1, -1}) {
      std::vector<Entry> group;
      const Vec3 d = axis_of(isle.k, sgn);
      for (const Vec3& c : vs) {
        for (double t = isle.lo; t <= isle.hi + 1e-9; t += 10.0) {
          if (lanes && (t < tl || t > th)) continue;
          for (int j = 0; j < 40; ++j) {
            const double Ls = 2 * cx.od + 12.0 * j;
            const Vec3 s = p + ax * Ls;
            Vec3 v = c;
            setc(&v, isle.k, t);
            const Vec3 sv = v - s;
            if (sv.length2() < 1e-24) continue;
            const double ths = ang_between(ax, sv);
            const double thv = ang_between(sv, d);
            if ((ths >= 1e-9 && ths < 0.021) || (thv >= 1e-9 && thv < 0.021)) continue;
            const double Ts = ths >= 0.02 ? cx.R * std::tan(ths * 0.5) : 0.0;
            const double Tv = thv >= 0.02 ? cx.R * std::tan(thv * 0.5) : 0.0;
            if (Ls - Ts < 2 * cx.od - cx.eps) continue;
            if (Ts + Tv > 0.999 * sv.length()) continue;
            const double room = sgn > 0 ? isle.hi - t : t - isle.lo;
            if (room < Tv + 1) continue;
            const double ext = std::max(Tv + 1, std::min(room, Tv + 200));
            const Vec3 w = v + d * ext;
            std::vector<Segment> segs;
            if (!fit_pure_arc({p, s, v, w}, cx.R, &segs)) continue;
            double streak = 0;
            if (!cx.entry_streak(segs, &streak)) continue;
            if (streak > cx.lim + 60) continue;
            Entry e;
            e.isl = ii;
            e.k = isle.k;
            e.sgn = sgn;
            e.t = t;
            e.Ls = Ls;
            e.Ts = Ts;
            e.Tv = Tv;
            e.streak = streak;
            e.s = s;
            e.v = v;
            group.push_back(e);
          }
        }
      }
      std::stable_sort(group.begin(), group.end(),
                       [](const Entry& a, const Entry& b) { return a.streak < b.streak; });
      int kept = 0;
      for (auto& e : group) {
        std::vector<Segment> segs;
        if (!refit_entry(cx, p, ax, e, &segs)) continue;
        if (!cx.clear_of_q(segs)) continue;
        all.push_back(e);
        if (++kept == 12) break;
      }
    }
  }
  std::stable_sort(all.begin(), all.end(),
                   [](const Entry& a, const Entry& b) { return a.streak < b.streak; });
  return all;
}

bool rule_body(Ctx& cx, const std::vector<OtherRun>& others, const Cand& c, ConstructPath* out) {
  for (auto& seg : c.segs) {
    for (double t : {0.25, 0.5, 0.75}) {
      const Vec3 p = seg.a + (seg.b - seg.a) * t;
      for (auto& box : cx.Q)
        if (inside_box(p, box)) return false;
    }
  }
  for (auto& box : cx.empty_brep) {
    for (auto& seg : c.segs)
      if (segment_aabb_dist_exact(seg.a, seg.b, box) - cx.rad < -cx.eps) return false;
  }
  double clear = 1e300;
  if (!cx.Q.empty()) {
    for (auto& box : cx.Q)
      for (auto& seg : c.segs) clear = std::min(clear, seg_true_aabb_dist(seg, box) - cx.rad);
  }
  if (!(clear > cx.eps)) return false;
  for (auto& o : others) {
    for (auto& a : c.segs)
      for (auto& b : o.segs)
        if (capsule_surface_dist(a.a, a.b, cx.rad, b.a, b.b, o.orad) < o.need + 1.0) return false;
    std::vector<std::pair<Vec3, Vec3>> mine;
    for (auto& a : c.segs) {
      auto ch = seg_pieces(a);
      mine.insert(mine.end(), ch.begin(), ch.end());
    }
    for (auto& a : mine)
      for (auto& b : o.chords)
        if (capsule_surface_dist(a.first, a.second, cx.rad, b.first, b.second, o.orad) < o.need + 1.02)
          return false;
  }
  const double clip = clip_unsupported_mm(*cx.doc, *cx.pack, *cx.spec, c.segs);
  const double clip_true = clip_unsupported_true_mm(*cx.doc, *cx.pack, *cx.spec, c.segs);
  if (!(clip_true <= cx.lim)) return false;
  true_samples(c.segs, 2.0, &cx.samples);
  const double sep = kPi * cx.od;
  const double min_d2 = (cx.od + 2.0) * (cx.od + 2.0);
  const int n = static_cast<int>(cx.samples.size());
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (cx.samples[static_cast<size_t>(j)].second - cx.samples[static_cast<size_t>(i)].second < sep)
        continue;
      const Vec3 d = cx.samples[static_cast<size_t>(j)].first - cx.samples[static_cast<size_t>(i)].first;
      if (d.length2() < min_d2) return false;
    }
  }
  out->pts = c.pts;
  out->segs = c.segs;
  out->kind = c.kind;
  out->L = c.L;
  out->clip = clip;
  out->clip_true = clip_true;
  out->clear = clear;
  return true;
}

std::vector<ConstructPath> walk(Ctx& cx, const std::vector<OtherRun>& others, std::vector<Cand>& cands) {
  std::stable_sort(cands.begin(), cands.end(),
                   [](const Cand& a, const Cand& b) { return a.L < b.L; });
  std::vector<ConstructPath> out;
  const int n = std::min(256, static_cast<int>(cands.size()));
  for (int i = 0; i < n && static_cast<int>(out.size()) < 8; ++i) {
    ConstructPath path;
    if (!rule_body(cx, others, cands[static_cast<size_t>(i)], &path)) continue;
    out.push_back(std::move(path));
  }
  return out;
}

std::vector<Cand> build_same(Ctx& cx, const std::vector<Entry>& ea, const std::vector<Entry>& eb,
                             const char* kind) {
  std::vector<Cand> out;
  for (auto& a : ea) {
    for (auto& b : eb) {
      if (a.isl != b.isl || b.sgn != -a.sgn) continue;
      if ((b.t - a.t) * a.sgn < a.Tv + b.Tv) continue;
      std::vector<Vec3> pts{cx.pA, a.s, a.v, b.v, b.s, cx.pB};
      std::vector<Segment> segs;
      if (!fit_pure_arc(pts, cx.R, &segs)) continue;
      if (cx.gclip(segs) > cx.lim) continue;
      Cand c;
      c.pts = std::move(pts);
      c.segs = std::move(segs);
      c.kind = kind;
      c.L = path_true_length_mm(c.segs);
      out.push_back(std::move(c));
    }
  }
  return out;
}

Vec3 along(Vec3 c, int k, double x) {
  setc(&c, k, x);
  return c;
}

std::vector<Cand> build_hop(Ctx& cx, const std::vector<Entry>& eA, const std::vector<Entry>& eB) {
  std::vector<Cand> out;
  const double kB[] = {60, 90, 120, 160, 200, 250};
  const int nisl = static_cast<int>(cx.isles.size());
  for (int i = 0; i < nisl; ++i) {
    for (int j = 0; j < nisl; ++j) {
      if (i == j) continue;
      const Isle& ai = cx.isles[static_cast<size_t>(i)];
      const Isle& aj = cx.isles[static_cast<size_t>(j)];
      if (ai.k != aj.k) continue;
      const int k = ai.k;
      bool col = true;
      for (int m = 0; m < 3; ++m) {
        if (m == k) continue;
        if (std::abs(comp(ai.c, m) - comp(aj.c, m)) > 1.0) col = false;
      }
      if (!col) continue;
      const double mxi = comp(ai.box.mx, k), mni = comp(ai.box.mn, k);
      const double mxj = comp(aj.box.mx, k), mnj = comp(aj.box.mn, k);
      double g0, g1, sgn;
      if (mxi <= mnj) {
        g0 = mxi;
        g1 = mnj;
        sgn = 1;
      } else if (mxj <= mni) {
        g0 = mni;
        g1 = mxj;
        sgn = -1;
      } else {
        continue;
      }
      std::vector<Entry> EA, EB;
      for (auto& e : eA)
        if (e.isl == i && e.sgn == static_cast<int>(sgn) && e.streak <= cx.lim) EA.push_back(e);
      for (auto& e : eB)
        if (e.isl == j && e.sgn == static_cast<int>(-sgn) && e.streak <= cx.lim) EB.push_back(e);
      if (EA.empty() || EB.empty()) continue;
      std::vector<Dip> dips;
      for (int m = 0; m < 3; ++m) {
        if (m == k) continue;
        for (double side : {1.0, -1.0}) {
          for (double D = 20; D <= 160; D += 5) {
            for (double b : kB) {
              for (double a0 = 0; a0 <= 300; a0 += 25) {
                for (double a1 = 0; a1 <= 300; a1 += 25) {
                  const double x1 = g0 - sgn * a0;
                  const double x4 = g1 + sgn * a1;
                  const double x2 = x1 + sgn * b;
                  const double x3 = x4 - sgn * b;
                  if ((x3 - x2) * sgn < 1) continue;
                  auto Px = [&](double x) { return along(ai.c, k, x); };
                  auto Qx = [&](double x) {
                    Vec3 q = Px(x);
                    setc(&q, m, comp(q, m) + side * D);
                    return q;
                  };
                  std::vector<Vec3> pts{Px(x1 - sgn * 400), Px(x1), Qx(x2),
                                        Qx(x3),           Px(x4), Px(x4 + sgn * 400)};
                  std::vector<Segment> segs;
                  if (!fit_pure_arc(pts, cx.R, &segs)) continue;
                  const double gc = cx.gclip(segs);
                  if (gc > cx.lim) continue;
                  Dip dip;
                  dip.m = m;
                  dip.side = side;
                  dip.D = D;
                  dip.b = b;
                  dip.a0 = a0;
                  dip.a1 = a1;
                  dip.x1 = x1;
                  dip.x2 = x2;
                  dip.x3 = x3;
                  dip.x4 = x4;
                  dip.gclip = gc;
                  dips.push_back(dip);
                }
              }
            }
          }
        }
      }
      std::stable_sort(dips.begin(), dips.end(),
                       [](const Dip& a, const Dip& b) { return a.gclip < b.gclip; });
      std::vector<Dip> kept;
      for (auto& dip : dips) {
        auto Px = [&](double x) { return along(ai.c, k, x); };
        auto Qx = [&](double x) {
          Vec3 q = Px(x);
          setc(&q, dip.m, comp(q, dip.m) + dip.side * dip.D);
          return q;
        };
        std::vector<Vec3> pts{Px(dip.x1 - sgn * 400), Px(dip.x1), Qx(dip.x2),
                              Qx(dip.x3),             Px(dip.x4), Px(dip.x4 + sgn * 400)};
        std::vector<Segment> segs;
        if (!fit_pure_arc(pts, cx.R, &segs)) continue;
        if (!cx.clear_of_q(segs)) continue;
        kept.push_back(dip);
        if (kept.size() == 8) break;
      }
      for (auto& ea : EA) {
        for (auto& eb : EB) {
          for (auto& dip : kept) {
            if ((dip.x1 - ea.t) * sgn < ea.Tv + 1) continue;
            if ((eb.t - dip.x4) * sgn < eb.Tv + 1) continue;
            auto Px = [&](double x) { return along(ai.c, k, x); };
            auto Qx = [&](double x) {
              Vec3 q = Px(x);
              setc(&q, dip.m, comp(q, dip.m) + dip.side * dip.D);
              return q;
            };
            std::vector<Vec3> pts{cx.pA,    ea.s,      ea.v,      Px(dip.x1), Qx(dip.x2),
                                  Qx(dip.x3), Px(dip.x4), eb.v,      eb.s,      cx.pB};
            std::vector<Segment> segs;
            if (!fit_pure_arc(pts, cx.R, &segs)) continue;
            if (cx.gclip(segs) > cx.lim) continue;
            Cand c;
            c.pts = std::move(pts);
            c.segs = std::move(segs);
            c.kind = "hop";
            c.L = path_true_length_mm(c.segs);
            out.push_back(std::move(c));
          }
        }
      }
    }
  }
  return out;
}

}  // namespace

ConstructResult construct_entry(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                                const Spec& spec) {
  ConstructResult r;
  Ctx cx;
  cx.doc = &d;
  cx.pack = &pack;
  cx.spec = &spec;
  cx.R = spec.r_min_mm;
  cx.od = spec.od_mm;
  cx.rad = cx.od / 2;
  cx.eps = pack.eps_mm;
  const double S = pack.clip_span(spec.solver);
  cx.E = pack.clip_end_mm;
  cx.ds = clip_sample_step_mm(pack, spec);
  cx.lim = S + cx.eps;
  cx.budget = S + cx.E + 2 * cx.eps + cx.ds;
  cx.pA = port_world_p(d, a);
  cx.axA = port_world_axis(d, a).normalized();
  cx.pB = port_world_p(d, b);
  cx.axB = port_world_axis(d, b).normalized();

  std::vector<std::pair<std::string, const Instance*>> insts;
  insts.reserve(d.instances.size());
  for (auto& kv : d.instances) insts.push_back({kv.first, &kv.second});
  std::sort(insts.begin(), insts.end(),
            [](const auto& x, const auto& y) { return x.first < y.first; });
  for (auto& it : insts) {
    const Instance& inst = *it.second;
    const bool prefer = is_prefer_corridor(d, inst);
    auto bit = d.brep.find(inst.body_id);
    const bool brep = bit != d.brep.end() && !bit->second.empty();
    const Aabb box = instance_aabb(d, inst);
    if (!box.valid()) continue;
    if (prefer && brep) cx.P.push_back(box);
    else cx.Q.push_back(box);
    if (!prefer && !brep) cx.empty_brep.push_back(box);
  }

  auto boxes = clip_support_islands_uncached(d, pack, spec);
  std::stable_sort(boxes.begin(), boxes.end(), [](const Aabb& a, const Aabb& b) {
    if (a.mn.x != b.mn.x) return a.mn.x < b.mn.x;
    if (a.mn.y != b.mn.y) return a.mn.y < b.mn.y;
    if (a.mn.z != b.mn.z) return a.mn.z < b.mn.z;
    if (a.mx.x != b.mx.x) return a.mx.x < b.mx.x;
    if (a.mx.y != b.mx.y) return a.mx.y < b.mx.y;
    return a.mx.z < b.mx.z;
  });
  if (boxes.empty()) {
    r.why = "no_island";
    return r;
  }
  cx.isles.reserve(boxes.size());
  for (auto& box : boxes) {
    Isle isle;
    isle.box = box;
    isle.k = longest_axis(box);
    isle.c = {(box.mn.x + box.mx.x) * 0.5, (box.mn.y + box.mx.y) * 0.5,
              (box.mn.z + box.mx.z) * 0.5};
    isle.lo = comp(box.mn, isle.k);
    isle.hi = comp(box.mx, isle.k);
    cx.isles.push_back(isle);
  }
  if (solver_cancelled()) {
    r.why = "cancelled";
    return r;
  }
  auto eA = build_entries(cx, cx.pA, cx.axA, false);
  r.n_entry_a = static_cast<int>(eA.size());
  if (solver_cancelled()) {
    r.why = "cancelled";
    return r;
  }
  auto eB = build_entries(cx, cx.pB, cx.axB, false);
  r.n_entry_b = static_cast<int>(eB.size());
  if (solver_cancelled()) {
    r.why = "cancelled";
    return r;
  }

  std::vector<OtherRun> others;
  for (auto& kv : d.runs) {
    const Run& run = kv.second;
    if (run.status != RunStatus::verified && run.status != RunStatus::stale) continue;
    OtherRun o;
    auto sit = d.specs.find(run.spec_id);
    o.orad = sit == d.specs.end() ? 3.0 : sit->second.od_mm / 2.0;
    o.need = pack.clearance(spec.sys, run.sys);
    o.segs = run_segments(d, run.id);
    for (auto& seg : o.segs) {
      auto ch = seg_pieces(seg);
      o.chords.insert(o.chords.end(), ch.begin(), ch.end());
    }
    others.push_back(std::move(o));
  }

  if (eA.empty()) {
    r.why = "no_entry_a";
  } else if (eB.empty()) {
    r.why = "no_entry_b";
  } else {
    auto same = build_same(cx, eA, eB, "same");
    if (solver_cancelled()) {
      r.why = "cancelled";
      return r;
    }
    auto finals = walk(cx, others, same);
    if (!finals.empty()) {
      r.n_cand = static_cast<int>(same.size());
      r.finals = std::move(finals);
      return r;
    }
    if (solver_cancelled()) {
      r.why = "cancelled";
      return r;
    }
    auto hop = build_hop(cx, eA, eB);
    if (solver_cancelled()) {
      r.why = "cancelled";
      return r;
    }
    finals = walk(cx, others, hop);
    if (!finals.empty()) {
      r.n_cand = static_cast<int>(hop.size());
      r.finals = std::move(finals);
      return r;
    }
    r.n_cand = static_cast<int>(same.size() + hop.size());
    r.why = same.empty() && hop.empty() ? "no_path" : "no_final";
  }

  // Tier 2: the centre line gave no final. Same-island entries on lanes, paired as in tier 1.
  r.lane_ran = true;
  auto lA = build_entries(cx, cx.pA, cx.axA, true);
  r.n_lane_a = static_cast<int>(lA.size());
  if (solver_cancelled()) {
    r.lane_why = "cancelled";
    return r;
  }
  auto lB = build_entries(cx, cx.pB, cx.axB, true);
  r.n_lane_b = static_cast<int>(lB.size());
  if (solver_cancelled()) {
    r.lane_why = "cancelled";
    return r;
  }
  if (lA.empty() || lB.empty()) {
    r.lane_why = lA.empty() ? "no_entry_a" : "no_entry_b";
    return r;
  }
  auto lane = build_same(cx, lA, lB, "lane");
  r.n_lane_cand = static_cast<int>(lane.size());
  if (solver_cancelled()) {
    r.lane_why = "cancelled";
    return r;
  }
  auto finals = walk(cx, others, lane);
  if (!finals.empty()) {
    r.why.clear();
    r.finals = std::move(finals);
    return r;
  }
  r.lane_why = lane.empty() ? "no_path" : "no_final";
  return r;
}

}  // namespace obrussa
