#include "obrussa/verifier.h"
#include "obrussa/geom.h"
#include "obrussa/occ_bridge.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace obrussa {
namespace {

void add(VerifyResult* r, Check c) {
  if (!c.pass) r->ok = false;
  r->checks.push_back(std::move(c));
}

}  // namespace

namespace {

const Instance* corridor_solid(const Document& d, const Corridor& c) {
  auto it = d.instances.find(c.solid_id);
  if (it != d.instances.end()) return &it->second;
  for (auto& ik : d.instances)
    if (ik.second.body_id == c.solid_id) return &ik.second;
  return nullptr;
}

bool inst_has_brep(const Document& d, const Instance& inst) {
  auto it = d.brep.find(inst.body_id);
  return it != d.brep.end() && !it->second.empty();
}

double clip_sample_ds(const RulePack& pack, const Spec& spec) {
  double cmin = pack.min_positive_clearance();
  if (cmin <= 0) cmin = pack.cell_mm_max;
  double cell = cell_size_mm(cmin, spec.r_min_mm, spec.od_mm, pack.cell_mm_min, pack.cell_mm_max);
  double step = std::min(pack.cell_mm_max, cell * 0.5);
  return step > 0 ? step : pack.cell_mm_min;
}

std::vector<std::pair<Vec3, double>> sample_centerline(const std::vector<Segment>& ss, double ds) {
  std::vector<std::pair<Vec3, double>> out;
  double s = 0;
  for (auto& seg : ss) {
    Vec3 dir = seg.b - seg.a;
    double L = dir.length();
    if (L < kEpsGeom) continue;
    int n = std::max(1, static_cast<int>(std::ceil(L / ds)));
    for (int i = 0; i < n; ++i) {
      double t = i / static_cast<double>(n);
      out.push_back({seg.a + dir * t, s + t * L});
    }
    s += L;
  }
  if (!ss.empty()) out.push_back({ss.back().b, s});
  return out;
}

// The first prefer tray (with a BRep) whose solid holds p, or null.
const Instance* prefer_tray_at(const Document& d, Vec3 p) {
  for (auto& ck : d.corridors) {
    if (!ck.second.prefer) continue;
    const Instance* inst = corridor_solid(d, ck.second);
    if (!inst || !inst_has_brep(d, *inst)) continue;
    if (brep_contains_point(d, *inst, p)) return inst;
  }
  return nullptr;
}

bool sample_in_prefer_tray(const Document& d, Vec3 p) { return prefer_tray_at(d, p) != nullptr; }

}  // namespace

double clip_unsupported_mm(const Document& d, const RulePack& pack, const Spec& spec,
                           const std::vector<Segment>& segs, Vec3* worst_a, Vec3* worst_b,
                           double* worst_s0, double* worst_s1) {
  const double eps = pack.eps_mm;
  const double ds = clip_sample_ds(pack, spec);
  const auto samples = sample_centerline(segs, ds);
  const double path_L = path_length_mm(segs);
  double L_max = 0, streak0 = -1;
  Vec3 streak_a{}, best_a{}, best_b{};
  double best_s0 = 0, best_s1 = 0;
  for (auto& sm : samples) {
    bool end_ok =
        sm.second <= pack.clip_end_mm + eps || sm.second + pack.clip_end_mm + eps >= path_L;
    bool unsup = !end_ok && !sample_in_prefer_tray(d, sm.first);
    if (unsup) {
      if (streak0 < 0) {
        streak0 = sm.second;
        streak_a = sm.first;
      }
    } else if (streak0 >= 0) {
      if (sm.second - streak0 > L_max) {
        best_a = streak_a;
        best_b = sm.first;
        best_s0 = streak0;
        best_s1 = sm.second;
      }
      L_max = std::max(L_max, sm.second - streak0);
      streak0 = -1;
    }
  }
  if (streak0 >= 0) {
    if (path_L - streak0 > L_max) {
      best_a = streak_a;
      best_b = samples.empty() ? streak_a : samples.back().first;
      best_s0 = streak0;
      best_s1 = path_L;
    }
    L_max = std::max(L_max, path_L - streak0);
  }
  if (worst_a) *worst_a = best_a;
  if (worst_b) *worst_b = best_b;
  if (worst_s0) *worst_s0 = best_s0;
  if (worst_s1) *worst_s1 = best_s1;
  return L_max;
}

bool path_in_prefer_tray(const Document& d, const std::vector<Segment>& segs) {
  const double ds = 10;
  for (auto& sm : sample_centerline(segs, ds))
    if (sample_in_prefer_tray(d, sm.first)) return true;
  return false;
}

double tray_area(const SolidBody& b) {
  if (b.cyl_r > 0) return kPi * b.cyl_r * b.cyl_r;
  double mx = std::max({b.box_size.x, b.box_size.y, b.box_size.z});
  if (mx <= 0) return 0.0;
  return (b.box_size.x * b.box_size.y * b.box_size.z) / mx;
}

double cable_area(const Spec& spec) { return kPi * (spec.od_mm * 0.5) * (spec.od_mm * 0.5); }

namespace {

std::vector<std::pair<Vec3, double>> sample_centerline_true(const std::vector<Segment>& ss,
                                                            double ds) {
  std::vector<std::pair<Vec3, double>> out;
  double s = 0;
  for (auto& seg : ss) {
    const double L = seg_true_length(seg);
    if (L < kEpsGeom) continue;
    const int n = std::max(1, static_cast<int>(std::ceil(L / ds)));
    for (int i = 0; i < n; ++i) {
      const double t = i / static_cast<double>(n);
      out.push_back({seg_true_point(seg, t), s + t * L});
    }
    s += L;
  }
  if (!ss.empty()) out.push_back({ss.back().b, s});
  return out;
}

// The true centerline point at arc length s, on the same parametrisation as the samples.
Vec3 point_at_true_s(const std::vector<Segment>& ss, double s) {
  double acc = 0;
  for (auto& seg : ss) {
    const double L = seg_true_length(seg);
    if (L < kEpsGeom) continue;
    if (s <= acc + L) return seg_true_point(seg, clampd((s - acc) / L, 0.0, 1.0));
    acc += L;
  }
  return ss.back().b;
}

// A support boundary is found to this arc length (mm), from the supported side.
constexpr double kClipTol = 1e-3;

}  // namespace

double clip_sample_step_mm(const RulePack& pack, const Spec& spec) {
  return clip_sample_ds(pack, spec);
}

// Longest unsupported stretch, measured between exact end points: a streak runs from the last
// ok point before it to the first ok point after it. An exempt end's boundary (clip_end + eps
// from either end) is a sample of its own; a supported neighbour is moved toward the streak by
// bisection inside its own tray, so both end points stay supported and the stretch is at most
// 2·kClipTol longer than the unsupported arc between them.
double clip_unsupported_true_mm(const Document& d, const RulePack& pack, const Spec& spec,
                                const std::vector<Segment>& segs) {
  const double eps = pack.eps_mm;
  const double ds = clip_sample_ds(pack, spec);
  auto samples = sample_centerline_true(segs, ds);
  const double path_L = path_true_length_mm(segs);
  const double e0 = pack.clip_end_mm + eps, e1 = path_L - pack.clip_end_mm - eps;
  for (double se : {e0, e1})
    if (se > 0 && se < path_L) samples.push_back({point_at_true_s(segs, se), se});
  std::stable_sort(samples.begin(), samples.end(),
                   [](const auto& x, const auto& y) { return x.second < y.second; });
  const size_t n = samples.size();
  std::vector<const Instance*> tray(n, nullptr);
  std::vector<char> ok(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const double s = samples[i].second;
    if (s <= e0 || s >= e1) {
      ok[i] = 1;
      continue;
    }
    tray[i] = prefer_tray_at(d, samples[i].first);
    ok[i] = tray[i] != nullptr;
  }
  auto anchor = [&](size_t k_ok, size_t k_un) {
    double lo = samples[k_ok].second, hi = samples[k_un].second;
    if (!tray[k_ok]) return lo;  // exempt: exact
    while (std::abs(hi - lo) > kClipTol) {
      const double mid = 0.5 * (lo + hi);
      if (brep_contains_point(d, *tray[k_ok], point_at_true_s(segs, mid))) lo = mid;
      else hi = mid;
    }
    return lo;
  };
  double L_max = 0;
  for (size_t i = 0; i < n;) {
    if (ok[i]) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < n && !ok[j]) ++j;
    const double s0 = i == 0 ? samples[0].second : anchor(i - 1, i);
    const double s1 = j == n ? path_L : anchor(j, j - 1);
    L_max = std::max(L_max, s1 - s0);
    i = j;
  }
  return L_max;
}

double first_support_true_mm(const Document& d, const RulePack& pack, const Spec& spec,
                             const std::vector<Segment>& segs) {
  const double ds = clip_sample_ds(pack, spec);
  for (auto& sm : sample_centerline_true(segs, ds))
    if (sample_in_prefer_tray(d, sm.first)) return sm.second;
  return -1;
}

Check clash_instance_exact(const Document& d, const RulePack& pack, const Run& run,
                           const Instance& inst) {
  auto spec_it = d.specs.find(run.spec_id);
  if (spec_it == d.specs.end()) return Check{"C-CLASH", false, 0, 0, "missing spec"};
  const Spec& spec = spec_it->second;
  auto segs = run_segments(d, run.id);
  const double eps = pack.eps_mm;
  const double rad = spec.od_mm / 2.0;
  const bool run_has_sweep = d.brep.count(run.id) && !d.brep.at(run.id).empty();
  Aabb box = instance_aabb(d, inst);
  auto brep_it = d.brep.find(inst.body_id);
  const bool has_brep = brep_it != d.brep.end() && !brep_it->second.empty();
  if (run_has_sweep && has_brep) {
    auto ex = brep_inst_dist(d, run.id, inst);
    if (ex.timed_out) return Check{"C-CLASH", false, 0, 0, "EXTREMA_TIMEOUT"};
    if (!ex.ok) return Check{"C-CLASH", false, 0, 0, inst.id};
    bool pen = ex.inner;
    for (auto& seg : segs) {
      for (double t : {0.25, 0.5, 0.75}) {
        Vec3 p = seg.a + (seg.b - seg.a) * t;
        if (brep_contains_point(d, inst, p)) {
          pen = true;
          break;
        }
      }
      if (pen) break;
      if (!pen && ex.mm <= eps) {
        auto cap = capsule_brep_dist(d, inst, seg.a, seg.b, rad);
        if (cap.timed_out) return Check{"C-CLASH", false, 0, 0, "EXTREMA_TIMEOUT"};
        if (!cap.ok || cap.surface_mm < -eps) {
          pen = true;
          break;
        }
      }
    }
    const double surf = pen ? -rad : ex.mm;
    return Check{"C-CLASH", surf >= -eps, surf, 0, inst.id};
  }
  Check last{"C-CLASH", true, 0, 0, inst.id};
  for (auto& seg : segs) {
    const double dist = segment_aabb_dist(seg.a, seg.b, box) - rad;
    if (!has_brep) {
      last = Check{"C-CLASH", dist >= -eps, dist, 0, inst.id};
      if (!last.pass) return last;
      continue;
    }
    auto ex = capsule_brep_dist(d, inst, seg.a, seg.b, rad);
    if (ex.timed_out) return Check{"C-CLASH", false, dist, 0, "EXTREMA_TIMEOUT"};
    if (!ex.ok) return Check{"C-CLASH", false, dist, 0, inst.id};
    last = Check{"C-CLASH", ex.surface_mm >= -eps, ex.surface_mm, 0, inst.id};
    if (!last.pass) return last;
  }
  return last;
}


// The gap between two segments' capsule pieces, each piece's sagitta taken off.
double piece_gap(const Segment& a, double ra, const Segment& b, double rb) {
  const double sa = seg_piece_sag(a), sb = seg_piece_sag(b);
  double best = 1e300;
  for (auto& pa : seg_pieces(a))
    for (auto& pb : seg_pieces(b))
      best = std::min(best, capsule_surface_dist(pa.first, pa.second, ra, pb.first, pb.second, rb) - sa - sb);
  return best;
}

namespace {

// piece_gap with every z taken to 0: how far apart two segments are seen from above.
double plan_piece_gap(const Segment& a, double ra, const Segment& b, double rb) {
  const double sa = seg_piece_sag(a), sb = seg_piece_sag(b);
  auto flat = [](Vec3 p) {
    p.z = 0;
    return p;
  };
  double best = 1e300;
  for (auto& pa : seg_pieces(a))
    for (auto& pb : seg_pieces(b))
      best = std::min(best, capsule_surface_dist(flat(pa.first), flat(pa.second), ra, flat(pb.first),
                                                 flat(pb.second), rb) -
                                sa - sb);
  return best;
}

// C-SEG's waste-over-potable rule for one pair of segments: the waste one sits higher (midpoints) and is close
// enough in plan view for a leak to reach the potable one. `reach` is the pack's waste-potable clearance,
// so a pair farther apart than that in plan view is not a fault at any height (docs/orders/vs-waste-order.md).
bool waste_over_potable(const Segment& a, double ra, const Segment& b, double rb, bool a_is_waste, double reach,
                        double eps) {
  const double wz = a_is_waste ? 0.5 * (a.a.z + a.b.z) : 0.5 * (b.a.z + b.b.z);
  const double pz = a_is_waste ? 0.5 * (b.a.z + b.b.z) : 0.5 * (a.a.z + a.b.z);
  return wz > pz + eps && plan_piece_gap(a, ra, b, rb) <= reach + eps;
}

bool sample_hits_solid(const Document& d, const std::vector<Segment>& ss, const Instance& inst, double ds) {
  for (auto& sm : sample_centerline_true(ss, ds))
    if (brep_contains_point(d, inst, sm.first)) return true;
  return false;
}

bool run_aabb_hit(const std::vector<Segment>& ss, Aabb box) {
  for (auto& seg : ss) {
    const double sag = seg_piece_sag(seg);
    for (auto& p : seg_pieces(seg))
      if (segment_intersects_aabb(p.first, p.second, box, sag)) return true;
  }
  return false;
}

// verify_run's C-CLASH and C-SEG of run against one other run. Its loop body, so that verify_run_pair
// (docs/orders/k1-pool-order.md) checks a pair by the same code.
void cross_run_checks(const Document& d, const RulePack& pack, const Run& run, double rad,
                      const std::vector<Segment>& segs, bool run_has_sweep, const Run& other,
                      VerifyResult* r) {
  const double eps = pack.eps_mm;
  auto os = d.specs.find(other.spec_id);
  double orad = os == d.specs.end() ? 3 : os->second.od_mm / 2.0;
  double need = pack.clearance(run.sys, other.sys);
  const bool other_sweep = d.brep.count(other.id) && !d.brep.at(other.id).empty();
  if (run_has_sweep && other_sweep) {
    auto ex = brep_brep_dist(d, run.id, other.id);
    if (ex.timed_out) {
      add(r, Check{"C-CLASH", false, 0, 0, "EXTREMA_TIMEOUT"});
      return;
    }
    if (ex.ok) {
      // spec: C-CLASH pass if surface dist ≥ −ε (clip-share contact). inner+mm≈0 is
      // contact; capsule below decides penetration. Extrema 0 on disjoint → capsule.
      if (!ex.inner && ex.mm > eps) {
        add(r, Check{"C-CLASH", true, ex.mm, 0, other.id});
        bool seg_ok = ex.mm + eps >= need;
        const bool waste_run = run.sys == SystemKind::water_waste;
        const bool pot_run = run.sys == SystemKind::water_potable;
        const bool waste_o = other.sys == SystemKind::water_waste;
        const bool pot_o = other.sys == SystemKind::water_potable;
        if ((waste_run && pot_o) || (pot_run && waste_o)) {
          auto osegs = run_segments(d, other.id);
          for (auto& a : segs)
            for (auto& b : osegs)
              if (waste_over_potable(a, rad, b, orad, waste_run, need, eps)) seg_ok = false;
        }
        add(r, Check{"C-SEG", seg_ok, ex.mm, need, other.id});
        return;
      }
    }
  }
  auto osegs = run_segments(d, other.id);
  for (auto& a : segs) {
    for (auto& b : osegs) {
      double surf = piece_gap(a, rad, b, orad);
      add(r, Check{"C-CLASH", surf >= -eps, surf, 0, other.id});
      bool seg_ok = surf + eps >= need;
      const bool waste_run = run.sys == SystemKind::water_waste;
      const bool pot_run = run.sys == SystemKind::water_potable;
      const bool waste_o = other.sys == SystemKind::water_waste;
      const bool pot_o = other.sys == SystemKind::water_potable;
      if (((waste_run && pot_o) || (pot_run && waste_o)) && waste_over_potable(a, rad, b, orad, waste_run, need, eps))
        seg_ok = false;
      add(r, Check{"C-SEG", seg_ok, surf, need, other.id});
    }
  }
}

// The prefer corridors a run's centreline enters (a BRep tray holding a sample at step ds, or the AABB
// hit of a tray without one), for C-SEP's shared-tray test.
std::vector<std::string> sep_trays_of(const Document& d, const std::vector<Segment>& ss, double ds) {
  std::vector<std::string> ids;
  for (auto& ck : d.corridors) {
    if (!ck.second.prefer) continue;
    const Instance* inst = corridor_solid(d, ck.second);
    if (!inst) continue;
    if (!inst_has_brep(d, *inst)) {
      if (run_aabb_hit(ss, instance_aabb(d, *inst))) ids.push_back(ck.second.id);
      continue;
    }
    if (sample_hits_solid(d, ss, *inst, ds)) ids.push_back(ck.second.id);
  }
  return ids;
}

// verify_run's C-SEP of run against one other run of its redundancy group. mine = sep_trays_of(run).
void cross_sep_checks(const Document& d, const RulePack& pack, double rad, const std::vector<Segment>& segs,
                      const std::vector<std::string>& mine, double ds, const Run& other, VerifyResult* r) {
  const double eps = pack.eps_mm;
  auto os = d.specs.find(other.spec_id);
  double orad = os == d.specs.end() ? 3 : os->second.od_mm / 2.0;
  auto osegs = run_segments(d, other.id);
  double dmin = 1e9;
  for (auto& a : segs)
    for (auto& b : osegs) dmin = std::min(dmin, piece_gap(a, rad, b, orad));
  add(r, Check{"C-SEP", dmin + eps >= pack.redundancy_sep_mm, dmin, pack.redundancy_sep_mm, other.id});
  auto theirs = sep_trays_of(d, osegs, ds);
  for (auto& tid : mine) {
    if (std::find(theirs.begin(), theirs.end(), tid) == theirs.end()) continue;
    add(r, Check{"C-SEP", false, 0, pack.redundancy_sep_mm, std::string("shared tray ") + tid});
    break;
  }
}

}  // namespace

VerifyResult verify_run(const Document& d, const RulePack& pack, const Run& run, bool every_instance) {
  VerifyResult r;
  auto spec_it = d.specs.find(run.spec_id);
  if (spec_it == d.specs.end()) {
    add(&r, Check{"C-SPEC", false, 0, 0, "missing spec"});
    return r;
  }
  const Spec& spec = spec_it->second;
  auto segs = run_segments(d, run.id);
  if (segs.empty()) {
    add(&r, Check{"C-SEGMENTS", false, 0, 0, "no segments"});
    return r;
  }
  const double eps = pack.eps_mm;
  const double rad = spec.od_mm / 2.0;
  bool pipe = run.solver == SolverKind::pipe || is_pipe_system(run.sys);
  const bool run_has_sweep = d.brep.count(run.id) && !d.brep.at(run.id).empty();
  // C-CLASH vs instances: sweep solid vs BRep when both exist; else capsule/AABB.
  // Prefer corridors are cost volumes, not clash obstacles (C-ZONE handles forbid).
  // The first failing instance ends the loop, in the map's order; every_instance checks them all, in id order.
  std::vector<const Instance*> insts;
  insts.reserve(d.instances.size());
  for (auto& ik : d.instances) insts.push_back(&ik.second);
  if (every_instance)
    std::sort(insts.begin(), insts.end(), [](const Instance* a, const Instance* b) { return a->id < b->id; });
  const bool stop_at_fail = !every_instance;
  for (const Instance* ip : insts) {
    const Instance& inst = *ip;
    if (is_prefer_corridor(d, inst)) continue;
    Aabb box = instance_aabb(d, inst);
    double aabb_far = 1e9;
    for (auto& seg : segs)
      aabb_far = std::min(aabb_far, seg_true_aabb_dist(seg, box) - rad);
    if (aabb_far > eps) {
      add(&r, Check{"C-CLASH", true, aabb_far, 0, inst.id});
      continue;
    }
    auto brep_it = d.brep.find(inst.body_id);
    const bool has_brep = brep_it != d.brep.end() && !brep_it->second.empty();
    if (run_has_sweep && has_brep) {
      auto ex = brep_inst_dist(d, run.id, inst);
      if (ex.timed_out) {
        add(&r, Check{"C-CLASH", false, 0, 0, "EXTREMA_TIMEOUT"});
        if (stop_at_fail) break;
        continue;
      }
      if (!ex.ok) {
        add(&r, Check{"C-CLASH", false, 0, 0, inst.id});
        if (stop_at_fail) break;
        continue;
      }
      bool pen = ex.inner;
      for (auto& seg : segs) {
        for (double t : {0.25, 0.5, 0.75}) {
          Vec3 p = seg_true_point(seg, t);
          if (brep_contains_point(d, inst, p)) {
            pen = true;
            break;
          }
        }
        if (pen) break;
        if (!pen && ex.mm <= eps) {
          const double sag = seg_piece_sag(seg);
          for (auto& pc : seg_pieces(seg)) {
            auto cap = capsule_brep_dist(d, inst, pc.first, pc.second, rad);
            if (cap.timed_out) {
              add(&r, Check{"C-CLASH", false, 0, 0, "EXTREMA_TIMEOUT"});
              pen = true;
              break;
            }
            if (!cap.ok || cap.surface_mm - sag < -eps) {
              pen = true;
              break;
            }
          }
        }
      }
      double surf = pen ? -rad : ex.mm;
      add(&r, Check{"C-CLASH", surf >= -eps, surf, 0, inst.id});
      if (stop_at_fail && !r.ok) break;
      continue;
    }
    for (auto& seg : segs) {
      double dist = seg_true_aabb_dist(seg, box) - rad;
      if (!has_brep) {
        add(&r, Check{"C-CLASH", dist >= -eps, dist, 0, inst.id});
        if (stop_at_fail && !r.ok) break;
        continue;
      }
      const double sag = seg_piece_sag(seg);
      double best = 1e300;
      bool stop = false;
      for (auto& pc : seg_pieces(seg)) {
        auto ex = capsule_brep_dist(d, inst, pc.first, pc.second, rad);
        if (ex.timed_out) {
          add(&r, Check{"C-CLASH", false, dist, 0, "EXTREMA_TIMEOUT"});
          stop = true;
          break;
        }
        if (!ex.ok) {
          add(&r, Check{"C-CLASH", false, dist, 0, inst.id});
          stop = true;
          break;
        }
        best = std::min(best, ex.surface_mm);
      }
      if (stop) break;
      const double meas = best - sag;
      add(&r, Check{"C-CLASH", meas >= -eps, meas, 0, inst.id});
      if (stop_at_fail && !r.ok) break;
    }
    if (stop_at_fail && !r.ok) break;
  }

  for (auto& other : d.runs) {
    if (other.second.id == run.id) continue;
    if (other.second.status != RunStatus::verified && other.second.status != RunStatus::stale)
      continue;
    cross_run_checks(d, pack, run, rad, segs, run_has_sweep, other.second, &r);
  }

  // C-BEND. An arc bends at its true radius |a − c| or its stored one, whichever is tighter.
  // A joint compares the true end tangents of its neighbours, across segments shorter than 1e-9
  // (they have no direction of their own). At most kJointRad is tangent-continuous. A line–line
  // joint up to kKinkRad passes when its r_min fillet fits on both lines: meas is the largest
  // radius that fits. Anything else is a kink (meas 0).
  std::vector<double> tan0(segs.size(), 0), tan1(segs.size(), 0);  // Σ tan(α/2) at a / at b
  if (!pipe) {
    for (auto& s : segs) {
      if (s.kind == SegmentKind::arc || (s.kind == SegmentKind::elbow && s.radius > 0)) {
        bool deg = false;
        seg_true_length(s, &deg);
        const double rad_b = s.kind == SegmentKind::arc && !deg
                                 ? std::min(s.radius, (s.a - s.arc_center).length())
                                 : s.radius;
        add(&r, Check{"C-BEND", !deg && rad_b + eps >= spec.r_min_mm, rad_b, spec.r_min_mm, s.id});
      }
    }
    size_t prev = segs.size();
    for (size_t i = 0; i < segs.size(); ++i) {
      if (seg_true_length(segs[i]) < 1e-9) continue;
      if (prev < segs.size()) {
        const Vec3 u = seg_true_tangent(segs[prev], 1), v = seg_true_tangent(segs[i], 0);
        const double ang = std::atan2(u.cross(v).length(), u.dot(v));
        const bool lines = segs[prev].kind == SegmentKind::line && segs[i].kind == SegmentKind::line;
        if (ang > kJointRad && (!lines || ang > kKinkRad)) {
          add(&r, Check{"C-BEND", false, 0, spec.r_min_mm, segs[i].id});
        } else if (ang > kJointRad) {
          tan1[prev] += std::tan(0.5 * ang);
          tan0[i] += std::tan(0.5 * ang);
        }
      }
      prev = i;
    }
    for (size_t i = 0; i < segs.size(); ++i) {
      const double tn = tan0[i] + tan1[i];
      if (tn <= 0) continue;
      const double L = seg_true_length(segs[i]);
      add(&r, Check{"C-BEND", spec.r_min_mm * tn <= L, L / tn, spec.r_min_mm, segs[i].id});
    }
  }

  // C-SEGMENTS: one connected curve from port A to port B, at most kMaxSegs pieces. A segment
  // ends where its true geometry ends (an arc where its frame puts it, not at the stored b).
  {
    double gap = 0;
    auto pa = d.ports.find(run.a_port), pb = d.ports.find(run.b_port);
    if (pa != d.ports.end())
      gap = std::max(gap, (segs.front().a - port_world_p(d, pa->second)).length());
    for (size_t i = 0; i + 1 < segs.size(); ++i)
      gap = std::max(gap, (seg_true_point(segs[i], 1) - segs[i + 1].a).length());
    if (pb != d.ports.end())
      gap = std::max(gap, (seg_true_point(segs.back(), 1) - port_world_p(d, pb->second)).length());
    const double n = static_cast<double>(segs.size());
    add(&r, Check{"C-SEGMENTS", segs.size() <= static_cast<size_t>(kMaxSegs), n, kMaxSegs, "count"});
    add(&r, Check{"C-SEGMENTS", gap <= kJoinGapMm, gap, kJoinGapMm, "gap"});
  }

  // C-STRAIGHT: a straight piece along the port axis, length ≥ 2×OD after its far joint's fillet
  // room (C-BEND). Skew meas is 0.
  auto straight_along = [&](const Port& port, const Segment& seg, Vec3 from, Vec3 to, double room,
                            const char* tag) {
    Vec3 axis = port_world_axis(d, port);
    Vec3 dir = to - from;
    double L = dir.length();
    const bool straight =
        seg.kind == SegmentKind::line || (pipe && seg.kind == SegmentKind::elbow);
    bool ok_dir = false;
    if (straight && L > kEpsGeom) {
      Vec3 hat = dir.normalized();
      // R2: a pipe stub leans off the port axis no more than any pipe leg off its axis (C-ORTHO).
      if (pipe) {
        const double deg = std::acos(clampd(hat.dot(axis), -1.0, 1.0)) * 180.0 / kPi;
        ok_dir = deg <= pack.pipe_ortho_deg + 1e-6;
      } else {
        ok_dir = dir.dot(axis) > 0 && hat.cross(axis).length() <= kAxisSin;
      }
    }
    const double meas = ok_dir ? L - room : 0;
    const double need = 2.0 * spec.od_mm;
    add(&r, Check{"C-STRAIGHT", ok_dir && meas + eps >= need, meas, need, tag});
  };
  auto pitA = d.ports.find(run.a_port);
  if (pitA != d.ports.end())
    straight_along(pitA->second, segs[0], segs[0].a, segs[0].b, spec.r_min_mm * tan1.front(),
                   "port A");
  auto pitB = d.ports.find(run.b_port);
  if (pitB != d.ports.end())
    straight_along(pitB->second, segs.back(), segs.back().b, segs.back().a,
                   spec.r_min_mm * tan0.back(), "port B");

  // C-SLOPE: waste segment slope ≥ slope_min. Δxy=0 only if not uphill (vertical).
  if (run.sys == SystemKind::water_waste) {
    double need = spec.slope_min > 0 ? spec.slope_min : 0.02;
    for (auto& s : segs) {
      double h = std::hypot(s.b.x - s.a.x, s.b.y - s.a.y);
      double sl = slope_of(s.a, s.b);
      if (h < 1e-6) {
        add(&r, Check{"C-SLOPE", s.b.z <= s.a.z + eps, sl, need, s.id});
        continue;
      }
      add(&r, Check{"C-SLOPE", sl + 1e-6 >= need, sl, need, s.id});
    }
  }

  // C-ORTHO pipe (skip first and last — connector C-STRAIGHT stubs)
  if (pipe) {
    for (size_t i = 1; i + 1 < segs.size(); ++i) {
      if (segs[i].kind == SegmentKind::elbow) continue;
      double deg = angle_to_xyz_deg(segs[i].b - segs[i].a);
      bool pass = deg <= pack.pipe_ortho_deg + 1e-6;
      add(&r, Check{"C-ORTHO", pass, deg, pack.pipe_ortho_deg, segs[i].id});
    }
    for (auto& s : segs) {
      if (s.kind != SegmentKind::elbow) continue;
      bool pass = std::abs(s.elbow_deg - 45) < 1 || std::abs(s.elbow_deg - 90) < 1;
      add(&r, Check{"C-ELBOW", pass, s.elbow_deg, 90, s.id});
    }
  }

  // C-ZONE: forbid solid (B-Rep / same tess occupancy), not instance AABB.
  for (auto& c : d.corridors) {
    if (c.second.prefer) continue;
    const Instance* inst = nullptr;
    auto it = d.instances.find(c.second.solid_id);
    if (it != d.instances.end()) inst = &it->second;
    else {
      for (auto& ik : d.instances)
        if (ik.second.body_id == c.second.solid_id) inst = &ik.second;
    }
    if (!inst) continue;
    Aabb box = instance_aabb(d, *inst);
    bool aabb_hit = false;
    for (auto& s : segs) {
      const double sag = seg_piece_sag(s);
      for (auto& p : seg_pieces(s))
        if (segment_intersects_aabb(p.first, p.second, box, sag)) aabb_hit = true;
    }
    if (!aabb_hit) {
      add(&r, Check{"C-ZONE", true, 1.0, 0.0, c.second.id});
      continue;
    }
    bool inside = false;
    const bool has_brep = d.brep.count(inst->body_id) && !d.brep.at(inst->body_id).empty();
    if (!has_brep) {
      add(&r, Check{"C-ZONE", false, 0.0, 0.0, c.second.id});
      continue;
    }
    for (auto& s : segs) {
      double L = seg_true_length(s);
      int n = std::max(8, static_cast<int>(L / 5.0));
      for (int i = 0; i <= n; ++i) {
        double t = i / static_cast<double>(n);
        if (brep_contains_point(d, *inst, seg_true_point(s, t))) {
          inside = true;
          break;
        }
      }
      if (inside) break;
    }
    add(&r, Check{"C-ZONE", !inside, inside ? 0.0 : 1.0, 0.0, c.second.id});
  }

  const double ds = [&] {
    double cmin = pack.min_positive_clearance();
    if (cmin <= 0) cmin = pack.cell_mm_max;
    double cell = cell_size_mm(cmin, spec.r_min_mm, spec.od_mm, pack.cell_mm_min, pack.cell_mm_max);
    double step = std::min(pack.cell_mm_max, cell * 0.5);
    return step > 0 ? step : pack.cell_mm_min;
  }();

  auto corridor_inst = [&](const Corridor& c) -> const Instance* {
    auto it = d.instances.find(c.solid_id);
    if (it != d.instances.end()) return &it->second;
    for (auto& ik : d.instances)
      if (ik.second.body_id == c.solid_id) return &ik.second;
    return nullptr;
  };
  auto inst_brep = [&](const Instance& inst) {
    auto it = d.brep.find(inst.body_id);
    return it != d.brep.end() && !it->second.empty();
  };
  auto hits_solid = [&](const std::vector<Segment>& ss, const Instance& inst) {
    return sample_hits_solid(d, ss, inst, ds);
  };
  auto aabb_hit_run = [&](const std::vector<Segment>& ss, Aabb box) { return run_aabb_hit(ss, box); };

  // C-FILL: prefer corridor the centerline actually enters.
  for (auto& ck : d.corridors) {
    if (!ck.second.prefer) continue;
    const Instance* inst = corridor_inst(ck.second);
    if (!inst) continue;
    Aabb box = instance_aabb(d, *inst);
    if (!aabb_hit_run(segs, box)) continue;
    if (!inst_brep(*inst)) {
      add(&r, Check{"C-FILL", false, 0, 0, ck.second.id});
      continue;
    }
    if (!hits_solid(segs, *inst)) continue;
    auto bit = d.bodies.find(inst->body_id);
    if (bit == d.bodies.end()) {
      add(&r, Check{"C-FILL", false, 0, 0, ck.second.id});
      continue;
    }
    double A = tray_area(bit->second);
    double limit = fill_limit(pack, spec);
    if (A <= 0) {
      add(&r, Check{"C-FILL", false, 0, limit, ck.second.id});
      continue;
    }
    double sum = 0;
    auto count_run = [&](const Run& rn) {
      auto os = d.specs.find(rn.spec_id);
      if (os == d.specs.end()) return;
      auto osegs = rn.id == run.id ? segs : run_segments(d, rn.id);
      if (!hits_solid(osegs, *inst)) return;
      sum += cable_area(os->second);
    };
    count_run(run);
    for (auto& other : d.runs) {
      if (other.second.id == run.id) continue;
      if (other.second.status != RunStatus::verified && other.second.status != RunStatus::stale)
        continue;
      count_run(other.second);
    }
    double ratio = sum / A;
    add(&r, Check{"C-FILL", ratio <= limit + eps, ratio, limit, ck.second.id});
  }

  // C-CLIP: longest unsupported span on the true centerline.
  {
    double span = pack.clip_span(run.solver);
    double L_max = clip_unsupported_true_mm(d, pack, spec, segs);
    add(&r, Check{"C-CLIP", L_max <= span + eps, L_max, span, run.id});
  }

  // C-SEP: same non-empty redundancy_group, verified/stale others.
  if (!run.redundancy_group.empty()) {
    auto mine = sep_trays_of(d, segs, ds);
    for (auto& other : d.runs) {
      if (other.second.id == run.id) continue;
      if (other.second.redundancy_group != run.redundancy_group) continue;
      if (other.second.status != RunStatus::verified && other.second.status != RunStatus::stale)
        continue;
      cross_sep_checks(d, pack, rad, segs, mine, ds, other.second, &r);
    }
  }

  return r;
}

VerifyResult verify_run_pair(const Document& d, const RulePack& pack, const Run& run, const Run& other) {
  VerifyResult r;
  auto spec_it = d.specs.find(run.spec_id);
  if (spec_it == d.specs.end()) {
    add(&r, Check{"C-SPEC", false, 0, 0, "missing spec"});
    return r;
  }
  const Spec& spec = spec_it->second;
  auto segs = run_segments(d, run.id);
  if (segs.empty()) {
    add(&r, Check{"C-SEGMENTS", false, 0, 0, "no segments"});
    return r;
  }
  const double rad = spec.od_mm / 2.0;
  const bool run_has_sweep = d.brep.count(run.id) && !d.brep.at(run.id).empty();
  cross_run_checks(d, pack, run, rad, segs, run_has_sweep, other, &r);
  if (!run.redundancy_group.empty() && other.redundancy_group == run.redundancy_group) {
    const double ds = clip_sample_ds(pack, spec);
    cross_sep_checks(d, pack, rad, segs, sep_trays_of(d, segs, ds), ds, other, &r);
  }
  return r;
}

double fill_limit(const RulePack& pack, const Spec& spec) {
  return spec.fill_max < 1.0 ? spec.fill_max : pack.tray_fill_max;
}

std::vector<std::string> fill_members(const Document& d, double ds, const std::vector<Segment>& segs) {
  std::vector<std::string> ids;
  for (auto& ck : d.corridors) {
    if (!ck.second.prefer) continue;
    const Instance* inst = corridor_solid(d, ck.second);
    if (!inst) continue;
    if (sample_hits_solid(d, segs, *inst, ds)) ids.push_back(ck.second.id);
  }
  return ids;
}

std::vector<FillEntry> fill_entries(const Document& d, double ds, const std::vector<Segment>& segs) {
  std::vector<FillEntry> out;
  for (auto& ck : d.corridors) {
    if (!ck.second.prefer) continue;
    const Instance* inst = corridor_solid(d, ck.second);
    if (!inst) continue;
    if (!run_aabb_hit(segs, instance_aabb(d, *inst))) continue;
    if (!inst_has_brep(d, *inst)) {
      out.push_back({ck.second.id, 0, true});
      continue;
    }
    if (!sample_hits_solid(d, segs, *inst, ds)) continue;
    auto bit = d.bodies.find(inst->body_id);
    if (bit == d.bodies.end()) {
      out.push_back({ck.second.id, 0, true});
      continue;
    }
    const double A = tray_area(bit->second);
    out.push_back({ck.second.id, A, A <= 0});
  }
  return out;
}

}  // namespace obrussa
