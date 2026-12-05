#include "obrussa/occupancy.h"
#include "obrussa/geom.h"
#include "obrussa/occ_bridge.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace obrussa {

namespace {
long long g_occupancy_cell_cap = kOccupancyCellCap;
}

long long occupancy_cell_cap() { return g_occupancy_cell_cap; }

void set_occupancy_cell_cap(long long n) { g_occupancy_cell_cap = n < 1 ? 1 : n; }

bool Occupancy::world_to_cell(Vec3 p, int* x, int* y, int* z) const {
  *x = static_cast<int>(std::floor((p.x - origin.x) / cell));
  *y = static_cast<int>(std::floor((p.y - origin.y) / cell));
  *z = static_cast<int>(std::floor((p.z - origin.z) / cell));
  return in(*x, *y, *z);
}

OccIndex make_occ_index(const Document& d) {
  OccIndex ix;
  ix.items.reserve(d.instances.size());
  for (auto& kv : d.instances) {
    OccItem it;
    it.inst = &kv.second;
    it.box = instance_aabb(d, kv.second);
    for (auto& c : d.corridors) {
      if (c.second.solid_id != kv.second.id && c.second.solid_id != kv.second.body_id) continue;
      if (!it.corr) it.corr = &c.second;
      if (c.second.prefer) it.prefer = true;
    }
    ix.items.push_back(it);
  }
  return ix;
}

Occupancy build_occupancy(const Document& d, const RulePack& pack, const Spec& spec,
                          SystemKind sys, Vec3 extra_min, Vec3 extra_max,
                          const std::string& ignore_run_id, bool tess_flood_only, bool capsule_runs,
                          const OccIndex* window) {
  auto aabb_hits = [](const Aabb& a, const Aabb& b, double pad) {
    return a.valid() && b.valid() && a.mn.x <= b.mx.x + pad && a.mx.x >= b.mn.x - pad &&
           a.mn.y <= b.mx.y + pad && a.mx.y >= b.mn.y - pad && a.mn.z <= b.mx.z + pad &&
           a.mx.z >= b.mn.z - pad;
  };
  Aabb world;
  world.expand(extra_min);
  world.expand(extra_max);
  if (!window)
    for (auto& kv : d.instances)
      if (is_prefer_corridor(d, kv.second)) world.expand(instance_aabb(d, kv.second));
  // NOTE: envelope + connected obstacles. Union-all instances made G10 A-B 17e6 cells / 7s.
  const double seed_pad = spec.od_mm * 0.5 + pack.safety_eps(0.0);
  for (bool grew = !window; grew;) {
    grew = false;
    for (auto& kv : d.instances) {
      if (is_prefer_corridor(d, kv.second)) continue;
      Aabb b = instance_aabb(d, kv.second);
      if (!aabb_hits(world, b, seed_pad)) continue;
      const Vec3 omn = world.mn, omx = world.mx;
      world.expand(b);
      if (world.mn.x < omn.x || world.mn.y < omn.y || world.mn.z < omn.z || world.mx.x > omx.x ||
          world.mx.y > omx.y || world.mx.z > omx.z)
        grew = true;
    }
  }

  double cmin = 1e9;
  for (int i = 0; i < 8; ++i)
    cmin = std::min(cmin, pack.clearance(sys, static_cast<SystemKind>(i)));
  if (cmin > 1e8) cmin = 50;
  double cell = cell_size_mm(std::max(cmin, 1.0), spec.r_min_mm, spec.od_mm, pack.cell_mm_min,
                             pack.cell_mm_max);

  if (window && window->min_cell > cell) cell = window->min_cell;

  const Aabb core = world;
  Occupancy g;
  g.core = core;
  g.cell = cell;
  auto dims = [&]() {
    Vec3 pad{g.cell * 4, g.cell * 4, g.cell * 4};
    world.mn = core.mn - pad;
    world.mx = core.mx + pad;
    g.origin = world.mn;
    Vec3 s = world.mx - world.mn;
    g.nx = std::max(1, static_cast<int>(std::ceil(s.x / g.cell)));
    g.ny = std::max(1, static_cast<int>(std::ceil(s.y / g.cell)));
    g.nz = std::max(1, static_cast<int>(std::ceil(s.z / g.cell)));
  };
  dims();
  while (static_cast<long long>(g.nx) * g.ny * g.nz > occupancy_cell_cap() &&
         g.cell < pack.cell_mm_max) {
    g.cell = std::min(pack.cell_mm_max, g.cell * 1.5);
    dims();
  }
  g.blocked.assign(static_cast<size_t>(g.nx) * g.ny * g.nz, 0);
  g.cost_milli.assign(g.blocked.size(), 1000);
  g.min_cost_milli = 1000;

  auto cells_of = [&](Aabb box, double inflate, auto fn) {
    Aabb e = box;
    e.mn = e.mn - Vec3{inflate, inflate, inflate};
    e.mx = e.mx + Vec3{inflate, inflate, inflate};
    int x0, y0, z0, x1, y1, z1;
    g.world_to_cell(e.mn, &x0, &y0, &z0);
    g.world_to_cell(e.mx, &x1, &y1, &z1);
    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    z0 = std::max(0, z0);
    x1 = std::min(g.nx - 1, x1);
    y1 = std::min(g.ny - 1, y1);
    z1 = std::min(g.nz - 1, z1);
    for (int z = z0; z <= z1; ++z)
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) fn(x, y, z);
  };
  auto mark_aabb = [&](Aabb box, double inflate) {
    cells_of(box, inflate, [&](int x, int y, int z) {
      g.blocked[static_cast<size_t>(g.idx(x, y, z))] = 1;
    });
  };

  auto dilate_mark = [&](int x, int y, int z, int rad, uint16_t cheap_milli) {
    if (cheap_milli) {
      size_t i = static_cast<size_t>(g.idx(x, y, z));
      if (g.blocked[i]) return;
      if (cheap_milli < g.cost_milli[i]) g.cost_milli[i] = cheap_milli;
      if (cheap_milli < g.min_cost_milli) g.min_cost_milli = cheap_milli;
      return;
    }
    if (rad <= 0) {
      g.blocked[static_cast<size_t>(g.idx(x, y, z))] = 1;
      return;
    }
    for (int dz = -rad; dz <= rad; ++dz)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dx = -rad; dx <= rad; ++dx) {
          int xx = x + dx, yy = y + dy, zz = z + dz;
          if (!g.in(xx, yy, zz)) continue;
          g.blocked[static_cast<size_t>(g.idx(xx, yy, zz))] = 1;
        }
  };
  auto paint_analytical = [&](const Instance& inst, const SolidBody& body, double inflate,
                              uint16_t cheap_milli) {
    const int rad = inflate <= 0 ? 0 : static_cast<int>(std::ceil(inflate / g.cell - 1e-12));
    Aabb box = instance_aabb(d, inst);
    cells_of(box, inflate, [&](int x, int y, int z) {
      Vec3 p = g.cell_center(x, y, z);
      Vec3 lp = inst.xform.inverse_apply(p);
      bool in = false;
      if (body.cyl_r > 0) {
        double h = body.box_size.z * 0.5;
        in = (lp.x * lp.x + lp.y * lp.y) <= body.cyl_r * body.cyl_r + 1e-9 &&
             std::abs(lp.z) <= h + 1e-9;
      } else {
        Vec3 h = body.box_size * 0.5;
        in = std::abs(lp.x) <= h.x + 1e-9 && std::abs(lp.y) <= h.y + 1e-9 &&
             std::abs(lp.z) <= h.z + 1e-9;
      }
      if (in) dilate_mark(x, y, z, rad, cheap_milli);
    });
    return true;
  };
  // NOTE: tess flood only as fallback / golden contrast. Production uses B-Rep or analytical.
  std::vector<uint8_t> surf;
  std::vector<uint8_t> reach;
  std::vector<int> q;
  // cheap_milli=0 → block solid (+inflate). else millicost on solid cells (no AABB).
  auto paint_mesh = [&](const TessMesh& mesh, double inflate, uint16_t cheap_milli) {
    Aabb mb;
    for (size_t i = 0; i + 2 < mesh.xyz.size(); i += 3)
      mb.expand({mesh.xyz[i], mesh.xyz[i + 1], mesh.xyz[i + 2]});
    if (!mb.valid() || mesh.idx.size() < 3) return false;
    const size_t n = g.blocked.size();
    if (surf.size() != n) {
      surf.assign(n, 0);
      reach.assign(n, 0);
    }
    const double pad = g.cell * 2;
    Aabb seed = mb;
    seed.mn = seed.mn - Vec3{pad, pad, pad};
    seed.mx = seed.mx + Vec3{pad, pad, pad};
    int x0, y0, z0, x1, y1, z1;
    g.world_to_cell(seed.mn, &x0, &y0, &z0);
    g.world_to_cell(seed.mx, &x1, &y1, &z1);
    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    z0 = std::max(0, z0);
    x1 = std::min(g.nx - 1, x1);
    y1 = std::min(g.ny - 1, y1);
    z1 = std::min(g.nz - 1, z1);
    if (x0 > x1 || y0 > y1 || z0 > z1) return false;
    // NOTE: clear only this AABB. Full-grid fill was O(instances×cells) and blew the 8s Recommend SLO at 3.6k solids.
    for (int z = z0; z <= z1; ++z)
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
          size_t i = static_cast<size_t>(g.idx(x, y, z));
          surf[i] = 0;
          reach[i] = 0;
        }
    q.clear();
    for (size_t t = 0; t + 2 < mesh.idx.size(); t += 3) {
      uint32_t i0 = mesh.idx[t], i1 = mesh.idx[t + 1], i2 = mesh.idx[t + 2];
      auto vert = [&](uint32_t i) -> Vec3 {
        size_t o = static_cast<size_t>(i) * 3;
        if (o + 2 >= mesh.xyz.size()) return {};
        return {mesh.xyz[o], mesh.xyz[o + 1], mesh.xyz[o + 2]};
      };
      Aabb tri;
      tri.expand(vert(i0));
      tri.expand(vert(i1));
      tri.expand(vert(i2));
      cells_of(tri, g.cell * 0.5, [&](int x, int y, int z) {
        surf[static_cast<size_t>(g.idx(x, y, z))] = 1;
      });
    }
    auto try_push = [&](int x, int y, int z) {
      if (x < x0 || x > x1 || y < y0 || y > y1 || z < z0 || z > z1) return;
      size_t i = static_cast<size_t>(g.idx(x, y, z));
      if (surf[i] || reach[i]) return;
      reach[i] = 1;
      q.push_back(static_cast<int>(i));
    };
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x) {
        try_push(x, y, z0);
        try_push(x, y, z1);
      }
    for (int z = z0; z <= z1; ++z)
      for (int x = x0; x <= x1; ++x) {
        try_push(x, y0, z);
        try_push(x, y1, z);
      }
    for (int z = z0; z <= z1; ++z)
      for (int y = y0; y <= y1; ++y) {
        try_push(x0, y, z);
        try_push(x1, y, z);
      }
    const int nxn = g.nx * g.ny;
    while (!q.empty()) {
      int i = q.back();
      q.pop_back();
      int x = i % g.nx;
      int y = (i / g.nx) % g.ny;
      int z = i / nxn;
      try_push(x - 1, y, z);
      try_push(x + 1, y, z);
      try_push(x, y - 1, z);
      try_push(x, y + 1, z);
      try_push(x, y, z - 1);
      try_push(x, y, z + 1);
    }
    const int rad = inflate <= 0 ? 0 : static_cast<int>(std::ceil(inflate / g.cell - 1e-12));
    for (int z = z0; z <= z1; ++z)
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
          size_t i = static_cast<size_t>(g.idx(x, y, z));
          if (!surf[i] && reach[i]) continue;
          if (cheap_milli) {
            if (g.blocked[i]) continue;
            if (cheap_milli < g.cost_milli[i]) g.cost_milli[i] = cheap_milli;
            if (cheap_milli < g.min_cost_milli) g.min_cost_milli = cheap_milli;
            continue;
          }
          if (rad <= 0) {
            g.blocked[i] = 1;
            continue;
          }
          for (int dz = -rad; dz <= rad; ++dz)
            for (int dy = -rad; dy <= rad; ++dy)
              for (int dx = -rad; dx <= rad; ++dx) {
                int xx = x + dx, yy = y + dy, zz = z + dz;
                if (!g.in(xx, yy, zz)) continue;
                g.blocked[static_cast<size_t>(g.idx(xx, yy, zz))] = 1;
              }
        }
    return true;
  };
  auto mesh_of = [&](const Instance& inst) -> TessMesh {
    auto b = d.bodies.find(inst.body_id);
    if (b != d.bodies.end() && b->second.origin == BodyOrigin::imported) {
      auto it = d.tess.find(inst.id);
      if (it != d.tess.end() && it->second.idx.size() >= 3) return it->second;
      TessMesh mesh = tessellate_body(d, b->second, inst, std::max(g.cell, 0.5));
      if (mesh.idx.size() >= 3) return mesh;
    }
    if (b != d.bodies.end() && b->second.cyl_r > 0)
      return tess_cyl(b->second.cyl_r, b->second.box_size.z, inst.xform);
    if (b != d.bodies.end()) return tess_box(b->second.box_size, inst.xform, b->second.tess_rev);
    auto it = d.tess.find(inst.id);
    return it == d.tess.end() ? TessMesh{} : it->second;
  };

  auto corridor_of = [&](const Instance& inst) -> const Corridor* {
    for (auto& c : d.corridors)
      if (c.second.solid_id == inst.id || c.second.solid_id == inst.body_id) return &c.second;
    return nullptr;
  };

  auto paint_inst = [&](const Instance& inst, double inflate, uint16_t milli) -> bool {
    auto b = d.bodies.find(inst.body_id);
    if (b == d.bodies.end()) return false;
    if (!tess_flood_only) {
      if (b->second.origin == BodyOrigin::imported) {
        if (paint_occupancy_brep(d, inst, &g, inflate, milli)) return true;
      } else {
        return paint_analytical(inst, b->second, inflate, milli);
      }
    }
    TessMesh mesh = mesh_of(inst);
    if (mesh.idx.size() >= 3 && paint_mesh(mesh, inflate, milli)) return true;
    if (milli) {
      cells_of(instance_aabb(d, inst), 0, [&](int x, int y, int z) {
        size_t i = static_cast<size_t>(g.idx(x, y, z));
        if (g.blocked[i]) return;
        if (milli < g.cost_milli[i]) g.cost_milli[i] = milli;
        if (milli < g.min_cost_milli) g.min_cost_milli = milli;
      });
      return true;
    }
    mark_aabb(instance_aabb(d, inst), inflate);
    return true;
  };

  double inf = r_inflate_mm(spec.od_mm, 0.0, pack.safety_eps(0.0));
  Aabb grid;
  grid.mn = g.origin;
  grid.mx = g.origin + Vec3{g.nx * g.cell, g.ny * g.cell, g.nz * g.cell};
  if (window) {
    // The same two passes from the index. A prefer solid whose box misses the grid paints no cell.
    for (const OccItem& it : window->items) {
      if (it.prefer) continue;
      if (!aabb_hits(grid, it.box, inf)) continue;
      paint_inst(*it.inst, inf, 0);
    }
    for (const OccItem& it : window->items) {
      if (!it.corr || !it.corr->prefer) continue;
      if (!aabb_hits(grid, it.box, 0.0)) continue;
      paint_inst(*it.inst, 0, static_cast<uint16_t>(std::clamp(it.corr->cost_scale * 1000.0, 1.0, 999.0)));
    }
  } else {
    for (auto& kv : d.instances) {
      if (is_prefer_corridor(d, kv.second)) continue;
      if (!aabb_hits(grid, instance_aabb(d, kv.second), inf)) continue;
      paint_inst(kv.second, inf, 0);
    }
    // Prefer millicost: solid in/out (B-Rep or analytical), not instance AABB.
    for (auto& kv : d.instances) {
      auto* corr = corridor_of(kv.second);
      if (!corr || !corr->prefer) continue;
      uint16_t milli = static_cast<uint16_t>(
          std::clamp(corr->cost_scale * 1000.0, 1.0, 999.0));
      paint_inst(kv.second, 0, milli);
    }
  }
  for (auto& kv : d.runs) {
    if (kv.second.id == ignore_run_id) continue;
    if (kv.second.status != RunStatus::verified && kv.second.status != RunStatus::stale) continue;
    auto sit = d.specs.find(kv.second.spec_id);
    double od2 = sit == d.specs.end() ? 6 : sit->second.od_mm;
    double cpair = pack.clearance(sys, kv.second.sys);
    double inf = r_inflate_mm(spec.od_mm, cpair, pack.safety_eps(cpair)) + od2 / 2.0;
    for (auto& seg : run_segments(d, kv.second.id)) {
      Aabb b;
      b.expand(seg.a);
      b.expand(seg.b);
      if (!capsule_runs) {
        mark_aabb(b, inf);
        continue;
      }
      // A cell is blocked when its bounding sphere reaches the inflated capsule around the segment.
      const Vec3 sd = seg.b - seg.a;
      const double dd = sd.x * sd.x + sd.y * sd.y + sd.z * sd.z;
      const double reach = inf + g.cell * 0.5 * 1.7320508075688772;
      cells_of(b, inf + g.cell, [&](int x, int y, int z) {
        const Vec3 c = g.cell_center(x, y, z);
        const Vec3 ac = c - seg.a;
        double u = dd > 1e-12 ? (ac.x * sd.x + ac.y * sd.y + ac.z * sd.z) / dd : 0.0;
        u = std::max(0.0, std::min(1.0, u));
        if ((c - (seg.a + sd * u)).length() <= reach) g.blocked[static_cast<size_t>(g.idx(x, y, z))] = 1;
      });
    }
  }
  if (pack.wall_band_cells > 0 && pack.wall_milli < 1000) {
    const int B = std::min(pack.wall_band_cells, 3);
    const uint16_t wm = pack.wall_milli;
    const size_t n = g.blocked.size();
    for (size_t i = 0; i < n; ++i) {
      if (!g.blocked[i]) continue;
      int x = static_cast<int>(i % static_cast<size_t>(g.nx));
      int y = static_cast<int>((i / static_cast<size_t>(g.nx)) % static_cast<size_t>(g.ny));
      int z = static_cast<int>(i / static_cast<size_t>(g.nx * g.ny));
      for (int dz = -B; dz <= B; ++dz)
        for (int dy = -B; dy <= B; ++dy)
          for (int dx = -B; dx <= B; ++dx) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            int xx = x + dx, yy = y + dy, zz = z + dz;
            if (!g.in(xx, yy, zz)) continue;
            size_t j = static_cast<size_t>(g.idx(xx, yy, zz));
            if (g.blocked[j]) continue;
            if (wm < g.cost_milli[j]) g.cost_milli[j] = wm;
            if (wm < g.min_cost_milli) g.min_cost_milli = wm;
          }
    }
  }
  return g;
}

}  // namespace obrussa
