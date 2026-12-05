#pragma once
#include "obrussa/document.h"
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace obrussa {

struct ImportResult {
  bool ok = true;
  std::vector<FailReport> fails;
  std::vector<std::string> body_ids;
  std::vector<std::string> instance_ids;
  int n_face = 0;
};

bool occ_available();
ImportResult import_step(Document* d, const std::string& path, const RulePack& pack);
// Live-import sentinel → ASCII/Bin BRep for sqlite. Identity if already persisted.
std::string persist_brep_blob(const std::string& blob);
void persist_doc_breps(Document* d);
void release_live_breps();
TessMesh tessellate_body(const Document& d, const SolidBody& body, const Instance& inst,
                         double deflection_mm);
TessMesh tessellate_brep_id(const Document& d, const std::string& id, double deflection_mm);
void rebuild_display_tess(Document* d, const RulePack& pack, bool replace_existing = true);
void ensure_display_tess(Document* d, const RulePack& pack);
inline void refresh_tess_from_brep(Document* d, const RulePack& pack) {
  rebuild_display_tess(d, pack, true);
}
inline constexpr double kTessAngleRad = 0.35;  // spec ~20°
double extrema_timeout_s();
void set_extrema_timeout_s(double s);
bool write_box_step(const std::string& path, Vec3 size, std::string* err);
// Generated compartment STEP (grid + cyls + holed bulkhead). Target ~50k B-Rep faces.
// Bulkhead [0, kCompartmentWallX] × [0, kCompartmentWallYZ]², +X hole r=kCompartmentHoleR at YZ mid.
inline constexpr double kCompartmentWallX = 50;
inline constexpr double kCompartmentWallYZ = 180;
inline constexpr double kCompartmentHoleR = 40;
// 22×20×19 ≈ 50k faces. 16³ was the old importer's 15s ceiling, not spec success.
inline constexpr int kG10GridNx = 22;
inline constexpr int kG10GridNy = 20;
inline constexpr int kG10GridNz = 19;
inline constexpr int kG10FaceMin = 50000;
bool write_compound_step(const std::string& path, std::string* err);
// Generated ship-slice dollhouse (ER + alley + MSB + cabins). Not a real ship.
// Aisle y=kDemoAisleY. Full-YZ plates are split so occupancy AABB stays off the run.
inline constexpr double kDemoLx = 3200;       // engine room length
inline constexpr double kDemoShipX = 8000;
inline constexpr double kDemoLy = 2400;
inline constexpr double kDemoLz = 1800;
inline constexpr double kDemoWall = 40;
inline constexpr double kDemoAisleY = 1100;
inline constexpr double kDemoHoleZ = 700;
inline constexpr double kDemoHoleR = 90;
inline constexpr double kDemoOpenY0 = 700, kDemoOpenY1 = 1500, kDemoOpenZ1 = 1200;
inline constexpr double kDemoHvEngX = 900, kDemoHvEngY = 820, kDemoHvEngZ = 520;
inline constexpr double kDemoHvEngAx = 0, kDemoHvEngAy = 1, kDemoHvEngAz = 0;
inline constexpr double kDemoHvOutX = -100, kDemoHvOutY = kDemoAisleY, kDemoHvOutZ = kDemoHoleZ;
inline constexpr double kDemoHvOutAx = 1, kDemoHvOutAy = 0, kDemoHvOutAz = 0;
inline constexpr double kDemoHvMsbX = 4660, kDemoHvMsbY = kDemoAisleY, kDemoHvMsbZ = kDemoHoleZ;
inline constexpr double kDemoHvMsbAx = -1, kDemoHvMsbAy = 0, kDemoHvMsbAz = 0;
inline constexpr double kDemoWatTankX = 1080, kDemoWatTankY = 1750, kDemoWatTankZ = 400;
inline constexpr double kDemoWatPumpX = 1470, kDemoWatPumpY = 1750, kDemoWatPumpZ = 180;
inline constexpr double kDemoLvEngX = 1680, kDemoLvEngY = 430, kDemoLvEngZ = 280;
inline constexpr double kDemoLvMsbX = 4960, kDemoLvMsbY = 1700, kDemoLvMsbZ = 400;
inline constexpr double kDemoFuelTankX = 2120, kDemoFuelTankY = 2210, kDemoFuelTankZ = 280;
inline constexpr double kDemoFuelEngX = 1400, kDemoFuelEngY = 820, kDemoFuelEngZ = 200;
bool write_demo_compartment_step(const std::string& path, std::string* err, bool ui = false);
// One generated dollhouse at a time. kind "demo" is the ER slice. Not real ships/cars/buildings.
struct DemoPortSpec {
  double x = 0, y = 0, z = 0, ax = 1, ay = 0, az = 0;
  SystemKind sys = SystemKind::hv;
  double od_mm = 12;
  double r_min_mm = 48;
  const char* solver = "cable";
};
struct DemoScene {
  const char* kind = "";
  const char* pack_id = "marine.v1";
  const char* group = "";
  const char* title = "";
  const char* hint = "";
  float yaw = 0.9f, pitch = 0.4f, dist = 4000.f;
  float tx = 1000.f, ty = 800.f, tz = 400.f;
  DemoPortSpec ports[8]{};
  int nport = 0;
};
inline const DemoScene kDemoScenes[] = {
    {"demo", "marine.v1", "Ship", "Machinery space slice",
     "A generated hull slice (machinery space, corridor, switchboard room, accommodation). Not the STEP of a real ship. Press Recommend all.",
     0.92f, 0.38f, 9200.f, 4000.f, 1200.f, 450.f,
     {{kDemoHvEngX, kDemoHvEngY, kDemoHvEngZ, kDemoHvEngAx, kDemoHvEngAy, kDemoHvEngAz, SystemKind::hv, 24,
       204, "cable"},
      {kDemoHvMsbX, kDemoHvMsbY, kDemoHvMsbZ, kDemoHvMsbAx, kDemoHvMsbAy, kDemoHvMsbAz, SystemKind::hv, 24,
       204, "cable"},
      {kDemoFuelTankX, kDemoFuelTankY, kDemoFuelTankZ, 1, 0, 0, SystemKind::fuel, 32, 64, "pipe"},
      {kDemoFuelEngX, kDemoFuelEngY, kDemoFuelEngZ, 0, 1, 0, SystemKind::fuel, 32, 64, "pipe"},
      {kDemoWatTankX, kDemoWatTankY, kDemoWatTankZ, 1, 0, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {kDemoWatPumpX, kDemoWatPumpY, kDemoWatPumpZ, -1, 0, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {kDemoLvEngX, kDemoLvEngY, kDemoLvEngZ, 1, 0, 0, SystemKind::lv_signal, 12, 72, "cable"},
      {kDemoLvMsbX, kDemoLvMsbY, kDemoLvMsbZ, -1, 0, 0, SystemKind::lv_signal, 12, 72, "cable"}},
     8},
    {"ship_tanker", "marine.v1", "Ship", "Tanker pump room",
     "A generated tanker pump room. Not a real ship. Press Recommend all.",
     0.85f, 0.35f, 6200.f, 2200.f, 1100.f, 500.f,
     {{400, 620, 300, 0, 1, 0, SystemKind::fuel, 32, 64, "pipe"},
      {400, 1740, 300, 0, -1, 0, SystemKind::fuel, 32, 64, "pipe"},
      {2000, 620, 250, 0, 1, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {2000, 1740, 250, 0, -1, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {3800, 1100, 500, 1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {4300, 1100, 500, -1, 0, 0, SystemKind::hv, 24, 192, "cable"}},
     6},
    {"ship_ferry", "marine.v1", "Ship", "Ferry accommodation",
     "A generated ferry accommodation. Not a real ship. Press Recommend all.",
     0.9f, 0.4f, 7000.f, 2800.f, 1100.f, 500.f,
     {{920, 1780, 350, 1, 0, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {1380, 1780, 180, -1, 0, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {900, 1100, 400, 1, 0, 0, SystemKind::lv_signal, 12, 72, "cable"},
      {2600, 1100, 400, -1, 0, 0, SystemKind::lv_signal, 12, 72, "cable"}},
     4},
    {"ship_workboat", "marine.v1", "Ship", "Workboat machinery",
     "A generated workboat machinery space. Not a real ship. Press Recommend all.",
     0.95f, 0.42f, 3800.f, 1200.f, 800.f, 400.f,
     {{500, 820, 350, 0, 1, 0, SystemKind::hv, 24, 192, "cable"},
      {1900, 820, 350, -1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {400, 1290, 180, 0, -1, 0, SystemKind::fuel, 32, 64, "pipe"},
      {500, 800, 180, 0, 1, 0, SystemKind::fuel, 32, 64, "pipe"}},
     4},
    {"ship_naval", "marine.v1", "Ship", "Naval combat compartment",
     "A generated naval compartment. Not a real ship. Press Recommend all.",
     0.88f, 0.36f, 4800.f, 1600.f, 900.f, 450.f,
     {{600, 820, 400, 1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {2580, 900, 400, -1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {400, 1600, 250, 1, 0, 0, SystemKind::lv_signal, 12, 72, "cable"},
      {1400, 1600, 250, -1, 0, 0, SystemKind::lv_signal, 12, 72, "cable"}},
     4},
    {"car_sedan", "automotive.v1", "Vehicle", "Sedan engine bay",
     "A generated sedan engine bay. Not a real car. Press Recommend all.",
     0.7f, 0.45f, 2800.f, 900.f, 750.f, 250.f,
     {{240, 150, 100, 1, 0, 0, SystemKind::hv, 20, 160, "cable"},
      {1500, 150, 100, -1, 0, 0, SystemKind::hv, 20, 160, "cable"},
      {900, 200, 150, 0, 1, 0, SystemKind::lv_signal, 8, 40, "cable"},
      {900, 1180, 150, 0, -1, 0, SystemKind::lv_signal, 8, 40, "cable"}},
     4},
    {"car_ev", "automotive.v1", "Vehicle", "EV battery",
     "A generated EV skateboard. Not a real car. Press Recommend all.",
     0.75f, 0.4f, 5200.f, 2000.f, 900.f, 200.f,
     {{3600, 160, 110, -1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {400, 160, 110, 1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {2200, 1640, 110, -1, 0, 0, SystemKind::lv_signal, 8, 40, "cable"},
      {1800, 1640, 110, 1, 0, 0, SystemKind::lv_signal, 8, 40, "cable"}},
     4},
    {"car_truck", "automotive.v1", "Vehicle", "Truck chassis",
     "A generated truck chassis. Not a real vehicle. Press Recommend all.",
     0.8f, 0.35f, 7000.f, 2500.f, 1100.f, 400.f,
     {{3200, 420, 220, 0, 1, 0, SystemKind::fuel, 32, 64, "pipe"},
      {900, 680, 220, 0, -1, 0, SystemKind::fuel, 32, 64, "pipe"},
      {400, 1100, 500, 1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {1600, 1100, 500, -1, 0, 0, SystemKind::hv, 24, 192, "cable"}},
     4},
    {"car_bus", "automotive.v1", "Vehicle", "Bus rear engine",
     "A generated bus. Not a real vehicle. The HV runs toward the ceiling. Press Recommend all.",
     0.85f, 0.32f, 8500.f, 3500.f, 1250.f, 900.f,
     {{6820, 1250, 2100, -1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {180, 1250, 2100, 1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {1200, 600, 400, 0, 1, 0, SystemKind::lv_signal, 12, 72, "cable"},
      {1200, 1900, 400, 0, -1, 0, SystemKind::lv_signal, 12, 72, "cable"}},
     4},
    {"bld_house", "marine.v1", "Building", "House utility room",
     "A generated house utility room. Not a real building. Press Recommend all.",
     0.9f, 0.4f, 5200.f, 1800.f, 1500.f, 600.f,
     {{500, 500, 400, 1, 0, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {1400, 500, 220, -1, 0, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {800, 400, 400, 0, 1, 0, SystemKind::water_waste, 50, 80, "pipe"},
      {800, 2060, 360, 0, -1, 0, SystemKind::water_waste, 50, 80, "pipe"},
      {300, 2800, 1400, 1, 0, 0, SystemKind::lv_power, 16, 64, "cable"},
      {1800, 2800, 1400, -1, 0, 0, SystemKind::lv_power, 16, 64, "cable"}},
     6},
    {"bld_apt", "marine.v1", "Building", "Apartment pipe shaft",
     "A generated apartment shaft. Not a real building. The waste water runs vertically. Press Recommend all.",
     1.1f, 0.2f, 7000.f, 750.f, 750.f, 2500.f,
     {{560, 500, 4200, 0, 0, -1, SystemKind::water_waste, 50, 80, "pipe"},
      {560, 500, 400, 0, 0, 1, SystemKind::water_waste, 50, 80, "pipe"},
      {900, 400, 800, 0, 1, 0, SystemKind::water_potable, 25, 50, "pipe"},
      {900, 1100, 800, 0, -1, 0, SystemKind::water_potable, 25, 50, "pipe"}},
     4},
    {"bld_factory", "automotive.v1", "Building", "Factory power",
     "A generated factory power room. Not a real building. Press Recommend all.",
     0.85f, 0.38f, 7000.f, 2200.f, 1800.f, 700.f,
     {{400, 1800, 400, 1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {2800, 1800, 400, -1, 0, 0, SystemKind::hv, 24, 192, "cable"},
      {600, 400, 300, 0, 1, 0, SystemKind::air, 40, 60, "pipe"},
      {600, 2200, 300, 0, -1, 0, SystemKind::air, 40, 60, "pipe"}},
     4},
    {"bld_office", "automotive.v1", "Building", "Office ceiling",
     "A generated office ceiling. Not a real building. Press Recommend all.",
     0.9f, 0.5f, 6500.f, 2400.f, 1800.f, 1400.f,
     {{180, 1900, 2300, 1, 0, 0, SystemKind::lv_signal, 12, 72, "cable"},
      {4620, 1900, 2300, -1, 0, 0, SystemKind::lv_signal, 12, 72, "cable"},
      {180, 400, 2300, 1, 0, 0, SystemKind::lv_power, 16, 64, "cable"},
      {4620, 400, 2300, -1, 0, 0, SystemKind::lv_power, 16, 64, "cable"}},
     4},
};
inline int demo_scene_count() {
  return static_cast<int>(sizeof(kDemoScenes) / sizeof(kDemoScenes[0]));
}
inline const DemoScene& demo_scene_at(int i) {
  if (i < 0 || i >= demo_scene_count()) return kDemoScenes[0];
  return kDemoScenes[static_cast<size_t>(i)];
}
inline const DemoScene* find_demo_scene(const char* kind) {
  if (!kind) return nullptr;
  for (int i = 0; i < demo_scene_count(); ++i)
    if (std::strcmp(kDemoScenes[i].kind, kind) == 0) return &kDemoScenes[i];
  return nullptr;
}
// ui=false: the G11 corpus (plain STEP, shake_demo by seed) — its geometry must not change.
// ui=true: the scene the app opens — named, coloured XCAF STEP, upright wheels, no shake.
bool write_demo_scene_step(const std::string& path, const std::string& kind, std::string* err,
                          uint64_t seed = 0, bool ui = false);
int count_brep_faces(const std::string& blob);
int count_doc_faces(const Document& d);
// Scale stored B-Rep about origin. Identity if k≈1. False if the blob does not read.
bool scale_brep_blob(std::string* blob, double k);
// One solid: box [0, kHoledBoxLen] × [0, kHoledBoxWid]² minus +X cylinder r=kHoledBoxHoleR at YZ mid.
inline constexpr double kHoledBoxLen = 300;
inline constexpr double kHoledBoxWid = 120;
inline constexpr double kHoledBoxHoleR = 40;
bool write_holed_box_step(const std::string& path, std::string* err);
std::string box_brep_local(Vec3 size);  // centered at origin; empty if no OCCT
std::string cyl_brep_local(double r, double h);  // +Z, centered; empty if no OCCT

struct SweepResult {
  bool ok = false;
  std::string code;
  std::string brep;
};
SweepResult sweep_run_solid(const std::vector<Segment>& segs, double od_mm);
bool brep_has_geom_torus(const std::string& blob);
bool brep_has_torus(const std::string& blob);

// Centerline-capsule vs stored BRep. ok=false if extrema did not run (fail-closed).
struct CapsuleBrepDist {
  bool ok = false;
  bool timed_out = false;
  double surface_mm = 0;  // Value() − radius; InnerSolution → −radius
};
CapsuleBrepDist capsule_brep_dist(const Document& d, const Instance& inst, Vec3 a, Vec3 b,
                                  double radius_mm);

// Solid/compound vs solid. inner → penetration. mm is BRepExtrema Value (surface).
struct BrepBrepDist {
  bool ok = false;
  bool timed_out = false;
  bool inner = false;
  double mm = 0;
};
BrepBrepDist brep_brep_dist(const Document& d, const std::string& id_a, const std::string& id_b);
BrepBrepDist brep_inst_dist(const Document& d, const std::string& shape_id, const Instance& inst);
BrepBrepDist inst_inst_dist(const Document& d, const Instance& a, const Instance& b);
bool brep_contains_point(const Document& d, const Instance& inst, Vec3 p);
// A world-frame solid that is exactly an axis-aligned box or a full cylinder on a world axis, read
// off its faces (DemoBuild::box, cyl_x/y/z). kind 0: any other solid, or no BRep.
struct AxisSolid {
  int kind = 0;   // 0 other, 1 box, 2 cylinder
  Aabb box;       // box: the solid; cylinder: its axial range and the square around its disc
  int axis = -1;  // cylinder axis
  double r = 0;   // cylinder radius
  Vec3 c;         // cylinder: a point on the axis
};
AxisSolid brep_axis_solid(const Document& d, const Instance& inst);
// Occupancy cells: BRepClass3d IN/ON at cell centers, then Chebyshev inflate.
struct Occupancy;
bool paint_occupancy_brep(const Document& d, const Instance& inst, Occupancy* g, double inflate,
                          uint16_t cheap_milli);
// Closed cavity (outer box minus inner box, no opening). Tess flood treats the void as solid.
inline constexpr double kCavityOuter = 80;
inline constexpr double kCavityInner = 40;
inline constexpr double kCavityPad = 20;
bool write_cavity_box_step(const std::string& path, std::string* err);

}  // namespace obrussa
