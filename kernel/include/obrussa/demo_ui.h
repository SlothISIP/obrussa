#pragma once
#include "obrussa/types.h"
#include <string>

namespace obrussa {

// What the app opens for a demo (LoadDemoScene): named ports on real faces, and the prefer
// trays that carry them. kDemoScenes[].ports stays the G11 corpus table and is not used here.
//
// Tray rules the data follows (solver prefer_ride + verifier C-CLIP/C-FILL):
//   - one elongated tray per port pair, long side ≥ 3 × cross side, cross area ≥ πOD²/4 / fill_max
//   - a cable port either points straight at its tray's centreline from D away, with
//     2·OD + 2·r_min < D and D − (tray half-depth) − clip_end short of clip_span, or points
//     along the tray from beyond its end (the tray starting past the 2·OD + r_min stub)
//   - trays of different systems sit at least the pack segregation apart
// Port points sit od/2 + 6 mm off the equipment face so the run's capsule clears it.
struct DemoUiPort {
  const char* name = "";
  double x = 0, y = 0, z = 0, ax = 0, ay = 0, az = 1;
  SystemKind sys = SystemKind::hv;
  double od_mm = 12, r_min_mm = 72;
  const char* solver = "cable";
};
struct DemoUiTray {
  const char* name = "";
  double x0 = 0, y0 = 0, z0 = 0, x1 = 0, y1 = 0, z1 = 0;  // box corners, as DemoBuild::box
};
struct DemoSceneUi {
  const char* kind = "";
  DemoUiPort ports[8]{};
  int nport = 0;
  DemoUiTray trays[6]{};
  int ntray = 0;
};

const DemoSceneUi* find_demo_ui(const std::string& kind);

}  // namespace obrussa
