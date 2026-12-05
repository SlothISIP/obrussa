#pragma once
#include "obrussa/document.h"
#include <string>
#include <vector>

namespace obrussa {

struct ConstructPath {
  std::vector<Vec3> pts;       // the point sequence given to fit_pure_arc
  std::vector<Segment> segs;   // the output of fit_pure_arc
  std::string kind;            // "same" | "hop" | "lane"
  double L = 0;                // path_true_length_mm(segs)
  double clip = 0;             // clip_unsupported_mm(doc, pack, spec, segs)
  double clip_true = 0;        // clip_unsupported_true_mm(doc, pack, spec, segs)
  double clear = 1e300;        // min over Q, seg of seg_true_aabb_dist(seg, box) − rad. 1e300 when Q is empty
};

struct ConstructResult {
  std::vector<ConstructPath> finals;  // ≤ 8, in walk order
  std::string why;                    // "" when there are finals
  int n_entry_a = 0, n_entry_b = 0, n_cand = 0;
  // Tier 2 (V-c): when the centre line gives no final, the same entry is searched again on the 5×5 lanes of the
  // island's cross-section. The kind of those finals is "lane". The four fields above keep tier 1's values.
  bool lane_ran = false;
  std::string lane_why;               // the reason when tier 2 has no final either
  int n_lane_a = 0, n_lane_b = 0, n_lane_cand = 0;
};

// Builds port a → b over the islands. It does not change the document and gives no verdict (the caller verifies).
ConstructResult construct_entry(const Document& d, const RulePack& pack, const Port& a, const Port& b,
                                const Spec& spec);

}  // namespace obrussa
