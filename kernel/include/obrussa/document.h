#pragma once
#include "obrussa/rule_pack.h"
#include "obrussa/types.h"
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace obrussa {

struct Document {
  int schema_ver = kSchemaVer;
  std::string units = "mm";
  std::string rule_pack_id;
  std::string rule_pack_hash;
  std::string created;  // ISO-8601, persist in meta + json
  uint64_t journal_seq = 0;
  std::unordered_map<std::string, SolidBody> bodies;
  std::unordered_map<std::string, Instance> instances;
  std::unordered_map<std::string, Port> ports;
  std::unordered_map<std::string, Spec> specs;
  std::unordered_map<std::string, Run> runs;
  std::unordered_map<std::string, Segment> segments;
  std::unordered_map<std::string, Corridor> corridors;
  std::unordered_map<std::string, TessMesh> tess;  // id → mesh cache
  std::unordered_map<std::string, std::string> brep;  // body or run id → BRep ASCII, not in to_json

  Json to_json() const;
  static Document from_json(const Json& j, std::string* err);
};

// TES1 LE: u32 magic, u32 count, then per mesh: id, xyz, nrm, idx, color[3].
void tess_map_to_bin(const std::unordered_map<std::string, TessMesh>& tess, std::string* out);
bool tess_map_from_bin(Document* d, std::string_view bytes, std::string* err);

Vec3 port_world_p(const Document& d, const Port& p);
Vec3 port_world_axis(const Document& d, const Port& p);
Aabb instance_aabb(const Document& d, const Instance& inst);
// The transform that takes a body's stored BRep to where an instance with placement inst_xf puts it. A
// primitive's BRep is built at the origin: inst_xf. An imported BRep is stored where the STEP file put it and
// its first instance sits at the box centre: identity until brep_at is pinned, then inst_xf * inverse(brep_at).
// Inspection (BRep) and display mesh both use it (Round IM).
Xform body_shape_xform(const SolidBody& b, const Xform& inst_xf);
// Before an imported body's one instance moves or a second instance of it is placed, records that instance's
// placement as brep_at. A primitive, a body already pinned, or a body with zero or several instances is left
// as it is. Returns true when it pinned.
bool pin_import_placement(Document* d, const std::string& body_id);
bool is_prefer_corridor(const Document& d, const Instance& inst);
// Ports no run uses, paired per system in queue-rank then id order (a, b). Waste pairs put the
// higher port first: the solver only descends from a to b.
std::vector<std::pair<std::string, std::string>> open_port_pairs(const Document& d);
std::vector<Segment> run_segments(const Document& d, const std::string& run_id);
std::string segs_hash(const std::vector<Segment>& segs);
std::string path_hash(const Document& d, const std::string& run_id);

}  // namespace obrussa
