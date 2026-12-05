#pragma once
#include "obrussa/document.h"
#include "obrussa/ipc.h"
#include "obrussa/solver.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace obrussa {

struct JournalEntry {
  uint64_t seq = 0;
  std::string cmd_name;
  std::string payload;  // redo op json (not full-document snapshot)
  std::string inverse;  // undo op json (erase/restore/move/pack)
  std::unordered_map<std::string, std::string> brep;  // blobs for restore ops
};

struct JobRec {
  std::string id;
  std::string kind;
  std::string status;
  std::string log;
};

class Session {
 public:
  RulePack pack;
  std::string pack_file;
  Document doc;
  std::vector<JournalEntry> undo_stack;
  std::vector<JournalEntry> redo_stack;
  std::vector<JobRec> jobs;
  std::vector<FailReport> last_fails;
  // R-2 exit ranker in RecommendRun (docs/orders/rl-ranker-order.md). Off by default; SetRanker turns it on.
  bool ranker_on = false;
  // ER-2 (docs/orders/er-tn-fallback-order.md). On: RecommendRun whose default candidates all failed tries the
  // tray net's cheapest portal sequences next. Off by default; BenchCorpus and TrayNetEnum take a payload key.
  bool tn_fallback = false;
  // ER-3 (docs/orders/er-lanes-order.md). With tn_fallback on: how many lane slots either side of the centre the
  // fallback tries (0 = none, the ER-2 behaviour). Above 0 the fallback's grid also blocks an earlier run by its
  // own capsule, not its bounding box. BenchCorpus and TrayNetEnum take the payload key "lanes"; the report then
  // has solver.tn_lane (slot taken), solver.tn_lane_why (code of every failed try) and solver.tn_lane_recheck
  // (the verified runs of a finished scene, each verified again against the whole document).
  int tn_lanes = 0;
  // P-1b (docs/orders/p1b-pnfallback-order.md). On: RecommendRun for a pipe whose default candidates all failed
  // tries the rack network's routes next (pn_routes, best first, each on a different set of racks), each through
  // ingest_solve. Off by default; SetPipeNetFallback turns it on.
  bool pn_fallback = false;

  bool load_pack_file(const std::string& path, std::string* err);
  // Where the pack named `id` lives: beside the pack file this session started on (an install carries its packs together), else the
  // source tree's packs directory.
  std::string pack_path_of(const std::string& id) const;
  CmdOut apply(const std::string& cmd, const Json& payload);
  CmdOut undo();
  CmdOut redo();

  // Typed helpers used by tests.
  CmdOut new_document();
  CmdOut add_box(Vec3 size, Xform xf = {}, const std::string& name = {});
  CmdOut add_cyl(double r, double h, Xform xf = {}, const std::string& name = {});
  CmdOut place_instance(const std::string& body_id, Xform xf, Vec3 size = {80, 80, 80},
                        const std::string& name = {});
  CmdOut measure_dist(const std::string& a, const std::string& b);
  CmdOut clash_query(const std::vector<std::string>& set_a, const std::vector<std::string>& set_b,
                     double clearance);
  CmdOut add_spec(const Spec& s);
  CmdOut define_port(const Port& p);
  // Cable + fillet stores pure r_min arcs. If they do not fit, the polyline is kept and
  // extra.fillet is "none" (Verify then reports C-BEND kink).
  CmdOut sketch_run(const std::string& a_port, const std::string& b_port,
                    const std::string& spec_id, const std::vector<Vec3>& pts,
                    const std::string& group = {}, bool fillet = false);
  CmdOut recommend_run(const std::string& a_port, const std::string& b_port,
                       const std::string& spec_id, uint64_t seed = 0,
                       const std::string& group = {});
  // recommend_run's fallback behind tn_fallback. failed is the default failure; it comes back (stamped with
  // extra.tn_fallback) unless a sequence's via solve passes ingest_solve's check.
  CmdOut tn_fallback_run(const std::string& a_port, const std::string& b_port, const std::string& spec_id,
                         uint64_t seed, const std::string& group, CmdOut failed);
  // The same for a pipe, behind pn_fallback. Stamps extra.pn_fallback: "took" (with pn_fallback_i, the route
  // taken, pn_fallback_n, the routes offered, and pn_fallback_was, the default failure) or "none:<why>".
  CmdOut pn_fallback_run(const std::string& a_port, const std::string& b_port, const std::string& spec_id,
                         uint64_t seed, const std::string& group, CmdOut failed);
  // The refusal that says, before the solver, that no run can be made (clip_unsat, stub_clash); ok when there is
  // none. The IPC RecommendRun uses the same refusal before it starts a worker.
  CmdOut refuse_early(const std::string& a_port, const std::string& b_port,
                      const std::string& spec_id) const;
  CmdOut commit_run(const std::string& run_id);
  CmdOut reverify(const std::string& run_id);
  CmdOut recommend_pick(int index);
  CmdOut score_run(const std::string& run_id);
  CmdOut list_runs();
  CmdOut verify_report(const std::string& run_id);
  CmdOut set_run_group(const std::string& run_id, const std::string& group);
  CmdOut move_instance(const std::string& inst_id, Xform xf);
  CmdOut delete_entity(const std::string& id);
  CmdOut set_corridor(const std::string& body_or_inst, bool prefer, double scale);
  CmdOut ingest_solve(const std::string& a_port, const std::string& b_port,
                      const std::string& spec_id, uint64_t seed, const SolveResult& sr,
                      const std::string& group = {}, const std::string& ranker_id = {});
  // rk: the ranker's pass over the exit choices (solve_candidates). Its solved choice replaces the run
  // about to be committed only when it verifies and scores lower.
  CmdOut accept_candidates(const std::string& a_port, const std::string& b_port,
                           const std::string& spec_id, uint64_t seed,
                           const std::vector<SolveResult>& cands, const std::string& group = {},
                           const RankOut* rk = nullptr);
  // accept_candidates' check of one candidate, on a copy of the document. Records nothing.
  CmdOut verify_candidate(const std::string& a_port, const std::string& b_port,
                          const std::string& spec_id, uint64_t seed, const SolveResult& sr) const;
  // hv→fuel→waste→water→lv_power→lv_signal. jobs: [{a_port,b_port,spec_id,seed}]
  CmdOut recommend_queue(const Json& jobs);
  CmdOut snap_query(Vec3 p, bool on_face = false);
  // gen_ver 1 places the corpus trays as the v1 corpus did; 2 keeps them out of the equipment
  // (docs/orders/rl-split-order.md §1.2). A scene already at out_path is EXISTS unless overwrite.
  CmdOut gen_scene(const std::string& kind, uint64_t seed, const std::string& out_path, int gen_ver = 2,
                   bool overwrite = false);
  // A scene file (format "obrussa-scene" 1, bench/er/*.scene.json) into a .obrussa and a gen "scene" sidecar
  // (docs/orders/er-scene-order.md). Every coordinate comes from the file. An existing out is EXISTS: a
  // rebuilt scene gets new ULIDs, and its snapshots compare by id.
  CmdOut build_scene(const std::string& scene_path, const std::string& out_path);
  // Into the current document: the scene's pack, its named STEP, prefer trays, specs and
  // named ports from demo_ui. step_path empty = temp dir.
  CmdOut load_demo_scene(const std::string& kind, const std::string& step_path = {});
  CmdOut baseline_run(const std::string& a_port, const std::string& b_port, const std::string& spec_id);
  // split "train"/"test" runs only that half's scenes; ranker turns the R-2 ranker on for the run
  // and adds the report's ranker block (docs/orders/rl-ranker-order.md). tn_fallback_on does the same for the
  // ER-2 fallback and its report block; lanes sets tn_lanes for the run (ER-3).
  CmdOut bench_corpus(const std::string& dir, const std::string& split = {}, bool ranker = false,
                      bool tn_fallback_on = false, int lanes = 0);
  // {dir, out, shard, n_shard, scenes?}: the corpus in bench order, and before each RecommendRun every
  // exit choice solved and verified on a copy. One JSON line per pair (docs/orders/rl-env-order.md).
  CmdOut rl_enum(const Json& payload);
  // R-3a (docs/orders/rl-traynet-order.md). {family, seed, n_tray, out, split, overwrite}: a synthetic tray net
  // of primitives (tn_layout) and up to 6 port pairs. A scene already at out is EXISTS unless overwrite.
  CmdOut gen_tray_net(const Json& payload);
  // {dir, out, shard, n_shard, k, pop_cap, base, max_pair, open_tail?, tn_fallback?, lanes?, scenes?}: per pair the k
  // cheapest portal sequences (tn_kshortest, open_tail as given), each via-solved and verified on a copy, then
  // (base) the plain RecommendRun (with the fallback when tn_fallback), whose run is taken back out. Never
  // leaves a run in the document. One JSON line per pair.
  CmdOut tray_net_enum(const Json& payload);
  // {path, out, items:[{pair, seqs:[[edge ids]…]}], base:false}. One scene. Sequences tn_seq_of rejects
  // are bad:PATH or bad:ROOM and are not solved. The solve loop is tray_net_enum's.
  CmdOut tray_net_eval(const Json& payload);
  // {path, out, pairs?:[i…]}. One line per pair: the ported graph, coordinates minus port A.
  CmdOut tray_net_graph(const Json& payload);
  // K-1 (docs/orders/k1-pool-order.md). {path, out, k?, lanes?, pairs?:[i…]}: per sidecar pair the k cheapest portal
  // sequences (open_tail) x the lane slots -lanes..+lanes, each via-solved on the run-free grid and verified alone
  // (verify_candidate). The ones that pass, dropping repeats, are the pool: segments at 17 digits, the
  // C-FILL tables (fill_entries, fill_members per sample step), and the clocks. fill_max replaces the pack's tray fill
  // limit for the pool (and AssignCheck, which reads it back). An existing out is EXISTS.
  CmdOut candidate_pool(const Json& payload);
  // {path, pool, out, pairs:[[new, other]…] | pairs_file | all:true, exact?, groups?:{cand:group}}. Per ordered pair
  // the verdict of run "new" checked against run "other" (verify_run_pair). Tiers 0-2 pass a pair whose runs stay
  // beyond the clearance (whole boxes, segment boxes, capsule pieces); tier 3 fails a pair whose chord capsules
  // overlap by more than their sagittas (C-CLASH, decided without the sweeps); tier 4 is verify_run_pair on a
  // scratch document. exact, a shared redundancy group and a waste or potable run each mean tier 4. Row [new,
  // other, ok, tier, first failing check, seconds].
  CmdOut pairwise_candidates(const Json& payload);
  // {a, b, spec, seed?, group?, segs:[…]}: the segments of a pool candidate as a solver result into
  // ingest_solve, so the verifier alone decides whether they become a verified run.
  CmdOut ingest_candidate(const Json& payload);
  // P-1a {a, b, spec, racks?:[instance id…], seed?, group?}: a pipe through the racks (pipenet.h) into ingest_solve,
  // so the verifier alone decides whether it becomes a verified run. extra.pn holds the network's counts.
  CmdOut pipe_net_route(const Json& payload);
  // {path, pool, out, assigns:[[{c, g?}…]…] | assigns_file}. Per assignment, in a copy of the scene: every candidate in order
  // through ingest_solve, then every accepted run verified again against the whole document. One JSON line.
  CmdOut assign_check(const Json& payload);

  std::string last_path_hash;
  std::vector<SolveResult> last_cands;
  std::string last_cand_a, last_cand_b, last_cand_spec;
  uint64_t last_cand_seed = 0;
  std::string last_cand_run;
  std::string last_cand_group;
  std::string last_cand_ranker;  // ranker_id of the recommend that listed last_cands; empty = ranker off
};

// Measurement only. Never used for a verdict. mode 0=str, 1=st0, 2=stX.
double clip_port_bound_mm(const Document& d, const RulePack& pack, const Spec& spec, Vec3 p,
                          Vec3 ax, int mode);

}  // namespace obrussa
