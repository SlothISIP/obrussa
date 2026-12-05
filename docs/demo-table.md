# Whole-ship assignment: comparison tables by scale, and the claims

These are numbers on virtual ships (assembled from public dimensions, not validated on a real ship), and every signature is written by the physical verifier. A cell is one assignment problem of one ship. The cells were built once outside the repository and frozen, and the manifests that record their hashes are in `rl/data/`. The experiment names (M-0b, N-4 and so on) are the same as the file names in `scripts/` and `rl/data/`.

## 1. In one paragraph

> In the multi-system assignment on a virtual ship (power, signal, fresh water, waste water, fuel), **exact optimisation (CP-SAT)** on the candidate pool is within 2 % of the best known at 25 – 250 runs, and at 500 runs and above **the non-learned LNS ladder (B2; B4 at 500 runs)** goes far beyond the best baseline with a single thread in about 50 s (M-3a: 274.0 → 300.0). On one 1000-run cell B2 reaches 99.0 % of the best known in 100 s (446.67 against 451). In the assignments that the kernel checked (a few cells of Tables B and C), every item was accepted, with 0 failures when every run was verified again and 0 disagreements with the surrogate evaluator. **There is no claim for reinforcement learning (RL).** **Learning at the generation step (the generator OM-L, guided by a learned model of pair verdicts; it is supervised learning, not RL) has a claim at 100 runs**: with the same budget it lays more runs than the per-cell best of ten non-learned generators, +17 runs on 10 new cells (1.68 %, lower bound 0.98 %) and +15 runs on 12 cells of three unseen families (1.20 %, lower bound 0.40 %), on the surrogate evaluator. This generator is the "generate" step of the demo path (Table D, demonstration 2).

## 2. Table A: baselines (M-0b; the same candidate pool and the same budget)

- Pool: the lane pool (k 4, 2 lanes, window 1500, waste slope) and the table of near pairs. Cells: families f1–f5 × dev seeds 9–11 (25 runs 15 cells, 100 runs 10, 250 runs 5, 500 runs 3). Budget: the number of runs × 0.1 s, single thread. A value is the mean number of assigned runs per cell, and the gap to BK is in parentheses. **BK = the best of CP-SAT with 8 threads and a long time** (a proven optimum at 25, 100 and 250 runs; no proof at 500 runs, where the budget gap is 5 times or more).
- Column generation is run only up to 60 runs (it has no time cut). H is the best of mk, mrv and mkw per cell. "Over budget" counts the times some methods, such as swap and hrest, exceeded the budget (the BK method excluded); it was judged by the clock as it was before a later speed repair. The quality of the solutions is the same before and after the repair.
- The driver is `scripts/m0b_run.py`.

| Runs | Cells | Greedy (queue order) | Random order | H (fewest kills) | PathFinder | Column generation | swap | CP-SAT 1 thread | BK | Over budget | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 | 15 | 15.33 (18.7 %) | 18.47 (2.1 %) | 18.67 (1.1 %) | 18.80 (0.4 %) | 15.93 (15.5 %) | 18.87 (0.0 %) | 18.87 (0.0 %) | **18.87** | 0 | 0 |
| 100 | 10 | 51.90 (25.3 %) | 62.30 (10.4 %) | 67.10 (3.5 %) | 65.50 (5.8 %) | — | 69.40 (0.1 %) | 69.20 (0.4 %) | **69.50** | 0 | 0 |
| 250 | 5 | 118.00 (28.8 %) | 138.40 (16.5 %) | 152.20 (8.2 %) | 143.80 (13.3 %) | — | 156.00 (5.9 %) | 162.80 (1.8 %) | **165.80** | 0 | 0 |
| 500 | 3 | 232.00 (25.6 %) | 241.00 (22.7 %) | 263.67 (15.4 %) | 252.67 (18.9 %) | — | 273.67 (12.2 %) | 264.00 (15.3 %) | **311.67** | 2 | 0 |

Reading: as the scale grows, the gaps of plain greedy and of random order grow (25 runs 19 % → 250 runs 29 %). Up to 250 runs, CP-SAT with 1 thread is within 2 % of BK, and at 25 runs every cell is optimal. At 500 runs swap (273.67) is the best baseline and is 12 % away from BK (311.67); this is the **budget gap** between 8 threads at about 250 s and a single thread at about 50 s.

## 3. Table B: the ladder at 500 runs and above (no learning)

Each row has its own set of cells (the cells differ, so rows are not added together). All are single-thread, with about 50 s of wall clock (500 runs) or 100 s of CPU (1000 runs). B0 = exact LNS (start from mk; solve k random neighbourhoods again with single-thread CP-SAT), B1 = a fast sub-model, B2 = B1 + choosing the neighbourhood by cover count, B4 = B2 + a hand-made potential that separates tied solutions (`frag`).

| Experiment | Cells | Result | Verdict |
|---|---|---|---|
| M-3a (`scripts/m3_run.py`) | 3 cells of 500 runs (seed 10) | best baseline 274.0 → LNS 300.0; gap to the best known 28.67 → 5.67 | G1b′ passes at 500 runs and fails at 250 runs |
| M-3b (`scripts/m3b_run.py`) | 6 cells of 500 runs (seeds 8 and 11) | B0 306.17 → B1 308.11 → B2 309.44; learned L 309.94 | B2 − B0 +3.28 (lower bound +2.33). **L − B2 +0.50, lower bound −0.11: G3b″ fails** |
| M-3d (`scripts/m3d_run.py`) | 12 cells of 500 runs (seeds 12–15) | B2 312.56, B3 312.19 | B3 − B2 −0.36: G3e fails |
| M-3e (`scripts/m3e_run.py`) | 12 cells of 500 runs (seeds 16–19) | B2 311.06 → **B4 311.86** | **B4 − B2 +0.81 (lower bound +0.25): G3f passes**; the kernel accepted all 619 items of the B2 and B4 assignments, with 0 disagreements |
| M-3f·g (`scripts/m3f_headroom.py`, `scripts/m3g_bk.py`) | 1 cell of 1000 runs (975 runs) | queue 330 · mk 409 · PathFinder 415 · B2 446.67 (CPU 100 s) and 449.33 (500 s) · B4 445.67 and 448.00 | best known 451 (CP-SAT with 8 workers, 3,000 s). On this cell B4 is below B2 (−1.00): **adopting B4 is a conclusion for the 500-run scale** |

Short budgets: at 1000 runs mk took 33.6 s, of which 31.6 s was `legalize` checking everything again at every iteration. With incremental updates the same solution is made in 2.4 s. On top of that, B2 reaches 437.7 in 12 s (gap 2.9 %) and 441.7 in 22 s (2.1 %).

## 4. Table C: the RL agent (M-2, an assignment policy and value GNN + deterministic PUCT)

| Cells | Agent | Compared with | Verdict |
|---|---|---|---|
| validation, 25 runs (seeds 6–7, training families) | 17.90, 0.56 % from BK | mk 1.11 %, hrest 0.56 % | G3a (Y 5 %) holds. The baselines hold it too, so it is not learning's share |
| validation, 100 runs | 62.90, 4.55 % from BK | mk 6.22 % (does not hold), hrest 3.95 %, swap 1.52 % | G3a holds. `beats_mk` lower bound +0.10 (at the edge), `beats_hrest` lower bound −1.10 |
| dev, 250 runs | every cell below B\* (−13.20) | | G3b does not hold |
| dev, 500 runs | S 8 −4.00, S 4 +5.33 (lower bound −9.67) | | G3b does not hold |

The later learning attempts (M-3b a neighbourhood scorer, M-3c an offline gate, M-3d features from partial solves, M-3e three forms of a learned potential) all failed to beat the non-learned control, and the headroom measurements at two scales (M-3f at 500 and 1000 runs, M-3g the gap to the best known) showed no share for learning above B2 and B4 that could be certified. The gap in the short-budget range turned out to be a speed defect and was fixed. The code is `rl/as_*.py` and `scripts/as_ei.py`.

## 5. What is claimed and what is not

**Claimed**
1. Every signed run passes the physical verifier (a run that does not pass the verifier is not committed; corpus `illegal 0`). The assignments of the ladder and of the baselines are chosen with the surrogate evaluator, and **the kernel check was done on some of the cells only**: M-0b 26 cells with 2,256 items and `f5-n500-s9` with 568 items, M-3b 625 items, M-3e 619 items, N-4 168 items, N-5 149 items, N-6 158 items; all accepted, 0 failures on re-verification, 0 disagreements with the surrogate evaluator.
2. Exact optimisation is within 2 % of the best known at 25 – 250 runs; the non-learned LNS ladder is far better than the best baseline at 500 runs (+26 runs, M-3a); the gains of the ladder's steps are those with a lower bound > 0 in Table B.
3. On one 1000-run cell B2 reaches 99.0 % of the best known.
4. Learning at the generation step (N-4 and N-5, Table D): on 100-run cells, OM-L with the same budget (2b\* new candidates) lays more runs than the per-cell best of ten non-learned generators (10 new cells +1.68 %, lower bound 0.98 %; 12 cells of the unseen families f6–f8 +1.20 %, lower bound 0.40 %). That share is above two non-learned controls, the kind table OM-K and the hand rule OM-A (attribution lower bounds 1.20 % and 1.04 %). It is supervised learning, not RL.

**There is no RL claim** (the summary is `docs/rl-summary.md`).
- The learning gates were not passed, so no gain from learning is claimed.
- Generation and planning steps: GNN + PUCT + expert iteration, labels from playing each decision to the end, and an evolution strategy (ES) that selects by the episode sum were tried. They were better than the starting policy or random, but none crossed the threshold above the strong opponents (OM-L and the non-learned planners). The non-learned measurements made in between showed that the oracle headroom is around 1 % at every scale.
- Assignment step (M-2 and M-3): the gates G3b, G3b″, G-off, G-L3, G3e, G-H and G-B were not passed. G3a held, but the baselines (hrest, swap) held it too, so it could not be attributed to learning. What is left for learning to aim at after the speed repair is the small gap above B2 and B4 (0.5 % at 500 runs, about 1 % at 1000 runs), which is not large.

**Not said:** validation on a real ship; that a result can be built; that it is better than what a person draws; that generation learning also wins at 25, 250 and 500 runs (at 25 runs the non-learned P headroom was below the threshold, so there was no learning experiment; 250 runs was measured in N-7 and N-8 but the learning claim failed; at 500 runs one ES generation of the planning policy did not pass its gate); a time gain from generation learning; the held-out agreement rate of the LLM window (**not measured**); that every rule number has a source (`marine.dnv.v1` has a clause tag on only 9 of 86, and 66 are unconfirmed).

## 6. Limits

The number of cells is small (25 runs 15, 100 runs 10, 250 runs 5, 500 runs 3, 1000 runs 1). The 500-run verdicts are on the surrogate evaluator, and the kernel check was done once per cell. The budget gap between a single thread at about 50 s and 8 threads at about 250 – 1000 s makes the BK gap at 500 runs and above. Every ship is virtual, and the families f1–f8 come from the same generator. Tables A and B compare on the same candidate pool, before any learning; if the candidate pool itself (k, lanes, window) changes, the numbers change. Table D is on 22 cells of 100 runs (10 new, 12 held-out) and one demo cell; its verdicts are on the surrogate evaluator, and the kernel check is one cell per experiment. The cost comparison is a ratio of kernel time (no wall-clock claim).

## 7. Demonstration: an assignment becomes a document and opens in the UI

For the 100-run cell `f1-n100-s10` (105 run pairs), the CP-SAT/B\* assignment (swap, 73 runs) and the queue greedy assignment (57 runs) were realised by feeding them to a kernel server one at a time with `IngestCandidate`, and saved as `.obrussa` (`scripts/z_demo_realize.py`). There were **0 refusals**, and when the saved files were opened again with a fresh kernel and every run was verified against the whole document, **73/73 and 57/57 passed**. Opened in the UI, the status reads runs 73 · verified 73 · stale 0 · failed 0 (57 for the queue) and the check result is "all passed"
(`docs/demo/f1-n100-s10.swap.png` and `.queue.png`; the numbers are in `docs/demo/*.json`). On the same 105 run pairs the assignments differ, 73 against 57: total length 1,726.9 m against 1,108.8 m, bends 647 against 454.

Three defects that this demonstration exposed, and what was fixed:
(1) Saving cut coordinates to 6 significant digits, so runs placed from the candidate pool did not pass the verifier when the file was opened again (10 of 10 and 9 of 10 failed). `dump_json` now writes every number in its shortest round-trip form (the journal, undo/redo, IPC and the UI's copy included: the defect in which undo restored a moved coordinate to 6 digits had the same root).
(2) In a UI started with another rule pack, every run of an opened ship document was shown as stale. Staleness is now judged by the hash of the pack that the file names.
(3) The rule pack combo box of the UI had no `marine.dnv.v1`. It was added, and a pack that is not in the list is shown by its name.
After the fixes the numbers above (73/73 and 57/57) were measured again, and with the same code as the path a person takes through File > Open in the UI, without the `--pack` workaround, both documents are verified.

## 8. Table D: the generation step (N-1 – N-8)

These are the rows after the place of learning was moved from "choosing" to "deciding which candidates to build". An action is the ID of a slot that the kernel enumerated (pair, corridor sequence, lane, layer or height lane), and the coordinates are made by the kernel's lane construction. The budget is the number of new candidates built, and 2b\* is twice the oracle's budget. A value is the number of runs laid, read with the surrogate evaluator (CP-SAT on the table of pair verdicts). The first three rows are measurements without learning.

| Experiment | Cells | Learning | What was measured | Result | Verdict |
|---|---|---|---|---|---|
| N-1 (`scripts/n1_arms.py`) | 25 dev cells (25 runs 15, 100 runs 10) | none | the ceiling raised by the union pool u1 of the new slots (cable layer ±1, pipe height lane ±1, lane ±3), and the headroom that non-learned generation rules leave at 2b\* | ceiling ALL\* − B +33 runs (8.33 %) and +102 runs (10.06 %); the strongest rule T4 leaves 11 runs (2.78 %) and 53 runs (5.23 %) | G-N1 and G-N2 pass |
| N-2 (`scripts/n2_gen.py`) | the same 25 cells | none | three strong opponents with the same information and the same budget (PathFinder, column generation, an optimistic master problem) | they close only the headroom outside P (25 runs 3 → 1, 100 runs 27 → 19); the headroom of the pipe height lanes (P) stays (8 and 26) | G-N3 passes, G-N3z fails |
| N-3 (`scripts/n3_geo.py`) | the same 25 cells | none | PF-G, CG-G and OM-G: the three opponents given a geometric verdict for the pairs whose paths are known | P headroom at 25 runs 8 → 3 (0.76 %), at 100 runs 26 → 22 (2.17 %, lower bound 1.58 %) | G-N4p fails at 25 runs and passes at 100 runs → learning at 100 runs only |
| N-4 (`scripts/n4_learn.py`, `scripts/n4_train.py`) | 10 new cells of 100 runs (f1–f5 × seeds 21 and 22) | OM-L, guided by a model of pair verdicts (gradient-boosted trees, supervised) | the non-learned P headroom measured again first; then OM-L − the per-cell best of ten non-learned generators | P headroom 23 runs (2.27 %); sums OM-L 794, per-cell best 777 (ALL\* 808): **+17 runs (1.68 %, lower bound 0.98 %)**, +19 above the two controls (lower bound 1.20 %); the kernel accepted 168 items, 0 disagreements | G-N4p, G-off and G-N5 pass → **the first learning claim of this repository** |
| N-5 (`scripts/n5_heldout.py`) | 12 cells of 100 runs of the held-out families f6–f8, set aside beforehand (seeds 100–103) | the frozen model as it is, read once | the same comparison on families not seen before | non-learned headroom 41 runs (P 30); sums OM-L 958, per-cell best 943 (ALL\* 984): **+15 runs (1.20 %, lower bound 0.40 %)**, +21 above the two controls (lower bound 1.04 %); the kernel accepted 149 items, 0 disagreements | G-N6 passes → `transfer` (the effect is smaller than in N-4) |
| N-6 (`scripts/n6_demand.py`) | the 22 opened cells + one new demo cell | the same frozen model | the demo path in which the kernel builds, on demand, only the slots the generator chose | G-E 22/22 and G-K 22/22 (the 904 candidates built on demand and the 44,846 new failure rows equal those of u1); kernel time is 0.324 % of u1's share outside B; demonstration 2 | `demand`, adopted. No new claim |
| N-7 (`scripts/n7_room.py`) | the 5 dev cells of 250 runs of M-0b (f1–f5 × seed 9; 1,244 runs) | none (the frozen model is reported only) | the ceiling and the non-learned headroom of N-1 – N-3, at 250 runs | ceiling +158 runs (12.7 %); the per-cell best of the ten generators leaves 63 runs (5.06 %) at 2b\*, of which P is 43 runs (3.46 %, lower bound 2.72 %); OM-L is +8 above that best (lower bound −1.05 %, not a claim); the kernel accepted 384 items, 0 disagreements | `room-P`: at 250 runs too there is headroom for learning to aim at |
| N-8 (`scripts/n8_learn.py`) | the 5 opened cells of 250 runs of N-7 (G-off) | a model of the same form trained again on 30 cells, with the 250-run data added | OM-L of the fold models that leave the cell out − the per-cell best (new cells only after G-off) | sums OM-L 920, per-cell best 924 (ALL\* 987): **−4 runs (−0.32 %, lower bound −1.81 %)**, +28 above the two controls (lower bound 0.64 %); the N-4 model on the same cells 932 | G-off fails → `no-goff`; no new cells, no learning claim at 250 runs |

Reading: learning's share is small (1.2 – 1.7 % of the runs of a 100-run cell). Even so, the opponent is the best value of ten non-learned generators, chosen per cell after the fact, which favours the opponent, and the attribution lower bound above the two non-learned controls (OM-K, OM-A) is also above 0. The verdicts are on the surrogate evaluator, and the kernel checked two assignments of one cell per experiment. At 25 runs the non-learned P headroom was below the threshold, so there was no learning experiment (N-3). At 250 runs the non-learned P headroom is larger than at 100 runs (3.46 %, N-7). Yet there is no learning claim at that scale: the model trained again with the 250-run data did not beat the per-cell best even on the opened cells (N-8). Generation at 500 runs (planning) was measured too. The oracle headroom above the non-learned planners was around 1 %, and learning (one ES generation) did not pass its gate (`docs/rl-summary.md`).

## 9. Demonstration 2: an assignment the learned generator made on a new cell

On a newly built 100-run cell, `f1-n100-s23` (105 run pairs: fuel 7, low-voltage power 40, low-voltage signal 33, fresh water 13, waste water 12; 9 redundancy groups), the whole path was run from start to end without the union pool u1 (`scripts/n6_demand.py`). The proven optimum on the 1,152 candidates of the base pool (the M-0b lane pool) is BK 73 runs (baselines: queue greedy 52, random 66, mk 68, PathFinder 69, hrest 70, swap 73, CP-SAT 73). The learned generator OM-L chose new candidates within the budget b_r = 105 − 73 = 32, and the kernel built only those slots (40 built, 32 within the budget, 0 refused, generation 376.6 s). The solve on that pool gives **85 runs** (the non-learned OM-G gives 82 runs the same way).

The kernel's `AssignCheck` accepted all 158 items of the two assignments (85 and 73 runs), with 0 failures on re-verification and 0 disagreements with the surrogate evaluator (2,394.1 s). Realising the 85 runs one at a time on a kernel server gave 0 refusals, a total length of 2,064.0 m and 772 bends (by system: fuel 6/7, power 31/40, signal 33/33, fresh water 7/13, waste water 8/12). Opening the saved `.obrussa` again with a fresh kernel and verifying every run against the whole document gives **85/85 `verified`** (874.3 s).

Limits: one cell and one assignment. The ALL\* of this cell (the optimum of the union pool) is unknown because u1 was not built. CP-SAT ran with 8 workers, so another solution with the same number of runs can come out. Starting from BK with the budget b_r is a rule different from the verdicts of Table D, so these numbers are a demonstration and not a claim.
