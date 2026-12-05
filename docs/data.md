# Data

**There is no open dataset of labelled cable routes** for ships or vehicles. NVIDIA Isaac, DeformX and WireSeg-36k are **video and physics** of robots handling wires, not CAD `Run`s. Isaac is not attached to the kernel.

## What is used

- The generated compartment STEP of this repository (`WriteG10Step`, the demo scenes, the `GenScene` bench corpus) and primitive boxes and cylinders.
- The rule numbers are `packs/*.json` (with `sources` tags). They are not the tables of a classification society. `strict.v1` is an imaginary strict pack and is no standard. The review of where the numbers come from is in `docs/f0-field-review.md`.
- `verified` Runs made by the solver → length, bends and score (`ScoreRun`). These are the measurement and also the learning labels. Labels are written by the verifier. A model makes no label.
- The human proxy: the Manhattan `BaselineRun`. G11 measures solver illegal 0, median length and bends ≤ baseline, and baseline illegal > 0.
- The NIST MBE PMI STEP files are **for conformance only (ImportStep per-entity fails)**. `scripts/fetch_nist_step.ps1` downloads them. **The files are not put in the repository.**

## Frozen data

No route was drawn by a person. Every label is the verifier's verdict on a candidate that the solver produced, and `ScoreRun`.

| Name | What | Size | Frozen as | Used for |
|---|---|---|---|---|
| Corpus v1 | `GenScene gen_ver 1`, 12 archetypes × 20 seeds | 240 scenes, 1000 pairs | `build/bench-v1`, `build/bench-manifest/corpus.v1.json` | tests of v1 facts |
| Corpus v2 | `gen_ver 2` (moves the trays out of the equipment and shrinks them) | 240 scenes, 1000 pairs | `build/bench`, `build/bench-manifest/corpus.v2.json` | bench, G11 |
| Split | test = naval, ev, factory, tanker | train 660, test 340 pairs | `bench/split.v1.json`, fnv `40cd7d5af0a7387c` | exit-rank learning |
| `env-v2` | `RlEnum` solves and verifies every exit choice of every pair on a copy of the document | 1000 rows, 21310 choices | `rl/data/v2/manifest.json`, canon fnv `9f8b03a2bfbd7d3e` | exit-rank learning |
| Tray net `tn1` | six `GenTrayNet` families (primitives only); `TrayNetEnum` verifies 32 Yen sequences on a copy | train 199 scenes 1118 rows, test-A 48 scenes 270 rows, test-B 48 scenes 277 rows | `rl/data/tn1/*.manifest.json` | tray-net learning |
| Ship cells `as1` | assignment problems of the virtual ship families f1–f8 (a candidate pool and a table of pair verdicts) | 104 cells (25 runs 58, 100 runs 37, 250 runs 6, 500 runs 3) | `rl/data/as1/manifest.json` | ship assignment and learning |

- The scene files and the label rows are outside the repository (`build/`). The manifests kept in the repository hold their hashes: the split, `env-v2` (which also records the hash of corpus v2), `tn1` and `as1`. The per-scene manifests of the two corpora are outside the repository, beside the corpora. A scene that is generated again may be traversed in another ULID order, so the corpus was generated once and frozen.
- For that reason the numbers of the ship assignment and of learning cannot be measured again from the repository alone. The bench corpus can be built again with `bench/gen_corpus.ps1`, and the ship cells with the generators in `bench/ship/` and the drivers in `scripts/`, but what is built again has other IDs and may not be the same row by row.
- A test split was opened once per split. No new claim is made on the same split.

## What could be brought in later (not route labels)

- Public CAD meshes (ABC and others) through ImportStep as **obstacle geometry**: the route would still come from the solver. ABC is CC BY-NC, so this product does not use it.
- The TU Delft engine-room layout benchmark and similar: equipment placement only, after checking the licence.

## Trays and penetrations

Trays, trunks and bulkhead penetrations are not new types; they are `Corridor` prefer solids (`SetCorridor`). A generated scene is two box rooms + a hole in the bulkhead + trays. The solver's millicost rides that network. Without a hole the result is `NO_PATH`. C-FILL, C-CLIP and C-SEP are verifier predicates.
