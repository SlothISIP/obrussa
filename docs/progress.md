# Current state and numbers

The numbers were read from the bench report and from test output. The numbers of the ship assignment and of learning are in `docs/demo-table.md` and `docs/rl-summary.md`.

## Bench: G11

`bench/gen_corpus.ps1` makes 240 scenes and 1,000 pairs from 12 kinds × seeds 0..19, and `bench/run_bench.ps1` leaves `build/bench/report.json`. The human proxy is `BaselineRun` (a Manhattan path that joins the two ports along the axes only).

The headline is illegality: the human proxy leaves illegal runs and the solver leaves none. Length and bends are **no regression**, and "shorter than a person" is not claimed on this corpus (`docs/goal.md`). The verdict is made by "G11 bench report gates" in `tests/test_golden.cpp`, which compares the report's `compared` block directly.

| Condition | corpus v2 | corpus v1 |
|---|---|---|
| `baseline.illegal > 0` | 642 / 980 | 643 / 980 |
| `solver.illegal == 0` | 0 | 0 |
| `compared.n_pair >= 100` | 338 | 337 |
| `compared.solver_missed == 0` | 0 | 0 |
| median length, no regression | 400 ≤ 400 | 400 ≤ 400 |
| median bends, no regression | 0 ≤ 0 | 0 ≤ 0 |

- The bench runs on corpus v2. The solver solved 626 of the 1,000 pairs, with 0 illegal.
- The human proxy produced a path for 980 pairs (the other 20 pairs are `SELF_CLASH`); 642 of them are illegal and 338 legal. Length and bends are compared on the 338 pairs that both passed.
- By split, train is 160 scenes and 660 pairs with `solved 374`, and test is 80 scenes and 340 pairs with `solved 252`; both have 0 illegal.
- All 626 solved pairs end at the first candidate (`n_tried {1: 626}`).

**All 374 failures on v2 are sound early refusals made before the solver runs.** No failure starts with `C-`.

| Code | Pairs | What |
|---|---:|---|
| `NO_SUPPORT` | 283 | The pair cannot be joined by trays within the support budget. The reasons are `a_port` 221, `b_port` 34, `tray_gap` 6, `bend_a` 18, `bend_b` 3, `bend_gap` 1 (`clip_bound.cpp`) |
| `IN_SOLID` | 61 | A port point is buried in equipment (`START_BLOCKED` 41, `GOAL_BLOCKED` 20) |
| `STUB_CLASH` | 30 | The straight stub in front of a port (C-STRAIGHT) ends too close to equipment (`START_BLOCKED` 29, `GOAL_BLOCKED` 1) |

So the number of pairs that choosing another candidate could rescue is structurally 0. All that learning can choose is the quality of the solved pairs.

Read with care:

- **A large share of "0 illegal" is reclassification.** On corpus v1, while solver illegal went 225 → 0, `solved` rose from 601 → 619, by 18 pairs. The rest are impossible pairs that used to be given an illegal path and are now soundly refused before the solver runs. These numbers alone must not be read as "the solver got that much better".
- **The 40×40 tray section of the corpus is intended.** That 120 pairs of the 3 thick pipe kinds do not fit in a tray is realistic, and the right behaviour is an early refusal. The v2 generator moves trays out of the equipment and shrinks them: of the 360 v2 trays, 33 are unchanged, 251 shrunk, 17 moved, and 59 moved and shrunk.
- **The numbers above are those of a corpus that was generated once and frozen.** A corpus that is generated again has other IDs and may not be the same row by row.

## Rule packs and the verifier

- The packs are `automotive.v1`, `marine.v1`, `marine.dnv.v1` and `strict.v1`. Every numeric key has a `sources` tag, and `scripts/pack_lint.mjs` enforces that.
- `marine.dnv.v1` is a derived pack that gives as grounds only the values that carry a clause tag. Of its 86 numbers, 9 carry a clause tag and 66 are unconfirmed. The review of the grounds is in `docs/f0-field-review.md`. It is not a proof of compliance with a standard.
- A saved document records the hash of the pack its runs were verified under. Opened against a pack with another hash, its verified runs are shown as stale. The hash follows a pack's numbers, not its notes: a pack may name its `edition` (`hash`, `rules`), and while its numbers are the edition's the hash is the edition's, so rewording a note leaves stored documents as they were. A pack whose numbers changed has the hash of its bytes.
- The verifier has 13 predicates (`kernel/src/verifier.cpp`). Changing the pack can fail a run that used to pass (test `pack swap flips a verified run to failed`).

## The AI command window

- **Parser.** `kernel/src/nl_command.cpp` (no Qt, no OCCT, no solver). It reads English sentences. There are 11 commands (`RecommendRun` · `RecommendQueue` · `VerifyReport` · `Reverify` · `ListRuns` · `CommitRun` · `ScoreRun` · `SetCorridor` · `SetRunGroup` · `Undo` · `Redo`), and a payload holds only the keys allowed for its command. No code path reads a number out of a sentence. When a sentence is ambiguous the parser does not choose; it returns the candidates.
- **Grammar.** The words of the document's port and part names are found first, and a command word (`recommend`, `connect`, `check`, `why`, `commit`, `reverify`, `prefer`, `forbid`, `list`, `undo`, `redo` and their synonyms) is looked for among the other words before it is looked for among the names, so a part called "Check valve" does not turn a sentence into a check. A name may be said in part ("the generator"), in the plural, or around `the` and `of` ("the outlet of the fuel service tank"). `from` marks the start, `to` / `into` / `onto` / `until` the end, and `and` / `with` a pair. System words (`HV`, `high voltage`, `signal`, `power`, `fuel`, `water`, `waste water`, `air` and others) narrow the choice. `all` / `every` with a command word asks for every open port pair. A sentence without a command word that names two ports ("the generator to the switchboard") is read as a recommendation, and the reply says so. A word with a digit that is not an ID, an ordinal or a word of a name is refused (`NL_NUMERIC`).
- **UI.** The AI command dock (View menu). The document changes only after the preview is shown and Execute is pressed. The check without a window is `obrussa-cad.exe --nl-prove "<sentence>"`.
- **Tests.** 135 golden rows, 0 invariant violations in 2000 fuzz inputs, and the same result for the same input 100 times. What the LLM window reads is written back as a sentence of the same grammar and parsed again: 4000 round trips, 0 differences.
- **LLM.** Called only when the environment variable `ANTHROPIC_API_KEY` is set, and only for a sentence the parser could not read. Its accuracy has not been measured.

## Tests

| What | Size | Time |
|---|---|---|
| Kernel tests (`ctest`) | 342 cases, 151,513 assertions | about 17 min |
| Python tests (`tests/test_*.py`) | 64 files, 1,778 tests | about 30 min (one process per file) |
| Rule pack lint (`node scripts/pack_lint.mjs`) | 4 packs | a few seconds |
| Distribution smoke (`scripts/smoke_dist.ps1`) | six checks inside the zip | a few minutes |

Some of the Python tests read the kernel executable and frozen data that is outside the repository (`docs/data.md`).

The sizes above are with the frozen data in place. In a fresh clone, which has none of it:

- The kernel suite passes 337 cases and skips 5. One of the 5 needs the bench corpus and passes once `bench/gen_corpus.ps1` has made it. The other four need a copy of the first version of the corpus, which no script in the repository makes.
- The Python suite skips the 67 tests, in 25 files, that read the frozen data (`tests/frozen.py`), and the other 1,711 run. With the environment variable `OBRUSSA_REQUIRE_CORPUS` set, nothing is skipped and missing data is a failure, in both suites.
- A bench corpus generated again by `bench/gen_corpus.ps1` (2026-12-04) gave the same counts as the frozen one: 626 of 1,000 pairs solved, 0 illegal, the same early refusals (283, 61 and 30), and 642 illegal for the human proxy. The scenes have other IDs, and 104 of the 626 solved routes differ.

## Known limits

- **One build environment has been checked.** On Windows with MSVC 19.44 (Visual Studio 2022 Build Tools) and conda-forge's OCCT 8.0.1, Qt 6.11.2 and tbb 2023.0.0, all 342 kernel test cases pass. On the GitHub-hosted runner (image `windows-2025-vs2026`, MSVC 19.52, tbb 2023.2.0, the same OCCT build), the run of 2026-12-03 failed 36 of what were then 340 cases (5 were skipped). The failures are `START_BLOCKED NO_LOS` in `test_golden.cpp`, `test_stale.cpp` and others. Between 2026-11-18, the last pass on that runner, and 2026-11-26, the first failure, the C++ sources did not change. The cause (the compiler or tbb) has not been found. For that reason this repository carries no CI workflow.
- **Windows only.** A build on another operating system has not been tried.
- **Virtual scenes.** No validation on a real ship, no claim that a result can be built, and no classification-society or OEM certification.
- **No advantage in length.** The solver moves along the axes only, so in free space its length equals that of a right-angle path.
- **Redundant pairs on the virtual ships cannot both pass.** The ship generator puts the load-end terminals of the two feeders of a redundancy group 700 mm apart (`bench/ship/ship_gen.py`), while `C-SEP` asks for 1,000 mm between the two runs (`redundancy_sep_mm`, a number with no confirmed source). On 30 cells of 25, 100 and 250 runs this holds for 246 of the 270 groups, so at most 358, 925 and 1,125 of their 396, 1,014 and 1,244 runs can be verified by any method.
- **The numbers of the ship assignment and of learning cannot be measured again from the repository alone.** The cells are outside the repository (`docs/data.md`).
