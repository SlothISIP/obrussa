# Goal

Obrussa is a workbench that keeps in the document only the cable and pipe runs that pass physical constraints. **Every routing constraint that has a name is locked by the verifier and a rule pack, and whatever is not locked does not enter the shipped geometry (`verified`).**

A run sketched by a person and a run recommended by the solver are the same `Run`. The solver draws the line and the verifier decides whether it passes. The AI is a window for giving commands in words; it writes no coordinates.

## Measurement: G11

On the `bench` corpus **the human proxy leaves illegal runs (baseline illegal > 0) and the solver leaves none (solver illegal 0)**. Length and bends show **no regression**: on the same pairs they are not worse than the human proxy's.

| Corpus | solved | solver illegal | human proxy illegal |
|---|---:|---:|---:|
| v1 | 619 | 0 | 643 |
| v2 | 626 | 0 | 642 |

All 374 failures on v2 are sound early refusals made before the solver runs. The six conditions and the whole failure histogram are in `docs/progress.md`.

> **"Shorter" is not claimed.** A\* moves in 6 axis-aligned directions (`solver.cpp` `dir[6][3]`) and pipes have `pipe_ortho_deg 5.0`, so diagonals are forbidden. In free space the solver's length is therefore mathematically equal to that of the Manhattan human proxy. In addition, 48 % of the corpus (480/1000) is trivial synthetic pairs. Claiming an advantage in length or bends would take a solver that allows diagonals or a corpus built from human drawings, and both are out of scope.

## The verifier is a physical model

For a cable, the inspected geometry = the displayed geometry = the swept geometry, and one curve is judged.

- An arc is sampled on the true arc, and its length is measured as `R·θ`.
- A corner between two lines is a bend of radius 0, so it fails `C-BEND`. A human sketch gets `r_min` fillets when it is saved; where a fillet does not fit, the corner stays and the run fails.
- `C-STRAIGHT` looks at the direction as well as the projected length.
- A pair that the lower bound on curvature makes impossible is refused before the solver runs. `illegal 0` is the value after this refusal was added: an impossible pair is refused instead of being given an illegal path.

## The order of building

1. **The floor:** no penetration, separation, bends, the same line for the same input.
2. **What goes in directly as numbers:** length, elbows, closeness to walls, laying order, distance from heat sources.
3. **What needs geometry:** tray fill, clips, bulkhead penetrations, separate paths for redundancy.
4. **What cannot be done without data:** considerations that nobody has written down, such as trunk habits on site. Learning enters only here. Its place is where **candidates are chosen**, not where paths are drawn.
5. **Outside this product:** classification-society certification tests, certification of cable materials, factory assembly.

## The AI window

- The rule parser runs first. It turns an English sentence only into **the whitelist of existing commands** (`RecommendRun`, `RecommendQueue`, `VerifyReport`, `CommitRun`, `SetCorridor`, `Undo` and others) and **IDs that are already in the document**. It makes neither coordinates nor numbers: no code path creates such a key. When a sentence is ambiguous it does not choose; it returns the candidates.
- The LLM is called only when the parser cannot read the sentence (and only when the environment variable `ANTHROPIC_API_KEY` is set). The LLM's output is limited to a schema that enumerates the document's IDs, and it is executed only after it passes a pure-function validator.
- Either way the solver draws the line and the verifier decides whether it passes.

## Learning

- After the work was widened from one compartment to a virtual ship of several compartments and decks (an offshore support vessel), learning chooses "which candidates to build" in the assignment of many runs.
- There is one learning claim, a supervised one at 100 runs, and no claim for reinforcement learning. The numbers are in `docs/demo-table.md`; what was tried and why it did not work is in `docs/rl-summary.md`.
- When learning is wrong, a wrong run still does not pass. Only the verifier writes `verified`.

## Not done

A clone of a general-purpose CAD, claiming classification-society or OEM certification as complete, path coordinates from an LLM, inspection on the display mesh, harnesses in motion, replacing the solver with learning.

> Learning guides the search; it does not replace it. The verifier is not a subject of learning. So when learning is wrong, the worst case is "fewer runs laid" or "slower", not "a wrong run passes".
