# Learning: what was tried, what holds, and why the rest did not work

Every number is on virtual ships, and only the physical verifier writes `verified`. The experiment names are those of the table in §2.

## 1. In one paragraph

> This repository has no performance claim for reinforcement learning (RL). There is one learning claim, and it is supervised. At the generation step at 100 runs, OM-L, guided by a model of pair verdicts, laid more runs than the per-cell best of ten non-learned generators: +1.68 % on 10 new cells (lower bound 0.98 %) and +1.20 % on 12 cells of families not seen before (lower bound 0.40 %) (N-4, N-5). RL was better than the starting policy or random (RJ, RN), but above the strong non-learned opponents it did not cross the threshold that had been set, at any step or any scale. There are five reasons (§4). The headroom is small, around 1 %; that headroom lies in information the policy cannot see; the noise is half the threshold; the data is scarce; and non-learned repairs closed the gap first.

The AI of the demo is candidate pool → generating (OM-L) → choosing (CP-SAT; at 500 runs and above the non-learned LNS ladder B2 and B4) → the physical verifier. The kernel makes the coordinates, and learning chooses only the IDs of candidates and slots.

## 2. What was tried

The main methods on the RL side were a GNN policy and value + deterministic MCTS/PUCT + expert iteration, and an evolution strategy (ES). PPO, Neural A\* and random self-play were not used. An action was an ID that the kernel enumerated, and no coordinate was made.

| When | Step | Method | Experiment | Result |
|---|---|---|---|---|
| 2026-09-25 | choosing the exit of one run | full-information bandit = listwise learning to rank | R-2 | No claim. The bootstrap lower bound on test was 0 |
| 2026-09-25 | the order of paths on a synthetic tray net | GNN + deterministic MCTS, expert iteration | R-3 | No claim. All three methods hit the guards (the S ratio and the number of verifications), and EI round 1 broke the search |
| 2026-10-12 | assignment of many runs | GNN policy and value + PUCT + expert iteration | M-2 | No claim. G3b failed, and for both arms round 0 was the best |
| 2026-10-13 – 10-30 | assignment (on top of LNS) | a neighbourhood scorer, an offline gate, features from partial solves, a learned potential | M-3a – M-3g | No claim. Every learning gate failed, and the non-learned ladder B2 and B4 became the baseline |
| 2026-11-02 – 11-12 | generation (which candidates to build) | OM-L, guided by supervised learning of pair verdicts (gradient-boosted trees) | N-1 – N-8 | **A claim at 100 runs (N-4, N-5)**; the demo uses it (N-6); failure at 250 runs (N-8). It is not RL |
| 2026-11-16 – 11-18 | generation (sequential) | GNN + PUCT + expert iteration, with repairs to the teacher and the targets | RR – RK | No claim. An improvement from learning was observed, but the per-cell non-regression against the strong opponents failed (RJ) |
| 2026-11-18 | generation | labels from playing each decision to the end | RM | Failed (`no-return`). The labels were below the noise floor |
| 2026-11-18 – 11-19 | generation | ES selecting by the episode sum (public features, plan features) | RN – RP | No claim. ES found again the best of the information it was given, and did not beat OM-L |
| 2026-11-19 – 11-20 | the headroom at 100 and 250 runs | no learning (oracle, stronger plans, cost curves) | RQ – RU | Measurement. Oracle headroom at 100 runs 0.99 – 1.76 % (above OM-L); at 250 runs the stronger non-learned plan (L/X) is 0.64 % below the oracle |
| 2026-11-21 – 12-02 | planning at 500 runs | no learning (curves, finishing, the share of information, noise, tightening, estimates), and one ES generation (RY) | RV – SE | No claim. RY `none`; the headroom is at the threshold (SE `room-thin`, a difference of one run) |
| 2026-12-02 | a plan proposer under a short budget at 500 runs | the non-learned opponent fixed | SF | `no-room`. The non-learned best was already above the reference, so learning was not started |

"Round 0" and "round 1" in the table are the iteration numbers of expert iteration.

## 3. What holds

- **The verifier.** Every signed run passes the physical verifier. Learning did not touch the verifier. In the assignments that the kernel checked, every item was accepted, with 0 failures on re-verification and 0 disagreements with the surrogate evaluator (`docs/demo-table.md` §5).
- **Assignment without learning.** CP-SAT is within 2 % of the best known at 25 – 250 runs. At 500 runs it is the ladder B4, and on one 1000-run cell B2 reaches 99.0 % of the best known (`docs/demo-table.md` §1 and §5).
- **Supervised OM-L (the generation step, 100 runs).**
  - On the 10 new cells of N-4, OM-L 794 against the per-cell best 777: +17 runs (1.68 %, lower bound 0.98 %).
  - On the 12 cells of N-5, of the families f6–f8 not seen before, 958 against 943: +15 runs (1.20 %, lower bound 0.40 %).
  - The attribution lower bound above the two non-learned controls is also above 0 (1.20 % and 1.04 %). The kernel accepted all 168 and 149 items.
  - The generation path of the demo uses it (N-6).
- **What RL learned (observed in development, not a claim).**
  - RJ: on the opened 250-run dev cells, EI2 346 against the behaviour-cloning start 330 (+16, +4.85 %). That is +15 above the imitation control with the same states and number of updates (331) and +9 above the static order (337). But against the per-cell best of the strong opponents T4 and PF-G it was +4 and −2, so the per-cell non-regression failed.
  - RN: against random moves of the same norm, TRAIN +32.5 and +17.25 on the unseen 100-run cells T100. Against the starting policy U, T100 +9.00 (all four seeds at +6 or more). But on T100 it is 26.25 below OM-L.
  - Neither means "RL learns nothing"; both mean "the share that was learned is below the threshold once it is measured above the strong non-learned opponents".

## 4. Why it did not work: five reasons

### 4.1 The headroom is small

- The threshold of a gate was usually 1 % of the runs of the gate's cells (θ).
- The measured headroom in quality (the oracle − the non-learned opponent) was around 1 % at every scale.
  - 100 runs: 1.0 – 1.8 % (above OM-L; RQ's T100 +10, 0.99 %, and H12 +22, 1.76 %).
  - 250 runs: 0.64 % (RT: the oracle 952 against the non-learned L/X 944).
  - 500 runs: 1.0 – 1.2 % (RW +18, 1.22 %; RZ +17.56, 1.19 %; SE +14.75, 0.997 %; SF +17.00, 1.15 %).
  - 1000 runs: 0.4 %.
- The oracle is an upper bound that uses information a policy cannot have (the true pair verdicts, and candidates that are known only once they are built). So to clear the bar (the non-learned best + θ), a policy had to fill 82 – 96 % of the oracle headroom with public information (RX 82 %, RZ 84 %, SF 87 %, SE 96 %).

### 4.2 The headroom lies in information the policy cannot see

- At 100 runs, the true pair verdicts closed 67 % and 70 % of the recorded headroom (RQ). A true verdict is known only once the candidate is built. The table of pair verdicts of the supervised OM-L had already filled part of that information (57 % and 48 % of the headroom from the geometric verdict to the true verdict).
- The ES policies (RN – RP) found again the best of the information they were given. All four seeds went to a policy that follows the given plan, and one plan of OM-L held 94 % of OM-L's share (RP). What the policy added on top of that was below the threshold on unseen cells.
- At 500 runs the headroom above the oracle was the share of structure (S′ +18) more than the share of information (I′ +12, below θ) (RX `structure`).
  - The share of structure was the looseness of the planning model. Within it, the fill of the candidates not yet built (f) gave +39.50 on the table of true verdicts (SB `relaxation`).
  - On the L table (public information) the fill did not carry that share over. The plan with the public estimate f′ was below the bar, and even with the fill taken from the u1 data it was the same as the estimate within θ (SC `below-bar` and `no-gap`).
  - Read with the number of plan seeds raised to four, the oracle headroom above the public plan fe was 0.04 runs short of the threshold (SE `room-thin`).

### 4.3 The noise is half the threshold

- On the three 500-run cells, the F300 of one plan has a standard deviation of about 4 runs per cell (RY 4.66, 3.94 and 4.14; RZ's X100 3.62, 3.50 and 5.60). The spread of the sum over the three cells is 7.4 – 7.5 runs, half of θ (14.79).
- Changing only the finishing seed made the same end state differ by up to 16 runs on a cell (RZ). So the next gate had to be read as the mean of two runs per arm and per cell (K = 2) (RZ, SA).
- The training gains of the policy that RY chose with two cells, +13, +28 and +11, were +5, −10 and +5 on the cell that was left out (the winner's curse).
- For the labels from playing each decision to the end (RM), the standard deviation of one play was 0.83 runs, while the mean gain of the proposals was near 0. Measuring a true gain of 0.1 runs would have needed about 300 plays per action.

### 4.4 The data is scarce

- There are three opened 500-run cells (RV500; 1,479 runs). Building the u1 pools and tables of the three cells took 85.25 h (RV). Three new gate cells would also take about 85 h.
- The ranking of policies did not carry over between cells. The rank correlation of the 17 shared policies between pairs of cells is −0.03, 0.06 and 0.08 (RY).
- The model of pair verdicts trained again with the 250-run data added was below the per-cell best even on the opened cells (N-8, −4 runs).

### 4.5 Non-learned repairs close the gap first

- Each time the headroom was measured, the non-learned opponent got stronger. Where OM-L had 913 at 250 runs, the stronger non-learned plan L/X raised it to 944 (RT), and the oracle is 952.
- The grounds of the short-budget experiment at 500 runs (SF), that the non-learned L/base and X30 are 61 and 84 runs below X100, were those of a master problem with det 30.
  - Spending the same compute (det 210 over the three cells) on one capped master problem with det 70 per cell (C70) gave 1,010.50, which is 8.39 (0.57 %) below X100_μ.
  - The non-learned per-cell best within the budget line (1,022.00) was above X100_μ (1,018.89) (SF `no-room`).
- The assignment step was the same. The non-learned ladder B2 was +3.28 runs above B0 (lower bound +2.33), and the learned scorer was +0.50 above B2 (lower bound −0.11) (M-3b). None of the three attempts at a learned potential beat the hand-made potential `frag` (M-3e).

## 5. If it is tried again

The conditions below are to be checked before learning is tried again, and all of them come from the measurements so far.

- **Fix the claim first.** The claim, the step and the opponent, the gate, the budget and the condition for stopping are fixed first.
- **What to look at before learning.**
  - The oracle headroom above the non-learned best, with the cheap repairs included, is comfortably larger than the threshold. Every place measured so far was around 1 % (§4.1).
  - There are grounds to think that the headroom can be filled with information the policy can see. Whether the plan with public information closes toward the oracle is measured first, without learning (§4.2).
  - The noise of the gate is sufficiently smaller than the threshold. One reading of the three 500-run cells was half of θ (§4.3).
  - There is time to build the gate cells. Three 500-run cells take about 85 h (§4.4).
- **The rules that were kept stay.** Only the verifier writes `verified`, and the kernel makes the coordinates. Cells that were set aside are not opened, and no new claim is made on opened cells. An offline surrogate gain is not a gate.

## 6. What is left

- **Code.** It is in `rl/`.
  - Assignment is `as_*.py` and `assign_*.py`, generation and planning `gen_*.py`, the tray net `tn_*.py`, ranking `ranker.py`, and LNS learning `ls*_*.py`.
  - The drivers are the per-experiment scripts in `scripts/` (`m0b_*`, `m3*_*`, `n1_*` – `n8_*`, `rl_*`). The kernel does not link `rl/`.
  - The ranker of R-2 stays switched off in the kernel, and the UI default is off too.
- **Frozen data.** `rl/data/` (v2, v2f, tn1, as1, as2, m3a, m3b, m3d, m3e, n4, n8).
- **Cells and experiment outputs.** Outside the repository (`build/`). The frozen cells are 23.51 GiB, and the u1 pools and tables of the three 500-run cells are 4.49 GB (85.25 h to build).
- **Cells not opened.** The 27 test cells of 25, 250 and 500 runs and the seeds 104 and 105 were not opened.
