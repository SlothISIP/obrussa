# Review of the field and physical rules

This is a survey of 2026-09-30. The numbers of the rule packs and of the verifier were compared with the clauses of classification rules and standards. **At the time of the survey no code, pack or test was changed.**
After it, the new pack `marine.dnv.v1` was made from the values of §4, and of the proposals in §5, A1 and C3 were applied.

There is one gate: **a number without a source is written as "unconfirmed".** So every row carries a source grade.

| Grade | Meaning |
|---|---|
| **A** | The original text was read directly and the clause and the value were confirmed |
| **B** | Only the summary in search results was seen. The original text was not read. Even where there is a value, it is not used as confirmed |
| **C** | No source was found. Unconfirmed |

## 0. One-page summary

1. **marine.v1 is not a pack derived from DNV/IEC.** Of its 86 numeric keys, 83 are tagged as an in-house starter value with unconfirmed grounds, and the other three (`clip_span_mm.cable`, `clip_span_mm.pipe`, `segregation_mm.hv.lv_signal`) as an in-house interpretation, not certified (the source notes of the packs are written in Korean).
   It differs from `automotive.v1` in **only one** number (the `lv_power`↔`lv_signal` separation, 500 against 50). `scripts/pack_lint.mjs` counts a string that says "unconfirmed" as a source too (anything that is not empty passes).
2. **The ground the packs give for `segregation_mm.hv.lv_signal`, "IEC 60092-352 §6.3", is a clause that does not exist.** IEC 60092-352:2005 (3rd edition) has only §1–§3 and Annexes A–D. It is in all three packs (`automotive`, `marine`, `strict`).
   The 2025 edition was not read (§1).
3. **Only DNV gives a numeric ground for cable separation, and it differs from the pack** (grade A). HV ↔ low-voltage and control cables **≥ 300 mm** (with an exception when they are shut off by an earthed metal partition or pipe). The pack has 150 (HV↔`lv_power`) and 200 (HV↔`lv_signal`), which is **looser.**
   In the other direction, the 500 mm of `lv_power`↔`lv_signal` is **10 times stricter** than the DNV guidance note, "50 mm on a tray from an unscreened control cable is acceptable". This 500 may be the largest single number that prevents tray sharing in the whole demo (4–5 systems, about 100 runs).
4. **The kernel does not read `bend_k` (the pack's bend multiple).** `rule_pack.cpp:108` only reads and stores it, and nothing uses it. The verifier's C-BEND uses each `Spec.r_min_mm` (scene data).
   er1 uses 6D (braided, armoured) and 8D (collective screen), which equals IEC Table 4. The pack's 3/5/8 are **looser** than the table but are connected to nothing.
5. **The tray fill of 0.4 has no ground for trays.** DNV's 40 % is the limit for **cable pipes (C707) and penetrations of fire divisions (C405 guidance note)**. IEC treats bunches by thermal derating (Tables A.6–A.8), not by a fill ratio.
6. **The cable C-CLIP of 400 mm equals IEC §3.19** (the support spacing of horizontal runs). The ground the pack names, "IEEE 45.8", could not be confirmed by this review. No ground was found for the 1500 mm of pipes.
7. **The global C-SEG rule for waste water and fresh water has no ground.** The only outside ground found is "non-potable piping does not pass through a fresh water tank" (grade B). The code demands "midpoint z of the waste segment ≤ midpoint z of the fresh segment" for every pair of segments whatever the distance, which cannot hold over a whole ship (§3-F8).
8. **DNV C501: cable ladders, trays and pipes are not used for carrying water, oil or steam pipes** (exceptions case by case). This agrees with the model's "pipes do not ride trays", and it holds for **all piping**, not only waste water.
9. The ground for the 1000 mm redundancy separation has no number ("as far as practicable", both vertically and horizontally). Unconfirmed.

## 1. Sources and grades

| # | Source | How it was read | Grade | Caution |
|---|---|---|---|---|
| S1 | DNV Rules for Ships / HSLC / Naval Surface Craft, **January 2007**, Pt.4 Ch.8 Electrical installations (`rules.dnv.com/docs/pdf/dnvpm/rulesship/2007-01/ts408.pdf`) | The PDF was taken from the official distribution site and extracted as text, and the key tables (C2, C3) were checked against page images | **A** | **It is the 2007 edition.** The current DNV-RU-SHIP Pt.4 Ch.8 is a JavaScript site and could not be read in this environment (the same URL form returns an empty page). `bench/er/er1_gen.py` cites Sec.10 Table C1 of the 2013-07 edition (the numbering differs; the values equal the IEC table, as below). It needs to be confirmed again with the current edition |
| S2 | IEC 60092-352:2005 (3rd edition), full text | An **unofficial copy** that a search pointed to (a 3rd-party site; IHS licence mark, `Not for Resale`) was taken, and the table of contents, §3.7, §3.15–§3.20 and Tables 4, 4A and A.6–A.8 were read as page images | **A** (but the path of the source is unofficial) | The values and the clause numbers agree between the table of contents and the body. **It must be confirmed again with a licensed copy.** This copy was not put in the repository and its text was not copied out (only clause numbers and values are written). There is a 2025 edition (IEC 60092-352:2025), but it was not read |
| S3 | IACS UR E16 (support spacing of plastic trays), UR E15 | Only what DNV S1 quotes in its body was read | **A** (indirect) | The IACS original could not be read (403) |
| S4 | ISO 15749-2 (design of sanitary drainage on ships, slope), ISO 15748-1 (potable water on ships) | Search summaries only | **B** | Paid standards, not read. The slopes the summary gave, "branches 1:100–1:66.7, mains 1:66.7–1:50", are not used as confirmed |
| S5 | WHO *Guide to Ship Sanitation*, 46 CFR Part 56 | Search summaries only (the original pages were blocked) | **B** | Summary: drain pipes and pipes of non-potable liquids do not pass through potable water tanks; where they must, in a self-draining watertight tunnel. Supply and potable water pipes do not pass through oil tanks |
| S6 | Plumbing codes on land (IPC/UPC minimum slope of horizontal drains 1/4 in/ft = 2 %; 1/8 in/ft for 3–6 in) | Search summaries only | **B** (not applicable to ships) | A ship rolls and trims, so the land values cannot be used as they are. This is the judgement of this review and not a statement with a source |

**Not found:** the original clauses on the **spacing, vertical arrangement, slope and support spacing** of waste water and fresh water pipes on ships. The paid standards (ISO 15749, ISO 15748) and the current DNV Pt.4 Ch.6 (piping) are needed. Everything in this place is C or B.

## 2. Comparison by predicate

The 13 predicates of the present verifier (`kernel/src/verifier.cpp`) and the numbers of the packs and scenes were matched to clauses. Classes: **same / stricter / looser / none (there is no outside ground) / unconfirmed (there is a ground but no number)**.

| Predicate | Code and numbers | Outside ground | Class |
|---|---|---|---|
| **C-BEND** (cable) | Nothing below each `Spec.r_min_mm` (centreline radius). er1: power cables 6D (braided), signal 8D (collective screen). The pack's `bend_k` (unshielded 3, shielded 5, bundle 6, Ethernet 4, HV 8) is **not read** | IEC Table 4 (≤ 1.8/3 kV): unarmoured OD ≤ 25 mm **4D** (6D where circuit integrity is required), > 25 mm **6D**; braid screen, wire or tape armour, metal sheath **6D**; composite tape screen **8D**; sector-shaped conductors **8D**; mineral insulated **6D**. Table 4A (3.6/6.0(7.2) kV and above): single-core **12D**, 3-core **9D**. In DNV C504 and Table C2 the low-voltage values equal IEC Table 4, and **HV follows the maker's recommendation** (grade A) | er1 specs **same**. The pack's `bend_k` is **looser**: unshielded 3<4, shielded 5<6, HV 8<9 (3-core) and 12 (single-core) (but it is used nowhere). Bundle and Ethernet: **none** (data cables are outside the scope of IEC 60092-352, the scope clause §1) |
| **C-BEND** (piping) | Not the cable predicate; C-ELBOW and C-ORTHO stand in for it | — | **None** |
| **C-CLIP** (cable) | Pack `clip_span_mm.cable` = 400, `clip_end_mm` = 150 | IEC §3.19: in horizontal runs where the cables lie on tray plates, brackets or ladders, support spacing **≤ 400 mm**. The spacing of fixing points may go up to **≤ 900 mm** (when there are supports at 400 or less). On weather-exposed decks where the cables can be washed by water this exception does not apply. DNV Table C3 (spacing of fixing points, by outer diameter): unarmoured OD ≤ 8 → 200, 8–13 → 250, 13–20 → 300, 20–30 → 350, > 30 → 400 mm. Armoured or braided: 250, 300, 350, 400, 450. On horizontal ladders and trays **3 times** the table value, on weather decks **500 mm** (DNV C505 e). With non-metallic clips, a metal clip is added every **1–2 m** (IEC 1 m or less, DNV "e.g. 1–2 m") | **Same** (400 = IEC §3.19). Values by thickness, for vertical runs and for weather decks: **none**. `clip_end_mm` 150: **none** |
| **C-CLIP** (piping) | `clip_span_mm.pipe` = 1500 | Not found | **None** (C) |
| **C-FILL** | Sum of the cable cross-sections over the tray area ≤ `tray_fill_max` 0.4 (the spec's `fill_max` where it has one) | Neither IEC nor DNV has **a limit on tray fill.** IEC uses thermal derating (Table A.6: for a touching bunch in air, number of circuits or multi-core cables 2 → 0.80, 3 → 0.70; Tables A.7 and A.8: number of trays, touching or spaced; **the tables are for a single layer, and touching multiple layers are outside them**). Table A.6 note 2: no derating is needed when the horizontal clearance between adjacent cables exceeds 2 times the outer diameter. DNV's 40 % is for **the filling of cable pipes** (C707: sum of the cross-sections by outer diameter ≤ 40 % of the pipe's internal cross-section; a single cable excepted) and for **transits through A/B/F divisions** (C405 guidance note: 40 % of the internal cross-section or less) | **None** (outside ground for tray fill). 0.4 is unconfirmed. Where the number 40 % coincides, it is the value of a different object |
| **C-SEG** (separation matrix) | Pack `segregation_mm`: the minimum surface gap for every pair of systems. `hv`↔`lv_power` 150, `hv`↔`lv_signal` 200, `lv_power`↔`lv_signal` **500** (50 in automotive.v1), fresh water↔waste water 50, cable↔fuel 200 and 300 | DNV C202 b: **HV cables ≥ 300 mm from low-voltage and control cables**, with an exception when they are mechanically shut off by an earthed metal partition or pipe. C202 a: low-voltage power cables are not bunched with HV, put in the same pipe or terminated in the same box. C203 guidance note: for unscreened control cables and power cables, **50 mm** on a tray is regarded as acceptable (crossing or running alongside is no problem when the signal cable is screened). IEC §3.7, §3.15 d,n and §3.16: qualitative (reference to IEC 60533), no number. No number was found for the gaps cable↔fuel, fresh water, waste water or air | HV↔low voltage 150 and HV↔signal 200: **looser** (against 300). `lv_power`↔`lv_signal` 500: **stricter** (10 times, against 50). The other rows: **none**. The reference (surface gap or centreline gap) is not in the original text → reading it as a surface gap is unconfirmed |
| **C-SEG** (waste > fresh) | When the two runs are in the document together, **whatever the distance**, for every pair of segments the midpoint z of the waste segment must be at most the midpoint z of the fresh segment + ε (`verifier.cpp:349-358`, `:374-378`) | Outside: non-potable piping and drain pipes do not pass through potable water **tanks** (B, S5). No rule on the vertical arrangement of pipe against pipe was found | **None**. Being global is itself the problem (§3-F8) |
| **C-SEP** | Runs of the same `redundancy_group` have a surface gap ≥ 1000 mm and do not share the same prefer tray | IEC §3.15 j,k / DNV Sec.2 I502: redundant supply and control cables take **different routes**, separated widely both vertically and horizontally as far as practicable. For the redundant cables of steering gear, over the whole length. **No number** | The ban on a shared tray: **same** (in intent). 1000 mm: **unconfirmed** |
| **C-SLOPE** | Slope of a waste segment ≥ `spec.slope_min` (0.02 where it is 0). A vertical segment passes if it goes down | ISO 15749-2 summary (B): branches 1:100–1:66.7, mains 1:66.7–1:50. On land (B): below 3 in, 1/4 in/ft = 2 %. How the heel and trim of a ship are taken into account was not confirmed | **Unconfirmed** (the 2 % slope equals the strictest end of the range in the summary, and the grounding clause was not read) |
| **C-ORTHO** | Pipe legs are ≤ 5° off an axis (port stubs excepted) | Not found (design convention) | **None** |
| **C-ELBOW** | Elbows are 45° or 90° ± 1° | Not found (design convention) | **None** |
| **C-STRAIGHT** | Straight length along the axis from a port ≥ 2×OD (after subtracting the fillet allowance of the next bend) | DNV C505 d: cables are supported so that they enter glands straight, so that the gland takes no mechanical force (no number) | Intent **same**; 2×OD **unconfirmed** |
| **C-ZONE** | Fails when it enters the B-Rep of a forbidden zone (a corridor that is not prefer) | IEC §3.15 g: cables are not placed inside cargo, ballast, fuel or water tanks (except those for equipment inside the tank). §3.15 g / DNV I501 a: away from heat sources (boilers, hot pipes) | It **can** be expressed (put tanks and heat sources in as forbidden zones). The distance from heat sources is **unconfirmed** (no number) |
| **C-CLASH**, **C-SEGMENTS**, **C-SPEC** | Integrity of the geometry and of the document | — | Not a subject of the rule comparison |
| (no predicate) **Penetrations** | The model has no penetrations | IEC §3.20: watertight decks and bulkheads are penetrated through watertight glands or flame-retardant packed boxes (transits), non-watertight bulkheads through glands or bushings. §3.15 p and Annex C: fire integrity. DNV C405: penetrations of A/B/F divisions must not impair the fire performance; guidance note: **40 % or less** of the transit's internal cross-section | **None** |
| (no predicate) **No piping on trays** | The tray net is for cables only | DNV C501: cable ladders, trays and pipes are not used for carrying water, oil or steam pipes (exceptions case by case) | **Same** as the model. All piping, not only waste water |

## 3. Findings

- **F1: a clause that does not exist.** `sources["segregation_mm.hv.lv_signal"]` in `packs/{automotive,marine,strict}.v1.json` is "IEC 60092-352 §6.3". The table of contents of the 3rd edition is §1 Scope, §2 Normative references, §3 Types, construction, installation and operating conditions of cables (§3.1–§3.29) and Annexes A–D. There is no §6. Where the value 200 came from is not known (C).
- **F2: the pack departs from DNV in two directions.** The HV side is looser (150 and 200 < 300) and the signal–power side is stricter (500 ≫ 50). The looser side is the direction in which "passed, but against the rule" can come out, so it bears on the honesty of the demo.
- **F3: a dead setting.** The only code that reads `bend_k` is `rule_pack.cpp:109` (by `grep`; one comment line in a test mentions only the name). Changing the value does not change the result of verification. For the pack to carry a physical ground, what is needed is not another value but **a place that uses it** (the `r_min_mm` of the scene generator, or a lower bound in C-BEND). That is a change to the verifier.
- **F4: marine.v1 = automotive.v1 + 500.** The only numeric difference between the two packs is `lv_power`↔`lv_signal` (both directions), 500 against 50. And the acceptable value of the DNV guidance note is 50. So `automotive.v1` is the one that equals DNV, and `marine.v1` departs from it. The name `marine.v1` suggests a ground, but there is none.
- **F5: tray fill.** 0.4 was not found as a tray limit anywhere in IEC or DNV. That it is the same number as the 40 % of cable pipes and penetration transits is either a coincidence or a value borrowed from a different object. The constraint IEC puts on bunches is **thermal derating by single layer and by touching or spaced**, and touching multiple layers are not in the tables ("must be determined by an appropriate method"). In the present model, which does not treat current ratings, C-FILL is only a geometric proxy.
- **F6: the definitions of support spacing differ.** The IEC 400 mm is "between supports (tray plates, brackets, ladders)"; DNV Table C3 is "between fixing points (clips, straps)" and grows 3 times on horizontal trays. The verifier's C-CLIP is "the longest unsupported stretch of the true centreline", so on a tray the support is continuous. So the meaning, **which predicate keeps which clause**, has to be fixed first (the present reading is that a free stretch off the tray corresponds to the IEC support spacing; that reading is the judgement of this review).
- **F7: no piping on trays agrees with the model.** This is a design condition of the pipe corridor net: pipe corridors must be **separate** from the cable tray net. "A waste pipe cannot ride a tray" is wording limited to waste water, so it is read as widened to all piping.
- **F8: the global rule for waste water and fresh water.** There seems to be one physical motive: to prevent leaking waste water from falling **from above** onto a fresh water pipe (an inference of this review, without a source). That risk exists only where the vertical projections overlap. But the code demands "waste z ≤ fresh z" also for pairs on different decks and tens of metres apart. The moment a waste pipe that comes from the accommodation (above) and a fresh water pipe of the engine room (below) are together, it fails in any arrangement.
- **F9: penetrations.** In a whole-ship scene the penetrations of decks and bulkheads tie the paths of pipes and cables strongly, but the model does not know penetrations. The grounds go as far as the existence of watertight glands and fire transits and the 40 % filling guidance.
- **F10: tanks are forbidden zones.** IEC §3.15 g is a ground that cables do not pass inside cargo, ballast, fuel or water tanks. The tank solids of the demo ship (PSV) can be put in as C-ZONE forbidden zones (no code change). This is a condition for the ship scene generator.

## 4. What went into the new pack

In the new pack `marine.dnv.v1` (`marine.v1` stays as it is), **only the values that have a clause tag are given as grounds, and the values without one are written as unconfirmed.** No value is invented. Candidates for confirmation (grade A):

| Key | Value | Tag |
|---|---|---|
| `clip_span_mm.cable` | 400 | IEC 60092-352:2005 §3.19 (support spacing of horizontal runs). To be confirmed again with a licensed copy |
| `segregation_mm.hv.lv_power`, `.hv.lv_signal` (both directions) | 300 | DNV Rules 2007-01 Pt.4 Ch.8 Sec.10 C202 b (partition and pipe exception). To be confirmed again with the current edition |
| `segregation_mm.lv_power.lv_signal` (both directions) | 50 | DNV 2007-01 Sec.10 C203 guidance note (unscreened control cables, "acceptable" on a tray). **An acceptable value, not a required one** |
| Table of cable bend multiples (multiples of D by construction) | 4/6/8 D, HV 9/12 D | IEC §3.18 Tables 4 and 4A, DNV C504 Table C2 |

The rest (the fresh water, waste water, fuel and air rows, pipes 1500, `tray_fill_max`, redundancy 1000, slope and so on) is unconfirmed. `scripts/pack_lint.mjs` lets a string that says "unconfirmed" pass too, so the lint **counts the keys by tag grade and shows the counts** (the lint is a script and does not touch the verifier or the bench).
**Caution:** the kernel does not read the `bend_k` of the new pack (F3), so putting it in does not change the result of verification. The note of the pack says so.

## 5. Proposed changes to the verifier's rules, and what was adopted

**Adopted:** (A) **A1**: localisation, `w` = the pack's fresh water↔waste water separation. (C) **C3**: the scene generator uses `bend_k`. (B) was solved by the new pack, and (D) was not changed. What follows is the proposals as they were before adoption.

With any of the proposals **the corpus baseline can move** (`solved 626, illegal 0`).

**(A) Waste water and fresh water: global → local.** Instead of the present rule, "fail when the waste segment is above the fresh segment" applies only when the **gap in plan projection** of the two segments (radii subtracted) is within `w`. Outside `w`, above or below does not matter.

| Proposal | `w` | Ground | Effect |
|---|---|---|---|
| A1 | the required fresh water↔waste water separation (50 mm now) | only where they cross or run alongside | The loosest. It prevents only a waste pipe of an upper deck meeting a fresh water pipe below |
| A2 | 300 mm | a generous fall range (arbitrary, no ground) | In between |
| A3 | none (keep) | — | Waste water and fresh water cannot coexist over a whole ship. The demo loses a system (waste water or fresh water) |

The recommendation of this review is to **localise with A1 or A2 and mark `w` as unconfirmed**. That either value has no source is written as it is in the demo documents.

**(B) The separation matrix.** It is a matter of the values, not of the pack mechanism, so a new pack solves it (no change to the verifier). Using the new pack in the demo makes HV↔low voltage stricter at 300 and power↔signal looser at 50.

**(C) Whether to make `bend_k` used (F3).** (C1) Leave it as it is and state that the pack's values are for annotation. (C2) Make C-BEND use the **larger** of `spec.r_min_mm` and `pack multiple × OD` as the lower bound. C2 can turn into failures the specs of the corpus whose `r_min_mm` is smaller than the pack multiple (according to a test comment the HV cable of the corpus has OD 24 and `bend_k` 8, so it is estimated at 192 mm, while IEC Table 4A says 9–12D. The actual `r_min_mm` of the corpus specs was not opened in this review). The corpus baseline can move.

**(D) The definition of C-CLIP (F6).** Keep the present definition and correct only the ground the pack names.

## 6. List of unconfirmed numbers (numbers for which no ground was found)

- cable↔fuel 200 and 300, cable↔fresh water and waste water 100 and 200, cable↔air 50 and 100, fresh water↔waste water 50, fuel↔piping 150 and 100: most of the separation matrix
- pipe support spacing 1500 mm, `clip_end_mm` 150, `tray_fill_max` 0.4
- redundancy separation 1000 mm (no number)
- waste water slope 2 % (ISO 15749-2 not confirmed), C-ORTHO 5°, C-ELBOW 45/90 ± 1°, C-STRAIGHT 2×OD
- the distance of cables from heat sources and fuel pipes
- the rule on the vertical arrangement of waste water and fresh water (the localisation `w`)

## 7. Limits of this review

- The current DNV (only the 2007 edition was read), the 2025 edition of IEC 60092-352, ISO 15749, ISO 15748 and DNV Pt.4 Ch.6 (piping) were not read. **The piping side has practically no ground.** When a clause or a document is obtained, the C and B of this document become A.
- IEC 60092-352 was read from an unofficial copy. The values are cross-checked by DNV 2007 Table C2 (the same values as IEC Table 4), but for the other clauses (§3.15, §3.19, §3.20, Tables A.6–A.8) that copy is the only source.
- This document is not a proof of compliance with a standard. For the demo on a virtual ship to say "this rule clause was kept", a licensed copy and the current edition must be checked. All that can be said now is "the values from these clauses were used, and the rest is unconfirmed".
