"""RZ: the planning noise floor at 500 runs (docs/orders/rz-noise500-order.md).

RY's one ES generation over a price on X100 found per-cell F300 spreads of 3.9-4.7 runs between its samples and almost
no rank agreement between cells. RZ measures how large a spread the planners give with nothing changed in what they
compute: two perturbations that change no model, no price, no rule and no information, only the arbitrary choices of
a CP-SAT solve.

  seeded(seed)   the random seed of gen_omplan.master's two CP-SAT solves (n2_gen.SEED, BASE_SEED in every round
                 before RZ) while a planner of ARMS plans; BASE_SEED again when the plan ends. plan_run with seed 1 is
                 gen_omcost.plan_run itself (a guard of the official run: RV's rows).
  finish(...)    gen_env.Environment.finish with the seed of its CP-SAT solve as an argument; finish(env, state, 1) is
                 env.finish(state) (a guard of the official run: RW's F300).

What a seed cannot change: the environment's repair (det 0.05, its own seed 1, gen_env), the order the plan's
candidates are made in (n2_gen.exp_block), the learned table, the budget, the start. A plan changes only through what
the master returns. Nothing here learns and nothing here reads the u1 truth.
"""
import contextlib
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_env as E
import gen_omcost as C
import gen_omplan as P

A, G = E.A, E.G
ARMS = ("X100", "X30E")             # RU's planners whose plan noise RZ measures (gen_omcost.ARMS)
BASE_SEED = 1                       # n2_gen.SEED of every master before RZ, and the environment finish's seed


@contextlib.contextmanager
def seeded(seed):
    """n2_gen.SEED = seed inside the block (gen_omplan.master reads it at each of its two solves), BASE_SEED after."""
    if G.SEED != BASE_SEED:
        raise RuntimeError(f"the master seed is {G.SEED}, not {BASE_SEED}, before a seeded plan")
    G.SEED = int(seed)
    try:
        yield
    finally:
        G.SEED = BASE_SEED


def plan_run(env, meta, qtab, arm, seed):
    """gen_omcost.plan_run of arm (one of ARMS) with the master's seed: (the last state, the path)."""
    if arm not in ARMS:
        raise KeyError(f"RZ measures no plan noise of {arm}")
    with seeded(seed):
        return C.plan_run(env, meta, qtab, arm)


def cost(arm, path):
    """The master's deterministic time a path of arm was given (gen_omcost.spec_cost)."""
    return sum(C.spec_cost(C.ARMS[arm], x) for x in path)


def finish(env, state, seed):
    """gen_env.Environment.finish with the seed of its solve as an argument: one CP-SAT worker, det env.final_det, the
    state's solution as hint, the visible candidates and their revealed rows. finish(env, state, 1) is env.finish."""
    t0 = time.perf_counter()
    inst, old, new = A.sub_instance(env.public_pool(state), env.rows(state), env.visible(state))
    sol, info = A.solve(inst, workers=1, seed=int(seed), det=env.final_det, hint=[new[c] for c in state.sol])
    if info["legalized"]:
        raise RuntimeError("final solve failed surrogate legality")
    answer = tuple(sorted(old[c] for c in sol)) if len(sol) > len(state.sol) else state.sol
    final = E.State(state.attempted, state.accepted, state.refused, answer, True)
    env.assert_valid(final)
    seconds = time.perf_counter() - t0
    env.work["final_solve_calls"] += 1
    env.work["final_solve_s"] += seconds
    return final, dict(info, total_s=seconds)
