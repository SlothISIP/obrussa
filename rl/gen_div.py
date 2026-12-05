"""RM: diverse root proposals and common-random-number perturbed terminal rollouts.

Training and diagnosis only. A student evaluation never calls this module except
`complete(..., seed=s)` for the registered perturbed-selection noise floor.
Every function is deterministic given its arguments.
"""
import numpy as np
import gen_env as E

TEMPERATURE = .05
KIND_NAMES = {0: "B", E.A.W: "W", E.A.Z: "Z", E.A.Z | E.A.W: "ZW", E.A.P: "P", E.A.P | E.A.W: "PW"}


def kind_name(bits):
    return KIND_NAMES.get(int(bits), str(int(bits)))


def diverse(obs, q, h, kinds, run_of, width=10):
    """Root proposals spread over slot kinds and runs, then labels of where each came from.

    Order: the student's argmax (the incumbent, E.select's tie rule), its second,
    the public heuristic's argmax, the student's argmax inside every slot kind
    present, then the student's best slot of each further run (runs not yet
    proposed, by their best slot's score) until `width`.
    """
    live = np.flatnonzero(obs["mask"])
    by_q = sorted(live.tolist(), key=lambda c: (-float(q[c]), c))
    out, why = [], []

    def add(c, label):
        if c not in out and len(out) < width:
            out.append(int(c))
            why.append(label)
    if not by_q:
        return out, why
    add(by_q[0], "inc")
    if len(by_q) > 1:
        add(by_q[1], "q2")
    add(min(live.tolist(), key=lambda c: (-float(h[c]), c)), "h1")
    for bits in sorted({int(kinds[c]) for c in by_q}):
        add(next(c for c in by_q if int(kinds[c]) == bits), "kind:" + kind_name(bits))
    seen = {int(run_of[c]) for c in out}
    for c in by_q:
        if len(out) >= width:
            break
        if int(run_of[c]) not in seen:
            seen.add(int(run_of[c]))
            add(c, "run")
    return out, why


def noise(seed, step, n):
    """Gumbel noise shared by every branch at the same attempt index (common random numbers)."""
    return np.random.default_rng([int(seed), int(step)]).gumbel(size=n)


def choose(obs, q, step, seed=None, temperature=TEMPERATURE):
    if seed is None:
        return E.select(obs, q)
    return E.select(obs, np.asarray(q, np.float64) / temperature + noise(seed, step, len(q)))


def complete(env, state, model, seed=None, temperature=TEMPERATURE):
    """Continue to the attempt budget with the frozen student, then the common finish.
    seed=None is gen_return.complete exactly; a seed perturbs every later choice."""
    while not env.terminal(state):
        obs = env.observation(state)
        state = env.step(state, choose(obs, model.predict(obs)[0], len(state.attempted), seed, temperature))
    final, read = env.finish(state)
    return state, final, read
