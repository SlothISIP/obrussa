"""Round RH paired expert-iteration labels with actual frozen-policy completion checks.

Both teachers see identical legal states. Search proposes an action; a deterministic completion check protects the
incumbent action. Policy labels are one-hot verified improvements, value labels are completed routed fractions.
Only candidate IDs enter actions. No torch, new geometry, or held-out cells.
"""
import time
import numpy as np
import as_env as E


class CheckedGame(E.Game):
    def final(self, state):
        sol = super().final(state)
        if sorted(sol) != sorted(self.solution(state)):
            raise RuntimeError("capacity teacher lost a chosen candidate")
        return sol


def complete(game, state, policy, context):
    """The frozen student's deterministic K8/S8 continuation, retaining every forced choice."""
    fixed = game.solution(state)
    while not game.done(state):
        root = E.Search(game, policy, context, 8, K=8).run(state)
        state = game.step(state, E.Search.pick(root).act)
    sol = sorted(game.final(state))
    if not set(fixed) <= set(sol) or not game.inst.evaluate(sol)["valid"]:
        raise RuntimeError("invalid or missing forced completion")
    return sol


def verified_choice(baseline, solutions):
    """Completed run count is primary. Preserve the incumbent on ties, then stable candidate index."""
    if baseline not in solutions:
        raise ValueError("missing incumbent completion")
    return max(solutions, key=lambda a: (len(solutions[a]), a == baseline, -a))


def collect(inst, weights, max_states=24, sims=96, progress=None):
    game = CheckedGame(inst, capacity_mask=True)
    policy = E.NetNP(weights)
    context = policy.prep(game)
    states, actions = [], []
    state = game.init()
    while not game.done(state):
        root = E.Search(game, policy, context, 8, K=8).run(state)
        action = E.Search.pick(root).act
        if state.n_alive >= 2:
            states.append(state)
            actions.append(action)
        state = game.step(state, action)
    baseline_sol = sorted(game.final(state))
    if not inst.evaluate(baseline_sol)["valid"]:
        raise RuntimeError("invalid source trajectory")
    selected = np.linspace(0, len(states) - 1, min(max_states, len(states)), dtype=int) if states else []
    data = {"policy": [], "diverse": []}
    records = []
    started = time.perf_counter()
    for n, position in enumerate(selected):
        st, incumbent = states[position], actions[position]
        idx, dyn, glob = game.dyn(st)
        logits = policy.logits(context, st, idx, dyn, glob)
        top8 = set(int(a) for a in idx[np.lexsort((idx, -logits))[:8]])
        if incumbent not in top8:
            raise RuntimeError("source action is not in current policy support")
        # The source trajectory is the exact continuation for its own action.
        cache = {incumbent: baseline_sol}
        roots = {}
        for arm in data:
            search = E.Search(game, policy, context, sims, K=8, teacher=True, lam=.5, proposal=arm, visit_once=True)
            root = search.run(st)
            if sum(c.N for c in root.kids) != sims or any(c.N < 1 for c in root.kids):
                raise RuntimeError("unvisited root proposal or unpaid simulation")
            if not top8 <= {c.act for c in root.kids}:
                raise RuntimeError("incumbent top8 support removed")
            nominations = {incumbent, E.Search.pick(root).act,
                           max(root.kids, key=lambda c: (c.W / c.N, c.P, -c.act)).act}
            roots[arm] = (root, nominations, dict(search.work))
        completion_wall = 0.
        for action in sorted(set.union(*(v[1] for v in roots.values())) - cache.keys()):
            t0 = time.perf_counter()
            cache[action] = complete(game, game.step(st, action), policy, context)
            completion_wall += time.perf_counter() - t0
        for arm, (root, nominations, work) in roots.items():
            choice = verified_choice(incumbent, {a: cache[a] for a in nominations})
            if len(cache[choice]) < len(baseline_sol):
                raise RuntimeError("verified teacher regressed")
            acts = np.array([c.act for c in root.kids], dtype=np.int64)
            probs = (acts == choice).astype(np.float64)
            target = len(cache[choice]) / game.g.nr
            sample = {"alive": np.packbits(st.alive), "acts": acts, "probs": probs,
                      "dyn": root.D[root.order], "glob": root.G, "z": target, "q": target}
            if not np.isclose(probs.sum(), 1) or not st.alive[acts].all() or len(set(acts)) != len(acts):
                raise RuntimeError("invalid teacher action mapping")
            data[arm].append(sample)
            records.append({"state": n, "source_position": int(position), "chosen_before": len(st.chosen), "arm": arm,
                            "incumbent": int(game.g.ids[incumbent]), "selected": int(game.g.ids[choice]),
                            "baseline_routed": len(baseline_sol), "routed": len(cache[choice]),
                            "delta": len(cache[choice]) - len(baseline_sol), "outside_label": choice not in top8,
                            "proposals": len(root.kids), "outside_proposals": sum(c.act not in top8 for c in root.kids),
                            "outside_visit_mass": sum(c.N for c in root.kids if c.act not in top8) / sims,
                            "forced_visits": len(root.kids), "work": work,
                            "shared_completion_wall_s": completion_wall,
                            "prefix": game.solution(st), "selected_solution": cache[choice],
                            "nominees": [{"candidate": int(game.g.ids[a]), "routed": len(cache[a]), "solution": cache[a]} for a in sorted(nominations)]})
        if progress:
            progress(n + 1, len(selected), time.perf_counter() - started)
    return game.g, data, {"states": len(selected), "source_decisions": len(game.solution(state)), "baseline_routed": len(baseline_sol),
                          "baseline_solution": baseline_sol, "records": records, "work": game.work,
                          "policy_target": "verified-onehot", "value_target": "frozen-policy-S8-completion"}
