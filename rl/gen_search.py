"""Training-only deterministic PUCT. It never runs inside a student evaluation."""
import math
import numpy as np
import gen_env as E


def shortlist(obs, q, width=6, offset=0):
    live = np.flatnonzero(obs["mask"])
    if len(live) <= width:
        return live.tolist()
    h = E.heuristic(obs)
    pq = sorted(live.tolist(), key=lambda c: (-float(q[c]), c))
    ph = sorted(live.tolist(), key=lambda c: (-float(h[c]), c))
    out = []
    for c in pq[:2] + ph[:2] + [int(live[(offset * 997 + len(live) // 3) % len(live)]),
                               int(live[(offset * 997 + 2 * len(live) // 3) % len(live)])] + pq:
        if c not in out:
            out.append(c)
        if len(out) == width:
            break
    return out


def search(env, state, model=None, sims=12, depth=2):
    nodes, terminal_returns = {}, {}
    def node(st):
        if st not in nodes:
            obs = env.observation(st)
            q, v = model.predict(obs) if model else (E.heuristic(obs), 0.)
            acts = shortlist(obs, q, offset=len(st.attempted))
            raw = np.asarray([q[a] for a in acts], float)
            prior = np.exp(raw - raw.max()) if len(raw) else raw
            if len(prior):
                prior /= prior.sum()
            nodes[st] = dict(obs=obs, acts=acts, prior=prior, n=np.zeros(len(acts), int),
                             w=np.zeros(len(acts)), v=max(0., min(float(v), len(env.dc.runs) - len(st.sol))))
        return nodes[st]
    root = node(state)
    for it in range(sims):
        st, path = state, []
        for d in range(depth):
            if env.terminal(st):
                break
            nd = node(st)
            if not nd["acts"]:
                break
            # Every root proposal is visited within, never in addition to, the simulation budget.
            if d == 0 and (nd["n"] == 0).any():
                j = int(np.flatnonzero(nd["n"] == 0)[0])
            else:
                q = np.divide(nd["w"], nd["n"], out=np.zeros(len(nd["n"])), where=nd["n"] > 0)
                u = nd["prior"] * math.sqrt(1 + nd["n"].sum()) / (1 + nd["n"])
                j = int(np.argmax(q + 1.5 * u))
            path.append((nd, j, len(st.sol)))
            st = env.step(st, nd["acts"][j])
        if env.terminal(st):
            if st not in terminal_returns:
                terminal_returns[st] = len(env.finish(st)[0].sol)
            endpoint, v = terminal_returns[st], 0.
        else:
            endpoint, v = len(st.sol), .25 * node(st)["v"]
        for nd, j, start in path:
            nd["n"][j] += 1
            nd["w"][j] += endpoint - start + v
    measured = np.flatnonzero(root["n"] > 0)
    values = root["w"][measured] / root["n"][measured]
    actions = np.asarray(root["acts"], np.int64)[measured]
    # Keep the student's action on an exact tie if measured; otherwise slot-ID order.
    incumbent = E.select(root["obs"], model.predict(root["obs"])[0] if model else E.heuristic(root["obs"]))
    best = max(range(len(actions)), key=lambda i: (values[i], actions[i] == incumbent, -actions[i]))
    return int(actions[best]), root["obs"], actions, values.astype(np.float32), {
        "simulations": sims, "depth": depth, "actions": actions.tolist(), "visits": root["n"][measured].tolist(),
        "targets": values.tolist(), "incumbent": incumbent, "chosen": int(actions[best]),
        "short_horizon_bootstrap": True, "training_only": True}
