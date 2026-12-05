"""Training-only root MCTS with deterministic, terminal policy rollouts.

All root proposals get one visit, as in gen_search's root coverage phase.
The frozen student controls every action after the forced root action. No value
head or hidden candidate data is consulted to score a leaf.
"""
import numpy as np
import gen_env as E
import gen_search as S


def complete(env, state, model):
    while not env.terminal(state):
        obs = env.observation(state)
        state = env.step(state, E.select(obs, model.predict(obs)[0]))
    final, read = env.finish(state)
    return state, final, read


def search(env, state, model, progress=None):
    obs = env.observation(state)
    q, _ = model.predict(obs)
    incumbent = E.select(obs, q)
    actions = S.shortlist(obs, q, offset=len(state.attempted))
    if incumbent not in actions or not actions:
        raise ValueError("root proposals must include the incumbent")
    records, values = [], []
    for action in actions:
        branch = env.step(state, action)
        end, final, read = complete(env, branch, model)
        gain = len(final.sol) - len(state.sol)
        values.append(gain)
        records.append(dict(action=action, routed=len(final.sol), before_final=len(end.sol),
                            attempts=list(end.attempted), accepted=list(end.accepted),
                            refused=list(end.refused), sol=list(final.sol), final_read=read))
        if progress:
            progress(action, len(final.sol))
    best = max(range(len(actions)), key=lambda i: (values[i], actions[i] == incumbent, -actions[i]))
    return int(actions[best]), obs, np.asarray(actions, np.int64), np.asarray(values, np.float32), {
        "simulations": len(actions), "root_depth": 1, "actions": actions,
        "visits": [1] * len(actions), "targets": values, "incumbent": incumbent,
        "chosen": int(actions[best]), "rollouts": records,
        "terminal_return": True, "bootstrap_value": False, "training_only": True}


def centered(ids, values, incumbent):
    where = np.flatnonzero(ids == incumbent)
    if len(where) != 1:
        raise ValueError("exactly one incumbent target is required")
    return np.asarray(values - values[int(where[0])], np.float32)
