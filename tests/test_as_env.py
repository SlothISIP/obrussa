"""M-2 tests (docs/orders/m2-agent-order.md): the assignment game, its features, the weight file, the PUCT search, the teacher's
samples, the split between the process that searches and the process that trains. Reads the fit cells f1-n25-s0, f2-n25-s1,
f1-n100-s0 of build/as1 (frozen M-1b data); never a validation or test cell.
  python tests/test_as_env.py
`scripts/as2_ablate.py` runs this file against mutated copies of the sources (AS2_RL names the directory)."""
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
import frozen

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.environ.get("AS2_RL") or os.path.join(REPO, "rl")
sys.path.insert(0, RL)
import numpy as np  # noqa: E402
import as1  # noqa: E402
import as_env as E  # noqa: E402
import as_gen  # noqa: E402
import as_run  # noqa: E402
import assign_scale as A  # noqa: E402
import assign_sparse as S  # noqa: E402

PY = sys.executable
ROOT = os.path.join(REPO, "build", "as1")
CELLS = ("f1-n25-s0", "f2-n25-s1", "f1-n100-s0")
_CACHE = {}


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def real(name):
    if name not in _CACHE:
        _CACHE[name] = as1.load_cell(ROOT, name)[0]
    return _CACHE[name]


def synth(seed, runs=8, per=3, p=0.25):
    """A small instance with random conflicts and no C-FILL rows."""
    rnd = random.Random(seed)
    cands, pairs = [], []
    for r in range(runs):
        pairs.append({"spec": "S0"})
        for j in range(per):
            cands.append({"id": len(cands), "pair": r, "S": 100.0 + 50.0 * rnd.random(), "L": 1000.0 + 100.0 * rnd.random(), "B": rnd.randint(0, 6),
                          "fill": {"own": [], "mem": {}}, "seq": j, "slot": rnd.randint(-1, 1)})
    pool = {"eps": 0.05, "cands": cands, "pairs": pairs, "specs": {"S0": {"area": 1.0, "ds": "1", "limit": 0.4, "od": 10.0}}, "k": per, "lanes": 1}
    fails = {}
    for a in cands:
        for b in cands:
            if a["pair"] < b["pair"] and rnd.random() < p:
                fails[(a["id"], b["id"])] = fails[(b["id"], a["id"])] = "C-CLASH"
    return S.SparseInstance(pool, fails)


def rand_weights(seed=0, scale=0.2):
    rng = np.random.default_rng(seed)
    return {k: (rng.standard_normal(s) * scale).astype(np.float32) for k, s in E.tensor_shapes().items()}


def alive_by_hand(inst, g, chosen):
    """The alive set from the definition: nobody chosen conflicts with it and no chosen candidate shares its run."""
    out = np.ones(g.n, dtype=bool)
    for i in chosen:
        c = int(g.ids[i])
        for j in range(g.n):
            cj = int(g.ids[j])
            if cj == c or cj in inst.conf[c] or inst.run_of[cj] == inst.run_of[c]:
                out[j] = False
    return out


class GameRules(unittest.TestCase):
    def test_a_step_kills_conflicts_and_run_mates_and_the_degree_is_recounted(self):
        for seed in range(6):
            inst = synth(seed)
            game = E.Game(inst)
            g = game.g
            rnd = random.Random(seed)
            st = game.init()
            while not game.done(st):
                i = rnd.choice(np.nonzero(st.alive)[0].tolist())
                st = game.step(st, i)
                self.assertTrue((st.alive == alive_by_hand(inst, g, st.chosen)).all())
                self.assertEqual(st.n_alive, int(st.alive.sum()))
                for k in np.nonzero(st.alive)[0]:
                    self.assertEqual(int(st.deg[k]), sum(1 for y in inst.conf[int(g.ids[k])] if st.alive[list(g.ids).index(y)]))

    def test_a_finished_game_holds_one_candidate_per_run_and_no_conflict(self):
        for seed in range(6):
            inst = synth(seed, runs=10)
            game = E.Game(inst)
            st = game.init()
            rnd = random.Random(seed)
            while not game.done(st):
                st = game.step(st, rnd.choice(np.nonzero(st.alive)[0].tolist()))
            sol = game.solution(st)
            self.assertEqual(len({inst.run_of[c] for c in sol}), len(sol))
            for c in sol:
                self.assertEqual(inst.conf[c] & set(sol), set())
            # maximal: nothing is left that could still be added
            for c in inst.ids:
                if c not in sol:
                    self.assertTrue(inst.run_of[c] in {inst.run_of[x] for x in sol} or inst.conf[c] & set(sol))

    @frozen.needs("as1")
    def test_the_h_rollout_takes_exactly_the_min_kill_set(self):
        for seed in range(6):
            inst = synth(seed, runs=12)
            game = E.Game(inst)
            ref, _ = A.min_kill(inst, "mk")
            self.assertEqual(sorted(game.solution(game.rollout_h(game.init()))), sorted(ref))
        for name in CELLS:
            inst = real(name)
            game = E.Game(inst)
            ref, _ = A.min_kill(inst, "mk")
            self.assertEqual(sorted(game.final(game.rollout_h(game.init()))), sorted(ref), name)

    @frozen.needs("as1")
    def test_the_final_assignment_passes_the_whole_document_recheck(self):
        inst = real("f1-n100-s0")
        game = E.Game(inst)
        rnd = random.Random(3)
        st = game.init()
        while not game.done(st):
            st = game.step(st, rnd.choice(np.nonzero(st.alive)[0].tolist()))
        sol = game.final(st)
        self.assertTrue(inst.evaluate(sol)["valid"])
        self.assertLessEqual(len(sol), len(st.chosen))

    def test_the_final_assignment_is_what_the_recheck_leaves(self):
        inst = synth(3, runs=10)
        game = E.Game(inst)
        st = game.rollout_h(game.init())
        self.assertGreater(len(st.chosen), 2)
        inst.legalize = lambda f: list(f)[:-1]
        self.assertEqual(game.final(st), sorted(game.solution(st))[:-1])
        pol = E.NetNP({k: v.astype(np.float64) for k, v in rand_weights(3).items()})
        v = E.Search(game, pol, pol.prep(game), 4)._value(st, None, None)
        self.assertAlmostEqual(v, (len(st.chosen) - 1) / game.g.nr, places=12)

    def test_the_rollout_from_a_partial_state_extends_it(self):
        inst = synth(2, runs=12)
        game = E.Game(inst)
        st = game.step(game.init(), 0)
        done = game.rollout_h(st)
        self.assertEqual(done.chosen[:1], (0,))
        self.assertTrue(game.done(done))


class Features(unittest.TestCase):
    @frozen.needs("as1")
    def test_the_graph_is_symmetric_and_has_no_edge_inside_a_run(self):
        for inst in (synth(1), real("f1-n25-s0")):
            g = E.Graph(inst)
            pairs = set()
            for i in range(g.n):
                for j in g.nbrs(i):
                    pairs.add((i, int(j)))
                    self.assertNotEqual(int(g.runk[i]), int(g.runk[j]))
            self.assertTrue(all((j, i) in pairs for i, j in pairs))
            self.assertEqual(len(pairs), 2 * inst.n_conflicts)

    @frozen.needs("as1")
    def test_static_features_are_finite_and_relative_to_the_run(self):
        g = E.Graph(real("f1-n100-s0"))
        self.assertEqual(g.X.shape, (g.n, E.F_STATIC))
        self.assertTrue(np.isfinite(g.X).all())
        for k in range(g.nr):
            idx = g.sib[k]
            self.assertAlmostEqual(float(g.X[idx, 0].min()), 0.0, places=9)       # log(S / the run's smallest S)
            self.assertAlmostEqual(float(g.X[idx, 1].min()), 0.0, places=9)       # rank within the run
            if len(idx) > 1:
                self.assertAlmostEqual(float(g.X[idx, 1].max()), 1.0, places=9)
            self.assertAlmostEqual(float(g.X[idx, 4].min()), 0.0, places=9)       # length against the run's shortest

    def test_the_fill_features_follow_their_definitions(self):
        inst = synth(11, runs=6)
        inst.fill_rows = [(0, "T", 50.0, {1: 20.0, 2: 10.0}, 100.0, False), (0, "U", 30.0, {}, 200.0, False), (1, "T", 10.0, {}, 100.0, True)]
        g = E.Graph(inst)
        self.assertEqual(g.X[0, 7], 2 / 4.0)                                     # two rows bind candidate 0
        self.assertAlmostEqual(float(g.X[0, 8]), 0.8, places=12)                 # the worst of (50 + 30) / 100 and (30 + 0) / 200
        self.assertAlmostEqual(float(g.X[0, 9]), 0.5, places=12)                 # its own share of the tightest row
        self.assertEqual((g.X[1, 7], g.X[1, 8], g.X[1, 9]), (1 / 4.0, 3.0, 0.0))     # a closed row counts as three times the limit
        self.assertEqual((g.X[2, 7], g.X[2, 8], g.X[2, 9]), (0.0, 0.0, 0.0))
        inst.fill_rows = [(0, "T", 500.0, {}, 100.0, False)]
        self.assertEqual(float(E.Graph(inst).X[0, 8]), 3.0)                      # capped at three times the limit

    @frozen.needs("as1")
    def test_the_real_fill_features_match_a_second_count(self):
        inst = real("f1-n100-s0")
        g = E.Graph(inst)
        ix = {c: i for i, c in enumerate(g.ids)}
        n, worst, own = np.zeros(g.n), np.zeros(g.n), np.zeros(g.n)
        for (j, _t, a, terms, cap, closed) in inst.fill_rows:
            i = ix[j]
            n[i] += 1
            worst[i] = 3.0 if closed else max(worst[i], min(3.0, (a + sum(terms.values())) / cap))
            own[i] = 0.0 if closed else max(own[i], a / cap)
        self.assertGreater(n.sum(), 100)
        self.assertTrue(np.allclose(g.X[:, 7], n / 4.0) and np.allclose(g.X[:, 8], worst) and np.allclose(g.X[:, 9], own))

    def test_the_lane_sequence_and_conflict_features_follow_their_definitions(self):
        inst = synth(12, runs=7, per=3)
        g = E.Graph(inst)
        cands = inst.pool["cands"]
        for i, c in enumerate(g.ids):
            self.assertAlmostEqual(float(g.X[i, 11]), cands[int(c)]["seq"] / 2.0, places=12)       # k = 3 sequences
            self.assertAlmostEqual(float(g.X[i, 12]), cands[int(c)]["slot"] / 1.0, places=12)      # one lane
            self.assertAlmostEqual(float(g.X[i, 2]), float(np.log1p(g.deg0[i])), places=12)
            self.assertAlmostEqual(float(g.X[i, 6]), 0.3, places=12)                                # three candidates a run
            mates = g.sib[g.runk[i]]
            self.assertAlmostEqual(float(g.X[i, 10]), float(np.log1p(g.deg0[mates].mean())), places=12)
            self.assertAlmostEqual(float(g.X[i, 3]), float(g.deg0[i] / max(g.deg0[mates].mean(), 1e-9) - 1.0), places=12)
            self.assertAlmostEqual(float(g.X[i, 5]), float((inst.bends[int(c)] - min(inst.bends[int(g.ids[m])] for m in mates)) / 10.0), places=12)

    @frozen.needs("as1")
    def test_the_rank_feature_runs_from_the_cheapest_candidate_of_a_run_to_the_dearest(self):
        g = E.Graph(real("f1-n100-s0"))
        for k in range(g.nr):
            idx = g.sib[k]
            r = g.X[idx, 1]
            if len(idx) == 1:
                self.assertEqual(float(r[0]), 0.0)
                continue
            o = np.argsort(g.score[idx], kind="stable")
            self.assertTrue(np.all(np.diff(r[o]) >= 0), "rank must not fall as the score rises")
            self.assertEqual((float(r.min()), float(r.max())), (0.0, 1.0))
            self.assertEqual(float(r[o[0]]), 0.0)

    @frozen.needs("as1")
    def test_dynamic_features_at_the_start_and_after_a_step(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        st = game.init()
        idx, D, G = game.dyn(st)
        self.assertEqual(D.shape, (game.g.n, E.F_DYN))
        self.assertEqual(list(G), [0.0, 1.0, 1.0, 1.0])
        self.assertTrue(np.allclose(D[:, 0], game.g.deg0 / game.g.md))
        self.assertTrue(np.allclose(D[:, 2], (game.g.cnt[game.g.runk] - 1.0) / 10.0))
        self.assertEqual(float(D[:, 3].min()), 0.0)
        st = game.step(st, int(idx[0]))
        idx2, D2, G2 = game.dyn(st)
        self.assertEqual(len(idx2), st.n_alive)
        self.assertEqual(G2[0], 1.0 / game.g.nr)
        self.assertAlmostEqual(G2[2], st.n_alive / game.g.n)
        self.assertTrue(np.isfinite(D2).all())
        self.assertTrue(((D2[:, 4] >= 0) & (D2[:, 4] <= 1)).all())
        for DD in (D, D2):
            o = np.argsort(DD[:, 0], kind="stable")                              # the rank rises with the alive degree
            self.assertTrue(np.all(np.diff(DD[o, 4]) >= 0))
            self.assertEqual((float(DD[:, 4].min()), float(DD[:, 4].max())), (0.0, 1.0))
            self.assertEqual(float(DD[o[0], 4]), 0.0)


class Weights(unittest.TestCase):
    def test_fnv64_is_fnv_1a(self):
        self.assertEqual(E.fnv64(b""), 14695981039346656037)
        self.assertEqual(E.fnv64(b"a"), 0xAF63DC4C8601EC8C)
        self.assertEqual(E.fnv64(b"foobar"), 0x85944171F73967E8)

    def test_a_weight_file_round_trips_and_its_id_follows_its_bytes(self):
        t = rand_weights(1)
        with tempfile.TemporaryDirectory() as d:
            p, q = os.path.join(d, "a.json"), os.path.join(d, "b.json")
            ida, idb = E.save_weights(p, t), E.save_weights(q, t)
            self.assertEqual(ida, idb)
            with open(p, "rb") as fa, open(q, "rb") as fb:
                self.assertEqual(fa.read(), fb.read())
            self.assertEqual(E.model_id(p), ida)
            self.assertRegex(ida, r"^as-[0-9a-f]{16}$")
            with open(p, "rb") as f:
                raw = f.read()
            h = 0xCBF29CE484222325                                                # FNV-1a 64, written out again
            for byte in raw:
                h = ((h ^ byte) * 0x100000001B3) % (1 << 64)
            self.assertEqual(ida, "as-%016x" % h)
            w = E.load_weights(p)
            for k, v in t.items():
                self.assertTrue((w[k] == v.astype(np.float64)).all(), k)
            t2 = {k: v.copy() for k, v in t.items()}
            t2["pol2.bias"][0] = np.nextafter(t2["pol2.bias"][0], np.float32(1.0))
            self.assertNotEqual(E.save_weights(q, t2), ida)

    def test_the_sigmoid_is_the_logistic_function_for_both_signs(self):
        for x in (-700.0, -30.0, -1.5, 0.0, 0.7, 30.0, 700.0):
            self.assertAlmostEqual(E._sigmoid(x), 1.0 / (1.0 + np.exp(-x)) if x > -700 else 0.0, places=12)

    def test_the_weight_file_is_canonical_json(self):
        t = rand_weights(2)
        raw = E.canonical_weights(t)
        top = json.loads(raw.decode("utf-8"), object_pairs_hook=lambda kv: [k for k, _ in kv])
        self.assertEqual(top, sorted(top))
        self.assertNotIn(b" ", raw)
        self.assertEqual(raw, E.canonical_weights(dict(reversed(list(t.items())))))

    def test_another_architecture_or_a_missing_tensor_is_refused(self):
        t = rand_weights(1)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.json")
            E.save_weights(p, t)
            j = jload(p)
            j["arch"]["width"] = 32
            with open(p, "w", encoding="utf-8") as f:
                json.dump(j, f)
            with self.assertRaises(AssertionError):
                E.load_weights(p)
            bad = {k: v for k, v in t.items() if k != "aux.bias"}
            with self.assertRaises(AssertionError):
                E.canonical_weights(bad)


class Search(unittest.TestCase):
    def setUp(self):
        self.w = E.NetNP(rand_weights(2))

    @frozen.needs("as1")
    def test_the_search_is_deterministic_and_its_solution_valid(self):
        w = {k: v.astype(np.float64) for k, v in rand_weights(2).items()}
        for name in ("f1-n25-s0", "f1-n100-s0"):
            inst = real(name)
            a, ia = E.agent_solve(inst, w, 6)
            b, ib = E.agent_solve(inst, w, 6)
            self.assertEqual(a, b)
            self.assertEqual(ia, ib)
            self.assertTrue(inst.evaluate(a)["valid"])
        inst = synth(4, runs=12)
        a, _ = E.agent_solve(inst, w, 6)
        self.assertEqual(a, E.agent_solve(inst, w, 6)[0])

    def test_without_simulations_the_agent_follows_the_policy(self):
        for seed in (5, 6):
            inst = synth(seed, runs=12)
            game = E.Game(inst)
            pol = E.NetNP({k: v.astype(np.float64) for k, v in rand_weights(3).items()})
            ctx = pol.prep(game)
            st = game.init()
            while not game.done(st):
                idx, D, G = game.dyn(st)
                lg = pol.logits(ctx, st, idx, D, G)
                st = game.step(st, int(idx[np.lexsort((idx, -lg))[0]]))
            sol, _s, _w = E.play(game, pol, ctx, 0)
            self.assertEqual(sorted(sol), sorted(game.final(st)))

    @frozen.needs("as1")
    def test_the_root_visits_add_up_to_the_simulations_and_the_pick_is_the_most_visited(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        pol = E.NetNP({k: v.astype(np.float64) for k, v in rand_weights(3).items()})
        ctx = pol.prep(game)
        for sims in (1, 5, 20):
            s = E.Search(game, pol, ctx, sims)
            root = s.run(game.init())
            self.assertEqual(sum(c.N for c in root.kids), sims)
            self.assertEqual(root.kids and len(root.kids) <= E.K_ACTIONS, True)
            self.assertEqual(max(c.N for c in root.kids), E.Search.pick(root).N)
            self.assertAlmostEqual(sum(c.P for c in root.kids), 1.0, places=12)

    def test_a_small_difference_of_value_moves_the_visits_because_q_is_normalised(self):
        inst = synth(9, runs=10, per=4, p=0.1)
        game = E.Game(inst)
        idx, _D, _G = game.dyn(game.init())
        target = int(np.sort(idx)[2])                       # all logits tie, so the K = 4 actions are the four lowest ids

        class Fake:
            has_value = True

            def prep(self, game):
                return None

            def logits(self, ctx, st, idx, D, G):
                return np.zeros(len(idx))

            def value(self, ctx, st, idx, G):
                return 0.50 + 0.02 * (st.chosen[0] == target)

        root = E.Search(game, Fake(), None, 40, K=4).run(game.init())
        by_act = {c.act: c.N for c in root.kids}
        self.assertEqual(sum(by_act.values()), 40)
        self.assertGreaterEqual(by_act[target], 20, by_act)

    def test_the_pick_breaks_a_tie_by_prior_then_by_the_lower_index(self):
        root = E.Node(None)
        a, b, c = E.Node(None, 7, 0.3), E.Node(None, 5, 0.3), E.Node(None, 9, 0.4)
        for n in (a, b, c):
            n.N = 4
        root.kids = [a, b, c]
        self.assertEqual(E.Search.pick(root).act, 9)
        c.N = 3
        self.assertEqual(E.Search.pick(root).act, 5)
        b.N = 3
        self.assertEqual(E.Search.pick(root).act, 7)

    def test_one_alive_action_needs_no_search(self):
        inst = synth(7, runs=1, per=1)
        game = E.Game(inst)
        pol = E.NetNP({k: v.astype(np.float64) for k, v in rand_weights(3).items()})
        sol, samples, work = E.play(game, pol, pol.prep(game), 8, teacher=True, rng=np.random.default_rng(0))
        self.assertEqual(sol, [0])
        self.assertEqual(samples, [])
        self.assertEqual(work["sims"], 0)

    @frozen.needs("as1")
    def test_the_teacher_value_is_the_rollout_fraction_for_the_h_prior(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        pol = E.HPolicy()
        s = E.Search(game, pol, None, 4, teacher=True)
        st = game.step(game.init(), 3)
        idx, D, G = game.dyn(st)
        want = len(game.final(game.rollout_h(st))) / game.g.nr
        self.assertAlmostEqual(s._value(st, idx, G), want, places=12)

    @frozen.needs("as1")
    def test_the_teacher_mixes_network_and_rollout(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        pol = E.NetNP({k: v.astype(np.float64) for k, v in rand_weights(3).items()})
        ctx = pol.prep(game)
        st = game.step(game.init(), 3)
        idx, D, G = game.dyn(st)
        roll = len(game.final(game.rollout_h(st))) / game.g.nr
        net = pol.value(ctx, st, idx, G)
        for lam in (0.0, 0.25, 1.0):
            s = E.Search(game, pol, ctx, 4, teacher=True, lam=lam)
            self.assertAlmostEqual(s._value(st, idx, G), lam * net + (1 - lam) * roll, places=12)
        self.assertAlmostEqual(E.Search(game, pol, ctx, 4)._value(st, idx, G), net, places=12)

    @frozen.needs("as1")
    def test_the_h_prior_prefers_the_fewest_alive_conflicts(self):
        for name in ("f1-n25-s0", "f1-n100-s0"):
            game = E.Game(real(name))
            st = game.init()
            for step in range(3):
                root = E.Search(game, E.HPolicy(), None, 0).run(st)
                idx = np.nonzero(st.alive)[0]
                self.assertEqual(int(st.deg[E.Search.pick(root).act]), int(st.deg[idx].min()))
                st = game.step(st, game.pick_h(st))

    @frozen.needs("as1")
    def test_a_terminal_leaf_is_worth_its_routed_fraction(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        st = game.rollout_h(game.init())
        pol = E.NetNP({k: v.astype(np.float64) for k, v in rand_weights(3).items()})
        v = E.Search(game, pol, pol.prep(game), 4)._value(st, None, None)
        self.assertAlmostEqual(v, len(game.final(st)) / game.g.nr, places=12)

    @frozen.needs("as1")
    def test_the_samples_of_a_teacher_game(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        pol = E.HPolicy()
        sol, samples, work = E.play(game, pol, None, 6, teacher=True, rng=np.random.default_rng(1), sample_moves=3)
        self.assertGreater(len(samples), 5)
        self.assertLessEqual(len(samples), work["decisions"])
        n = game.g.n
        for s in samples:
            alive = np.unpackbits(s["alive"])[:n].astype(bool)
            self.assertAlmostEqual(float(s["probs"].sum()), 1.0, places=9)
            self.assertTrue(alive[s["acts"]].all())
            self.assertEqual(s["dyn"].shape, (len(s["acts"]), E.F_DYN))
            self.assertEqual(s["glob"].shape, (E.F_GLOB,))
            self.assertGreaterEqual(len(s["acts"]), 2)
            self.assertTrue(0.0 < s["q"] <= 1.0)
        # the search value of the root: the mean leaf value of its simulations, and it is the H rollout's for the H prior
        root = E.Search(game, pol, None, 6, teacher=True).run(game.init())
        self.assertAlmostEqual(root.W / root.N, sum(c.W for c in root.kids) / sum(c.N for c in root.kids), places=12)
        self.assertTrue(inst.evaluate(sol)["valid"])

    @frozen.needs("as1")
    def test_a_sample_row_describes_the_state_it_was_drawn_from(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        g = game.g
        _sol, samples, _w = E.play(game, E.HPolicy(), None, 6, teacher=True, rng=np.random.default_rng(2), sample_moves=3)
        for smp in samples[:12]:
            alive = np.unpackbits(smp["alive"])[:g.n].astype(bool)
            deg = np.array([int(alive[g.nbrs(i)].sum()) for i in range(g.n)])
            idx, D, G = game.dyn(E.State(alive, deg, (), int(alive.sum())))
            rows = D[np.searchsorted(idx, smp["acts"])]
            self.assertTrue(np.allclose(smp["dyn"], rows), "the dynamic features of the chosen actions")
            self.assertTrue(np.allclose(smp["glob"][1:], G[1:]))

    @frozen.needs("as1")
    def test_the_anchor_keeps_the_min_kill_choice_among_the_actions(self):
        class Against:
            has_value = False

            def prep(self, game):
                return None

            def logits(self, ctx, st, idx, D, G):
                return st.deg[idx].astype(np.float64)                   # prefers the most conflicted candidates

            def value(self, ctx, st, idx, G):
                raise RuntimeError

        for seed in (3, 4):
            inst = synth(seed, runs=10, per=4, p=0.2)
            game = E.Game(inst)
            st = game.init()
            h = game.pick_h(st)
            plain = E.Search(game, Against(), None, 0, K=3).run(st)
            anch = E.Search(game, Against(), None, 0, K=3, anchor=True).run(st)
            self.assertNotIn(h, [c.act for c in plain.kids])
            self.assertEqual(len(anch.kids), 3)
            self.assertIn(h, [c.act for c in anch.kids])
            self.assertEqual([c.act for c in anch.kids][:2], [c.act for c in plain.kids][:2])      # only the weakest action makes room
            self.assertAlmostEqual(sum(c.P for c in anch.kids), 1.0, places=12)
        game = E.Game(real("f1-n25-s0"))
        h = game.pick_h(game.init())
        self.assertIn(h, [c.act for c in E.Search(game, E.HPolicy(), None, 0, K=1, anchor=True).run(game.init()).kids])

    def test_the_evaluation_search_draws_nothing_even_when_asked_for_sample_moves(self):
        inst = synth(13, runs=10)
        game = E.Game(inst)
        pol = E.NetNP({k: v.astype(np.float64) for k, v in rand_weights(3).items()})
        ctx = pol.prep(game)
        self.assertEqual(E.play(game, pol, ctx, 4, sample_moves=3)[0], E.play(game, pol, ctx, 4)[0])

    @frozen.needs("as1")
    def test_the_teacher_is_random_only_through_the_generator(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        pol = E.HPolicy()
        a = E.play(game, pol, None, 6, teacher=True, rng=np.random.default_rng(5), sample_moves=4)
        b = E.play(game, pol, None, 6, teacher=True, rng=np.random.default_rng(5), sample_moves=4)
        self.assertEqual(a[0], b[0])
        self.assertTrue(all((x["acts"] == y["acts"]).all() and (x["probs"] == y["probs"]).all() for x, y in zip(a[1], b[1])))
        c = E.play(game, pol, None, 6, teacher=True, rng=np.random.default_rng(6), sample_moves=4)
        self.assertTrue(any(not (x["probs"].shape == y["probs"].shape and (x["probs"] == y["probs"]).all()) for x, y in zip(a[1], c[1])))


class Processes(unittest.TestCase):
    def run_py(self, args, **kw):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([PY, "-W", "ignore"] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=REPO, **kw)

    def test_the_searching_modules_never_import_torch(self):
        code = "import sys; sys.path.insert(0, %r); import as_env, as_gen, as_run; assert 'torch' not in sys.modules; print('ok')" % RL
        r = self.run_py(["-c", code])
        self.assertEqual(r.stdout.strip(), "ok", r.stderr[-500:])

    @frozen.needs("as1")
    def test_the_numpy_network_is_the_torch_network(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        g = game.g
        t = rand_weights(4)
        t["val2.weight"] = (t["val2.weight"] * 0.05).astype(np.float32)             # a value head the sigmoid does not saturate (it would read 1e-8)
        rng = np.random.default_rng(9)
        idx = np.sort(rng.choice(g.n, 40, replace=False))
        dyn, glob = rng.random((40, E.F_DYN)), rng.random(E.F_GLOB)
        with tempfile.TemporaryDirectory() as d:
            wp, ip, op = (os.path.join(d, n) for n in ("w.json", "in.npz", "out.npz"))
            E.save_weights(wp, t)
            np.savez(ip, X=g.X, indptr=g.indptr, indices=g.indices, runk=g.runk, idx=idx, dyn=dyn, glob=glob)
            r = self.run_py([os.path.join(RL, "as_learn.py"), "selftest", "--inp", ip, "--weights", wp, "--out", op])
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with np.load(op) as z:
                out = {k: z[k] for k in z.files}
            pol = E.NetNP(E.load_weights(wp))
            ctx = pol.prep(game)
            lg = pol.logits(ctx, None, idx, dyn, glob)
            v = pol.value(ctx, None, idx, glob)
            self.assertTrue(np.allclose(out["h64"], ctx["h"], rtol=1e-8, atol=1e-8))
            self.assertTrue(np.allclose(out["logit64"], lg, rtol=1e-8, atol=1e-8))
            self.assertAlmostEqual(float(out["value64"][0]), v, places=8)
            self.assertGreater(abs(v - pol.value(ctx, None, np.arange(g.n), glob)), 1e-4)        # the value depends on which candidates are alive
            self.assertTrue(np.allclose(out["h32"], ctx["h"], rtol=2e-3, atol=2e-3))
            self.assertTrue(np.allclose(out["logit32"], lg, rtol=2e-3, atol=2e-3))
            self.assertAlmostEqual(float(out["value32"][0]), v, places=3)

    @frozen.needs("as1")
    def test_prep_teach_train_eval_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            gdir, sfile, w0, w1, w2, log0, log1 = (os.path.join(d, n) for n in ("graphs", "s.npz", "w0.json", "w1.json", "w2.json", "l0.json", "l1.json"))
            for step in (["as_gen.py", "prep", "--root", ROOT, "--cell", "f1-n25-s0", "--labels", os.path.join(REPO, "rl", "data", "as1", "labels.json"), "--out", gdir],
                         ["as_gen.py", "teach", "--root", ROOT, "--cell", "f1-n25-s0", "--games", "2", "--sims", "4", "--seed", "1", "--out", sfile],
                         ["as_learn.py", "train", "--graphs", gdir, "--samples", sfile, "--out", w0, "--epochs", "3", "--arm", "EB", "--log", log0],
                         ["as_learn.py", "train", "--graphs", gdir, "--samples", sfile, "--out", w1, "--epochs", "3", "--init", w0, "--log", log1],
                         ["as_learn.py", "train", "--graphs", gdir, "--samples", sfile, "--out", w2, "--epochs", "0", "--init", w0]):
                r = self.run_py([os.path.join(RL, step[0])] + step[1:])
                self.assertEqual(r.returncode, 0, "%s: %s" % (step[:2], r.stderr[-800:]))
            self.assertNotEqual(E.model_id(w0), E.model_id(w1))
            self.assertEqual(E.model_id(w0), E.model_id(w2))                  # zero epochs from w0 writes w0 back: the init is loaded
            l0, l1 = jload(log0)["log"][-1], jload(log1)["log"][-1]
            for rec in (l0, l1):
                self.assertTrue(0.0 < rec["policy"] < 10.0 and 0.0 <= rec["value"] < 1.0, rec)      # a cross entropy and a squared error
            self.assertGreater(l0["aux"], 0.0)                                 # the arm with the auxiliary label
            self.assertEqual(l1["aux"], 0.0)                                   # the arm without it
            with np.load(sfile) as sz:
                self.assertTrue(((sz["z"] > 0) & (sz["z"] <= 1)).all())
                self.assertTrue(((sz["q"] > 0) & (sz["q"] <= 1)).all())
                self.assertEqual(sz["q"].shape, sz["z"].shape)
                self.assertTrue(np.allclose(sz["probs"].sum(1), 1.0))
            ev = os.path.join(d, "ev.json")
            r = self.run_py([os.path.join(RL, "as_run.py"), "eval", "--root", ROOT, "--weights", w1, "--sims", "4", "--names", "f1-n25-s0", "--out", ev])
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            res = jload(ev)
            self.assertEqual(res["model"], E.model_id(w1))
            self.assertTrue(res["cells"][0]["valid"])
            with np.load(os.path.join(gdir, "f1-n25-s0.npz")) as z:
                n_bk = int(z["y"].sum())
            self.assertEqual(n_bk, int(jload(os.path.join(REPO, "rl", "data", "as1", "labels.json"))["cells"]["f1-n25-s0"]["bk"]["routed"]))

    @frozen.needs("as1")
    def test_teach_is_a_function_of_the_cell_and_the_seed_and_labels_the_samples_with_the_games(self):
        graph = E.Graph(real("f1-n25-s0"))
        with tempfile.TemporaryDirectory() as d:
            files = {}
            for tag, seed in (("a", 1), ("b", 1), ("c", 2)):
                files[tag] = os.path.join(d, tag + ".npz")
                r = self.run_py([os.path.join(RL, "as_gen.py"), "teach", "--root", ROOT, "--cell", "f1-n25-s0", "--games", "2", "--sims", "4",
                                 "--seed", str(seed), "--out", files[tag]])
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with np.load(files["a"]) as za, np.load(files["b"]) as zb, np.load(files["c"]) as zc:
                for k in za.files:
                    self.assertTrue(np.array_equal(za[k], zb[k]), k)
                self.assertFalse(all(za[k].shape == zc[k].shape and np.array_equal(za[k], zc[k]) for k in ("acts", "probs", "z", "q")))
                games = jload(os.path.splitext(files["a"])[0] + ".json")["games"]
                self.assertEqual(sorted(set(np.round(za["z"], 12))), sorted({round(g["routed"] / graph.nr, 12) for g in games if g["samples"]}))
                self.assertEqual(sum(g["samples"] for g in games), len(za["z"]))
                for i in range(len(za["z"])):
                    alive = np.unpackbits(za["alive"][i])[:graph.n]
                    self.assertEqual(int((za["acts"][i] >= 0).sum()), min(E.K_ACTIONS, int(alive.sum())))
                    self.assertTrue(np.all(za["probs"][i][za["acts"][i] < 0] == 0.0))

    @frozen.needs("as1")
    def test_the_teach_tool_passes_the_anchor_to_the_search(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, "w.json")
            E.save_weights(w, rand_weights(3))
            out = {}
            for tag, extra in (("plain", []), ("anchor", ["--anchor"])):
                out[tag] = os.path.join(d, tag + ".npz")
                r = self.run_py([os.path.join(RL, "as_gen.py"), "teach", "--root", ROOT, "--cell", "f1-n25-s0", "--games", "1", "--sims", "4", "--seed", "1",
                                 "--weights", w, "--lam", "0.5", "--out", out[tag]] + extra)
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
            self.assertEqual((jload(out["plain"][:-4] + ".json")["anchor"], jload(out["anchor"][:-4] + ".json")["anchor"]), (False, True))
            with np.load(out["plain"]) as zp, np.load(out["anchor"]) as za:
                self.assertFalse(zp["acts"].shape == za["acts"].shape and np.array_equal(zp["acts"], za["acts"]))      # a net prior alone rarely ranks the H choice in its top K

    def test_decisions_with_fewer_than_k_actions_are_padded_and_do_not_break_the_trainer(self):
        inst = synth(21, runs=4, per=2, p=0.2)
        game = E.Game(inst)
        rows = []
        for seed in range(3):
            _sol, smp, _w = E.play(game, E.HPolicy(), None, 4, teacher=True, rng=np.random.default_rng(seed), sample_moves=2)
            for r in smp:
                r["z"] = 0.5
            rows += smp
        packed = as_gen.pack(rows, game.g.n, E.K_ACTIONS)
        self.assertTrue(np.all(packed["z"] == 0.5))
        self.assertTrue(np.array_equal(packed["q"], np.array([r["q"] for r in rows])))        # the search value is stored as the search value
        self.assertTrue(np.any(packed["q"] != 0.5))
        short = [i for i, r in enumerate(rows) if len(r["acts"]) < E.K_ACTIONS]
        self.assertTrue(short)
        for i in short:
            m = len(rows[i]["acts"])
            self.assertTrue((packed["acts"][i, :m] >= 0).all() and (packed["acts"][i, m:] == -1).all())
            self.assertTrue((packed["probs"][i, m:] == 0).all() and (packed["dyn"][i, m:] == 0).all())
        with tempfile.TemporaryDirectory() as d:
            gdir, sf, out, log = (os.path.join(d, n) for n in ("graphs", "s.npz", "w.json", "l.json"))
            os.makedirs(gdir)
            np.savez(os.path.join(gdir, "syn.npz"), **as_gen.graph_arrays(game.g))
            np.savez(sf, cell=np.array("syn"), **packed)
            r = self.run_py([os.path.join(RL, "as_learn.py"), "train", "--graphs", gdir, "--samples", sf, "--out", out, "--epochs", "2", "--log", log])
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            rec = jload(log)["log"][-1]
            self.assertTrue(np.isfinite([rec["policy"], rec["value"]]).all(), rec)
            self.assertTrue(all(np.isfinite(v).all() for v in E.load_weights(out).values()))

    @frozen.needs("as1")
    def test_the_trainer_fits_the_value_to_the_chosen_target(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        with tempfile.TemporaryDirectory() as d:
            gdir, s1, s2, w0 = (os.path.join(d, n) for n in ("graphs", "s1.npz", "s2.npz", "w0.json"))
            for step in (["as_gen.py", "prep", "--root", ROOT, "--cell", "f1-n25-s0", "--out", gdir],
                         ["as_gen.py", "teach", "--root", ROOT, "--cell", "f1-n25-s0", "--games", "2", "--sims", "4", "--seed", "3", "--out", s1]):
                r = self.run_py([os.path.join(RL, step[0])] + step[1:])
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
            E.save_weights(w0, rand_weights(5))
            with np.load(s1) as z:
                arrays = {k: z[k] for k in z.files}
            arrays["z"], arrays["q"] = np.full_like(arrays["z"], 1.0), np.full_like(arrays["q"], 0.25)
            np.savez(s2, **arrays)
            pol = E.NetNP(E.load_weights(w0))
            ctx = pol.prep(game)
            vs = np.array([pol.value(ctx, None, np.nonzero(np.unpackbits(a)[:game.g.n])[0], g) for a, g in zip(arrays["alive"], arrays["glob"])])
            want = {"z": float(np.mean((vs - 1.0) ** 2)), "q": float(np.mean((vs - 0.25) ** 2)), "mix": float(np.mean((vs - 0.625) ** 2))}
            self.assertGreater(abs(want["z"] - want["q"]), 0.05)
            for vt, w in want.items():
                log = os.path.join(d, vt + ".json")
                r = self.run_py([os.path.join(RL, "as_learn.py"), "train", "--graphs", gdir, "--samples", s2, "--out", os.path.join(d, "w_" + vt + ".json"),
                                 "--init", w0, "--lr", "0", "--epochs", "1", "--value-target", vt, "--log", log])
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
                rec = jload(log)
                self.assertEqual(rec["value_target"], vt)
                self.assertAlmostEqual(rec["log"][-1]["value"], w, delta=2e-3)

    @frozen.needs("as1")
    def test_sharpening_raises_the_visit_fractions_to_a_power_and_renormalises_them(self):
        inst = real("f1-n25-s0")
        game = E.Game(inst)
        with tempfile.TemporaryDirectory() as d:
            gdir, s1, s2, w0 = (os.path.join(d, n) for n in ("graphs", "s1.npz", "s2.npz", "w0.json"))
            for step in (["as_gen.py", "prep", "--root", ROOT, "--cell", "f1-n25-s0", "--out", gdir],
                         ["as_gen.py", "teach", "--root", ROOT, "--cell", "f1-n25-s0", "--games", "2", "--sims", "4", "--seed", "3", "--out", s1]):
                r = self.run_py([os.path.join(RL, step[0])] + step[1:])
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
            E.save_weights(w0, rand_weights(6))
            with np.load(s1) as z:
                arrays = {k: z[k] for k in z.files}
            m = (arrays["acts"] >= 0).sum(1)
            probs = np.zeros_like(arrays["probs"])
            for i, k in enumerate(m):
                probs[i, :k] = np.arange(k, 0, -1, dtype=np.float64)                    # 3 2 1: not a one-hot, so a power changes it
                probs[i] /= probs[i].sum()
            arrays["probs"] = probs.astype(arrays["probs"].dtype)
            np.savez(s2, **arrays)
            pol = E.NetNP(E.load_weights(w0))
            ctx = pol.prep(game)
            lp = []
            for a, dyn, glob in zip(arrays["acts"], arrays["dyn"], arrays["glob"]):
                k = int((a >= 0).sum())
                lg = pol.logits(ctx, None, a[:k], dyn[:k], glob)
                lp.append(lg - lg.max() - np.log(np.exp(lg - lg.max()).sum()))
            want = {}
            for beta in (1.0, 2.0, 4.0):
                tot = 0.0
                for i, k in enumerate(m):
                    p = arrays["probs"][i, :k].astype(np.float64) ** beta
                    tot += float(-(p / p.sum() * lp[i]).sum())
                want[beta] = tot / len(m)
            self.assertGreater(abs(want[1.0] - want[2.0]), 0.01)
            for beta, w in want.items():
                log = os.path.join(d, "b%g.json" % beta)
                r = self.run_py([os.path.join(RL, "as_learn.py"), "train", "--graphs", gdir, "--samples", s2, "--out", os.path.join(d, "w%g.json" % beta),
                                 "--init", w0, "--lr", "0", "--epochs", "1", "--sharpen", str(beta), "--log", log])
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
                rec = jload(log)
                self.assertEqual(rec["sharpen"], beta)
                self.assertAlmostEqual(rec["log"][-1]["policy"], w, delta=2e-3)

    def test_the_tools_refuse_a_sealed_cell_and_the_test_split(self):
        sealed = next(c["name"] for c in as1.cells() if c["split"] == "test")
        with tempfile.TemporaryDirectory() as d:
            r = self.run_py([os.path.join(RL, "as_gen.py"), "prep", "--root", ROOT, "--cell", sealed, "--out", d])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("sealed", r.stderr + r.stdout)
            r = self.run_py([os.path.join(RL, "as_run.py"), "eval", "--root", ROOT, "--weights", os.path.join(d, "none.json"), "--split", "test", "--out", os.path.join(d, "o.json")])
            self.assertNotEqual(r.returncode, 0)
        with self.assertRaises(SystemExit):
            as_run.pick_names(type("A", (), {"names": None, "split": "test", "scale": None})())

    def test_the_labels_of_a_cell_are_read_from_the_right_keys(self):
        labels = {"x": {"bk": {"routed": 7, "proved_optimal": True}, "b_star": {"routed": 5, "method": "swap"}, "budget_s": 2.5,
                        "routed": {"mk": 3, "hrest": 4, "swap": 5}}}
        got = as_run.label_of("unused", "x", labels)
        self.assertEqual((got["bk"], got["b_star"], got["budget_s"], got["proved"], got["routed"]["hrest"]), (7, 5, 2.5, True, 4))

    def test_the_summary_groups_cells_by_scale(self):
        rows = [{"runs": r, "routed": 10, "wall_s": 1.0, "budget_s": 2.0, "valid": v,
                 "label": {"routed": {"mk": 9, "hrest": 9, "swap": 10}, "b_star": 10, "bk": 11}} for r, v in ((25, True), (27, True), (101, False), (255, True), (507, True))]
        s = as_run.summary(rows)
        self.assertEqual(sorted(s, key=int), ["25", "100", "250", "500"])
        self.assertEqual(s["25"]["n"], 2)
        self.assertEqual(s["100"]["invalid"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
