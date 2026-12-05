"""Make the frozen R-3 tray net corpus once (docs/rl-traynet-order.md §1.9). It is run one time and not again.

    python rl/gen_traynet.py --plan                 # print the plan and stop
    python rl/gen_traynet.py build/traynet          # train, testA, testB under build/traynet/
    python rl/gen_traynet.py build/traynet testB    # one split

A scene that is already there stops the run: GenTrayNet answers EXISTS, and this script never passes overwrite.
A regenerated scene gets new ULIDs and the labels are a function of the files (§1.8), so the corpus is made once.
Each split's GenTrayNet answers go to <split>/gen.jsonl, one line per scene in plan order.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO, 'build', 'kernel', 'obrussa-kernel.exe')
ENV = dict(os.environ)
ENV['PATH'] = os.path.join(REPO, '.deps', 'occt', 'Library', 'bin') + os.pathsep + ENV['PATH']

# split -> families, seeds, trays (inclusive). The seed ranges never meet, so no layout repeats across splits.
# test-A moves the size (same families, 20-30 trays), test-B moves the topology (families train never sees).
PLAN = {
    'train': ((1, 2, 3, 4), range(0, 50), (10, 20)),
    'testA': ((1, 2, 3, 4), range(1000, 1012), (20, 30)),
    'testB': ((5, 6), range(2000, 2024), (20, 30)),
}


def n_tray(split, family, seed):
    lo, hi = PLAN[split][2]
    h = hashlib.sha256(f'{split}/{family}/{seed}'.encode()).digest()
    return lo + int.from_bytes(h[:8], 'little') % (hi - lo + 1)


def jobs(split):
    fams, seeds, _ = PLAN[split]
    return [(f, s, n_tray(split, f, s)) for f in fams for s in seeds]


def oneshot(payload):
    r = subprocess.run([EXE, '--oneshot', 'GenTrayNet', json.dumps(payload)], capture_output=True, text=True,
                       env=ENV, encoding='utf-8', errors='replace')
    out = r.stdout.strip().splitlines()
    try:
        return json.loads(out[-1])
    except (IndexError, ValueError):
        return {'ok': False, 'code': 'NO_JSON', 'exit': r.returncode, 'err': r.stderr[-400:]}


def gen(root, split):
    d = os.path.join(root, split)
    todo = jobs(split)
    names = [f'tn_f{f}_s{s:03d}' for f, s, _ in todo]
    there = [n for n in names if os.path.exists(os.path.join(d, n + '.obrussa'))]
    if there:
        sys.exit(f'{split}: {len(there)} scenes are already there ({there[0]} ...). Nothing is overwritten.')
    os.makedirs(d, exist_ok=True)
    with cf.ThreadPoolExecutor(12) as ex:
        res = list(ex.map(lambda j: oneshot({'family': j[0], 'seed': j[1], 'n_tray': j[2], 'split': split,
                                             'out': os.path.join(d, f'tn_f{j[0]}_s{j[1]:03d}.obrussa').replace('\\', '/')}),
                          todo))
    bad = 0
    with open(os.path.join(d, 'gen.jsonl'), 'w', encoding='utf-8', newline='\n') as fo:
        for (f, s, n), name, r in zip(todo, names, res):
            ex = r.get('extra', {})
            fo.write(json.dumps({'scene': name, 'family': f, 'seed': s, 'n_tray': n, 'ok': r.get('ok', False),
                                 'code': r.get('code', ''), 'extra': ex}, sort_keys=True) + '\n')
            bad += not r.get('ok', False)
    pairs = sum(len(r.get('extra', {}).get('pairs', [])) for r in res if r.get('ok', False))
    print(f'{split}: scenes {len(todo) - bad}/{len(todo)} pairs {pairs} failed {bad}')
    return bad


def main(argv):
    if argv[:1] == ['--plan']:
        for split in PLAN:
            js = jobs(split)
            print(split, len(js), 'scenes, trays', min(n for *_, n in js), '-', max(n for *_, n in js))
        return 0
    if not argv:
        sys.exit(__doc__)
    root, splits = argv[0], argv[1:] or list(PLAN)
    return 1 if sum(gen(root, s) for s in splits) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
