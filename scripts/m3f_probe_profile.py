"""Probe (not pre-registered, no tests): cProfile of B2 or B4 on a 500-run design cell or the 1000-run cell.
  python scripts/m3f_probe_profile.py <B2|B4> <500|1000> <CPU seconds>"""
import cProfile, pstats, sys, os, time, io
sys.path.insert(0,'scripts'); sys.path.insert(0,'rl')
import m3e_pot as P
import m3f_headroom as H
arm, which, T = sys.argv[1], sys.argv[2], float(sys.argv[3])
if which == '1000':
    root, cell = H.ROOT, H.CELL
    H.load()
else:
    root, cell = 'build/m0b', 'f5-n500-s9'
    P._cell(root, cell)
w = None if arm == 'B2' else [0.0,0.0,1.0,0.0,0.0]
pr = cProfile.Profile()
pr.enable()
r = P.run_one(root, cell, w, 4.0, 1, T)
pr.disable()
s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
ps.print_stats(28)
out = s.getvalue()
print(arm, which, 'iters', r['iters'], 'routed', r['curve'][-1][1], 'start', r['start'])
print(out[:5200])
