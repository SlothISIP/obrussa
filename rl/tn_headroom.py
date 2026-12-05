"""R-3b headroom on tray net rows: python rl/tn_headroom.py <rows.jsonl glob>

Yen order = enumeration order i. att = solves to the first verified sequence (oracle 1), vc = verifier
calls to it, t_* = solve+verify seconds (load-sensitive), regret_S = ScoreRun of the first verified minus the
best verified. fit = scenes tn_f*_s000-039, val = tn_f*_s040-049 (by file name; the row seed is the layout seed).
"""
import json, sys, glob, random, statistics as st
def rows(p):
    out = []
    for f in sorted(glob.glob(p)):
        for l in open(f, encoding="utf-8"):
            out.append(json.loads(l))
    return out
def ver(s): return s["out"] == "solved" or s["out"].startswith("illegal")
def stats(rs):
    live = [r for r in rs if "early" not in r]
    ok = [r for r in live if r["first_ok"] >= 0]
    att = [r["first_ok"] + 1 for r in ok]
    vc = [sum(1 for s in r["seqs"][: r["first_ok"] + 1] if ver(s)) for r in ok]
    tt = [sum(s["t_solve"] + s["t_verify"] for s in r["seqs"][: r["first_ok"] + 1]) for r in ok]
    to = [min(s["t_solve"] + s["t_verify"] for s in r["seqs"] if s["out"] == "solved") for r in ok]
    reg = [r["seqs"][r["first_ok"]]["S"] - min(s["S"] for s in r["seqs"] if s["out"] == "solved") for r in ok]
    base_ok = sum(1 for r in rs if r.get("base", {}).get("out") == "solved")
    resc = sum(1 for r in ok if r.get("base", {}).get("out") != "solved")
    lost = sum(1 for r in rs if r.get("base", {}).get("out") == "solved" and not ("early" not in r and r["first_ok"] >= 0))
    return {"pairs": len(rs), "early": len(rs) - len(live), "ok": len(ok), "none_live": len(live) - len(ok),
            "att_mean": round(st.mean(att), 4) if att else 0, "att_first1": sum(1 for a in att if a == 1),
            "att_gap": sum(a - 1 for a in att), "vc_mean": round(st.mean(vc), 4) if vc else 0, "vc_gap": sum(v - 1 for v in vc),
            "t_yen": round(sum(tt), 2), "t_oracle": round(sum(to), 2), "regret_S": round(sum(reg), 2),
            "regret_pairs": sum(1 for x in reg if x > 1e-6), "base_solved": base_ok, "yen_rescue": resc, "yen_lost": lost}
rs = rows(sys.argv[1])
rep = {"all": stats(rs), "fit": stats([r for r in rs if int(r["scene"].split("_s")[1][:3]) < 40]), "val": stats([r for r in rs if int(r["scene"].split("_s")[1][:3]) >= 40])}
for f in sorted({r["family"] for r in rs}):
    rep["F%d" % f] = stats([r for r in rs if r["family"] == f])
print(json.dumps(rep, indent=1))
