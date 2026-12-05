"""M-3c D9: the fingerprint of scripts/m3b_protect.py over the protected list of docs/orders/m3c-learning-order.md section 2, which adds the
M-3b outputs (build/m3b, build/m3b-*, rl/data/m3b). build/m3c, build/m3c-* and rl/data/m3c are this round's outputs and are not in the list.

  python scripts/m3c_protect.py snap <out.json> | diff <a.json> <b.json> | since <when>     (the commands of m3b_protect.py)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m3b_protect as P  # noqa: E402

P.PATTERNS = P.PATTERNS + ["build/m3b", "build/m3b-*", "rl/data/m3b"]

if __name__ == "__main__":
    sys.exit(P.main(sys.argv[1:]))
