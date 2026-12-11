"""What separates the difficulty bands? No model involved. For each band of the hard test file: givens, rating,
how many unknown cells the two simplest rules fill (naked and hidden singles, to a fixed point), and how often
those rules finish the puzzle, fill nothing at all, or stall partway.

  python eval/band_profile.py 2000                          # puzzles sampled per band
  python eval/band_profile.py 1000 --by-rating 25           # one row per rating 0..25 instead of bands
  python eval/band_profile.py 500 --by-rating 25 --ckpt checkpoints/gidd_pu0_easyhard.pth    # add a model's solve rate

With --ckpt the model is decoded as in eval_by_difficulty.py (--k, --iters, --stop apply).
"""
import argparse
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root, so `sudoku` imports from any folder
from sudoku.data import HARD_TEST_PATH, read_hard, to_tensor, difficulty_bands

UNITS = ([[r * 9 + c for c in range(9)] for r in range(9)] + [[r * 9 + c for r in range(9)] for c in range(9)] +
         [[(br * 3 + r) * 9 + bc * 3 + c for r in range(3) for c in range(3)] for br in range(3) for bc in range(3)])
PEERS = [set() for _ in range(81)]
for u in UNITS:
    for i in u:
        PEERS[i].update(u)
for i in range(81):
    PEERS[i].discard(i)


def propagate(p):
    """Naked + hidden singles to a fixed point -> (cells filled, mean candidates per cell still empty)."""
    grid = list(p); cand = [set(range(1, 10)) if v == 0 else {v} for v in grid]
    for i, v in enumerate(grid):
        if v:
            for j in PEERS[i]:
                cand[j].discard(v)
    filled = 0; changed = True
    while changed:
        changed = False
        for i in range(81):
            if grid[i] == 0 and len(cand[i]) == 1:
                v = next(iter(cand[i])); grid[i] = v; filled += 1; changed = True
                for j in PEERS[i]:
                    cand[j].discard(v)
        for u in UNITS:
            for d in range(1, 10):
                spots = [i for i in u if grid[i] == 0 and d in cand[i]]
                if len(spots) == 1 and not any(grid[i] == d for i in u):
                    i = spots[0]; grid[i] = d; cand[i] = {d}; filled += 1; changed = True
                    for j in PEERS[i]:
                        cand[j].discard(d)
    left = [len(cand[i]) for i in range(81) if grid[i] == 0]
    return filled, (sum(left) / len(left) if left else 0.0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('n', type=int, nargs='?', default=2000)
    ap.add_argument('--by-rating', type=int, default=None, metavar='MAX', help='one row per integer rating from 0 to MAX')
    ap.add_argument('--ckpt', default=None); ap.add_argument('--k', type=int, default=1)
    ap.add_argument('--iters', type=int, default=128); ap.add_argument('--stop', default=None); ap.add_argument('--batch', type=int, default=250)
    a = ap.parse_args()
    df = read_hard(HARD_TEST_PATH)
    solve = None
    if a.ckpt:
        import torch
        from sudoku.checkpoint import load_solver
        from sudoku.metrics import score
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
        solve, info = load_solver(a.ckpt, device, k=a.k, iters=a.iters, stop=a.stop); print(info)
    if a.by_rating is None:
        groups = difficulty_bands(df)
    else:
        groups = [(f"rating {r}", df['rating'] == r) for r in range(a.by_rating + 1)]
    print(f"{HARD_TEST_PATH}: {len(df):,} puzzles; {a.n} sampled per row")
    print(f"{'band':26s} {'in file':>8s} {'givens':>6s} {'rating':>7s} {'unknown':>7s} {'rules':>6s} {'solved':>7s} {'nothing':>8s} {'cands':>6s}"
          + (f" {'model':>7s} {'model':>7s}" if solve else ''))
    print(f"{'':26s} {'':>8s} {'mean':>6s} {'median':>7s} {'cells':>7s} {'fill':>6s} {'by rules':>7s} {'filled':>8s} {'left':>6s}"
          + (f" {'solved':>7s} {'cells':>7s}" if solve else ''))
    for name, mask in groups:
        d = df[mask]
        if len(d) == 0:
            continue
        s = d.sample(n=min(a.n, len(d)), random_state=0)
        P = to_tensor(s.question.tolist())
        unk = (P == 0).sum(1).numpy(); out = [propagate(p.tolist()) for p in P]
        fill = np.array([o[0] for o in out]); left = np.array([o[1] for o in out]); stuck = fill < unk
        line = (f"{name:26s} {len(d):8,d} {81 - unk.mean():6.1f} {s.rating.median():7.0f} {unk.mean():7.1f} {fill.mean():6.1f} "
                f"{(fill == unk).mean() * 100:6.1f}% {(fill == 0).mean() * 100:7.1f}% {left[stuck].mean() if stuck.any() else 0:6.2f}")
        if solve:
            S = to_tensor(s.answer.tolist()); solved = cells = tot = 0
            for i in range(0, len(P), a.batch):
                p, t = P[i:i + a.batch].to(device), S[i:i + a.batch].to(device)
                r = score(solve(p), p, t); solved += r[0]; cells += r[1]; tot += r[2]
            line += f" {solved / len(P) * 100:6.1f}% {cells / tot * 100:6.1f}%"
        print(line, flush=True)
    print("rules fill = unknown cells filled by naked and hidden singles before they stall; solved by rules = puzzles they finish;")
    print("nothing filled = puzzles where not one cell is forced from the start; cands left = candidates per empty cell once stalled.")
