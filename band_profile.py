"""What separates the difficulty bands? No model involved. For each band of the hard test file: givens, rating,
how many unknown cells the two simplest rules fill (naked and hidden singles, to a fixed point), and how often
those rules finish the puzzle, fill nothing at all, or stall partway.

  python band_profile.py 2000        # puzzles sampled per band
"""
import sys
import numpy as np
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
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    df = read_hard(HARD_TEST_PATH)
    print(f"{HARD_TEST_PATH}: {len(df):,} puzzles; {n} sampled per band")
    print(f"{'band':26s} {'in file':>8s} {'givens':>6s} {'rating':>7s} {'unknown':>7s} {'rules':>6s} {'solved':>7s} {'nothing':>8s} {'cands':>6s}")
    print(f"{'':26s} {'':>8s} {'mean':>6s} {'median':>7s} {'cells':>7s} {'fill':>6s} {'by rules':>7s} {'filled':>8s} {'left':>6s}")
    for name, mask in difficulty_bands(df):
        d = df[mask]; s = d.sample(n=min(n, len(d)), random_state=0)
        P = to_tensor(s.question.tolist())
        unk = (P == 0).sum(1).numpy(); out = [propagate(p.tolist()) for p in P]
        fill = np.array([o[0] for o in out]); left = np.array([o[1] for o in out]); stuck = fill < unk
        print(f"{name:26s} {len(d):8,d} {81 - unk.mean():6.1f} {s.rating.median():7.0f} {unk.mean():7.1f} {fill.mean():6.1f} "
              f"{(fill == unk).mean() * 100:6.1f}% {(fill == 0).mean() * 100:7.1f}% {left[stuck].mean() if stuck.any() else 0:6.2f}")
    print("rules fill = unknown cells filled by naked and hidden singles before they stall; solved by rules = puzzles they finish;")
    print("nothing filled = puzzles where not one cell is forced from the start; cands left = candidates per empty cell once stalled.")
