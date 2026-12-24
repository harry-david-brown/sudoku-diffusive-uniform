"""How badly does a model fail? Wrong cells on each failed puzzle, for several models on the same puzzles.

  python eval/failure_histogram.py checkpoints/loopgidd_ce_pu0_desktop.pth checkpoints/loopgidd_ce_pu02_desktop.pth checkpoints/looped_desktop.pth

Looped checkpoints, standard decoder: 256 passes, stop when the answer has held for 8. Two tables per band.
All failures: every puzzle that model fails. Models fail different puzzles, so the second table takes each pair
of models and only the puzzles both fail. A near-miss is a failed puzzle with at most --near wrong cells.
"""
import argparse, itertools
import torch
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root, so `sudoku` imports from any folder
from sudoku.data import HARD_TEST_PATH, read_hard, to_tensor, difficulty_bands
from sudoku.checkpoint import load_solver

ap = argparse.ArgumentParser()
ap.add_argument('ckpts', nargs='+'); ap.add_argument('--n', type=int, default=500)
ap.add_argument('--bands', default='DEFGH'); ap.add_argument('--batch', type=int, default=250)
ap.add_argument('--iters', type=int, default=256); ap.add_argument('--near', type=int, default=10)
a = ap.parse_args()

EDGES = [1, 6, 11, 21, 31, 41, 82]
device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
models = []
for path in a.ckpts:
    solve, info = load_solver(path, device, iters=a.iters, sampler='loop', stop='stable')
    models.append((os.path.basename(path)[:-4], solve)); print(info)


def stats(w):
    """w: wrong cells on failed puzzles"""
    if not len(w):
        return "none"
    w = w.float()
    return f"n={len(w):3d}  median {w.median().item():4.0f}  mean {w.mean().item():5.1f}  near-miss {(w <= a.near).float().mean().item() * 100:5.1f}%"


df = read_hard(HARD_TEST_PATH)
for name, mask in difficulty_bands(df):
    if name[0] not in a.bands:
        continue
    d = df[mask].sample(n=min(a.n, int(mask.sum())), random_state=0)
    P, S = to_tensor(d.question.tolist()), to_tensor(d.answer.tolist())
    wrong = [torch.cat([(solve(P[i:i + a.batch].to(device)).cpu() != S[i:i + a.batch]).sum(1) for i in range(0, len(P), a.batch)])
             for _, solve in models]
    print(f"\n{name}\n  all failures{'':22s}wrong cells: " + " ".join(f"{f'{lo}-{hi - 1}':>6s}" for lo, hi in zip(EDGES, EDGES[1:])))
    for (label, _), w in zip(models, wrong):
        print(f"    {label:30s}" + " " * 13 + " ".join(f"{int(((w >= lo) & (w < hi)).sum()):6d}" for lo, hi in zip(EDGES, EDGES[1:]))
              + f"   solved {(w == 0).float().mean().item() * 100:5.1f}%  {stats(w[w > 0])}")
    print("  puzzles both models fail")
    for i, j in itertools.combinations(range(len(models)), 2):
        both = (wrong[i] > 0) & (wrong[j] > 0)
        for m in (i, j):
            print(f"    {models[m][0]:30s}{stats(wrong[m][both])}")
        print()
