"""Solve rate against compute for the random re-noising decoder (sudoku/renoise.py).

  python eval/renoise_curve.py test
  python eval/renoise_curve.py checkpoints/loopgidd_ce_pu0_desktop.pth checkpoints/loopgidd_ce_pu02_desktop.pth
  python eval/renoise_curve.py checkpoints/gidd_pu0_easyhard.pth checkpoints/gidd_pu02_hard.pth --bands BCDEFGH --levels 32 --budgets 7,31,127

First row per model: its standard decoder on the same puzzles (looped: 256 passes, stop when the answer has
held for 8; one-pass: one cell committed per pass). Then one row per budget. Masked looped models get both
variants. 'passes' is the mean number of passes through the four layers used per puzzle.
The set L is the boards with at most 22 clues. Works on looped GIDD and one-pass GIDD checkpoints.
"""
import argparse, time
import torch
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root, so `sudoku` imports from any folder
from sudoku.data import HARD_TEST_PATH, read_hard, to_tensor, difficulty_bands
from sudoku.gidd import SudokuGIDD, HybridSchedule, MASK, N_STATES, make_noisy, state_to_tokens, to_cavity
from sudoku.looped_gidd import LoopedGIDD, Denoiser
from sudoku.checkpoint import load_solver
from sudoku.renoise import solve_renoise, to_denoiser

LOOP_PASSES = 16                                                    # passes per call: the depth the looped models were trained at


def load(path, device):
    """-> (denoiser, schedule, head, passes per call, description)"""
    ck = torch.load(path, map_location=device, weights_only=True)
    looped = ck.get('kind') == 'looped_gidd'
    if not looped and 'pu' not in ck:
        raise SystemExit(f"{path}: needs a looped GIDD or one-pass GIDD checkpoint")
    model = (LoopedGIDD() if looped else SudokuGIDD()).to(device)
    model.load_state_dict(ck['model']); model.eval()
    head = 'denoiser' if ck.get('loss') == 'ce' else 'cavity'
    return (Denoiser(model, LOOP_PASSES) if looped else model), HybridSchedule(ck['pu']), head, (LOOP_PASSES if looped else 1), \
        f"{'looped' if looped else 'one-pass'}, p_u = {ck['pu']}, head {head}"


def sets(names, n):
    df = read_hard(HARD_TEST_PATH)
    out = [(name, df[m]) for name, m in difficulty_bands(df) if name[0] in names]
    if 'L' in names:
        out.append(('L at most 22 clues', df[df['question'].str.count(r'[1-9]') <= 22]))
    for name, d in out:
        d = d.sample(n=min(n, len(d)), random_state=0)
        yield name, to_tensor(d.question.tolist()), to_tensor(d.answer.tolist())


def run(a):
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    data = list(sets(a.bands, a.n)); budgets = [int(b) for b in a.budgets.split(',')]
    print(f"{device}; {a.n} puzzles per set, levels {a.levels}, patience {a.patience}, sampler seed {a.seed}")
    print(f"{'':34s}" + "".join(f"{name[:14]:>18s}" for name, _, _ in data) + "\n" + f"{'solved % / mean passes':34s}")
    start = time.time()

    def row(label, fn):
        cells, t0 = [], time.time()
        for _, P, S in data:
            solved = used = 0
            for i in range(0, len(P), a.batch):
                p, s = P[i:i + a.batch].to(device), S[i:i + a.batch].to(device)
                out, passes = fn(p)
                solved += (out == s).all(1).sum().item(); used += passes
            cells.append(f"{solved / len(P) * 100:9.1f} / {used / len(P):6.0f}" if used else f"{solved / len(P) * 100:9.1f}         ")
        print(f"{label:34s}" + "".join(cells) + f"   ({time.time() - t0:.0f}s)", flush=True)

    for path in a.ckpts:
        den, sched, head, per_call, what = load(path, device)
        print(f"\n{path}: {what}", flush=True)
        std, _ = load_solver(path, device, k=1, iters=256, sampler='loop', stop='stable')
        row('standard decoder', lambda p: (std(p), 0))
        masked = sched.p_uniform < 1e-6
        # a masked GIDD-loss head is untrained on cells that show a digit, so it can only carry them
        variants = ['carry'] if masked and head == 'cavity' else ['overwrite', 'carry'] if masked else ['overwrite']
        for variant in variants:
            for m in budgets:
                torch.manual_seed(a.seed)
                def fn(p):
                    out, calls = solve_renoise(den, p, sched, a.levels, m, a.patience, variant, head)
                    return out, calls.sum().item() * per_call
                row(f"  {variant}, M = {m} (max {a.levels * (m + 1) * per_call})", fn)
    print(f"\ntotal {(time.time() - start) / 60:.0f} min")


def test():
    torch.manual_seed(0); bad = []
    def ok(name, cond):
        print(f"{'PASS' if cond else 'FAIL'}  {name}"); bad.extend([] if cond else [name])
    sol = torch.tensor([[(3 * (r % 3) + r // 3 + c) % 9 + 1 for r in range(9) for c in range(9)]] * 64)
    puz = torch.where(torch.rand(64, 81) < 0.3, sol, torch.zeros_like(sol)); given = puz != 0
    onehot = lambda tok: torch.nn.functional.one_hot(tok - 1, 9).float() * 50
    seen = []                                                      # every (grid, noise level) shown to the model

    def oracle(z, t, g):
        seen.append((z.clone(), t.clone())); return onehot(sol[:len(z)])
    K, M, tau = 8, 9, 5
    for pu in (0.0, 0.2):
        sched = HybridSchedule(pu); seen.clear()
        out, calls = solve_renoise(oracle, puz, sched, K, M, tau)
        ok(f"p_u {pu}: a perfect model is returned unchanged", bool((out == sol).all()))
        ok(f"p_u {pu}: early exit after {tau + 1} identical predictions a level", bool((calls == K * (tau + 1)).all()))
        ok(f"p_u {pu}: the givens are never noised", all(bool((z[given] == puz[given]).all()) for z, _ in seen))
        ok(f"p_u {pu}: starts fully masked", bool((seen[0][0][~given] == MASK).all()))
        z = torch.cat([z[~given] for z, t in seen if abs(t[0].item() - 0.5) < 1e-6]); want = sched.alpha_betapi(torch.tensor([0.5]))[1][0, 9].item()
        ok(f"p_u {pu}: masked share at t = 1/2 is {(z == MASK).float().mean().item():.3f}, schedule says {want:.3f}", abs((z == MASK).float().mean().item() - want) < 0.02)
        ref = torch.cat([sol[~given]] * (len(z) // int((~given).sum()))); wrong = ((z != MASK) & (z != ref)).float().mean().item()
        ok(f"p_u {pu}: wrong digits at t = 1/2: {wrong:.3f}, expected {pu * 8 / 9:.3f}", abs(wrong - pu * 8 / 9) < 0.02)
    masked = HybridSchedule(0.0)
    noise = lambda z, t, g: torch.randn(len(z), 81, 9)
    out, calls = solve_renoise(noise, puz, masked, K, 3, tau)
    ok("a model that never repeats itself uses the whole budget", bool((calls == K * 4).all()))
    ok("every cell is filled and the givens are kept", bool(((out >= 1) & (out <= 9)).all()) and bool((out[given] == puz[given]).all()))
    # carry: a prediction must agree with every digit that was showing. The random model breaks this unless carried.
    shown = []
    def spy(z, t, g):
        shown.append(z.clone()); return torch.randn(len(z), 81, 9)
    out, _ = solve_renoise(spy, puz, masked, 4, 0, tau, 'carry')
    ok("carry: digits showing in the last grid survive to the answer", bool((out[shown[-1] != MASK] == shown[-1][shown[-1] != MASK]).all()))
    over, _ = solve_renoise(spy, puz, masked, 4, 0, tau, 'overwrite')
    keep = (shown[-1] != MASK) & ~given
    ok("overwrite: they do not have to", bool((over[keep] != shown[-1][keep]).any()))
    try:
        solve_renoise(noise, puz, HybridSchedule(0.2), 4, 1, tau, 'carry'); refused = False
    except ValueError:
        refused = True
    ok("carry is refused for a uniform model", refused)
    # a mistake can be taken back: wrong while the grid is fully masked, right once most of it shows
    def late(z, t, g):
        good = ((z == MASK).float().mean(1) < 0.4)[:, None]
        return onehot(torch.where(good, sol[:len(z)], sol[:len(z)] % 9 + 1))
    out, _ = solve_renoise(late, puz, masked, 8, 0, tau, 'overwrite')
    ok("overwrite takes back a grid that was wrong early on", bool((out == sol).all()))
    # puzzles finish at different times: each must match a run on its own
    def det(z, t, g):
        return onehot((z.sum(1, keepdim=True) * 0 + g.sum(1, keepdim=True) % 9 + 1).expand(-1, 81))
    a_, ca = solve_renoise(det, puz, masked, K, M, tau); b_ = torch.cat([solve_renoise(det, puz[i:i + 1], masked, K, M, tau)[0] for i in range(8)])
    ok("a batch gives the same answers as one puzzle at a time", bool((a_[:8] == b_).all()))
    sched = HybridSchedule(0.2); t = torch.rand(64) * 0.8 + 0.1; _, zs, _, _ = make_noisy(puz, sol, t, sched)
    pr = torch.randn(64, 81, 9).softmax(-1)
    ok("to_denoiser undoes to_cavity", torch.allclose(to_denoiser(to_cavity(pr, zs, t, sched), zs, t, sched), pr, atol=1e-5))
    print(f"\n{'all passed' if not bad else str(len(bad)) + ' FAILED'}"); sys.exit(bool(bad))


if __name__ == '__main__':
    if sys.argv[1:] == ['test']:
        test()
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpts', nargs='+'); ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--bands', default='EFGHL', help='difficulty bands A to H, and L for boards with at most 22 clues')
    ap.add_argument('--levels', type=int, default=16); ap.add_argument('--budgets', default='1,3,7,15', help='values of M: up to M + 1 calls at each level')
    ap.add_argument('--patience', type=int, default=5); ap.add_argument('--batch', type=int, default=500); ap.add_argument('--seed', type=int, default=0)
    run(ap.parse_args())
