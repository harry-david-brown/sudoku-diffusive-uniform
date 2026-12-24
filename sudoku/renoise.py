"""Random re-noising decoder: predict the whole grid, noise the prediction at random, predict again.

After Algorithm 1 of Zhou, Wu and Zanette, "Random Remasking Scales Masked Diffusion Inference"
(arXiv 2610.30744), which does this with masks. Here the noise is the model's own training noise at level t,
so the same decoder runs a masked model (re-masking) and a uniform one (masks plus random digits).

Differences from the paper: each cell is noised independently, as in training here, instead of masking an
exact count; the givens are never noised; the model is told the noise level.
"""
import torch
import torch.nn.functional as F
from .gidd import MASK, N_DIGITS, N_STATES, T_EPS, _start, state_to_tokens, tokens_to_state


def to_denoiser(probs, z_state, t, sched):
    """The inverse of gidd.to_cavity: multiply in the evidence of the digit a cell is showing.
    For checkpoints trained with the GIDD loss, whose head predicts a cell from the other cells only."""
    alpha, beta_pi = sched.alpha_betapi(t)
    bp_z = beta_pi[:, None, :].expand(-1, z_state.shape[1], -1).gather(-1, z_state.unsqueeze(-1))
    shown = F.one_hot(z_state, N_STATES)[..., :N_DIGITS].to(probs.dtype)
    out = probs * (alpha[:, :, None] * shown + bp_z)
    out = out / out.sum(-1, keepdim=True).clamp(min=1e-30)
    return torch.where((z_state == N_DIGITS).unsqueeze(-1), probs, out)


@torch.no_grad()
def solve_renoise(den, puzzles, sched, levels=16, budget=15, patience=5, variant='overwrite', head='denoiser'):
    """den(z_tok, t, given) -> logits [B,81,9]. Returns (filled grids [B,81], model calls used per puzzle [B]).

    The noise level goes (levels-1)/levels, ..., 1/levels, 0. At each level the model is called up to
    budget + 1 times, leaving early once its prediction has repeated `patience` times in a row.
    variant: 'overwrite'  every unknown cell takes the new prediction
             'carry'      cells still showing a digit keep it (masked models only: in a uniform model a
                          showing digit may be noise)
    head:    'denoiser' for cross-entropy checkpoints, 'cavity' for GIDD-loss ones (converted here).
    Puzzles move through the levels independently and leave the batch when done."""
    if variant == 'carry' and sched.p_uniform > 1e-6:
        raise ValueError("variant 'carry' needs a masked model: a digit left by uniform noise may be random")
    B, dev = len(puzzles), puzzles.device
    out, calls = puzzles.clone(), torch.zeros(B, dtype=torch.long, device=dev)
    idx = torch.arange(B, device=dev)                              # which puzzle each active row is
    z, given = _start(puzzles)
    t = torch.full((B,), 1 - T_EPS, device=dev)                    # noise level of the grid in z
    level = torch.full((B,), levels - 1, device=dev)
    tries = torch.zeros(B, dtype=torch.long, device=dev); same = tries.clone()
    prev = torch.zeros_like(puzzles)                               # 0 = no prediction yet at this level
    while len(idx):
        probs = den(z, t, given).float().softmax(-1)
        if head == 'cavity':
            probs = to_denoiser(probs, tokens_to_state(z), t, sched)
        pred = torch.where(given, z, probs.argmax(-1) + 1)
        if variant == 'carry':
            pred = torch.where(z != MASK, z, pred)
        calls[idx] += 1; tries += 1
        same = torch.where((pred == prev).all(1), same + 1, torch.zeros_like(same))
        prev = pred
        # noise the prediction to this level; at level 0 the grid is shown as it is
        t = (level.float() / levels).clamp(T_EPS, 1 - T_EPS)
        noisy = state_to_tokens(sched.sample_zt(pred - 1, t))
        z = torch.where(given | (level == 0)[:, None], pred, noisy)
        leave = (same >= patience) | (tries > budget)
        level = level - leave.long()
        tries = tries.masked_fill(leave, 0); same = same.masked_fill(leave, 0)
        prev = prev.masked_fill(leave[:, None], 0)
        done = level < 0
        if bool(done.any()):
            out[idx[done]] = pred[done]
            k = ~done
            idx, z, given, t, level, tries, same, prev = (v[k] for v in (idx, z, given, t, level, tries, same, prev))
    return out, calls
