# Checkpoints

Every file is the same small transformer (4 layers, 128 wide, about 0.8M parameters, about 3 MB). Each stores a
line on how it was trained, and `eval/eval_by_difficulty.py` prints that line first. The line has no seed and no
training file: second-seed checkpoints are told apart from the first only by file name.

Numbers are percent of puzzles solved on rating bands 1–5 / 6–20 / 21–50 / 51–100 / >100, 500 puzzles per
band. Commands are run from the repo root; `…` stands for `--out checkpoints/<file>`. The device and library
versions behind these numbers were not recorded; see [Reproducing the table](../README.md#reproducing-the-table).

## One-pass models (Posts 6 and 7)

`train/gidd_sudoku.py`, 20 epochs, decoded one cell per pass (`--k 1`).

| File | What it is | Trained with | Solved |
|---|---|---|---|
| `gidd_pu0_easy.pth` | Masked diffusion, easy puzzles only | `train --pu 0.0 …` | 17.0 / 0.8 / 1.0 / 0.6 / 0.0 |
| `gidd_pu0_easyhard.pth` | The above, fine-tuned on puzzles rated above 50. Best one-pass model | `train --pu 0.0 --data hard --init checkpoints/gidd_pu0_easy.pth --lr 1e-4 …` | 38.8 / 2.0 / 1.2 / 0.6 / 1.2 |
| `gidd_pu0_hardonly.pth` | Masked, puzzles rated above 50 only, from scratch | `train --pu 0.0 --data hard …` | 31.2 / 1.0 / 2.8 / 0.6 / 0.8 |
| `gidd_pu0_allratings.pth` | Masked, 500k puzzles across all ratings, mixed | `train --pu 0.0 --data hard --min-rating -1 …` | 33.2 / 1.6 / 2.4 / 1.4 / 1.8 |
| `gidd_pu0_reverse.pth` | Same puzzles, hardest first (Sotaku's schedule) | `train --pu 0.0 --data hard --min-rating -1 --curriculum reverse …` | 26.6 / 1.2 / 1.0 / 0.4 / 0.0 |
| `gidd_pu02_easy.pth` | GIDD with a fifth of the noise as wrong digits, easy puzzles | `train --pu 0.2 …` | not scored by band |
| `gidd_pu02_hard.pth` | The above, fine-tuned on puzzles rated above 50 | `train --pu 0.2 --data hard --init checkpoints/gidd_pu02_easy.pth --lr 1e-4 …` | 28.2 / 1.2 / 1.8 / 1.2 / 0.6 |

## Looped, no diffusion (Posts 9 and 11)

`train/looped_sudoku.py`. Decoded with `--iters 256 --stop stable` unless noted.

| File | What it is | Trained with | Solved |
|---|---|---|---|
| `looped_pilot.pth` | Laptop run, 1.44M presentations | 45,000 steps, batch 32 | 68.8 / 35.4 / 40.8 / 45.6 / 50.0 (64 passes) |
| `looped_pilot_nocurriculum.pth` | Same budget, every rating mixed from the start | as above with `--curriculum none` | 61.2 / 18.4 / 24.8 / 23.2 / 28.8 (64 passes) |
| `looped_desktop.pth` | Desktop run, 12.8M presentations | `train --steps 100000 --batch 128 --amp …` | 92.6 / 65.8 / 73.4 / 84.8 / 88.6 |
| `looped_seed1_desktop.pth` | Second seed. Drifts off solved grids past about 32 passes, so it needs `--stop stable` | as above with `--seed 1` | 90.6 / 63.0 / 69.4 / 83.6 / 87.2 |
| `external/sotaku_v2.pt` | Cheng Lou's published Sotaku weights, 102M presentations. MIT licence | not trained here | 97.5 / 90 / 92.5 / 97.5 / 100 (64 passes, 40 puzzles per band) |

## Looped diffusion (Posts 10 and 11)

`train/looped_gidd_sudoku.py` unless noted; all 100,000 steps at batch 128 with `--amp`. Decoded with
`--sampler loop --iters 256 --stop stable` unless noted. `--pu` is the share of wrong digits in the noise.

| File | What it is | Trained with | Solved |
|---|---|---|---|
| `loopgidd_ce_pu02_desktop.pth` | **Wrong digits, cross-entropy loss.** The main result | `train --loss ce --pu 0.2 …` | 90.4 / 67.6 / 72.8 / 78.8 / 77.8 |
| `loopgidd_ce_pu02_seed1_desktop.pth` | Second seed | `… --seed 1` | 90.0 / 69.0 / 73.4 / 80.6 / 77.6 |
| `loopgidd_ce_pu0_desktop.pth` | **Blanks only, cross-entropy loss.** The control for the two above | `train --loss ce --pu 0.0 …` | 75.0 / 18.6 / 18.4 / 33.2 / 49.4; committing 4 cells per round: 77.8 / 30.0 / 31.6 / 47.2 / 57.8 |
| `loopgidd_ce_pu0_seed1_desktop.pth` | Second seed | `… --seed 1` | 75.6 / 16.0 / 20.4 / 35.6 / 50.4 (rerun at 256 passes, CPU, torch 2.15.0; first listed at 64 passes as 74.6 / 15.8 / 20.2 / 35.6 / 50.4); committing 4: 79.2 / 32.2 / 34.6 / 49.0 / 59.6 |
| `loopgidd_ce_pu01_desktop.pth` | Half the wrong digits | `train --loss ce --pu 0.1 …` | 85.4 / 49.2 / 54.4 / 64.8 / 65.4 |
| `loopgidd_ce_pu03_desktop.pth` | Half as many again | `train --loss ce --pu 0.3 …` | 91.6 / 66.6 / 70.2 / 77.6 / 79.6 |
| `loopgidd_ce_pu02_late_desktop.pth` | Wrong digits, with a fifth of batches started from a later pass. Removes drift, costs 3 to 7 points | `train --loss ce --pu 0.2 --late-prob 0.2 …` | 89.2 / 63.0 / 70.2 / 73.0 / 74.8 |
| `loopgidd_pu02_desktop.pth` | Wrong digits, the GIDD paper's loss | `train --pu 0.2 …` | 77.4 / 44.2 / 40.6 / 44.8 / 45.2 (64 passes) |
| `loopgidd_pu0_desktop.pth` | Blanks only, the GIDD paper's loss | `train --pu 0.0 …` | committing 4 cells per round: 71.8 / 16.4 / 13.6 / 10.4 / 6.4 |
| `loopdiff_desktop.pth` | Blanks only, cross-entropy, no noise-level input (`train/looped_diffusion_sudoku.py`) | `train --steps 100000 --batch 128 --lr 1e-3 --amp --full-memory …` | committing 4 cells per round: 76.4 / 35.6 / 38.8 / 52.2 / 59.2 |

To commit four cells per round: `--sampler confidence --iters 16 --commit 4` (for `loopdiff_desktop.pth`:
`--iters 16 --commit 4`).

One run per model except where a second seed is listed.
