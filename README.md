# Can a model learn to take a guess back?

Small transformers (about 800 thousand parameters) trained to solve Sudoku, as a test of one idea: that
**uniform diffusion**, which trains a model on grids containing wrong digits, lets it revise its own answer,
and that this is what problems needing guess-and-backtrack require.

The founding paper is von Rütte et al., [*Generalized Interpolating Discrete Diffusion*](https://arxiv.org/abs/2503.04482)
(GIDD, ICML 2025). The write-ups, in order, are at [harrydavidbrown.com](https://harrydavidbrown.com). This repo
holds the code and trained weights for Posts 3 onward; Posts 1 and 2 used the [earlier repos](#earlier-repos).

This is not a better Sudoku solver. A classical solver finishes any 9×9 puzzle in milliseconds.

## What was found

1. **One pass is not enough.** Every model that makes a single pass per decision solves under 3% of puzzles
   rated above 5, whatever it was trained on and in whatever order. It stops where simple deduction stops.
2. **A loop removes that wall.** The same four layers run many times over, feeding their own predictions back
   in ([Sotaku](https://github.com/chenglou/sotaku)'s design), solve 63–89% of the same puzzles.
3. **Inside a looped diffusion model, wrong digits beat blanks by 14 to 33 points.** Two losses, two seeds each.
4. **The mechanism is revision across loop passes.** Diffusion training with blanks alone loses most of the
   loop's ability to fix its early mistakes; wrong digits keep it. A looped network with no diffusion revises too.
5. **Against the plain loop it is a draw overall.** The wrong-digit model is about 10 points ahead on the
   hardest collection in the dataset and 5 to 18 behind elsewhere.

Much of this had been published by others in 2025–26; see [Related work](#related-work).

Solved %, 500 puzzles per band. Two training runs each, shown as seed 0 / seed 1. The comparison is shown two
ways; the command for every column is under [Reproducing the table](#reproducing-the-table).

**Every looped model under the shared decoder:** up to 256 passes, stopping once the answer has held still for 8
(`--iters 256 --stop stable`).

| Rating band | Looped, no diffusion | Looped diffusion, wrong digits (p_u = 0.2) | Looped diffusion, blanks only |
|---|---|---|---|
| 1–5 | 92.6 / 90.6 | 90.4 / 90.0 | 75.0 / 75.6 |
| 6–20 | 65.8 / 63.0 | 67.6 / 69.0 | 18.6 / 16.0 |
| 21–50 | 73.4 / 69.4 | 72.8 / 73.4 | 18.4 / 20.4 |
| 51–100 | 84.8 / 83.6 | 78.8 / 80.6 | 33.2 / 35.6 |
| > 100 | 88.6 / 87.2 | 77.8 / 77.6 | 49.4 / 50.4 |

**Each model under its best measured decoder.** The blanks-only model solves more in every band and seed when it
commits four cells per round of 16 passes (`--sampler confidence --iters 16 --commit 4`). The no-diffusion and
wrong-digit models have only been measured with the shared decoder, so their columns repeat the table above. The
one-pass model has no loop and commits one cell per pass, so it appears only here.

| Rating band | One pass, best | Looped, no diffusion | Looped diffusion, wrong digits (p_u = 0.2) | Looped diffusion, blanks only |
|---|---|---|---|---|
| 1–5 | 38.8 | 92.6 / 90.6 | 90.4 / 90.0 | 77.8 / 79.2 |
| 6–20 | 2.0 | 65.8 / 63.0 | 67.6 / 69.0 | 30.0 / 32.2 |
| 21–50 | 1.2 | 73.4 / 69.4 | 72.8 / 73.4 | 31.6 / 34.6 |
| 51–100 | 0.6 | 84.8 / 83.6 | 78.8 / 80.6 | 47.2 / 49.0 |
| > 100 | 1.2 | 88.6 / 87.2 | 77.8 / 77.6 | 57.8 / 59.6 |

The seed 1 blanks-only cells of the shared-decoder table are a CPU rerun of 2026-12-12; every other cell is from
the original runs listed in [`checkpoints/README.md`](checkpoints/README.md). The looped models each saw 12.8 million puzzle presentations; the one-pass model had 20 epochs on easy
puzzles and 20 more on 400 thousand hard ones. The rating is the number of times a backtracking solver had to guess.

## Follow along

| Post | What it does | Code | Weights (`checkpoints/`) |
|---|---|---|---|
| 1 | Autoregressive vs masked vs uniform diffusion on easy puzzles | [earlier repos](#earlier-repos) | in those repos |
| 2 | Training on hard puzzles | [sudoku-diffusive-masked](https://github.com/harry-david-brown/sudoku-diffusive-masked) | in that repo |
| 3–5 | A two-head detector-plus-corrector model; not GIDD, as Post 5 finds | `legacy/two_head/` | `legacy/two_head/` |
| 6 | A faithful one-pass GIDD model | `sudoku/gidd.py`, `train/gidd_sudoku.py` | `gidd_pu0_easy`, `gidd_pu02_easy`, `gidd_pu0_easyhard`, `gidd_pu02_hard` |
| 7 | Results by difficulty band; the cliff | `eval/eval_by_difficulty.py`, `eval/band_profile.py`, `eval/first_error.py` | `gidd_pu0_hardonly`, `gidd_pu0_allratings`, `gidd_pu0_reverse` |
| 8 | Reading; Sotaku ported and checked against its published weights | `sudoku/looped.py` | `external/sotaku_v2.pt` |
| 9 | The looped model trained on a laptop and a desktop | `train/looped_sudoku.py` | `looped_pilot`, `looped_pilot_nocurriculum`, `looped_desktop` |
| 10 | The loop inside the diffusion model; measuring undo | `sudoku/looped_diffusion.py`, `sudoku/looped_gidd.py`, `train/looped_diffusion_sudoku.py`, `train/looped_gidd_sudoku.py`, `eval/undo_test.py`, `eval/loop_trace.py` | `loopdiff_desktop`, `loopgidd_pu02_desktop`, `loopgidd_pu0_desktop`, `loopgidd_ce_pu02_desktop`, `loopgidd_ce_pu0_desktop` and their `_seed1` twins |
| 11 | Second seeds, the stopping rule, results by puzzle source, how many wrong digits | `eval/eval_by_difficulty.py --stop stable --by-source` | `looped_seed1_desktop`, `loopgidd_ce_pu01_desktop`, `loopgidd_ce_pu03_desktop`, `loopgidd_ce_pu02_late_desktop` |

Every checkpoint is described in [`checkpoints/README.md`](checkpoints/README.md): what it is, the command that
trained it, and its headline numbers.

## Layout

```
sudoku/                      the library
  data.py                    datasets, encoding, difficulty bands
  metrics.py                 scoring
  gidd.py                    GIDD: noise schedule, one-pass model, loss, samplers
  looped.py                  looped transformer (port of Sotaku)
  looped_diffusion.py        masked diffusion with a looped denoiser
  looped_gidd.py             GIDD with a looped denoiser
  renoise.py                 random re-noising decoder (re-masking, for a masked model)
  checkpoint.py              load any checkpoint as a solver
train/                       one script per model; each has train and test commands
  gidd_sudoku.py             one-pass GIDD (p_u = 0 is masked diffusion)
  looped_sudoku.py           looped transformer
  looped_diffusion_sudoku.py looped masked diffusion, cross-entropy
  looped_gidd_sudoku.py      looped GIDD (--loss gidd | ce, --pu)
eval/                        measurements; all read a checkpoint and the hard test file
  eval_by_difficulty.py      the standard report: solved % by difficulty band (and by source)
  loop_trace.py              pass-by-pass trace of a looped model: does it revise?
  undo_test.py               can a model take back a wrong digit, random or its own?
  band_profile.py            what the two simplest Sudoku rules manage per band (no model needed)
  first_error.py             one-pass model vs the simple rules: where does it first go wrong?
  iters_to_solve.py          how many loop passes each puzzle takes
  kz_fit.py                  violations against number of decoding rounds
  renoise_curve.py           solve rate against compute for the re-noising decoder
  failure_histogram.py       wrong cells per failed puzzle, several models on the same puzzles
checkpoints/                 trained weights, about 3 MB each
legacy/                      the two-head model of Posts 3–5, kept for the record
```

Run everything from the repo root.

## Setup

```
pip install -r requirements.txt
```

Neither dataset is in the repo.

- **Hard:** [imone/sudoku-hard-v2](https://huggingface.co/datasets/imone/sudoku-hard-v2), the same puzzles as
  `sapientinc/sudoku-extreme`. Save the two files as `hard_train.csv` and `hard_test.csv` in the repo root, or
  leave them in the Hugging Face cache. Scoring needs only `hard_test.csv`; training the looped and hard-data
  models needs `hard_train.csv`. Needed for everything from Post 7 on.
- **Easy:** Kaggle [1 million Sudoku games](https://www.kaggle.com/datasets/bryanpark/sudoku), saved as
  `sudoku.csv`. Only needed to retrain the one-pass models of Post 6.

## Run

Check the code without any data:

```
python train/gidd_sudoku.py test            # 21 checks of the GIDD math against the paper
python train/looped_sudoku.py test          # checks the Sotaku port
python train/looped_diffusion_sudoku.py test
python train/looped_gidd_sudoku.py test
python eval/renoise_curve.py test
```

Score a checkpoint. A looped checkpoint takes about 10 to 20 minutes for all eight bands on a 4-core CPU;
`--bands DEFGH` scores only the rated bands of the table above:

```
# one-pass model, one cell committed per pass
python eval/eval_by_difficulty.py checkpoints/gidd_pu0_easyhard.pth 500

# looped models, standard decoder (the table's blanks-only column uses commit-four instead; see below)
python eval/eval_by_difficulty.py checkpoints/loopgidd_ce_pu02_desktop.pth 500 --sampler loop --iters 256 --stop stable
python eval/eval_by_difficulty.py checkpoints/looped_desktop.pth 500 --iters 256 --stop stable

# split the hard bands by the collection each puzzle came from
python eval/eval_by_difficulty.py checkpoints/loopgidd_ce_pu02_desktop.pth 500 --sampler loop --iters 256 --stop stable --bands DEFGH --by-source

# does the loop revise? compare a wrong-digit model with its blanks-only twin
python eval/loop_trace.py checkpoints/loopgidd_ce_pu02_desktop.pth 500
python eval/loop_trace.py checkpoints/loopgidd_ce_pu0_desktop.pth 500
```

Train. The looped runs below are the ones in the table above: 100,000 steps at batch 128, about nine hours on
an RTX 2060 with `--amp` (16-bit, NVIDIA only).

```
python train/looped_sudoku.py train --steps 100000 --batch 128 --amp --out checkpoints/my_looped.pth
python train/looped_gidd_sudoku.py train --loss ce --pu 0.2 --steps 100000 --batch 128 --amp --out checkpoints/my_uniform.pth
python train/looped_gidd_sudoku.py train --loss ce --pu 0.0 --steps 100000 --batch 128 --amp --out checkpoints/my_masked.pth
```

`--pu` is the share of wrong digits in the noise; 0 is masked diffusion. `--seed` changes the run. Each
checkpoint stores a line on how it was trained (model, loss, `p_u`, steps, batch, curriculum), and the evaluation
scripts print that line first. The line does not include the seed or the training file, so the seed 0 and seed 1
checkpoints read the same and are told apart only by file name.

`python train/looped_sudoku.py bench` reports puzzles per second at several batch sizes; run it before
committing hours to a training run. The looped trainer replays one pass at a time by default
(`backward_low_memory`): about 12 MB per puzzle with identical gradients, against about 130 MB when all 16
passes are kept (`--full-memory`).

## How results are reported

"Hard" is not one thing. The test file has 422,786 puzzles rated 0 to 385, and clue count is not difficulty:
the 17-clue puzzles are almost all rating 0. So every model is scored on eight bands, 500 puzzles each:

| | Band | Puzzles in file |
|---|---|---|
| A | Easy Kaggle, rating 0 | 9,954 |
| B | 17-clue, rating 0 | 3,837 |
| C | Other, rating 0 | 47,336 |
| D | Rating 1–5 | 67,366 |
| E | Rating 6–20 | 110,169 |
| F | Rating 21–50 | 139,554 |
| G | Rating 51–100 | 40,402 |
| H | Rating > 100 | 4,168 |

Looped models can drift off a correct answer when run deeper than they were trained, so they are all decoded
with `--iters 256 --stop stable`: stop once the answer has not changed for 8 passes. It uses no Sudoku rules.

Seed-to-seed differences are 2 to 4 points on a whole band and 5 to 9 on a single source within a band.

## Reproducing the table

The commands behind each column, run from the repo root with the test file below saved as `hard_test.csv`:

```
# One pass, best
python eval/eval_by_difficulty.py checkpoints/gidd_pu0_easyhard.pth 500 --bands DEFGH

# Looped, no diffusion (seed 0, seed 1)
python eval/eval_by_difficulty.py checkpoints/looped_desktop.pth 500 --iters 256 --stop stable --bands DEFGH
python eval/eval_by_difficulty.py checkpoints/looped_seed1_desktop.pth 500 --iters 256 --stop stable --bands DEFGH

# Looped diffusion, wrong digits (seed 0, seed 1)
python eval/eval_by_difficulty.py checkpoints/loopgidd_ce_pu02_desktop.pth 500 --sampler loop --iters 256 --stop stable --bands DEFGH
python eval/eval_by_difficulty.py checkpoints/loopgidd_ce_pu02_seed1_desktop.pth 500 --sampler loop --iters 256 --stop stable --bands DEFGH

# Looped diffusion, blanks only (seed 0, seed 1), best decoder: commit four cells per round of 16 passes
python eval/eval_by_difficulty.py checkpoints/loopgidd_ce_pu0_desktop.pth 500 --sampler confidence --iters 16 --commit 4 --bands DEFGH
python eval/eval_by_difficulty.py checkpoints/loopgidd_ce_pu0_seed1_desktop.pth 500 --sampler confidence --iters 16 --commit 4 --bands DEFGH

# Looped diffusion, blanks only (seed 0, seed 1), shared decoder
python eval/eval_by_difficulty.py checkpoints/loopgidd_ce_pu0_desktop.pth 500 --sampler loop --iters 256 --stop stable --bands DEFGH
python eval/eval_by_difficulty.py checkpoints/loopgidd_ce_pu0_seed1_desktop.pth 500 --sampler loop --iters 256 --stop stable --bands DEFGH
```

**Which puzzles are scored.** Each band is `sample(n=500, random_state=0)` over that band's rows of `hard_test.csv`
(`eval/eval_by_difficulty.py`), so the 500 puzzles depend on the file's row order: the same puzzles in another
order give a different sample. The test file has 422,786 puzzles and sha256
`a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8`. Measured on 2026-12-11, the test file on both
training machines (the desktop and the MacBook) has this checksum, the same as `test.csv` of
`sapientinc/sudoku-extreme`, so the two sources are byte-identical for the test split.

**Device and versions.** The device and library versions the table was made with were not recorded. The script
chooses the device itself: Apple GPU (MPS) if present, else NVIDIA (CUDA), else CPU. Rescored with the commands
above on a 4-core CPU (torch 2.15.0, numpy 2.5.5, pandas 3.1.2, Python 3.13), 11 of the 30 looped cells match the
best-decoder table exactly and the other 19 differ by 0.2 to 1.4 points; a repeat run on the same machine gave identical numbers.
The remaining differences are probably the device or library versions; that has not been tested.

**Training data and overlap.** The looped trainers read `--train-file`, by default `hard_train.csv` in the repo
root, or else `train.csv` of `imone/sudoku-hard-v2` in the Hugging Face cache (`sudoku/data.py`), and draw a pool
of up to 1,000,000 puzzles of all ratings from it (`--pool`). The checkpoints do not record the training file.
Measured on 2026-12-11:

- The six headline looped checkpoints (all named `*_desktop`) were trained on the desktop from `hard_train.csv` in
  the repo root. The MacBook, which trained only the pilots and the one-pass models, reads `train.csv` from the
  `imone/sudoku-hard-v2` Hugging Face cache, snapshot `58942f96baeb572ca3127e2a9e9c70f330783d6b`.
- Both training files contain 3,831,994 unique puzzles. The two training files were not hashed against each other.
- 0 of the 422,786 test puzzles appear among the training puzzles, by exact string match on the `question` column,
  on both machines. This does not detect a test puzzle that is a relabelled, rotated or reflected copy of a
  training puzzle.

The command that measured this, run from the repo root:

```
python -c "import hashlib, pandas as pd; from sudoku.data import HARD_TRAIN_PATH as TR, HARD_TEST_PATH as TE; print('train:', TR); print('test: ', TE); print('test sha256:', hashlib.sha256(open(TE, 'rb').read()).hexdigest()); train = set(pd.read_csv(TR, dtype=str, usecols=['question'])['question']); test = pd.read_csv(TE, dtype=str, usecols=['question'])['question']; print('train puzzles:', len(train), 'test puzzles:', len(test)); print('test puzzles also in train:', int(test.isin(train).sum()))"
```

## Earlier repos

Posts 1 and 2 were written before this repo existed. Their code is archived as it was:

- [sudoku-norvig](https://github.com/harry-david-brown/sudoku-norvig): the classical solver used as a baseline
- [sudoku-autoregressive-transformer](https://github.com/harry-david-brown/sudoku-autoregressive-transformer)
- [sudoku-diffusive-masked](https://github.com/harry-david-brown/sudoku-diffusive-masked)
- [sudoku-diffusive-uniform-naive](https://github.com/harry-david-brown/sudoku-diffusive-uniform-naive)

## Related work

- von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arXiv 2503.04482](https://arxiv.org/abs/2503.04482). [Reference code](https://github.com/dvruette/gidd), from which `sudoku/gidd.py` is ported.
- Lou, [*Sotaku*](https://github.com/chenglou/sotaku), 2026. The looped transformer. Its published weights are
  included as `checkpoints/external/sotaku_v2.pt` (MIT licence, © Cheng Lou) so the comparison can be rerun.
- Wang et al., *Hierarchical Reasoning Model*, 2025. [arXiv 2506.21734](https://arxiv.org/abs/2506.21734). Source of the dataset.
- Drozdova, Sirbu et al., *Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning*, 2026. [arXiv 2609.01449](https://arxiv.org/abs/2609.01449). A looped, timestep-free denoiser with continuous noise; 99.90% on this dataset.
- Kornhardt et al., *Self-Aware Markov Models for Discrete Reasoning*, 2026. [arXiv 2603.16661](https://arxiv.org/abs/2603.16661). Trains on the model's own errors.
- Ren & Liu, *Are Your Reasoning Models Reasoning or Guessing?*, NeurIPS 2026. [arXiv 2601.10679](https://arxiv.org/abs/2601.10679). Looped models leaving correct answers.
- Cameron et al., *One Step Forward and K Steps Back: Denoising Recursion Models*, ICML 2026. Masked targets with a recursive model.
