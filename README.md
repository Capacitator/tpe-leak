# tpe-leak

How much does a thumbnail-preserving encrypted image leak to a neural network?

Thumbnail-preserving encryption (TPE) scrambles a photo but keeps its blurry
block-average thumbnail, so you can still browse your encrypted cloud album.
The usual argument is that this is safe as long as the blocks are big enough
that *you* can't recognise anyone. I wanted to know what happens when the one
looking isn't a person but a small CNN, and whether the ciphertext gives away
anything on top of the thumbnail it is designed to keep.

My M.S. thesis builds tamper detection on top of TPE, so I needed to know
which block size is actually private before I recommend one. This repo is
that experiment. It runs on a laptop CPU (8 GB M1, no GPU) in about an hour.

## What I found

1. **The ciphertext leaks nothing beyond its thumbnail, at least to these
   attackers.** The inverter that sees the ciphertext does no better than the
   same network shown only the thumbnail (block 4: 26.20 vs 26.24 dB, re-ID
   41.6% vs 41.4%), and a CNN trained on ciphertext is always *worse* than one
   trained on the thumbnail. So TPE keeps its promise: what you leak is the
   thumbnail.
2. **The thumbnail leaks a lot more than it looks like it does.** At block 8 the
   whole face is an 8x8 grid of colours. A CNN with 80k parameters still picks
   the right person out of 62 **45%** of the time (chance is 1.6%, no
   encryption is 74%). At block 16, a 4x4 grid, it is still 27%.
3. **A learned prior beats the "it's blurry, so it's private" argument.** A
   small U-Net trained on other photos of the same 62 people turns a block-4
   thumbnail into a face that an ordinary face classifier recognises 41% of the
   time (one seed). The raw thumbnail gets 17% on average over three seeds, from
   11% to 24%; the 24% is the seed the U-Net was trained with. It even brings
   back glasses at block 8 (see the grid below). None of that comes from the
   cipher; it comes from knowing what faces, and these faces, look like. I have
   not tested a U-Net that never saw the people it reconstructs.
4. **One encryption round is not enough, two are.** At block 8, one round lets
   the ciphertext CNN reach 43%. From two rounds on it sits at 26-29%, the
   same as sixteen. Against this attacker the last 14 rounds buy nothing, and
   cutting them makes encryption ~8x faster.

![privacy curve](results/privacy_curve.png)

The dotted line (inversion) is one seed, the other two are the mean of three.

## Setup

**Cipher.** Standard sum-preserving TPE ([`src/tpeleak/tpe.py`](src/tpeleak/tpe.py)):
each round shuffles the pixels inside a block and then rewrites every pixel
pair `(p, q)` into another pair with the same sum, using a keyed shift. Block
sums never change, so the thumbnail comes out exactly the same and decryption is
bit-exact (tests in [`tests/`](tests/)). Each image gets its own keystream
from `HMAC-SHA256(key, ImageID)`. 16 rounds by default. Pure NumPy, about
0.6 s for a 512x512 RGB image.

**Data.** LFW, everyone with at least 20 photos, capped at 40 per person so
one ex-president doesn't dominate: 1,916 faces, 62 people, cropped to the face
and resized to 64x64 RGB. 25% of each person's photos are held out for testing.
Chance is 1/62 = 1.6%.

**Attacker.** Knows the algorithm and has labelled *encrypted* photos of the
people they care about (think: the cloud provider, who also knows which
account uploaded what). Never sees a key. This is on purpose a strong
attacker, because I'd rather overestimate the leak than underestimate it.

**Attacks.**

1. *Identify from ciphertext.* A small CNN (~80k params) trained directly on
   TPE images to say who it is.
2. *Identify from thumbnail.* Same CNN, trained on the upsampled thumbnail
   only. This is the leak TPE admits to.
3. *Invert.* A small U-Net takes ciphertext + thumbnail and tries to output
   the original face. Then a face classifier trained on normal photos tries to
   recognise the result. The U-Net learns from the training photos, so it has
   seen every person in the test set, but not the test photos.
4. *Control for 3.* The same U-Net with the ciphertext input blanked, so it
   only sees the thumbnail. Without this you can't tell "the cipher leaked"
   apart from "the network learned what faces look like".

Both models start with a 2x2 stride-2 conv. Every block size here is a
multiple of 2, so that layer can still compute block sums exactly, and it
makes everything after it 4x cheaper. That's most of why this fits on a CPU.

## Results

1916 faces, 62 people, chance 0.016, 3 seeds, plaintext acc 0.739 ± 0.013

Identification, 3 seeds (mean ± std over seeds):

| block | thumbnail | ID acc, CNN on ciphertext | ID acc, CNN on thumbnail |
|---|---|---|---|
| 2 | 32x32 | 0.591 ± 0.034 | 0.694 ± 0.028 |
| 4 | 16x16 | 0.444 ± 0.004 | 0.593 ± 0.011 |
| 8 | 8x8 | 0.282 ± 0.010 | 0.450 ± 0.017 |
| 16 | 4x4 | 0.170 ± 0.011 | 0.270 ± 0.020 |
| 32 | 2x2 | 0.075 ± 0.003 | 0.096 ± 0.006 |

Inversion (seed 0). PSNR in dB against the original; re-ID = accuracy of a
classifier trained on normal photos when it is shown the attacker's output.
"Control" is the same network with the ciphertext blanked. The last column needs
no inverter, so it exists for all three seeds: each seed has its own split and
its own classifier. Seed 0 is the best or second best of the three at every block
size, so compare the inverter with "re-ID thumb" (same seed, same classifier)
and use the last column for how well the raw thumbnail does in general.

| block | PSNR thumb | PSNR inverter (cipher+thumb) | PSNR control (thumb only) | re-ID thumb | re-ID inverter | re-ID control | re-ID thumb, all seeds: mean (range) |
|---|---|---|---|---|---|---|---|
| 2 | 28.43 | 33.22 | 33.45 | 0.308 | 0.674 | 0.678 | 0.265 (0.170 to 0.318) |
| 4 | 23.38 | 26.20 | 26.24 | 0.235 | 0.416 | 0.414 | 0.172 (0.110 to 0.235) |
| 8 | 20.02 | 22.21 | 22.39 | 0.085 | 0.137 | 0.148 | 0.055 (0.035 to 0.085) |
| 16 | 17.62 | 19.34 | 19.60 | 0.046 | 0.077 | 0.075 | 0.028 (0.017 to 0.046) |
| 32 | 15.49 | 16.62 | 17.25 | 0.021 | 0.037 | 0.046 | 0.021 (0.021 to 0.023) |

The control is better or within one test photo (of 481) everywhere. Giving the network the
ciphertext on top of the thumbnail only adds noise for it to ignore.

Rounds, block 8, seed 0:

| rounds | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| ID acc on ciphertext (block 8) | 0.426 | 0.258 | 0.289 | 0.272 | 0.272 |

![rounds](results/rounds_ablation.png)

The full benchmark took 56 min on an 8 GB M1 MacBook, CPU only.

![samples](results/samples.png)

## So which block size?

For face photos there isn't a block size that gives a thumbnail you can
browse *and* hides who it is from someone with a labelled gallery. Block 32
(a 2x2 thumbnail) is the first size where identification drops under 10%, and
by then the thumbnail is useless for browsing.

So it depends on who you are protecting against:

- **Strangers without labelled photos of you** (a leaked bucket, a curious
  sysadmin): block 8 or more on a face is reasonable. They'd have to build the
  gallery first.
- **The platform itself, or anyone who can label your photos**: TPE alone
  isn't enough. Combine it with something that hides the thumbnail too for
  photos with faces, or accept that identity leaks.

Either way, pick the block size against a trained model, not by eye. A
thumbnail that looks unrecognisable to a person still gave a tiny CNN 45%.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./scripts/get_data.sh                          # ~188 MB, LFW from Hugging Face
pytest -q                                      # fast tests, no data needed
PYTHONPATH=src python -m tpeleak.experiments   # ~1 h on CPU, 3 seeds
PYTHONPATH=src python -m tpeleak.controls      # ~15 min, thumbnail-only inverter
PYTHONPATH=src python -m tpeleak.figures
PYTHONPATH=src python -m tpeleak.summarize     # prints the tables above
```

`--quick` on `experiments` does one seed with a handful of epochs if you only
want to see it work.

### Reproducing

- Python 3.11. `requirements.txt` only gives minimum versions. The tests
  pass here with numpy 2.4.6 and torch 2.16.0.
- Splits, keys and training are all seeded, and everything runs on CPU.
  The seed 0 plaintext accuracy comes out the same when re-run on my M1.
  I have not checked other machines, so expect small differences there.
- `experiments` overwrites `results/results.json` and `controls` overwrites
  `results/controls.json`, so `git diff results/` shows what moved.
  `--quick` writes to `results_quick.json` instead.
- `summarize` only reads those two JSON files, so you can print the tables
  without downloading data or training anything.

## Limits, honestly

- 64x64 faces and 62 people. A bigger gallery makes identification harder and
  a bigger image makes each block cover less of the face, so read the block
  sizes as "fraction of the face", not as absolute pixels.
- The models are small on purpose. A bigger attacker would do at least as
  well, so these numbers are a floor on the leak, not a ceiling.
- The inversion attack and the rounds ablation are one seed. The ID numbers
  are three seeds, mean ± std.
- Everyone in the test set is also in the training set, with other photos. That
  is the point for identification, but it can flatter the inverter. Photos from
  the same event can also end up on both sides of the split; I did not check.
- 1.6% is a uniform guess. Always naming one person with 40 photos gets 10 of
  the 481 test photos, 2.1%, so the raw thumbnail at block 32 is at chance.
- The cipher uses NumPy's PCG64 seeded from HMAC-SHA256. Fine for measuring
  leakage, not something to protect real photos with.
- One TPE family (pair substitution). Schemes that keep a different summary
  of the image need their own measurement.

## Layout

```
src/tpeleak/tpe.py          the cipher
src/tpeleak/data.py         LFW loading and per-person split
src/tpeleak/models.py       SmallCNN (classifier), TinyUNet (inverter)
src/tpeleak/train.py        training loops
src/tpeleak/experiments.py  main benchmark -> results/results.json
src/tpeleak/controls.py     thumbnail-only inverter -> results/controls.json
src/tpeleak/figures.py      plots
src/tpeleak/summarize.py    README tables
```
