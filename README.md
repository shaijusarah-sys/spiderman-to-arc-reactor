# 🕷️ Spider-Man to Arc Reactor: Same Stats, Different Data

> 2,500 random points turn into Spider-Man's mask, then Iron Man's arc reactor. The **mean, standard
> deviation and correlation never change**, not even by a rounding error.

![Spider-Man to Arc Reactor morph](spiderman_to_arc_reactor.gif)

## Why this exists

Summary statistics can look identical while the data behind them is completely different. This
project makes that point visual: every frame prints the same numbers, yet the picture goes from
random noise to a superhero mask to an engraved arc reactor.

The lesson: **always plot your data before trusting a summary table.**

It follows the idea of the [Datasaurus Dozen](https://www.autodesk.com/research/publications/same-stats-different-graphs)
(Matejka & Fitzmaurice, 2017).

## Quick start

```bash
git clone https://github.com/YOUR_USERNAME/spiderman-to-arc-reactor.git
cd spiderman-to-arc-reactor
pip install -r requirements.txt     # ffmpeg must also be installed
python spiderman_to_arc_reactor.py
```

Output: `spiderman_to_arc_reactor.gif` (about 110 frames, runs in about a minute).

**Google Colab:** paste `spiderman_to_arc_reactor.py` into a cell and run it. The GIF displays at the end.

## Use your own data

Set `DATA_PATH` at the top of the script, or pass a CSV on the command line:

```bash
python spiderman_to_arc_reactor.py my_data.csv
```

The first two numeric columns are used as x and y, and their real mean, SD and correlation are
held fixed. With your own data the shapes may look slightly stretched, and fewer than about 2,000
rows makes the engraved text on the reactor rough.

## How it works

1. **Shapes as points.** The mask and the arc reactor are each built from the same number of points as your data
   (web strands, outlines, eye lenses, copper coils, engraved text bent along the rim).
2. **Smooth motion.** Points are paired with target positions using the Hungarian algorithm
   (`scipy.optimize.linear_sum_assignment`), so each point takes a short, direct path.
3. **Stats locked.** Every frame goes through an affine correction (symmetric whitening) so the
   mean, SD and correlation match exactly.
4. **Rendering.** Frames are drawn with Matplotlib and joined into a GIF with ffmpeg.

## Tweak it

| What | Where |
|---|---|
| Number of points | `N` in section 1 |
| Morph length / pauses | `STEPS` and `HOLD` in section 3 |
| Colours | `MASK_COL` and `REACTOR_COL` |
| Which shape stays undistorted | `RHO` in section 3 |

## Requirements

Python 3.9+, `numpy`, `pandas`, `matplotlib`, `scipy`, and `ffmpeg`.

## Credits

Fan project. Marvel characters and designs belong to Marvel/Disney.
Idea inspired by the Datasaurus Dozen and Alberto Cairo's *Datasaurus*.
