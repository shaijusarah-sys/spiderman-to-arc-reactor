# Spider-Man to Arc Reactor: same stats, different data

Random points morph into Spider-Man's mask and then Iron Man's arc reactor, while the **mean,
standard deviation and correlation stay identical in every frame**. Same summary statistics,
completely different data: always plot your data.

![Spider-Man to Arc Reactor](spiderman_to_arc_reactor.gif)

## Run

```bash
pip install -r requirements.txt   # also needs ffmpeg installed
python spiderman_to_arc_reactor.py            # generated data
python spiderman_to_arc_reactor.py data.csv   # your own CSV (first two numeric columns)
```

In Colab/Jupyter, paste the script into a cell. It displays the GIF at the end.

## How it works

1. Each shape is a set of points, one per data point.
2. Points are paired with target positions using the Hungarian algorithm
   (`scipy.optimize.linear_sum_assignment`) so the motion is short and smooth.
3. Every frame goes through an affine correction (symmetric whitening) so the mean, SD and
   correlation match exactly.
4. Frames are drawn with Matplotlib and joined into a GIF with ffmpeg.

Inspired by the [Datasaurus Dozen](https://www.autodesk.com/research/publications/same-stats-different-graphs)
(Matejka & Fitzmaurice, 2017). Fan project; Marvel characters belong to their owners.
