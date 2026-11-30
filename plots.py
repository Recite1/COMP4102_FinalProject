import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sprites import Pipeline
from evaluate import GROUPS, base_name, detect_frames, score, size_group

OUT = Path(__file__).resolve().parent / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"  # v10 is always blue, our system always orange
DINO_FLOOR = .25  # figure 1: our system drops boxes whose DINOv2 confidence is below this
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
rows = []  # (figure, series, x, y, cut-off)


def run(pipeline, split, score_name, overlap, identifier=None):
  pipeline.score, pipeline.iou = score_name, overlap
  print(f"{split}: score {score_name}, overlap {overlap}", flush=True)
  return detect_frames(split, pipeline, identifier)


def curve(frames):
  points = []
  for step in range(5, 96):
    totals, hits, predicted, correct, _ = score(frames, step / 100)
    if predicted:
      points.append((step / 100, hits["all"] / totals["all"], correct / predicted))
  return points


def percent(axis, which="xy"):
  formatter = matplotlib.ticker.PercentFormatter(1, decimals=0)
  if "x" in which:
    axis.xaxis.set_major_formatter(formatter)
  if "y" in which:
    axis.yaxis.set_major_formatter(formatter)


def precision_recall(baseline, ours):
  filtered = []
  for truth, boxes in ours:
    kept = []
    for box in boxes:
      if box[9] >= DINO_FLOOR:  # box[9]: DINOv2's confidence in its troop name
        kept.append(box)
    filtered.append((truth, kept))

  fig, ax = plt.subplots(figsize=(6.4, 4.4))
  for name, frames, colour in (("v10 default settings", baseline, BLUE), ("Our system", filtered, ORANGE)):
    points = curve(frames)
    ax.plot([p[1] for p in points], [p[2] for p in points], color=colour, lw=2, label=name)
    rows.extend(("precision_recall", name, f"{r:.4f}", f"{p:.4f}", cut) for cut, r, p in points)
  ax.set(xlabel="Recall (labelled troops found)", ylabel="Precision (predicted correct troops)",
         title="Test split: precision vs recall")
  percent(ax)
  ax.legend(loc="lower left")
  fig.savefig(OUT / "1_precision_recall.png")
  plt.close(fig)


def grouped_bars(ax, categories, series):
  """series: [(label, colour, values)] -> grouped vertical bars with a 2 px white gap between bars."""
  width = .8 / len(series)
  for i, (label, colour, values) in enumerate(series):
    xs = [c + (i - (len(series) - 1) / 2) * width for c in range(len(categories))]
    ax.bar(xs, values, width, color=colour, label=label, edgecolor="white", linewidth=1.5)
  ax.set_xticks(range(len(categories)), categories)
  ax.grid(axis="x", visible=False)
  percent(ax, "y")


def naming_by_size(ours):
  *_, pairs = score(ours, .05)  # detect.py's default cut-off
  groups = ["all"] + GROUPS[:3]
  namers = [("v10's own names", BLUE, 4), ("Our system (DINOv2 names)", ORANGE, 8)]
  series = []
  for label, colour, index in namers:
    values = []
    for g in groups:
      chosen = [(t, b) for t, b in pairs if g == "all" or size_group(t) == g]
      values.append(sum(base_name(b[index]) == t[4] for t, b in chosen) / len(chosen))
    rows.extend(("naming_by_size", label, g, f"{v:.4f}", .05) for g, v in zip(groups, values))
    series.append((label, colour, values))
  fig, ax = plt.subplots(figsize=(6.4, 4))
  grouped_bars(ax, ["All", "Small\n<40 px", "Medium\n40-80 px", "Large\n80+ px"], series)
  ax.set(ylim=(.5, 1), ylabel="Found sprites given the right name",
         title=f"Test split: naming accuracy by sprite size ({len(pairs):,} found sprites, cut-off 0.05)")
  ax.legend(loc="upper center", ncols=2, bbox_to_anchor=(.5, -.18))
  fig.savefig(OUT / "4_naming_by_size.png")
  plt.close(fig)


def main():
  OUT.mkdir(exist_ok=True)
  pipeline = Pipeline(.05)
  from identify import Identifier
  baseline = run(pipeline, "test", "max", .7)
  ours = run(pipeline, "test", "any", .4, identifier=Identifier())
  precision_recall(baseline, ours)
  naming_by_size(ours)
  with open(OUT / "figures.csv", "w", newline="", encoding="utf-8") as file:
    csv.writer(file).writerows([("figure", "series", "x", "y", "cut_off"), *rows])
  print(f"Saved to {OUT}")


if __name__ == "__main__":
  main()
