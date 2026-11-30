import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image, ImageOps

from sprites import Pipeline, is_troop

DATASET = Path(__file__).resolve().parent / ".local-config/katacr-dataset/images/part2"

# KataCR's labelled frames split by recording session. Whole sessions go to one side, so test
# frames come from matches never used to choose settings. Validation chooses the settings
# (HISTORY.md section 15); test is scored once. Train is unused, since no model is trained here.
SPLITS = {
  "test": ["OYASSU_20230305_episodes", "WTY_20240307", "WTY_20240309"],
  "val": ["OYASSU_20230203_episodes", "WTY_20240304"],
  "train": ["OYASSU_20210528_episodes", "OYASSU_20230212_episodes", "WTY_20240218_episodes", "WTY_20240222_8spells",
            "WTY_20240227_miners", "WTY_20240301", "WTY_20240303", "WTY_20240305", "WTY_20240306", "WTY_20240308",
            "WTY_20240404", "WTY_20240412", "background", "lan77_20240406_episodes"],
}
GROUPS = ["small (<40 px)", "medium (40-80 px)", "large (80+ px)", "isolated", "crowded"]


def base_name(label):
  name = label.split("_")[0]
  name = name[:-1] if name[-1:] in "01" else name
  return name.removesuffix("-evolution").removesuffix("-hero")


def labelled_frames(folders):
  for folder in folders:
    for path in sorted(Path(folder).rglob("*.json")):
      record = json.loads(path.read_text(encoding="utf-8"))
      if "shapes" not in record or "imagePath" not in record or not (path.parent / record["imagePath"]).exists():
        continue
      boxes = []
      for shape in record["shapes"]:
        if shape.get("shape_type", "rectangle") == "rectangle" and len(shape["points"]) == 2:
          (x1, y1), (x2, y2) = shape["points"]
          if is_troop(name := base_name(shape["label"])):
            boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), name))
      yield path.parent / record["imagePath"], boxes


def iou(a, b):
  inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
  union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / union if union > 0 else 0.


def size_group(box):
  side = max(box[2] - box[0], box[3] - box[1])
  return GROUPS[0] if side < 40 else GROUPS[1] if side < 80 else GROUPS[2]


def score(frames, confidence):
  totals, hits = Counter(), Counter()
  predicted = correct = 0
  pairs = []
  for truth, boxes in frames:
    boxes = sorted((b for b in boxes if b[5] >= confidence), key=lambda b: -b[5])
    used = set()
    for box in boxes:
      best, match = .5, None
      for k, t in enumerate(truth):
        if k not in used and (overlap := iou(box, t)) >= best:
          best, match = overlap, k
      if match is not None:
        used.add(match)
        pairs.append((truth[match], box))
    predicted += len(boxes)
    correct += len(used)
    for k, t in enumerate(truth):
      crowded = any(other is not t and iou(t, other) > 0 for other in truth)
      for group in ("all", size_group(t), "crowded" if crowded else "isolated"):
        totals[group] += 1
        hits[group] += k in used
  return totals, hits, predicted, correct, pairs


def rates(totals, hits):
  return ", ".join(f"{g} {hits[g] / totals[g]:.1%}" for g in GROUPS if totals[g])


def naming_report(pairs):
  """How often each namer gives a found sprite its true troop name"""
  namers = {"v10": 4, "dinov2 (any class)": 6, "dinov2 (troops only, detect.py)": 8}
  groups, right = Counter(), {namer: Counter() for namer in namers}
  for t, box in pairs:
    for group in ("all", size_group(t)):
      groups[group] += 1
      for namer, index in namers.items():
        right[namer][group] += base_name(box[index]) == t[4]
  print(f"  names, {groups['all']} sprites that matched a labelled troop:")
  for namer in namers:
    print(f"    {namer} right {right[namer]['all'] / groups['all']:.1%}  ({rates(groups, right[namer])})")
  for floor in (.5, .75, .9):
    sure = [(t, b) for t, b in pairs if b[7] >= floor]
    if sure:
      dino = sum(base_name(b[6]) == t[4] for t, b in sure) / len(sure)
      v10 = sum(base_name(b[4]) == t[4] for t, b in sure) / len(sure)
      print(f"    DINOv2 confidence >= {floor}: {len(sure) / len(pairs):.0%} of sprites; "
            f"DINOv2 right {dino:.1%}, v10 right {v10:.1%}")
  wrong = Counter((t[4], base_name(b[8])) for t, b in pairs if base_name(b[8]) != t[4])
  print(f"    DINOv2 (troops only) most common mistakes (truth, DINOv2): {wrong.most_common(6)}")


def check_report(frames, confidence):
  _, _, base_predicted, base_correct, _ = score(frames, confidence)
  print("  DINOv2 check (remove boxes it calls not-a-troop):")
  for bar in (.5, .75, .9):
    kept = [(truth, [b for b in boxes if is_troop(base_name(b[6])) or b[7] < bar]) for truth, boxes in frames]
    totals, hits, predicted, correct, _ = score(kept, confidence)
    print(f"    at DINOv2 >= {bar}: recall {hits['all'] / totals['all']:.1%}, precision {correct / predicted:.1%}; "
          f"removed {base_correct - correct} real troops and "
          f"{(base_predicted - base_correct) - (predicted - correct)} false boxes")


def detect_frames(split, pipeline, identifier=None):
  frames = []
  for number, (image_path, truth) in enumerate(labelled_frames(DATASET / s for s in SPLITS[split]), 1):
    with Image.open(image_path) as loaded:
      image = ImageOps.exif_transpose(loaded).convert("RGB")
    arena_box, boxes = pipeline.detect(image)
    if identifier:
      regions = [b[:4] for b in boxes]
      raw = identifier.classify(image, arena_box, regions, troops_only=False)  # may say drop, building or spell
      troop = identifier.classify(image, arena_box, regions)                 # troop names only, as in detect.py
      boxes = [(*b, rn, rp, tn, tp) for b, (rn, rp), (tn, tp) in zip(boxes, raw, troop)]
    frames.append((truth, boxes))
    if number % 500 == 0:
      print(f"  {number} frames", flush=True)
  return frames


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--split", choices=list(SPLITS), default="test", help="Which split to score (default test)")
  parser.add_argument("--score", choices=["max", "any"], default="any", help="Sprite score (see sprites.Pipeline; default any)")
  parser.add_argument("--iou", type=float, default=.4, help="NMS overlap at which boxes are merged (default 0.4)")
  parser.add_argument("--imgsz", type=int, default=800, help="Model input size (default 800)")
  parser.add_argument("--cutoffs", type=float, nargs="+", default=[.05, .15], help="Cut-offs to report (default 0.05 0.15)")
  parser.add_argument("--names", action="store_true", help="Also check names: v10's vs DINOv2's (identify.py)")
  args = parser.parse_args(argv)

  pipeline = Pipeline(.05, args.score, args.iou, args.imgsz)
  identifier = None
  if args.names:
    from identify import Identifier
    identifier = Identifier()
  frames = detect_frames(args.split, pipeline, identifier)

  print(f"\n{args.split} split, {len(frames)} frames | score {args.score} | iou {args.iou} | imgsz {args.imgsz}")
  curve = []
  for step in range(5, 96):
    totals, hits, predicted, correct, _ = score(frames, step / 100)
    if predicted:
      curve.append((hits["all"] / totals["all"], correct / predicted, step / 100, totals, hits))
  for floor in (.85, .90):
    ok = [c for c in curve if c[1] >= floor]
    if ok:
      recall, precision, cut, totals, hits = max(ok, key=lambda c: c[0])
      print(f"best recall at precision >= {floor:.0%}: {recall:.1%} (precision {precision:.1%}, "
            f"cut-off {cut:.2f}); {rates(totals, hits)}")
  for confidence in args.cutoffs:
    totals, hits, predicted, correct, pairs = score(frames, confidence)
    print(f"\ncut-off {confidence:.2f}: recall {hits['all'] / totals['all']:.1%} ({hits['all']}/{totals['all']}), "
          f"precision {correct / predicted:.1%} ({predicted} boxes)")
    print("  recall by group: " + rates(totals, hits))
    if identifier:
      naming_report(pairs)
      check_report(frames, confidence)


if __name__ == "__main__":
  main()
