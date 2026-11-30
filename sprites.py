"""Find the sprites (troops) on the Clash Royale arena with SudhishNeel's pretrained YOLOv8s "v10".

detect.py uses this to box the troops, and identify.py (DINOv2) names them.
"""
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
# ultralytics picks its settings folder when it is imported, so this has to come before the import.
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".local-config"))

import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes


MODEL = ROOT / "models" / "clash-v10.pt"

# Where the arena is in a full phone screenshot
# From KataCR (github.com/wty-yy/KataCR, build_dataset/constant.py, MIT licence).
ARENA_PRESETS = {
  (2.13, 2.14): (0.026, 0.048, 0.960, 0.710),
  (2.16, 2.17): (0.021, 0.073, 0.960, 0.700),
  (2.22, 2.23): (0.020, 0.070, 0.960, 0.690),
}

# Everything detected and named: troops, and the building cards a player places (Tesla, Cannon, ...).
TROOPS = {
  "archer", "archer-queen", "baby-dragon", "baby-goblin", "balloon", "bandit", "barbarian",
  "barbarian-hut", "bat", "battle-healer", "battle-ram", "berserker", "bomb-tower", "bomber",
  "boss-bandit", "bowler", "cannon", "cannon-cart", "dark-prince", "dart-goblin",
  "electro-dragon", "electro-giant", "electro-spirit", "electro-wizard", "elite-barbarian",
  "elixir-collector", "elixir-golem-big", "elixir-golem-mid", "elixir-golem-small",
  "executioner", "fire-spirit", "firecracker", "fisherman", "flying-machine", "furnace",
  "giant", "giant-skeleton", "goblin", "goblin-brawler", "goblin-cage", "goblin-demolisher",
  "goblin-drill", "goblin-giant", "goblin-hut", "goblin-machine", "goblinstein",
  "golden-knight", "golem", "golemite", "guard", "heal-spirit", "hog", "hog-rider", "hunter",
  "ice-golem", "ice-spirit", "ice-wizard", "inferno-dragon", "inferno-tower", "knight",
  "lava-hound", "lava-pup", "little-prince", "lumberjack", "magic-archer", "mega-knight",
  "mega-minion", "mighty-miner", "miner", "mini-pekka", "minion", "minion-giant", "monk",
  "mortar", "mother-witch", "musketeer", "night-witch", "pekka", "phoenix-big", "phoenix-small",
  "prince", "princess", "raging-prince", "ram-rider", "rascal-boy", "rascal-girl", "ronin",
  "royal-ghost", "royal-giant", "royal-guardian", "royal-hog", "royal-recruit", "rune-giant",
  "skeleton", "skeleton-army", "skeleton-barrel", "skeleton-dragon", "skeleton-king", "sparky",
  "spear-goblin", "spirit-empress", "suspicious-bush", "tesla", "tombstone", "valkyrie",
  "wall-breaker", "witch", "wizard", "x-bow", "zappy",
}


def is_troop(name):
  base_name = name.removesuffix("-hero").removesuffix("-evolution")
  return base_name in TROOPS


def arena(width, height):
  """The arena rectangle (x, y, width, height) inside an image of this size.

  v10 was trained on 568 x 896 arena crops, so a full phone screenshot (height/width ratio
  2.13, 2.16 or 2.22) is cropped to the arena first. Any other image is assumed to be an
  arena crop already, and is used whole.
  """
  ratio = height / width
  for (low, high), (x, y, w, h) in ARENA_PRESETS.items():
    if low <= ratio <= high:
      return int(width * x), int(height * y), int(width * w), int(height * h)
  return 0, 0, width, height


class Pipeline:
  """v10 used as a sprite detector: one box per troop, whatever the troop is.

  v10 gives every candidate box a probability for each of its 187 classes. We turn those into
  one "sprite score" per box, using the troop classes only:
    score="max"  v10's usual confidence: the probability of the single most likely troop.
    score="any"  the probability that the box is *some* troop: 1 - prod(1 - p) over the troops.
                 A unit that looks like several troops at once (golem 0.3, mega-knight 0.25,
                 giant 0.2) scores about 0.6 instead of 0.3, so it is less likely to be dropped.
  Boxes scoring below `confidence` are dropped, and boxes that overlap by more than `iou`
  are merged whatever their names (ultralytics' non-maximum suppression).
  """

  def __init__(self, confidence=.05, score="any", iou=.4, imgsz=800):
    self.confidence = confidence
    self.score = score
    self.iou = iou

    self.model = YOLO(str(MODEL))
    blank_arena = np.zeros((896, 568, 3), np.uint8)
    self.model.predict(blank_arena, imgsz=imgsz, verbose=False)
    self.predictor = self.model.predictor
    self.names = self.model.names 

    troop_classes = [number for number, name in sorted(self.names.items()) if is_troop(name)]
    self.troop_classes = torch.tensor(troop_classes, device=self.predictor.device)

  def sprite_score(self, troop_probabilities):
    if self.score == "max":
      return troop_probabilities.amax(1, keepdim=True)
    return 1 - torch.prod(1 - troop_probabilities, 1, keepdim=True)

  def detect(self, image):
    """Find the sprites in a PIL RGB image.

    Returns (arena rectangle, detections). Each detection is
    (x1, y1, x2, y2, v10's most likely troop, sprite score) in the original image's pixels.
    """
    # Crop to the arena.
    arena_x, arena_y, arena_w, arena_h = arena(*image.size)
    crop = image.crop((arena_x, arena_y, arena_x + arena_w, arena_y + arena_h))
    pixels = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)  # ultralytics expects BGR, PIL gives RGB

    # Run v10 model
    model_input = self.predictor.preprocess([pixels])
    with torch.no_grad():
      output = self.predictor.model(model_input)
    if isinstance(output, (list, tuple)):
      output = output[0]
    boxes = output[:, :4]
    troop_probabilities = output[:, 4:].index_select(1, self.troop_classes)

    # Score each box, then drop weak boxes and merge overlapping ones.
    scores = self.sprite_score(troop_probabilities)
    kept, kept_numbers = non_max_suppression(
      torch.cat([boxes, scores], 1), self.confidence, self.iou,
      agnostic=True, max_det=100, nc=1, return_idxs=True)
    kept, kept_numbers = kept[0], kept_numbers[0]  # the first (and only) image

    # Move the boxes from the model's input size back to the crop, then to the original image.
    kept_boxes = scale_boxes(model_input.shape[2:], kept[:, :4].clone(), pixels.shape[:2])
    kept_scores = kept[:, 4]
    best_troops = self.troop_classes[troop_probabilities[0, :, kept_numbers].argmax(0)]

    detections = []
    for (x1, y1, x2, y2), score, troop in zip(kept_boxes.tolist(), kept_scores.tolist(), best_troops.tolist()):
      detections.append((x1 + arena_x, y1 + arena_y, x2 + arena_x, y2 + arena_y,
                         self.names[int(troop)], float(score)))
    return (arena_x, arena_y, arena_w, arena_h), detections
