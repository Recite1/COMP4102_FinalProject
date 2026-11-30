import os
from pathlib import Path

import numpy as np
from PIL import Image

from sprites import is_troop

ROOT = Path(__file__).resolve().parent
CLASSIFIER = ROOT / "models/dinov2-crop-classifier.pt"
FRAME_SIZE = (568, 896)

class Identifier:
  def __init__(self, weights=CLASSIFIER):
    os.environ.setdefault("TORCH_HOME", str(Path.home() / ".cache/torch"))
    import torch
    self.torch = torch
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    self.classes = checkpoint["classes"]
    self.troop_mask = torch.tensor([float(is_troop(name)) for name in self.classes])
    self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=False, verbose=False)
    self.backbone.load_state_dict(checkpoint["backbone"])
    self.head = torch.nn.Linear(384, len(self.classes))
    self.head.load_state_dict(checkpoint["head"])
    self.device = "cuda" if torch.cuda.is_available() else "cpu"
    self.backbone.to(self.device).eval()
    self.head.to(self.device).eval()

  def classify(self, image, arena_box, boxes, troops_only=True):
    if not boxes:
      return []
    # Cut out the arena and resize it to the classifier's frame size, then cut each box from that.
    arena_x, arena_y, arena_w, arena_h = arena_box
    frame = image.crop((arena_x, arena_y, arena_x + arena_w, arena_y + arena_h)).resize(FRAME_SIZE, Image.BICUBIC)
    scale_x = FRAME_SIZE[0] / arena_w
    scale_y = FRAME_SIZE[1] / arena_h
    batch = []
    for x1, y1, x2, y2 in boxes:
      left = round((x1 - arena_x) * scale_x)
      top = round((y1 - arena_y) * scale_y)
      right = round((x2 - arena_x) * scale_x)
      bottom = round((y2 - arena_y) * scale_y)
      crop = frame.crop((left, top, right, bottom))
      side = max(crop.size)
      square = Image.new("RGB", (side, side))
      square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
      array = np.asarray(square.resize((112, 112)), dtype=np.float32) / 255
      batch.append(((array - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1))
    with self.torch.no_grad():
      features = self.backbone(self.torch.from_numpy(np.stack(batch)).float().to(self.device))
      probabilities = self.torch.softmax(self.head(features), 1).cpu()
    if troops_only:
      probabilities = probabilities * self.troop_mask
      probabilities = probabilities / probabilities.sum(1, keepdim=True).clamp_min(1e-9)
    values, indices = probabilities.max(1)
    return [(self.classes[i], float(v)) for i, v in zip(indices.tolist(), values.tolist())]
