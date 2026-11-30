import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from identify import Identifier
from sprites import Pipeline


# Paths
ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
OUTPUTS = ROOT / "outputs"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Drawing colours
BOX_COLOUR = "#00ffff"
DARK_COLOUR = "#101820"


def display_name(name):
  if name == "drop":
    return "Not a unit"
  words = name.replace("-", " ").title()
  return words.replace("Pekka", "P.E.K.K.A")


def draw_box(draw, x1, y1, x2, y2, line_width):
  draw.rectangle((x1, y1, x2, y2), outline=DARK_COLOUR, width=line_width + 2)
  inner = (x1 + 1, y1 + 1, max(x1 + 1, x2 - 1), max(y1 + 1, y2 - 1))
  draw.rectangle(inner, outline=BOX_COLOUR, width=line_width)


def draw_label(draw, font, text, box_left, box_top, image_width):
  left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
  tag_width = right - left + 10
  tag_height = bottom - top + 8

  tag_x = max(0, min(int(box_left), image_width - tag_width))  # keep the tag inside the image
  tag_y = int(box_top) - tag_height

  draw.rectangle((tag_x, tag_y, tag_x + tag_width, tag_y + tag_height), fill=DARK_COLOUR)
  draw.text((tag_x + 5, tag_y + 4 - top), text, font=font, fill=BOX_COLOUR)


def annotate(image, detections):
  output = image.copy()
  draw = ImageDraw.Draw(output)

  # Scale the text and lines with the image, so they look the same on small and large images.
  shortest_side = min(image.size)
  font_size = max(14, round(shortest_side / 42))
  font = ImageFont.load_default(size=font_size)
  line_width = max(2, round(shortest_side / 220))


  if not detections:
    draw.rectangle((0, 0, image.width, font_size + 16), fill=DARK_COLOUR)
    draw.text((8, 6), "No sprites detected above the confidence threshold", font=font, fill="white")
    return output

  # Least confident first, so the most confident labels are drawn last and end up on top.
  ordered = sorted(detections, key=lambda detection: detection[5])

  # All the boxes first, then all the labels, so no box is drawn over a label.
  for x1, y1, x2, y2, _, _ in ordered:
    draw_box(draw, x1, y1, x2, y2, line_width)
  for x1, y1, x2, y2, name, confidence in ordered:
    label = f"{display_name(name)} {confidence:.0%}"
    draw_label(draw, font, label, x1, y1, image.width)
  return output


def label_image(source, destination, pipeline, identifier):
  with Image.open(source) as loaded:
    image = ImageOps.exif_transpose(loaded).convert("RGB")  # exif_transpose: undo phone rotation
  arena_box, detections = pipeline.detect(image)

  boxes = []
  for x1, y1, x2, y2, _, _ in detections:
    boxes.append((x1, y1, x2, y2))
  names = identifier.classify(image, arena_box, boxes)

  detections = []
  for (x1, y1, x2, y2), (name, probability) in zip(boxes, names):
    detections.append((x1, y1, x2, y2, name, probability))

  destination.parent.mkdir(parents=True, exist_ok=True)
  annotate(image, detections).save(destination)

  if detections:
    most_confident_first = sorted(detections, key=lambda detection: -detection[5])
    found = ", ".join(display_name(detection[4]) for detection in most_confident_first)
    print(f"  {len(detections)} sprite(s): {found}")
  else:
    print("  no sprites above the cut-off")
  print(f"  Saved: {destination}")
  return destination


def find_images(folder):
  if not folder.is_dir():
    return []

  images = []
  for path in folder.iterdir():
    is_image = path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    if is_image:
      images.append(path)

  return images


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--confidence", type=float, default=.05)
  args = parser.parse_args(argv)

  images = find_images(INPUTS)
  if not images:
    print(f"No images in {INPUTS}. Add PNG, JPG, WEBP or BMP screenshots there and run again.")
    return 1

  print(f"Processing {len(images)} file(s)...", flush=True)
  pipeline = Pipeline(args.confidence)
  identifier = Identifier()

  for number, image in enumerate(images, start=1):
    print(f"[{number}/{len(images)}] {image.name}", flush=True)
    destination = OUTPUTS / f"{image.stem}_labeled.png"
    label_image(image, destination, pipeline, identifier)

  print(f"Finished: {len(images)} saved.")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
