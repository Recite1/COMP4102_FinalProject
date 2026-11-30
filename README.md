# Clash Royale sprite detector


## How it works

1. **Arena crop.** Full phone screenshots are cropped to the arena, using proportions from KataCR. Any other image is assumed to be an arena crop already.
2. **Detection.** The boxes come from [SudhishNeel's pretrained YOLOv8s "v10"](https://huggingface.co/SudhishNeel/clash-royale-detector), which has 187 classes (`models/clash-v10.pt`).
4. **Box merging.** Boxes that overlap by more than IoU 0.4 are merged, whatever their names. Boxes scoring at least the cut-off (default 0.05) are kept.
5. **Naming.** Each box is cut out and named by SudhishNeel's DINOv2 crop classifier (`identify.py`),

## Setup

Requires Python 3.13. From the project folder, create a virtual environment and install the packages:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## How to use on your own images

Put PNG, JPG, WEBP or BMP screenshots in `inputs/`, then run, from the project folder:

```powershell
.\.venv\Scripts\python.exe detect.py
```

`inputs/x.png` is saved as `outputs/x_labeled.png`, and each box shows the name and its confidence.

Option: `--confidence 0.15`, for fewer false boxes but more misses.


## Files

| Path | Purpose |
|---|---|
| `detect.py` | The script to run: labels every image in `inputs/` and saves it to `outputs/` |
| `sprites.py` | Used by `detect.py`: v10 sprite detection (arena crop, troop and building list, sprite score, box merging) |
| `identify.py` | Used by `detect.py`: names each detected box with DINOv2 |
| `models/` | `clash-v10.pt` (YOLOv8) `dinov2-crop-classifier.pt` (DINOv2) |
| `inputs/`, `outputs/` | Sample screenshots and their labelled results |

**The report's results** (need KataCR's dataset):

| Path | Purpose |
|---|---|
| `evaluate.py` | Scores detection and naming against KataCR's labelled frames, including the session split |
| `plots.py` | Draws the report figures into `figures/` |
| `figures/` | The figures and `figures.csv`, every number plotted |

## Credits

Neither model was trained or fine-tuned by this project, and the test data was not created by it.

**v10 detector:** SudhishNeel, https://huggingface.co/SudhishNeel/clash-royale-detector


**DINOv2 troop classifier:** SudhishNeel, https://huggingface.co/SudhishNeel/clash-royale-detector

**KataCR** :
- Arena crop proportions: `ARENA_PRESETS` in `sprites.py` comes from https://github.com/wty-yy/KataCR 
- Test data: https://github.com/wty-yy/Clash-Royale-Detection-Dataset, `images/part2`. v10 was not trained on these frames


## AI use
Most of the code for `evaluate.py` `plots.py` were written with AI assistant.