# Traffic Light Color Reader

A proof-of-concept program that finds traffic lights in a photo and reports whether each one is **red, yellow, or green**. It is the software core of a planned low-cost, in-car device for drivers who are color blind or have low vision, built for the GCI-200 Grand Challenge on Visual Disabilities.

> **Status: midway prototype.** The program works on still images on a laptop. Running it on a Raspberry Pi with a camera, testing at night and in glare and rain, and reducing false detections are planned for GCI-250. See [Known limitations](#known-limitations).

## How it works

1. **Detect.** A pretrained YOLO model (`yolov8n`, trained on the COCO dataset) finds traffic lights in the image.
2. **Crop.** Each detected light is cut out of the image.
3. **Classify.** The crop is converted to HSV (hue, saturation, value). Pixels that are bright and vivid enough are counted in red, yellow, and green hue ranges, and the color with the most pixels wins. If no color clearly wins, the result is `UNKNOWN`.
4. **Report.** The result is printed, and an annotated copy of the image is saved.

`UNKNOWN` is deliberate: for a safety tool, "I can't tell" is better than a wrong guess.

## Requirements

- Python 3 (developed on 3.13; if installing PyTorch fails, use Python 3.12)
- An internet connection on the first run, to download the YOLO model (about 6 MB)

## Installation

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# one image
python traffic_light.py path/to/image.jpg

# a whole folder of images
python traffic_light.py path/to/folder

# a folder, scored against an answer key
python traffic_light.py path/to/folder --labels labels.csv
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--labels FILE` | none | CSV answer key. Prints accuracy and lists failures. |
| `--conf VALUE` | `0.25` | Minimum YOLO confidence to keep a detection. |
| `--save-dir DIR` | `results` | Folder for annotated images. Use `""` to skip saving. |

### Example output

```
image1.jpg: light 1 -> GREEN (detector 0.86, color 1.00, crop 31x61px, pixels {'RED': 0, 'YELLOW': 0, 'GREEN': 107})
```

Each line gives the label, the detector's confidence, the color confidence, the crop size, and the raw pixel counts for each color. The numbers are there to help with debugging.

### Answer key format (`labels.csv`)

```
filename,label
red1.jpg,RED
green1.jpg,GREEN
yellow1.jpg,YELLOW
```

Labels must be `RED`, `YELLOW`, or `GREEN`, and filenames must match exactly. When an image contains several lights, the most confidently detected light that has a real color represents the image.

## Settings you can tune

These are constants at the top of `traffic_light.py`.

| Setting | Value | Meaning |
|---|---|---|
| `DETECT_CONF` | 0.25 | Minimum YOLO confidence |
| `MIN_SAT`, `MIN_VAL` | 100, 120 | Pixels paler or darker than this are ignored (scale 0–255) |
| `HUE_RANGES` | red 0–12 and 170–179, yellow 15–35, green 40–95 | Hue ranges on OpenCV's 0–179 scale |
| `MIN_COLOR_FRACTION` | 0.01 | The winning color must cover at least 1% of the crop |
| `DOMINANCE` | 0.6 | The runner-up must have under 60% of the winner's pixels |
| `GREEN_MIN_PIXELS`, `GREEN_VS_YELLOW` | 40, 0.04 | Green-over-yellow rule (see below) |

**Green-over-yellow rule.** Some signals have yellow-painted housings, which can outvote a small lit green lamp. Yellow paint and yellow lamps never produce green hues, so if green has at least 40 pixels, at least 4% as many as yellow, and more than red, the yellow count is ignored.

## Results so far

On our 15-image test set (6 red, 6 green, 3 yellow, public photos), the final version labels all 15 correctly. **Treat this as optimistic:** the thresholds were tuned using these same images, and most are clear daytime photos.

## Known limitations

- Tested only on a small set of still images, mostly in clear daytime conditions.
- Night, glare, and rain are not yet tested systematically. Glare can shift a lit red lamp toward yellow.
- Unlit or backward-facing signals can still receive a color label, so a photo with several signals may include false detections.
- The program does not decide which signal applies to the driver's lane.
- Only red, yellow, and green solid lights are handled (no arrows or flashing lights), and only US-style signals.

## Roadmap (GCI-250)

- [ ] Run on a Raspberry Pi 5 with a camera
- [ ] Test on a larger set that includes night, glare, and rain
- [ ] Reduce false detections on unlit or backward-facing signals
- [ ] Output a single letter (R, Y, G) on a display

## Test images

The test photos were found online and are not included in this repository. [TODO: list the sources, licenses, and date accessed.]

## Team

Andrew (hardware), Brianna (administration, writeups, accessibility, design), Jason (software).

[TODO: course name, instructor, semester.]

## Acknowledgments

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and [OpenCV](https://opencv.org/).

## License

[TODO: choose a license, or state "All rights reserved" / "For coursework only".]