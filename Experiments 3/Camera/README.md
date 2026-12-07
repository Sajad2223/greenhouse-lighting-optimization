# Greenhouse Lettuce Image Processing

This project selects the best daily image for each greenhouse camera, organizes
those images by camera, and estimates lettuce leaf area by pot using the
4-inch pot diameter as the scale reference.

## Files

- `select_best_images.py` scans raw greenhouse images, scores image quality,
  writes one selected image per camera per day, and logs every selected,
  rejected, or skipped image.
- `estimate_leaf_area.py` reads `selected_images/`, segments green leaves in
  configured pot ROIs, filters unreliable measurements, and writes pot-level
  and cultivar summary CSVs.
- `config_example.yaml` contains editable camera, pot, cultivar, ROI, scale,
  segmentation, and reliability settings.
- `requirements.txt` lists the Python packages used by the scripts.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Select Best Images

Run from the folder containing the dated image folders and `captures/`:

```bash
python select_best_images.py \
  --input-dir . \
  --captures-dir captures \
  --output-dir selected_images \
  --log-csv selected_image_log.csv
```

Output images are written as:

```text
selected_images/camera_01/YYYY-MM-DD.jpg
selected_images/camera_02/YYYY-MM-DD.jpg
...
selected_images/camera_12/YYYY-MM-DD.jpg
```

The selector parses dates and camera IDs from filenames and parent folders. It
handles names like `sweep005_module3-4_CAM3_20260402_052457_700.jpg`,
`latest_CAM8.jpg` inside a date folder, and similar variants.

If your filenames use a different convention, edit these functions in
`select_best_images.py`:

- `parse_date_from_text`
- `parse_camera_id_from_text`
- `parse_time_from_text`
- `parse_image_metadata`

The log file `selected_image_log.csv` includes the original image path, selected
image path, image-quality score, blur score, exposure score, contrast score,
resolution score, green fraction, readable flag, and reason for selection,
rejection, or skipping.

## 2. Configure Pot Locations

Edit `config_example.yaml` before final leaf-area analysis. By default,
`cameras: {}` is empty, so all cameras use automatic pot detection and all
measurements stay unreliable. Copy entries from `camera_mapping_template` into
`cameras:` and replace the example values with measured ROIs.

For each camera and pot, set:

- `pot_id`
- `cultivar`: `Hydrolique`, `Rabello`, or `Sungari`
- `roi`: `[x, y, width, height]` in pixels or fractions
- `pot_diameter_pixels`, either once per camera or per pot
- `mapping_verified: true` after checking the ROIs and scale in debug images

The real-world scale is based on `pot_diameter_inches: 4.0`.

If automatic scale estimation is used from the ROI, rows are marked with a note
so you can replace it with measured `pot_diameter_pixels`.

## 3. Estimate Leaf Area

Run:

```bash
python estimate_leaf_area.py \
  --selected-dir selected_images \
  --config-file config_example.yaml \
  --output-dir . \
  --save-debug-images
```

Outputs:

- `leaf_area_by_pot.csv`
- `leaf_area_summary_by_camera.csv`
- `debug_leaf_masks/camera_01/...` when `--save-debug-images` is used

`leaf_area_by_pot.csv` keeps raw measurements and reliability reasons. Columns
include `leaf_area_pixels`, `leaf_area_square_inches`, and
`leaf_area_square_centimeters`.

Reliability checks include blur, missing ROI/scale, missing camera-day image,
leaf mask too small or too large, low segmentation confidence, and strong
nearby-day outliers for the same pot.

`leaf_area_summary_by_camera.csv` averages reliable pot measurements for each
lettuce cultivar within each camera on each date.

## 4. Prepare Experiment Data

Run:

```bash
python prepare_experiment_leaf_area_data.py \
  --input-csv leaf_area_by_pot.csv \
  --output-dir .
```

Outputs:

- `cleaned_leaf_area_by_pot_replicates.csv`
- `cleaned_leaf_area_daily_summary.csv`
- `cleaned_leaf_area_camera_summary.csv`
- `final_leaf_area_for_statistics.csv`
- `leaf_area_cleaning_report.csv`

By default, this preparation step promotes auto-detected pots to stable default
IDs such as `R01_C03_P012`, assigns cultivars by cycling
`Hydrolique,Rabello,Sungari`, and uses the 4-inch pot scale already recorded in
the leaf-area file. Disable that fallback with
`--disable-auto-detected-defaults`, or change the cycle with
`--default-cultivar-sequence Hydrolique,Rabello,Sungari`.

## Tuning

Use debug images to tune:

- Pot ROIs and `pot_diameter_pixels` in `config_example.yaml`
- HSV thresholds: `hsv_green_lower` and `hsv_green_upper`
- Excess Green threshold: `excess_green_threshold`
- Morphology settings and minimum contour area
- Reliability thresholds for blur, segmentation confidence, and leaf-area range

Unconfigured cameras fall back to automatic pot detection. The default tries
Hough circle detection for pot rims, then falls back to rough green-object
detection. Those rows are marked unreliable and are not used in cultivar
averages. Add manual pot mapping for final analysis.
