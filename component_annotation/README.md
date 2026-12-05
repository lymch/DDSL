# Component Annotation

## Setup

Install SAM 3 and its dependencies, together with NumPy, Pillow, and OpenCV. Set `CHECKPOINT_PATH` in `generate_sam_masks.py` to the SAM 3 checkpoint location.

## Execution

Run the following commands from the `pushpins` directory containing `000.png`–`004.png`.

### 1. Generate Foreground Masks

```bash
python generate_sam_masks.py
```

Saves binary masks to `outputs/masks/`, with background labeled `0` and pushpins labeled `1`.

### 2. Define the Reference Template

```bash
python define_pushpins_template.py
```

Mark the 24 grid intersections on `000.png` from left to right and top to bottom, then press `S` to save `pushpins_template.json`.

Skip this step when using the provided template.

### 3. Assign Position Classes

```bash
python generate_position_sam_masks.py
```

Aligns the reference template and saves masks to `outputs/position_masks/`. Background is labeled `0`, and grid positions are labeled `1–15` in row-major order.

Set `OVERWRITE = True` in this script to replace existing position masks.

## Outputs

Masks are saved as indexed PNG images with the original filenames. Pixel values represent class IDs, and colors are provided for visualization.
