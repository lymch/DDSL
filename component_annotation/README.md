\# Component Annotation



This example demonstrates SAM 3 foreground segmentation and template-based position labeling for Pushpins.



\## Requirements



Install SAM 3 and its dependencies following the official instructions. NumPy, Pillow, and OpenCV are also required.



Set `CHECKPOINT\_PATH` in `generate\_sam\_masks.py` to the location of `sam3.pt`. Model weights are not included.



\## Execution



Place `000.png`–`004.png` alongside the scripts. Run the following commands from the `pushpins` directory.



\### 1. Generate Foreground Masks



```bash

python generate\_sam\_masks.py

```



Generates binary masks in `outputs/masks/`, with background labeled `0` and pushpins labeled `1`.



\### 2. Define the Reference Template



```bash

python define\_pushpins\_template.py

```



Mark the 24 grid intersections on `000.png` from left to right and top to bottom, then press `S` to save `pushpins\_template.json`.



Skip this step when using the provided template.



\### 3. Assign Position Classes



```bash

python generate\_position\_sam\_masks.py

```



Automatically aligns the reference template and saves masks to `outputs/position\_masks/`. Background is labeled `0`, and the 15 grid positions are labeled `1–15` in row-major order.



Set `OVERWRITE = True` in this script to replace existing position masks.



\## Outputs



Masks are saved as indexed PNG images with the original filenames. Pixel values represent class IDs, and colors are provided for visualization.

