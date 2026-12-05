import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


SCRIPT_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = Path(r"D:\hebut\phd\scientific\code\sam3_yolo\sam3.pt")

OUTPUT_DIR = SCRIPT_DIR / "outputs" / "masks"
IMAGE_NAMES = [f"{i:03d}.png" for i in range(5)]

PROMPT = "each pin"
CONFIDENCE_THRESHOLD = 0.38
PALETTE = [
    0, 0, 0,  # 0: Background
    255, 0, 0,  # 1
    0, 255, 0,  # 2
    0, 0, 255,  # 3
    255, 255, 0,  # 4
    255, 0, 255,  # 5
    0, 255, 255,  # 6
    255, 128, 0,  # 7
    128, 0, 255,  # 8
    0, 128, 128,  # 9
    128, 128, 0,  # 10
    255, 153, 204,  # 11
    102, 255, 102,  # 12
    51, 153, 255,  # 13
    204, 102, 0,  # 14
    153, 51, 102,  # 15
]
PALETTE += [0] * (768 - len(PALETTE))


def to_numpy(value):
    """Convert a tensor or array-like object to a NumPy array."""
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def synchronize(device):
    """Wait for GPU operations to complete before recording time."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_label_mask(labels, path):
    """Save an indexed PNG while preserving label values."""
    height, width = labels.shape

    mask_image = Image.frombytes(
        "P",
        (width, height),
        labels.astype(np.uint8).tobytes(),
    )
    mask_image.putpalette(PALETTE)
    mask_image.save(path, format="PNG")


@torch.inference_mode()
def generate_masks(image, processor):
    """Generate and merge pin masks into a foreground label map."""
    state = processor.set_image(image)
    output = processor.set_text_prompt(
        state=state,
        prompt=PROMPT,
    )

    width, height = image.size
    raw_masks = output.get("masks")

    if raw_masks is None:
        masks = np.zeros((0, height, width), dtype=bool)
    else:
        masks = to_numpy(raw_masks)

        if masks.size == 0:
            masks = np.zeros((0, height, width), dtype=bool)
        else:
            # Support [N, 1, H, W], [N, H, W], and [H, W].
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            elif masks.ndim == 2:
                masks = masks[None, ...]

            if masks.ndim != 3:
                raise ValueError(
                    f"Unexpected SAM 3 mask shape: {masks.shape}"
                )

            if masks.shape[1:] != (height, width):
                raise ValueError(
                    f"Mask dimensions {masks.shape[1:]} do not match "
                    f"the input image dimensions {(height, width)}."
                )

            masks = masks > 0

    labels = np.zeros((height, width), dtype=np.uint8)
    if masks.shape[0] > 0:
        labels[np.any(masks, axis=0)] = 1

    return labels, masks.shape[0]


def main():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"SAM 3 checkpoint not found: {CHECKPOINT_PATH}\n"
            "Update CHECKPOINT_PATH to point to your sam3.pt file."
        )

    image_paths = [SCRIPT_DIR / name for name in IMAGE_NAMES]
    missing = [
        path.name for path in image_paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing input images: {', '.join(missing)}\n"
            f"Place the images in: {SCRIPT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    device_name = (
        f"CUDA ({torch.cuda.get_device_name(device)})"
        if device.type == "cuda"
        else "CPU"
    )

    print("Pushpins Mask Generation")
    print(f"Input directory: {SCRIPT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Number of images: {len(image_paths)}")
    print(f"Device: {device_name}")
    print(f"Text prompt: {PROMPT}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print("Output labels: 0 = background, 1 = pin foreground.")
    print(
        "Position-specific classes (1–15) are assigned separately "
        "after template alignment."
    )
    print("Existing output masks with matching filenames will be overwritten.")

    print("\nLoading SAM 3...")

    model = build_sam3_image_model(
        checkpoint_path=str(CHECKPOINT_PATH),
        device=str(device),
    )
    model.eval()

    processor = Sam3Processor(
        model,
        confidence_threshold=CONFIDENCE_THRESHOLD,
    )

    print("Model loaded successfully.\n")

    inference_times = []

    for index, image_path in enumerate(image_paths, start=1):
        print(
            f"[{index}/{len(image_paths)}] Processing {image_path.name}",
            flush=True,
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        synchronize(device)
        start = time.perf_counter()

        labels, mask_count = generate_masks(image, processor)

        synchronize(device)
        elapsed = time.perf_counter() - start
        inference_times.append(elapsed)

        save_path = OUTPUT_DIR / image_path.name
        save_label_mask(labels, save_path)

        print(f"  Detected component masks: {mask_count}")
        print(f"  Segmentation time: {elapsed:.3f} s")
        print(f"  Saved: {save_path.name}")

        if mask_count == 0:
            print(
                "  Warning: No pins were detected. "
                "The saved mask contains only background."
            )

    print(f"\nCompleted: {len(image_paths)} masks saved.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(
        f"Mean segmentation time: "
        f"{np.mean(inference_times):.3f} s/image"
    )
    print(
        "Timing includes the first inference without warm-up and excludes "
        "model loading, file saving, and manual configuration."
    )


if __name__ == "__main__":
    main()
