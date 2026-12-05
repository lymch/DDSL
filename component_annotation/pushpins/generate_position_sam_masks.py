import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ==================== Configuration ====================

SCRIPT_DIR = Path(__file__).resolve().parent

TEMPLATE_PATH = SCRIPT_DIR / "pushpins_template.json"
MASK_DIR = SCRIPT_DIR / "outputs" / "masks"
LABEL_DIR = SCRIPT_DIR / "outputs" / "position_masks"

IMAGE_NAMES = [f"{i:03d}.png" for i in range(5)]

# Set to True to replace existing position masks.
OVERWRITE = False

# Registration is performed at reduced resolution.
REGISTRATION_MAX_SIZE = 1000

# Checks for images with small camera or container movements.
MIN_ECC_SCORE = 0.50
MAX_CORNER_DISPLACEMENT_RATIO = 0.12
MIN_SCALE = 0.85
MAX_SCALE = 1.15

# Minimum fraction of a component overlapping its assigned region.
MIN_REGION_OVERLAP = 0.60

# Class 0: background. Classes 1-15: grid positions.
PALETTE = [
    0, 0, 0,
    255, 0, 0,
    0, 255, 0,
    0, 0, 255,
    255, 255, 0,
    255, 0, 255,
    0, 255, 255,
    255, 128, 0,
    128, 0, 255,
    0, 128, 128,
    128, 128, 0,
    255, 153, 204,
    102, 255, 102,
    51, 153, 255,
    204, 102, 0,
    153, 51, 102,
]
PALETTE += [0] * (768 - len(PALETTE))


# ==================== File Utilities ====================

def load_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def load_foreground(path, expected_shape):
    """Read a binary indexed mask without converting its palette."""
    with Image.open(path) as image:
        if image.mode not in ("P", "L"):
            raise ValueError(
                f"{path.name}: expected an indexed or grayscale mask, "
                f"but received mode {image.mode}."
            )
        labels = np.array(image)

    if labels.shape != expected_shape:
        raise ValueError(
            f"{path.name}: mask shape {labels.shape} does not match "
            f"image shape {expected_shape}."
        )

    if not np.all(np.isin(np.unique(labels), [0, 1])):
        raise ValueError(
            f"{path.name}: expected mask values 0 and 1 only."
        )

    return labels > 0


def save_indexed_mask(labels, path):
    """Save class IDs as an indexed PNG with the specified palette."""
    height, width = labels.shape

    image = Image.frombytes(
        "P",
        (width, height),
        labels.astype(np.uint8).tobytes(),
    )
    image.putpalette(PALETTE)
    image.save(path, format="PNG")


def load_template():
    with TEMPLATE_PATH.open("r", encoding="utf-8") as file:
        template = json.load(file)

    if template["rows"] != 3 or template["columns"] != 5:
        raise ValueError(
            "The template must contain 3 rows and 5 columns."
        )

    regions = template["regions"]
    class_ids = sorted(region["class_id"] for region in regions)

    if class_ids != list(range(1, 16)):
        raise ValueError(
            "Template class IDs must be exactly 1-15."
        )

    for region in regions:
        polygon = np.asarray(
            region["polygon_xy"],
            dtype=np.float32,
        )

        if polygon.shape != (4, 2):
            raise ValueError(
                "Each template region must contain four 2D points."
            )

        if not np.all(np.isfinite(polygon)):
            raise ValueError(
                "Template coordinates must contain finite values."
            )

    return template


# ==================== Registration ====================

def make_registration_image(rgb, foreground, size):
    """Extract container edges while suppressing pin-related edges."""
    small_rgb = cv2.resize(
        rgb,
        size,
        interpolation=cv2.INTER_AREA,
    )

    small_foreground = cv2.resize(
        foreground.astype(np.float32),
        size,
        interpolation=cv2.INTER_AREA,
    ) > 0

    excluded = cv2.dilate(
        small_foreground.astype(np.uint8),
        np.ones((15, 15), dtype=np.uint8),
        iterations=1,
    )

    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 40, 120)
    edges[excluded > 0] = 0

    edges = cv2.GaussianBlur(
        edges.astype(np.float32) / 255.0,
        (9, 9),
        2.0,
    )

    if float(edges.max()) <= 0:
        raise ValueError(
            "No usable container edges were detected."
        )

    return edges


def transform_points(points, transform):
    """Transform points from reference coordinates to target coordinates."""
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack([
        points,
        np.ones(len(points)),
    ])

    return (homogeneous @ transform.T)[:, :2]


def estimate_alignment(
    reference_rgb,
    reference_foreground,
    target_rgb,
    target_foreground,
):
    """Estimate a reference-to-target affine transformation using ECC."""
    height, width = reference_rgb.shape[:2]

    scale = min(
        1.0,
        REGISTRATION_MAX_SIZE / max(width, height),
    )
    reg_width = max(1, round(width * scale))
    reg_height = max(1, round(height * scale))
    size = (reg_width, reg_height)

    reference_edges = make_registration_image(
        reference_rgb,
        reference_foreground,
        size,
    )
    target_edges = make_registration_image(
        target_rgb,
        target_foreground,
        size,
    )

    warp = np.eye(2, 3, dtype=np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        500,
        1e-6,
    )

    # ECC maps template coordinates to input-image coordinates.
    score, warp = cv2.findTransformECC(
        reference_edges,
        target_edges,
        warp,
        cv2.MOTION_AFFINE,
        criteria,
        None,
        5,
    )

    if not np.isfinite(score) or not np.all(np.isfinite(warp)):
        raise ValueError(
            "Registration returned non-finite values."
        )

    if score < MIN_ECC_SCORE:
        raise ValueError(
            f"Low registration score: {score:.3f} "
            f"(minimum {MIN_ECC_SCORE:.2f})."
        )

    # Convert the transformation to original-image coordinates.
    scaling = np.diag([
        reg_width / width,
        reg_height / height,
        1.0,
    ])

    small_transform = np.eye(3, dtype=np.float64)
    small_transform[:2] = warp

    transform = (
        np.linalg.inv(scaling)
        @ small_transform
        @ scaling
    )

    linear = transform[:2, :2]
    scales = np.linalg.svd(linear, compute_uv=False)

    if np.linalg.det(linear) <= 0:
        raise ValueError(
            "Registration produced a reflected transformation."
        )

    if scales.min() < MIN_SCALE or scales.max() > MAX_SCALE:
        raise ValueError(
            f"Unexpected affine scale values: {scales.tolist()}."
        )

    corners = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype=np.float64)

    moved_corners = transform_points(corners, transform)
    max_displacement = np.linalg.norm(
        moved_corners - corners,
        axis=1,
    ).max()

    allowed_displacement = (
        MAX_CORNER_DISPLACEMENT_RATIO
        * np.hypot(width, height)
    )

    if max_displacement > allowed_displacement:
        raise ValueError(
            "Registration displacement exceeds the allowed range."
        )

    return transform, float(score)


def transform_regions(template, transform):
    """Map the reference grid regions onto the target image."""
    aligned_regions = []

    for region in template["regions"]:
        polygon = transform_points(
            region["polygon_xy"],
            transform,
        )

        aligned_regions.append({
            "class_id": int(region["class_id"]),
            "polygon_xy": polygon.tolist(),
        })

    return aligned_regions


# ==================== Position Label Assignment ====================

def assign_position_labels(foreground, regions):
    """Assign each foreground component to its largest-overlap region."""
    height, width = foreground.shape

    region_map = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    for region in regions:
        polygon = np.rint(
            region["polygon_xy"]
        ).astype(np.int32)

        cv2.fillPoly(
            region_map,
            [polygon],
            region["class_id"],
        )

    count, components, stats, _ = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8),
        connectivity=8,
    )

    labels = np.zeros(
        (height, width),
        dtype=np.uint8,
    )
    class_counts = {
        class_id: 0
        for class_id in range(1, 16)
    }

    for component_id in range(1, count):
        component = components == component_id
        area = int(
            stats[component_id, cv2.CC_STAT_AREA]
        )

        overlap = np.bincount(
            region_map[component],
            minlength=16,
        )

        class_id = int(
            np.argmax(overlap[1:]) + 1
        )
        overlap_fraction = float(
            overlap[class_id] / area
        )

        if overlap_fraction < MIN_REGION_OVERLAP:
            raise ValueError(
                f"Component {component_id} has ambiguous region membership: "
                f"best overlap = {overlap_fraction:.3f}. "
                "Check registration, mask fragments, or merged components."
            )

        # Preserve the entire foreground component and its boundary.
        labels[component] = class_id
        class_counts[class_id] += 1

    if not np.array_equal(labels > 0, foreground):
        raise RuntimeError(
            "Foreground preservation check failed."
        )

    return labels, count - 1, class_counts


# ==================== Main ====================

def main():
    if not TEMPLATE_PATH.is_file():
        raise FileNotFoundError(
            f"Template not found: {TEMPLATE_PATH}"
        )

    template = load_template()
    reference_name = template["reference_image"]

    if reference_name != "000.png":
        raise ValueError(
            "This example expects 000.png as the reference."
        )

    # Verify all required input files before processing.
    for name in IMAGE_NAMES:
        for path in (
            SCRIPT_DIR / name,
            MASK_DIR / name,
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required file not found: {path}"
                )

    existing_outputs = [
        LABEL_DIR / name
        for name in IMAGE_NAMES
        if (LABEL_DIR / name).exists()
    ]

    if existing_outputs and not OVERWRITE:
        raise FileExistsError(
            f"Output already exists: {existing_outputs[0]}\n"
            "Move the previous outputs or set OVERWRITE = True."
        )

    reference_rgb = load_rgb(
        SCRIPT_DIR / reference_name
    )
    height, width = reference_rgb.shape[:2]

    if (
        template["image_width"] != width
        or template["image_height"] != height
    ):
        raise ValueError(
            "Reference image dimensions differ from the template."
        )

    reference_foreground = load_foreground(
        MASK_DIR / reference_name,
        (height, width),
    )

    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Pushpins Template Alignment and Position Label Assignment")
    print(f"Reference image: {reference_name}")
    print(f"Input masks: {MASK_DIR}")
    print(f"Output masks: {LABEL_DIR}")
    print("Labels: 0 = background; 1-15 = fixed grid positions.")

    if existing_outputs and OVERWRITE:
        print(
            "Existing position masks will be replaced after "
            "successful processing of each image."
        )

    print()

    successful = 0
    failed_images = []

    for index, name in enumerate(IMAGE_NAMES, start=1):
        print(
            f"[{index}/{len(IMAGE_NAMES)}] Processing {name}",
            flush=True,
        )

        try:
            target_rgb = load_rgb(SCRIPT_DIR / name)

            if target_rgb.shape[:2] != (height, width):
                raise ValueError(
                    "All images must have the same dimensions "
                    "as the reference."
                )

            target_foreground = load_foreground(
                MASK_DIR / name,
                (height, width),
            )

            if name == reference_name:
                transform = np.eye(3, dtype=np.float64)
                print(
                    "  Reference image: no registration required."
                )
            else:
                transform, score = estimate_alignment(
                    reference_rgb,
                    reference_foreground,
                    target_rgb,
                    target_foreground,
                )
                print(
                    f"  ECC registration score: {score:.4f}"
                )

            regions = transform_regions(
                template,
                transform,
            )

            labels, component_count, class_counts = (
                assign_position_labels(
                    target_foreground,
                    regions,
                )
            )

            output_path = LABEL_DIR / name
            save_indexed_mask(labels, output_path)

            empty_regions = [
                class_id
                for class_id, number in class_counts.items()
                if number == 0
            ]
            multiple_regions = [
                class_id
                for class_id, number in class_counts.items()
                if number > 1
            ]

            present_classes = np.unique(
                labels[labels > 0]
            )

            print(
                f"  Connected components: {component_count}"
            )
            print(
                f"  Present position classes: {len(present_classes)}"
            )
            print("  Foreground boundaries preserved.")
            print(f"  Saved: {output_path}")

            if empty_regions:
                print(
                    f"  Notice: Empty regions: {empty_regions}"
                )

            if multiple_regions:
                print(
                    "  Notice: Regions with multiple components: "
                    f"{multiple_regions}"
                )

            successful += 1

        except (cv2.error, ValueError, RuntimeError, OSError) as error:
            failed_images.append(name)
            print(f"  FAILED: {error}")

            if (LABEL_DIR / name).exists():
                print(
                    "  An existing output file remains at this path. "
                    "Do not treat it as a result of this run."
                )

        print()

    print(
        f"Completed: {successful}/{len(IMAGE_NAMES)} images."
    )
    print(f"Output directory: {LABEL_DIR}")

    if failed_images:
        print(
            "Failed images: " + ", ".join(failed_images)
        )

    print(
        "Component counts are diagnostic only. "
        "The script does not force one pin per region "
        "or invent missing foreground."
    )


if __name__ == "__main__":
    main()