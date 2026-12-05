import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ==================== Configuration ====================

SCRIPT_DIR = Path(__file__).resolve().parent
REFERENCE_PATH = SCRIPT_DIR / "000.png"

JSON_PATH = SCRIPT_DIR / "pushpins_template.json"
REGIONS_PATH = SCRIPT_DIR / "template_regions.png"
PREVIEW_PATH = SCRIPT_DIR / "template_preview.png"

ROWS = 3
COLS = 5
POINT_ROWS = ROWS + 1
POINT_COLS = COLS + 1
POINT_COUNT = POINT_ROWS * POINT_COLS

MAX_DISPLAY_WIDTH = 1400
MAX_DISPLAY_HEIGHT = 800
WINDOW_NAME = "Define Pushpins Reference Template"

PALETTE = [
    0, 0, 0,        # 0: Background
    255, 0, 0,      # 1
    0, 255, 0,      # 2
    0, 0, 255,      # 3
    255, 255, 0,    # 4
    255, 0, 255,    # 5
    0, 255, 255,    # 6
    255, 128, 0,    # 7
    128, 0, 255,    # 8
    0, 128, 128,    # 9
    128, 128, 0,    # 10
    255, 153, 204,  # 11
    102, 255, 102,  # 12
    51, 153, 255,   # 13
    204, 102, 0,    # 14
    153, 51, 102,   # 15
]
PALETTE += [0] * (768 - len(PALETTE))


# ==================== Template Utilities ====================

def make_regions(points):
    """Construct 15 quadrilateral regions from a 4-by-6 grid."""
    grid = np.asarray(points, dtype=np.float32).reshape(
        POINT_ROWS, POINT_COLS, 2
    )

    regions = []
    for row in range(ROWS):
        for col in range(COLS):
            polygon = np.array([
                grid[row, col],
                grid[row, col + 1],
                grid[row + 1, col + 1],
                grid[row + 1, col],
            ], dtype=np.float32)

            regions.append({
                "class_id": row * COLS + col + 1,
                "row": row,
                "column": col,
                "polygon_xy": polygon.tolist(),
            })

    return grid, regions


def validate_grid(points):
    """Reject incomplete, reversed, or non-convex grid definitions."""
    if len(points) != POINT_COUNT:
        return False, f"Select all {POINT_COUNT} points before saving."

    grid, regions = make_regions(points)

    if not np.all(np.diff(grid[:, :, 0], axis=1) > 0):
        return False, "Each point row must be ordered from left to right."

    if not np.all(np.diff(grid[:, :, 1], axis=0) > 0):
        return False, "Point rows must be ordered from top to bottom."

    for region in regions:
        polygon = np.asarray(
            region["polygon_xy"], dtype=np.float32
        ).reshape(-1, 1, 2)

        if not cv2.isContourConvex(polygon):
            return False, (
                f"Region {region['class_id']} is not convex. "
                "Check the selected intersections."
            )

        if cv2.contourArea(polygon) < 25:
            return False, (
                f"Region {region['class_id']} is too small. "
                "Check the selected intersections."
            )

    return True, "Template is valid."


def draw_template(image_bgr, points):
    """Draw selected intersections and completed regions."""
    canvas = image_bgr.copy()

    for index, point in enumerate(points):
        x, y = np.rint(point).astype(int)

        cv2.circle(canvas, (x, y), 5, (0, 255, 255), -1)
        cv2.putText(
            canvas,
            str(index + 1),
            (x + 7, y - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        row, col = divmod(index, POINT_COLS)

        if col > 0:
            previous = tuple(
                np.rint(points[index - 1]).astype(int)
            )
            cv2.line(canvas, previous, (x, y), (0, 255, 255), 2)

        if row > 0:
            above = tuple(
                np.rint(points[index - POINT_COLS]).astype(int)
            )
            cv2.line(canvas, above, (x, y), (0, 255, 255), 2)

    if len(points) == POINT_COUNT:
        _, regions = make_regions(points)

        for region in regions:
            polygon = np.asarray(
                region["polygon_xy"], dtype=np.float32
            )
            center = np.rint(polygon.mean(axis=0)).astype(int)

            cv2.putText(
                canvas,
                str(region["class_id"]),
                (int(center[0]) - 12, int(center[1]) + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )

    return canvas


def save_template(image_bgr, points):
    """Save configuration, region labels, and an alignment preview."""
    height, width = image_bgr.shape[:2]
    grid, regions = make_regions(points)

    metadata = {
        "reference_image": REFERENCE_PATH.name,
        "image_width": width,
        "image_height": height,
        "rows": ROWS,
        "columns": COLS,
        "coordinate_system": (
            "Original-image pixels; origin at top-left; x right, y down"
        ),
        "class_order": "Row-major, left to right and top to bottom",
        "grid_points_xy": grid.tolist(),
        "regions": regions,
        "palette_rgb": [
            PALETTE[i * 3:(i + 1) * 3]
            for i in range(ROWS * COLS + 1)
        ],
    }

    with JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    region_labels = np.zeros((height, width), dtype=np.uint8)

    for region in regions:
        polygon = np.rint(
            region["polygon_xy"]
        ).astype(np.int32)

        cv2.fillPoly(
            region_labels,
            [polygon],
            int(region["class_id"]),
        )

    label_image = Image.frombytes(
        "P", (width, height), region_labels.tobytes()
    )
    label_image.putpalette(PALETTE)
    label_image.save(REGIONS_PATH)

    preview = draw_template(image_bgr, points)
    Image.fromarray(
        cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    ).save(PREVIEW_PATH)

    print("\nReference template saved.")
    print(f"Configuration: {JSON_PATH}")
    print(f"Region labels: {REGIONS_PATH}")
    print(f"Preview: {PREVIEW_PATH}")
    print(
        "The region-label image describes the container grid, "
        "not the pin segmentation."
    )


# ==================== Interactive Definition ====================

def main():
    if not REFERENCE_PATH.is_file():
        raise FileNotFoundError(
            f"Reference image not found: {REFERENCE_PATH}"
        )

    with Image.open(REFERENCE_PATH) as source:
        rgb = np.asarray(source.convert("RGB"))

    image_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = image_bgr.shape[:2]

    scale = min(
        MAX_DISPLAY_WIDTH / width,
        MAX_DISPLAY_HEIGHT / height,
        1.0,
    )
    display_width = max(1, round(width * scale))
    display_height = max(1, round(height * scale))

    scale_x = display_width / width
    scale_y = display_height / height

    points = []

    def print_next_point():
        if len(points) < POINT_COUNT:
            row, col = divmod(len(points), POINT_COLS)
            print(
                f"Next: grid row {row + 1}/{POINT_ROWS}, "
                f"intersection {col + 1}/{POINT_COLS}."
            )
        else:
            print(
                "All points selected. Review the grid, "
                "then press S to save."
            )

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) >= POINT_COUNT:
                return

            original_x = float(np.clip(x / scale_x, 0, width - 1))
            original_y = float(np.clip(y / scale_y, 0, height - 1))
            points.append([original_x, original_y])
            print_next_point()

        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
            print("Last point removed.")
            print_next_point()

    print("Pushpins Reference Template Definition")
    print(f"Reference: {REFERENCE_PATH}")
    print(f"Select {POINT_COUNT} intersections in 4 rows of 6.")
    print("Within each row, click from left to right.")
    print("Complete rows from top to bottom.")
    print("Use the centerlines of the container borders and dividers.")
    print("At rounded corners, use the implied centerline intersection.")
    print("\nControls:")
    print("  Left click: add an intersection")
    print("  Right click or U: undo the last intersection")
    print("  R: reset all intersections")
    print("  S: save the completed template")
    print("  Esc or Q: exit without saving")
    print("Saving replaces existing template files in this directory.\n")
    print_next_point()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    try:
        while True:
            canvas = draw_template(image_bgr, points)
            display = cv2.resize(
                canvas,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA,
            )
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(30) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                print("Exited without saving.")
                break

            if key in (ord("u"), ord("U")) and points:
                points.pop()
                print("Last point removed.")
                print_next_point()

            elif key in (ord("r"), ord("R")):
                points.clear()
                print("All intersections cleared.")
                print_next_point()

            elif key in (ord("s"), ord("S")):
                valid, message = validate_grid(points)
                if not valid:
                    print(f"Cannot save: {message}")
                    continue

                save_template(image_bgr, points)
                break

            if cv2.getWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_VISIBLE
            ) < 1:
                print("Window closed without saving.")
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()