from pathlib import Path
from io import BytesIO

import pyarrow.parquet as pq
from PIL import Image


# Update these paths
PARQUET_PATH = Path(
    r"E:\testing_camera_image_10504764403039842352_460_000_480_000.parquet"
)

OUTPUT_DIR = Path(r"D:\SOTIF\data\processed\waymo_preview")

# Waymo camera identifiers: FRONT = 1
FRONT_CAMERA_ID = 1
MAX_IMAGES = 5
BATCH_SIZE = 10

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not PARQUET_PATH.is_file():
    raise FileNotFoundError(f"Parquet file not found: {PARQUET_PATH}")

parquet_file = pq.ParquetFile(PARQUET_PATH)

image_col = "[CameraImageComponent].image"
camera_col = "key.camera_name"
timestamp_col = "key.frame_timestamp_micros"

required_columns = {
    image_col,
    camera_col,
    timestamp_col,
}

available_columns = set(parquet_file.schema_arrow.names)
missing = required_columns - available_columns

if missing:
    raise ValueError(
        f"Missing columns: {missing}\n"
        f"Available columns: {sorted(available_columns)}"
    )

saved_images = []

# Read small batches instead of loading the entire file into memory.
for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=[image_col, camera_col, timestamp_col],
):
    images = batch.column(image_col).to_pylist()
    cameras = batch.column(camera_col).to_pylist()
    timestamps = batch.column(timestamp_col).to_pylist()

    for image_bytes, camera_id, timestamp in zip(
        images, cameras, timestamps
    ):
        if camera_id != FRONT_CAMERA_ID or not image_bytes:
            continue

        output_path = OUTPUT_DIR / f"front_{timestamp}.jpg"

        # Validate the JPEG and save it.
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()
            image.convert("RGB").save(output_path, format="JPEG")
            print(
                f"Saved: {output_path.name} | "
                f"Resolution: {image.width} x {image.height}"
            )

        saved_images.append(output_path)

        if len(saved_images) >= MAX_IMAGES:
            break

    if len(saved_images) >= MAX_IMAGES:
        break

if not saved_images:
    raise RuntimeError("No front-camera images found in this Parquet file.")

print(f"\nExtracted {len(saved_images)} images to: {OUTPUT_DIR}")

# Open the first image in your default image viewer.
Image.open(saved_images[0]).show()