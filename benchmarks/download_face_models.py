"""Download permissive-licensed OpenCV Zoo face detection (YuNet) & recognition (SFace) models."""

from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS: dict[str, tuple[str, str]] = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "MIT",
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "Apache-2.0",
    ),
}


def download_all(out_dir: Path = Path("models")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, (url, license_name) in MODELS.items():
        target = out_dir / filename
        if target.is_file() and target.stat().st_size > 10_000:
            print(f"Already exists: {target} ({target.stat().st_size / 1024:.1f} KB)")
            continue
        print(f"Downloading {filename} ({license_name})...")
        urllib.request.urlretrieve(url, target)
        print(f"Saved {target} ({target.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    download_all()
