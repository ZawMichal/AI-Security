"""Export Ultralytics YOLO26 models to ONNX in an isolated export environment."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import onnxruntime as ort
from ultralytics import YOLO


def export_models(models: list[str], imgsz: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in models:
        weights_name = name if name.endswith(".pt") else f"{name}.pt"
        stem = Path(weights_name).stem
        print(f"=== Exporting {weights_name} (imgsz={imgsz}) ===")
        model = YOLO(weights_name)
        exported_path = Path(
            model.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True)
        )
        target_path = out_dir / f"{stem}.onnx"
        if exported_path.resolve() != target_path.resolve():
            shutil.move(str(exported_path), str(target_path))

        # Clean up downloaded .pt weight in workspace root if created there
        local_pt = Path(weights_name)
        if local_pt.exists() and local_pt.parent == Path("."):
            local_pt.unlink()

        sess = ort.InferenceSession(str(target_path), providers=["CPUExecutionProvider"])
        inputs = [(inp.name, inp.shape, inp.type) for inp in sess.get_inputs()]
        outputs = [(out.name, out.shape, out.type) for out in sess.get_outputs()]
        meta_keys = sorted(sess.get_modelmeta().custom_metadata_map.keys())
        print(f"Saved: {target_path} ({target_path.stat().st_size / (1024 * 1024):.2f} MB)")
        print(f"  Inputs:  {inputs}")
        print(f"  Outputs: {outputs}")
        print(f"  Metadata keys: {meta_keys}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Ultralytics YOLO models to ONNX")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolo26n", "yolo26s", "yolo26m"],
        help="Model names or .pt files to export",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    export_models(args.models, args.imgsz, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
