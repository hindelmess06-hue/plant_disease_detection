"""Train baseline YOLOv8n or YOLOv8n+CBAM on the same data/seed.
  python training/train.py --model baseline --data data/data.yaml --epochs 50
  python training/train.py --model cbam     --data data/data.yaml --epochs 50
Use a single GPU (device 0): the custom CBAM module is not registered in DDP subprocesses."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from ultralytics import YOLO
from models.cbam import register_cbam


def transfer_pretrained(cbam_model, weights="yolov8n.pt", shift_from=10):
    """Copy pretrained baseline weights into the CBAM model.
    The CBAM layer shifts layer indices >= 10 by one, so keys are remapped.
    Detect-head class layers (different nc) are skipped automatically by the shape check."""
    base = YOLO(weights).model.state_dict()
    new = cbam_model.model.state_dict()
    moved = 0
    for k, v in base.items():
        parts = k.split(".")
        i = int(parts[1])
        if i >= shift_from:
            parts[1] = str(i + 1)
        nk = ".".join(parts)
        if nk in new and new[nk].shape == v.shape:
            new[nk] = v
            moved += 1
    cbam_model.model.load_state_dict(new)
    print(f"Transferred {moved}/{len(new)} tensors from {weights}")
    return cbam_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "cbam"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default=str(ROOT / "experiments" / "runs"))
    ap.add_argument("--weights", default="yolov8n.pt")
    a = ap.parse_args()

    if a.model == "cbam":
        register_cbam()
        model = YOLO(str(ROOT / "models" / "yolov8n_cbam.yaml"))
        model = transfer_pretrained(model, a.weights)
        name = "yolov8n_cbam"
    else:
        model = YOLO(a.weights)
        name = "yolov8n_baseline"

    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed,
                project=a.project, name=name, exist_ok=True, patience=15, workers=2,
                device=0 if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
