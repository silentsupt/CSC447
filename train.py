from pathlib import Path
import yaml
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parent
DATASET_YAML = ROOT / "dataset.yaml"
MODEL_PATH = ROOT / "models" / "posture_classifier" / "best.pt"
def main():
    with DATASET_YAML.open("r", encoding="utf-8") as file:
        dataset = yaml.safe_load(file)
    dataset_path = Path(dataset["path"])
    model = YOLO(str(MODEL_PATH))
    model.train(
        data=str(dataset_path),
        epochs=100,
        imgsz=320,
        batch=8,
        device=0,
        workers=0,
        optimizer="AdamW",
        lr0=0.0001,
        nbs=8,
        warmup_bias_lr=0.0,
        amp=False,
        patience=30,
        scale=0.0,
        auto_augment=None,
        erasing=0.0,
        fliplr=0.5,
        hsv_s=0.5,
        hsv_v=0.4,
        project=str(ROOT / "runs" / "classify"),
        name="posture_classifier_simple",
        exist_ok=False,
    )
if __name__ == "__main__":
    main()