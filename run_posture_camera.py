
import math
from pathlib import Path
import cv2
from posture_image_preprocessing import prepare_person_square
from posture_label_renderer import draw_posture_label
ROOT = Path(__file__).resolve().parent
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.50
DEVICE = 0
CLASSIFIER_NAMES = {
    0: "0_side_sitting",
    1: "1_cross_legged",
    2: "2_thepphabut_sitting",
    3: "3_knees_up",
    4: "4_legs_extended",}
THAI_CLASS_NAMES = ("พับเพียบ", "ขัดสมาธิ", "เทพบุตร/เทพธิดา", "ชันเข่า", "เหยียดขา")
WINDOW_NAME = "Posture detection"
def main():
    if (isinstance(CONFIDENCE_THRESHOLD, bool)
            or not isinstance(CONFIDENCE_THRESHOLD, (int, float))
            or not math.isfinite(CONFIDENCE_THRESHOLD)
            or not 0 < CONFIDENCE_THRESHOLD <= 1):
        raise ValueError("CONFIDENCE_THRESHOLD must be finite and greater than 0, at most 1.")
    person_weights = ROOT / "yolo26n.pt"
    classifier_weights = ROOT / "models" / "posture_classifier" / "best.pt"
    for weights_path, model_role in (
        (person_weights, "person detector"),
        (classifier_weights, "posture classifier"),):
        if not weights_path.is_file():
            raise FileNotFoundError(f"{model_role.title()} weights not found: {weights_path}")
    from ultralytics import YOLO
    person_model = YOLO(str(person_weights))
    classifier_model = YOLO(str(classifier_weights))
    if person_model.task != "detect" or person_model.names[0] != "person":
        raise ValueError("The person detector must use detect and have class 0 named 'person'.")
    if classifier_model.task != "classify" or classifier_model.names != CLASSIFIER_NAMES:
        raise ValueError("The classifier must use classify and match the five numbered posture classes.")
    camera = None
    try:
        camera = cv2.VideoCapture(CAMERA_INDEX)
        if not camera.isOpened():
            raise RuntimeError(f"Camera {CAMERA_INDEX} did not open.")
        while True:
            received_frame, frame = camera.read()
            if not received_frame:
                raise RuntimeError("Camera stopped returning frames.")
            display_frame = frame.copy()
            person_result = person_model.predict(source=frame, conf=0.5, classes=[0], device=DEVICE, verbose=False)[0]
            frame_height, frame_width = frame.shape[:2]
            for coordinates in person_result.boxes.xyxy.tolist():
                try:
                    person_crop = prepare_person_square(frame, coordinates, padding_ratio=0.08)
                except ValueError:
                    continue
                posture_result = classifier_model.predict(source=person_crop, imgsz=320, device=DEVICE, verbose=False)[0]
                class_id = posture_result.probs.top1
                confidence = float(posture_result.probs.top1conf)
                if type(class_id) is not int or not 0 <= class_id < len(THAI_CLASS_NAMES):
                    continue
                if (not math.isfinite(confidence) or not 0 <= confidence <= 1
                        or confidence < CONFIDENCE_THRESHOLD):
                    continue
                x1 = max(0, min(frame_width - 1, round(coordinates[0])))
                y1 = max(0, min(frame_height - 1, round(coordinates[1])))
                x2 = max(0, min(frame_width - 1, round(coordinates[2])))
                y2 = max(0, min(frame_height - 1, round(coordinates[3])))
                if x2 <= x1 or y2 <= y1:
                    continue
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{THAI_CLASS_NAMES[class_id]} {confidence:.2f}"
                display_frame = draw_posture_label(display_frame, label, (x1, max(0, y1 - 40)))
            cv2.imshow(WINDOW_NAME, display_frame)
            key = cv2.waitKey(1) & 0xFF
            try:
                window_is_open = cv2.getWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_VISIBLE
                ) >= 1
            except cv2.error:
                window_is_open = False
            if key in (ord("q"), ord("Q"), 27) or not window_is_open:
                break
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
if __name__ == "__main__":
    main()
