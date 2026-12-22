import cv2
from ultralytics import YOLO
import time

print("Loading YOLO11n model...")
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Human and Animal detection started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame unavailable")
        break

    start = time.time()

    results = model.predict(
        frame,
        classes=[0, 16],
        conf=0.35,
        imgsz=640,
        verbose=False
    )

    result = results[0]
    counts = {"Human": 0, "Animal": 0}

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])

            if class_id == 0:
                label = "Human"
            elif class_id == 16:
                label = "Animal"
            else:
                continue

            counts[label] += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0]) * 100

            cv2.rectangle(
                frame, (x1, y1), (x2, y2), (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"{label}: {confidence:.1f}%",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    detected = [
        name for name, count in counts.items() if count > 0
    ]

    total = sum(counts.values())

    fps = 1 / max(time.time() - start, 0.001)

    # Information panel
    cv2.rectangle(frame, (10, 10), (290, 125), (30, 30, 30), -1)

    cv2.putText(
        frame, f"Objects detected: {total}",
        (20, 38), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2
    )

    if not detected:
        cv2.putText(
            frame, "No objects detected",
            (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 200, 255), 2
        )
    else:
        for i, name in enumerate(detected):
            cv2.putText(
                frame,
                f"{i + 1}. {name}: {counts[name]}",
                (20, 70 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

    cv2.putText(
        frame, f"FPS: {fps:.1f}",
        (frame.shape[1] - 120, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    cv2.imshow("Human vs Animal Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Detection stopped.")
