from ultralytics import YOLO
import cv2
import os
import time

TEMP_FOLDER = r"C:\Users\ayvsh\OneDrive\Desktop\vehicle-detection\temp_vehicles"

VALID_CLASSES  = ["car", "truck", "bus", "mini trucks" , "tractor", "tempo"]
CONF_THRESHOLD = 0.5   
COOLDOWN_SEC   = 3     

model = YOLO("yolo11n.pt")


def capture_and_detect_vehicles() -> list:
    """
    Opens webcam, AUTO-saves when a vehicle is detected above confidence threshold.
    Cooldown prevents saving duplicate frames of the same vehicle.
    Press Q to quit and move to plate detection.
    """
    os.makedirs(TEMP_FOLDER, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return []

    print("Auto-detecting vehicles... Press Q when done.\n")

    saved_paths   = []
    last_saved_at = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        results = model.predict(
            source=frame,
            conf=CONF_THRESHOLD,
            imgsz=640,
            verbose=False
        )

        detected   = False
        now        = time.time()
        draw_frame = frame.copy()

        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id   = int(box.cls[0])
                cls_name = model.names[cls_id]

                if cls_name not in VALID_CLASSES:
                    continue

                detected = True
                conf     = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(draw_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    draw_frame,
                    f"{cls_name} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        # AUTO-CAPTURE
        if detected and (now - last_saved_at) >= COOLDOWN_SEC:
            filename  = f"vehicle_{int(now)}.jpg"
            save_path = os.path.join(TEMP_FOLDER, filename)
            cv2.imwrite(save_path, frame)        # save clean frame (no drawings)
            saved_paths.append(save_path)
            last_saved_at = now
            print(f"[✓] Auto-captured: {filename}")

            # Flash green border to signal capture
            cv2.rectangle(draw_frame, (0, 0),
                          (draw_frame.shape[1], draw_frame.shape[0]),
                          (0, 255, 0), 8)

        # STATUS TEXT
        cooldown_left = max(0, COOLDOWN_SEC - (now - last_saved_at))

        if detected and cooldown_left > 0:
            status = f"DETECTED  |  next capture in {cooldown_left:.1f}s"
        elif detected:
            status = "DETECTED  |  capturing..."
        else:
            status = "Scanning for vehicles..."

        cv2.putText(draw_frame, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if detected else (0, 140, 255), 2)

        cv2.putText(draw_frame, "Press Q to finish and detect plates", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Vehicle Detector", draw_frame)

        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return saved_paths