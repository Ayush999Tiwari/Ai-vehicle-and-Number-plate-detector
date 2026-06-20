import cv2
import os
from inference_sdk import InferenceHTTPClient

API_KEY = os.environ.get("ROBOFLOW_API_KEY", "RazEudP98zEJ6fjVTV9M")
WORKSPACE = "ayush-tiwari-mh18r"
WORKFLOW_ID = "general-segmentation-api"
UPLOAD_FOLDER = r"C:\Users\ayvsh\OneDrive\Desktop\vehicle-detection\uploads"

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY,
)

def detect_and_crop_plate(vehicle_image_path: str) -> list[str]:
    """
    Takes a saved vehicle image path.
    Detects license plates, crops each one, saves to uploads folder.
    Returns list of saved cropped plate image paths.
    """
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    result = client.run_workflow(
        workspace_name=WORKSPACE,
        workflow_id=WORKFLOW_ID,
        images={"image": vehicle_image_path},
        parameters={"classes": "license plate"},
        use_cache=True,
    )

    img = cv2.imread(vehicle_image_path)
    if img is None:
        print(f"[✗] Could not read image: {vehicle_image_path}")
        return []

    saved_crops = []
    predictions = []
    for item in result:
        preds = (
            item.get("predictions", {}).get("predictions", [])
            if isinstance(item.get("predictions"), dict)
            else item.get("predictions", [])
        )
        predictions.extend(preds)

    if not predictions:
        print("[!] No license plate detected in this vehicle image.")
        return []

    base_name = os.path.splitext(os.path.basename(vehicle_image_path))[0]

    for i, pred in enumerate(predictions):
        if pred.get("confidence", 0) < 0.40:
            continue
        if pred.get("class", "") != "license plate":
            continue
        cx, cy = int(pred["x"]), int(pred["y"])
        w,  h  = int(pred["width"]), int(pred["height"])
        x1 = max(cx - w // 2, 0)
        y1 = max(cy - h // 2, 0)
        x2 = min(cx + w // 2, img.shape[1])
        y2 = min(cy + h // 2, img.shape[0])
        plate_crop = img[y1:y2, x1:x2]

        if plate_crop.size == 0:
            continue
        save_name = f"{base_name}_plate_{i}.jpg"
        save_path = os.path.join(UPLOAD_FOLDER, save_name)
        cv2.imwrite(save_path, plate_crop)
        saved_crops.append(save_path)
        print(f"[✓] Plate saved → {save_path}  (conf={pred['confidence']:.0%})")

    return saved_crops