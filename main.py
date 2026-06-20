import sys
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "detector"))

from vehicle_detector import capture_and_detect_vehicles
from Number_plate_detector import detect_and_crop_plate
from ocr_reader import OCRReader
import cv2

TEMP_FOLDER = os.path.join(os.path.dirname(__file__), "temp_vehicles")


def get_vehicle_images() -> list:
    print("\nSelect input mode:")
    print("  1 → Webcam")
    print("  2 → Upload image files")
    choice = input("\nEnter 1 or 2: ").strip()

    if choice == "1":
        return capture_and_detect_vehicles()

    elif choice == "2":
        print("\nEnter full image path(s), one per line.")
        print("Press Enter twice when done.\n")
        paths = []
        while True:
            line = input("  Path: ").strip().strip('"')
            if not line:
                break
            if os.path.isfile(line):
                paths.append(line)
                print(f"  [✓] Added: {os.path.basename(line)}")
            else:
                print(f"  [✗] File not found: {line}")
        return paths

    else:
        print("[!] Invalid choice.")
        return []


def print_ocr_result(result):
    plate_text = result.get("plate_text")
    plate_data = result.get("plate_data") or {}
    if plate_text:
        print(f" Plate Text   : {plate_text}")
        print(f" State Code   : {plate_data.get('state_code')   or 'N/A'}")
        print(f" District     : {plate_data.get('district_code') or 'N/A'}")
        print(f" Series : {plate_data.get('series')       or 'N/A'}")
        print(f" Number : {plate_data.get('number')       or 'N/A'}")
        print(f" Valid Format : {'YES' if plate_data.get('valid_format') else 'NO'}")
        if plate_data.get("note"):
            print(f"   Note         : {plate_data['note']}")
    else:
        print("   [!] No text extracted from plate.")

def main():
   
    print("  Indian Vehicle + Plate Detection Pipeline")
   

    vehicle_images = get_vehicle_images()

    if not vehicle_images:
        print("\n[!] No images provided. Exiting.")
        return

    print(f"\n[✓] {len(vehicle_images)} image(s) to process.")
    print("\n[2] Detecting license plates...\n")

    ocr = OCRReader()
    total_plates = 0

    for vehicle_path in vehicle_images:
        print(f" Processing → {os.path.basename(vehicle_path)}")
        plate_paths   = detect_and_crop_plate(vehicle_path)
        total_plates += len(plate_paths)

        for plate_path in plate_paths:
            print(f"  [OCR] Reading → {os.path.basename(plate_path)}")
            img = cv2.imread(plate_path)
            if img is None:
                print("   [!] Could not read plate image.")
                continue
            print_ocr_result(ocr.extract_text(img))

        # only delete temp files created by webcam mode
        if TEMP_FOLDER in os.path.abspath(vehicle_path):
            try: os.remove(vehicle_path)
            except OSError: pass

        if not plate_paths:
            print("  [!] No plate found in this image.\n")

    print(f"\n Pipeline complete. {total_plates} plate(s) processed.")

if __name__ == "__main__":
    main()