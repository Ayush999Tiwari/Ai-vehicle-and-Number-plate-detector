import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_use_pir_api"] = "0"
os.environ["FLAGS_call_stack_level"] = "1"
from paddleocr import PaddleOCR
import cv2
import re
import numpy as np
class OCRReader:
    def __init__(self):
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            enable_mkldnn=False,
            show_log=False
        )
    def extract_text(self, image):
        try:
            if image is None or image.size == 0:
                return {
                    "plate_text": None,
                    "plate_data": None,
                    "message": "No image provided"
                }
            h, w = image.shape[:2]
            if h < 30 or w < 80:
                return {
                    "plate_text": None,
                    "plate_data": None,
                    "message": "Please provide a clearer image"
                }
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )
            blur_score = cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
            print("Blur Score:", blur_score)
            if blur_score < 80:
                return {
                    "plate_text": None,
                    "plate_data": None,
                    "message": "Image is blurry. Please provide a clearer image"
                }
            brightness = np.mean(gray)
            print("Brightness:", brightness)
            if brightness < 40:
                return {
                    "plate_text": None,
                    "plate_data": None,
                    "message": "Image is too dark. Please provide better lighting"
                }
            image = cv2.resize(
                image,
                None,
                fx=6,
                fy=6,
                interpolation=cv2.INTER_CUBIC
            )
            lab = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2LAB
            )
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(
                clipLimit=3.0,
                tileGridSize=(8, 8)
            )
            cl = clahe.apply(l)
            enhanced = cv2.merge((cl, a, b))
            image = cv2.cvtColor(
                enhanced,
                cv2.COLOR_LAB2BGR
            )
            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])
            image = cv2.filter2D(
                image,
                -1,
                kernel
            )
            results = self.ocr.ocr(image)
            print("OCR RESULT:", results)
            texts = []
            confidences = []
            if results and results[0]:
                for line in results[0]:
                    text = line[1][0]
                    conf = line[1][1]
                    print("Detected:", text, conf)
                    if conf > 0.35:
                        texts.append(text)
                        confidences.append(conf)
            if len(texts) == 0:
                return {
                    "plate_text": None,
                    "plate_data": None,
                    "message": "Number plate not readable. Please provide a clearer image"
                }
            avg_conf = sum(confidences) / len(confidences)
            print("Average OCR Confidence:", avg_conf)
            raw_text = " ".join(texts).strip()
            print("Raw Text:", raw_text)
            clean_text = re.sub(
                r'[^A-Z0-9]',
                '',
                raw_text.upper()
            )
            print("Clean Text:", clean_text)
            if len(clean_text) < 8:
                return {
                    "plate_text": clean_text,
                    "plate_data": None,
                    "message": "Incomplete plate detected. Please provide a clearer image"
                }
            plate_data = self.parse_indian_plate(
                clean_text
            )
            if (
                not plate_data["valid_format"]
                and avg_conf < 0.65
            ):
                return {
                    "plate_text": clean_text,
                    "plate_data": plate_data,
                    "message": "Plate unclear. Please provide a better image"
                }
            return {
                "plate_text": clean_text,
                "plate_data": plate_data,
                "message": "Success"
            }
        except Exception as e:
            print("OCR ERROR:", e)
            return {
                "plate_text": None,
                "plate_data": None,
                "message": "OCR processing failed"
            }
    def parse_indian_plate(self, text):
        pattern = r'^([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})$'
        match = re.match(pattern, text)
        if match:
            return {
                "state_code": match.group(1),
                "district_code": match.group(2),
                "series": match.group(3),
                "number": match.group(4),
                "valid_format": True
            }
        pattern2 = r'^([A-Z]{2})(\d{2})[A-Z0-9]{1,3}(\d{4})$'
        match2 = re.match(pattern2, text)
        if match2:
            return {
                "state_code": match2.group(1),
                "district_code": match2.group(2),
                "number": match2.group(3),
                "valid_format": False,
                "note": "Series misread by OCR"
            }
        return {
            "state_code": None,
            "district_code": None,
            "series": None,
            "number": None,
            "valid_format": False
        }
if __name__ == "__main__":
    reader = OCRReader()
    image_path = "test.jpg"
    image = cv2.imread(image_path)
    result = reader.extract_text(image)
    print("\nFINAL RESULT:")
    print(result)