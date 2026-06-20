import os, sys, re, time, argparse
from pathlib import Path
from difflib import SequenceMatcher
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "detector"))
from ocr_reader import OCRReader

UPLOADS_DIR = Path(__file__).resolve().parent / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

def normalize(text):
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())
def char_acc(pred, gt):
    return SequenceMatcher(None, pred, gt).ratio() if gt else 0.0
def levenshtein(s1, s2):
    if len(s1) < len(s2): s1, s2 = s2, s1
    prev = list(range(len(s2) + 1))
    for c1 in s1:
        curr = [prev[0] + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(c1!=c2)))
        prev = curr
    return prev[-1]


def test_image(reader, img, gt):
    result = reader.extract_text(img)
    pred = normalize(result.get("plate_text") or "")
    plate_data = result.get("plate_data") or {}
    exact = pred == gt
    print(f" Detected : {pred or '(none)'}")
    if gt:
        print(f" Expected : {gt}")
        print(f" Match : {'YES' if exact else 'NO'}  "
              f"char_acc={char_acc(pred,gt):.0%}  edit_dist={levenshtein(pred,gt)}")
    print(f"  ── Plate Data ──")
    print(f" State code : {plate_data.get('state_code')  or 'N/A'}")
    print(f" District : {plate_data.get('district_code') or 'N/A'}")
    print(f" Series : {plate_data.get('series') or 'N/A'}")
    print(f" Number : {plate_data.get('number') or 'N/A'}")
    print(f"  Valid format : {'YES' if plate_data.get('valid_format') else 'NO'}")
    if plate_data.get('note'):
        print(f"  Note : {plate_data['note']}")
    return pred, exact

def run_webcam(reader):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Cannot open webcam.")
    print("Webcam ready — S: snap & test   Q: quit\n")
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret: continue

        disp = frame.copy()
        h, w = disp.shape[:2]
        bx, by = int(w*.22), int(h*.35)
        cv2.rectangle(disp, (bx, by), (w-bx, h-by), (0,200,255), 2)
        cv2.putText(disp, "S=Snap  Q=Quit", (10, h-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,230,120), 2)
        cv2.imshow("OCR Tester", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('s'):
            count += 1
            ts   = time.strftime("%Y%m%d_%H%M%S")
            path = UPLOADS_DIR / f"snap_{ts}_{count:03d}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"\n[Snap {count}] Saved: {path.name}")

            gt_raw = input("  Enter correct plate (or Enter to skip): ").strip()
            gt = normalize(gt_raw)
            pred, exact = test_image(reader, frame.copy(), gt)

            if gt:
                new_path = UPLOADS_DIR / f"{gt}.jpg"
                try: path.rename(new_path)
                except OSError: pass

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. {count} snap(s) saved to uploads/")

def run_folder(reader):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    cases = [(p, normalize(p.stem))
             for p in sorted(UPLOADS_DIR.iterdir())
             if p.suffix.lower() in exts and normalize(p.stem)]

    if not cases:
        sys.exit(f"No images found in {UPLOADS_DIR}")

    total = len(cases); hits = 0
    print(f"\nTesting {total} image(s) in uploads/\n{'─'*50}")

    for p, gt in cases:
        img = cv2.imread(str(p))
        if img is None:
            print(f"  unreadable: {p.name}"); continue
        print(f"\n{p.name}")
        _, exact = test_image(reader, img, gt)
        hits += exact

    print(f"\n{'─'*50}")
    print(f"Exact accuracy: {hits}/{total} = {hits/total:.0%}\n")


def run_single(reader, path, gt):
    img = cv2.imread(path)
    if img is None: sys.exit(f"Cannot read: {path}")
    print(f"\n{path}")
    test_image(reader, img, normalize(gt))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["webcam","folder","single"], default="webcam")
    p.add_argument("--path", default=None)
    p.add_argument("--gt",   default=None)
    args = p.parse_args()

    reader = OCRReader()

    if args.mode == "webcam":
        run_webcam(reader)
    elif args.mode == "folder":
        run_folder(reader)
    else:
        if not args.path or not args.gt:
            sys.exit("--mode single requires --path and --gt")
        run_single(reader, args.path, args.gt)