import os
import sys
import csv
import time
import re
import traceback
from pathlib import Path
from datetime import timedelta
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import requests
import cv2
import numpy as np

from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TextColumn,
    MofNCompleteColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)


# -----------------------------
# Config
# -----------------------------

MAIN_DIR = Path("main")
CSV_FILE = Path("captcha_results.csv")

START_INDEX = 1
END_INDEX = 6597

REPORT_EVERY_SECONDS = 3600

MAX_WORKERS = os.cpu_count() or 4
ALWAYS_SEGMENTATION = True
RETRY_ON_FAIL = True
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "8878809083:AAFlvI7wonAy1TdwRqhh6-y_DLKWozZn3z8")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "4487603692")

# -----------------------------
# Telegram helpers
# -----------------------------
_telegram_warned = False

def tg_send(text: str) -> bool:
    global _telegram_warned

    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN == "NEW_TOKEN_HERE":
        if not _telegram_warned:
            print("Warning: TELEGRAM_BOT_TOKEN is not set. Telegram messages disabled.")
            _telegram_warned = True
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
    }

    try:
        r = requests.post(url, json=payload, timeout=20)
        return r.ok
    except Exception:
        return False


def tg_send_document(file_path: Path, caption: str = "") -> bool:

    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN == "NEW_TOKEN_HERE":
        return False

    if not file_path.exists():
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendDocument"
    data = {
        "chat_id": TELEGRAM_CHAT_ID,
        "caption": caption,
    }

    try:
        with open(file_path, "rb") as f:
            files = {
                "document": (file_path.name, f, "text/csv"),
            }
            r = requests.post(url, data=data, files=files, timeout=60)
        return r.ok
    except Exception:
        return False


def format_seconds(seconds: float) -> str:
    if seconds is None or seconds < 0:
        return "نامشخص"
    return str(timedelta(seconds=int(seconds)))


# -----------------------------
# ddddocr worker for multiprocessing
# -----------------------------

_worker_ocr = None


def _init_worker():
    global _worker_ocr
    import ddddocr
    _worker_ocr = ddddocr.DdddOcr(show_ad=False)


def _ocr_task(task):
    name, image_bytes = task
    global _worker_ocr

    try:
        raw = _worker_ocr.classification(image_bytes)
    except Exception:
        raw = ""

    return name, raw


# -----------------------------
# OCR helper functions
# -----------------------------

def only_digits(text: str) -> str:
    return "".join(re.findall(r"[0-9]", text))


def encode_png(img: np.ndarray):
    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        return None
    return buffer.tobytes()


def _sharpen(img: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    sharpened = cv2.addWeighted(img, 1.6, blurred, -0.6, 0)
    return sharpened


def _clahe(img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def vote_weight(raw: str, code: str, method_name: str) -> int:
    if len(code) != 5:
        return 0

    weight = 1

    if not re.search(r"[A-Za-z]", raw):
        weight += 2

    cleaned = "".join(raw.split())
    if cleaned == code:
        weight += 2

    if method_name == "original":
        weight += 2

    if method_name.startswith(("otsu", "adaptive", "clahe", "median")):
        weight += 1

    return weight


# -----------------------------
# Whole-image preprocessing tasks
# -----------------------------

def make_whole_image_tasks(image_path: str):
    original_bytes = Path(image_path).read_bytes()

    img = cv2.imdecode(np.frombuffer(original_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot read image file.")

    tasks = [("original", original_bytes)]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    big2 = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    big3 = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    median2 = cv2.medianBlur(big2, 3)
    median3 = cv2.medianBlur(big3, 3)

    gaussian2 = cv2.GaussianBlur(median2, (3, 3), 0)
    bilateral2 = cv2.bilateralFilter(big2, 5, 50, 50)

    clahe2 = _clahe(big2)
    sharpened2 = _sharpen(big2)

    _, otsu2 = cv2.threshold(median2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_inv2 = cv2.threshold(median2, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    adaptive2 = cv2.adaptiveThreshold(
        median2,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )

    adaptive_inv2 = cv2.adaptiveThreshold(
        median2,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    kernel = np.ones((2, 2), np.uint8)

    close2 = cv2.morphologyEx(otsu2, cv2.MORPH_CLOSE, kernel)
    open_inv2 = cv2.morphologyEx(otsu_inv2, cv2.MORPH_OPEN, kernel)

    inv_big2 = cv2.bitwise_not(big2)
    inv_gray = cv2.bitwise_not(gray)

    variants = [
        ("gray", gray),
        ("big2", big2),
        ("big3", big3),
        ("median2", median2),
        ("median3", median3),
        ("gaussian2", gaussian2),
        ("bilateral2", bilateral2),
        ("clahe2", clahe2),
        ("sharpened2", sharpened2),
        ("otsu2", otsu2),
        ("otsu_inv2", otsu_inv2),
        ("adaptive2", adaptive2),
        ("adaptive_inv2", adaptive_inv2),
        ("close2", close2),
        ("open_inv2", open_inv2),
        ("inv_big2", inv_big2),
        ("inv_gray", inv_gray),
    ]

    for name, variant in variants:
        png_bytes = encode_png(variant)
        if png_bytes is not None:
            tasks.append((name, png_bytes))

    return tasks, img


# -----------------------------
# Segmentation fallback
# -----------------------------

def find_boxes(binary: np.ndarray):
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    h, w = binary.shape[:2]
    boxes = []

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)

        if bw <= 0 or bh <= 0:
            continue

        area = bw * bh

        if area < (h * w) * 0.0005:
            continue

        if bh < h * 0.12:
            continue

        if bw > w * 0.35:
            continue

        ratio = bw / bh

        if 0.12 < ratio < 1.8:
            boxes.append((x, y, bw, bh))

    return boxes


def make_segmentation_tasks(img: np.ndarray):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    big2 = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    median2 = cv2.medianBlur(big2, 3)

    _, binary = cv2.threshold(
        median2,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    _, binary_inv = cv2.threshold(
        median2,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    adaptive_inv = cv2.adaptiveThreshold(
        median2,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    binaries = [
        ("seg_bin", binary),
        ("seg_bin_inv", binary_inv),
        ("seg_adapt_inv", adaptive_inv),
    ]

    tasks = []
    metas = []

    for bin_name, bin_img in binaries:
        boxes = find_boxes(bin_img)

        if len(boxes) < 5:
            continue

        if len(boxes) > 5:
            boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:5]

        boxes.sort(key=lambda b: b[0])

        h, w = bin_img.shape[:2]

        for idx, (x, y, bw, bh) in enumerate(boxes):
            pad = int(max(bw, bh) * 0.30)

            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)

            crop = bin_img[y1:y2, x1:x2]

            inv_crop = 255 - crop
            inv_crop = cv2.resize(inv_crop, (48, 80), interpolation=cv2.INTER_CUBIC)
            inv_crop = cv2.copyMakeBorder(
                inv_crop,
                12,
                12,
                12,
                12,
                cv2.BORDER_CONSTANT,
                value=255,
            )

            inv_bytes = encode_png(inv_crop)
            if inv_bytes is not None:
                tasks.append((f"{bin_name}_digit{idx}_inv", inv_bytes))
                metas.append((bin_name, idx, "inv"))

            norm_crop = cv2.resize(crop, (48, 80), interpolation=cv2.INTER_CUBIC)
            norm_crop = cv2.copyMakeBorder(
                norm_crop,
                12,
                12,
                12,
                12,
                cv2.BORDER_CONSTANT,
                value=0,
            )

            norm_bytes = encode_png(norm_crop)
            if norm_bytes is not None:
                tasks.append((f"{bin_name}_digit{idx}_norm", norm_bytes))
                metas.append((bin_name, idx, "norm"))

    return tasks, metas


def add_segmentation_votes(img: np.ndarray, executor, votes: Counter):
    tasks, metas = make_segmentation_tasks(img)

    if not tasks:
        return

    results = list(executor.map(_ocr_task, tasks, chunksize=1))

    digit_votes = [Counter() for _ in range(5)]

    for meta, result in zip(metas, results):
        bin_name, digit_index, crop_type = meta
        name, raw = result

        digits = only_digits(raw)

        if not digits:
            continue

        digit = digits[0]

        weight = 1

        if not re.search(r"[A-Za-z]", raw):
            weight += 1

        if len(digits) == 1:
            weight += 1

        if crop_type == "inv":
            weight += 1

        digit_votes[digit_index][digit] += weight

    if all(counter for counter in digit_votes):
        seg_code = "".join(counter.most_common(1)[0][0] for counter in digit_votes)

        seg_weight = sum(
            counter.most_common(1)[0][1] for counter in digit_votes
        )

        votes[seg_code] += max(3, min(12, seg_weight))


# -----------------------------
# High accuracy solver
# -----------------------------

class HighAccuracyCaptchaSolver:
    def __init__(self, max_workers=None, warm_up=True):
        if max_workers is None:
            max_workers = os.cpu_count() or 4

        self.max_workers = max_workers
        self.executor = ProcessPoolExecutor(
            max_workers=self.max_workers,
            initializer=_init_worker,
        )

        if warm_up:
            self._warm_up()

    def _warm_up(self):
        dummy_img = np.full((32, 128), 255, dtype=np.uint8)
        dummy_bytes = encode_png(dummy_img)

        if dummy_bytes is None:
            return

        tasks = [("warm_up", dummy_bytes)] * self.max_workers

        try:
            list(self.executor.map(_ocr_task, tasks, chunksize=1))
        except Exception:
            pass

    def solve(self, image_path: str) -> dict:
        start = time.perf_counter()

        def elapsed():
            return time.perf_counter() - start

        tasks, img = make_whole_image_tasks(image_path)

        results = list(self.executor.map(_ocr_task, tasks, chunksize=1))

        votes = Counter()
        all_candidates = []

        for name, raw in results:
            code = only_digits(raw)

            if not code:
                continue

            all_candidates.append((name, code, raw))

            if len(code) == 5:
                weight = vote_weight(raw, code, name)
                votes[code] += weight

        if ALWAYS_SEGMENTATION:
            add_segmentation_votes(img, self.executor, votes)
        else:
            if votes:
                ranked = votes.most_common(2)
                best_code, best_weight = ranked[0]
                second_weight = ranked[1][1] if len(ranked) > 1 else 0

                if best_weight >= 12 and best_weight - second_weight >= 6:
                    return {
                        "code": best_code,
                        "seconds": elapsed(),
                        "method": "ensemble-strong",
                        "votes": dict(votes),
                        "ok": True,
                    }

            add_segmentation_votes(img, self.executor, votes)

        if votes:
            best_code, best_weight = votes.most_common(1)[0]

            return {
                "code": best_code,
                "seconds": elapsed(),
                "method": "ensemble+segmentation",
                "votes": dict(votes),
                "ok": True,
            }

        if all_candidates:
            best_name, best_code, _ = max(
                all_candidates,
                key=lambda x: len(x[1]),
            )

            return {
                "code": best_code if len(best_code) == 5 else None,
                "raw": best_code,
                "seconds": elapsed(),
                "method": f"best-effort/{best_name}",
                "ok": False,
            }

        return {
            "code": None,
            "seconds": elapsed(),
            "method": "failed",
            "ok": False,
        }

    def close(self):
        self.executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# -----------------------------
# CSV helpers
# -----------------------------

def ensure_csv(csv_path: Path):
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "captcha_resault"])


def load_csv_state(csv_path: Path):
    done = set()
    success = 0
    failed = 0

    if not csv_path.exists():
        return done, success, failed

    try:
        with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            try:
                next(reader)  # header
            except StopIteration:
                return done, success, failed

            for row in reader:
                if not row:
                    continue

                filename = row[0].strip()
                result = row[1].strip() if len(row) > 1 else ""

                if filename:
                    done.add(filename)

                if re.fullmatch(r"[0-9]{5}", result):
                    success += 1
                else:
                    failed += 1
    except Exception:
        pass

    return done, success, failed


def append_result(csv_path: Path, filename: str, result: str):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([filename, result])


# -----------------------------
# Main batch processing
# -----------------------------

def main():
    if not MAIN_DIR.exists():
        print(f"Error: folder '{MAIN_DIR}' not found.")
        return

    ensure_csv(CSV_FILE)

    done, success_total, error_total = load_csv_state(CSV_FILE)

    all_files = [f"{i}.png" for i in range(START_INDEX, END_INDEX + 1)]
    remaining_files = [f for f in all_files if f not in done]

    total_all = len(all_files)
    processed_total = len(done)
    remaining_initial = len(remaining_files)

    startup_msg = (

        f"total-> {total_all}\n"
        f"total -> proccessed {processed_total}\n"
        f"totla left -> {remaining_initial}\n"
        f"threads -> {MAX_WORKERS}\n"
    )

    tg_send(startup_msg)
    print(startup_msg)

    if remaining_initial == 0:
        tg_send_document(CSV_FILE, "resault file")
        return

    start_time = time.time()
    last_report = start_time

    session_processed = 0
    session_success = 0
    session_errors = 0

    error_samples = []

    with HighAccuracyCaptchaSolver(max_workers=MAX_WORKERS) as solver:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        ) as progress:
            task = progress.add_task("Captcha OCR", total=remaining_initial)

            for filename in remaining_files:
                file_path = MAIN_DIR / filename
                result_text = ""
                error_message = None

                attempts = 2 if RETRY_ON_FAIL else 1

                for attempt in range(attempts):
                    try:
                        if not file_path.exists():
                            raise FileNotFoundError("File not found")

                        result = solver.solve(str(file_path))

                        code = result.get("code")
                        code = str(code) if code is not None else ""

                        if result.get("ok") and re.fullmatch(r"[0-9]{5}", code):
                            result_text = code
                            break
                        else:
                            error_message = "No 5-digit result"

                    except Exception as e:
                        error_message = f"{type(e).__name__}: {e}"
                        result_text = ""

                    if attempt < attempts - 1:
                        time.sleep(0.03)

                if result_text:
                    success_total += 1
                    session_success += 1
                else:
                    error_total += 1
                    session_errors += 1

                    if error_message is None:
                        error_message = "No 5-digit result"

                    error_samples.append(f"{filename}: {error_message}")
                    if len(error_samples) > 5:
                        error_samples.pop(0)

                append_result(CSV_FILE, filename, result_text)

                processed_total += 1
                session_processed += 1

                progress.update(task, advance=1)

                now = time.time()

                if now - last_report >= REPORT_EVERY_SECONDS:
                    elapsed_session = now - start_time
                    rate = (
                        session_processed / elapsed_session
                        if elapsed_session > 0 and session_processed > 0
                        else 0
                    )

                    remaining_count = total_all - processed_total
                    eta_seconds = remaining_count / rate if rate > 0 else None

                    report_msg = (
                        f"total -> {total_all}\n"
                        f"total processed -> {processed_total}\n"
                        f"total successes -> {success_total}\n"
                        f"erorrs -> {error_total}\n"
                        f"total left -> {remaining_count}\n"
                        f"speed {rate:.3f} file/s\n"
                        f"time {format_seconds(elapsed_session)}\n"
                        
                    )

                    if error_samples:
                        report_msg += "\nlast errors:\n" + "\n".join(error_samples[-3:])

                    tg_send(report_msg)
                    print(report_msg)

                    last_report = now

    elapsed_total_session = time.time() - start_time

    final_msg = (
        f"total -> {total_all}\n"
        f"total successes -> {success_total}\n"
        f"errors -> {error_total}\n"
        f"time -> {format_seconds(elapsed_total_session)}\n"
        f"CSV: {CSV_FILE.resolve()}\n"
    )

    if error_samples:
        final_msg += "\nlast errors\n" + "\n".join(error_samples[-5:])

    tg_send(final_msg)
    print(final_msg)

    tg_send_document(CSV_FILE, "done.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        tg_send("some mf broke my script")
        print("Stopped by user.")
        sys.exit(1)
    except Exception as e:
        err = f"errors: {type(e).__name__}: {e}"
        tb = traceback.format_exc(limit=5)

        tg_send(err + "\n\n" + tb[-1000:])
        print(err)
        print(tb)
        sys.exit(1)
