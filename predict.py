"""Пакетное определение зрелости: снимок или целая папка.

Запуск:
    python predict.py photo.jpg
    python predict.py folder/ --out results/batch
    python predict.py folder/ --species banana    вид задан вручную
    python predict.py                  окно выбора файла

Для папки сохраняются таблица predictions.csv и размеченные снимки.
"""
import argparse
import csv
from pathlib import Path

import cv2

from ripeness.config import CLASS_NAMES_RU, IMAGE_EXTENSIONS, MODELS_DIR, RESULTS_DIR, SPECIES, SPECIES_NAMES_RU
from ripeness.io_utils import read_image, write_image
from ripeness.pipeline import FruitPredictor, predict_image
from ripeness.video import CLASS_COLORS, put_label


def annotate(prediction):
    canvas = prediction.image.copy()
    contours, _ = cv2.findContours(prediction.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    color = CLASS_COLORS.get(prediction.label, (200, 200, 200))
    cv2.drawContours(canvas, contours, -1, color, 2, cv2.LINE_AA)
    text = (f"{SPECIES_NAMES_RU.get(prediction.species, prediction.species)}: "
            f"{CLASS_NAMES_RU.get(prediction.label, prediction.label).lower()} {prediction.confidence * 100:.0f}%")
    put_label(canvas, text, (4, 4), color, size=14)
    return canvas


def select_file():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(title="Выберите снимок плода",
                                      filetypes=[("Images", "*.jpg *.jpeg *.png *.webp")])
    root.destroy()
    return Path(path) if path else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=None)
    parser.add_argument("--models", type=Path, default=MODELS_DIR)
    parser.add_argument("--species", choices=SPECIES, default=None, help="вид плода; без него вид распознаётся")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "batch")
    args = parser.parse_args()

    predictor = FruitPredictor.load(args.models)
    if predictor is None:
        raise SystemExit(f"В папке {args.models} нет моделей. Сначала запустите: python train.py")
    if args.species and args.species not in predictor.species:
        raise SystemExit(f"Для вида {args.species} нет модели. Доступны: {', '.join(predictor.species)}")
    target = args.path or select_file()
    if target is None:
        return
    if not target.exists():
        raise SystemExit(f"Путь не найден: {target}")

    files = sorted(p for p in target.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS) if target.is_dir() else [target]
    rows = []
    for path in files:
        image = read_image(path)
        if image is None:
            print(f"{path.name}: файл не читается, пропущен")
            continue
        prediction = predict_image(image, predictor, args.species)
        if not prediction.found:
            print(f"{path.name}: плод не найден")
            rows.append({"file": path.name, "species": "", "species_confidence": "", "label": "not_found", "confidence": "",
                         **{f"p_{name}": "" for name in ("unripe", "turning", "ripe")}, "thresholds": ""})
            continue
        print(f"{path.name}: {SPECIES_NAMES_RU.get(prediction.species, prediction.species)}, "
              f"{CLASS_NAMES_RU.get(prediction.label, prediction.label).lower()} ({prediction.confidence * 100:.0f}%)")
        rows.append({
            "file": path.name,
            "species": prediction.species,
            "species_confidence": round(prediction.species_confidence, 3),
            "label": prediction.label,
            "confidence": round(prediction.confidence, 3),
            **{f"p_{name}": round(prediction.probabilities[name], 3) if name in prediction.probabilities else ""
               for name in ("unripe", "turning", "ripe")},
            "thresholds": prediction.threshold_label,
        })
        write_image(args.out / f"{path.stem}_result.jpg", annotate(prediction))

    if rows:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Результаты: {args.out}")


if __name__ == "__main__":
    main()
