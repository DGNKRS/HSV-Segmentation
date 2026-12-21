"""Сравнение методов сегментации по IoU с эталонными масками и по скорости.

Эталоны: полигоны плодов из двух независимых разметок, вырезанные вместе с плодом:
- segmentation/labels (prepare_dataset.py), снимки томатов из интернета;
- Laboro Tomato (prepare_datasets.py), снимки теплицы.

Запуск: python evaluate_segmentation.py
"""
import csv
import time

import cv2
import numpy as np

from ripeness.config import (CLASS_NAMES_RU, CLASSES, DATA_DIR, RESULTS_DIR, SPECIES_DIR, SPECIES_MASKS_DIR,
                             TOMATO_DATASET, WORK_SIZE)
from ripeness.io_utils import read_image, resize_max_side
from ripeness.plots import image_grid, overlay_mask
from ripeness.segmentation import (center_ellipse, iou, saturation_fixed, segment_fruit)

SOURCES = {
    "Томаты из segmentation/": (TOMATO_DATASET, DATA_DIR / "tomato_3class_masks"),
    "Laboro Tomato": (SPECIES_DIR / "tomato", SPECIES_MASKS_DIR / "tomato"),
}
METHODS = {
    "Порог S > 25 (исходный)": lambda image: saturation_fixed(image),
    "Порог Оцу по S": lambda image: segment_fruit(image, "otsu_s"),
    "Отличие от цвета края кадра": lambda image: segment_fruit(image, "hsv_background"),
    "Обратная проекция H-S (основной)": lambda image: segment_fruit(image),
    "Обратная проекция + GrabCut": lambda image: segment_fruit(image, refine=True),
    "Центральный эллипс (опорный)": center_ellipse,
}


def load_samples(images_root, masks_dir):
    samples = []
    for path in sorted(p for c in CLASSES for p in (images_root / c).glob("*.jpg")):
        mask_path = masks_dir / f"{path.stem}.png"
        if not mask_path.exists():
            continue
        image = resize_max_side(read_image(path), WORK_SIZE)
        truth = read_image(mask_path)[..., 0]
        truth = cv2.resize(truth, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        samples.append((image, truth, path.parent.name))
    return samples


def main():
    rows = []
    first = None
    for dataset, (images_root, masks_dir) in SOURCES.items():
        samples = load_samples(images_root, masks_dir)
        if not samples:
            continue
        print(f"{dataset}: {len(samples)} плодов")
        first = first or samples
        rows += evaluate(dataset, samples)

    out = RESULTS_DIR / "segmentation"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "segmentation_iou.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    examples(first, out)
    print(f"Результаты: {out}")


def evaluate(dataset, samples):
    rows = []
    for name, method in METHODS.items():
        scores, elapsed, by_class = [], 0.0, {c: [] for c in CLASSES}
        for image, truth, label in samples:
            start = time.perf_counter()
            mask = method(image)
            elapsed += time.perf_counter() - start
            score = iou(mask, truth)
            scores.append(score)
            by_class[label].append(score)
        scores = np.array(scores)
        row = {
            "dataset": dataset,
            "method": name,
            "iou_mean": round(float(scores.mean()), 3),
            "iou_median": round(float(np.median(scores)), 3),
            "share_iou_below_0.5": round(float((scores < 0.5).mean()), 3),
            "ms_per_image": round(elapsed / len(samples) * 1000, 1),
        }
        for c in CLASSES:
            row[f"iou_{c}"] = round(float(np.mean(by_class[c])), 3)
        rows.append(row)
        print(f"  {name:36s} IoU {row['iou_mean']:.3f}  <0.5: {row['share_iou_below_0.5']:.2f}  {row['ms_per_image']:6.1f} мс")
    return rows


def examples(samples, out):
    """Наглядное сравнение на случайных снимках каждого класса."""
    rng = np.random.default_rng(3)
    grid = []
    for c in CLASSES:
        members = [s for s in samples if s[2] == c]
        for k in rng.choice(len(members), size=2, replace=False):
            image, truth, _ = members[k]
            fixed = saturation_fixed(image)
            main_mask = segment_fruit(image)
            grid.append([
                image, overlay_mask(image, truth, (255, 0, 255)),
                overlay_mask(image, fixed), fixed,
                overlay_mask(image, main_mask), main_mask,
            ])
    image_grid(
        grid, [CLASS_NAMES_RU[c] for c in CLASSES for _ in range(2)],
        ["Снимок", "Эталон", "S > 25: контур", "S > 25: маска", "Основной: контур", "Основной: маска"],
        out / "segmentation_examples.png", cell=1.5,
    )


if __name__ == "__main__":
    main()
