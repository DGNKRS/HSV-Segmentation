"""Собирает набор с тремя стадиями зрелости из размеченных снимков томатов.

Источник: segmentation/images и segmentation/labels (полигоны каждого плода).
Метки стадий лежат в data/tomato_labels.csv. Каждый плод вырезается со снимка
вместе с небольшим полем, рядом сохраняется эталонная маска из полигона:
она нужна для расчёта IoU сегментации.

Имя файла: <снимок>__<номер плода>.jpg. Часть до "__" служит номером группы,
чтобы плоды с одного снимка не попадали одновременно в обучение и в тест.

Запуск: python prepare_dataset.py
"""
import csv
import shutil
import sys

import cv2
import numpy as np

from ripeness.config import DATA_DIR, ROOT, TOMATO_DATASET
from ripeness.io_utils import read_image, write_image

IMAGES_DIR = ROOT / "segmentation" / "images"
LABELS_DIR = ROOT / "segmentation" / "labels"
MASKS_DIR = DATA_DIR / "tomato_3class_masks"
LABELS_CSV = DATA_DIR / "tomato_labels.csv"
MARGIN = 0.10
MAX_SIDE = 320


def read_polygon(source_image, index, width, height):
    stem = source_image.rsplit(".", 1)[0]
    lines = (LABELS_DIR / f"{stem}.txt").read_text().strip().splitlines()
    values = np.array(lines[index].split()[1:], dtype=float).reshape(-1, 2)
    return (values * [width, height]).astype(np.int32)


def main():
    with open(LABELS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Готовый набор не пересобирается: новые файлы сбросили бы кэш признаков.
    if len(list(TOMATO_DATASET.glob("*/*.jpg"))) == len(rows) and "--force" not in sys.argv:
        print(f"Набор уже собран: {TOMATO_DATASET}")
        return

    for folder in (TOMATO_DATASET, MASKS_DIR):
        if folder.exists():
            shutil.rmtree(folder)

    for row in rows:
        stem, index = row["instance_id"].split("#")
        image = read_image(IMAGES_DIR / row["source_image"])
        height, width = image.shape[:2]
        polygon = read_polygon(row["source_image"], int(index), width, height)
        x, y, w, h = cv2.boundingRect(polygon)

        pad_x, pad_y = int(w * MARGIN), int(h * MARGIN)
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(width, x + w + pad_x), min(height, y + h + pad_y)

        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        crop, crop_mask = image[y0:y1, x0:x1], mask[y0:y1, x0:x1]

        # Большие фрагменты уменьшаем, маленькие оставляем как есть.
        scale = min(1.0, MAX_SIDE / max(crop.shape[:2]))
        if scale < 1.0:
            size = (round(crop.shape[1] * scale), round(crop.shape[0] * scale))
            crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            crop_mask = cv2.resize(crop_mask, size, interpolation=cv2.INTER_NEAREST)

        name = f"{stem}__{index}"
        write_image(TOMATO_DATASET / row["label"] / f"{name}.jpg", crop)
        write_image(MASKS_DIR / f"{name}.png", crop_mask)

    print(f"Готово: {len(rows)} плодов в {TOMATO_DATASET}")
    for label_dir in sorted(TOMATO_DATASET.iterdir()):
        print(f"  {label_dir.name}: {len(list(label_dir.iterdir()))}")


if __name__ == "__main__":
    main()
