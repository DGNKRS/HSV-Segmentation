"""Собирает наборы по видам плодов из скачанных открытых датасетов.

Результат: data/species/<вид>/<стадия>/<группа>__<номер>.jpg, где стадия одна из
unripe, turning, ripe. Часть имени до "__" задаёт группу: плоды с одного исходного
снимка не попадают одновременно в обучение и в тест.

Источники (архивы лежат в data/raw/, см. README):
- томат: Laboro Tomato, CC BY-NC-SA 4.0. Снимки теплицы с полигонами плодов,
  стадии green, half_ripened, fully_ripened. Плоды вырезаются по полигонам,
  полигон сохраняется как эталонная маска для оценки сегментации;
- банан: BananaID, CC BY 4.0. Стадии Unripe, Half-ripe, Ripe; Overripe не берётся;
- манго: Alphonso Mango Ripening Stage, CC BY 4.0. Стадии unripe, partially ripe, ripe;
- перец: VegNet, CC BY 4.0, папка Bell Pepper. Есть только Unripe и Ripe,
  промежуточной стадии в наборе нет, поэтому у перца две стадии.

Если архива банана или манго нет, используется запасной источник: набор
«Ripe & Unripe Fruits» первой версии проекта. В нём только две стадии и много копий
снимков (копии отсеиваются при загрузке). Источник каждого вида записывается в
data/species/<вид>/SOURCE.json, и отчёт берёт описание данных оттуда.

Чтобы наборы были сопоставимы по размеру и расчёты шли быстро, из каждой стадии
берётся не больше MAX_PER_CLASS снимков (случайно, с фиксированным зерном).

Запуск: python prepare_datasets.py [--force]
"""
import argparse
import json
import re
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ripeness.config import CLASSES, IMAGE_EXTENSIONS, KAGGLE_DATASET, RAW_DIR, SPECIES_DIR, SPECIES_MASKS_DIR
from ripeness.io_utils import read_image, resize_max_side, write_image

MAX_PER_CLASS = 300
MAX_SIDE = 400
SEED = 0

# Названия папок исходных наборов и соответствующие стадии проекта.
FOLDER_LABELS = {
    "banana": {"unripe": "unripe", "half-ripe": "turning", "half ripe": "turning", "halfripe": "turning",
               "ripe": "ripe"},
    "mango": {"unripe": "unripe", "partially ripe": "turning", "partially_ripe": "turning",
              "partiallyripe": "turning", "ripe": "ripe"},
    "pepper": {"unripe": "unripe", "ripe": "ripe"},
}
ARCHIVES = {
    "banana": RAW_DIR / "bananaid",
    "mango": RAW_DIR / "mango",
    "pepper": RAW_DIR / "vegnet",
    "tomato": RAW_DIR / "laboro",
}
LABORO_LABELS = {"green": "unripe", "half_ripened": "turning", "fully_ripened": "ripe"}
SOURCES = {
    "tomato": {"name": "Laboro Tomato", "license": "CC BY-NC-SA 4.0",
               "url": "https://github.com/laboroai/LaboroTomato",
               "stages": "green, half_ripened, fully_ripened"},
    "banana": {"name": "BananaID", "license": "CC BY 4.0",
               "url": "https://data.mendeley.com/datasets/h6n5srjjyw",
               "stages": "Unripe, Half-ripe, Ripe (Overripe не используется)"},
    "mango": {"name": "Alphonso Mango Ripening Stage Classification", "license": "CC BY 4.0",
              "url": "https://data.mendeley.com/datasets/tyghd6gxw2",
              "stages": "unripe, partially ripe, ripe"},
    "pepper": {"name": "VegNet (Bell Pepper)", "license": "CC BY 4.0",
               "url": "https://data.mendeley.com/datasets/6nxnjbn9w6",
               "stages": "Unripe, Ripe (промежуточной стадии в наборе нет)"},
}
KAGGLE_FALLBACK = {
    "banana": {"unripe": "unripe banana", "ripe": "ripe banana"},
    "mango": {"unripe": "unripe mango", "ripe": "ripe mango"},
}


def write_source(species, source, counts):
    target = SPECIES_DIR / species / "SOURCE.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({**source, "taken_per_stage": counts}, ensure_ascii=False, indent=2),
                      encoding="utf-8")


def build_kaggle_fallback(species, rng):
    """Две стадии из набора первой версии проекта, если открытого архива нет."""
    counts = {}
    for stage, folder in KAGGLE_FALLBACK[species].items():
        paths = [p for p in (KAGGLE_DATASET / folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        chosen = sample(paths, rng)
        for path in chosen:
            image = read_image(path)
            if image is not None:
                write_image(SPECIES_DIR / species / stage / f"kaggle_{path.stem}__0.jpg",
                            resize_max_side(image, MAX_SIDE))
        counts[stage] = len(chosen)
        print(f"  {species} {stage}: запасной источник, взято {len(chosen)}")
    write_source(species, {"name": "Ripe & Unripe Fruits (набор первой версии проекта)", "license": "не указана",
                           "url": "", "stages": "unripe, ripe (только две стадии)", "fallback": True}, counts)


def extract(folder):
    """Распаковывает архивы папки в folder/extracted. Повторно не распаковывает."""
    target = folder / "extracted"
    if target.exists() and any(target.rglob("*")):
        return target
    archives = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".zip", ".rar"})
    if not archives:
        return None
    target.mkdir(exist_ok=True)
    for archive in archives:
        print(f"Распаковка {archive.name}")
        if archive.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    # Пути из архива не должны выходить за пределы папки назначения.
                    path = (target / member.filename).resolve()
                    if not str(path).startswith(str(target.resolve())):
                        raise ValueError(f"Недопустимый путь в архиве: {member.filename}")
                z.extractall(target)
        else:
            seven_zip = shutil.which("7z") or r"C:\Program Files\7-Zip\7z.exe"
            subprocess.run([seven_zip, "x", "-y", f"-o{target}", str(archive)], check=True,
                           stdout=subprocess.DEVNULL)
    # Вложенные архивы (zip в zip) распаковываются на месте.
    for inner in list(target.rglob("*.zip")):
        with zipfile.ZipFile(inner) as z:
            z.extractall(inner.with_suffix(""))
        inner.unlink()
    return target


def normalize(name):
    return re.sub(r"\s+", " ", name.strip().lower().replace("_", " "))


def folder_images(root, species):
    """Снимки по стадиям из папок с названиями стадий. Для VegNet берётся только перец."""
    labels = {normalize(k): v for k, v in FOLDER_LABELS[species].items()}
    found = defaultdict(list)
    for path in root.rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parts = [normalize(p) for p in path.relative_to(root).parts[:-1]]
        if species == "pepper" and not any("bell" in p and "pepper" in p for p in parts):
            continue
        # Папки аугментированных копий пропускаются: в наборе нужны только исходные снимки.
        if any("augment" in p for p in parts):
            continue
        stage = next((labels[p] for p in reversed(parts) if p in labels), None)
        if stage is not None:
            found[stage].append(path)
    return found


def sample(paths, rng):
    paths = sorted(paths)
    if len(paths) <= MAX_PER_CLASS:
        return paths
    return [paths[i] for i in sorted(rng.choice(len(paths), size=MAX_PER_CLASS, replace=False))]


def build_folder_species(species, rng):
    root = extract(ARCHIVES[species])
    if root is None:
        if species in KAGGLE_FALLBACK and KAGGLE_DATASET.exists():
            print(f"{species}: архива нет в {ARCHIVES[species]}, используется запасной источник")
            build_kaggle_fallback(species, rng)
        else:
            print(f"{species}: архива нет в {ARCHIVES[species]}, вид пропущен")
        return
    found = folder_images(root, species)
    if not found:
        raise SystemExit(f"{species}: в {root} не найдены папки стадий {list(FOLDER_LABELS[species])}")
    counts = {}
    for stage in CLASSES:
        chosen = sample(found.get(stage, []), rng)
        counts[stage] = len(chosen)
        for path in chosen:
            image = read_image(path)
            if image is None:
                continue
            stem = re.sub(r"[^\w-]+", "_", path.stem)
            write_image(SPECIES_DIR / species / stage / f"{stem}__0.jpg", resize_max_side(image, MAX_SIDE))
        print(f"  {species} {stage}: найдено {len(found.get(stage, []))}, взято {len(chosen)}")
    write_source(species, SOURCES[species], {k: v for k, v in counts.items() if v})


def laboro_annotations(root):
    """Аннотации Laboro в формате COCO: список (файл снимка, полигон, стадия)."""
    records = []
    for annotation_file in root.rglob("*.json"):
        data = json.loads(annotation_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "annotations" not in data:
            continue
        categories = {c["id"]: c["name"] for c in data["categories"]}
        images = {i["id"]: i for i in data["images"]}
        for item in data["annotations"]:
            name = categories[item["category_id"]]
            stage = LABORO_LABELS.get(name.split("_", 1)[1] if name[:2] in ("b_", "l_") else name)
            polygons = item.get("segmentation")
            if stage is None or not isinstance(polygons, list) or not polygons:
                continue
            image = images[item["image_id"]]
            polygon = max((np.array(p, dtype=np.float64).reshape(-1, 2) for p in polygons), key=len)
            records.append((image["file_name"], image["width"], image["height"], polygon, stage))
    return records


def read_annotated(path, width, height):
    """Снимок в той ориентации, в которой размечены полигоны.

    Фото с телефона хранят поворот в EXIF. Разметка Laboro сделана по пикселям файла,
    поэтому поворот сначала не применяется; если размеры не сходятся, пробуется с ним.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    for flags in (cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION, cv2.IMREAD_COLOR):
        image = cv2.imdecode(data, flags)
        if image is not None and image.shape[:2] == (height, width):
            return image
    return None


def build_tomato(rng):
    root = extract(ARCHIVES["tomato"])
    if root is None:
        print(f"tomato: архива нет в {ARCHIVES['tomato']}, вид пропущен")
        return
    files = {p.name: p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}
    candidates = defaultdict(list)
    for file_name, width, height, polygon, stage in laboro_annotations(root):
        x, y, w, h = cv2.boundingRect(polygon.astype(np.int32))
        # Мелкие, обрезанные краем кадра и сильно закрытые листвой плоды не берутся.
        touches_edge = x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2
        fill = cv2.contourArea(polygon.astype(np.float32)) / max(w * h, 1)
        if min(w, h) < 80 or touches_edge or fill < 0.6:
            continue
        candidates[stage].append((Path(file_name).name, polygon, (x, y, w, h), (width, height)))

    counts = {}
    for stage in CLASSES:
        pool = candidates.get(stage, [])
        # Не больше трёх плодов одной стадии с одного снимка: так набор разнообразнее.
        per_image = defaultdict(int)
        order = rng.permutation(len(pool))
        chosen = []
        for i in order:
            name = pool[i][0]
            if per_image[name] < 3 and name in files:
                per_image[name] += 1
                chosen.append(pool[i])
            if len(chosen) >= MAX_PER_CLASS:
                break
        cache = {}
        for number, (name, polygon, (x, y, w, h), size) in enumerate(chosen):
            if name not in cache:
                cache.clear()
                cache[name] = read_annotated(files[name], *size)
            image = cache[name]
            if image is None:
                continue
            pad_x, pad_y = int(w * 0.1), int(h * 0.1)
            x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
            x1, y1 = min(image.shape[1], x + w + pad_x), min(image.shape[0], y + h + pad_y)
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
            crop, crop_mask = image[y0:y1, x0:x1], mask[y0:y1, x0:x1]
            scale = min(1.0, MAX_SIDE / max(crop.shape[:2]))
            size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
            crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            crop_mask = cv2.resize(crop_mask, size, interpolation=cv2.INTER_NEAREST)
            stem = Path(name).stem
            write_image(SPECIES_DIR / "tomato" / stage / f"{stem}__{number}.jpg", crop)
            write_image(SPECIES_MASKS_DIR / "tomato" / f"{stem}__{number}.png", crop_mask)
        counts[stage] = len(chosen)
        print(f"  tomato {stage}: подходящих плодов {len(pool)}, взято {len(chosen)}")
    write_source("tomato", SOURCES["tomato"], counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="пересобрать уже собранные наборы")
    parser.add_argument("--species", nargs="*", choices=list(ARCHIVES), default=list(ARCHIVES))
    args = parser.parse_args()
    for species in args.species:
        target = SPECIES_DIR / species
        source = target / "SOURCE.json"
        fallback = source.exists() and json.loads(source.read_text(encoding="utf-8")).get("fallback")
        archive_ready = ARCHIVES[species].exists() and any(ARCHIVES[species].glob("*.*"))
        # Запасной набор заменяется настоящим, как только появляется архив.
        if target.exists() and any(target.rglob("*.jpg")) and not args.force and not (fallback and archive_ready):
            print(f"{species}: набор уже собран")
            continue
        for folder in (target, SPECIES_MASKS_DIR / species):
            if folder.exists():
                shutil.rmtree(folder)
        rng = np.random.default_rng(SEED)
        print(f"{species}:")
        if species == "tomato":
            build_tomato(rng)
        else:
            build_folder_species(species, rng)


if __name__ == "__main__":
    main()
