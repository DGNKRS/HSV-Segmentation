"""Проверка на видео: точность по кадрам, дрожание решений и скорость (FPS).

Снятого видео с разметкой пока нет, поэтому тестовое видео собирается из снимков,
которых не было при обучении: кадр медленно панорамирует и приближается, добавляются
шум сенсора и колебания яркости. В ролике идут подряд плоды разных видов и стадий,
истинные вид и стадия каждого кадра известны. Такой ролик заменяет реальную съёмку
только для замера скорости и стабильности.

Запуск: python evaluate_video.py
"""
import argparse
import csv
import time
import warnings

import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from evaluate_metrics import ALL_FEATURES, available_species, load_species
from ripeness.config import RESULTS_DIR
from ripeness.experiments import feature_table, fit_search
from ripeness.features import extract_features, feature_slices
from ripeness.io_utils import read_image, resize_max_side
from ripeness.models import RipenessModel, with_probabilities
from ripeness.pipeline import FruitPredictor
from ripeness.segmentation import locate_objects, segment_fruit
from ripeness.video import VideoAnalyzer, center_box

FRAME_SIZE = (640, 480)
FPS = 25
SECONDS_PER_ITEM = 1.6


def render_shot(image, rng, sigma, flicker):
    """Кадры одного плана: плавное приближение, сдвиг, колебания яркости и шум."""
    height, width = FRAME_SIZE[1], FRAME_SIZE[0]
    n = int(FPS * SECONDS_PER_ITEM)
    side = center_box((height, width))[2]
    source = cv2.resize(image, (side, side), interpolation=cv2.INTER_LINEAR)
    backdrop = np.full((height, width, 3), rng.integers(190, 245), np.uint8)
    top, left = (height - side) // 2, (width - side) // 2
    backdrop[top:top + side, left:left + side] = source
    zoom0, zoom1 = rng.uniform(1.0, 1.06), rng.uniform(1.0, 1.1)
    dx, dy = rng.uniform(-12, 12), rng.uniform(-10, 10)
    phase = rng.uniform(0, 6.28)
    for t in np.linspace(0, 1, n):
        zoom = zoom0 + (zoom1 - zoom0) * t
        matrix = np.float32([[zoom, 0, (1 - zoom) * width / 2 + dx * t], [0, zoom, (1 - zoom) * height / 2 + dy * t]])
        frame = cv2.warpAffine(backdrop, matrix, FRAME_SIZE, borderMode=cv2.BORDER_REPLICATE)
        gain = 1.0 + flicker * np.sin(phase + 10 * t) + flicker * rng.uniform(-0.5, 0.5)
        noise = rng.normal(0, sigma, frame.shape)
        yield np.clip(frame.astype(np.float32) * gain + noise, 0, 255).astype(np.uint8)


def label_changes(labels, boundaries):
    """Сколько раз решение менялось внутри одного плана, где истинный класс постоянен."""
    changes = 0
    for start, end in boundaries:
        run = labels[start:end]
        changes += sum(a != b for a, b in zip(run, run[1:]))
    return changes


def measure_stages(predictor, frames):
    """Время каждого этапа в миллисекундах на плод."""
    stages = {"Поиск плодов на кадре": 0.0, "Сегментация плода": 0.0, "Признаки": 0.0, "Классификатор": 0.0}
    for frame in frames:
        start = time.perf_counter()
        locate_objects(frame)
        stages["Поиск плодов на кадре"] += time.perf_counter() - start

        crop = resize_max_side(frame[:, 80:560], 256)
        start = time.perf_counter()
        mask = segment_fruit(crop)
        stages["Сегментация плода"] += time.perf_counter() - start

        start = time.perf_counter()
        features = extract_features(crop, mask)
        stages["Признаки"] += time.perf_counter() - start

        start = time.perf_counter()
        species = predictor.species_proba(features)
        predictor.ripeness_models[max(species, key=species.get)].predict_proba(features)
        stages["Классификатор"] += time.perf_counter() - start
    return {name: value / len(frames) * 1000 for name, value in stages.items()}


def held_out_predictor(species_list):
    """Модели вида и зрелости без отложенных групп. Возвращает модели и отложенные снимки."""
    columns = feature_slices()[ALL_FEATURES]
    ripeness_models, held_out = {}, {}
    species_rows, species_labels, species_groups = [], [], []
    for species in species_list:
        _, info, y, groups, classes = load_species(species)
        train, test = next(GroupShuffleSplit(1, test_size=0.3, random_state=3).split(y, y, groups))
        tables = [feature_table(info.items, species=species, classes=classes)[0]]
        tables += [feature_table(info.items, f"augment{i}", species=species, classes=classes)[0] for i in range(2)]
        X = np.vstack([t[train][:, columns] for t in tables])
        search = fit_search("svm", X, np.tile(y[train], 3), np.tile(groups[train], 3))
        estimator = with_probabilities(search.best_estimator_, X, np.tile(y[train], 3))
        ripeness_models[species] = RipenessModel(estimator, ALL_FEATURES, classes)
        held_out[species] = [(info.items[i], y[i]) for i in test]
        species_rows.append(tables[0][train][:, columns])
        species_labels += [species] * len(train)
        species_groups += [f"{species}/{g}" for g in groups[train]]

    species_model = None
    if len(species_list) > 1:
        X = np.vstack(species_rows)
        labels, groups = np.array(species_labels), np.array(species_groups)
        search = fit_search("svm", X, labels, groups)
        species_model = RipenessModel(with_probabilities(search.best_estimator_, X, labels), ALL_FEATURES, species_list)
    return FruitPredictor(species_model, ripeness_models), held_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-stage", type=int, default=2, help="планов на каждую пару вид-стадия")
    args = parser.parse_args()
    out = RESULTS_DIR / "video"
    out.mkdir(parents=True, exist_ok=True)

    species_list = available_species()
    predictor, held_out = held_out_predictor(species_list)

    rng = np.random.default_rng(9)
    chosen = []
    for species, pairs in held_out.items():
        for stage in sorted({label for _, label in pairs}):
            members = [item for item, label in pairs if label == stage]
            for k in rng.choice(len(members), size=min(args.per_stage, len(members)), replace=False):
                chosen.append((members[k], species, stage))
    order = rng.permutation(len(chosen))
    chosen = [chosen[i] for i in order]

    def build_video(sigma, flicker):
        """Собирает ролик с заданным уровнем помех из одних и тех же снимков."""
        shot_rng = np.random.default_rng(21)
        frames, truth, boundaries = [], [], []
        for item, species, stage in chosen:
            start = len(frames)
            for frame in render_shot(resize_max_side(read_image(item.path), 480), shot_rng, sigma, flicker):
                frames.append(frame)
                truth.append((species, stage))
            boundaries.append((start, len(frames)))
        return frames, truth, boundaries

    rows = []
    for level, sigma, flicker, modes in (("обычные помехи", 6, 0.12, ("box", "auto")),
                                         ("сильные помехи", 30, 0.3, ("box",))):
        frames, truth, boundaries = build_video(sigma, flicker)
        print(f"Ролик ({level}): {len(chosen)} планов, {len(frames)} кадров, {FRAME_SIZE[0]}x{FRAME_SIZE[1]}", flush=True)
        for mode in modes:
            for smoothing in (False, True):
                analyzer = VideoAnalyzer(predictor, mode=mode, smoothing=smoothing)
                labels = []
                start = time.perf_counter()
                for frame in frames:
                    objects = analyzer.process(frame).objects
                    labels.append((objects[0]["species"], objects[0]["label"]) if objects else ("none", "none"))
                elapsed = time.perf_counter() - start
                rows.append({
                    "noise": level,
                    "mode": "рамка" if mode == "box" else "авто",
                    "smoothing": "да" if smoothing else "нет",
                    "species_accuracy": round(float(np.mean([p[0] == t[0] for p, t in zip(labels, truth)])), 4),
                    "frame_accuracy": round(float(np.mean([p == t for p, t in zip(labels, truth)])), 4),
                    "label_flips_within_shots": label_changes(labels, boundaries),
                    "fps": round(len(frames) / elapsed, 1),
                })
                print(rows[-1], flush=True)

    frames, truth, boundaries = build_video(6, 0.12)
    with open(out / "video_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    stages = measure_stages(predictor, frames[::20])
    with open(out / "video_stage_times.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "ms"])
        writer.writerows((name, round(value, 2)) for name, value in stages.items())
    print({k: round(v, 2) for k, v in stages.items()})

    # Короткий размеченный фрагмент для отчёта и демонстрации.
    analyzer = VideoAnalyzer(predictor, mode="box")
    writer = cv2.VideoWriter(str(out / "demo_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, FRAME_SIZE)
    for frame in frames[:int(FPS * 20)]:
        writer.write(analyzer.process(frame).annotated)
    writer.release()
    print(f"Результаты: {out}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
