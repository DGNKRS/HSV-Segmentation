"""Сравнение методов классификации зрелости для каждого вида плодов.

Что считается: accuracy, матрица ошибок, precision и recall по классам. Сравниваются
ручные пороги, kNN, SVM и случайный лес на наборах признаков «только цвет» и
«цвет + текстура + форма», а также вклад каждого блока признаков по отдельности.

Оценка: 5-кратная кросс-валидация по группам с вложенным подбором параметров.

Запуск:
    python evaluate_metrics.py                     все виды, для которых есть данные
    python evaluate_metrics.py --species banana    один вид
"""
import argparse
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from ripeness.config import CLASSES, RESULTS_DIR, SPECIES, SPECIES_NAMES_RU, species_dataset
from ripeness.dataset import class_counts, load_dataset
from ripeness.experiments import (cross_validate, feature_table, make_folds, mcnemar_p, per_class_rows,
                                  summarize)
from ripeness.io_utils import read_image, resize_max_side
from ripeness.pipeline import image_features
from ripeness.plots import confusion_grid, horizontal_bars, overlay_mask, save_figure

COLOR_ONLY = "color"
ALL_FEATURES = "color+texture+shape"
FEATURE_TITLES = {
    "color": "только цвет",
    "texture": "только текстура",
    "shape": "только форма",
    "color+texture": "цвет + текстура",
    "color+shape": "цвет + форма",
    ALL_FEATURES: "цвет + текстура + форма",
}
CLASSIFIER_TITLES = {"knn": "kNN", "svm": "SVM", "random_forest": "Случайный лес"}


def available_species():
    """Виды, для которых собран набор хотя бы из двух стадий."""
    result = []
    for species in SPECIES:
        root = species_dataset(species)
        if root.exists() and sum((root / c).exists() for c in CLASSES) >= 2:
            result.append(species)
    return result


def load_species(species):
    """Набор вида: (папка, сведения о наборе, массивы меток и групп, список стадий)."""
    root = species_dataset(species)
    info = load_dataset(root, CLASSES)
    if not info.items:
        raise SystemExit(f"В папке {root} нет снимков.")
    y = np.array([item.label for item in info.items])
    groups = np.array([item.group for item in info.items])
    classes = [c for c in CLASSES if c in set(y)]
    return root, info, y, groups, classes


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def error_examples(items, y, predictions, path, per_row=8):
    """Сетка снимков, на которых ошибся лучший метод: основа для анализа ошибок в отчёте."""
    wrong = np.flatnonzero(predictions != y)
    if wrong.size == 0:
        return
    rng = np.random.default_rng(1)
    picked = rng.choice(wrong, size=min(per_row * 2, wrong.size), replace=False)
    cells, titles = [], []
    for i in picked:
        _, image, mask = image_features(read_image(items[i].path))
        cells.append(overlay_mask(resize_max_side(image, 180), resize_max_side(mask, 180)))
        titles.append(f"{y[i]} -> {predictions[i]}")
    rows = int(np.ceil(len(cells) / per_row))
    fig, axes = plt.subplots(rows, per_row, figsize=(per_row * 1.55, rows * 1.8), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, cell, title in zip(axes.ravel(), cells, titles):
        ax.imshow(cell[..., ::-1])
        ax.set_title(title, fontsize=7)
    fig.tight_layout()
    save_figure(fig, path)


def evaluate_species(species):
    root, info, y, groups, classes = load_species(species)
    items = info.items
    out = RESULTS_DIR / species
    out.mkdir(parents=True, exist_ok=True)
    folds = make_folds(y, groups)

    print(f"\n{SPECIES_NAMES_RU[species]}: {root}")
    print(f"Файлов: {info.total_files}, уникальных: {len(items)}, независимых групп: {len(set(groups))}")
    print("По классам:", class_counts(items), f"| разбиений: {len(folds)}")

    X, threshold_labels = feature_table(items, species=species, classes=classes)

    rows, predictions = [], {}

    def record(key, method, features, values):
        predictions[key] = values
        metrics = summarize(y, values, folds, classes)
        rows.append({"method": method, "features": features, **{k: round(v, 4) for k, v in metrics.items()}})
        print(f"  {method:15s} {features:26s} accuracy {metrics['accuracy']:.3f}  F1 {metrics['f1_macro']:.3f}", flush=True)

    record("thresholds", "Ручные пороги", "только цвет (доли оттенков)", threshold_labels)
    for name in ("knn", "svm", "random_forest"):
        for feature_set in (COLOR_ONLY, ALL_FEATURES):
            values, _ = cross_validate(name, feature_set, X, y, groups, folds)
            record(f"{name}:{feature_set}", CLASSIFIER_TITLES[name], FEATURE_TITLES[feature_set], values)

    block_rows = []
    for feature_set in ("texture", "shape", "color", "color+texture", "color+shape", ALL_FEATURES):
        key = f"svm:{feature_set}"
        if key not in predictions:
            values, _ = cross_validate("svm", feature_set, X, y, groups, folds)
            predictions[key] = values
        metrics = summarize(y, predictions[key], folds, classes)
        block_rows.append({"features": FEATURE_TITLES[feature_set], **{k: round(v, 4) for k, v in metrics.items()}})

    write_csv(out / "metrics_methods.csv", rows)
    write_csv(out / "metrics_feature_blocks.csv", block_rows)

    per_class = []
    for key, title in (("thresholds", "Ручные пороги"),
                       (f"svm:{COLOR_ONLY}", "SVM, только цвет"),
                       (f"svm:{ALL_FEATURES}", "SVM, цвет + текстура + форма"),
                       (f"knn:{ALL_FEATURES}", "kNN, цвет + текстура + форма")):
        for row in per_class_rows(y, predictions[key], classes):
            per_class.append({"method": title, **{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}})
    write_csv(out / "metrics_per_class.csv", per_class)

    tests = []
    for a, b, title in (("thresholds", f"svm:{COLOR_ONLY}", "Пороги и SVM (цвет)"),
                        ("thresholds", f"svm:{ALL_FEATURES}", "Пороги и SVM (все признаки)"),
                        (f"svm:{COLOR_ONLY}", f"svm:{ALL_FEATURES}", "SVM: цвет и все признаки"),
                        (f"knn:{COLOR_ONLY}", f"knn:{ALL_FEATURES}", "kNN: цвет и все признаки")):
        p, a_only, b_only = mcnemar_p(y, predictions[a], predictions[b])
        tests.append({"comparison": title, "only_first_correct": a_only, "only_second_correct": b_only, "p_value": round(p, 4)})
    write_csv(out / "mcnemar.csv", tests)

    confusion_grid({
        "Ручные пороги": confusion_matrix(y, predictions["thresholds"], labels=classes),
        "SVM, только цвет": confusion_matrix(y, predictions[f"svm:{COLOR_ONLY}"], labels=classes),
        "SVM, все признаки": confusion_matrix(y, predictions[f"svm:{ALL_FEATURES}"], labels=classes),
    }, classes, out / "confusion_matrices.png")

    ordered = sorted(rows, key=lambda r: -r["f1_macro"])
    horizontal_bars(
        [f"{r['method']}, {r['features']}" for r in ordered],
        [r["f1_macro"] for r in ordered], None, out / "methods_f1.png",
        f"{SPECIES_NAMES_RU[species]}: качество методов на снимках без искажений", "Macro-F1, кросс-валидация по группам",
    )
    horizontal_bars(
        [r["features"] for r in block_rows], [r["f1_macro"] for r in block_rows], None,
        out / "feature_blocks_f1.png", f"{SPECIES_NAMES_RU[species]}: вклад блоков признаков (SVM)", "Macro-F1",
    )

    best = max(predictions, key=lambda k: summarize(y, predictions[k], folds, classes)["f1_macro"])
    error_examples(items, y, predictions[best], out / "error_examples.png")

    summary = {
        "species": species,
        "dataset": root.name,
        "dataset_path": str(root.relative_to(root.parents[2])) if len(root.parents) > 2 else str(root),
        "total_files": info.total_files,
        "unique_files": len(items),
        "groups": len(set(groups)),
        "class_counts": class_counts(items),
        "classes": classes,
        "exact_duplicates": info.exact_duplicates,
        "near_duplicate_merges": info.near_duplicate_merges,
        "folds": len(folds),
        "best_method": best,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=SPECIES, nargs="*", default=None)
    args = parser.parse_args()
    for species in args.species or available_species():
        evaluate_species(species)


if __name__ == "__main__":
    main()
