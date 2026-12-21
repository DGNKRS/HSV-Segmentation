"""Проверка устойчивости: плохой свет, шум, смаз и перекрытия, для каждого вида плодов.

Снимки тестовой части каждого фолда искажаются, модель обучена только на обучающей
части. Сравниваются ручные пороги и SVM без аугментации и с аугментацией.

Запуск: python robustness.py [--species banana]
"""
import argparse
import csv
import warnings

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from evaluate_metrics import ALL_FEATURES, COLOR_ONLY, available_species, load_species
from ripeness.config import RESULTS_DIR, SPECIES, SPECIES_NAMES_RU
from ripeness.corruptions import TEST_CONDITIONS, apply_condition
from ripeness.experiments import feature_table, fit_search, make_folds
from ripeness.features import feature_slices
from ripeness.io_utils import read_image, resize_max_side
from ripeness.pipeline import object_features
from ripeness.plots import heat_table, image_grid, overlay_mask

AUGMENTED_COPIES = 2
CONFIGS = (
    ("SVM, цвет", COLOR_ONLY, False),
    ("SVM, все признаки", ALL_FEATURES, False),
    ("SVM, цвет, аугм.", COLOR_ONLY, True),
    ("SVM, все признаки, аугм.", ALL_FEATURES, True),
)


def train_fold_models(X, copies, y, groups, folds, feature_set, augmented):
    columns = feature_slices()[feature_set]
    extra = copies if augmented else []
    models = []
    for train, _ in folds:
        X_fit = np.vstack([X[train][:, columns]] + [c[train][:, columns] for c in extra])
        repeat = len(extra) + 1
        models.append(fit_search("svm", X_fit, np.tile(y[train], repeat), np.tile(groups[train], repeat)))
    return columns, models


def fold_predictions(X, columns, models, folds, n):
    values = np.empty(n, dtype=object)
    for (_, test), model in zip(folds, models):
        values[test] = model.predict(X[test][:, columns])
    return values.astype(str)


def evaluate_species(species):
    root, info, y, groups, classes = load_species(species)
    items = info.items
    out = RESULTS_DIR / species
    out.mkdir(parents=True, exist_ok=True)
    folds = make_folds(y, groups)
    print(f"\n{SPECIES_NAMES_RU[species]}: {len(items)} снимков", flush=True)

    X, _ = feature_table(items, species=species, classes=classes)
    copies = [feature_table(items, f"augment{i}", species=species, classes=classes)[0]
              for i in range(AUGMENTED_COPIES)]
    trained = {title: train_fold_models(X, copies, y, groups, folds, feature_set, augmented)
               for title, feature_set, augmented in CONFIGS}

    methods = ["Ручные пороги"] + [c[0] for c in CONFIGS]
    f1, rows = [], []
    for condition, title in TEST_CONDITIONS.items():
        X_condition, threshold_labels = feature_table(items, condition, species=species, classes=classes)
        predictions = {"Ручные пороги": threshold_labels}
        for name, (columns, models) in trained.items():
            predictions[name] = fold_predictions(X_condition, columns, models, folds, len(y))
        acc_row = [accuracy_score(y, predictions[m]) for m in methods]
        f1_row = [f1_score(y, predictions[m], average="macro", labels=classes) for m in methods]
        f1.append(f1_row)
        for method, a, f in zip(methods, acc_row, f1_row):
            rows.append({"condition": title, "method": method, "accuracy": round(a, 4), "f1_macro": round(f, 4)})
        print(f"  {title:26s}", " ".join(f"{v:.3f}" for v in f1_row), flush=True)

    with open(out / "robustness.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    conditions = list(TEST_CONDITIONS.values())
    short = ["Пороги", "SVM\nцвет", "SVM\nвсе", "SVM цвет\nаугм.", "SVM все\nаугм."]
    f1 = np.array(f1)
    heat_table(conditions, short, f1, out / "robustness_f1.png",
               f"{SPECIES_NAMES_RU[species]}: macro-F1 при искажениях тестовых снимков")
    print("  Средний macro-F1:", dict(zip(methods, f1.mean(axis=0).round(3).tolist())))

    # Как выглядят искажения и что с ними делает сегментация.
    rng = np.random.default_rng(5)
    sample = [items[i] for i in rng.choice(len(items), size=3, replace=False)]
    grid = []
    for item in sample:
        image = resize_max_side(read_image(item.path), 256)
        row = []
        for condition in TEST_CONDITIONS:
            changed = apply_condition(image, condition, np.random.default_rng(11))
            _, work, mask = object_features(changed)
            row.append(overlay_mask(work, mask))
        grid.append(row)
    image_grid(grid, None, conditions, out / "robustness_examples.png", cell=1.35)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=SPECIES, nargs="*", default=None)
    args = parser.parse_args()
    for species in args.species or available_species():
        evaluate_species(species)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
