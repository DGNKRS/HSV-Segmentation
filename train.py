"""Обучение итоговых моделей на всех данных и сохранение в models/.

- models/species.pkl: распознавание вида плода;
- models/ripeness_<вид>.pkl: стадия зрелости для каждого вида.

Модели зрелости: SVM с RBF-ядром, обучающая выборка расширена искажёнными копиями
снимков. Набор признаков для каждого вида выбирается по среднему macro-F1 в
results/<вид>/robustness.csv: модель должна работать не только на идеальных снимках.
Для модели вида признаки выбираются по results/species/summary.json.

Запуск: python train.py [--species banana tomato]
"""
import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np

from evaluate_metrics import ALL_FEATURES, COLOR_ONLY, available_species, load_species
from evaluate_species import SPECIES_CAP, species_roots
from ripeness.config import MODELS_DIR, RESULTS_DIR, SPECIES, SPECIES_NAMES_RU
from ripeness.dataset import class_counts, species_items
from ripeness.experiments import feature_table, fit_search
from ripeness.features import feature_slices
from ripeness.models import RipenessModel, with_probabilities

AUGMENTED_COPIES = 2


def best_feature_set(species):
    """Выбирает набор признаков по проверке устойчивости. Без неё берёт все признаки."""
    path = RESULTS_DIR / species / "robustness.csv"
    if not path.exists():
        return ALL_FEATURES
    scores = {"SVM, цвет, аугм.": [], "SVM, все признаки, аугм.": []}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["method"] in scores:
                scores[row["method"]].append(float(row["f1_macro"]))
    return COLOR_ONLY if np.mean(scores["SVM, цвет, аугм."]) > np.mean(scores["SVM, все признаки, аугм."]) else ALL_FEATURES


def train_ripeness(species):
    root, info, y, groups, classes = load_species(species)
    items = info.items
    feature_set = best_feature_set(species)
    columns = feature_slices()[feature_set]
    tables = [feature_table(items, species=species, classes=classes)[0]]
    tables += [feature_table(items, f"augment{i}", species=species, classes=classes)[0]
               for i in range(AUGMENTED_COPIES)]
    X = np.vstack([table[:, columns] for table in tables])
    y_all, groups_all = np.tile(y, len(tables)), np.tile(groups, len(tables))

    search = fit_search("svm", X, y_all, groups_all)
    model = RipenessModel(with_probabilities(search.best_estimator_, X, y_all), feature_set, classes, info={
        "species": species,
        "dataset": root.name,
        "dataset_path": str(root),
        "samples": len(items),
        "groups": len(set(groups)),
        "class_counts": class_counts(items),
        "classifier": "svm",
        "params": {k: str(v) for k, v in search.best_params_.items()},
    })
    model.save(MODELS_DIR / f"ripeness_{species}.pkl")
    print(f"{SPECIES_NAMES_RU[species]}: признаки {feature_set}, параметры {search.best_params_}, "
          f"F1 внутри подбора {search.best_score_:.3f}")


def train_species_model(species_list):
    summary_path = RESULTS_DIR / "species" / "summary.json"
    feature_set = ALL_FEATURES
    if summary_path.exists():
        feature_set = json.loads(summary_path.read_text(encoding="utf-8")).get("best_feature_set", ALL_FEATURES)
    items = species_items(species_roots(species_list), cap=SPECIES_CAP)
    y = np.array([item.label for item in items])
    groups = np.array([item.group for item in items])
    columns = feature_slices()[feature_set]
    tables = [feature_table(items)[0]] + [feature_table(items, f"augment{i}")[0] for i in range(AUGMENTED_COPIES)]
    X = np.vstack([table[:, columns] for table in tables])
    y_all, groups_all = np.tile(y, len(tables)), np.tile(groups, len(tables))
    search = fit_search("svm", X, y_all, groups_all)
    model = RipenessModel(with_probabilities(search.best_estimator_, X, y_all), feature_set, species_list, info={
        "samples": len(items),
        "class_counts": class_counts(items),
        "classifier": "svm",
        "params": {k: str(v) for k, v in search.best_params_.items()},
    })
    model.save(MODELS_DIR / "species.pkl")
    print(f"Модель вида: признаки {feature_set}, параметры {search.best_params_}, F1 внутри подбора {search.best_score_:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=SPECIES, nargs="*", default=None)
    args = parser.parse_args()
    species_list = args.species or available_species()
    for species in species_list:
        train_ripeness(species)
    # Модели видов, которых больше нет в данных, не должны попадать в приложение.
    for path in Path(MODELS_DIR).glob("ripeness_*.pkl"):
        if path.stem.removeprefix("ripeness_") not in available_species():
            path.unlink()
    legacy = MODELS_DIR / "ripeness.pkl"
    if legacy.exists():
        legacy.unlink()
    all_species = available_species()
    if len(all_species) >= 2:
        train_species_model(all_species)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
