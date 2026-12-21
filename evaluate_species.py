"""Распознавание вида плода и проверка всей цепочки «вид, затем стадия».

1. Модель вида: kNN и SVM на признаках «только цвет» и «цвет + текстура + форма».
   Здесь форма и текстура должны помогать сильнее, чем при оценке зрелости: банан
   вытянутый, томат круглый, у манго гладкая кожица, у перца глянцевые грани.
2. Цепочка целиком: на отложенных группах снимков сначала определяется вид, затем
   модель зрелости этого вида. Считается доля снимков, где верны и вид, и стадия.

Каждый вид взят из своего открытого набора, а у наборов разные камеры и фон. Модель
может отчасти узнавать набор по фону, поэтому признаки считаются только внутри маски
плода, а высокая точность вида на этих данных переносится на реальную съёмку не полностью.

Запуск: python evaluate_species.py
"""
import json
import warnings

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from evaluate_metrics import (ALL_FEATURES, CLASSIFIER_TITLES, COLOR_ONLY, FEATURE_TITLES, available_species,
                              load_species, write_csv)
from ripeness.config import RESULTS_DIR, SPECIES_NAMES_RU, TOMATO_DATASET, species_dataset
from ripeness.dataset import class_counts, species_items
from ripeness.experiments import (cross_validate, feature_table, fit_search, make_folds, mcnemar_p,
                                  per_class_rows, summarize)
from ripeness.features import feature_slices
from ripeness.plots import confusion_grid, horizontal_bars

# Снимков одного вида в модели вида не больше этого числа: иначе крупный набор перевесит.
SPECIES_CAP = 600


def species_roots(species_list):
    """Папки с примерами каждого вида. Томаты из segmentation/ добавляют разнообразия фона."""
    roots = {s: [species_dataset(s)] for s in species_list}
    if "tomato" in roots and TOMATO_DATASET.exists():
        roots["tomato"].append(TOMATO_DATASET)
    return roots


def load_species_table(species_list):
    items = species_items(species_roots(species_list), cap=SPECIES_CAP)
    y = np.array([item.label for item in items])
    groups = np.array([item.group for item in items])
    X, _ = feature_table(items)
    return items, X, y, groups


def end_to_end(species_list, feature_set, out):
    """Вид и стадия на отложенной части: модели обучаются без этих групп снимков."""
    rows = []
    tables = {}
    for species in species_list:
        _, info, y, groups, classes = load_species(species)
        X, _ = feature_table(info.items, species=species, classes=classes)
        tables[species] = (info.items, X, y, groups, classes)

    split = StratifiedGroupKFold(5, shuffle=True, random_state=11)
    held_out, train_parts = {}, {}
    for species, (items, X, y, groups, classes) in tables.items():
        train, test = next(split.split(X, y, groups))
        held_out[species] = test
        train_parts[species] = train

    # Модель вида учится только на обучающих частях каждого вида.
    columns = feature_slices()[feature_set]
    X_species = np.vstack([tables[s][1][train_parts[s]] for s in species_list])
    y_species = np.concatenate([[s] * len(train_parts[s]) for s in species_list])
    g_species = np.concatenate([[f"{s}/{g}" for g in tables[s][3][train_parts[s]]] for s in species_list])
    species_model = fit_search("svm", X_species[:, columns], y_species, g_species)

    ripeness_models = {}
    for species in species_list:
        items, X, y, groups, classes = tables[species]
        train = train_parts[species]
        ripeness_models[species] = fit_search("svm", X[train][:, columns], y[train], groups[train])

    truth_species, truth_stage, pred_species, pred_stage = [], [], [], []
    for species in species_list:
        items, X, y, groups, classes = tables[species]
        test = held_out[species]
        guessed = species_model.predict(X[test][:, columns])
        for row, guess, stage in zip(X[test], guessed, y[test]):
            pred_species.append(guess)
            pred_stage.append(ripeness_models[guess].predict(row[columns].reshape(1, -1))[0])
            truth_species.append(species)
            truth_stage.append(stage)
    truth_species, pred_species = np.array(truth_species), np.array(pred_species)
    truth_stage, pred_stage = np.array(truth_stage), np.array(pred_stage)
    both = (truth_species == pred_species) & (truth_stage == pred_stage)

    for species in species_list:
        mask = truth_species == species
        rows.append({
            "species": SPECIES_NAMES_RU[species],
            "test_images": int(mask.sum()),
            "species_accuracy": round(float((pred_species[mask] == species).mean()), 4),
            "stage_accuracy_if_species_correct": round(float(
                (pred_stage[mask & (pred_species == species)] == truth_stage[mask & (pred_species == species)]).mean()), 4),
            "species_and_stage_accuracy": round(float(both[mask].mean()), 4),
        })
    rows.append({
        "species": "Все виды",
        "test_images": len(truth_species),
        "species_accuracy": round(float((pred_species == truth_species).mean()), 4),
        "stage_accuracy_if_species_correct": round(float(
            (pred_stage == truth_stage)[pred_species == truth_species].mean()), 4),
        "species_and_stage_accuracy": round(float(both.mean()), 4),
    })
    write_csv(out / "end_to_end.csv", rows)
    for row in rows:
        print(" ", row)


def main():
    species_list = available_species()
    if len(species_list) < 2:
        raise SystemExit("Для распознавания вида нужны наборы хотя бы двух видов.")
    out = RESULTS_DIR / "species"
    out.mkdir(parents=True, exist_ok=True)

    items, X, y, groups = load_species_table(species_list)
    classes = list(species_list)
    folds = make_folds(y, groups)
    print("Снимков по видам:", class_counts(items), f"| групп: {len(set(groups))}")

    rows, predictions = [], {}
    for name in ("knn", "svm"):
        for feature_set in (COLOR_ONLY, ALL_FEATURES):
            values, _ = cross_validate(name, feature_set, X, y, groups, folds)
            predictions[f"{name}:{feature_set}"] = values
            metrics = summarize(y, values, folds, classes)
            rows.append({"method": CLASSIFIER_TITLES[name], "features": FEATURE_TITLES[feature_set],
                         **{k: round(v, 4) for k, v in metrics.items()}})
            print(f"  {CLASSIFIER_TITLES[name]:5s} {FEATURE_TITLES[feature_set]:26s} "
                  f"accuracy {metrics['accuracy']:.3f}  F1 {metrics['f1_macro']:.3f}", flush=True)
    for feature_set in ("texture", "shape"):
        values, _ = cross_validate("svm", feature_set, X, y, groups, folds)
        metrics = summarize(y, values, folds, classes)
        rows.append({"method": "SVM", "features": FEATURE_TITLES[feature_set],
                     **{k: round(v, 4) for k, v in metrics.items()}})
    write_csv(out / "metrics_methods.csv", rows)

    per_class = []
    for key, title in ((f"svm:{COLOR_ONLY}", "SVM, только цвет"), (f"svm:{ALL_FEATURES}", "SVM, цвет + текстура + форма")):
        for row in per_class_rows(y, predictions[key], classes):
            per_class.append({"method": title, **{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}})
    write_csv(out / "metrics_per_class.csv", per_class)

    tests = []
    for a, b, title in ((f"svm:{COLOR_ONLY}", f"svm:{ALL_FEATURES}", "SVM: цвет и все признаки"),
                        (f"knn:{COLOR_ONLY}", f"knn:{ALL_FEATURES}", "kNN: цвет и все признаки")):
        p, a_only, b_only = mcnemar_p(y, predictions[a], predictions[b])
        tests.append({"comparison": title, "only_first_correct": a_only, "only_second_correct": b_only, "p_value": round(p, 4)})
    write_csv(out / "mcnemar.csv", tests)

    confusion_grid({
        "SVM, только цвет": confusion_matrix(y, predictions[f"svm:{COLOR_ONLY}"], labels=classes),
        "SVM, все признаки": confusion_matrix(y, predictions[f"svm:{ALL_FEATURES}"], labels=classes),
    }, classes, out / "confusion_matrices.png")
    ordered = sorted(rows, key=lambda r: -r["f1_macro"])
    horizontal_bars([f"{r['method']}, {r['features']}" for r in ordered], [r["f1_macro"] for r in ordered], None,
                    out / "methods_f1.png", "Распознавание вида плода", "Macro-F1, кросс-валидация по группам")

    best_feature_set = max((COLOR_ONLY, ALL_FEATURES),
                           key=lambda f: summarize(y, predictions[f"svm:{f}"], folds, classes)["f1_macro"])
    print("Цепочка «вид, затем стадия» на отложенных снимках:")
    end_to_end(species_list, best_feature_set, out)

    summary = {
        "species": classes,
        "unique_files": len(items),
        "groups": len(set(groups)),
        "class_counts": class_counts(items),
        "folds": len(folds),
        "best_feature_set": best_feature_set,
        "cap_per_species": SPECIES_CAP,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты: {out}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
