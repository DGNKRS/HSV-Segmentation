"""Переоценка первой версии проекта на наборе "Ripe & Unripe Fruits" (22 класса).

В наборе много копий снимков, в том числе одних и тех же файлов в разных классах.
Случайное разбиение кладёт копии и в обучение, и в тест, поэтому прежняя точность
была завышена. Скрипт показывает величину завышения и результат новых признаков.

Запуск: python evaluate_kaggle.py
"""
import csv
import json
import warnings

import cv2
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ripeness.config import CACHE_DIR, IMAGE_EXTENSIONS, KAGGLE_DATASET, RESULTS_DIR
from ripeness.dataset import load_dataset
from ripeness.experiments import feature_table
from ripeness.io_utils import read_image


def legacy_features(path):
    """Признаки первой версии проекта без изменений: порог S > 25 и контур."""
    image = read_image(path)
    if image is None:
        return None
    image = cv2.resize(image, (250, 250))
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
    _, thresh = cv2.threshold(hsv[:, :, 1], 25, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area, perimeter = cv2.contourArea(contour), cv2.arcLength(contour, True)
    if area < 100:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    hists = []
    for channel, bins, limit in ((0, 24, 180), (1, 16, 256), (2, 16, 256)):
        hist = cv2.calcHist([hsv], [channel], mask, [bins], [0, limit]).flatten()
        cv2.normalize(hist, hist)
        hists.append(hist)
    shape = [(4 * np.pi * area) / perimeter ** 2 if perimeter else 0.0, w / h if h else 0.0,
             area / hull_area if hull_area else 0.0]
    return np.concatenate(hists + [cv2.mean(hsv, mask=mask)[:3], shape, hu]).astype(np.float32)


def legacy_table(paths):
    """Признаки всех файлов, включая копии: так считала первая версия. С кэшем."""
    cache = CACHE_DIR / "kaggle_legacy.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return data["X"], data["keep"]
    rows = Parallel(n_jobs=-1, batch_size=32)(delayed(legacy_features)(p) for p in paths)
    keep = np.array([r is not None for r in rows])
    X = np.array([r for r in rows if r is not None])
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, X=X, keep=keep)
    return X, keep


def forest():
    return RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)


def evaluate(title, X, y, train, test, model):
    model.fit(X[train], y[train])
    predicted = model.predict(X[test])
    truth = y[test]
    ripeness_truth = [v.split(" ")[0] for v in truth]
    ripeness_pred = [v.split(" ")[0] for v in predicted]
    fruit_truth = [v.split(" ", 1)[1] for v in truth]
    fruit_pred = [v.split(" ", 1)[1] for v in predicted]
    row = {
        "experiment": title,
        "train": len(train),
        "test": len(test),
        "accuracy_22_classes": round(accuracy_score(truth, predicted), 4),
        "f1_macro_22_classes": round(f1_score(truth, predicted, average="macro"), 4),
        "accuracy_ripe_vs_unripe": round(accuracy_score(ripeness_truth, ripeness_pred), 4),
        "accuracy_fruit_type": round(accuracy_score(fruit_truth, fruit_pred), 4),
    }
    print(row, flush=True)
    return row


def main():
    # Все файлы как есть, включая копии.
    paths, labels = [], []
    for folder in sorted(p for p in KAGGLE_DATASET.iterdir() if p.is_dir()):
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(path)
                labels.append(folder.name)
    labels = np.array(labels)
    print(f"Файлов всего: {len(paths)}", flush=True)

    X_old, keep = legacy_table(paths)
    y_old = labels[keep]
    kept_paths = [p for p, k in zip(paths, keep) if k]

    rows = []
    # 1. Как считала первая версия: случайное разбиение без удаления копий.
    train, test = train_test_split(np.arange(len(y_old)), test_size=0.2, random_state=42)
    rows.append(evaluate("Первая версия: все файлы, случайное разбиение", X_old, y_old, train, test, forest()))

    # 2. Те же признаки и модель, но без копий и с разбиением по группам.
    info = load_dataset(KAGGLE_DATASET)
    items = info.items
    print(f"Уникальных: {len(items)}, копий: {info.exact_duplicates}, файлов с конфликтом меток: {info.label_conflicts}, "
          f"объединений похожих снимков: {info.near_duplicate_merges}", flush=True)
    y = np.array([item.label for item in items])
    groups = np.array([item.group for item in items])
    train, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, groups))

    index = {p: i for i, p in enumerate(kept_paths)}
    usable = np.array([item.path in index for item in items])
    positions = np.array([index.get(item.path, -1) for item in items])
    X_clean = X_old[positions[usable]]
    remap = np.cumsum(usable) - 1
    rows.append(evaluate("Первая версия: без копий, разбиение по группам", X_clean, y[usable],
                         remap[train[usable[train]]], remap[test[usable[test]]], forest()))

    # 3. Новые признаки и SVM на том же разбиении.
    X_new, _ = feature_table(items)
    rows.append(evaluate("Новые признаки, случайный лес: без копий, по группам", X_new, y, train, test, forest()))
    svm = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced", random_state=42))
    rows.append(evaluate("Новые признаки, SVM: без копий, по группам", X_new, y, train, test, svm))

    out = RESULTS_DIR / "kaggle"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "kaggle_honest.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps({
        "total_files": info.total_files,
        "unique_files": len(items),
        "groups": len(set(groups)),
        "exact_duplicates": info.exact_duplicates,
        "label_conflict_files": info.label_conflicts,
        "near_duplicate_merges": info.near_duplicate_merges,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты: {out}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
