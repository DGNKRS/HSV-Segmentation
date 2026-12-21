"""Общие части экспериментов: таблицы признаков с кэшем и кросс-валидация по группам."""
import hashlib
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from .config import CACHE_DIR
from .corruptions import apply_condition, random_augmentation
from .features import FEATURE_SIZE, feature_slices
from .io_utils import read_image
from .models import build_search
from .pipeline import image_features
from .thresholds import classify_by_thresholds

# При изменении признаков или сегментации номер меняется, и старый кэш не используется.
FEATURE_VERSION = 5


def _seed_for(path, condition):
    digest = hashlib.md5(f"{path}|{condition}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def _one_row(path, condition, species, classes):
    image = read_image(path)
    rng = np.random.default_rng(_seed_for(path.name, condition))
    if condition.startswith("augment"):
        image = random_augmentation(image, rng)
    else:
        image = apply_condition(image, condition, rng)
    features, work, mask = image_features(image)
    threshold = classify_by_thresholds(work, mask, species, classes) if species else ""
    return features, threshold


def feature_table(items, condition="clean", species=None, classes=None):
    """Признаки и решения ручных порогов вида species. Результат кэшируется на диске.

    Без species пороги не считаются: так строится таблица для модели вида плода.
    """
    names = "|".join(f"{item.path}:{item.path.stat().st_mtime_ns}" for item in items)
    signature = f"{FEATURE_VERSION}|{condition}|{species}|{classes}|{names}"
    key = hashlib.md5(signature.encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"features_{condition}_{key}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return data["X"], data["thresholds"]

    rows = Parallel(n_jobs=-1, batch_size=16)(
        delayed(_one_row)(item.path, condition, species, classes) for item in items)
    matrix = np.array([r[0] for r in rows], dtype=np.float32).reshape(-1, FEATURE_SIZE)
    decisions = np.array([r[1] for r in rows])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=matrix, thresholds=decisions)
    return matrix, decisions


def make_folds(labels, groups, n_splits=5, seed=42):
    """Разбиение: классы примерно поровну, группа целиком в одной части."""
    n_splits = min(n_splits, min(len(set(groups[labels == c])) for c in np.unique(labels)))
    if n_splits < 2:
        raise ValueError("Для кросс-валидации в каждом классе нужно хотя бы 2 разных плода или снимка.")
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def fit_search(name, X, y, groups, quick=False):
    """Подбор гиперпараметров на обучающих данных с разбиением по группам."""
    inner = min(3, min(len(set(groups[y == c])) for c in np.unique(y)))
    search = build_search(name, X.shape[1], inner_splits=max(2, inner), quick=quick)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        search.fit(X, y, groups=groups)
    return search


def cross_validate(name, feature_set, X, y, groups, folds, X_train_extra=None, quick=False):
    """Вложенная кросс-валидация. Возвращает предсказания и выбранные параметры по фолдам.

    Тестовая часть не участвует ни в подборе параметров, ни в отборе признаков,
    поэтому оценка не завышена. X_train_extra добавляет аугментированные копии
    обучающих снимков (y и groups при этом повторяются).
    """
    columns = feature_slices()[feature_set]
    predictions = np.empty(len(y), dtype=object)
    params = []
    for train, test in folds:
        X_fit, y_fit, g_fit = X[train][:, columns], y[train], groups[train]
        if X_train_extra is not None:
            extra = np.vstack([copy[train][:, columns] for copy in X_train_extra])
            X_fit = np.vstack([X_fit, extra])
            y_fit = np.concatenate([y_fit] * (len(X_train_extra) + 1))
            g_fit = np.concatenate([g_fit] * (len(X_train_extra) + 1))
        search = fit_search(name, X_fit, y_fit, g_fit, quick=quick)
        predictions[test] = search.predict(X[test][:, columns])
        params.append(search.best_params_)
    return predictions.astype(str), params


def summarize(y, predictions, folds, classes):
    """Accuracy, средние по классам метрики и разброс accuracy по фолдам."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, labels=classes, average="macro", zero_division=0)
    per_fold = [accuracy_score(y[test], predictions[test]) for _, test in folds]
    return {
        "accuracy": accuracy_score(y, predictions),
        "accuracy_std": float(np.std(per_fold)),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def per_class_rows(y, predictions, classes):
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=classes, zero_division=0)
    return [
        {"class": c, "precision": p, "recall": r, "f1": f, "support": int(s)}
        for c, p, r, f, s in zip(classes, precision, recall, f1, support)
    ]


def mcnemar_p(y, a, b):
    """Точный тест Макнемара: значимо ли различаются ошибки двух методов на одних снимках."""
    from scipy.stats import binomtest

    a_only = int(np.sum((a == y) & (b != y)))
    b_only = int(np.sum((a != y) & (b == y)))
    if a_only + b_only == 0:
        return 1.0, a_only, b_only
    return float(binomtest(a_only, a_only + b_only, 0.5).pvalue), a_only, b_only
