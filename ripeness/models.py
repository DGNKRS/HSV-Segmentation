"""Классификаторы, подбор гиперпараметров, сохранение и загрузка модели."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import feature_slices

CLASSIFIERS = ("knn", "svm", "random_forest")


def _feature_counts(size):
    """Варианты числа отбираемых признаков: длинный вектор содержит и слабые столбцы."""
    return [k for k in (15, 30, 60) if k < size] + ["all"]


def build_search(name, n_features, inner_splits=3, quick=False):
    """Создаёт GridSearchCV для классификатора.

    Признаки разного масштаба приводятся к общему: и kNN, и SVM зависят от расстояний.
    Отбор признаков стоит внутри конвейера и считается только на обучающих данных.
    """
    selector = SelectKBest(f_classif, k="all")
    if name == "knn":
        model = KNeighborsClassifier(weights="distance")
        grid = {"clf__n_neighbors": [3, 5, 9, 15], "select__k": _feature_counts(n_features)}
        if quick:
            grid = {"clf__n_neighbors": [5, 9], "select__k": ["all"]}
    elif name == "svm":
        model = SVC(kernel="rbf", class_weight="balanced", random_state=42)
        grid = {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.003], "select__k": _feature_counts(n_features)}
        if quick:
            grid = {"clf__C": [10], "clf__gamma": ["scale"], "select__k": ["all"]}
    elif name == "random_forest":
        # Классификатор из первой версии проекта: глубина ограничена ради размера файла.
        model = RandomForestClassifier(n_estimators=200, max_depth=16, class_weight="balanced_subsample",
                                       random_state=42, n_jobs=-1)
        grid = {"select__k": ["all"]}
    else:
        raise ValueError(f"Неизвестный классификатор: {name}")
    pipeline = Pipeline([("scale", StandardScaler()), ("select", selector), ("clf", model)])
    return GridSearchCV(
        pipeline, grid, scoring="f1_macro",
        cv=StratifiedGroupKFold(inner_splits, shuffle=True, random_state=7),
        n_jobs=-1, refit=True,
    )


def with_probabilities(best_pipeline, X, y):
    """SVM выдаёт расстояние до границы. Калибровка переводит его в вероятность класса."""
    if not isinstance(best_pipeline.named_steps["clf"], SVC):
        return best_pipeline
    calibrated = CalibratedClassifierCV(
        best_pipeline.named_steps["clf"], ensemble=False,
        cv=StratifiedKFold(3, shuffle=True, random_state=42))
    return Pipeline([
        ("scale", best_pipeline.named_steps["scale"]),
        ("select", best_pipeline.named_steps["select"]),
        ("clf", calibrated),
    ]).fit(X, y)


class RipenessModel:
    """Обученный классификатор вместе с описанием его признаков и классов."""

    def __init__(self, estimator, feature_set, classes, info=None):
        self.estimator = estimator
        self.feature_set = feature_set
        self.classes = list(classes)
        self.info = info or {}
        self.columns = feature_slices()[feature_set]

    def predict_proba(self, features):
        """Вероятности классов для одного вектора признаков."""
        row = np.asarray(features, dtype=np.float32)[self.columns].reshape(1, -1)
        values = self.estimator.predict_proba(row)[0]
        return {str(c): float(v) for c, v in zip(self.estimator.classes_, values)}

    def predict_many(self, matrix):
        return self.estimator.predict(np.asarray(matrix)[:, self.columns])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)
