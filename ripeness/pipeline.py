"""Общая цепочка обработки: кадр, маска, признаки, вид плода, стадия зрелости.

Эти функции вызываются и при обучении, и в приложении, и на видео. Раньше признаки
считались отдельно в трёх файлах и расходились между собой; теперь код один.

Распознавание идёт в два шага: сначала модель вида (томат, банан, ...), затем модель
зрелости именно этого вида. У разных видов один и тот же цвет значит разное: зелёный
банан незрелый, а жёлтый спелый, тогда как жёлтый томат ещё дозревает.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES, MODELS_DIR, SPECIES, WORK_SIZE
from .features import extract_features
from .io_utils import resize_max_side
from .segmentation import _border_pixels, expand_box, locate_objects, segment_fruit
from .thresholds import classify_by_thresholds, color_shares

# Фон считается однотонным и светлым, если медиана насыщенности края кадра ниже этого значения.
PLAIN_BACKGROUND_SATURATION = 60
MIN_OBJECT_FRACTION = 0.03
# Если цветных пикселей в маске меньше этой доли, в кадре нет плода: пустой стол, бумага, темнота.
MIN_COLORED_SHARE = 0.25


def has_plain_background(bgr):
    """Проверяет, что край кадра ненасыщенный: белый, серый фон или лист бумаги."""
    hsv = cv2.cvtColor(resize_max_side(bgr, 128), cv2.COLOR_BGR2HSV)
    border = _border_pixels(hsv)
    return float(np.median(border[:, 1])) < PLAIN_BACKGROUND_SATURATION


def is_fruit_like(image, mask):
    """Проверяет, что в маске есть цветная область. Иначе классификатору нечего оценивать."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pixels = hsv[mask > 0]
    if pixels.size == 0:
        return False
    return float(((pixels[:, 1] >= 40) & (pixels[:, 2] >= 40)).mean()) >= MIN_COLORED_SHARE


def frame_object(bgr):
    """Находит рамку плода, если на снимке однотонный фон, иначе возвращает весь кадр.

    Метод сегментации считает, что плод около центра и занимает большую часть
    кадра. Кадрирование делает это верным и для снимков с большим пустым полем.
    """
    height, width = bgr.shape[:2]
    whole = (0, 0, width, height)
    if not has_plain_background(bgr):
        return whole
    boxes = locate_objects(bgr, max_objects=1, min_area=MIN_OBJECT_FRACTION)
    return expand_box(boxes[0], bgr.shape) if boxes else whole


def object_features(bgr):
    """Изображение плода в признаки. Возвращает (признаки, рабочее изображение, маска)."""
    image = resize_max_side(bgr, WORK_SIZE)
    mask = segment_fruit(image)
    return extract_features(image, mask), image, mask


def image_features(bgr):
    """Признаки целого снимка: сначала кадрирование, затем сегментация плода."""
    x, y, w, h = frame_object(bgr)
    return object_features(bgr[y:y + h, x:x + w])


class FruitPredictor:
    """Модель вида и модели зрелости по видам, загруженные из папки models/."""

    def __init__(self, species_model, ripeness_models):
        self.species_model = species_model
        self.ripeness_models = ripeness_models

    @property
    def species(self):
        return [s for s in SPECIES if s in self.ripeness_models]

    @classmethod
    def load(cls, folder=MODELS_DIR):
        from .models import RipenessModel

        folder = Path(folder)
        ripeness = {s: RipenessModel.load(folder / f"ripeness_{s}.pkl")
                    for s in SPECIES if (folder / f"ripeness_{s}.pkl").exists()}
        species_path = folder / "species.pkl"
        species_model = RipenessModel.load(species_path) if species_path.exists() else None
        return cls(species_model, ripeness) if ripeness else None

    def species_proba(self, features):
        if self.species_model is None or len(self.species) == 1:
            return {self.species[0]: 1.0}
        probabilities = self.species_model.predict_proba(features)
        return {s: probabilities.get(s, 0.0) for s in self.species}


@dataclass
class Prediction:
    species: str
    species_confidence: float
    species_probabilities: dict
    species_forced: bool
    label: str
    confidence: float
    probabilities: dict
    threshold_label: str
    shares: tuple
    box: tuple
    found: bool
    image: np.ndarray = field(repr=False)
    mask: np.ndarray = field(repr=False)


def classify_features(features, image, mask, predictor, species=None):
    """Вид и стадия по уже посчитанным признакам. species задаёт вид вручную."""
    species_probabilities = predictor.species_proba(features)
    forced = species is not None
    if species is None:
        species = max(species_probabilities, key=species_probabilities.get)
    model = predictor.ripeness_models[species]
    probabilities = model.predict_proba(features)
    probabilities = {c: probabilities.get(c, 0.0) for c in CLASSES if c in model.classes}
    label = max(probabilities, key=probabilities.get)
    return species_probabilities, forced, species, label, probabilities, model.classes


def predict_region(bgr, box, predictor, species=None):
    """Классифицирует область кадра. box задаётся в координатах исходного кадра."""
    x, y, w, h = box
    features, image, mask = object_features(bgr[y:y + h, x:x + w])
    species_probabilities, forced, species, label, probabilities, classes = classify_features(
        features, image, mask, predictor, species)
    return Prediction(
        species=species,
        species_confidence=species_probabilities.get(species, 0.0),
        species_probabilities=species_probabilities,
        species_forced=forced,
        label=label,
        confidence=probabilities[label],
        probabilities=probabilities,
        threshold_label=classify_by_thresholds(image, mask, species, classes),
        shares=color_shares(image, mask, species),
        box=box,
        found=is_fruit_like(image, mask),
        image=image,
        mask=mask,
    )


def predict_image(bgr, predictor, species=None):
    """Полный анализ одного снимка с одним плодом."""
    return predict_region(bgr, frame_object(bgr), predictor, species)
