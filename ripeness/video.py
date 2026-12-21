"""Обработка видео и потока с камеры: поиск плодов, классификация и сглаживание.

Режимы поиска плода:
- auto: плоды ищутся на всём кадре, нужен однотонный фон;
- box: плод держат в рамке по центру кадра, работает на любом фоне.

Решение по отдельному кадру дрожит из-за шума и бликов, поэтому вероятности каждого
плода сглаживаются экспоненциальным средним, а плоды сопровождаются между кадрами
по пересечению рамок. Сглаживаются и вид плода, и стадия; если сглаженный вид сменился,
вероятности стадий начинаются заново, ведь у другого вида другая модель зрелости.
При резкой смене содержимого рамки (плод заменили) накопленные вероятности
сбрасываются, иначе решение отставало бы от происходящего.
"""
import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import CLASS_NAMES_RU, SPECIES_NAMES_RU
from .pipeline import has_plain_background, predict_region
from .segmentation import expand_box, locate_objects

# Цвет рамки в BGR для каждой стадии.
CLASS_COLORS = {"unripe": (60, 170, 40), "turning": (30, 160, 240), "ripe": (50, 50, 220)}
SMOOTHING = 0.25   # вес нового кадра в сглаженной вероятности
CENTER_BOX_SIDE = 0.6
MATCH_IOU = 0.25
MAX_MISSED_FRAMES = 8
SCENE_CHANGE = 22.0  # средняя разница уменьшенных областей (0-255), при которой сцена считается новой


@dataclass
class Track:
    box: tuple
    species_probabilities: dict
    species: str
    probabilities: dict
    thumbnail: np.ndarray
    missed: int = 0
    frames: int = 1


@dataclass
class FrameResult:
    annotated: np.ndarray
    objects: list = field(default_factory=list)
    fps: float = 0.0
    mode: str = ""


def open_camera(index):
    """Открывает камеру. На Windows DirectShow стартует быстрее драйвера по умолчанию."""
    if sys.platform == "win32":
        capture = cv2.VideoCapture(int(index), cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(int(index))


def center_box(shape, side=CENTER_BOX_SIDE):
    """Квадратная рамка по центру кадра."""
    height, width = shape[:2]
    size = int(min(height, width) * side)
    return (width - size) // 2, (height - size) // 2, size, size


def region_thumbnail(frame, box):
    """Уменьшенная цветная копия области: шум усредняется, остаётся содержание кадра."""
    x, y, w, h = box
    return cv2.resize(frame[y:y + h, x:x + w], (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class VideoAnalyzer:
    """Хранит сопровождаемые плоды и обрабатывает кадры по одному."""

    def __init__(self, predictor, mode="auto", smoothing=True, process_width=640, species=None):
        self.predictor = predictor
        self.species = species  # вид, выбранный вручную; None означает распознавание
        self.mode = mode
        self.smoothing = smoothing
        self.process_width = process_width
        self.tracks = []
        self._fps = None

    def _find_boxes(self, frame):
        if self.mode == "box":
            return [center_box(frame.shape)], "рамка"
        if has_plain_background(frame):
            boxes = locate_objects(frame)
            if boxes:
                return [expand_box(box, frame.shape) for box in boxes], "авто"
        # Фон сложный или плод не найден: анализируется центр кадра.
        return [center_box(frame.shape)], "центр"

    def _update_track(self, frame, box, prediction):
        thumbnail = region_thumbnail(frame, box)
        best, best_iou = None, MATCH_IOU
        for track in self.tracks:
            overlap = box_iou(track.box, box)
            if overlap > best_iou:
                best, best_iou = track, overlap
        if best is not None and np.abs(best.thumbnail - thumbnail).mean() > SCENE_CHANGE:
            self.tracks.remove(best)
            best = None
        if best is None or not self.smoothing:
            track = Track(box, dict(prediction.species_probabilities), prediction.species,
                          dict(prediction.probabilities), thumbnail)
            self.tracks.append(track)
            return track
        for name, value in prediction.species_probabilities.items():
            best.species_probabilities[name] = (1 - SMOOTHING) * best.species_probabilities[name] + SMOOTHING * value
        species = self.species or max(best.species_probabilities, key=best.species_probabilities.get)
        if species != best.species or prediction.species != species:
            # Стадии считаются моделью другого вида: прежние вероятности к ним не относятся.
            best.species = species
            best.probabilities = dict(prediction.probabilities) if prediction.species == species else {}
        else:
            for name, value in prediction.probabilities.items():
                best.probabilities[name] = (1 - SMOOTHING) * best.probabilities[name] + SMOOTHING * value
        best.box, best.thumbnail = box, thumbnail
        best.frames += 1
        return best

    def process(self, frame):
        start = time.perf_counter()
        if frame.shape[1] > self.process_width:
            scale = self.process_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        boxes, mode = self._find_boxes(frame)
        for track in self.tracks:
            track.missed += 1
        if not self.smoothing:
            self.tracks = []

        objects = []
        canvas = frame.copy()
        for box in boxes:
            prediction = predict_region(frame, box, self.predictor, self.species)
            if not prediction.found:
                continue
            track = self._update_track(frame, box, prediction)
            if not track.probabilities:
                # Сглаженный вид сменился на этом кадре: стадия этого вида ещё не посчитана.
                prediction = predict_region(frame, box, self.predictor, track.species)
                track.probabilities = dict(prediction.probabilities)
            track.missed = 0
            label = max(track.probabilities, key=track.probabilities.get)
            confidence = track.probabilities[label]
            objects.append({"species": track.species, "label": label, "confidence": confidence, "box": box,
                            "raw_label": prediction.label, "raw_species": prediction.species})
            self._draw(canvas, box, prediction, track.species, label, confidence)
        self.tracks = [t for t in self.tracks if t.missed <= MAX_MISSED_FRAMES]

        elapsed = time.perf_counter() - start
        current = 1.0 / max(elapsed, 1e-6)
        self._fps = current if self._fps is None else 0.9 * self._fps + 0.1 * current
        if self.mode == "box":
            x, y, w, h = center_box(frame.shape)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (240, 240, 240), 1, cv2.LINE_AA)
        status = f"{self._fps:.0f} FPS | {mode}" + ("" if objects else " | плод не найден")
        size = label_size(canvas)
        put_label(canvas, status, (6, canvas.shape[0] - 2 * size), (40, 40, 40), size=size)
        return FrameResult(canvas, objects, self._fps, mode)

    @staticmethod
    def _draw(canvas, box, prediction, species, label, confidence):
        x, y, w, h = box
        color = CLASS_COLORS.get(label, (200, 200, 200))
        # Контур маски переводится из рабочего размера в координаты кадра.
        mask = cv2.resize(prediction.mask, (w, h), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2, cv2.LINE_AA, offset=(x, y))
        text = f"{SPECIES_NAMES_RU.get(species, species)}: {CLASS_NAMES_RU.get(label, label).lower()} {confidence * 100:.0f}%"
        size = label_size(canvas)
        put_label(canvas, text, (x, max(0, y - int(1.6 * size))), color, size=size)


# Шрифт Hershey в OpenCV не содержит кириллицы, поэтому подпись рисуется через Pillow.
_font_cache = {}


def _font(size):
    from PIL import ImageFont

    if size not in _font_cache:
        for name in ("arial.ttf", "DejaVuSans.ttf"):
            try:
                _font_cache[size] = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        else:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


def label_size(canvas):
    """Размер шрифта зависит от кадра, чтобы подпись не закрывала маленькое видео."""
    return max(10, canvas.shape[0] // 26)


def put_label(canvas, text, origin, background, size=18):
    """Подпись на цветной плашке. Перерисовывается только небольшая область кадра."""
    from PIL import Image, ImageDraw

    font = _font(size)
    left, top, right, bottom = font.getbbox(text)
    width, height = right - left + 12, bottom - top + 10
    x = int(np.clip(origin[0], 0, max(0, canvas.shape[1] - width)))
    y = int(np.clip(origin[1], 0, max(0, canvas.shape[0] - height)))
    width = min(width, canvas.shape[1] - x)
    height = min(height, canvas.shape[0] - y)
    if width <= 0 or height <= 0:
        return
    patch = Image.new("RGB", (width, height), tuple(int(c) for c in background[::-1]))
    ImageDraw.Draw(patch).text((6 - left, 5 - top), text, font=font, fill=(255, 255, 255))
    canvas[y:y + height, x:x + width] = np.array(patch)[..., ::-1]
