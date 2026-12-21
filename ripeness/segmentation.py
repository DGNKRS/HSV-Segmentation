"""Сегментация плода в HSV.

Исходный метод проекта (порог S > 25) плохо работает на цветном фоне: насыщенными
оказываются и листья, и стол. Основным стал метод обратной проекции гистограммы.
Все варианты сравниваются по IoU с эталонными масками в evaluate_segmentation.py.
"""
import cv2
import numpy as np

from .config import WORK_SIZE
from .io_utils import resize_max_side

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
MIN_AREA_FRACTION = 0.01
HIST_BINS = (24, 16)


def clean_mask(mask):
    """Морфология: открытие убирает мелкий шум, закрытие заделывает щели."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=2)


def fill_holes(mask):
    """Заливает внутренние дыры: блики и плодоножка не должны резать объект."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def select_central_component(mask):
    """Оставляет компоненту с наибольшей площадью с учётом близости к центру кадра."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    h, w = mask.shape
    center = np.array([w / 2, h / 2])
    diagonal = np.hypot(w, h)
    best, best_score = 0, -1.0
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_AREA_FRACTION * h * w:
            continue
        offset = np.linalg.norm(centroids[i] - center) / diagonal
        score = area * (1.0 - offset)
        if score > best_score:
            best, best_score = i, score
    if best == 0:
        return np.zeros_like(mask)
    return np.uint8(labels == best) * 255


def _border_pixels(image):
    h, w = image.shape[:2]
    b = max(2, min(h, w) // 16)
    channels = image.shape[2]
    return np.vstack([
        image[:b].reshape(-1, channels),
        image[-b:].reshape(-1, channels),
        image[:, :b].reshape(-1, channels),
        image[:, -b:].reshape(-1, channels),
    ])


def _color_histogram(hsv, mask):
    """Нормированная гистограмма H-S. Единица в каждой ячейке исключает деление на ноль."""
    hist = cv2.calcHist([hsv], [0, 1], mask, HIST_BINS, [0, 180, 0, 256]).astype(np.float32) + 1.0
    return hist / hist.sum()


def saturation_fixed(bgr, threshold=25):
    """Исходный метод проекта: постоянный порог по каналу насыщенности."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    _, mask = cv2.threshold(hsv[..., 1], threshold, 255, cv2.THRESH_BINARY)
    return clean_mask(mask)


def saturation_otsu(bgr):
    """Порог насыщенности подбирается для каждого кадра методом Оцу."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    _, mask = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return clean_mask(mask)


def background_distance(bgr):
    """Карта отличия от фона в HSV: цвет фона берётся как медиана по краю кадра.

    Оттенок сравнивается по кругу (красный лежит и около 0, и около 180) и
    учитывается с весом насыщенности: у серых пикселей оттенок случаен.
    Яркость взята с малым весом, чтобы тень не считалась объектом.
    """
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV).astype(np.float32)
    bg = np.median(_border_pixels(hsv), axis=0)
    dh = np.abs(hsv[..., 0] - bg[0])
    dh = np.minimum(dh, 180 - dh) / 90.0
    saturation = np.maximum(hsv[..., 1], bg[1]) / 255.0
    ds = np.abs(hsv[..., 1] - bg[1]) / 255.0
    dv = np.abs(hsv[..., 2] - bg[2]) / 255.0
    distance = np.sqrt((dh * saturation * 1.5) ** 2 + ds ** 2 + (0.35 * dv) ** 2)
    return np.uint8(np.clip(distance * 255, 0, 255))


def hsv_background(bgr):
    """Порог Оцу по отличию от цвета края кадра. Нужен для поиска плодов на всём кадре."""
    distance = background_distance(bgr)
    _, mask = cv2.threshold(distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return clean_mask(mask)


def center_ellipse(bgr):
    """Простейшая опорная маска без анализа изображения: эллипс в центре кадра."""
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.42), int(h * 0.42)), 0, 0, 360, 255, -1)
    return mask


def hsv_backprojection(bgr, iterations=1):
    """Основной метод: обратная проекция гистограммы оттенок-насыщенность.

    Предположение одно: плод находится около центра кадра. Центральный эллипс
    даёт первую оценку цветов плода, остальная часть кадра даёт цвета фона.
    Для каждого пикселя считается логарифм отношения правдоподобий двух гистограмм
    и к нему прибавляется пространственный приоритет центра. Порог адаптируется к
    каждому кадру, поэтому не нужно подбирать постоянные значения H и S.
    """
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    mask = center_ellipse(bgr)

    yy, xx = np.mgrid[0:h, 0:w]
    distance2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    prior = 1.0 - 1.6 * distance2

    hue_index = hsv[..., 0].astype(np.int32) * HIST_BINS[0] // 180
    sat_index = hsv[..., 1].astype(np.int32) * HIST_BINS[1] // 256
    for _ in range(iterations):
        fruit = _color_histogram(hsv, mask)
        background = _color_histogram(hsv, 255 - mask)
        ratio = np.log(fruit[hue_index, sat_index] / background[hue_index, sat_index])
        ratio = cv2.GaussianBlur(ratio.astype(np.float32), (0, 0), 2)
        mask = clean_mask(np.uint8(ratio + prior > 0) * 255)
    return mask


def grabcut_refine(bgr, mask, iterations=3):
    """Уточняет готовую маску алгоритмом GrabCut. Намного медленнее остальных методов."""
    if mask.max() == 0:
        return mask
    inner = cv2.erode(mask, KERNEL, iterations=3)
    outer = cv2.dilate(mask, KERNEL, iterations=4)
    state = np.full(mask.shape, cv2.GC_PR_BGD, np.uint8)
    state[outer == 0] = cv2.GC_BGD
    state[mask > 0] = cv2.GC_PR_FGD
    state[inner > 0] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, state, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    return np.uint8((state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD)) * 255


METHODS = {
    "fixed_s25": saturation_fixed,
    "otsu_s": saturation_otsu,
    "hsv_background": hsv_background,
    "hsv_backprojection": hsv_backprojection,
    "center_ellipse": center_ellipse,
}
DEFAULT_METHOD = "hsv_backprojection"


def segment_fruit(bgr, method=DEFAULT_METHOD, refine=False):
    """Маска одного плода. Возвращает маску того же размера, что и вход."""
    mask = fill_holes(select_central_component(METHODS[method](bgr)))
    if refine:
        mask = fill_holes(select_central_component(grabcut_refine(bgr, mask)))
    if mask.max() == 0:
        # Сегментация не нашла объект: классификатор всё равно получит центр кадра.
        mask = center_ellipse(bgr)
    return mask


def locate_objects(frame, max_objects=5, min_area=0.015, max_area=0.85):
    """Ищет плоды на всём кадре. Возвращает рамки (x, y, w, h) от крупных к мелким.

    Работает, когда фон занимает край кадра и отличается от плодов по цвету: стол,
    лист бумаги, поднос. На листве поиск ненадёжен, для такой съёмки есть режим рамки.
    """
    small = resize_max_side(frame, WORK_SIZE)
    scale = frame.shape[1] / small.shape[1]
    mask = fill_holes(hsv_background(small))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area_total = small.shape[0] * small.shape[1]
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if not min_area <= area / area_total <= max_area:
            continue
        boxes.append((area, tuple(int(round(v * scale)) for v in (x, y, w, h))))
    boxes.sort(key=lambda item: -item[0])
    return [box for _, box in boxes[:max_objects]]


def expand_box(box, shape, margin=0.12):
    """Расширяет рамку на долю её размера, не выходя за границы кадра."""
    x, y, w, h = box
    height, width = shape[:2]
    pad_x, pad_y = int(w * margin), int(h * margin)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(width, x + w + pad_x), min(height, y + h + pad_y)
    return x0, y0, x1 - x0, y1 - y0


def iou(a, b):
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0
