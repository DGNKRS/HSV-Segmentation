"""Признаки плода: цвет, текстура и форма.

Вектор собирается из трёх блоков, чтобы можно было сравнивать «только цвет»
и «цвет + текстура + форма». Положение блоков возвращает feature_slices().
"""
import cv2
import numpy as np

from .config import TEXTURE_SIZE

H_BINS, S_BINS, V_BINS = 24, 16, 16
# Красный цвет в OpenCV лежит по обе стороны границы 0/180. Сдвиг оттенка собирает
# его в одну область: иначе гистограмма делит красный на две несвязанные части.
HUE_SHIFT = 15

GLCM_LEVELS = 16
# Сдвиги соседних пикселей для GLCM: 0, 45, 90 и 135 градусов.
GLCM_OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1))

COLOR_SIZE = H_BINS + S_BINS + V_BINS + 6
TEXTURE_FEATURE_SIZE = 10 + 10 + 10 + 3
SHAPE_SIZE = 5 + 7
FEATURE_SIZE = COLOR_SIZE + TEXTURE_FEATURE_SIZE + SHAPE_SIZE


def glare_free(hsv, mask):
    """Убирает блики из маски: это отражение лампы, а не цвет кожицы."""
    glare = (hsv[..., 2] > 240) & (hsv[..., 1] < 40)
    cleaned = mask.copy()
    cleaned[glare] = 0
    # Если блик занял почти всё, лучше оставить исходную маску, чем пустую.
    return cleaned if cv2.countNonZero(cleaned) > 0.2 * max(1, cv2.countNonZero(mask)) else mask


def color_features(bgr, mask):
    """Гистограммы H, S, V внутри маски, средние значения и СКО каналов."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    usable = glare_free(hsv, mask)
    hsv[..., 0] = (hsv[..., 0].astype(np.int32) + HUE_SHIFT) % 180
    parts = []
    for channel, bins, limit in ((0, H_BINS, 180), (1, S_BINS, 256), (2, V_BINS, 256)):
        hist = cv2.calcHist([hsv], [channel], usable, [bins], [0, limit]).ravel()
        parts.append(hist / max(hist.sum(), 1.0))
    mean, std = cv2.meanStdDev(hsv, mask=usable)
    scale = np.array([180.0, 255.0, 255.0])
    parts.append((mean.ravel() / scale).astype(np.float32))
    parts.append((std.ravel() / scale).astype(np.float32))
    return np.concatenate(parts)


def _uniform_lbp_table():
    """Таблица LBP riu2: равномерные коды по числу единиц, все остальные в один бин."""
    table = np.full(256, 9, dtype=np.uint8)
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            table[code] = sum(bits)
    return table


LBP_TABLE = _uniform_lbp_table()
LBP_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


def lbp_histogram(gray, mask, radius):
    """Гистограмма LBP. Устойчива к изменению яркости и повороту, 10 значений."""
    r = radius
    height, width = gray.shape
    center = gray[r:height - r, r:width - r]
    code = np.zeros_like(center, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(LBP_OFFSETS):
        neighbor = gray[r + dy * r:height - r + dy * r, r + dx * r:width - r + dx * r]
        code |= np.uint8(neighbor >= center) << bit
    values = LBP_TABLE[code][mask[r:height - r, r:width - r] > 0]
    hist = np.bincount(values, minlength=10).astype(np.float32)
    return hist / max(hist.sum(), 1.0)


def glcm_features(gray, mask):
    """Признаки матрицы совместной встречаемости яркостей (GLCM) по четырём углам."""
    low, high = np.percentile(gray[mask > 0], (1, 99))
    span = max(float(high - low), 1.0)
    quantized = np.clip((gray.astype(np.float32) - low) / span * GLCM_LEVELS, 0, GLCM_LEVELS - 1).astype(np.int32)
    i, j = np.mgrid[0:GLCM_LEVELS, 0:GLCM_LEVELS]
    rows = []
    for dy, dx in GLCM_OFFSETS:
        y0, y1 = 0, gray.shape[0] - dy
        x0, x1 = max(0, -dx), gray.shape[1] - max(0, dx)
        a, b = quantized[y0:y1, x0:x1], quantized[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        valid = (mask[y0:y1, x0:x1] > 0) & (mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx] > 0)
        glcm = np.bincount(a[valid] * GLCM_LEVELS + b[valid], minlength=GLCM_LEVELS ** 2)
        glcm = glcm.reshape(GLCM_LEVELS, GLCM_LEVELS).astype(np.float64)
        glcm /= max(glcm.sum(), 1.0)
        mean_i, mean_j = (i * glcm).sum(), (j * glcm).sum()
        std_i = np.sqrt((((i - mean_i) ** 2) * glcm).sum())
        std_j = np.sqrt((((j - mean_j) ** 2) * glcm).sum())
        correlation = ((i - mean_i) * (j - mean_j) * glcm).sum() / max(std_i * std_j, 1e-6)
        rows.append((
            (((i - j) ** 2) * glcm).sum() / GLCM_LEVELS ** 2,         # контраст
            (glcm / (1.0 + np.abs(i - j))).sum(),                     # однородность
            (glcm ** 2).sum(),                                        # энергия
            correlation,
            -(glcm[glcm > 0] * np.log2(glcm[glcm > 0])).sum() / 8.0,  # энтропия
        ))
    rows = np.array(rows, dtype=np.float32)
    return np.concatenate([rows.mean(axis=0), rows.max(axis=0) - rows.min(axis=0)])


def texture_features(bgr, mask):
    """Текстура области плода: LBP двух радиусов, GLCM и резкость границ."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect(mask)
    size = (TEXTURE_SIZE, TEXTURE_SIZE)
    gray = cv2.resize(gray[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA)
    region = cv2.resize(mask[y:y + h, x:x + w], size, interpolation=cv2.INTER_NEAREST)
    # Край маски смешан с фоном, поэтому текстура считается чуть глубже контура.
    region = cv2.erode(region, np.ones((5, 5), np.uint8))
    if cv2.countNonZero(region) < 32:
        region = np.full((TEXTURE_SIZE, TEXTURE_SIZE), 255, np.uint8)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)[region > 0]
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)[region > 0]
    edges = np.array([gradient.mean() / 255.0, gradient.std() / 255.0, laplacian.std() / 255.0], dtype=np.float32)
    return np.concatenate([
        lbp_histogram(gray, region, 1),
        lbp_histogram(gray, region, 2),
        glcm_features(gray, region),
        edges,
    ])


def shape_features(mask):
    """Форма контура: округлость, вытянутость, сплошность, заполнение и моменты Ху."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros(SHAPE_SIZE, dtype=np.float32)
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4 * np.pi * area / perimeter ** 2 if perimeter > 0 else 0.0
    # Рамка минимальной площади не зависит от поворота плода.
    _, (side_a, side_b), _ = cv2.minAreaRect(contour)
    long_side, short_side = max(side_a, side_b), min(side_a, side_b)
    elongation = short_side / long_side if long_side > 0 else 0.0
    extent = area / (side_a * side_b) if side_a * side_b > 0 else 0.0
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area > 0 else 0.0
    area_fraction = area / mask.size
    hu = cv2.HuMoments(cv2.moments(contour)).ravel()
    # Логарифм выравнивает порядки величин моментов Ху.
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10) / 10.0
    return np.concatenate([[circularity, elongation, extent, solidity, area_fraction], hu]).astype(np.float32)


def extract_features(bgr, mask):
    """Полный вектор признаков плода, заданного маской."""
    return np.concatenate([
        color_features(bgr, mask),
        texture_features(bgr, mask),
        shape_features(mask),
    ]).astype(np.float32)


def feature_slices():
    """Индексы столбцов каждого блока признаков."""
    color = np.arange(0, COLOR_SIZE)
    texture = np.arange(COLOR_SIZE, COLOR_SIZE + TEXTURE_FEATURE_SIZE)
    shape = np.arange(COLOR_SIZE + TEXTURE_FEATURE_SIZE, FEATURE_SIZE)
    return {
        "color": color,
        "texture": texture,
        "shape": shape,
        "color+texture": np.concatenate([color, texture]),
        "color+shape": np.concatenate([color, shape]),
        "color+texture+shape": np.arange(FEATURE_SIZE),
    }
