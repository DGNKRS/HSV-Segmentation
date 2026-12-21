"""Классификатор на ручных порогах: базовая линия для сравнения с kNN и SVM.

Пороги заданы один раз заранее, исходя из того, как меняется окраска каждого вида,
и по данным не подбираются: незрелый плод в основном зелёный, спелый в основном
окрашен в цвет спелости, всё остальное считается дозревающим. Оттенок указан в
единицах OpenCV (0-179): красный около 0 и 179, оранжевый 10-20, жёлтый 20-33,
зелёный 33-90.
"""
import cv2

from .features import glare_free

GREEN = ((33, 90),)
RIPE_HUES = {
    "tomato": ((0, 12), (170, 179)),   # красный
    "banana": ((18, 32),),             # жёлтый
    "mango": ((8, 32),),               # оранжево-жёлтый
    "pepper": ((0, 20), (165, 179)),   # красный и оранжевый
}
MIN_SATURATION = 40   # у серых пикселей оттенок случаен, они не учитываются
UNRIPE_SHARE = 0.55
RIPE_SHARE = 0.55


def _share(hue, ranges):
    inside = False
    for low, high in ranges:
        inside = inside | ((hue >= low) & (hue <= high))
    return float(inside.mean())


def color_shares(bgr, mask, species="tomato"):
    """Доли пикселей цвета спелости, зелёных и остальных внутри маски."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    usable = (glare_free(hsv, mask) > 0) & (hsv[..., 1] >= MIN_SATURATION)
    hue = hsv[..., 0][usable]
    if hue.size == 0:
        return 0.0, 0.0, 1.0
    ripe = _share(hue, RIPE_HUES[species])
    green = _share(hue, GREEN)
    return ripe, green, max(0.0, 1.0 - ripe - green)


def classify_by_thresholds(bgr, mask, species="tomato", classes=None):
    """Стадия по долям цветов. При двух стадиях побеждает преобладающий цвет."""
    ripe, green, _ = color_shares(bgr, mask, species)
    if classes is not None and "turning" not in classes:
        return "unripe" if green > ripe else "ripe"
    if green >= UNRIPE_SHARE:
        return "unripe"
    if ripe >= RIPE_SHARE:
        return "ripe"
    return "turning"
