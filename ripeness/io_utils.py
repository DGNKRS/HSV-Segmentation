"""Чтение и запись изображений.

cv2.imread на Windows не открывает пути с кириллицей, поэтому файл читается
через numpy, а декодируется отдельно.
"""
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    """Возвращает BGR-изображение или None, если файл не читается."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, image, quality=92):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise IOError(f"Не удалось закодировать {path}")
    encoded.tofile(str(path))


def decode_bytes(data):
    """Декодирует файл, загруженный через веб-интерфейс."""
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def resize_max_side(image, max_side, interpolation=cv2.INTER_AREA):
    """Уменьшает изображение так, чтобы большая сторона не превышала max_side."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interpolation)
