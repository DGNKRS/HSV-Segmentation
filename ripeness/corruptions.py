"""Искусственные искажения для проверки устойчивости и аугментации при обучении."""
import cv2
import numpy as np

# Эти искажения применяются к тестовым снимкам при проверке устойчивости.
TEST_CONDITIONS = {
    "clean": "Без искажений",
    "dark": "Плохой свет: темно",
    "bright": "Пересвет",
    "warm_light": "Тёплая лампа",
    "low_contrast": "Низкий контраст",
    "noise": "Шум сенсора",
    "salt_pepper": "Импульсный шум",
    "blur": "Смаз, нет фокуса",
    "occlusion": "Перекрытие 25%",
}


def adjust_gamma(image, gamma, gain=1.0):
    table = np.clip(((np.arange(256) / 255.0) ** gamma) * gain * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


def add_noise(image, sigma, rng):
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(image, amount, rng):
    result = image.copy()
    points = rng.random(image.shape[:2])
    result[points < amount / 2] = 0
    result[points > 1 - amount / 2] = 255
    return result


def color_cast(image, blue=0.75, red=1.2):
    result = image.astype(np.float32)
    result[..., 0] *= blue
    result[..., 2] *= red
    return np.clip(result, 0, 255).astype(np.uint8)


def add_occlusion(image, rng, fraction=0.25):
    """Прямоугольное перекрытие объекта: тёмный предмет или листва заходит на плод."""
    h, w = image.shape[:2]
    side = np.sqrt(fraction)
    oh, ow = max(1, int(h * side)), max(1, int(w * side))
    # Перекрытие сдвинуто от центра к краю плода, как при наложении соседнего предмета.
    y = int(np.clip(h / 2 + rng.uniform(-0.45, 0.45) * h - oh / 2, 0, h - oh))
    x = int(np.clip(w / 2 + rng.uniform(-0.45, 0.45) * w - ow / 2, 0, w - ow))
    result = image.copy()
    colors = ((35, 35, 35), (40, 110, 50), (160, 160, 160))
    result[y:y + oh, x:x + ow] = colors[int(rng.integers(len(colors)))]
    return result


def apply_condition(image, condition, rng):
    """Применяет к изображению искажение с фиксированной силой."""
    if condition == "clean":
        return image
    if condition == "dark":
        return adjust_gamma(image, 2.2, 0.7)
    if condition == "bright":
        return adjust_gamma(image, 0.5, 1.25)
    if condition == "warm_light":
        return color_cast(image)
    if condition == "low_contrast":
        return np.uint8(image.astype(np.float32) * 0.45 + 90)
    if condition == "noise":
        return add_noise(image, 25.0, rng)
    if condition == "salt_pepper":
        return add_salt_pepper(image, 0.03, rng)
    if condition == "blur":
        return cv2.GaussianBlur(image, (11, 11), 0)
    if condition == "occlusion":
        return add_occlusion(image, rng)
    raise ValueError(f"Неизвестное условие: {condition}")


def random_augmentation(image, rng):
    """Случайное искажение случайной силы для расширения обучающей выборки."""
    choice = rng.integers(7)
    if choice == 0:
        return adjust_gamma(image, rng.uniform(1.4, 2.6), rng.uniform(0.6, 1.0))
    if choice == 1:
        return adjust_gamma(image, rng.uniform(0.45, 0.8), rng.uniform(1.0, 1.35))
    if choice == 2:
        return color_cast(image, rng.uniform(0.7, 1.3), rng.uniform(0.7, 1.3))
    if choice == 3:
        factor = rng.uniform(0.4, 0.8)
        return np.uint8(image.astype(np.float32) * factor + (1 - factor) * 160)
    if choice == 4:
        return add_noise(image, rng.uniform(8, 30), rng)
    if choice == 5:
        kernel = int(rng.choice([5, 7, 9, 13]))
        return cv2.GaussianBlur(image, (kernel, kernel), 0)
    return add_occlusion(image, rng, rng.uniform(0.1, 0.3))
