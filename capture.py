"""Съёмка собственного набора с веб-камеры: data/own/<вид>/<стадия>/<плод>__<номер>.jpg

Часть имени до "__" указывает, какой именно это плод. Снимки одного плода с разных
сторон всегда попадают в одну часть разбиения, иначе точность будет завышена.

Клавиши:
    1, 2, 3   сохранить кадр как незрелый, дозревающий или спелый
    n         перейти к следующему плоду
    q         выход
"""
import argparse
import time

import cv2

from ripeness.config import CLASS_NAMES_RU, CLASSES, OWN_DATASET, OWN_TARGET_PER_CLASS, SPECIES, SPECIES_NAMES_RU
from ripeness.io_utils import write_image
from ripeness.video import open_camera, put_label


def count_files(folder):
    return {c: len(list((folder / c).glob("*.*"))) if (folder / c).exists() else 0 for c in CLASSES}


def next_fruit_number(folder):
    numbers = [0]
    for path in folder.glob("*/fruit*__*"):
        prefix = path.stem.split("__")[0].removeprefix("fruit")
        if prefix.isdigit():
            numbers.append(int(prefix))
    return max(numbers) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=SPECIES, required=True, help="какой вид снимается")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    folder = OWN_DATASET / args.species

    capture = open_camera(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"Камера {args.camera} не открылась. Фото с телефона можно загрузить через вкладку приложения.")

    fruit = next_fruit_number(folder)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        counts = count_files(folder)
        view = frame.copy()
        put_label(view, f"{SPECIES_NAMES_RU[args.species]} №{fruit}. 1/2/3 сохранить, n следующий, q выход",
                  (10, 10), (40, 40, 40))
        for i, c in enumerate(CLASSES):
            put_label(view, f"{i + 1}: {CLASS_NAMES_RU[c]} {counts[c]}/{OWN_TARGET_PER_CLASS}", (10, 44 + 32 * i), (70, 70, 70))
        cv2.imshow("Dataset capture", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("n"):
            fruit += 1
        if key in (ord("1"), ord("2"), ord("3")):
            label = CLASSES[key - ord("1")]
            path = folder / label / f"fruit{fruit:03d}__{int(time.time() * 1000)}.jpg"
            write_image(path, frame, quality=95)
            print(f"Сохранено: {path.name} в класс {label}")

    capture.release()
    cv2.destroyAllWindows()
    print("Всего снимков:", count_files(folder))


if __name__ == "__main__":
    main()
