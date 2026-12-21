"""Определение зрелости на видео и с камеры.

Запуск:
    python video.py                          камера 0, окно с результатом
    python video.py --source 1               другая камера
    python video.py --source clip.mp4 --save out.mp4
    python video.py --mode box               плод держат в центральной рамке
    python video.py --species banana         вид задан вручную

Клавиши в окне: q - выход, m - сменить режим, s - сохранить кадр.
"""
import argparse
import json
import time
from pathlib import Path

import cv2

from ripeness.config import MODELS_DIR, RESULTS_DIR, SPECIES
from ripeness.io_utils import write_image
from ripeness.pipeline import FruitPredictor
from ripeness.video import VideoAnalyzer, open_camera


def open_source(source):
    capture = open_camera(source) if str(source).isdigit() else cv2.VideoCapture(str(source))
    return capture if capture.isOpened() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="номер камеры или путь к видео")
    parser.add_argument("--models", type=Path, default=MODELS_DIR)
    parser.add_argument("--species", choices=SPECIES, default=None, help="вид плода; без него вид распознаётся")
    parser.add_argument("--mode", choices=["auto", "box"], default="auto")
    parser.add_argument("--save", type=Path, default=None, help="сохранить размеченное видео")
    parser.add_argument("--no-window", action="store_true", help="не открывать окно")
    parser.add_argument("--frames", type=int, default=0, help="остановиться после этого числа кадров")
    args = parser.parse_args()

    predictor = FruitPredictor.load(args.models)
    if predictor is None:
        raise SystemExit(f"В папке {args.models} нет моделей. Сначала запустите: python train.py")
    capture = open_source(args.source)
    if capture is None:
        raise SystemExit(f"Не удалось открыть источник: {args.source}")

    analyzer = VideoAnalyzer(predictor, mode=args.mode, species=args.species)
    writer = None
    frames, start = 0, time.perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = analyzer.process(frame)
        frames += 1

        if args.save:
            if writer is None:
                args.save.parent.mkdir(parents=True, exist_ok=True)
                fps = capture.get(cv2.CAP_PROP_FPS) or 25
                size = result.annotated.shape[1::-1]
                writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            writer.write(result.annotated)

        if not args.no_window:
            cv2.imshow("Ripeness (q - exit, m - mode, s - save frame)", result.annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                analyzer.mode = "box" if analyzer.mode == "auto" else "auto"
                analyzer.tracks = []
            if key == ord("s"):
                path = RESULTS_DIR / "frames" / f"frame_{int(time.time())}.jpg"
                write_image(path, result.annotated)
                print(f"Кадр сохранён: {path}")
        if args.frames and frames >= args.frames:
            break

    capture.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    elapsed = time.perf_counter() - start
    if frames:
        print(f"Обработано кадров: {frames}, средняя скорость: {frames / elapsed:.1f} FPS")
        if str(args.source).isdigit():
            # Замер с настоящей камеры попадает в отчёт. Сами кадры не сохраняются.
            RESULTS_DIR.mkdir(exist_ok=True)
            (RESULTS_DIR / "camera_fps.json").write_text(json.dumps({
                "frames": frames,
                "end_to_end_fps": round(frames / elapsed, 1),
                "processing_fps": round(result.fps, 1),
            }), encoding="utf-8")


if __name__ == "__main__":
    main()
