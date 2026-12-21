"""Полный пересчёт проекта одной командой: наборы, модели, метрики, устойчивость, видео, отчёт.

Для каждого вида, по которому в data/own/<вид> набран минимум снимков, расчёт идёт
по собственному набору, для остальных по открытому.
Запуск: python run_all.py
"""
import os
import subprocess
import sys

from ripeness.config import ROOT

STEPS = (
    ("Набор томатов из segmentation/", ["prepare_dataset.py"]),
    ("Наборы по видам из открытых датасетов", ["prepare_datasets.py"]),
    ("Сегментация", ["evaluate_segmentation.py"]),
    ("Сравнение методов по видам", ["evaluate_metrics.py"]),
    ("Устойчивость по видам", ["robustness.py"]),
    ("Распознавание вида", ["evaluate_species.py"]),
    ("Итоговые модели", ["train.py"]),
    ("Видео и FPS", ["evaluate_video.py"]),
    ("Переоценка первой версии на Kaggle-наборе", ["evaluate_kaggle.py"]),
    ("Отчёт", ["build_report.py"]),
)


def main():
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"}
    for title, command in STEPS:
        print(f"\n=== {title} ===", flush=True)
        code = subprocess.call([sys.executable, "-u", *command], cwd=ROOT, env=env)
        if code != 0:
            raise SystemExit(f"Шаг «{title}» завершился с ошибкой (код {code}).")
    print("\nГотово. Запуск приложения: streamlit run app.py")


if __name__ == "__main__":
    main()
