"""Веб-интерфейс проекта. Запуск: streamlit run app.py"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from ripeness.config import (CLASS_NAMES_RU, CLASSES, IMAGE_EXTENSIONS, MODELS_DIR, OWN_DATASET,
                             OWN_TARGET_PER_CLASS, RESULTS_DIR, ROOT, SPECIES, SPECIES_NAMES_RU)
from ripeness.corruptions import TEST_CONDITIONS, apply_condition
from ripeness.dataset import class_counts, load_dataset
from ripeness.io_utils import decode_bytes, resize_max_side, write_image
from ripeness.pipeline import FruitPredictor, predict_image
from ripeness.plots import overlay_mask
from ripeness.video import VideoAnalyzer, open_camera

AUTO = "auto"
RIPE_COLOR_NAMES = {"tomato": "красный", "banana": "жёлтый", "mango": "оранжево-жёлтый", "pepper": "красный и оранжевый"}
RESULT_TITLES = {"species": "Распознавание вида", "video": "Видео и скорость", "segmentation": "Сегментация",
                 "kaggle": "Первая версия (Kaggle)"}
UPLOAD_TYPES = [ext.lstrip(".") for ext in IMAGE_EXTENSIONS]
COLUMN_TITLES = {
    "method": "Метод", "features": "Признаки", "accuracy": "Accuracy", "accuracy_std": "СКО по фолдам",
    "precision_macro": "Precision", "recall_macro": "Recall", "f1_macro": "Macro-F1", "class": "Класс",
    "precision": "Precision", "recall": "Recall", "f1": "F1", "support": "Снимков", "noise": "Помехи",
    "mode": "Поиск плода", "smoothing": "Сглаживание", "frame_accuracy": "Точность по кадрам",
    "label_flips_within_shots": "Смен решения внутри плана", "fps": "FPS", "stage": "Этап", "ms": "мс",
    "iou_mean": "IoU среднее", "iou_median": "IoU медиана", "share_iou_below_0.5": "Доля IoU < 0.5",
    "ms_per_image": "мс на снимок", "iou_unripe": "IoU незрелые", "iou_turning": "IoU дозревающие", "iou_ripe": "IoU спелые",
    "species_accuracy": "Точность вида", "test_images": "Снимков в тесте", "species": "Вид",
    "stage_accuracy_if_species_correct": "Точность стадии при верном виде",
    "species_and_stage_accuracy": "Верны вид и стадия", "comparison": "Сравнение", "p_value": "p",
    "only_first_correct": "Верно только первый", "only_second_correct": "Верно только второй",
    "condition": "Условие", "dataset": "Набор",
}
MODE_TITLES = {"auto": "Авто: плоды на однотонном фоне", "box": "Рамка: плод в центре кадра"}

st.set_page_config(page_title="Зрелость плодов", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; max-width: 1180px;}
    .verdict {padding: 0.9rem 1.1rem; border-radius: 8px; border-left: 6px solid var(--c); background: rgba(127,127,127,0.09);}
    .verdict b {font-size: 1.55rem; display: block; line-height: 1.25;}
    .prob-row {display: grid; grid-template-columns: 112px 1fr 48px; gap: 8px; align-items: center; margin: 5px 0; font-size: 0.92rem;}
    .prob-track {height: 10px; border-radius: 5px; background: rgba(127,127,127,0.18);}
    .prob-fill {height: 10px; border-radius: 5px; background: var(--c);}
    </style>
    """,
    unsafe_allow_html=True,
)

STAGE_COLORS = {"unripe": "#2e9e45", "turning": "#e8930c", "ripe": "#d93a3a"}


def rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def stage_name(label):
    return CLASS_NAMES_RU.get(label, label)


def species_name(species):
    return SPECIES_NAMES_RU.get(species, species)


@st.cache_resource
def load_predictor(signature):
    return FruitPredictor.load(MODELS_DIR)


def current_predictor():
    """Модели перечитываются, только если файлы в models/ изменились."""
    files = sorted(MODELS_DIR.glob("*.pkl")) if MODELS_DIR.exists() else []
    if not files:
        return None
    return load_predictor(tuple((p.name, p.stat().st_mtime_ns) for p in files))


def result_folders():
    """Папки результатов: сначала виды, затем общие разделы."""
    if not RESULTS_DIR.exists():
        return []
    names = [p.name for p in RESULTS_DIR.iterdir() if p.is_dir() and any(p.glob("*.csv"))]
    order = list(SPECIES) + ["species", "video", "segmentation", "kaggle"]
    return sorted(names, key=lambda n: (order.index(n) if n in order else len(order), n))


def result_title(name):
    return species_name(name) if name in SPECIES else RESULT_TITLES.get(name, name)


def hsv_histogram_chart(prediction):
    """Распределение оттенков внутри маски: основа решения о зрелости."""
    hsv = cv2.cvtColor(prediction.image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], prediction.mask, [36], [0, 180]).ravel()
    hist = hist / max(hist.sum(), 1.0)
    frame = pd.DataFrame({"Оттенок H (0-179)": np.arange(36) * 5, "Доля пикселей": hist})
    st.bar_chart(frame, x="Оттенок H (0-179)", y="Доля пикселей", height=220, color="#2a78d6")


def show_verdict(prediction):
    if not prediction.found:
        st.warning("Плод не найден: в выделенной области почти нет цветных пикселей. "
                   "Поместите плод в центр кадра и проверьте освещение.")
        return
    color = STAGE_COLORS.get(prediction.label, "#2a78d6")
    if prediction.species_forced:
        species_line = f"{species_name(prediction.species)} (вид выбран вручную)"
    else:
        species_line = f"{species_name(prediction.species)}, уверенность в виде {prediction.species_confidence * 100:.0f}%"
    st.markdown(
        f'<div class="verdict" style="--c:{color}"><span>{species_line}</span>'
        f"<b>{stage_name(prediction.label)}</b>"
        f"<span>Уверенность в стадии {prediction.confidence * 100:.0f}%</span></div>",
        unsafe_allow_html=True,
    )
    rows = []
    for name in [c for c in CLASSES if c in prediction.probabilities]:
        value = prediction.probabilities.get(name, 0.0) * 100
        rows.append(
            f'<div class="prob-row"><span>{stage_name(name)}</span>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{value:.0f}%;--c:{STAGE_COLORS[name]}"></div></div>'
            f"<span>{value:.0f}%</span></div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)

    ripe, green, other = prediction.shares
    agree = "совпадает" if prediction.threshold_label == prediction.label else "расходится"
    st.caption(
        f"Ручные пороги: {stage_name(prediction.threshold_label)} ({agree} с моделью). "
        f"В маске: {RIPE_COLOR_NAMES.get(prediction.species, 'цвет спелости')} {ripe * 100:.0f}%, "
        f"зелёный {green * 100:.0f}%, прочие цвета {other * 100:.0f}%."
    )
    if not prediction.species_forced and prediction.species_confidence < 0.6:
        st.warning("Вид распознан неуверенно. Если он неверный, выберите вид вручную в боковой панели.")
    elif prediction.confidence < 0.6:
        st.warning("Низкая уверенность. Снимите плод крупнее, по центру и при ровном свете.")


def show_stages(image, prediction):
    x, y, w, h = prediction.box
    frame = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 250))
    cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 230, 90), thickness)
    cols = st.columns(4)
    cols[0].image(rgb(resize_max_side(frame, 480)), caption="1. Снимок и рамка плода", width="stretch")
    cols[1].image(prediction.mask, caption="2. Маска HSV", width="stretch")
    cols[2].image(rgb(overlay_mask(prediction.image, prediction.mask)), caption="3. Контур на плоде", width="stretch")
    cut = cv2.bitwise_and(prediction.image, prediction.image, mask=prediction.mask)
    cols[3].image(rgb(cut), caption="4. Пиксели для признаков", width="stretch")


def page_photo(predictor, species):
    st.header("Анализ снимка")
    source = st.segmented_control("Источник", ["Файлы", "Камера"], default="Файлы", label_visibility="collapsed")
    images = []
    if source == "Камера":
        shot = st.camera_input("Снимите плод по центру кадра")
        if shot is not None:
            images.append(("снимок с камеры", decode_bytes(shot.getvalue())))
    else:
        files = st.file_uploader("Загрузите один снимок или сразу несколько", type=UPLOAD_TYPES,
                                 accept_multiple_files=True)
        images = [(f.name, decode_bytes(f.getvalue())) for f in files]

    unreadable = [name for name, image in images if image is None]
    if unreadable:
        st.error("Не удалось прочитать: " + ", ".join(unreadable))
    images = [(name, image) for name, image in images if image is not None]
    if not images:
        st.info("Лучший результат даёт один плод крупным планом при ровном дневном свете.")
        return

    if len(images) > 1:
        rows = []
        for name, image in images:
            prediction = predict_image(image, predictor, species)
            rows.append({
                "Файл": name,
                "Вид": species_name(prediction.species) if prediction.found else "",
                "Стадия": stage_name(prediction.label) if prediction.found else "плод не найден",
                "Уверенность, %": round(prediction.confidence * 100) if prediction.found else None,
                "Ручные пороги": stage_name(prediction.threshold_label) if prediction.found else "",
            })
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Скачать таблицу CSV", table.to_csv(index=False).encode("utf-8-sig"),
                           "predictions.csv", "text/csv")
        name = st.selectbox("Подробный разбор снимка", [n for n, _ in images])
        image = dict(images)[name]
    else:
        name, image = images[0]

    prediction = predict_image(image, predictor, species)
    left, right = st.columns([2, 3])
    with left:
        show_verdict(prediction)
    with right:
        st.markdown("**Распределение оттенков внутри маски**")
        hsv_histogram_chart(prediction)
    st.subheader("Этапы обработки")
    show_stages(image, prediction)

    with st.expander("Проверить устойчивость на этом снимке"):
        condition = st.selectbox("Искажение", [c for c in TEST_CONDITIONS if c != "clean"],
                                 format_func=TEST_CONDITIONS.get)
        changed = apply_condition(resize_max_side(image, 640), condition, np.random.default_rng(1))
        result = predict_image(changed, predictor, species)
        a, b = st.columns([1, 2])
        a.image(rgb(overlay_mask(result.image, result.mask)), width="stretch")
        with b:
            show_verdict(result)


def page_video(predictor, species):
    st.header("Видео и камера")
    source = st.segmented_control("Источник", ["Камера компьютера", "Видеофайл"], default="Камера компьютера",
                                  label_visibility="collapsed")
    mode = st.radio("Поиск плода", list(MODE_TITLES), format_func=MODE_TITLES.get, horizontal=True,
                    help="На сложном фоне (листья, пёстрая скатерть) используйте режим рамки.")
    if source == "Видеофайл":
        run_video_file(predictor, species, mode)
    else:
        run_camera(predictor, species, mode)


def run_video_file(predictor, species, mode):
    uploaded = st.file_uploader("Видео", type=["mp4", "avi", "mov", "mkv"])
    if uploaded is None:
        return
    with tempfile.TemporaryDirectory() as folder:
        source_path = Path(folder) / uploaded.name
        source_path.write_bytes(uploaded.getvalue())
        output_path = Path(folder) / "result.mp4"
        capture = cv2.VideoCapture(str(source_path))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        preview, progress = st.empty(), st.progress(0.0)
        analyzer = VideoAnalyzer(predictor, mode=mode, species=species)
        writer, count, counts = None, 0, {}
        start = time.perf_counter()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = analyzer.process(frame)
            if writer is None:
                size = result.annotated.shape[1::-1]
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            writer.write(result.annotated)
            for item in result.objects:
                key = (item["species"], item["label"])
                counts[key] = counts.get(key, 0) + 1
            count += 1
            if count % 5 == 1:
                preview.image(rgb(result.annotated), width="stretch")
            progress.progress(min(1.0, count / total))
        capture.release()
        if writer is not None:
            writer.release()
        if count == 0:
            st.error("Видео не удалось прочитать. Попробуйте файл MP4.")
            return
        speed = count / (time.perf_counter() - start)
        a, b = st.columns(2)
        a.metric("Обработано кадров", count)
        b.metric("Скорость обработки", f"{speed:.1f} FPS")
        st.dataframe(pd.DataFrame([{"Вид": species_name(s), "Стадия": stage_name(k), "Определений на кадрах": v}
                                   for (s, k), v in sorted(counts.items())]), hide_index=True)
        st.download_button("Скачать размеченное видео", output_path.read_bytes(), "result.mp4", "video/mp4")


def run_camera(predictor, species, mode):
    index = st.number_input("Номер камеры", 0, 8, 0)
    active = st.toggle("Включить камеру")
    st.caption("Камера открывается на компьютере, где запущено приложение. Запасной вариант: python video.py")
    if not active:
        return
    capture = open_camera(index)
    if not capture.isOpened():
        st.error(f"Камера {index} не открылась. Проверьте номер и закройте другие программы, которые её используют.")
        return
    analyzer = VideoAnalyzer(predictor, mode=mode, species=species)
    view, status = st.empty(), st.empty()
    # Выключатель перезапускает скрипт, поэтому цикл завершается вместе с прежним запуском.
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                status.error("Кадр с камеры не получен.")
                break
            result = analyzer.process(frame)
            view.image(rgb(result.annotated), width="stretch")
            status.caption(f"Скорость обработки: {result.fps:.0f} FPS")
    finally:
        capture.release()


def show_table(path, sort=None):
    if path.exists():
        table = pd.read_csv(path)
        if sort and sort in table:
            table = table.sort_values(sort, ascending=False)
        table = table.replace(CLASS_NAMES_RU).replace(SPECIES_NAMES_RU)
        st.dataframe(table.rename(columns=COLUMN_TITLES), hide_index=True, width="stretch")


def page_results():
    st.header("Результаты экспериментов")
    folders = result_folders()
    if not folders:
        st.info("Результатов пока нет. Запустите: python run_all.py")
        return
    name = st.selectbox("Раздел", folders, format_func=result_title)
    folder = RESULTS_DIR / name

    summary_path = folder / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if "unique_files" in summary:
            cols = st.columns(4)
            cols[0].metric("Снимков", summary["unique_files"])
            cols[1].metric("Независимых групп", summary.get("groups", "-"))
            cols[2].metric("Классов", len(summary.get("class_counts", {})))
            cols[3].metric("Разбиений CV", summary.get("folds", "-"))
        if summary.get("dataset"):
            st.caption(f"Набор: {summary['dataset']}")

    if name == "video":
        show_table(folder / "video_metrics.csv")
        show_table(folder / "video_stage_times.csv")
        return
    if name == "segmentation":
        show_table(folder / "segmentation_iou.csv")
        show_if_exists(folder / "segmentation_examples.png")
        return
    if name == "kaggle":
        show_table(folder / "kaggle_honest.csv")
        return

    tabs = st.tabs(["Методы", "По классам", "Устойчивость", "Цепочка вид-стадия"])
    with tabs[0]:
        show_table(folder / "metrics_methods.csv", sort="f1_macro")
        show_if_exists(folder / "methods_f1.png")
        show_if_exists(folder / "feature_blocks_f1.png")
        show_table(folder / "mcnemar.csv")
    with tabs[1]:
        show_if_exists(folder / "confusion_matrices.png")
        show_table(folder / "metrics_per_class.csv")
        show_if_exists(folder / "error_examples.png", "Снимки, на которых ошибся лучший метод")
    with tabs[2]:
        if (folder / "robustness_f1.png").exists():
            show_if_exists(folder / "robustness_f1.png")
            show_if_exists(folder / "robustness_examples.png", "Искажения и маски")
        else:
            st.caption("Для этого раздела проверка устойчивости не проводилась.")
    with tabs[3]:
        if (folder / "end_to_end.csv").exists():
            show_table(folder / "end_to_end.csv")
        else:
            st.caption("Цепочка «вид, затем стадия» показана в разделе «Распознавание вида».")


def show_if_exists(path, caption=None):
    if path.exists():
        st.image(str(path), caption=caption)


def page_dataset():
    st.header("Собственный набор снимков")
    st.write(
        f"Задание требует не меньше {OWN_TARGET_PER_CLASS * len(CLASSES)} своих снимков, по "
        f"{OWN_TARGET_PER_CLASS} на стадию. Как только по виду набран минимум, расчёты по этому виду "
        "автоматически переходят с открытого набора на собственный."
    )
    species = st.selectbox("Вид плода", SPECIES, format_func=species_name)
    folder = OWN_DATASET / species
    counts = class_counts(load_dataset(folder, CLASSES).items)
    cols = st.columns(3)
    for col, name in zip(cols, CLASSES):
        value = counts.get(name, 0)
        col.metric(stage_name(name), f"{value} / {OWN_TARGET_PER_CLASS}")
        col.progress(min(1.0, value / OWN_TARGET_PER_CLASS))

    st.subheader("Добавить снимки")
    left, right = st.columns(2)
    label = left.selectbox("Стадия зрелости", CLASSES, format_func=stage_name)
    fruit = right.text_input("Название плода", f"{species}01",
                             help="Снимки одного плода называйте одинаково: при оценке они "
                                  "не будут разделены между обучением и тестом.")
    # Смена ключа очищает список файлов после сохранения, чтобы их не добавили повторно.
    round_number = st.session_state.setdefault("upload_round", 0)
    files = st.file_uploader("Снимки с телефона или камеры", type=UPLOAD_TYPES, accept_multiple_files=True,
                             key=f"own_upload_{round_number}")
    fruit_id = "".join(ch for ch in fruit if ch.isalnum() or ch in "-_").replace("__", "_") or "fruit"
    if files and st.button(f"Сохранить {len(files)} шт.: {species_name(species).lower()}, "
                           f"{stage_name(label).lower()}", type="primary"):
        saved = 0
        for number, file in enumerate(files):
            image = decode_bytes(file.getvalue())
            if image is None:
                st.warning(f"Не удалось прочитать {file.name}")
                continue
            target = folder / label / f"{fruit_id}__{int(time.time() * 1000)}_{number}.jpg"
            write_image(target, resize_max_side(image, 1280), quality=93)
            saved += 1
        st.toast(f"Сохранено снимков: {saved}")
        st.session_state.upload_round += 1
        st.rerun()

    st.subheader("Как снимать")
    st.markdown(
        "- Один плод в кадре, по центру, на однотонном фоне: лист бумаги, стол, поднос.\n"
        "- Разные плоды внутри каждой стадии: 20 снимков одного плода хуже, чем по 4 снимка пяти плодов.\n"
        "- Часть снимков при разном свете: дневном, лампе, в тени.\n"
        "- Стадии: незрелый зелёный, дозревающий с переходом цвета, спелый полностью окрашенный."
    )

    st.subheader("Обучение и таблицы")
    if st.button("Пересчитать всё: модели, метрики, устойчивость, отчёт"):
        with st.status("Идёт расчёт, это займёт несколько минут", expanded=True) as status:
            log = st.empty()
            lines = []
            process = subprocess.Popen(
                [sys.executable, "-u", "run_all.py"], cwd=ROOT, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"},
            )
            for line in process.stdout:
                lines.append(line.rstrip())
                log.code("\n".join(lines[-14:]))
            process.wait()
            state = "complete" if process.returncode == 0 else "error"
            status.update(label="Готово" if process.returncode == 0 else "Расчёт завершился с ошибкой", state=state)
        st.cache_resource.clear()


def main():
    st.sidebar.title("Зрелость плодов")
    st.sidebar.caption("HSV-сегментация, признаки цвета, текстуры и формы, SVM")
    page = st.sidebar.radio("Раздел", ["Анализ снимка", "Видео и камера", "Результаты", "Свой набор"],
                            label_visibility="collapsed")
    predictor = current_predictor()
    species = None
    if predictor is not None:
        st.sidebar.divider()
        options = ([AUTO] if len(predictor.species) > 1 else []) + predictor.species
        choice = st.sidebar.selectbox(
            "Вид плода", options,
            format_func=lambda s: "Определить автоматически" if s == AUTO else species_name(s),
            help="Если вид распознаётся неверно, выберите его вручную: тогда сразу работает модель зрелости этого вида.")
        species = None if choice == AUTO else choice
        sources = sorted({m.info.get("dataset", "?") for m in predictor.ripeness_models.values()})
        st.sidebar.caption("Модели: " + ", ".join(species_name(s) for s in predictor.species)
                           + "\n\nНаборы: " + ", ".join(sources))
        if any(m.info.get("dataset_path", "").find("own") < 0 for m in predictor.ripeness_models.values()):
            st.sidebar.info("Модели обучены на открытых наборах снимков из интернета, а не на собственной съёмке.")

    if page == "Результаты":
        page_results()
    elif page == "Свой набор":
        page_dataset()
    elif predictor is None:
        st.warning("Моделей нет. Откройте раздел «Свой набор» и запустите пересчёт или выполните: python run_all.py")
    elif page == "Анализ снимка":
        page_photo(predictor, species)
    else:
        page_video(predictor, species)


main()
