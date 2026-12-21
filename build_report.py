"""Собирает отчёт report/report.docx из таблиц и графиков папки results.

Числа, описание данных и выводы формируются из результатов расчётов и файлов
data/species/<вид>/SOURCE.json, поэтому после пересчёта отчёт обновляется вместе с ними.
Запуск: python build_report.py
"""
import csv
import json
import platform
import subprocess

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from evaluate_metrics import COLOR_ONLY, available_species
from ripeness.config import CLASS_NAMES_RU, OWN_DATASET, RESULTS_DIR, ROOT, SPECIES_NAMES_RU, species_dataset
from train import best_feature_set

STUDENT = "Дегенбаев Нурканат Рустемович"
TOPIC = "Определение зрелости фруктов и овощей по цвету (сегментация в HSV)"
OUTPUT = ROOT / "report" / "report.docx"
HEADER_FILL = "1F4E79"
WARNING_FILL = "FFF4D6"

METHOD_COLUMNS = {"method": "Метод", "features": "Признаки", "accuracy": "Accuracy", "accuracy_std": "СКО по фолдам",
                  "precision_macro": "Precision", "recall_macro": "Recall", "f1_macro": "Macro-F1"}
CLASS_COLUMNS = {"method": "Метод", "class": "Класс", "precision": "Precision", "recall": "Recall", "f1": "F1", "support": "Снимков"}
SEG_COLUMNS = {"dataset": "Эталон", "method": "Метод", "iou_mean": "IoU среднее", "iou_median": "IoU медиана",
               "share_iou_below_0.5": "Доля IoU < 0.5", "ms_per_image": "мс на снимок"}
VIDEO_COLUMNS = {"noise": "Помехи", "mode": "Поиск плода", "smoothing": "Сглаживание", "species_accuracy": "Вид верен",
                 "frame_accuracy": "Вид и стадия верны", "label_flips_within_shots": "Смен решения внутри плана", "fps": "FPS"}
KAGGLE_COLUMNS = {"experiment": "Эксперимент", "train": "Обучение", "test": "Тест", "accuracy_22_classes": "Accuracy, 22 класса",
                  "accuracy_ripe_vs_unripe": "Accuracy, спелый/незрелый", "accuracy_fruit_type": "Accuracy, вид плода"}
TEST_COLUMNS = {"comparison": "Сравнение", "only_first_correct": "Верно только первый",
                "only_second_correct": "Верно только второй", "p_value": "p"}
E2E_COLUMNS = {"species": "Вид", "test_images": "Снимков в тесте", "species_accuracy": "Вид верен",
               "stage_accuracy_if_species_correct": "Стадия верна при верном виде",
               "species_and_stage_accuracy": "Верны вид и стадия"}


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def cpu_name():
    try:
        name = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
        if name:
            return name
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "не определён"


def shade(cell, fill):
    properties = cell._tc.get_or_add_tcPr()
    element = OxmlElement("w:shd")
    element.set(qn("w:val"), "clear")
    element.set(qn("w:color"), "auto")
    element.set(qn("w:fill"), fill)
    properties.append(element)


def add_paragraph(doc, text, bold=False, italic=False, style=None):
    paragraph = doc.add_paragraph(style=style)
    run = paragraph.add_run(text)
    run.bold, run.italic = bold, italic
    return paragraph


def add_bullets(doc, lines):
    for line in lines:
        doc.add_paragraph(line, style="List Bullet")


def add_notice(doc, text):
    """Выделенное предупреждение: таблица из одной ячейки с заливкой."""
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]
    shade(cell, WARNING_FILL)
    cell.paragraphs[0].add_run(text)
    doc.add_paragraph()


def format_value(value):
    text = str(value)
    if text in CLASS_NAMES_RU:
        return CLASS_NAMES_RU[text]
    if text in SPECIES_NAMES_RU:
        return SPECIES_NAMES_RU[text]
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return f"{number:.3f}".rstrip("0").rstrip(".") if abs(number) < 1 else f"{number:.1f}"


def add_table(doc, rows, columns, caption=None):
    if not rows:
        add_paragraph(doc, "Данные ещё не рассчитаны.", italic=True)
        return
    if caption:
        title = add_paragraph(doc, caption, italic=True)
        title.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1, cols=len(columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for cell, name in zip(table.rows[0].cells, columns.values()):
        shade(cell, HEADER_FILL)
        run = cell.paragraphs[0].add_run(name)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(255, 255, 255)
    for row in rows:
        added = table.add_row()
        added._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell, key in zip(added.cells, columns):
            run = cell.paragraphs[0].add_run(format_value(row.get(key, "")))
            run.font.size = Pt(10)
    doc.add_paragraph()


def add_figure(doc, path, caption, width=16.0):
    if not path.exists():
        return
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    text = add_paragraph(doc, caption, italic=True)
    text.alignment = WD_ALIGN_PARAGRAPH.CENTER


def number(row, key):
    return float(row[key])


def find_method(rows, method, features_start):
    for row in rows:
        if row["method"] == method and row["features"].startswith(features_start):
            return row
    return None


def significance(p):
    if p < 0.001:
        return "различие значимо и с поправкой на четыре сравнения (p < 0.001)"
    if p < 0.0125:
        return f"различие значимо и с поправкой на четыре сравнения (p = {p:.3f})"
    if p < 0.05:
        return f"p = {p:.3f}: ниже 0.05, но выше порога 0.0125 с поправкой Бонферрони, вывод предварительный"
    return f"различие статистически не подтверждено (p = {p:.3f})"


def robustness_means(rows):
    means = {}
    for row in rows:
        means.setdefault(row["method"], []).append(number(row, "f1_macro"))
    return {name: sum(values) / len(values) for name, values in means.items()}


class Figures:
    """Сквозная нумерация рисунков и таблиц."""

    def __init__(self):
        self.figure = 0
        self.table = 0

    def fig(self, text):
        self.figure += 1
        return f"Рисунок {self.figure}. {text}"

    def tab(self, text):
        self.table += 1
        return f"Таблица {self.table}. {text}"


def species_overview(species_list):
    """Сводка по видам для таблицы данных и выводов."""
    rows = []
    for species in species_list:
        summary = read_json(RESULTS_DIR / species / "summary.json") or {}
        source = read_json(species_dataset(species) / "SOURCE.json") or {}
        own = species_dataset(species).resolve().is_relative_to(OWN_DATASET.resolve())
        counts = summary.get("class_counts", {})
        rows.append({
            "species": SPECIES_NAMES_RU[species],
            "source": "собственная съёмка" if own else source.get("name", "?"),
            "license": "" if own else source.get("license", ""),
            "stages": ", ".join(f"{CLASS_NAMES_RU[c].lower()} {counts[c]}" for c in CLASS_NAMES_RU if c in counts),
            "images": summary.get("unique_files", ""),
            "groups": summary.get("groups", ""),
            "own": own,
            "fallback": bool(source.get("fallback")),
            "url": source.get("url", ""),
        })
    return rows


def ripeness_conclusions(species_list):
    lines = []
    for species in species_list:
        folder = RESULTS_DIR / species
        methods = read_csv(folder / "metrics_methods.csv")
        tests = {row["comparison"]: row for row in read_csv(folder / "mcnemar.csv")}
        if not methods:
            continue
        name = SPECIES_NAMES_RU[species]
        best = max(methods, key=lambda r: number(r, "f1_macro"))
        thresholds = find_method(methods, "Ручные пороги", "только")
        svm_color = find_method(methods, "SVM", "только цвет")
        svm_all = find_method(methods, "SVM", "цвет +")
        line = (f"{name}: лучший метод «{best['method']}, {best['features']}», macro-F1 {number(best, 'f1_macro'):.3f}. "
                f"Ручные пороги {number(thresholds, 'f1_macro'):.3f}, SVM по цвету {number(svm_color, 'f1_macro'):.3f}, "
                f"SVM по всем признакам {number(svm_all, 'f1_macro'):.3f}. "
                f"SVM по цвету против порогов: {significance(float(tests['Пороги и SVM (цвет)']['p_value']))}; "
                f"цвет против всех признаков у SVM: {significance(float(tests['SVM: цвет и все признаки']['p_value']))}.")
        per_class = {(r["method"], r["class"]): r for r in read_csv(folder / "metrics_per_class.csv")}
        rule = per_class.get(("Ручные пороги", "turning"))
        svm = per_class.get(("SVM, только цвет", "turning"))
        if rule and svm:
            line += (f" Полнота класса «Дозревающий»: у порогов {number(rule, 'recall'):.2f}, "
                     f"у SVM по цвету {number(svm, 'recall'):.2f}.")
        lines.append(line)
    return lines


def robustness_conclusions(species_list):
    lines = []
    for species in species_list:
        rows = read_csv(RESULTS_DIR / species / "robustness.csv")
        if not rows:
            continue
        means = robustness_means(rows)
        leader = max(means, key=means.get)
        worst = min((r for r in rows if r["method"] == leader), key=lambda r: number(r, "f1_macro"))
        chosen = "цвет" if best_feature_set(species) == COLOR_ONLY else "цвет + текстура + форма"
        lines.append(
            f"{SPECIES_NAMES_RU[species]}: средний macro-F1 по девяти условиям у порогов "
            f"{means.get('Ручные пороги', 0):.3f}, у SVM без аугментации {means.get('SVM, цвет', 0):.3f} (цвет) и "
            f"{means.get('SVM, все признаки', 0):.3f} (все признаки), с аугментацией "
            f"{means.get('SVM, цвет, аугм.', 0):.3f} и {means.get('SVM, все признаки, аугм.', 0):.3f}. "
            f"Самый устойчивый вариант: «{leader}», самое трудное условие для него: «{worst['condition']}» "
            f"({number(worst, 'f1_macro'):.3f}). В приложении для этого вида используются признаки «{chosen}» с аугментацией."
        )
    return lines


def species_conclusions():
    folder = RESULTS_DIR / "species"
    methods = read_csv(folder / "metrics_methods.csv")
    if not methods:
        return []
    tests = {row["comparison"]: row for row in read_csv(folder / "mcnemar.csv")}
    color = find_method(methods, "SVM", "только цвет")
    full = find_method(methods, "SVM", "цвет +")
    lines = [f"Распознавание вида: SVM по цвету macro-F1 {number(color, 'f1_macro'):.3f}, по цвету, текстуре и форме "
             f"{number(full, 'f1_macro'):.3f}; {significance(float(tests['SVM: цвет и все признаки']['p_value']))}."]
    end = read_csv(folder / "end_to_end.csv")
    total = next((r for r in end if r["species"] == "Все виды"), None)
    if total:
        lines.append(f"Вся цепочка «вид, затем стадия» на отложенных снимках: вид верен в {number(total, 'species_accuracy'):.1%} "
                     f"случаев, вид и стадия верны одновременно в {number(total, 'species_and_stage_accuracy'):.1%}.")
    return lines


def main():
    species_list = available_species()
    overview = species_overview(species_list)
    all_own = bool(overview) and all(row["own"] for row in overview)
    f = Figures()

    segmentation = read_csv(RESULTS_DIR / "segmentation" / "segmentation_iou.csv")
    kaggle = read_csv(RESULTS_DIR / "kaggle" / "kaggle_honest.csv")
    kaggle_summary = read_json(RESULTS_DIR / "kaggle" / "summary.json")
    camera = read_json(RESULTS_DIR / "camera_fps.json")
    species_summary = read_json(RESULTS_DIR / "species" / "summary.json")

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin, section.right_margin = Cm(2.5), Cm(1.5)
    section.top_margin, section.bottom_margin = Cm(2), Cm(2)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.font.size = Pt(12)
    for level in (1, 2):
        heading = doc.styles[f"Heading {level}"]
        heading.font.name = "Times New Roman"
        fonts = heading.element.rPr.rFonts
        fonts.set(qn("w:asciiTheme"), "")
        for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia"):
            fonts.set(qn(attribute), "Times New Roman")
        heading.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        heading.font.size = Pt(15 if level == 1 else 13)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Отчёт по проекту (РК2)\nдисциплина «Компьютерное зрение 1»")
    run.bold = True
    run.font.size = Pt(14)
    topic = add_paragraph(doc, TOPIC, bold=True)
    topic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    author = add_paragraph(doc, f"Студент: {STUDENT}")
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if not all_own:
        add_notice(doc, "Статус данных. Задание требует собственный набор от 60 фото. Собственная съёмка в проекте не "
                        "выполнена: наборы собраны, очищены от копий и приведены к общим стадиям из открытых датасетов, "
                        "перечисленных в разделе 2 с лицензиями. Это прямое отклонение от формулировки задания. Код для "
                        "собственной съёмки готов (capture.py, раздел «Свой набор» в приложении): как только по виду "
                        "набирается минимум, команда python run_all.py пересчитывает все таблицы на собственных снимках.")

    # 1. Постановка
    doc.add_heading("1. Цель и постановка задачи", 1)
    add_paragraph(doc, "Цель: по снимку, видео или потоку с камеры определять вид плода и стадию его зрелости: незрелый, "
                       "дозревающий, спелый. Система работает на классических методах компьютерного зрения и обычном "
                       "процессоре, без нейросетей и графического ускорителя. Поддерживаемые виды: "
                       + ", ".join(SPECIES_NAMES_RU[s].lower() for s in species_list) + ".")
    add_paragraph(doc, "Распознавание идёт в два шага: сначала модель вида, затем модель зрелости этого вида. Одна общая "
                       "модель путала бы виды, у которых одинаковый цвет значит разное: жёлтый банан спелый, а жёлтый "
                       "томат только дозревает. Если вид определён неверно, его можно выбрать вручную.")
    add_table(doc, [
        {"a": "Признаки цвета, текстуры и формы вместе",
         "b": "Цвет зависит от освещения, а форма и текстура отличают виды. Вклад каждого блока проверяется отдельно."},
        {"a": "Три стадии зрелости",
         "b": "Сортировке важна промежуточная стадия: такой плод можно отложить на дозревание. Это самая трудная граница для простого правила."},
        {"a": "Набор от 60 фото",
         "b": "Каждый вид представлен сотнями снимков из открытых наборов; собственная съёмка не выполнена (см. статус данных)."},
        {"a": "Работа с видео и камерой",
         "b": "При сортировке плоды движутся, поэтому нужна скорость реального времени и устойчивое решение между кадрами."},
        {"a": "kNN и SVM вместо ручных порогов",
         "b": "Пороги задаются вручную для каждого вида. Обучаемая граница использует всё распределение цветов; сравнение показывает, оправдано ли это."},
    ], {"a": "Требование", "b": "Зачем оно нужно и как выполнено"}, f.tab("Обязательные требования и их обоснование"))

    # 2. Данные
    doc.add_heading("2. Данные", 1)
    add_table(doc, overview, {"species": "Вид", "source": "Источник", "license": "Лицензия", "stages": "Снимков по стадиям",
                              "images": "Всего", "groups": "Независимых групп"}, f.tab("Наборы по видам"))
    for row in overview:
        if row["url"]:
            add_paragraph(doc, f"{row['species']}: {row['source']}, {row['url']}.")
    if any(row["fallback"] for row in overview):
        add_paragraph(doc, "Для видов с источником «Ripe & Unripe Fruits» открытый трёхстадийный набор скачать не удалось, "
                           "поэтому использован набор первой версии проекта: в нём только две стадии и снимки из интернета "
                           "разного качества.")
    add_paragraph(doc, "Стадии исходных наборов приведены к общим: green, Unripe, unripe → незрелый; half_ripened, Half-ripe, "
                       "partially ripe → дозревающий; fully_ripened, Ripe, ripe → спелый. Перезревшие бананы не используются. "
                       "У перца в наборе VegNet нет промежуточной стадии, поэтому для него только две стадии. Из каждой стадии "
                       "взято не больше 300 снимков, точные копии удалены, похожие снимки объединены в группы. Для томатов "
                       "Laboro плоды вырезаны по полигонам разметки: мелкие, обрезанные краем кадра и сильно закрытые листвой "
                       "плоды не брались.")
    if kaggle_summary:
        add_paragraph(doc, f"Набор первой версии «Ripe & Unripe Fruits» проверен на копии. Из {kaggle_summary['total_files']} файлов "
                           f"копиями оказались {kaggle_summary['exact_duplicates']}; ещё {kaggle_summary['label_conflict_files']} файлов "
                           "лежали сразу в нескольких классах. Копии попадали и в обучение, и в тест, поэтому прежняя оценка "
                           "была завышена:")
        add_table(doc, kaggle, KAGGLE_COLUMNS, f.tab("Первая версия проекта при честной проверке (22 класса «стадия + вид»)"))

    # 3. Методы
    doc.add_heading("3. Методы", 1)
    doc.add_heading("Сегментация в HSV", 2)
    add_paragraph(doc, "Исходный порог S > 25 считает объектом любой насыщенный участок, включая листья и цветной стол. Основным "
                       "выбран метод обратной проекции гистограммы H-S: центральный эллипс даёт оценку цветов плода, остальная "
                       "часть кадра даёт цвета фона, для каждого пикселя считается логарифм отношения правдоподобий и добавляется "
                       "приоритет центра кадра. Затем выполняются морфология, выбор центральной компоненты и заливка дыр. "
                       "На однотонном фоне плод сначала находится на всём кадре по отличию от цвета края.")
    add_table(doc, segmentation, SEG_COLUMNS, f.tab("Качество сегментации относительно эталонных полигонов двух независимых разметок"))
    add_paragraph(doc, "Центральный эллипс показывает близкий IoU, потому что в этой проверке плод уже вырезан по рамке и стоит по "
                       "центру; он не следует за контуром и служит только опорной линией. GrabCut почти не повышает IoU, но "
                       "работает намного медленнее, поэтому в цепочку не включён.")
    add_figure(doc, RESULTS_DIR / "segmentation" / "segmentation_examples.png",
               f.fig("До и после: снимок, эталон, исходный и основной методы"))
    doc.add_heading("Признаки", 2)
    add_bullets(doc, [
        "Цвет (62 значения): гистограммы H, S, V внутри маски, средние и СКО каналов. Оттенок сдвинут, чтобы красный не делился границей 0/180; блики исключены.",
        "Текстура (33 значения): LBP двух радиусов, признаки GLCM по четырём углам, градиенты и лапласиан.",
        "Форма (12 значений): округлость, вытянутость, заполнение рамки, сплошность, доля площади и моменты Ху.",
    ])
    doc.add_heading("Классификаторы", 2)
    add_bullets(doc, [
        "Ручные пороги для каждого вида: доли зелёного и цвета спелости в маске (томат и перец: красный, банан: жёлтый, "
        "манго: оранжево-жёлтый), порог 55%. Значения заданы заранее и по данным не подбирались.",
        "kNN и SVM с RBF-ядром: масштабирование, отбор признаков и гиперпараметры подбираются только на обучающей части.",
        "Случайный лес: классификатор первой версии, оставлен для сравнения.",
        "Модель вида: SVM на тех же признаках, не больше 600 снимков на вид, чтобы крупные наборы не перевешивали.",
        "Аугментация: к обучению добавляются две искажённые копии каждого снимка (свет, шум, смаз, перекрытие).",
    ])
    doc.add_heading("Проверка", 2)
    add_paragraph(doc, "Использована 5-кратная вложенная кросс-валидация по группам. Снимки одной группы (один плод или один "
                       "исходный снимок и его близкие копии) всегда находятся в одной части разбиения, иначе точность была бы "
                       "завышена. Различия методов на одних и тех же снимках проверяются точным тестом Макнемара.")

    # 4. Результаты по видам
    doc.add_heading("4. Зрелость: результаты по видам", 1)
    summary_rows = []
    for species in species_list:
        methods = read_csv(RESULTS_DIR / species / "metrics_methods.csv")
        if not methods:
            continue
        summary_rows.append({
            "species": SPECIES_NAMES_RU[species],
            "thresholds": number(find_method(methods, "Ручные пороги", "только"), "f1_macro"),
            "knn": number(find_method(methods, "kNN", "цвет +"), "f1_macro"),
            "svm_color": number(find_method(methods, "SVM", "только цвет"), "f1_macro"),
            "svm_all": number(find_method(methods, "SVM", "цвет +"), "f1_macro"),
            "forest": number(find_method(methods, "Случайный лес", "цвет +"), "f1_macro"),
        })
    add_table(doc, summary_rows, {"species": "Вид", "thresholds": "Ручные пороги", "svm_color": "SVM, цвет",
                                  "svm_all": "SVM, все признаки", "knn": "kNN, все признаки", "forest": "Случайный лес, все"},
              f.tab("Macro-F1 по видам на снимках без искажений"))
    for species in species_list:
        folder = RESULTS_DIR / species
        if not (folder / "metrics_methods.csv").exists():
            continue
        name = SPECIES_NAMES_RU[species]
        doc.add_heading(name, 2)
        ordered = sorted(read_csv(folder / "metrics_methods.csv"), key=lambda r: -number(r, "f1_macro"))
        add_table(doc, ordered, METHOD_COLUMNS, f.tab(f"{name}: сравнение методов"))
        add_figure(doc, folder / "confusion_matrices.png", f.fig(f"{name}: матрицы ошибок (число снимков)"))
        add_table(doc, [r for r in read_csv(folder / "metrics_per_class.csv") if r["method"] != "kNN, цвет + текстура + форма"],
                  CLASS_COLUMNS, f.tab(f"{name}: precision и recall по классам"))
        add_table(doc, read_csv(folder / "mcnemar.csv"), TEST_COLUMNS, f.tab(f"{name}: тест Макнемара"))
        add_figure(doc, folder / "error_examples.png", f.fig(f"{name}: примеры ошибок лучшего метода, истинный класс -> предсказание"))

    # 5. Вид плода
    if species_summary:
        doc.add_heading("5. Распознавание вида и вся цепочка", 1)
        add_paragraph(doc, "Снимков по видам: " + ", ".join(f"{SPECIES_NAMES_RU[k].lower()} {v}"
                                                         for k, v in species_summary["class_counts"].items()) + ".")
        add_table(doc, sorted(read_csv(RESULTS_DIR / "species" / "metrics_methods.csv"), key=lambda r: -number(r, "f1_macro")),
                  METHOD_COLUMNS, f.tab("Распознавание вида: сравнение методов"))
        add_figure(doc, RESULTS_DIR / "species" / "confusion_matrices.png", f.fig("Распознавание вида: матрицы ошибок"))
        add_table(doc, read_csv(RESULTS_DIR / "species" / "end_to_end.csv"), E2E_COLUMNS,
                  f.tab("Цепочка «вид, затем стадия» на отложенных снимках"))
        add_paragraph(doc, "Оговорка: каждый вид взят из своего открытого набора со своей камерой и фоном. Признаки считаются "
                           "только внутри маски плода, но часть различий между наборами (освещение, разрешение) всё равно "
                           "попадает в признаки, поэтому точность распознавания вида на реальной съёмке может быть ниже.")

    # 6. Устойчивость
    doc.add_heading("6. Устойчивость и работа с видео", 1)
    add_paragraph(doc, "Снимки тестовой части искажались: темнота, пересвет, цветной свет, низкий контраст, шум, смаз, перекрытие "
                       "25% кадра. Модели обучены только на обучающей части.")
    mean_rows = []
    for species in species_list:
        means = robustness_means(read_csv(RESULTS_DIR / species / "robustness.csv"))
        if means:
            mean_rows.append({"species": SPECIES_NAMES_RU[species], **{k: v for k, v in means.items()}})
    if mean_rows:
        columns = {"species": "Вид", "Ручные пороги": "Пороги", "SVM, цвет": "SVM, цвет", "SVM, все признаки": "SVM, все",
                   "SVM, цвет, аугм.": "SVM, цвет, аугм.", "SVM, все признаки, аугм.": "SVM, все, аугм."}
        add_table(doc, mean_rows, columns, f.tab("Средний macro-F1 по девяти условиям съёмки"))
    for species in species_list:
        add_figure(doc, RESULTS_DIR / species / "robustness_f1.png",
                   f.fig(f"{SPECIES_NAMES_RU[species]}: macro-F1 при искажениях тестовых снимков"), width=14.0)
    if species_list:
        add_figure(doc, RESULTS_DIR / species_list[0] / "robustness_examples.png", f.fig("Искажения и полученные маски"))
    add_paragraph(doc, f"Скорость измерена на процессоре {cpu_name()} без графического ускорителя, кадр 640x480, один плод в "
                       "кадре. Повторные запуски одного и того же кода давали заметно разную скорость, вероятно из-за режима "
                       "питания и фоновой нагрузки, поэтому таблица показывает один замер, а не предельную скорость.")
    add_table(doc, read_csv(RESULTS_DIR / "video" / "video_metrics.csv"), VIDEO_COLUMNS, f.tab("Проверка на тестовом видео"))
    add_table(doc, read_csv(RESULTS_DIR / "video" / "video_stage_times.csv"), {"stage": "Этап", "ms": "мс"},
              f.tab("Время этапов на один плод"))
    add_paragraph(doc, "Тестовые ролики собраны из снимков, которых не было при обучении: в них подряд идут плоды разных видов и "
                       "стадий, кадр панорамирует и приближается, добавлены шум и колебания яркости. Планов немного, поэтому "
                       "точность по кадрам показывает прежде всего стабильность решения и скорость.")
    if camera:
        add_paragraph(doc, f"Живая проверка с веб-камеры: {camera['frames']} кадров, полная скорость с учётом чтения кадра "
                           f"{camera['end_to_end_fps']} FPS (её ограничивает сама камера), скорость обработки "
                           f"{camera['processing_fps']} FPS.")

    # 7. Выводы
    doc.add_heading("7. Выводы", 1)
    add_bullets(doc, ripeness_conclusions(species_list) + species_conclusions() + robustness_conclusions(species_list))
    doc.add_heading("Ограничения", 2)
    limits = [
        "Метки стадий основаны на внешнем виде, поэтому высокая доля цвета в результате ожидаема. Без лабораторных измерений "
        "(твёрдость, сахар) система оценивает окраску, а не внутреннюю зрелость.",
        "Каждый вид взят из своего набора со своими условиями съёмки; на реальной камере качество нужно проверить отдельно.",
        "Модели работают только с обученными видами и сортами: другой сорт с иной окраской требует своих данных.",
        "При нескольких плодах вплотную или на листве цепочка видит общую область. Для такой съёмки есть режим рамки.",
        "Сильный цветной свет снижает качество. Помогает ровное освещение и ручной баланс белого на камере.",
        "Итоговая конфигурация выбрана на тех же разбиениях, на которых оценена, поэтому её оценка может быть немного оптимистичной.",
    ]
    if not all_own:
        limits.insert(0, "Собственный набор от 60 фото не снят: все результаты получены на открытых наборах из интернета.")
    add_bullets(doc, limits)

    doc.add_heading("8. Код и запуск", 1)
    add_table(doc, [
        {"a": "ripeness/segmentation.py", "b": "Методы сегментации в HSV, поиск плодов на кадре"},
        {"a": "ripeness/features.py", "b": "Признаки цвета, текстуры и формы"},
        {"a": "ripeness/thresholds.py", "b": "Ручные пороги для каждого вида"},
        {"a": "ripeness/pipeline.py", "b": "Общая цепочка: кадрирование, маска, признаки, вид, стадия"},
        {"a": "ripeness/models.py, experiments.py", "b": "kNN, SVM, вложенная кросс-валидация, кэш признаков"},
        {"a": "ripeness/video.py", "b": "Сопровождение плодов на видео, сглаживание вида и стадии"},
        {"a": "prepare_datasets.py", "b": "Сборка наборов по видам из открытых датасетов"},
        {"a": "evaluate_metrics.py, evaluate_species.py, evaluate_segmentation.py, robustness.py, evaluate_video.py",
         "b": "Эксперименты и таблицы этого отчёта"},
        {"a": "train.py, predict.py, video.py, capture.py, app.py", "b": "Обучение, пакетная обработка, камера, съёмка, веб-интерфейс"},
        {"a": "run_all.py", "b": "Полный пересчёт, включая этот отчёт"},
    ], {"a": "Файл", "b": "Назначение"})

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"Отчёт: {OUTPUT}")


if __name__ == "__main__":
    main()
