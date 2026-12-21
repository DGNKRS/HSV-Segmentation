"""Единый стиль графиков для отчёта и приложения."""
import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASS_NAMES_RU, SPECIES_NAMES_RU

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
# Порядок цветов фиксирован: один и тот же метод всегда одного цвета.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#6250d6")
HEAT_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#a9cbf0", "#2a78d6", "#123f78"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def class_label(name):
    return CLASS_NAMES_RU.get(name, SPECIES_NAMES_RU.get(name, name))


def save_figure(fig, path, dpi=160):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def confusion_grid(matrices, classes, path, normalize_note=True):
    """Несколько матриц ошибок рядом. matrices: {название: матрица}."""
    n = len(matrices)
    size = max(3.4, 0.5 * len(classes))
    fig, axes = plt.subplots(1, n, figsize=(size * n + 0.6, size + 0.4), squeeze=False)
    labels = [class_label(c) for c in classes]
    for ax, (title, matrix) in zip(axes[0], matrices.items()):
        totals = matrix.sum(axis=1, keepdims=True).clip(min=1)
        share = matrix / totals
        ax.imshow(share, cmap=HEAT_CMAP, vmin=0, vmax=1)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if len(classes) <= 6 or matrix[i, j] > 0:
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                            color="white" if share[i, j] > 0.55 else TEXT, fontsize=10 if len(classes) <= 6 else 6)
        ax.set_title(title)
        ax.set_xticks(range(len(labels)), labels, rotation=25 if len(classes) <= 6 else 90, ha="right" if len(classes) <= 6 else "center")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Предсказанный класс")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][0].set_ylabel("Истинный класс")
    fig.tight_layout()
    save_figure(fig, path)


def horizontal_bars(labels, values, errors, path, title, xlabel, highlight=None):
    """Горизонтальные столбцы одного ряда с подписью значения."""
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(labels) + 1.1))
    positions = np.arange(len(labels))[::-1]
    colors = [SERIES[0] if highlight is None or i == highlight else "#a9cbf0" for i in range(len(labels))]
    ax.barh(positions, values, color=colors, height=0.62, xerr=errors,
            error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
    for y, value, error in zip(positions, values, errors if errors is not None else [0] * len(values)):
        ax.text(min(value + error + 0.012, 1.02), y, f"{value:.3f}", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 1.1)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    save_figure(fig, path)


def heat_table(row_labels, column_labels, values, path, title):
    """Таблица-тепловая карта значений от 0 до 1."""
    values = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=(1.25 * len(column_labels) + 2.6, 0.46 * len(row_labels) + 1.3))
    ax.imshow(values, cmap=HEAT_CMAP, vmin=0.4, vmax=1.0, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center",
                    color="white" if values[i, j] > 0.8 else TEXT, fontsize=9)
    ax.set_xticks(range(len(column_labels)), column_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", pad=30)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig, path)


def overlay_mask(bgr, mask, color=(40, 230, 90)):
    """Рисует контур маски поверх изображения."""
    canvas = bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(1, round(max(bgr.shape[:2]) / 130))
    cv2.drawContours(canvas, contours, -1, color, thickness, cv2.LINE_AA)
    return canvas


def image_grid(rows, row_titles, column_titles, path, cell=2.0):
    """Сетка изображений BGR или масок. rows: список строк, строка: список изображений."""
    n_rows, n_cols = len(rows), len(rows[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(cell * n_cols + 0.8, cell * n_rows + 0.3), squeeze=False)
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r][c]
            image = rows[r][c]
            if image.ndim == 2:
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0 and column_titles:
                ax.set_title(column_titles[c], fontsize=9)
            if c == 0 and row_titles:
                ax.set_ylabel(row_titles[r], fontsize=9, color=TEXT)
    fig.tight_layout()
    save_figure(fig, path)
