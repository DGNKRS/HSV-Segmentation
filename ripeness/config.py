"""Общие константы проекта: пути, виды плодов, стадии, размеры."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Три стадии зрелости. Порядок задаёт порядок строк в таблицах и матрицах ошибок.
CLASSES = ("unripe", "turning", "ripe")
CLASS_NAMES_RU = {
    "unripe": "Незрелый",
    "turning": "Дозревающий",
    "ripe": "Спелый",
}

# Виды плодов. Для каждого вида своя модель зрелости и свои ручные пороги.
SPECIES = ("tomato", "banana", "mango", "pepper")
SPECIES_NAMES_RU = {
    "tomato": "Томат",
    "banana": "Банан",
    "mango": "Манго",
    "pepper": "Перец",
}

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                    # скачанные архивы открытых наборов
SPECIES_DIR = DATA_DIR / "species"            # data/species/<вид>/<стадия>/*.jpg
SPECIES_MASKS_DIR = DATA_DIR / "species_masks"
OWN_DATASET = DATA_DIR / "own"                # собственные фото: data/own/<вид>/<стадия>/*.jpg
TOMATO_DATASET = DATA_DIR / "tomato_3class"   # томаты из segmentation/: внешняя проверка
KAGGLE_DATASET = ROOT / "Ripe & Unripe Fruits"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / ".cache"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Минимум из задания РК2: 60 фото, то есть по 20 на каждую из трёх стадий.
OWN_TARGET_PER_CLASS = 20

# Сегментация работает на уменьшенном кадре: так быстрее и мельче шум.
WORK_SIZE = 256
# Объект для текстурных признаков приводится к одному размеру.
TEXTURE_SIZE = 128


def species_dataset(species):
    """Папка набора вида: собственные снимки, как только их хватает, иначе открытый набор."""
    own = OWN_DATASET / species
    if own.exists():
        counts = [len([p for p in (own / c).glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS])
                  for c in CLASSES if (own / c).exists()]
        if len(counts) >= 2 and min(counts) >= OWN_TARGET_PER_CLASS:
            return own
    return SPECIES_DIR / species
