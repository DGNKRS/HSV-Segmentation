"""Загрузка набора данных: папка <набор>/<класс>/<файлы>.

Главная задача модуля: не допустить утечки данных. Если копии одного снимка лежат
и в обучении, и в тесте, точность получается завышенной. Поэтому у каждого файла
есть номер группы, а файлы одной группы всегда попадают в одну часть разбиения:
- часть имени до "__" задаёт группу (один плод или один исходный снимок);
- похожие снимки (перцептивный хеш) объединяются в группу автоматически;
- точные копии удаляются, копии с разными классами удаляются полностью.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import IMAGE_EXTENSIONS
from .io_utils import read_image

HASH_SIZE = 16
# Снимки считаются почти одинаковыми, если различаются не более 20 битов из 256.
NEAR_DUPLICATE_BITS = 20


@dataclass
class Item:
    path: Path
    label: str
    group: str


@dataclass
class DatasetInfo:
    items: list
    total_files: int = 0
    exact_duplicates: int = 0
    label_conflicts: int = 0
    unreadable: int = 0
    near_duplicate_merges: int = 0


def perceptual_hash(image):
    """dHash: знаки разности соседних пикселей уменьшенного кадра, 256 битов."""
    small = cv2.resize(image, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return np.packbits(gray[:, 1:] > gray[:, :-1])


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def load_dataset(root, classes=None):
    """Сканирует набор и возвращает DatasetInfo со списком уникальных файлов."""
    root = Path(root)
    if not root.exists():
        return DatasetInfo(items=[])
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    if classes is not None:
        known = {p.name: p for p in folders}
        folders = [known[c] for c in classes if c in known]

    info = DatasetInfo(items=[])
    by_digest = {}
    for folder in folders:
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            info.total_files += 1
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            by_digest.setdefault(digest, []).append((path, folder.name))

    candidates = []
    for copies in by_digest.values():
        labels = {label for _, label in copies}
        if len(labels) > 1:
            # Один и тот же файл в разных классах: разметке верить нельзя.
            info.label_conflicts += len(copies)
            continue
        info.exact_duplicates += len(copies) - 1
        candidates.append(copies[0])
    candidates.sort(key=lambda c: str(c[0]))

    items, hashes = [], []
    for path, label in candidates:
        image = read_image(path)
        if image is None:
            info.unreadable += 1
            continue
        group = path.stem.split("__")[0] if "__" in path.stem else path.stem
        items.append(Item(path, label, f"{label}/{group}" if "__" not in path.stem else group))
        hashes.append(perceptual_hash(image))

    if items:
        info.near_duplicate_merges = _merge_near_duplicates(items, np.array(hashes))
    info.items = items
    return info


def _merge_near_duplicates(items, hashes):
    """Объединяет группы похожих снимков. Возвращает число выполненных объединений."""
    forest = _UnionFind(len(items))
    names = {}
    for i, item in enumerate(items):
        if item.group in names:
            forest.union(i, names[item.group])
        names.setdefault(item.group, i)

    merges = 0
    for i in range(len(items) - 1):
        distance = np.bitwise_count(hashes[i + 1:] ^ hashes[i]).sum(axis=1)
        for offset in np.flatnonzero(distance <= NEAR_DUPLICATE_BITS):
            j = i + 1 + int(offset)
            if forest.find(i) != forest.find(j):
                forest.union(i, j)
                merges += 1
    for i, item in enumerate(items):
        item.group = f"group{forest.find(i)}"
    return merges


def species_items(roots, cap=None, seed=0):
    """Снимки нескольких видов с меткой вида. roots: {вид: [папки наборов]}.

    cap ограничивает число снимков вида, чтобы крупные наборы не перевешивали.
    Группы получают префикс вида: одинаковые имена в разных наборах не смешиваются.
    """
    rng = np.random.default_rng(seed)
    result = []
    for species, folders in roots.items():
        items = []
        for folder in folders:
            for item in load_dataset(folder).items:
                items.append(Item(item.path, species, f"{species}/{folder.name}/{item.group}"))
        if cap is not None and len(items) > cap:
            items = [items[i] for i in sorted(rng.choice(len(items), size=cap, replace=False))]
        result.extend(items)
    return result


def class_counts(items):
    counts = {}
    for item in items:
        counts[item.label] = counts.get(item.label, 0) + 1
    return counts
