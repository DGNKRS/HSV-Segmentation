"""Проверки ключевых свойств. Запуск: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ripeness.corruptions import TEST_CONDITIONS, apply_condition
from ripeness.dataset import load_dataset
from ripeness.experiments import make_folds
from ripeness.features import FEATURE_SIZE, color_features, extract_features, feature_slices, lbp_histogram
from ripeness.io_utils import read_image, write_image
from ripeness.models import RipenessModel
from ripeness.pipeline import FruitPredictor, image_features, is_fruit_like, predict_image
from ripeness.segmentation import iou, locate_objects, segment_fruit
from ripeness.thresholds import classify_by_thresholds


def fruit_image(bgr_color, size=200):
    """Круглый плод заданного цвета на светло-сером фоне."""
    image = np.full((size, size, 3), 225, np.uint8)
    cv2.circle(image, (size // 2, size // 2), size // 3, bgr_color, -1, cv2.LINE_AA)
    return image


RED, GREEN, ORANGE, YELLOW = (30, 30, 210), (40, 170, 60), (20, 130, 230), (30, 210, 235)


def noisy(image, seed=0):
    """Шум сенсора: у идеально ровного цвета нет текстуры, и признаки текстуры вырождаются."""
    rng = np.random.default_rng(seed)
    return np.clip(image.astype(np.int16) + rng.integers(-12, 12, image.shape), 0, 255).astype(np.uint8)


def banana_image(bgr_color, size=200):
    """Вытянутый плод на светло-сером фоне."""
    image = np.full((size, size, 3), 225, np.uint8)
    cv2.ellipse(image, (size // 2, size // 2), (size // 3, size // 9), 20, 0, 360, bgr_color, -1, cv2.LINE_AA)
    return image


class SegmentationTests(unittest.TestCase):
    def test_finds_fruit_on_plain_background(self):
        image = fruit_image(RED)
        truth = np.zeros(image.shape[:2], np.uint8)
        cv2.circle(truth, (100, 100), 66, 255, -1)
        self.assertGreater(iou(segment_fruit(image), truth), 0.8)

    def test_locates_two_separate_fruits(self):
        image = np.full((300, 600, 3), 225, np.uint8)
        cv2.circle(image, (150, 150), 70, RED, -1)
        cv2.circle(image, (450, 150), 70, GREEN, -1)
        self.assertEqual(len(locate_objects(image)), 2)


class FeatureTests(unittest.TestCase):
    def test_vector_size_matches_blocks(self):
        image = fruit_image(RED)
        features = extract_features(image, segment_fruit(image))
        self.assertEqual(features.size, FEATURE_SIZE)
        self.assertEqual(feature_slices()["color+texture+shape"].size, FEATURE_SIZE)
        self.assertTrue(np.isfinite(features).all())

    def test_red_is_not_split_by_hue_border(self):
        """Красные оттенки 2 и 178 лежат по разные стороны границы, но должны попасть рядом."""
        mask = np.full((20, 20), 255, np.uint8)
        low = cv2.cvtColor(np.full((20, 20, 3), (2, 200, 200), np.uint8), cv2.COLOR_HSV2BGR)
        high = cv2.cvtColor(np.full((20, 20, 3), (178, 200, 200), np.uint8), cv2.COLOR_HSV2BGR)
        bin_low = np.argmax(color_features(low, mask)[:24])
        bin_high = np.argmax(color_features(high, mask)[:24])
        self.assertLessEqual(abs(int(bin_low) - int(bin_high)), 1)

    def test_lbp_does_not_depend_on_brightness(self):
        gray = np.random.default_rng(0).integers(20, 120, (64, 64), dtype=np.uint8)
        mask = np.full((64, 64), 255, np.uint8)
        np.testing.assert_allclose(lbp_histogram(gray, mask, 1), lbp_histogram(gray + 60, mask, 1))


class ThresholdTests(unittest.TestCase):
    def test_rule_on_clear_colors(self):
        for color, expected in ((RED, "ripe"), (GREEN, "unripe"), (ORANGE, "turning")):
            image = fruit_image(color)
            self.assertEqual(classify_by_thresholds(image, segment_fruit(image)), expected)


class SpeciesThresholdTests(unittest.TestCase):
    def test_same_color_means_different_stage_for_different_species(self):
        image = fruit_image(YELLOW)
        mask = segment_fruit(image)
        self.assertEqual(classify_by_thresholds(image, mask, "banana"), "ripe")
        self.assertEqual(classify_by_thresholds(image, mask, "tomato"), "turning")

    def test_two_stage_species_never_returns_turning(self):
        image = fruit_image(ORANGE)
        mask = segment_fruit(image)
        self.assertIn(classify_by_thresholds(image, mask, "pepper", ["unripe", "ripe"]), ("unripe", "ripe"))


class PredictorTests(unittest.TestCase):
    """Вид, затем стадия: модели обучаются на синтетических плодах."""

    @classmethod
    def setUpClass(cls):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # Игрушечные модели учатся на восьми снимках, поэтому берут только цвет: так тест не зависит
        # от случайного шума в текстуре.
        columns = feature_slices()["color"]

        def features(image):
            # Как при обучении на настоящих данных: кадрирование, затем сегментация.
            return image_features(image)[0][columns]

        def fit(samples):
            X = np.array([features(noisy(img, k)) for img, _ in samples for k in range(4)])
            y = np.array([label for _, label in samples for _ in range(4)])
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)

        all_features = "color"
        species = fit([(fruit_image(RED), "tomato"), (fruit_image(GREEN), "tomato"),
                       (banana_image(YELLOW), "banana"), (banana_image(GREEN), "banana")])
        tomato = fit([(fruit_image(RED), "ripe"), (fruit_image(GREEN), "unripe"), (fruit_image(ORANGE), "turning")])
        banana = fit([(banana_image(YELLOW), "ripe"), (banana_image(GREEN), "unripe")])
        cls.predictor = FruitPredictor(
            RipenessModel(species, all_features, ["tomato", "banana"]),
            {"tomato": RipenessModel(tomato, all_features, ["unripe", "turning", "ripe"]),
             "banana": RipenessModel(banana, all_features, ["unripe", "ripe"])})

    def test_species_then_stage(self):
        result = predict_image(noisy(banana_image(YELLOW), 9), self.predictor)
        self.assertEqual((result.species, result.label), ("banana", "ripe"))
        self.assertNotIn("turning", result.probabilities)
        result = predict_image(noisy(fruit_image(RED), 9), self.predictor)
        self.assertEqual((result.species, result.label), ("tomato", "ripe"))

    def test_manual_species_overrides_recognition(self):
        result = predict_image(noisy(fruit_image(RED), 9), self.predictor, species="banana")
        self.assertEqual(result.species, "banana")
        self.assertTrue(result.species_forced)

    def test_video_analyzer_reports_species(self):
        from ripeness.video import VideoAnalyzer

        frame = np.full((480, 640, 3), 225, np.uint8)
        cv2.ellipse(frame, (320, 240), (95, 32), 20, 0, 360, YELLOW, -1, cv2.LINE_AA)
        frame = noisy(frame, 9)
        analyzer = VideoAnalyzer(self.predictor, mode="box")
        for _ in range(3):
            objects = analyzer.process(frame).objects
        self.assertEqual((objects[0]["species"], objects[0]["label"]), ("banana", "ripe"))


class EmptySceneTests(unittest.TestCase):
    def test_gray_scene_is_rejected_and_fruit_is_accepted(self):
        empty = np.full((200, 200, 3), 150, np.uint8)
        self.assertFalse(is_fruit_like(empty, segment_fruit(empty)))
        fruit = fruit_image(GREEN)
        self.assertTrue(is_fruit_like(fruit, segment_fruit(fruit)))


class CorruptionTests(unittest.TestCase):
    def test_all_conditions_keep_image_shape(self):
        image = fruit_image(RED)
        for condition in TEST_CONDITIONS:
            result = apply_condition(image, condition, np.random.default_rng(0))
            self.assertEqual(result.shape, image.shape)
            self.assertEqual(result.dtype, np.uint8)


class LeakageTests(unittest.TestCase):
    def make_dataset(self, root):
        rng = np.random.default_rng(0)
        for label in ("unripe", "turning", "ripe"):
            for fruit in range(4):
                base = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
                for shot in range(2):
                    image = cv2.resize(np.roll(base, shot, axis=0), (64, 64), interpolation=cv2.INTER_NEAREST)
                    write_image(root / label / f"{label}{fruit}__{shot}.png", image)

    def test_shots_of_one_fruit_stay_in_one_part(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_dataset(root)
            items = load_dataset(root).items
            y = np.array([i.label for i in items])
            groups = np.array([i.group for i in items])
            for train, test in make_folds(y, groups, n_splits=3):
                self.assertFalse(set(groups[train]) & set(groups[test]))

    def test_exact_copy_and_label_conflict_are_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(1)
            shared = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            copied = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            write_image(root / "ripe" / "a.png", shared)
            write_image(root / "unripe" / "b.png", shared)
            write_image(root / "ripe" / "c.png", copied)
            write_image(root / "ripe" / "d.png", copied)
            info = load_dataset(root)
            self.assertEqual(info.label_conflicts, 2)
            self.assertEqual(info.exact_duplicates, 1)
            self.assertEqual(len(info.items), 1)

    def test_cyrillic_path_is_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "снимок томата.jpg"
            write_image(path, fruit_image(RED))
            self.assertIsNotNone(read_image(path))


if __name__ == "__main__":
    unittest.main()
