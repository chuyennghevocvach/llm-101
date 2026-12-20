"""Exercise training without reading or replacing any local experiment."""

import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from train import Adam, CONTEXT, HERE, initialize, story_loss
from microgpt import Value, forward, load_model, save_model

LESSON_002 = HERE.parent / "002-microgpt-inference-from-scratch"
STORIES = (HERE / "stories.txt").read_text(encoding="utf-8").splitlines()
ALPHABET = "".join(sorted(set("".join(STORIES))))


class TrainingTests(unittest.TestCase):
    def test_shared_input(self) -> None:
        x = Value(3.0)
        y = x * x + x
        y.backward()
        self.assertEqual(y.data, 12)
        self.assertEqual(x.grad, 7)

    def test_shift_and_end(self) -> None:
        w = initialize(20, random.Random(42))
        rows = forward([3, 13, 11], w)  # Tom
        expected = -sum(math.log(row[t].data) for row, t in zip(rows, [13, 11, 19])) / 3
        self.assertAlmostEqual(story_loss("Tom", ALPHABET, w).data, expected)
        self.assertEqual(rows[0][13].data, forward([3], w)[0][13].data)
        for ids in ([], [3] * (CONTEXT + 1)):
            with self.assertRaises(ValueError):
                forward(ids, w)

    def test_gradients_and_first_update(self) -> None:
        w = initialize(20, random.Random(42))
        adam = Adam(w)
        story = STORIES[0]
        loss = story_loss(story, ALPHABET, w)
        loss.backward()
        period = w["token"][1][0]
        self.assertAlmostEqual(period.grad, 0.000843723, places=9)
        for name, matrix in w.items():
            with self.subTest(matrix=name):
                p = max((x for row in matrix for x in row), key=lambda x: abs(x.grad))
                self.assertNotEqual(p.grad, 0.0)
                original = p.data
                h = 1e-5
                p.data = original - h
                lower = story_loss(story, ALPHABET, w).data
                p.data = original + h
                upper = story_loss(story, ALPHABET, w).data
                p.data = original
                self.assertAlmostEqual(p.grad, (upper - lower) / (2 * h), delta=1e-7)
        adam.update()
        self.assertTrue(all(p.grad == 0.0 for p in adam.params))
        self.assertAlmostEqual(period.data, -0.041695631, places=9)
        self.assertAlmostEqual(story_loss(story, ALPHABET, w).data, 2.740908, places=6)

    def test_round_trip_with_a_different_alphabet(self) -> None:
        alphabet = " ba"
        weights = initialize(len(alphabet) + 1, random.Random(7))
        with tempfile.TemporaryDirectory() as folder:
            save_model(Path(folder), alphabet, weights)
            restored, loaded = load_model(Path(folder))
        self.assertEqual(restored, alphabet)
        before = forward([1, 2], weights)
        after = forward([1, 2], loaded)
        for original, saved in zip(before, after, strict=True):
            self.assertEqual([p.data for p in saved], [p.data for p in original])


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Train from just these three files, without an existing checkpoint.
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        training = Path(folder.name)
        for name in ("microgpt.py", "train.py", "stories.txt"):
            shutil.copyfile(HERE / name, training / name)
        result = subprocess.run(
            [sys.executable, "-B", "train.py"], cwd=training,
            check=True, capture_output=True, text=True,
        )
        cls.trace = result.stdout
        cls.saved_dir = training / "model"

    def test_training_from_scratch(self) -> None:
        self.assertEqual(self.trace, (HERE / "training.txt").read_text())
        self.assertEqual(
            {p.name for p in self.saved_dir.iterdir()},
            {"config.json", "tokenizer.json", "weights.json"},
        )
        alphabet, saved = load_model(self.saved_dir)
        self.assertEqual(alphabet, ALPHABET)
        initial = initialize(20, random.Random(42))
        unchanged = []
        count = 0
        for name, matrix in saved.items():
            for i, row in enumerate(matrix):
                for j, weight in enumerate(row):
                    count += 1
                    if weight.data == initial[name][i][j].data:
                        unchanged.append((name, i, j))
        self.assertEqual(count, 1216)
        unused = [("token", 19)] + [("position", i) for i in range(44, 48)]
        self.assertEqual(unchanged, [(m, i, j) for m, i in unused for j in range(8)])

    @unittest.skipUnless(LESSON_002.is_dir(), "requires chapter 002")
    def test_checkpoint_with_lesson_002(self) -> None:
        reference_dir = LESSON_002 / "model"
        for name in ("config.json", "tokenizer.json"):
            self.assertEqual(
                (self.saved_dir / name).read_bytes(), (reference_dir / name).read_bytes()
            )
        _, saved = load_model(self.saved_dir)
        _, reference = load_model(reference_dir)
        for name, matrix in saved.items():
            for i, row in enumerate(matrix):
                for j, weight in enumerate(row):
                    self.assertTrue(
                        math.isclose(
                            weight.data, reference[name][i][j].data,
                            rel_tol=1e-9, abs_tol=1e-10,
                        ),
                        f"{name}[{i}][{j}] differs from the reference",
                    )

        # Only chapter 002's own code and our freshly trained checkpoint.
        with tempfile.TemporaryDirectory() as folder:
            inference = Path(folder)
            for name in ("microgpt.py", "inference.py"):
                shutil.copyfile(LESSON_002 / name, inference / name)
            result = subprocess.run(
                [sys.executable, "-B", "inference.py", str(self.saved_dir)],
                cwd=inference, check=True, capture_output=True, text=True,
            )
            self.assertEqual(result.stdout, (LESSON_002 / "example.txt").read_text())


if __name__ == "__main__":
    unittest.main()
