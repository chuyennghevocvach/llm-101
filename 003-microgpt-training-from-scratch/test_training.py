"""Check the dataset, the worked example and an isolated training run."""

import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from string import ascii_lowercase

from microgpt import Value, forward, load_model
from train import (
    Adam, BOUNDARY, CONTEXT, DEFAULT_STEPS, HERE, initialize, name_loss,
    read_names, sample, split_names, tokens,
)


class DataTests(unittest.TestCase):
    def test_original_dataset(self) -> None:
        path = HERE / "names.txt"
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d",
        )
        names = read_names(path)
        self.assertEqual((len(names), len(set(names))), (32033, 29494))
        self.assertEqual(max(map(len, names)), CONTEXT - 1)
        self.assertEqual(set("".join(names)), set(ascii_lowercase))
        training, held_out = split_names(names, DEFAULT_STEPS)
        self.assertEqual(training[0], "emma")
        self.assertEqual((len(training), len(set(held_out))), (1000, 128))
        self.assertTrue(set(training).isdisjoint(held_out))
        full, empty = split_names(names, len(names))
        self.assertCountEqual(full, names)
        self.assertFalse(empty)

    def test_nonoverlap_and_limits(self) -> None:
        names = ["emma", "emma", "ava", "ava"]
        training, held_out = split_names(names, 1)
        self.assertEqual((training, held_out), (["emma"], ["ava"]))
        for steps in (0, len(names) + 1):
            with self.assertRaises(ValueError):
                split_names(names, steps)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "names.txt"
            for content in ("", "ava\n\n", "Ava", "a" * CONTEXT, "a b"):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_names(path)


class TrainingTests(unittest.TestCase):
    def test_shift_and_boundary(self) -> None:
        w = initialize()
        self.assertEqual(tokens("emma"), [26, 4, 12, 12, 0, 26])
        rows = forward([26, 4, 12, 12, 0], w)
        expected = -sum(
            math.log(row[t].data) for row, t in zip(rows, [4, 12, 12, 0, 26], strict=True)
        ) / 5
        self.assertAlmostEqual(name_loss("emma", w).data, expected)
        self.assertEqual(rows[0][4].data, forward([BOUNDARY], w)[0][4].data)
        for ids in ([], [3] * (CONTEXT + 1)):
            with self.assertRaises(ValueError):
                forward(ids, w)

    def test_shared_input(self) -> None:
        x = Value(3.0)
        y = x * x + x
        y.backward()
        self.assertEqual(y.data, 12)
        self.assertEqual(x.grad, 7)

    def test_gradients_and_first_update(self) -> None:
        w = initialize()
        adam = Adam(w)
        loss = name_loss("emma", w)
        self.assertAlmostEqual(loss.data, 3.483277092, places=9)
        loss.backward()
        letter = w["token"][12][0]
        self.assertAlmostEqual(letter.grad, -0.371867907, places=9)
        self.assertAlmostEqual(letter.grad, w["position"][2][0].grad + w["position"][3][0].grad)
        for name, matrix in w.items():
            with self.subTest(matrix=name):
                p = max((x for row in matrix for x in row), key=lambda x: abs(x.grad))
                self.assertNotEqual(p.grad, 0.0)
                original = p.data
                h = 1e-5
                p.data = original - h
                lower = name_loss("emma", w).data
                p.data = original + h
                upper = name_loss("emma", w).data
                p.data = original
                self.assertAlmostEqual(p.grad, (upper - lower) / (2 * h), delta=1e-7)
        adam.update()
        self.assertTrue(all(p.grad == 0.0 for p in adam.params))
        self.assertAlmostEqual(letter.data, 0.142694154, places=9)
        self.assertAlmostEqual(name_loss("emma", w).data, 2.933239609, places=9)

    def test_train_from_scratch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("microgpt.py", "train.py", "names.txt"):
                shutil.copyfile(HERE / name, root / name)
            result = subprocess.run(
                [sys.executable, "-B", "train.py"], cwd=root,
                check=True, capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(result.stdout, (HERE / "training.txt").read_text())
            folder = root / "model"
            self.assertEqual(
                {p.name for p in folder.iterdir()},
                {"config.json", "tokenizer.json", "weights.json"},
            )
            alphabet, saved = load_model(folder)
            self.assertEqual(alphabet, ascii_lowercase)
            self.assertEqual(sum(len(row) for m in saved.values() for row in m), 1072)
            self.assertEqual(sample(saved, random.Random(42)), "maierl")
            path = folder / "tokenizer.json"
            data = json.loads(path.read_text())
            self.assertEqual(data["bos_token_id"], data["eos_token_id"])
            data["bos_token_id"] = 0
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_model(folder)


if __name__ == "__main__":
    unittest.main()
