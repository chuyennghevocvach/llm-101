"""Check the saved checkpoint, causal predictions and the reader example."""

import contextlib
import copy
import io
import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from inference import MODEL_DIR, encode, generate, main, predict, score
from microgpt import forward, load_model


class TestNames(unittest.TestCase):
    def setUp(self) -> None:
        self.alphabet, self.w = load_model(MODEL_DIR)
        self.out = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.out))

    def test_model_files(self) -> None:
        self.assertEqual(
            {p.name for p in MODEL_DIR.iterdir()},
            {"config.json", "tokenizer.json", "weights.json"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = shutil.copytree(MODEL_DIR, Path(tmp) / "model")
            tokens = folder / "tokenizer.json"
            data = json.loads(tokens.read_text(encoding="utf-8"))
            # JSON object order must not determine an ID.
            data["token_to_id"] = dict(reversed(data["token_to_id"].items()))
            tokens.write_text(json.dumps(data), encoding="utf-8")
            alphabet, weights = load_model(folder)
            self.assertEqual(alphabet, self.alphabet)
            self.assertEqual(predict([1], weights), predict([1], self.w))
            data["bos_token_id"] = 0
            tokens.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shared"):
                load_model(folder)
            data["bos_token_id"] = 26
            data["eos_token_id"] = 0
            tokens.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "end marker"):
                load_model(folder)
            data["eos_token_id"] = len(self.alphabet)
            data["token_to_id"]["e"] = data["token_to_id"]["m"]
            tokens.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_model(folder)

    def test_checkpoint_dimensions_and_missing_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = shutil.copytree(MODEL_DIR, Path(tmp) / "model")
            config = folder / "config.json"
            settings = json.loads(config.read_text(encoding="utf-8"))
            settings["context_length"] += 1
            config.write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "position"):
                load_model(folder)
            shutil.copyfile(MODEL_DIR / config.name, config)
            (folder / "weights.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load_model(folder)

    def test_causal_predictions(self) -> None:
        """One pass must agree with calling the model on each prefix."""
        self.assertEqual(encode("", self.alphabet), [26])
        self.assertEqual(encode("emma", self.alphabet), [26, 4, 12, 12, 0])
        for name in ("emma", "emili", "maierl", "m" * 15):
            ids = encode(name, self.alphabet)
            rows = forward(ids, self.w)
            self.assertEqual(len(rows), len(ids))
            for length, row in enumerate(rows, 1):
                self.assertEqual(len(row), 27)
                self.assertAlmostEqual(sum(row), 1.0, places=12)
                self.assertEqual(row, predict(ids[:length], self.w))

    def test_article_predictions(self) -> None:
        for prefix, token, expected in [
            ("em", 8, "25.07%"), ("em", 12, "1.51%"), ("am", 8, "24.83%"),
            ("emm", 8, "31.17%"), ("emma", 13, "18.77%"), ("emma", 26, "4.56%"),
            ("emi", 11, "11.19%"), ("emil", 8, "31.57%"), ("emili", 26, "18.66%"),
        ]:
            with self.subTest(prefix=prefix, token=token):
                row = predict(encode(prefix, self.alphabet), self.w)
                self.assertEqual(f"{row[token]:.2%}", expected)

    def test_score_includes_stop(self) -> None:
        a, w = self.alphabet, self.w
        self.assertAlmostEqual(score("emma", a, w), 3.90528335779e-7, places=16)
        self.assertEqual(score("", a, w), predict([26], w)[26])

    def test_generation_and_fixed_weights(self) -> None:
        a, w = self.alphabet, self.w
        before = copy.deepcopy(w)
        self.assertEqual(generate("em", a, w), "emili")
        self.assertEqual(generate("emma", a, w), "emmani")
        self.assertEqual(generate("", a, w, random.Random(42)), "maierl")
        score("emma", a, w)
        self.assertEqual(w, before)

    def test_limits_and_unknown_input(self) -> None:
        a, w = self.alphabet, self.w
        for invalid in ("m" * 16, "Emma", "em "):
            with self.assertRaises(ValueError):
                generate(invalid, a, w)
            with self.assertRaises(ValueError):
                score(invalid, a, w)
        for ids in ([], [-1], [27]):
            with self.assertRaises(ValueError):
                forward(ids, w)
        # At the last position a letter means cutoff, a boundary means stop.
        for letter in a:
            prefix = letter * 15
            row = predict(encode(prefix, a), w)
            winner = row.index(max(row))
            expected = prefix if winner == 26 else prefix + a[winner] + "..."
            self.assertEqual(generate(prefix, a, w), expected)

    def test_example(self) -> None:
        main()
        expected = Path(__file__).with_name("example.txt").read_text(encoding="utf-8")
        self.assertEqual(self.out.getvalue(), expected)


if __name__ == "__main__":
    unittest.main()
