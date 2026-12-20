"""Check the saved checkpoint, causal predictions and the reader example."""

import contextlib
import copy
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from inference import MODEL_DIR, PROMPT, encode, generate, main, predict, score
from microgpt import forward, load_model


class TestKite(unittest.TestCase):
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
            data["eos_token_id"] = 0
            tokens.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "end marker"):
                load_model(folder)
            data["eos_token_id"] = len(self.alphabet)
            data["token_to_id"]["T"] = data["token_to_id"]["M"]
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
        """Later characters must never change an earlier prediction."""
        stories = [
            f"{PROMPT} {name} {verb}."
            for name in ("Tom", "Mia")
            for verb in ("ran", "stood")
        ]
        for story in stories + ["Mia ran.", "T" * 48]:
            ids = encode(story, self.alphabet)
            rows = forward(ids, self.w)
            self.assertEqual(len(rows), len(ids))
            for length, row in enumerate(rows, 1):
                with self.subTest(story=story, length=length):
                    actual = predict(ids[:length], self.w)
                    self.assertEqual(len(actual), len(self.alphabet) + 1)
                    self.assertAlmostEqual(sum(actual), 1.0, places=12)
                    self.assertEqual(actual, row)

    def test_fixed_weights(self) -> None:
        """Scoring and generation must leave all the weights unchanged."""
        before = copy.deepcopy(self.w)
        score(PROMPT, " Tom", self.alphabet, self.w)
        generate(PROMPT, self.alphabet, self.w)
        self.assertEqual(self.w, before)

    def test_article_predictions(self) -> None:
        """Reproduce the article's extra comparisons beyond the printed trace."""
        # Each suffix includes the exact spaces typed before the next prediction.
        cases = [
            ("The ", "r", "97.03%"),
            (PROMPT + " M", "i", "98.13%"),
            (PROMPT + " Tom ", "s", "49.99%"),
            (PROMPT + " Tom ", "r", "46.79%"),
            (PROMPT + " Mia ", "s", "49.06%"),
            (PROMPT + " Mia ", "r", "47.69%"),
            (PROMPT + " Mia stood.", None, "96.86%"),
        ]
        for prefix, char, expected in cases:
            with self.subTest(prefix=prefix, char=char):
                ids = encode(prefix, self.alphabet)
                row = predict(ids, self.w)
                target = len(self.alphabet) if char is None else self.alphabet.index(char)
                self.assertEqual(f"{row[target]:.2%}", expected)

    def test_scoring_and_decoding(self) -> None:
        """Scoring follows Tom while greedy generation chooses Mia."""
        a, w = self.alphabet, self.w
        chance = score(PROMPT, " Tom", a, w)
        self.assertEqual(f"{chance:.6%}", "37.333032%")
        text = generate(PROMPT, a, w)
        self.assertEqual(text, PROMPT + " Mia stood.")
        self.assertIn("44 <end>", self.out.getvalue())
        # Supply only the space and T. Greedy decoding must finish the name.
        self.assertEqual(generate(PROMPT + " T", a, w), PROMPT + " Tom stood.")

    def test_limits_and_unknown_input(self) -> None:
        """Exercise the context boundary, generation limit and unsupported characters."""
        a, w = self.alphabet, self.w
        self.assertEqual(generate(PROMPT, a, w, 0), PROMPT)
        self.assertEqual(generate(PROMPT, a, w, 1), PROMPT + " ")
        self.assertEqual(generate(PROMPT, a, w, 2), PROMPT + " M")
        full = "T" * len(w["position"])
        self.assertEqual(generate(full, a, w, 8), generate(full, a, w, 1))
        for prompt in ("", full + "T", "?"):
            with self.assertRaises(ValueError):
                generate(prompt, a, w)
        with self.assertRaises(ValueError):
            score(PROMPT, "", a, w)
        with self.assertRaises(ValueError):
            score(full, " T", a, w)

    def test_example(self) -> None:
        """Keep the saved reader example in sync with the program."""
        main()
        expected = Path(__file__).with_name("example.txt").read_text(encoding="utf-8")
        self.assertEqual(self.out.getvalue(), expected)


if __name__ == "__main__":
    unittest.main()
