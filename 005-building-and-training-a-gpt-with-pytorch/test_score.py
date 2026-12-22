"""Check the apple grader with fixed replies, without running TinyGPT."""

import json
import unittest
from pathlib import Path

from inference import score


class ScoreTests(unittest.TestCase):
    def test_constant_replies_on_eight_questions(self) -> None:
        path = Path(__file__).with_name("request.json")
        questions = json.loads(path.read_text(encoding="utf-8"))["questions"]
        self.assertEqual(len(questions), 8)

        # Four questions start with three apples. Giving one away leaves two.
        # In "two appl" the fourth character marks the end of the word.
        # Remove the space and everything after it, and all four points vanish.
        for reply, points in [("two appl", 4), ("two", 0)]:
            with self.subTest(reply=reply):
                total = sum(score(reply, q["expected"]) for q in questions)
                self.assertEqual(total, points)

    def test_first_word_and_separator(self) -> None:
        self.assertEqual(score("three ", "three"), 1)
        for reply in ("two cats", "Two, yes", "TWO."):
            with self.subTest(reply=reply):
                self.assertEqual(score(reply, "two"), 1)
        for reply in ("twoapple", "two!", "say two ", "three "):
            with self.subTest(reply=reply):
                self.assertEqual(score(reply, "two"), 0)


if __name__ == "__main__":
    unittest.main()
