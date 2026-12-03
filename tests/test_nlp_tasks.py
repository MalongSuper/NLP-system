import unittest
from unittest.mock import patch

import nlp_tasks


class SentimentFormattingTests(unittest.TestCase):
    def test_sentiment_result_contains_both_percentages(self) -> None:
        result = nlp_tasks._format_sentiment(
            [
                {"label": "POSITIVE", "score": 0.87},
                {"label": "NEGATIVE", "score": 0.13},
            ]
        )

        self.assertEqual(result["label"], "POSITIVE")
        self.assertEqual(result["confidence"], 0.87)
        self.assertEqual(result["positive"], 0.87)
        self.assertEqual(result["negative"], 0.13)

    def test_classifies_each_sentence_in_a_batch(self) -> None:
        predictions = [
            [{"label": "POSITIVE", "score": 0.9}, {"label": "NEGATIVE", "score": 0.1}],
            [{"label": "NEGATIVE", "score": 0.8}, {"label": "POSITIVE", "score": 0.2}],
        ]
        with patch("nlp_tasks._infer", return_value=predictions) as inference:
            results = nlp_tasks.classify_texts(["A good day.", "A bad day."])

        inference.assert_called_once()
        self.assertEqual([item["label"] for item in results], ["POSITIVE", "NEGATIVE"])
        self.assertEqual([item["text"] for item in results], ["A good day.", "A bad day."])

    def test_rejects_unexpected_sentiment_label(self) -> None:
        with self.assertRaises(nlp_tasks.InferenceError):
            nlp_tasks._format_sentiment([{"label": "NEUTRAL", "score": 1.0}])


class GenerationTests(unittest.TestCase):
    def test_continuation_returns_generated_part_only(self) -> None:
        with patch(
            "nlp_tasks._infer",
            return_value=[{"generated_text": "A new continuation."}],
        ) as inference:
            result = nlp_tasks.generate_text("The original sentence.", "", "continue")

        self.assertEqual(result, "A new continuation.")
        self.assertEqual(inference.call_args.args[0], "text-generation")

    def test_improvement_uses_context_model(self) -> None:
        with patch(
            "nlp_tasks._infer",
            return_value=[{"generated_text": "A clearer version."}],
        ) as inference:
            result = nlp_tasks.generate_text("rough draft", "project notes", "improve")

        self.assertEqual(result, "A clearer version.")
        self.assertEqual(inference.call_args.args[0], "text2text-generation")
        self.assertIn("project notes", inference.call_args.args[2])

    def test_rejects_unknown_voice_without_loading_a_model(self) -> None:
        with patch("nlp_tasks._get_tts_model") as load_model:
            with self.assertRaises(ValueError):
                nlp_tasks.synthesize_speech("Hello", "female-australia")

        load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
