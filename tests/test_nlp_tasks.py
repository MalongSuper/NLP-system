import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, call, patch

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


class PipelineLoadingTests(unittest.TestCase):
    def test_loads_selected_pipeline_before_entering_workspace(self) -> None:
        with patch("nlp_tasks._get_pipeline") as get_pipeline:
            result = nlp_tasks.load_task_pipeline("classification")

        get_pipeline.assert_called_once_with("text-classification", nlp_tasks.SENTIMENT_MODEL)
        self.assertEqual(result, {"task": "classification", "model": nlp_tasks.SENTIMENT_MODEL})

    def test_loads_tts_model_through_its_custom_loader(self) -> None:
        with patch("nlp_tasks._get_tts_model") as get_tts_model:
            result = nlp_tasks.load_task_pipeline("tts")

        get_tts_model.assert_called_once_with()
        self.assertEqual(result, {"task": "tts", "model": nlp_tasks.TTS_MODEL})

    def test_loads_both_generation_models(self) -> None:
        with patch("nlp_tasks._get_pipeline") as get_pipeline:
            result = nlp_tasks.load_task_pipeline("generation")

        self.assertEqual(
            get_pipeline.call_args_list,
            [
                call("text-generation", nlp_tasks.GENERATION_MODEL),
                call("text2text-generation", nlp_tasks.IMPROVEMENT_MODEL),
            ],
        )
        self.assertEqual(result["task"], "generation")
        self.assertEqual(result["model"], f"{nlp_tasks.GENERATION_MODEL} + {nlp_tasks.IMPROVEMENT_MODEL}")

    def test_rejects_unknown_pipeline(self) -> None:
        with self.assertRaises(ValueError):
            nlp_tasks.load_task_pipeline("not-a-pipeline")

    def test_runs_a_sample_inference_during_warmup(self) -> None:
        with patch("nlp_tasks._get_pipeline"), patch("nlp_tasks._infer") as infer:
            result = nlp_tasks.warm_up_task_pipeline("classification")

        self.assertEqual(result["status"], "ready")
        infer.assert_called_once_with(
            "text-classification",
            nlp_tasks.SENTIMENT_MODEL,
            ["A sample sentence for sentiment analysis."],
            top_k=1,
        )

    def test_warms_both_generation_models(self) -> None:
        with patch("nlp_tasks._get_pipeline"), patch("nlp_tasks._infer") as infer:
            result = nlp_tasks.warm_up_task_pipeline("generation")

        self.assertEqual(result["status"], "ready")
        self.assertEqual(
            [call.args[0] for call in infer.call_args_list],
            ["text-generation", "text2text-generation"],
        )

    def test_retains_all_loaded_pipelines_in_cache(self) -> None:
        transformers = ModuleType("transformers")
        transformers.pipeline = Mock(side_effect=lambda task, model: object())
        nlp_tasks._pipeline_cache.clear()
        try:
            with patch.dict(sys.modules, {"transformers": transformers}):
                nlp_tasks._get_pipeline("task-one", "model-one")
                nlp_tasks._get_pipeline("task-two", "model-two")
                nlp_tasks._get_pipeline("task-three", "model-three")

            self.assertEqual(len(nlp_tasks._pipeline_cache), 3)
        finally:
            nlp_tasks._pipeline_cache.clear()

    def test_pipeline_load_error_includes_missing_dependency(self) -> None:
        transformers = ModuleType("transformers")
        transformers.pipeline = Mock(side_effect=ModuleNotFoundError("No module named 'torchvision'"))
        with patch.dict(sys.modules, {"transformers": transformers}):
            with self.assertRaisesRegex(nlp_tasks.InferenceError, "torchvision"):
                nlp_tasks._get_pipeline("object-detection", nlp_tasks.OBJECT_DETECTION_MODEL)


if __name__ == "__main__":
    unittest.main()
