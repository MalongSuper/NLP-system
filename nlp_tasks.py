import base64
import io
import logging
import tempfile
from pathlib import Path
from threading import Lock
from typing import Any


logger = logging.getLogger(__name__)

SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
GENERATION_MODEL = "gpt2"
IMPROVEMENT_MODEL = "google/flan-t5-small"
TTS_MODEL = "parler-tts/parler-tts-mini-v1"
ASR_MODEL = "facebook/wav2vec2-base-960h"
IMAGE_CLASSIFICATION_MODEL = "google/vit-base-patch16-224"
SEGMENTATION_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
OBJECT_DETECTION_MODEL = "facebook/detr-resnet-50"
QA_MODEL = "distilbert/distilbert-base-cased-distilled-squad"

PIPELINE_MODELS = {
    "classification": ("text-classification", SENTIMENT_MODEL),
    "generation": ("text-generation", GENERATION_MODEL),
    "asr": ("automatic-speech-recognition", ASR_MODEL),
    "image-classification": ("image-classification", IMAGE_CLASSIFICATION_MODEL),
    "segmentation": ("image-segmentation", SEGMENTATION_MODEL),
    "detection": ("object-detection", OBJECT_DETECTION_MODEL),
    "qa": ("question-answering", QA_MODEL),
}

VOICE_DESCRIPTIONS = {
    "female-us": "A female speaker with a clear, conversational United States English accent.",
    "male-us": "A male speaker with a clear, conversational United States English accent.",
    "female-uk": "A female speaker with a clear, conversational British English accent.",
    "male-uk": "A male speaker with a clear, conversational British English accent.",
    "female-canada": "A female speaker with a clear, conversational Canadian English accent.",
    "male-canada": "A male speaker with a clear, conversational Canadian English accent.",
}

_pipeline_cache: dict[tuple[str, str], Any] = {}
_pipeline_lock = Lock()
_tts_cache: tuple[Any, Any] | None = None
_tts_lock = Lock()


class InferenceError(RuntimeError):
    pass


def load_task_pipeline(task_name: str) -> dict[str, str]:
    if task_name == "tts":
        _get_tts_model()
        return {"task": task_name, "model": TTS_MODEL}
    pipeline_info = PIPELINE_MODELS.get(task_name)
    if pipeline_info is None:
        raise ValueError(f"Unknown pipeline: {task_name}")
    task, model_name = pipeline_info
    _get_pipeline(task, model_name)
    if task_name == "generation":
        _get_pipeline("text2text-generation", IMPROVEMENT_MODEL)
        model_name = f"{model_name} + {IMPROVEMENT_MODEL}"
    return {"task": task_name, "model": model_name}


def warm_up_task_pipeline(task_name: str) -> dict[str, str]:
    pipeline_info = load_task_pipeline(task_name)
    try:
        if task_name == "classification":
            _infer("text-classification", SENTIMENT_MODEL, ["A sample sentence for sentiment analysis."], top_k=1)
        elif task_name == "generation":
            _infer(
                "text-generation",
                GENERATION_MODEL,
                "A sample text",
                max_new_tokens=2,
                do_sample=False,
                pad_token_id=50256,
            )
            _infer(
                "text2text-generation",
                IMPROVEMENT_MODEL,
                "Improve this sample: A clear, simple sentence.",
                max_new_tokens=4,
                do_sample=False,
            )
        elif task_name == "tts":
            synthesize_speech("The speech pipeline is ready.", "female-us")
        elif task_name == "asr":
            import numpy as np

            _infer(
                "automatic-speech-recognition",
                ASR_MODEL,
                {"array": np.zeros(16000, dtype=np.float32), "sampling_rate": 16000},
            )
        elif task_name in {"image-classification", "segmentation", "detection"}:
            from PIL import Image

            sample = Image.new("RGB", (224, 224), color=(112, 142, 188))
            if task_name == "image-classification":
                _infer("image-classification", IMAGE_CLASSIFICATION_MODEL, sample)
            elif task_name == "segmentation":
                _infer("image-segmentation", SEGMENTATION_MODEL, sample)
            else:
                _infer("object-detection", OBJECT_DETECTION_MODEL, sample)
        elif task_name == "qa":
            _infer(
                "question-answering",
                QA_MODEL,
                question="What color is the sample?",
                context="The sample pipeline uses a blue object.",
            )
    except InferenceError:
        raise
    except Exception as error:
        logger.exception("Warm-up inference failed for %s.", task_name)
        raise InferenceError(f"Could not warm up the {task_name} pipeline.") from error
    return {**pipeline_info, "status": "ready"}


def _get_pipeline(task: str, model_name: str) -> Any:
    key = (task, model_name)
    with _pipeline_lock:
        cached = _pipeline_cache.get(key)
        if cached is not None:
            return cached
        try:
            from transformers import pipeline

            model = pipeline(task, model=model_name)
        except Exception as error:
            logger.exception("Could not load the %s model.", task)
            raise InferenceError(
                f"Could not load the {task} model '{model_name}': {error}"
            ) from error
        _pipeline_cache[key] = model
        return model


def _infer(task: str, model_name: str, *args: Any, **kwargs: Any) -> Any:
    try:
        return _get_pipeline(task, model_name)(*args, **kwargs)
    except InferenceError:
        raise
    except Exception as error:
        logger.exception("Inference failed for the %s task.", task)
        raise InferenceError(
            f"The {task} model could not process this input. Check the file format and try again."
        ) from error


def _label_name(label: str) -> str:
    normalized = label.strip().lower().replace("-", "_")
    if "positive" in normalized or normalized == "label_1":
        return "positive"
    if "negative" in normalized or normalized == "label_0":
        return "negative"
    raise InferenceError(f"Unexpected sentiment label from the model: {label}")


def _format_sentiment(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    scores = {"positive": 0.0, "negative": 0.0}
    for prediction in predictions:
        label = _label_name(str(prediction["label"]))
        scores[label] = float(prediction["score"])
    predicted = max(scores, key=scores.get)
    return {
        "label": predicted.upper(),
        "confidence": scores[predicted],
        "positive": scores["positive"],
        "negative": scores["negative"],
    }


def classify_texts(texts: list[str]) -> list[dict[str, Any]]:
    try:
        outputs = _infer(
            "text-classification",
            SENTIMENT_MODEL,
            texts,
            top_k=None,
            truncation=True,
        )
        return [
            {"text": text, **_format_sentiment(predictions)}
            for text, predictions in zip(texts, outputs, strict=True)
        ]
    except InferenceError:
        raise
    except Exception as error:
        logger.exception("Could not format sentiment results.")
        raise InferenceError("The sentiment model returned an unexpected result.") from error


def generate_text(text: str, context: str, mode: str) -> str:
    if mode == "improve":
        prompt = (
            "Improve the text for clarity and flow while preserving its meaning. "
            f"Use this context when relevant: {context or 'No additional context.'}\n"
            f"Text: {text}"
        )
        result = _infer(
            "text2text-generation",
            IMPROVEMENT_MODEL,
            prompt,
            max_new_tokens=160,
            do_sample=False,
        )
        generated = str(result[0]["generated_text"]).strip()
    elif mode == "continue":
        prompt = f"Context: {context}\n\n{text}" if context else text
        result = _infer(
            "text-generation",
            GENERATION_MODEL,
            prompt,
            truncation=True,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.8,
            top_p=0.92,
            pad_token_id=50256,
            return_full_text=False,
        )
        generated = str(result[0]["generated_text"]).strip()
    else:
        raise ValueError("Mode must be 'continue' or 'improve'.")
    if not generated:
        raise InferenceError("The model did not generate any text. Try a different prompt.")
    return generated


def _get_tts_model() -> tuple[Any, Any]:
    global _tts_cache
    with _tts_lock:
        if _tts_cache is not None:
            return _tts_cache
        try:
            from parler_tts import ParlerTTSForConditionalGeneration
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(TTS_MODEL)
            model = ParlerTTSForConditionalGeneration.from_pretrained(TTS_MODEL)
            model.eval()
        except Exception as error:
            logger.exception("Could not load the text-to-speech model.")
            raise InferenceError(
                "Could not load the text-to-speech model. Check the installed dependencies and model download."
            ) from error
        _tts_cache = (tokenizer, model)
        return _tts_cache


def synthesize_speech(text: str, voice: str) -> tuple[io.BytesIO, int]:
    description = VOICE_DESCRIPTIONS.get(voice)
    if description is None:
        raise ValueError("Choose one of the available voice and accent combinations.")
    tokenizer, model = _get_tts_model()
    try:
        import soundfile as sf
        import torch

        description_ids = tokenizer(description, return_tensors="pt").input_ids
        prompt_ids = tokenizer(text, return_tensors="pt").input_ids
        with torch.inference_mode():
            generated = model.generate(input_ids=description_ids, prompt_input_ids=prompt_ids)
        waveform = generated.detach().cpu().numpy().squeeze()
        sample_rate = int(model.config.sampling_rate)
        audio = io.BytesIO()
        sf.write(audio, waveform, sample_rate, format="WAV")
        audio.seek(0)
        return audio, sample_rate
    except Exception as error:
        logger.exception("Text-to-speech generation failed.")
        raise InferenceError("The text-to-speech model could not generate audio for this input.") from error


def recognize_speech(contents: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}:
        suffix = ".wav"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix) as audio_file:
            audio_file.write(contents)
            audio_file.flush()
            result = _infer("automatic-speech-recognition", ASR_MODEL, audio_file.name)
        text = str(result["text"]).strip()
        if not text:
            raise InferenceError("No speech was recognized in this audio file.")
        return text
    except InferenceError:
        raise
    except Exception as error:
        logger.exception("Could not prepare the uploaded audio.")
        raise InferenceError(
            "The audio could not be decoded. Try a WAV, MP3, M4A, FLAC, OGG, or WebM file."
        ) from error


def _open_image(contents: bytes) -> Any:
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(contents))
        if image.width * image.height > 25_000_000:
            raise ValueError("Image dimensions must be 25 megapixels or fewer.")
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The uploaded file is not a supported image.") from error


def classify_images(contents: bytes) -> list[dict[str, Any]]:
    image = _open_image(contents)
    results = _infer("image-classification", IMAGE_CLASSIFICATION_MODEL, image)
    return [{"label": item["label"], "score": float(item["score"])} for item in results]


def _image_data_url(image: Any) -> str:
    output = io.BytesIO()
    image.save(output, format="PNG")
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def segment_image(contents: bytes) -> dict[str, Any]:
    from PIL import Image

    image = _open_image(contents)
    results = _infer("image-segmentation", SEGMENTATION_MODEL, image)
    colors = [(94, 132, 255), (31, 191, 157), (255, 164, 64), (201, 111, 255), (255, 97, 126)]
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    segments = []
    for index, result in enumerate(results):
        mask = result["mask"].convert("L").resize(image.size)
        color = colors[index % len(colors)]
        layer = Image.new("RGBA", image.size, (*color, 0))
        layer.putalpha(mask.point(lambda value: 130 if value else 0))
        overlay = Image.alpha_composite(overlay, layer)
        segments.append(
            {
                "label": str(result["label"]),
                "score": float(result["score"]),
            }
        )
    return {
        "overlay": _image_data_url(Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")),
        "segments": segments,
    }


def detect_objects(contents: bytes) -> dict[str, Any]:
    image = _open_image(contents)
    detections = _infer("object-detection", OBJECT_DETECTION_MODEL, image)
    return {
        "width": image.width,
        "height": image.height,
        "detections": [
            {
                "label": str(item["label"]),
                "score": float(item["score"]),
                "box": {key: float(value) for key, value in item["box"].items()},
            }
            for item in detections
        ],
    }


def answer_question(question: str, context: str) -> dict[str, Any]:
    result = _infer("question-answering", QA_MODEL, question=question, context=context)
    answer = str(result["answer"]).strip()
    if not answer:
        raise InferenceError("The model could not find an answer in the provided context.")
    return {"answer": answer, "score": float(result["score"])}
