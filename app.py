from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nlp_tasks import (
    InferenceError,
    classify_images,
    classify_texts,
    detect_objects,
    generate_text,
    answer_question,
    recognize_speech,
    segment_image,
    synthesize_speech,
    warm_up_task_pipeline,
)


BASE_DIR = Path(__file__).resolve().parent
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_AUDIO_BYTES = 20 * 1024 * 1024

app = FastAPI(title="NLP Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class ClassificationRequest(BaseModel):
    texts: list[str]


class GenerationRequest(BaseModel):
    text: str
    context: str = ""
    mode: str = "continue"


class SpeechRequest(BaseModel):
    text: str
    voice: str


class QuestionRequest(BaseModel):
    question: str
    context: str


def _validate_upload(contents: bytes, limit: int, kind: str) -> None:
    if not contents:
        raise HTTPException(status_code=400, detail=f"Choose a {kind} file first.")
    if len(contents) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"The {kind} file is too large (maximum {limit // (1024 * 1024)} MB).",
        )


def _inference_error(error: InferenceError) -> HTTPException:
    return HTTPException(status_code=503, detail=str(error))


@app.get("/")
def home() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "inference": "local"}


@app.post("/api/pipelines/{task_name}/warmup")
def warm_up_pipeline(task_name: str) -> dict[str, str]:
    try:
        return warm_up_task_pipeline(task_name)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except InferenceError as error:
        raise _inference_error(error) from error


@app.post("/api/classify")
def classify(request: ClassificationRequest) -> dict:
    texts = [text.strip() for text in request.texts if text.strip()]
    if not texts:
        raise HTTPException(status_code=400, detail="Enter at least one sentence.")
    if len(texts) > 50:
        raise HTTPException(status_code=400, detail="Classify up to 50 sentences at a time.")
    if any(len(text) > 5000 for text in texts):
        raise HTTPException(status_code=400, detail="Each sentence must be 5,000 characters or fewer.")
    try:
        return {"results": classify_texts(texts)}
    except InferenceError as error:
        raise _inference_error(error) from error


@app.post("/api/generate")
def generate(request: GenerationRequest) -> dict[str, str]:
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Enter some text to continue or improve.")
    if request.mode not in {"continue", "improve"}:
        raise HTTPException(status_code=400, detail="Mode must be 'continue' or 'improve'.")
    if len(request.text) > 4000 or len(request.context) > 4000:
        raise HTTPException(status_code=400, detail="Text and context must each be 4,000 characters or fewer.")
    try:
        return {"text": generate_text(request.text.strip(), request.context.strip(), request.mode)}
    except InferenceError as error:
        raise _inference_error(error) from error


@app.post("/api/tts")
def tts(request: SpeechRequest) -> StreamingResponse:
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Enter text to turn into speech.")
    if len(request.text) > 1000:
        raise HTTPException(status_code=400, detail="Text must be 1,000 characters or fewer.")
    try:
        audio, sample_rate = synthesize_speech(request.text.strip(), request.voice)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except InferenceError as error:
        raise _inference_error(error) from error
    return StreamingResponse(
        audio,
        media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="speech.wav"', "X-Sample-Rate": str(sample_rate)},
    )


@app.post("/api/asr")
def asr(file: UploadFile = File(...)) -> dict[str, str]:
    contents = file.file.read(MAX_AUDIO_BYTES + 1)
    _validate_upload(contents, MAX_AUDIO_BYTES, "audio")
    try:
        return {"text": recognize_speech(contents, file.filename or "audio.wav")}
    except InferenceError as error:
        raise _inference_error(error) from error


def _read_image(file: UploadFile) -> bytes:
    contents = file.file.read(MAX_IMAGE_BYTES + 1)
    _validate_upload(contents, MAX_IMAGE_BYTES, "image")
    return contents


@app.post("/api/image-classification")
def image_classification(file: UploadFile = File(...)) -> dict:
    try:
        return {"results": classify_images(_read_image(file))}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except InferenceError as error:
        raise _inference_error(error) from error


@app.post("/api/segmentation")
def segmentation(file: UploadFile = File(...)) -> dict:
    try:
        return segment_image(_read_image(file))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except InferenceError as error:
        raise _inference_error(error) from error


@app.post("/api/object-detection")
def object_detection(file: UploadFile = File(...)) -> dict:
    try:
        return detect_objects(_read_image(file))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except InferenceError as error:
        raise _inference_error(error) from error


@app.post("/api/qa")
def qa(request: QuestionRequest) -> dict:
    question, context = request.question.strip(), request.context.strip()
    if not question or not context:
        raise HTTPException(status_code=400, detail="Enter both a question and its context.")
    if len(question) > 1000 or len(context) > 12000:
        raise HTTPException(status_code=400, detail="Question or context is too long.")
    try:
        return answer_question(question, context)
    except InferenceError as error:
        raise _inference_error(error) from error
