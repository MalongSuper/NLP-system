# NLP Studio

A lightweight local-first web app for the Hugging Face tasks demonstrated in
[`note.ipynb`](./note.ipynb): sentiment classification, text generation and
improvement, text-to-speech, speech recognition, image classification,
segmentation, object detection, and context-based question answering.

## Run locally

Use Python 3.12 for the current dependency set. Python 3.14 currently tries to
build an older `tokenizers` release whose PyO3 version does not support Python
3.14. Create a fresh Python 3.12 environment (the existing `.venv` can remain
untouched) and start the API from the repository root:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Startup runs a small sample
through each of the eight pipelines before opening the workspace. All loaded
models stay in server memory for the process lifetime. The first startup
downloads model weights from Hugging Face and can take several minutes; the
full set can use several gigabytes of RAM and disk. If a pipeline fails to
warm up, retry it or continue with the pipelines that are ready.

The speech-to-text pipeline accepts WAV, MP3, M4A, FLAC, OGG, and WebM audio.
Depending on the audio format, `ffmpeg` may also need to be installed and
available on your `PATH`.

The six speech voices use Parler-TTS descriptions to request a male or female
voice and a US, UK, or Canadian English accent. These are approximate generated
voice styles, not guaranteed regional accents. Text improvement uses FLAN-T5;
continuation uses GPT-2. Question answering extracts an answer from the context
you provide.
