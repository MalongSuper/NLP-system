# NLP Studio

A lightweight local-first web app for the Hugging Face tasks demonstrated in
[`note.ipynb`](./note.ipynb): sentiment classification, text generation and
improvement, text-to-speech, speech recognition, image classification,
segmentation, object detection, and context-based question answering.

## Run locally

Use Python 3.10 or newer. Install the dependencies and start the API and static
frontend from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Each Hugging Face model is
loaded only when its task is first used and then cached on the machine. The
initial request downloads that model from Hugging Face; subsequent inference
runs on the local server. CPU inference works, though larger image and speech
models may take a little while to load or respond.

The speech-to-text pipeline accepts WAV, MP3, M4A, FLAC, OGG, and WebM audio.
Depending on the audio format, `ffmpeg` may also need to be installed and
available on your `PATH`.

The six speech voices use Parler-TTS descriptions to request a male or female
voice and a US, UK, or Canadian English accent. These are approximate generated
voice styles, not guaranteed regional accents. Text improvement uses FLAN-T5;
continuation uses GPT-2. Question answering extracts an answer from the context
you provide.
