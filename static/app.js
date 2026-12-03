const tasks = {
  classification: {
    icon: "Aa",
    title: "Text classification",
    description: "Understand the feeling behind your words with a quick sentiment check.",
    heading: "Add your text",
    kicker: "TEXT INPUT",
    button: "Analyze sentiment",
    model: "SENTIMENT ANALYSIS",
  },
  generation: {
    icon: "✳",
    title: "Text generation",
    description: "Continue a thought or polish a draft with a local language model.",
    heading: "Start with an idea",
    kicker: "TEXT GENERATION",
    button: "Generate text",
    model: "GPT-2 · FLAN-T5",
  },
  tts: {
    icon: "♫",
    title: "Text to speech",
    description: "Turn written words into natural-sounding speech with a voice style of your choice.",
    heading: "Create your audio",
    kicker: "VOICE SYNTHESIS",
    button: "Generate audio",
    model: "PARLER-TTS",
  },
  asr: {
    icon: "◖",
    title: "Speech to text",
    description: "Upload a recording and let the model transcribe the spoken words.",
    heading: "Add an audio file",
    kicker: "AUDIO INPUT",
    button: "Transcribe audio",
    model: "WAV2VEC2 · ENGLISH",
  },
  "image-classification": {
    icon: "▧",
    title: "Image classification",
    description: "Discover what is in your image with ranked visual predictions.",
    heading: "Choose an image",
    kicker: "IMAGE INPUT",
    button: "Classify image",
    model: "VISION TRANSFORMER",
  },
  segmentation: {
    icon: "▦",
    title: "Image segmentation",
    description: "Separate an image into meaningful regions and see the model's pixel-level view.",
    heading: "Choose an image",
    kicker: "IMAGE INPUT",
    button: "Segment image",
    model: "SEGFORMER · ADE20K",
  },
  detection: {
    icon: "⊞",
    title: "Object detection",
    description: "Find objects in an image and locate them with bounding boxes.",
    heading: "Choose an image",
    kicker: "IMAGE INPUT",
    button: "Detect objects",
    model: "DETR · COCO",
  },
  qa: {
    icon: "?",
    title: "Question answering",
    description: "Ask a question and get an answer grounded in the context you provide.",
    heading: "Give the model some context",
    kicker: "CONTEXT + QUESTION",
    button: "Find an answer",
    model: "DISTILBERT · SQUAD",
  },
};

const formHost = document.querySelector("#task-form");
const results = document.querySelector("#results");
const errorMessage = document.querySelector("#error-message");
const runButton = document.querySelector("#run-button");
const buttonLabel = document.querySelector("#button-label");
const resultState = document.querySelector("#result-state");
const launchScreen = document.querySelector("#launch-screen");
const launchGrid = document.querySelector("#launch-grid");
const launchStatus = document.querySelector("#launch-status");
const launchError = document.querySelector("#launch-error");
const launchActions = document.querySelector("#launch-actions");
const retryPipelinesButton = document.querySelector("#retry-pipelines");
const continueButton = document.querySelector("#continue-with-ready");
const workspace = document.querySelector("#workspace");
const pipelineOrder = Object.keys(tasks);
const pipelineStates = Object.fromEntries(pipelineOrder.map((task) => [task, "waiting"]));
const pipelineErrors = {};
let activeTask = "classification";
let selectedFile = null;
let previewUrl = null;
let warmupRunning = false;

function field(label, name, placeholder, options = {}) {
  const type = options.textarea ? "textarea" : "input";
  const attrs = options.textarea
    ? `class="${options.compact ? "compact" : ""}" name="${name}" placeholder="${placeholder}" ${options.required ? "required" : ""}`
    : `type="text" name="${name}" placeholder="${placeholder}" ${options.required ? "required" : ""}`;
  return `<div class="field"><div class="field-row"><label for="${name}">${label}</label>${options.hint ? `<span class="field-hint">${options.hint}</span>` : ""}</div><${type} id="${name}" ${attrs}></${type}></div>`;
}

function uploadField(kind) {
  const audio = kind === "audio";
  const accept = audio ? "audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm" : "image/*";
  const detail = audio ? "WAV, MP3, M4A, FLAC, OGG or WebM · max 20 MB" : "PNG, JPG, WEBP or GIF · max 12 MB";
  const title = audio ? "Drop your audio file here or browse" : "Drop an image here or browse";
  return `<div class="field"><div class="field-row"><label for="upload">${audio ? "Audio file" : "Image file"}</label><span class="field-hint">${audio ? "MAX 20 MB" : "MAX 12 MB"}</span></div><label class="upload-box" id="upload-box" for="upload"><input id="upload" type="file" accept="${accept}"><span><span class="upload-icon">${audio ? "♫" : "＋"}</span><strong id="upload-title">${title}</strong><small id="upload-detail">${detail}</small></span></label></div>`;
}

function renderForm(task) {
  selectedFile = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  const forms = {
    classification: `${field("Sentences", "texts", "I love how easy this is to use.\\nThe delivery arrived late and damaged.", { textarea: true, required: true, hint: "ONE SENTENCE PER LINE" })}<p class="context-note">Paste one sentence per line. The model returns a positive and negative percentage for each.</p>`,
    generation: `<div class="field"><div class="field-row"><label>What should the model do?</label></div><div class="mode-switch"><label><input type="radio" name="mode" value="continue" checked> Continue</label><label><input type="radio" name="mode" value="improve"> Improve</label></div></div>${field("Your text", "text", "The future of clean energy...", { textarea: true, required: true })}${field("Additional context", "context", "Optional details to guide the model", { textarea: true, compact: true })}`,
    tts: `${field("Text to speak", "text", "Type or paste the words you want to hear...", { textarea: true, required: true, hint: "UP TO 1,000 CHARACTERS" })}<div class="field"><div class="field-row"><label for="voice">Voice style</label></div><select id="voice" name="voice"><option value="female-us">Female · US English</option><option value="male-us">Male · US English</option><option value="female-uk">Female · UK English</option><option value="male-uk">Male · UK English</option><option value="female-canada">Female · Canadian English</option><option value="male-canada">Male · Canadian English</option></select><p class="context-note">Voice styles are generated from descriptions; accent and voice characteristics are approximate.</p></div>`,
    asr: uploadField("audio"),
    "image-classification": uploadField("image"),
    segmentation: uploadField("image"),
    detection: uploadField("image"),
    qa: `${field("Context", "context", "Paste the passage or information to search...", { textarea: true, required: true })}${field("Your question", "question", "What would you like to know?", { textarea: true, compact: true, required: true })}<p class="context-note">Answers are extracted from your context, not generated from the open web.</p>`,
  };
  formHost.innerHTML = `<form id="task-form-element">${forms[task]}</form>`;
  const upload = document.querySelector("#upload");
  if (upload) {
    upload.addEventListener("change", () => selectFile(upload.files[0]));
    const box = document.querySelector("#upload-box");
    box.addEventListener("dragover", (event) => {
      event.preventDefault();
      box.classList.add("dragging");
    });
    box.addEventListener("dragleave", () => box.classList.remove("dragging"));
    box.addEventListener("drop", (event) => {
      event.preventDefault();
      box.classList.remove("dragging");
      const file = event.dataTransfer.files[0];
      if (file) selectFile(file);
    });
  }
}

function selectFile(file) {
  selectedFile = file;
  const title = document.querySelector("#upload-title");
  const detail = document.querySelector("#upload-detail");
  if (title) title.textContent = file.name;
  if (detail) detail.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
  if (file.type.startsWith("image/")) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    results.innerHTML = `<div class="empty-state"><img class="upload-preview" src="${previewUrl}" alt="Selected image preview"><p>Image ready to process</p></div>`;
  }
}

function chooseTask(task) {
  activeTask = task;
  const item = tasks[task];
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.task === task);
    const arrow = button.querySelector(".nav-arrow");
    if (arrow) arrow.remove();
  });
  const activeNav = document.querySelector(`.nav-item[data-task="${task}"]`);
  if (!activeNav.querySelector(".nav-arrow")) activeNav.insertAdjacentHTML("beforeend", '<span class="nav-arrow">↗</span>');
  document.querySelector("#crumb").textContent = item.title;
  document.querySelector("#page-title").textContent = item.title;
  document.querySelector("#page-description").textContent = item.description;
  document.querySelector("#form-title").textContent = item.heading;
  document.querySelector("#input-kicker").textContent = item.kicker;
  document.querySelector("#model-hint").textContent = item.model;
  buttonLabel.textContent = item.button;
  clearError();
  setReady();
  renderForm(task);
  showEmpty();
}

function renderLaunchMenu() {
  launchGrid.innerHTML = Object.entries(tasks).map(([id, task]) => `
    <article class="launch-card waiting" data-pipeline="${id}" aria-label="${escapeHtml(task.title)} pipeline status">
      <span class="launch-card-top"><span class="launch-card-icon">${escapeHtml(task.icon)}</span><span class="launch-card-type">HUGGING FACE</span></span>
      <h2>${escapeHtml(task.title)}</h2>
      <p>${escapeHtml(task.description)}</p>
      <span class="launch-card-bottom"><span class="launch-card-model">${escapeHtml(task.model)}</span><span class="launch-card-action">WAITING</span></span>
    </article>`).join("");
  updatePipelineProgress();
}

function updatePipelineState(task, state) {
  pipelineStates[task] = state;
  const card = launchGrid.querySelector(`[data-pipeline="${task}"]`);
  const action = card.querySelector(".launch-card-action");
  card.classList.remove("waiting", "loading", "ready", "failed");
  card.classList.add(state);
  action.textContent = { waiting: "WAITING", loading: "LOADING…", ready: "READY", failed: "FAILED" }[state];
  updatePipelineProgress();
}

function updatePipelineProgress() {
  const readyCount = pipelineOrder.filter((task) => pipelineStates[task] === "ready").length;
  document.querySelector("#launch-progress-label").textContent = `${readyCount} of ${pipelineOrder.length} ready`;
  const progress = document.querySelector(".launch-progress-track");
  progress.setAttribute("aria-valuenow", String(readyCount));
  document.querySelector("#launch-progress-fill").style.width = `${(readyCount / pipelineOrder.length) * 100}%`;
}

async function warmPipeline(task, index, total) {
  updatePipelineState(task, "loading");
  launchStatus.hidden = false;
  launchStatus.className = "launch-status";
  document.querySelector("#launch-status-title").textContent = `Loading ${tasks[task].title} · ${index + 1} of ${total}`;
  document.querySelector("#launch-status-message").textContent =
    task === "generation"
      ? "Loading both continuation and improvement models. The first load may download weights; keep this page open."
      : "Preparing the model. The first load may download weights; keep this page open.";
  try {
    const response = await fetch(`/api/pipelines/${encodeURIComponent(task)}/warmup`, { method: "POST" });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Pipeline warm-up failed (${response.status}).`);
    updatePipelineState(task, "ready");
    delete pipelineErrors[task];
  } catch (error) {
    updatePipelineState(task, "failed");
    pipelineErrors[task] = error.message || "Please try again.";
  }
}

async function warmPipelines(pipelines) {
  if (warmupRunning) return;
  warmupRunning = true;
  launchError.hidden = true;
  launchActions.hidden = true;
  retryPipelinesButton.hidden = true;
  continueButton.hidden = true;
  const total = pipelineOrder.length;
  for (const task of pipelines) {
    await warmPipeline(task, pipelineOrder.indexOf(task), total);
  }
  warmupRunning = false;

  const failed = pipelineOrder.filter((task) => pipelineStates[task] === "failed");
  if (failed.length) {
    const readyCount = pipelineOrder.length - failed.length;
    launchStatus.hidden = false;
    launchStatus.className = "launch-status";
    document.querySelector("#launch-status-title").textContent = `${readyCount} of ${pipelineOrder.length} pipelines ready`;
    document.querySelector("#launch-status-message").textContent = "A few models need attention before you continue.";
    launchError.textContent = failed
      .map((task) => `${tasks[task].title}: ${pipelineErrors[task]}`)
      .join(" ");
    launchError.hidden = false;
    retryPipelinesButton.hidden = false;
    continueButton.hidden = false;
    continueButton.disabled = readyCount === 0;
    continueButton.textContent = "Continue with ready models";
    launchActions.hidden = false;
    return;
  }

  launchStatus.hidden = false;
  launchStatus.className = "launch-status complete";
  document.querySelector("#launch-status-title").textContent = "All pipelines are ready";
  document.querySelector("#launch-status-message").textContent = "Opening the workspace…";
  window.setTimeout(() => enterWorkspace(), 900);
}

function enterWorkspace() {
  launchScreen.hidden = true;
  workspace.hidden = false;
  const firstReady = pipelineOrder.find((task) => pipelineStates[task] === "ready") || "classification";
  chooseTask(firstReady);
}

function showPipelineMenu() {
  workspace.hidden = true;
  launchScreen.hidden = false;
  launchActions.hidden = false;
  launchStatus.hidden = false;
  const failed = pipelineOrder.filter((task) => pipelineStates[task] === "failed");
  if (failed.length) {
    const readyCount = pipelineOrder.length - failed.length;
    launchStatus.className = "launch-status";
    document.querySelector("#launch-status-title").textContent = `${readyCount} of ${pipelineOrder.length} pipelines ready`;
    document.querySelector("#launch-status-message").textContent = "Some pipelines did not warm up successfully.";
    launchError.textContent = failed
      .map((task) => `${tasks[task].title}: ${pipelineErrors[task]}`)
      .join(" ");
    launchError.hidden = false;
    retryPipelinesButton.hidden = false;
    continueButton.disabled = readyCount === 0;
    continueButton.textContent = "Continue with ready models";
    return;
  }
  launchError.hidden = true;
  retryPipelinesButton.hidden = true;
  continueButton.hidden = false;
  continueButton.disabled = false;
  continueButton.textContent = "Open workspace";
  launchStatus.className = "launch-status complete";
  document.querySelector("#launch-status-title").textContent = "All pipelines are ready";
  document.querySelector("#launch-status-message").textContent = "All warmed models remain available in server memory.";
  launchError.hidden = true;
}

function showEmpty() {
  results.innerHTML = `<div class="empty-state"><div class="empty-art"><span class="empty-orbit orbit-one"></span><span class="empty-orbit orbit-two"></span><span class="empty-center">✳</span><span class="empty-spark spark-one">✦</span><span class="empty-spark spark-two">✧</span></div><h3>Your results will appear here</h3><p>Enter your input and run the task to see what the model finds.</p></div>`;
}

function clearError() {
  errorMessage.hidden = true;
  errorMessage.textContent = "";
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function setReady() {
  resultState.textContent = "READY";
  resultState.className = "result-state";
}

function setLoading() {
  runButton.disabled = true;
  buttonLabel.textContent = "Running model…";
  resultState.textContent = "WORKING";
  resultState.className = "result-state loading";
  clearError();
}

function setComplete() {
  runButton.disabled = false;
  buttonLabel.textContent = tasks[activeTask].button;
  resultState.textContent = "COMPLETE";
  resultState.className = "result-state complete";
}

async function requestJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status}).`);
  return data;
}

async function requestFile(url) {
  if (!selectedFile) throw new Error("Choose a file before running this task.");
  const body = new FormData();
  body.append("file", selectedFile);
  const response = await fetch(url, { method: "POST", body });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || `Request failed (${response.status}).`);
  }
  return response;
}

async function requestBlob(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || `Request failed (${response.status}).`);
  }
  return URL.createObjectURL(await response.blob());
}

function pct(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function renderClassification(data) {
  results.innerHTML = `<div class="result-list">${data.results.map((item) => `<article class="sentiment-card"><div class="sentiment-top"><span class="sentiment-label ${item.label.toLowerCase()}">${item.label}</span><span class="score-pill">${pct(item.confidence)} confidence</span></div><p class="source-text">${escapeHtml(item.text)}</p><div class="score-line"><span>Positive</span><span class="bar-track"><span class="bar-fill" style="width:${Math.max(0, Math.min(100, item.positive * 100))}%"></span></span><strong>${pct(item.positive)}</strong></div><div class="score-line"><span>Negative</span><span class="bar-track"><span class="bar-fill negative" style="width:${Math.max(0, Math.min(100, item.negative * 100))}%"></span></span><strong>${pct(item.negative)}</strong></div></article>`).join("")}</div>`;
}

function renderGeneration(data) {
  results.innerHTML = `<div class="generated-copy">${escapeHtml(data.text)}</div><span class="result-meta">Generated with a local Hugging Face model</span>`;
}

function renderTts(audioUrl) {
  results.innerHTML = `<div class="result-card"><div class="sentiment-top"><span class="sentiment-label positive">AUDIO READY</span><span class="score-pill">WAV</span></div><audio class="audio-result" controls src="${audioUrl}"></audio><p class="context-note">Use the player to listen or download the generated speech.</p></div>`;
}

function renderAsr(data) {
  results.innerHTML = `<div class="answer-copy">${escapeHtml(data.text)}</div><span class="result-meta">Transcription complete · English speech model</span>`;
}

function renderImageClassification(data, imageSrc) {
  const rows = data.results.map((item) => `<div><div class="label-item"><span>${escapeHtml(item.label)}</span><strong>${pct(item.score)}</strong></div><div class="confidence-track"><span style="width:${Math.max(0, Math.min(100, item.score * 100))}%"></span></div></div>`).join("");
  results.innerHTML = `<img class="result-image" src="${imageSrc}" alt="Classified image"><div class="label-list">${rows}</div>`;
}

function renderSegmentation(data) {
  const chips = data.segments.map((item) => `<span class="segment-chip">${escapeHtml(item.label)} · ${pct(item.score)}</span>`).join("");
  results.innerHTML = `<img class="result-image" src="${data.overlay}" alt="Image segmentation overlay"><p class="context-note">Predicted regions</p><div class="segment-list">${chips || '<span class="context-note">No regions found.</span>'}</div>`;
}

function renderDetection(data, imageSrc) {
  const list = data.detections.map((item) => `<div class="detection-item"><span>${escapeHtml(item.label)}</span><strong>${pct(item.score)}</strong></div>`).join("");
  results.innerHTML = `<div class="detection-wrap"><img id="detection-image" src="${imageSrc}" alt="Object detection preview"><canvas id="detection-canvas"></canvas></div><div class="detection-list">${list || '<p class="context-note">No objects were detected.</p>'}</div>`;
  const image = document.querySelector("#detection-image");
  image.addEventListener("load", () => {
    const canvas = document.querySelector("#detection-canvas");
    const bounds = image.getBoundingClientRect();
    const scaleX = bounds.width / data.width;
    const scaleY = bounds.height / data.height;
    canvas.width = data.width;
    canvas.height = data.height;
    const context = canvas.getContext("2d");
    context.lineWidth = Math.max(2, data.width / 250);
    context.font = `${Math.max(12, data.width / 45)}px sans-serif`;
    data.detections.forEach((item, index) => {
      const box = item.box;
      context.strokeStyle = ["#5d79f3", "#1aaf88", "#f09747", "#d06dd8"][index % 4];
      context.fillStyle = context.strokeStyle;
      context.strokeRect(box.xmin, box.ymin, box.xmax - box.xmin, box.ymax - box.ymin);
      context.fillText(item.label, box.xmin + 3, Math.max(15, box.ymin - 5));
    });
    canvas.style.width = `${bounds.width}px`;
    canvas.style.height = `${bounds.height}px`;
  }, { once: true });
}

function renderQuestion(data) {
  results.innerHTML = `<div class="result-card"><div class="sentiment-top"><span class="sentiment-label positive">ANSWER</span><span class="score-pill">${pct(data.score)} match</span></div><div class="answer-copy">${escapeHtml(data.answer)}</div></div>`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

formHost.addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.target;
  if (!form.reportValidity()) return;
  setLoading();
  try {
    if (activeTask === "classification") {
      const texts = form.elements.texts.value.split(/\r?\n/).map((text) => text.trim()).filter(Boolean);
      if (!texts.length) throw new Error("Enter at least one sentence.");
      renderClassification(await requestJson("/api/classify", { texts }));
    } else if (activeTask === "generation") {
      const payload = {
        text: form.elements.text.value,
        context: form.elements.context.value,
        mode: form.elements.mode.value,
      };
      renderGeneration(await requestJson("/api/generate", payload));
    } else if (activeTask === "tts") {
      const audioUrl = await requestBlob("/api/tts", {
        text: form.elements.text.value,
        voice: form.elements.voice.value,
      });
      renderTts(audioUrl);
    } else if (activeTask === "asr") {
      const response = await requestFile("/api/asr");
      renderAsr(await response.json());
    } else if (activeTask === "image-classification") {
      const response = await requestFile("/api/image-classification");
      renderImageClassification(await response.json(), previewUrl);
    } else if (activeTask === "segmentation") {
      const response = await requestFile("/api/segmentation");
      renderSegmentation(await response.json());
    } else if (activeTask === "detection") {
      const response = await requestFile("/api/object-detection");
      renderDetection(await response.json(), previewUrl);
    } else if (activeTask === "qa") {
      renderQuestion(await requestJson("/api/qa", {
        question: form.elements.question.value,
        context: form.elements.context.value,
      }));
    }
    setComplete();
  } catch (error) {
    setReady();
    showError(error.message || "Something went wrong. Please try again.");
  } finally {
    runButton.disabled = false;
    buttonLabel.textContent = tasks[activeTask].button;
  }
});

document.querySelectorAll(".nav-item").forEach((button) => {
  button.addEventListener("click", () => chooseTask(button.dataset.task));
});
document.querySelector("#back-to-pipelines").addEventListener("click", showPipelineMenu);
retryPipelinesButton.addEventListener("click", () => {
  const failed = pipelineOrder.filter((task) => pipelineStates[task] === "failed");
  warmPipelines(failed);
});
continueButton.addEventListener("click", enterWorkspace);

renderLaunchMenu();
warmPipelines(pipelineOrder);
