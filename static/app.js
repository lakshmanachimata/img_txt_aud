const form = document.querySelector("#form");
const fileInput = document.querySelector("#file");
const drop = document.querySelector("#drop");
const dropTitle = document.querySelector("#drop-title");
const keyField = document.querySelector("#key-field");
const keyInput = document.querySelector("#api-key");
const modelSelect = document.querySelector("#model");
const voiceSelect = document.querySelector("#voice");
const submitButton = document.querySelector("#submit");
const cancelButton = document.querySelector("#cancel");
const healthNode = document.querySelector("#health");
const limitsNode = document.querySelector("#limits");
const statusNode = document.querySelector("#status");
const bar = document.querySelector("#bar");
const barFill = document.querySelector("#bar-fill");
const pagesNode = document.querySelector("#pages");
const warningsNode = document.querySelector("#warnings");
const reading = document.querySelector("#reading");
const kindNode = document.querySelector("#kind");
const summaryText = document.querySelector("#summary-text");
const fullText = document.querySelector("#full-text");
const summaryAudio = document.querySelector("#summary-audio");
const fullAudio = document.querySelector("#full-audio");

const KIND_LABELS = {
  text: "Digital text",
  image: "Scan or image",
  mixed: "Mixed document",
  empty: "Empty",
};

const PAGE_LABELS = {
  text: "Text",
  image: "Scan",
  mixed: "Text + figure",
  empty: "Empty",
};

let activeJob = null;
let activeModelLabel = "";
let pollToken = 0;
let loadToken = 0;
let speechDetail = "Speech model is resident";
let limits = { max_pages: 40, max_upload_mb: 40 };

keyInput.value = sessionStorage.getItem("reader.apiKey") || "";
keyInput.addEventListener("change", () => {
  sessionStorage.setItem("reader.apiKey", keyInput.value.trim());
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  dropTitle.textContent = file ? file.name : "Drop an image or PDF";
});

["dragenter", "dragover"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("hot");
  });
});

["dragleave", "drop"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("hot");
  });
});

drop.addEventListener("drop", (event) => {
  const files = event.dataTransfer && event.dataTransfer.files;
  if (!files || !files.length) return;
  fileInput.files = files;
  dropTitle.textContent = files[0].name;
});

document.querySelector("#copy-summary").addEventListener("click", () => copyText(summaryText.textContent));
document.querySelector("#copy-full").addEventListener("click", () => copyText(fullText.textContent));

cancelButton.addEventListener("click", async () => {
  if (!activeJob) return;
  cancelButton.disabled = true;
  await fetch(`/api/jobs/${activeJob}`, { method: "DELETE", headers: authHeaders() });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files && fileInput.files[0];
  if (!file) return;
  if (keyField.hidden === false && !keyInput.value.trim()) {
    keyInput.focus();
    statusNode.textContent = "Enter the API key first.";
    return;
  }
  if (file.size > limits.max_upload_mb * 1024 * 1024) {
    statusNode.textContent = `That file is over ${limits.max_upload_mb} MB.`;
    return;
  }
  sessionStorage.setItem("reader.apiKey", keyInput.value.trim());
  sessionStorage.setItem("reader.model", modelSelect.value);
  activeModelLabel = modelSelect.selectedOptions[0]
    ? modelSelect.selectedOptions[0].textContent
    : modelSelect.value;
  const token = ++pollToken;
  activeJob = null;
  setBusy(true);
  clearReading();
  statusNode.textContent = "Uploading…";
  const body = new FormData();
  body.append("file", file);
  body.append("model", modelSelect.value);
  body.append("voice", voiceSelect.value);
  body.append("speed", document.querySelector("#speed").value);
  try {
    const response = await fetch("/api/jobs", { method: "POST", headers: authHeaders(), body });
    const payload = await readBody(response);
    if (token !== pollToken) return;
    if (!response.ok) {
      setBusy(false);
      statusNode.textContent = payload.detail || "The upload was rejected.";
      return;
    }
    activeJob = payload.job_id;
    cancelButton.hidden = false;
    renderJob(payload);
    poll(payload.job_id, token);
  } catch {
    if (token !== pollToken) return;
    setBusy(false);
    statusNode.textContent = "The server could not be reached.";
  }
});

async function poll(jobId, token) {
  let response;
  let payload;
  try {
    response = await fetch(`/api/jobs/${jobId}`, { headers: authHeaders() });
    payload = await readBody(response);
  } catch {
    if (token !== pollToken) return;
    setBusy(false);
    statusNode.textContent = "Lost contact with the server.";
    return;
  }
  if (token !== pollToken) return;
  if (!response.ok) {
    setBusy(false);
    statusNode.textContent = payload.detail || "The job could not be read.";
    return;
  }
  renderJob(payload);
  if (payload.status === "completed" || payload.status === "failed" || payload.status === "cancelled") {
    setBusy(false);
    if (payload.status === "completed") renderResult(payload.result || {});
    if (payload.status === "failed") statusNode.textContent = payload.error || payload.message;
    if (payload.status === "cancelled") statusNode.textContent = "Cancelled.";
    return;
  }
  window.setTimeout(() => poll(jobId, token), 800);
}

function renderJob(job) {
  statusNode.textContent = job.message || job.status;
  const pages = (job.result && job.result.pages) || job.pages || [];
  renderPages(pages);
  if (job.pages_total) {
    bar.hidden = false;
    const done = Math.min(job.pages_done || 0, job.pages_total);
    barFill.style.width = `${Math.round((done / job.pages_total) * 100)}%`;
  }
  const kind = job.result && job.result.document_kind;
  if (kind) showKind(kind, activeModelLabel);
}

function renderResult(result) {
  showKind(result.document_kind, activeModelLabel);
  renderPages(result.pages || []);
  warningsNode.replaceChildren();
  (result.warnings || []).forEach((warning) => {
    const item = document.createElement("li");
    item.textContent = warning;
    warningsNode.appendChild(item);
  });
  const hasSummary = Boolean(result.summary_text);
  summaryText.textContent = result.summary_text || "";
  summaryText.parentElement.hidden = !hasSummary && !result.summary_audio_url;
  fullText.textContent = result.extracted_text || "";
  setAudio(summaryAudio, result.summary_audio_url);
  setAudio(fullAudio, result.full_audio_url);
  reading.hidden = false;
  bar.hidden = true;
}

function renderPages(pages) {
  pagesNode.replaceChildren();
  pages.forEach((page) => {
    const item = document.createElement("li");
    const badge = document.createElement("span");
    badge.className = `badge ${page.kind || ""} ${page.state === "failed" ? "failed" : ""}`;
    badge.textContent = page.state === "failed" ? "Failed" : (PAGE_LABELS[page.kind] || page.kind);
    const copy = document.createElement("div");
    copy.className = "page-copy";
    const title = document.createElement("strong");
    title.textContent = `Page ${page.number}`;
    const detail = document.createElement("p");
    detail.textContent = page.error || page.warning || page.reason || "";
    copy.append(title, detail);
    if (page.preview) {
      const preview = document.createElement("p");
      preview.textContent = page.preview;
      copy.append(preview);
    }
    item.append(badge, copy);
    pagesNode.appendChild(item);
  });
}

function showKind(kind, modelLabel) {
  if (!kind) {
    kindNode.hidden = true;
    return;
  }
  kindNode.hidden = false;
  kindNode.className = `kind ${kind}`;
  const label = KIND_LABELS[kind] || kind;
  kindNode.textContent = modelLabel ? `${label} · ${modelLabel}` : label;
}

function setAudio(element, url) {
  if (!url) {
    element.removeAttribute("src");
    element.classList.add("hidden-audio");
    return;
  }
  element.src = url;
  element.classList.remove("hidden-audio");
}

function clearReading() {
  reading.hidden = true;
  kindNode.hidden = true;
  pagesNode.replaceChildren();
  warningsNode.replaceChildren();
  summaryText.textContent = "";
  fullText.textContent = "";
  setAudio(summaryAudio, null);
  setAudio(fullAudio, null);
  bar.hidden = true;
  barFill.style.width = "0";
}

function setBusy(busy) {
  submitButton.disabled = busy;
  cancelButton.hidden = !busy;
  cancelButton.disabled = false;
  fileInput.disabled = busy;
  modelSelect.disabled = busy;
  voiceSelect.disabled = busy;
  document.querySelector("#speed").disabled = busy;
}

function authHeaders() {
  const key = keyInput.value.trim();
  return key ? { "X-API-Key": key } : {};
}

async function readBody(response) {
  const text = await response.text();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text };
  }
}

async function copyText(value) {
  if (!value) return;
  try {
    await navigator.clipboard.writeText(value);
    statusNode.textContent = "Copied.";
  } catch {
    statusNode.textContent = "Copy failed in this browser.";
  }
}

async function loadHealth() {
  const response = await fetch("/api/health");
  const payload = await readBody(response);
  if (!response.ok) {
    healthNode.textContent = payload.detail || "Health check failed.";
    return;
  }
  limits = payload;
  keyField.hidden = !payload.auth_required;
  const vision = payload.vision_ready ? `${payload.vision_model} is resident` : payload.vision_detail;
  speechDetail = payload.tts_ready ? "Speech model is resident" : payload.tts_detail;
  healthNode.textContent = `${vision}. ${speechDetail}.`;
  limitsNode.textContent = `Up to ${payload.max_pages} pages and ${payload.max_upload_mb} MB. Files are deleted after ${payload.retention_minutes} minutes. Digital pages are read from the file. Scans and the summary use the model you pick.`;
}

async function loadModels() {
  const response = await fetch("/api/models");
  if (!response.ok) return;
  const payload = await readBody(response);
  const models = payload.models || [];
  if (!models.length) return;
  const saved = sessionStorage.getItem("reader.model");
  const preferred = models.some((item) => item.id === saved) ? saved : payload.default;
  modelSelect.replaceChildren();
  models.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.label;
    option.selected = item.id === preferred;
    modelSelect.append(option);
  });
}

modelSelect.addEventListener("change", () => {
  sessionStorage.setItem("reader.model", modelSelect.value);
  loadSelectedModel();
});

async function loadSelectedModel() {
  const model = modelSelect.value;
  if (!model) return;
  const token = ++loadToken;
  modelSelect.disabled = true;
  healthNode.textContent = `Loading ${model}…`;
  const body = new FormData();
  body.append("model", model);
  try {
    const response = await fetch("/api/models/load", { method: "POST", headers: authHeaders(), body });
    const payload = await readBody(response);
    if (token !== loadToken) return;
    healthNode.textContent = response.ok
      ? `${payload.model} is resident. ${speechDetail}.`
      : (payload.detail || "The model could not be loaded.");
  } catch {
    if (token !== loadToken) return;
    healthNode.textContent = "The server could not be reached.";
  } finally {
    if (token === loadToken) modelSelect.disabled = false;
  }
}

async function loadVoices() {
  const response = await fetch("/api/voices");
  if (!response.ok) return;
  const payload = await readBody(response);
  const current = voiceSelect.value;
  voiceSelect.replaceChildren();
  (payload.voices || []).forEach((voice) => {
    const option = document.createElement("option");
    option.value = voice.id;
    option.textContent = voice.label;
    option.selected = voice.id === current;
    voiceSelect.append(option);
  });
}

loadHealth();
loadVoices();
loadModels();
