const dropzone = document.querySelector("#dropzone");
const fileInput = document.querySelector("#file-input");
const scaleInput = document.querySelector("#scale");
const styleInput = document.querySelector("#style");
const hintInput = document.querySelector("#hint");
const intensityInput = document.querySelector("#intensity");
const intensityValue = document.querySelector("#intensity-value");
const enhanceButton = document.querySelector("#enhance-button");
const resetButton = document.querySelector("#reset-button");
const status = document.querySelector("#status");
const comparison = document.querySelector("#comparison");
const emptyState = document.querySelector("#empty-state");
const originalImage = document.querySelector("#original-image");
const enhancedImage = document.querySelector("#enhanced-image");
const slider = document.querySelector("#slider");
const resultMeta = document.querySelector("#result-meta");
const inputSize = document.querySelector("#input-size");
const outputSize = document.querySelector("#output-size");
const processingTime = document.querySelector("#processing-time");
const downloadLink = document.querySelector("#download-link");

let selectedFile = null;
let originalUrl = null;
let enhancedUrl = null;
let split = 50;
let draggingSlider = false;

function setStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle("error", isError);
}

function updateSplit(nextSplit) {
  split = Math.min(96, Math.max(4, nextSplit));
  comparison.style.setProperty("--split", `${split}%`);
}

function clearResults() {
  if (originalUrl) URL.revokeObjectURL(originalUrl);
  if (enhancedUrl) URL.revokeObjectURL(enhancedUrl);
  originalUrl = null;
  enhancedUrl = null;
  originalImage.removeAttribute("src");
  enhancedImage.removeAttribute("src");
  originalImage.hidden = true;
  enhancedImage.hidden = true;
  slider.hidden = true;
  resultMeta.hidden = true;
  downloadLink.hidden = true;
  emptyState.hidden = false;
  updateSplit(50);
}

function showOriginal(file) {
  clearResults();
  originalUrl = URL.createObjectURL(file);
  originalImage.src = originalUrl;
  originalImage.hidden = false;
  emptyState.hidden = true;
  slider.hidden = false;
  resultMeta.hidden = false;
  inputSize.textContent = `${file.type || "image"} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
  outputSize.textContent = "Enhanced image pending";
  processingTime.textContent = "Ready to process";
}

function selectFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus("Please choose an image file.", true);
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    setStatus("That image is larger than 20 MB.", true);
    return;
  }

  selectedFile = file;
  showOriginal(file);
  enhanceButton.disabled = false;
  resetButton.disabled = false;
  setStatus(`${file.name} ready. Check the scene hint, then enhance.`);
  maybePrefillHint();
}

async function enhanceImage() {
  if (!selectedFile) return;

  enhanceButton.disabled = true;
  resetButton.disabled = true;
  setStatus(
    "Refining with the generative model — the first run loads it and can take a minute…"
  );

  const body = new FormData();
  body.append("file", selectedFile);

  try {
    const params = new URLSearchParams({
      scale: scaleInput.value,
      intensity: intensityInput.value,
      style: styleInput.value,
      hint: hintInput.value,
    });
    const response = await fetch(`/api/enhance?${params.toString()}`, {
      method: "POST",
      body,
    });

    if (!response.ok) {
      let message = `Enhancement failed (${response.status}).`;
      try {
        const problem = await response.json();
        if (problem.detail) message = problem.detail;
      } catch {
        // Use the generic message when the server returns non-JSON.
      }
      throw new Error(message);
    }

    if (enhancedUrl) URL.revokeObjectURL(enhancedUrl);
    enhancedUrl = URL.createObjectURL(await response.blob());
    enhancedImage.src = enhancedUrl;
    enhancedImage.hidden = false;
    emptyState.hidden = true;
    slider.hidden = false;

    const elapsed = response.headers.get("X-Processing-Time-Ms");
    const output = response.headers.get("X-Output-Size");
    inputSize.textContent = `Input: ${response.headers.get("X-Input-Size") || "unknown"}`;
    outputSize.textContent = `Output: ${output || "unknown"}`;
    processingTime.textContent = elapsed ? `Processed in ${elapsed} ms` : "Processed";

    // Surface the hint that was actually used, so an auto-generated one
    // (server fallback when the box was empty) is visible after the fact.
    const usedHint = response.headers.get("X-Scene-Hint");
    if (usedHint && !hintInput.value.trim()) {
      hintInput.value = decodeURIComponent(usedHint);
    }

    downloadLink.href = enhancedUrl;
    downloadLink.download = `csai-enhanced-${scaleInput.value}x.png`;
    downloadLink.hidden = false;
    resultMeta.hidden = false;
    setStatus("Enhancement complete. Drag the divider to compare the images.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    enhanceButton.disabled = !selectedFile;
    resetButton.disabled = !selectedFile;
  }
}

function splitFromPointer(event) {
  const rect = comparison.getBoundingClientRect();
  updateSplit(((event.clientX - rect.left) / rect.width) * 100);
}

// The worker's default prompt is plate-oriented; on a landscape frame the
// CLIP prior has nothing to paint. When the Scene hint box is empty, ask
// the scene tagger what is actually in the frame so the hint is filled in
// before the slow generative pass — still editable, still clearable.
let hintPrefillInFlight = false;

async function maybePrefillHint() {
  if (!selectedFile) return;
  if (hintInput.value.trim() || hintPrefillInFlight) return;
  hintPrefillInFlight = true;
  const previousStatus = status.textContent;
  setStatus("Asking the scene tagger for a scene hint…");
  try {
    const body = new FormData();
    body.append("file", selectedFile);
    const response = await fetch("/api/scene-hint", { method: "POST", body });
    if (!response.ok) throw new Error(`scene hint failed (${response.status})`);
    const { hint } = await response.json();
    if (hint && !hintInput.value.trim()) {
      hintInput.value = hint;
      setStatus(`Scene hint: “${hint}” — edit it, or just enhance.`);
      return;
    }
    setStatus(previousStatus);
  } catch {
    // No hint is fine: an empty box lets the server fall back to its own
    // generation (or the worker's default prompt).
    setStatus(previousStatus);
  } finally {
    hintPrefillInFlight = false;
  }
}

intensityInput.addEventListener("input", () => {
  intensityValue.textContent = intensityInput.value;
});

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
dropzone.setAttribute("tabindex", "0");
dropzone.setAttribute("role", "button");

fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));

for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragging");
  });
}

dropzone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));
enhanceButton.addEventListener("click", enhanceImage);

resetButton.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  enhanceButton.disabled = true;
  resetButton.disabled = true;
  clearResults();
  setStatus("Waiting for an image.");
});

slider.addEventListener("pointerdown", (event) => {
  draggingSlider = true;
  slider.setPointerCapture(event.pointerId);
  splitFromPointer(event);
});

slider.addEventListener("pointermove", (event) => {
  if (draggingSlider) splitFromPointer(event);
});

slider.addEventListener("pointerup", (event) => {
  draggingSlider = false;
  slider.releasePointerCapture(event.pointerId);
});

comparison.addEventListener("pointerdown", (event) => {
  if (event.target === slider || slider.contains(event.target)) return;
  splitFromPointer(event);
});

comparison.addEventListener("pointermove", (event) => {
  if (draggingSlider) splitFromPointer(event);
});

window.addEventListener("beforeunload", () => {
  if (originalUrl) URL.revokeObjectURL(originalUrl);
  if (enhancedUrl) URL.revokeObjectURL(enhancedUrl);
});
