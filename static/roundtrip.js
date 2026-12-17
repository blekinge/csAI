// Round-trip fidelity page: downscale a full-size image in the browser,
// run the small version back up through /api/enhance, and wipe the result
// against the untouched original. Unlike the main page — whose baseline is
// a naive nearest-neighbour enlargement — the left side here is ground
// truth (the real input photo), so the slider shows how close the
// generative pass actually came to what was thrown away.

const dropzone = document.querySelector("#dropzone");
const dropzonePreview = document.querySelector("#dropzone-preview");
const fileInput = document.querySelector("#file-input");
const downscaleInput = document.querySelector("#downscale");
const styleInput = document.querySelector("#style");
const hintInput = document.querySelector("#hint");
const intensityInput = document.querySelector("#intensity");
const intensityValue = document.querySelector("#intensity-value");
const enhanceButton = document.querySelector("#enhance-button");
const resetButton = document.querySelector("#reset-button");
const status = document.querySelector("#status");
const comparison = document.querySelector("#comparison");
const emptyState = document.querySelector("#empty-state");
const busyState = document.querySelector("#busy-state");
const originalImage = document.querySelector("#original-image");
const enhancedImage = document.querySelector("#enhanced-image");
const slider = document.querySelector("#slider");
const tagOriginal = document.querySelector("#tag-original");
const tagEnhanced = document.querySelector("#tag-enhanced");
const resultMeta = document.querySelector("#result-meta");
const modelInputSize = document.querySelector("#model-input-size");
const outputSize = document.querySelector("#output-size");
const processingTime = document.querySelector("#processing-time");
const fidelity = document.querySelector("#fidelity");
const downloadLink = document.querySelector("#download-link");

let selectedFile = null; // the full-size original, never uploaded as-is
let downscaledBlob = null; // what the model actually receives
let originalUrl = null;
let downscaledUrl = null;
let enhancedUrl = null;
let split = 50;
let draggingSlider = false;
let prepareToken = 0; // guards against stale downscales (factor changes, resets)
let hintPrefillInFlight = false;

function setStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle("error", isError);
}

// Same full 0–100 semantics as the main page: the two clip-paths are
// complementary, so every pixel is visible on one side of the divider.
function updateSplit(nextSplit) {
  split = Math.min(100, Math.max(0, nextSplit));
  comparison.style.setProperty("--split", `${split}%`);
}

// Smooth (area-averaging) downscale with EXIF orientation applied, matching
// the server's exif_transpose. Unlike the main page's nearest-neighbour
// baseline this is a genuine resolution loss — the degraded input the model
// has to work from.
async function downscale(file, factor) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const width = Math.max(1, Math.round(bitmap.width / factor));
  const height = Math.max(1, Math.round(bitmap.height / factor));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("the browser could not encode the downscaled image");
  return { blob, width, height };
}

function clearResults() {
  for (const url of [originalUrl, downscaledUrl, enhancedUrl]) {
    if (url) URL.revokeObjectURL(url);
  }
  originalUrl = null;
  downscaledUrl = null;
  enhancedUrl = null;
  downscaledBlob = null;
  originalImage.removeAttribute("src");
  enhancedImage.removeAttribute("src");
  originalImage.hidden = true;
  enhancedImage.hidden = true;
  dropzonePreview.removeAttribute("src");
  dropzonePreview.hidden = true;
  dropzone.classList.remove("has-preview");
  comparison.classList.remove("busy");
  busyState.hidden = true;
  slider.hidden = true;
  tagOriginal.hidden = true;
  tagEnhanced.hidden = true;
  resultMeta.hidden = true;
  fidelity.textContent = "";
  downloadLink.hidden = true;
  emptyState.hidden = false;
  updateSplit(50);
}

// Downscale the freshly picked file and show the small version in the
// dropzone: that is all the model will ever see. The comparison box keeps
// its empty state until the round-trip result exists.
async function prepareInput(file) {
  const token = ++prepareToken;
  const factor = Number(downscaleInput.value);
  setStatus(`Downscaling to 1/${factor} …`);
  try {
    const { blob, width, height } = await downscale(file, factor);
    if (token !== prepareToken) return; // superseded by a newer factor/reset
    downscaledBlob = blob;
    if (downscaledUrl) URL.revokeObjectURL(downscaledUrl);
    downscaledUrl = URL.createObjectURL(blob);
    dropzonePreview.src = downscaledUrl;
    dropzonePreview.hidden = false;
    dropzone.classList.add("has-preview");
    resultMeta.hidden = false;
    modelInputSize.textContent = `Model input: ${width}×${height} (÷${factor})`;
    outputSize.textContent = "Round-trip pending";
    processingTime.textContent = "Ready";
    fidelity.textContent = "";
    setStatus(
      `${file.name} downscaled to ${width}×${height} — this small version is all the model sees. Run the round-trip to compare it with the original.`
    );
    maybePrefillHint();
  } catch (error) {
    if (token !== prepareToken) return;
    setStatus(`Could not downscale the image: ${error.message}`, true);
  }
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
  clearResults();
  enhanceButton.disabled = false;
  resetButton.disabled = false;
  prepareInput(file);
}

// The worker's default prompt is plate-oriented, so ask the scene tagger
// what is really in the downscaled frame before the slow generative pass —
// still editable, still clearable. Best-effort: an empty box lets the
// server fall back to its own generation.
async function maybePrefillHint() {
  if (!downscaledBlob || hintInput.value.trim() || hintPrefillInFlight) return;
  hintPrefillInFlight = true;
  const previousStatus = status.textContent;
  setStatus("Asking the scene tagger for a scene hint…");
  try {
    const body = new FormData();
    body.append("file", downscaledBlob, "model-input.png");
    const response = await fetch("/api/scene-hint", { method: "POST", body });
    if (!response.ok) throw new Error(`scene hint failed (${response.status})`);
    const { hint } = await response.json();
    if (hint && !hintInput.value.trim()) {
      hintInput.value = hint;
      setStatus(`Scene hint: “${hint}” — edit it, or just run the round-trip.`);
      return;
    }
    setStatus(previousStatus);
  } catch {
    setStatus(previousStatus);
  } finally {
    hintPrefillInFlight = false;
  }
}

// Pixel-level agreement between the untouched original and the model's
// rebuild, sampled at 512 px wide. Best-effort: any failure leaves the
// fidelity pill empty rather than blocking the comparison.
function computeFidelity() {
  try {
    const targetWidth = 512;
    const targetHeight = Math.max(
      1,
      Math.round((originalImage.naturalHeight * targetWidth) / originalImage.naturalWidth)
    );
    const canvas = document.createElement("canvas");
    canvas.width = targetWidth;
    canvas.height = targetHeight;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(originalImage, 0, 0, targetWidth, targetHeight);
    const a = context.getImageData(0, 0, targetWidth, targetHeight).data;
    context.clearRect(0, 0, targetWidth, targetHeight);
    context.drawImage(enhancedImage, 0, 0, targetWidth, targetHeight);
    const b = context.getImageData(0, 0, targetWidth, targetHeight).data;
    let squaredError = 0;
    for (let i = 0; i < a.length; i += 4) {
      const dr = a[i] - b[i];
      const dg = a[i + 1] - b[i + 1];
      const db = a[i + 2] - b[i + 2];
      squaredError += (dr * dr + dg * dg + db * db) / 3;
    }
    squaredError /= targetWidth * targetHeight;
    if (squaredError <= 0) return "∞";
    return (10 * Math.log10((255 * 255) / squaredError)).toFixed(1);
  } catch {
    return null;
  }
}

async function enhanceImage() {
  if (!selectedFile || !downscaledBlob) return;

  enhanceButton.disabled = true;
  resetButton.disabled = true;
  // Busy overlay for the whole in-flight request, same as the main page.
  comparison.classList.add("busy");
  busyState.hidden = false;
  emptyState.hidden = true;
  setStatus("Regenerating the small image back to full size…");

  const body = new FormData();
  body.append("file", downscaledBlob, "model-input.png");

  try {
    const params = new URLSearchParams({
      scale: downscaleInput.value,
      intensity: intensityInput.value,
      style: styleInput.value,
      hint: hintInput.value,
    });
    const response = await fetch(`/api/enhance?${params.toString()}`, {
      method: "POST",
      body,
    });

    if (!response.ok) {
      let message = `Round-trip failed (${response.status}).`;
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

    // Ground truth: the untouched original. The browser renders it with
    // EXIF orientation applied, matching the server's exif_transpose, so
    // rotated phone photos stay aligned.
    if (!originalUrl) {
      originalUrl = URL.createObjectURL(selectedFile);
      originalImage.src = originalUrl;
    }
    await Promise.all([enhancedImage.decode(), originalImage.decode()]);

    // Reveal both layers together, at equal display size, with the wipe.
    enhancedImage.hidden = false;
    originalImage.hidden = false;
    emptyState.hidden = true;
    slider.hidden = false;
    tagOriginal.hidden = false;
    tagEnhanced.hidden = false;

    const elapsed = response.headers.get("X-Processing-Time-Ms");
    outputSize.textContent = `Output: ${response.headers.get("X-Output-Size") || "unknown"}`;
    processingTime.textContent = elapsed ? `Processed in ${elapsed} ms` : "Processed";
    const dbs = computeFidelity();
    fidelity.textContent = dbs === null ? "" : `Fidelity: ${dbs} dB vs original`;

    downloadLink.href = enhancedUrl;
    downloadLink.download = `csai-roundtrip-${downscaleInput.value}x.png`;
    downloadLink.hidden = false;
    resultMeta.hidden = false;
    setStatus(
      "Round-trip complete. Drag the divider — left is the untouched original, right is the model's rebuild."
    );
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    comparison.classList.remove("busy");
    busyState.hidden = true;
    // Back to the placeholder when no result is on screen (e.g. the first
    // run failed); keep whatever is displayed otherwise.
    if (enhancedImage.hidden) emptyState.hidden = false;
    enhanceButton.disabled = !selectedFile;
    resetButton.disabled = !selectedFile;
  }
}

function splitFromPointer(event) {
  const rect = comparison.getBoundingClientRect();
  updateSplit(((event.clientX - rect.left) / rect.width) * 100);
}

intensityInput.addEventListener("input", () => {
  intensityValue.textContent = intensityInput.value;
});

// Changing the factor re-derives the model input for the current file.
downscaleInput.addEventListener("change", () => {
  if (selectedFile) prepareInput(selectedFile);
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
  prepareToken++; // cancel any in-flight downscale
  fileInput.value = "";
  enhanceButton.disabled = true;
  resetButton.disabled = true;
  clearResults();
  setStatus("Waiting for a full-size image.");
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
  for (const url of [originalUrl, downscaledUrl, enhancedUrl]) {
    if (url) URL.revokeObjectURL(url);
  }
});