/* ═══════════════════════════════════════════════════════════════════════
   EmoSense — Frontend JavaScript
   Handles: webcam capture, frame sampling, image upload, API calls
   ═══════════════════════════════════════════════════════════════════════ */

"use strict";

// ─── State ──────────────────────────────────────────────────────────────────
const state = {
  stream:       null,    // MediaStream
  intervalId:   null,    // setInterval for frame sampling
  fpsTracker:   [],      // timestamps for FPS calculation
  uploadBlob:   null,    // current upload file
  isAnalysing:  false,
};

const EMOJIS  = ["😠","🤢","😨","😊","😢","😲","😐"];
const LABELS  = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"];
const COLORS  = ["#ff4444","#44cc44","#9944cc","#44cccc","#cc8800","#ff9900","#aaaaaa"];

// Demo hero cycle
const demoEmoji  = document.getElementById("demo-emoji");
const demoLabel  = document.getElementById("demo-label");
let demoIdx = 3;
setInterval(() => {
  demoIdx = (demoIdx + 1) % EMOJIS.length;
  demoEmoji.textContent  = EMOJIS[demoIdx];
  demoLabel.textContent  = LABELS[demoIdx];
}, 1400);


/* ═══════════════════════════════════════════════════════════════════════
   WEBCAM SECTION
   ═══════════════════════════════════════════════════════════════════════ */

async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });

    const video   = document.getElementById("webcam-video");
    const overlay = document.getElementById("cam-overlay");
    video.srcObject = state.stream;
    await video.play();
    overlay.style.display = "none";

    document.getElementById("start-cam-btn").disabled   = true;
    document.getElementById("stop-cam-btn").disabled    = false;
    document.getElementById("snapshot-btn").disabled    = false;

    setLiveBadge(true);
    // Sample a frame every 800 ms
    state.intervalId = setInterval(captureAndPredict, 800);

  } catch (err) {
    alert("Could not access webcam: " + err.message);
    console.error(err);
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach(t => t.stop());
    state.stream = null;
  }
  clearInterval(state.intervalId);
  state.intervalId = null;

  const video = document.getElementById("webcam-video");
  video.srcObject = null;

  document.getElementById("start-cam-btn").disabled  = false;
  document.getElementById("stop-cam-btn").disabled   = true;
  document.getElementById("snapshot-btn").disabled   = true;
  document.getElementById("cam-overlay").style.display = "";
  document.getElementById("cam-overlay").textContent  = 'Click "Start Camera"';

  setLiveBadge(false);
  document.getElementById("fps-display").textContent = "0 fps";
}

function setLiveBadge(active) {
  const badge = document.getElementById("live-badge");
  badge.textContent = active ? "● LIVE" : "IDLE";
  badge.classList.toggle("active", active);
}

async function captureAndPredict() {
  const video = document.getElementById("webcam-video");
  if (!video.videoWidth) return;

  // Draw frame to off-screen canvas
  const canvas = document.createElement("canvas");
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);

  // FPS tracking
  const now = Date.now();
  state.fpsTracker.push(now);
  state.fpsTracker = state.fpsTracker.filter(t => now - t < 2000);
  document.getElementById("fps-display").textContent =
    Math.round(state.fpsTracker.length / 2) + " fps";

  // Convert to blob and POST
  canvas.toBlob(async (blob) => {
    try {
      const fd = new FormData();
      fd.append("image", blob, "frame.jpg");

      const res  = await fetch("/predict", { method: "POST", body: fd });
      const data = await res.json();

      if (data.error) {
        showWebcamError(data.error);
        return;
      }

      // Draw annotated frame on overlay canvas
      if (data.annotated_image) {
        const overlayCanvas = document.getElementById("webcam-canvas");
        const img = new Image();
        img.onload = () => {
          overlayCanvas.width  = overlayCanvas.offsetWidth;
          overlayCanvas.height = overlayCanvas.offsetHeight;
          const ctx = overlayCanvas.getContext("2d");
          ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
          ctx.drawImage(img, 0, 0, overlayCanvas.width, overlayCanvas.height);
        };
        img.src = data.annotated_image;
      }

      renderWebcamResult(data);
    } catch (e) {
      console.warn("Predict error:", e);
    }
  }, "image/jpeg", 0.85);
}

function renderWebcamResult(data) {
  const mainEl = document.getElementById("result-main");
  const barsEl = document.getElementById("bars-section");

  if (!data.results || data.results.length === 0) {
    mainEl.innerHTML = `
      <div class="result-placeholder">
        <div class="placeholder-icon">🔍</div>
        <p>No face detected</p>
      </div>`;
    barsEl.style.display = "none";
    return;
  }

  const top = data.results[0];
  mainEl.innerHTML = `
    <div class="result-emotion">
      <span class="result-emoji">${top.emoji}</span>
      <div class="result-label">${top.emotion}</div>
      <div class="result-conf">${(top.confidence * 100).toFixed(1)}% confident</div>
      <div class="result-count">${data.faces_detected} face${data.faces_detected !== 1 ? "s" : ""} detected</div>
    </div>`;

  // Confidence bars
  barsEl.style.display = "";
  const barsContainer = document.getElementById("confidence-bars");
  barsContainer.innerHTML = Object.entries(top.all_probs)
    .sort(([,a],[,b]) => b - a)
    .map(([label, prob]) => `
      <div class="bar-row">
        <span class="bar-name">${label}</span>
        <div class="bar-track">
          <div class="bar-fill" style="width:${(prob*100).toFixed(1)}%;
            background:${COLORS[LABELS.indexOf(label)] || "#52c480"}"></div>
        </div>
        <span class="bar-pct">${(prob*100).toFixed(0)}%</span>
      </div>`).join("");
}

function showWebcamError(msg) {
  document.getElementById("result-main").innerHTML = `
    <div class="result-placeholder" style="color:#ff6b6b">
      <div class="placeholder-icon">⚠</div>
      <p>${msg}</p>
    </div>`;
}

function takeSnapshot() {
  const video = document.getElementById("webcam-video");
  const canvas = document.createElement("canvas");
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  const link = document.createElement("a");
  link.download = `snapshot_${Date.now()}.jpg`;
  link.href = canvas.toDataURL("image/jpeg", 0.9);
  link.click();
}


/* ═══════════════════════════════════════════════════════════════════════
   UPLOAD SECTION
   ═══════════════════════════════════════════════════════════════════════ */

function dropEnter() {
  document.getElementById("drop-zone").classList.add("drag-over");
}
function dropLeave() {
  document.getElementById("drop-zone").classList.remove("drag-over");
}
function handleDrop(e) {
  e.preventDefault();
  dropLeave();
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) loadFile(file);
}
function handleFile(e) {
  const file = e.target.files[0];
  if (file) loadFile(file);
}

function loadFile(file) {
  state.uploadBlob = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    const previewArea = document.getElementById("preview-area");
    const dropZone    = document.getElementById("drop-zone");
    const img         = document.getElementById("preview-img");

    img.src = e.target.result;
    previewArea.style.display = "";
    dropZone.style.display    = "none";
    document.getElementById("analyse-btn").disabled = false;
  };
  reader.readAsDataURL(file);
}

function clearUpload() {
  state.uploadBlob = null;
  document.getElementById("preview-area").style.display = "none";
  document.getElementById("drop-zone").style.display    = "";
  document.getElementById("analyse-btn").disabled = true;
  document.getElementById("file-input").value = "";
  document.getElementById("upload-results-card").innerHTML = `
    <div class="upload-result-placeholder">
      <div class="placeholder-icon">🖼</div>
      <p>Upload an image to see results</p>
    </div>`;
}

async function analyseUpload() {
  if (!state.uploadBlob) return;

  showSpinner("Detecting faces…");
  try {
    const fd = new FormData();
    fd.append("image", state.uploadBlob);

    const res  = await fetch("/predict", { method: "POST", body: fd });
    const data = await res.json();

    hideSpinner();

    if (data.error) {
      renderUploadError(data.error);
      return;
    }
    renderUploadResult(data);
  } catch (e) {
    hideSpinner();
    renderUploadError("Network error: " + e.message);
  }
}

function renderUploadResult(data) {
  const card = document.getElementById("upload-results-card");

  if (!data.results || data.results.length === 0) {
    card.innerHTML = `
      <div class="upload-result-placeholder">
        <div class="placeholder-icon">🔍</div>
        <p>No faces detected in this image.</p>
      </div>`;
    return;
  }

  const annotatedHTML = data.annotated_image
    ? `<img class="upload-annotated-img" src="${data.annotated_image}" alt="Annotated" />`
    : "";

  const facesHTML = data.results.map((f, i) => `
    <div class="face-item">
      <span class="face-emoji">${f.emoji}</span>
      <div class="face-info">
        <strong>${f.emotion}</strong>
        <span>Face ${i + 1} · ${(f.confidence * 100).toFixed(1)}% confident</span>
      </div>
    </div>`).join("");

  card.innerHTML = `
    ${annotatedHTML}
    <div class="upload-result-details">
      <div style="font-size:13px;color:var(--muted);margin-bottom:14px;font-family:var(--font-mono)">
        ${data.faces_detected} face${data.faces_detected !== 1 ? "s" : ""} found
      </div>
      <div class="face-list">${facesHTML}</div>
    </div>`;
}

function renderUploadError(msg) {
  document.getElementById("upload-results-card").innerHTML = `
    <div class="upload-result-placeholder" style="color:#ff6b6b">
      <div class="placeholder-icon">⚠</div>
      <p>${msg}</p>
    </div>`;
}


/* ═══════════════════════════════════════════════════════════════════════
   SPINNER
   ═══════════════════════════════════════════════════════════════════════ */

function showSpinner(msg = "Processing…") {
  document.getElementById("spinner-msg").textContent = msg;
  document.getElementById("spinner").style.display   = "flex";
}
function hideSpinner() {
  document.getElementById("spinner").style.display = "none";
}
