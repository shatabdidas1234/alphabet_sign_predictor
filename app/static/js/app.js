/* ==========================================================================
   SignSage ISL Recognition + History Single-Page Controller
   ========================================================================== */

(function () {
  const root = document.documentElement;
  const themeBtn = document.getElementById("themeToggle");
  const sunIcon = document.getElementById("iconSun");
  const moonIcon = document.getElementById("iconMoon");

  function syncThemeUI(theme) {
    const isDark = theme === "dark";
    root.setAttribute("data-theme", theme);
    if (themeBtn) {
      themeBtn.setAttribute("aria-pressed", String(isDark));
      themeBtn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
    }
    if (sunIcon && moonIcon) {
      sunIcon.style.display = isDark ? "block" : "none";
      moonIcon.style.display = isDark ? "none" : "block";
    }
  }

  const savedTheme =
    localStorage.getItem("isl_theme") ||
    (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  syncThemeUI(savedTheme);

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      localStorage.setItem("isl_theme", next);
      syncThemeUI(next);
    });
  }

  // State
  let historyItems = [];
  let activeRecord = null;
  let activeHistFilter = "all";

  try {
    const raw = document.getElementById("initialStateJson")?.textContent;
    if (raw) {
      const parsed = JSON.parse(raw);
      historyItems = parsed.history || [];
      activeRecord = parsed.latest || null;
    }
  } catch (e) {}

  // DOM References
  const dropzone = document.getElementById("uploadDropzone");
  const fileInput = document.getElementById("imageInput");
  const previewImg = document.getElementById("uploadPreview");
  const placeholder = document.getElementById("uploadPlaceholder");
  const predictBtn = document.getElementById("runPredictBtn");
  const clearUploadBtn = document.getElementById("clearUploadBtn");
  const statusRegion = document.getElementById("recognizeStatus");
  const enhanceToggle = document.getElementById("enhanceContrastToggle");

  const resultSection = document.getElementById("inlineResultSection");
  const speakBtn = document.getElementById("speakResultBtn");
  const historyListEl = document.getElementById("historyList");
  const historyToolbarEl = document.getElementById("historyToolbar");
  const historyEmptyEl = document.getElementById("historyEmptyState");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");
  const histSearch = document.getElementById("historySearch");

  let selectedFile = null;
  let capturedDataUrl = null;

  function setStatus(msg, isError = false) {
    if (!statusRegion) return;
    statusRegion.textContent = msg;
    statusRegion.style.color = isError ? "var(--danger-text)" : "var(--text-muted)";
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderResult(rec, shouldScroll = false) {
    if (!rec || !resultSection) return;
    activeRecord = rec;
    resultSection.style.display = "block";

    const badge = document.getElementById("resBadge");
    const verdict = document.getElementById("resVerdict");
    if (rec.is_known_sign) {
      badge.className = "badge badge-success";
      badge.textContent = "Verified ISL Alphabet";
      verdict.textContent = `Letter ${rec.predicted_label}`;
      verdict.style.fontSize = "";
      verdict.style.color = "";
    } else {
      badge.className = "badge badge-warn";
      badge.textContent = "Unknown / Not an ISL Alphabet";
      verdict.textContent = "Unknown Image";
      verdict.style.fontSize = "clamp(2.1rem,4vw,3rem)";
      verdict.style.color = "var(--warn-text)";
    }

    document.getElementById("resConfidence").textContent = `${rec.confidence_percent}%`;
    document.getElementById("resReason").textContent = rec.reason;
    document.getElementById("resSource").textContent = rec.source;
    document.getElementById("resEntropy").textContent = rec.entropy;
    document.getElementById("resThreshold").textContent = "Top-1 Argmax";

    const probList = document.getElementById("resProbList");
    probList.innerHTML = (rec.top_k || [])
      .map(
        (item) => `
        <div class="prob-row">
          <div class="prob-head">
            <span>${item.is_unknown ? "Unknown (Non-ISL)" : "Letter " + escapeHtml(item.label)}</span>
            <span class="mono">${item.percent}%</span>
          </div>
          <div class="prob-track" role="progressbar" aria-valuenow="${item.percent}" aria-valuemin="0" aria-valuemax="100">
            <div class="prob-fill" style="width:${item.percent}%;"></div>
          </div>
        </div>`
      )
      .join("");

    const refBox = document.getElementById("resReferenceBox");
    if (rec.is_known_sign && rec.reference_url && rec.letter_meta) {
      refBox.style.display = "flex";
      const refImg = document.getElementById("resReferenceImg");
      refImg.src = rec.reference_url;
      refImg.alt = `Reference ISL sign for ${rec.predicted_label}`;
      document.getElementById("resReferenceTitle").textContent = `Reference Match · ${rec.letter_meta.hands}`;
      document.getElementById("resReferenceTip").textContent = rec.letter_meta.tip;
    } else {
      refBox.style.display = "none";
    }

    document.getElementById("resOrigImg").src = rec.original_url;
    document.getElementById("resFilename").textContent = rec.filename;
    document.getElementById("resInputImg").src = rec.model_input_url;
    document.getElementById("resGradImg").src = rec.gradcam_url;

    if (speakBtn) {
      const spoken = rec.is_known_sign
        ? `Predicted Indian Sign Language letter ${rec.predicted_label} with ${rec.confidence_percent} percent confidence.`
        : "Unknown image. Not recognized as an Indian Sign Language alphabet.";
      speakBtn.setAttribute("data-speak", spoken);
    }

    if (shouldScroll) {
      resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function renderStats(stats) {
    if (!stats) return;
    const set = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
    set("statTotal", stats.total);
    set("statKnown", stats.known);
    set("statUnknown", stats.unknown);
    set("statAvgConf", `${stats.avg_conf}%`);
  }

  function renderHistory() {
    if (!historyListEl) return;
    const hasItems = historyItems.length > 0;
    if (historyToolbarEl) historyToolbarEl.style.display = hasItems ? "flex" : "none";
    if (clearHistoryBtn) clearHistoryBtn.style.display = hasItems ? "inline-flex" : "none";
    if (historyEmptyEl) historyEmptyEl.style.display = hasItems ? "none" : "block";

    const q = (histSearch?.value || "").trim().toLowerCase();
    const filtered = historyItems.filter((item) => {
      const label = (item.predicted_label || "").toLowerCase();
      const fname = (item.filename || "").toLowerCase();
      const matchText = !q || label.includes(q) || fname.includes(q);
      const matchType =
        activeHistFilter === "all" ||
        (activeHistFilter === "known" && item.is_known_sign) ||
        (activeHistFilter === "unknown" && !item.is_known_sign);
      return matchText && matchType;
    });

    historyListEl.innerHTML = filtered
      .map(
        (item) => `
      <article class="history-item">
        <img src="${escapeHtml(item.original_url)}" alt="Thumbnail for ${escapeHtml(item.predicted_label)}" class="history-thumb" loading="lazy" />
        <div>
          <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;margin-bottom:0.25rem;">
            <span class="badge ${item.is_known_sign ? "badge-success" : "badge-warn"}">
              ${item.is_known_sign ? "Letter " + escapeHtml(item.predicted_label) : "Unknown"}
            </span>
            <span class="mono" style="font-weight:700;font-size:0.9rem;">${item.confidence_percent}%</span>
            <span class="muted" style="font-size:0.8rem;text-transform:capitalize;">· ${escapeHtml(item.source)}</span>
          </div>
          <div style="font-weight:600;font-size:0.94rem;">${escapeHtml(item.filename)}</div>
          <div class="muted mono" style="font-size:0.78rem;">${escapeHtml(item.timestamp)}</div>
        </div>
        <div class="btn-row" style="gap:0.55rem;">
          <button type="button" class="btn btn-neu" data-view-history="${escapeHtml(item.id)}" style="min-height:40px;padding:0.45rem 1rem;">
            View
          </button>
          <button type="button" class="btn btn-neu btn-danger" data-delete-history="${escapeHtml(item.id)}" style="min-height:40px;padding:0.45rem 0.9rem;">
            Delete
          </button>
        </div>
      </article>`
      )
      .join("");
  }

  // Initial render
  if (activeRecord) renderResult(activeRecord, false);
  renderHistory();

  // Upload & Drag/Drop & Paste
  function showPreviewFromBlob(blobOrFile, label) {
    selectedFile = blobOrFile;
    capturedDataUrl = null;
    const reader = new FileReader();
    reader.onload = () => {
      if (previewImg) {
        previewImg.src = reader.result;
        previewImg.style.display = "block";
      }
      if (placeholder) placeholder.style.display = "none";
      if (predictBtn) predictBtn.disabled = false;
      setStatus(`Ready to classify: ${label}`);
    };
    reader.readAsDataURL(blobOrFile);
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        showPreviewFromBlob(fileInput.files[0], fileInput.files[0].name);
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f && f.type.startsWith("image/")) {
        showPreviewFromBlob(f, f.name);
      } else {
        setStatus("Please drop a valid image file (PNG, JPG, WEBP).", true);
      }
    });

    window.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) showPreviewFromBlob(blob, "clipboard_image.png");
          break;
        }
      }
    });
  }

  if (clearUploadBtn) {
    clearUploadBtn.addEventListener("click", () => {
      selectedFile = null;
      capturedDataUrl = null;
      if (fileInput) fileInput.value = "";
      if (previewImg) {
        previewImg.src = "";
        previewImg.style.display = "none";
      }
      if (placeholder) placeholder.style.display = "block";
      if (predictBtn) predictBtn.disabled = true;
      setStatus("Upload cleared. Choose an image or capture from camera.");
    });
  }

  async function handlePredictResponse(res) {
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed.");
    historyItems = data.history || historyItems;
    renderStats(data.stats);
    renderHistory();
    renderResult(data.record, true);
    setStatus(`Classified as ${data.record.is_known_sign ? "Letter " + data.record.predicted_label : "Unknown"} (${data.record.confidence_percent}%).`);
  }

  if (predictBtn) {
    predictBtn.addEventListener("click", async () => {
      predictBtn.disabled = true;
      const origHtml = predictBtn.innerHTML;
      predictBtn.innerHTML = '<span class="spinner" aria-hidden="true"></span><span>Analyzing Sign...</span>';
      setStatus("Running CNN classification and Grad-CAM attribution...");

      try {
        let res;
        const enhance = Boolean(enhanceToggle?.checked);
        if (selectedFile) {
          const fd = new FormData();
          fd.append("image", selectedFile);
          fd.append("source", "upload");
          fd.append("enhance_contrast", String(enhance));
          res = await fetch("/api/predict", { method: "POST", body: fd });
        } else if (capturedDataUrl) {
          res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ data_url: capturedDataUrl, enhance_contrast: enhance }),
          });
        } else {
          throw new Error("Select or capture an image first.");
        }
        await handlePredictResponse(res);
      } catch (err) {
        setStatus(err.message, true);
      } finally {
        predictBtn.disabled = !(selectedFile || capturedDataUrl);
        predictBtn.innerHTML = origHtml;
      }
    });
  }

  // Optional Webcam Capture
  const startCamBtn = document.getElementById("startCamBtn");
  const snapCamBtn = document.getElementById("snapCamBtn");
  const stopCamBtn = document.getElementById("stopCamBtn");
  const camVideo = document.getElementById("camVideo");
  const camCanvas = document.getElementById("camCanvas");
  const camPlaceholder = document.getElementById("camPlaceholder");
  let camStream = null;

  if (startCamBtn && camVideo) {
    startCamBtn.addEventListener("click", async () => {
      try {
        camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
        camVideo.srcObject = camStream;
        camVideo.style.display = "block";
        if (camPlaceholder) camPlaceholder.style.display = "none";
        if (snapCamBtn) snapCamBtn.disabled = false;
        if (stopCamBtn) stopCamBtn.disabled = false;
        setStatus("Camera active. Frame your hand clearly and click Capture Frame.");
      } catch (err) {
        setStatus("Camera unavailable or permission denied: " + err.message, true);
      }
    });
  }

  if (snapCamBtn && camVideo && camCanvas) {
    snapCamBtn.addEventListener("click", () => {
      if (!camStream) return;
      camCanvas.width = camVideo.videoWidth || 320;
      camCanvas.height = camVideo.videoHeight || 240;
      const ctx = camCanvas.getContext("2d");
      ctx.drawImage(camVideo, 0, 0, camCanvas.width, camCanvas.height);
      capturedDataUrl = camCanvas.toDataURL("image/png");
      selectedFile = null;
      if (previewImg) {
        previewImg.src = capturedDataUrl;
        previewImg.style.display = "block";
      }
      if (placeholder) placeholder.style.display = "none";
      if (predictBtn) predictBtn.disabled = false;
      setStatus("Captured camera frame. Click Predict Alphabet to classify.");
    });
  }

  if (stopCamBtn && camVideo) {
    stopCamBtn.addEventListener("click", () => {
      if (camStream) {
        camStream.getTracks().forEach((t) => t.stop());
        camStream = null;
      }
      camVideo.style.display = "none";
      if (camPlaceholder) camPlaceholder.style.display = "block";
      if (snapCamBtn) snapCamBtn.disabled = true;
      stopCamBtn.disabled = true;
    });
  }

  // Web Speech Synthesis
  if (speakBtn && "speechSynthesis" in window) {
    speakBtn.addEventListener("click", () => {
      const text = speakBtn.getAttribute("data-speak") || "";
      if (!text) return;
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 0.95;
      window.speechSynthesis.speak(u);
    });
  }

  // History actions (View, Delete, Clear, Search, Filter)
  if (historyListEl) {
    historyListEl.addEventListener("click", async (e) => {
      const viewBtn = e.target.closest("[data-view-history]");
      if (viewBtn) {
        const id = viewBtn.getAttribute("data-view-history");
        const found = historyItems.find((h) => h.id === id);
        if (found) renderResult(found, true);
        return;
      }

      const delBtn = e.target.closest("[data-delete-history]");
      if (delBtn) {
        const id = delBtn.getAttribute("data-delete-history");
        const res = await fetch(`/api/history/${encodeURIComponent(id)}`, { method: "DELETE" });
        if (res.ok) {
          const data = await res.json();
          historyItems = data.history || [];
          renderStats(data.stats);
          renderHistory();
          if (activeRecord && activeRecord.id === id) {
            if (historyItems.length > 0) {
              renderResult(historyItems[0], false);
            } else if (resultSection) {
              activeRecord = null;
              resultSection.style.display = "none";
            }
          }
        }
      }
    });
  }

  if (histSearch) histSearch.addEventListener("input", renderHistory);

  document.querySelectorAll("[data-hist-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-hist-filter]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      activeHistFilter = btn.getAttribute("data-hist-filter") || "all";
      renderHistory();
    });
  });

  if (clearHistoryBtn) {
    clearHistoryBtn.addEventListener("click", async () => {
      if (!confirm("Clear all saved prediction history?")) return;
      const res = await fetch("/api/history/clear", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        historyItems = [];
        activeRecord = null;
        renderStats(data.stats);
        renderHistory();
        if (resultSection) resultSection.style.display = "none";
      }
    });
  }
})();
