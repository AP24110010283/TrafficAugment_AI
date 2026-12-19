/**
 * TrafficAugment AI - Studio Coordinator
 * Single & Multi-Image upload/augmentation workflows, canvas BBox rendering,
 * comparison slider, batch output gallery, QC inspection, ZIP export, and history.
 */

document.addEventListener("DOMContentLoaded", () => {
  // =========================================================================
  // State Management
  // =========================================================================
  const state = {
    batchItems: [],
    selectedIndex: -1,
    appendNextUpload: false,

    originalImageId: null,
    originalImageUrl: null,
    originalFile: null,
    originalBBoxes: [],
    originalWidth: 0,
    originalHeight: 0,
    originalFilename: null,

    augmentedImageId: null,
    augmentedImageUrl: null,
    augmentedBBoxes: [],
    rejectedBBoxes: [],

    activeTab: "cv",
    activeTransform: "rain",
    viewMode: "split",
    showBBoxes: true,
    isProcessing: false,
    splitPercent: 50,
  };

  const CLASS_CONFIG = {
    0: { name: "car", color: "#10B981" },
    1: { name: "bus", color: "#8B5CF6" },
    2: { name: "truck", color: "#F59E0B" },
    3: { name: "motorcycle", color: "#06B6D4" },
    4: { name: "van", color: "#EC4899" },
  };

  // =========================================================================
  // DOM Elements
  // =========================================================================
  const els = {
    btnHeroUpload: document.getElementById("btnHeroUpload"),
    btnHeroBrowse: document.getElementById("btnHeroBrowse"),
    btnQuickStart: document.getElementById("btnQuickStart"),
    heroContextPill: document.getElementById("heroContextPill"),
    heroFrameName: document.getElementById("heroFrameName"),
    heroFrameMeta: document.getElementById("heroFrameMeta"),

    cvStatusDot: document.getElementById("cvStatusDot"),
    genaiStatusDot: document.getElementById("genaiStatusDot"),
    genaiStatusText: document.getElementById("genaiStatusText"),
    diskFreeText: document.getElementById("diskFreeText"),

    dropzone: document.getElementById("uploadDropzone"),
    imageInput: document.getElementById("imageFileInput"),
    labelInput: document.getElementById("labelFileInput"),
    batchQueuePanel: document.getElementById("batchQueuePanel"),
    batchQueueCount: document.getElementById("batchQueueCount"),
    batchQueueList: document.getElementById("batchQueueList"),
    btnAddMoreImages: document.getElementById("btnAddMoreImages"),
    btnClearBatch: document.getElementById("btnClearBatch"),

    sourceSpecs: document.getElementById("sourceSpecs"),
    specFilename: document.getElementById("specFilename"),
    specDims: document.getElementById("specDims"),
    specBoxes: document.getElementById("specBoxes"),
    specBlur: document.getElementById("specBlur"),

    tabCV: document.getElementById("tabCV"),
    tabGenAI: document.getElementById("tabGenAI"),
    cvControls: document.getElementById("cvControlsSection"),
    genaiControls: document.getElementById("genaiControlsSection"),
    genaiBanner: document.getElementById("genaiBanner"),

    transformItems: document.querySelectorAll(".transform-item"),
    contextualOptions: document.querySelectorAll(".contextual-option"),

    intensitySlider: document.getElementById("intensitySlider"),
    intensityVal: document.getElementById("intensityVal"),
    presetButtons: document.querySelectorAll(".btn-preset"),
    rainAngleSlider: document.getElementById("rainAngleSlider"),
    rainAngleVal: document.getElementById("rainAngleVal"),
    nightLightsCheck: document.getElementById("nightLightsCheck"),
    brightnessSlider: document.getElementById("brightnessSlider"),
    brightnessVal: document.getElementById("brightnessVal"),
    contrastSlider: document.getElementById("contrastSlider"),
    contrastVal: document.getElementById("contrastVal"),
    shadowTypeSelect: document.getElementById("shadowTypeSelect"),
    perspTiltSlider: document.getElementById("perspTiltSlider"),
    perspTiltVal: document.getElementById("perspTiltVal"),
    perspPanSlider: document.getElementById("perspPanSlider"),
    perspPanVal: document.getElementById("perspPanVal"),
    seedInput: document.getElementById("seedInput"),

    genaiModelSelect: document.getElementById("genaiModelSelect"),
    genaiCustomModelGroup: document.getElementById("genaiCustomModelGroup"),
    genaiCustomModel: document.getElementById("genaiCustomModel"),
    genaiInstructionSelect: document.getElementById("genaiInstructionSelect"),
    genaiCustomPromptGroup: document.getElementById("genaiCustomPromptGroup"),
    genaiCustomPrompt: document.getElementById("genaiCustomPrompt"),
    genaiGuidanceSlider: document.getElementById("genaiGuidanceSlider"),
    genaiGuidanceVal: document.getElementById("genaiGuidanceVal"),
    genaiImgGuidanceSlider: document.getElementById("genaiImgGuidanceSlider"),
    genaiImgGuidanceVal: document.getElementById("genaiImgGuidanceVal"),

    btnApplyCV: document.getElementById("btnApplyCV"),
    btnApplyCVLabel: document.getElementById("btnApplyCVLabel"),
    btnApplyGenAI: document.getElementById("btnApplyGenAI"),
    btnApplyGenAILabel: document.getElementById("btnApplyGenAILabel"),

    viewerWrapper: document.getElementById("viewerWrapper"),
    emptyViewer: document.getElementById("emptyViewer"),
    splitViewer: document.getElementById("splitViewer"),
    sideBySideViewer: document.getElementById("sideBySideViewer"),
    loaderOverlay: document.getElementById("viewerLoader"),
    loaderText: document.getElementById("loaderText"),

    splitOriginalImg: document.getElementById("splitOriginalImg"),
    splitAugmentedImg: document.getElementById("splitAugmentedImg"),
    splitOrigCanvas: document.getElementById("splitOrigCanvas"),
    splitAugCanvas: document.getElementById("splitAugCanvas"),
    splitRightBadge: document.getElementById("splitRightBadge"),
    splitOverlay: document.getElementById("splitOverlay"),
    splitHandle: document.getElementById("splitHandle"),

    sideOrigImg: document.getElementById("sideOrigImg"),
    sideAugImg: document.getElementById("sideAugImg"),
    sideOrigCanvas: document.getElementById("sideOrigCanvas"),
    sideAugCanvas: document.getElementById("sideAugCanvas"),

    btnViewSplit: document.getElementById("btnViewSplit"),
    btnViewSide: document.getElementById("btnViewSide"),
    btnToggleBBoxes: document.getElementById("btnToggleBBoxes"),

    qcPanel: document.getElementById("qcPanel"),
    qcBlurVal: document.getElementById("qcBlurVal"),
    qcBlurPill: document.getElementById("qcBlurPill"),
    qcBrightVal: document.getElementById("qcBrightVal"),
    qcBrightPill: document.getElementById("qcBrightPill"),
    qcContrastVal: document.getElementById("qcContrastVal"),
    qcContrastPill: document.getElementById("qcContrastPill"),
    qcOverallPill: document.getElementById("qcOverallPill"),
    genaiAuditCard: document.getElementById("genaiAuditCard"),
    genaiSsimVal: document.getElementById("genaiSsimVal"),
    genaiEdgeVal: document.getElementById("genaiEdgeVal"),
    genaiReviewPill: document.getElementById("genaiReviewPill"),

    btnDownloadImg: document.getElementById("btnDownloadImg"),
    btnDownloadLabels: document.getElementById("btnDownloadLabels"),
    btnChainAugment: document.getElementById("btnChainAugment"),
    btnDownloadZip: document.getElementById("btnDownloadZip"),

    batchResultsSection: document.getElementById("batchResultsSection"),
    batchResultsTitle: document.getElementById("batchResultsTitle"),
    batchQcSummary: document.getElementById("batchQcSummary"),
    batchResultsGrid: document.getElementById("batchResultsGrid"),

    historyGrid: document.getElementById("historyGrid"),
    btnRefreshHistory: document.getElementById("btnRefreshHistory"),

    toastContainer: document.getElementById("toastContainer"),
  };

  function getStem(filename) {
    return (filename || "").replace(/\.[^/.]+$/, "");
  }

  // =========================================================================
  // Hero & Nav Interactions
  // =========================================================================
  function setupHeroAndNav() {
    const triggerUpload = () => {
      state.appendNextUpload = false;
      els.imageInput.click();
    };

    if (els.btnHeroUpload) els.btnHeroUpload.addEventListener("click", triggerUpload);
    if (els.btnHeroBrowse) els.btnHeroBrowse.addEventListener("click", triggerUpload);
    if (els.btnQuickStart) {
      els.btnQuickStart.addEventListener("click", () => {
        if (!state.originalImageId) triggerUpload();
        else document.getElementById("studioSection")?.scrollIntoView({ behavior: "smooth" });
      });
    }
    if (els.heroContextPill) {
      els.heroContextPill.addEventListener("click", () => {
        if (!state.originalImageId) triggerUpload();
        else document.getElementById("studioSection")?.scrollIntoView({ behavior: "smooth" });
      });
    }
  }

  function updateHeroContext(filename, width, height, numBoxes) {
    if (state.batchItems.length > 1) {
      const doneCount = state.batchItems.filter((it) => Boolean(it.augmentedImageUrl)).length;
      if (els.heroFrameName) els.heroFrameName.textContent = `Batch: ${state.batchItems.length} frames loaded`;
      if (els.heroFrameMeta) {
        els.heroFrameMeta.textContent = doneCount > 0
          ? `${doneCount}/${state.batchItems.length} augmented · viewing ${filename}`
          : `Active: ${filename} (${width}×${height})`;
      }
      return;
    }
    if (els.heroFrameName) els.heroFrameName.textContent = filename || "No frame loaded";
    if (els.heroFrameMeta) {
      els.heroFrameMeta.textContent = filename
        ? `${width}×${height} · ${numBoxes} vehicle boxes`
        : "Upload a surveillance image to begin";
    }
  }

  // =========================================================================
  // Init
  // =========================================================================
  async function init() {
    setupHeroAndNav();
    setupEventListeners();
    await checkHealth();
    await loadHistory();
  }

  async function checkHealth() {
    try {
      const data = await API.getHealth();
      els.cvStatusDot.classList.add("active");

      if (data.genai_engine && data.genai_engine.has_api_token) {
        els.genaiStatusDot.classList.add("active");
        const modelShort = (data.genai_engine.model || "ready").split("/").pop();
        els.genaiStatusText.textContent = `GenAI: Ready (${modelShort})`;
        els.genaiBanner.style.display = "none";
        if (els.genaiModelSelect && data.genai_engine.model) {
          for (let i = 0; i < els.genaiModelSelect.options.length; i++) {
            if (els.genaiModelSelect.options[i].value === data.genai_engine.model) {
              els.genaiModelSelect.selectedIndex = i;
              break;
            }
          }
        }
      } else {
        els.genaiStatusDot.classList.add("warning");
        els.genaiStatusText.textContent = "GenAI: Token Required";
        els.genaiBanner.style.display = "block";
      }

      if (data.environment && data.environment.disk_free_gb) {
        els.diskFreeText.textContent = `Free Disk: ${data.environment.disk_free_gb} GB`;
      }
    } catch (err) {
      console.warn("Health check error:", err);
      showToast("Unable to reach backend API. Ensure Flask is running.", "error");
    }
  }

  // =========================================================================
  // Upload & Batch Queue Management
  // =========================================================================
  function setupUpload() {
    els.dropzone.addEventListener("click", () => {
      state.appendNextUpload = false;
      els.imageInput.click();
    });
    els.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    });
    els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
    els.dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files, false);
      }
    });

    els.imageInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        const chosenFiles = Array.from(e.target.files);
        const append = state.appendNextUpload;
        state.appendNextUpload = false;
        els.imageInput.value = "";
        handleFileSelection(chosenFiles, append);
      }
    });

    if (els.btnAddMoreImages) {
      els.btnAddMoreImages.addEventListener("click", () => {
        state.appendNextUpload = true;
        els.imageInput.click();
      });
    }

    if (els.btnClearBatch) {
      els.btnClearBatch.addEventListener("click", clearBatch);
    }

    els.labelInput.addEventListener("change", async (e) => {
      const labelFiles = Array.from(e.target.files || []);
      if (labelFiles.length === 0) return;

      if (state.batchItems.length === 0) {
        showToast(`${labelFiles.length} YOLO label(s) staged — upload traffic image(s) next.`, "info");
        return;
      }

      // Pair attached labels against existing items in queue with local File refs
      const lblMap = new Map();
      labelFiles.forEach((lf) => lblMap.set(getStem(lf.name), lf));

      const toReupload = [];
      state.batchItems.forEach((item, idx) => {
        if (!item.originalFile) return;
        const matched = lblMap.get(getStem(item.originalFilename))
          || (state.batchItems.length === 1 && labelFiles.length === 1 ? labelFiles[0] : null);
        if (matched) toReupload.push({ idx, imageFile: item.originalFile, labelFile: matched });
      });

      if (toReupload.length === 0) {
        showToast("No matching image filenames found for attached .txt label(s).", "info");
        return;
      }

      showLoader(`Pairing YOLO labels for ${toReupload.length} frame(s)...`);
      try {
        for (const pair of toReupload) {
          const data = await API.uploadImage(pair.imageFile, pair.labelFile);
          state.batchItems[pair.idx] = {
            ...state.batchItems[pair.idx],
            originalImageId: data.image_id,
            originalImageUrl: API.getImageUrl(data.image_id),
            originalBBoxes: data.boxes || [],
            originalQcReport: data.qc_report || null,
          };
        }
        renderBatchQueue();
        selectBatchItem(state.selectedIndex >= 0 ? state.selectedIndex : 0);
        showToast(`Attached YOLO labels to ${toReupload.length} frame(s).`, "success");
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        hideLoader();
      }
    });
  }

  async function handleFileSelection(fileList, appendMode = false) {
    const validImgTypes = ["image/jpeg", "image/png", "image/bmp", "image/webp"];
    const imageFiles = [];
    const droppedLabels = [];

    Array.from(fileList).forEach((file) => {
      if (file.name.match(/\.txt$/i)) {
        droppedLabels.push(file);
      } else if (validImgTypes.includes(file.type) || file.name.match(/\.(jpg|jpeg|png|bmp|webp)$/i)) {
        imageFiles.push(file);
      }
    });

    if (imageFiles.length === 0) {
      showToast("Please select valid JPG, PNG, BMP, or WebP traffic image(s).", "error");
      return;
    }

    const inputLabels = Array.from(els.labelInput.files || []);
    const allLabels = [...droppedLabels, ...inputLabels];
    await executeBatchUpload(imageFiles, allLabels, appendMode);
  }

  async function executeBatchUpload(imageFiles, labelFiles = [], appendMode = false) {
    const isSingleOnly = imageFiles.length === 1 && !appendMode;
    showLoader(
      imageFiles.length === 1
        ? "Uploading & verifying surveillance image..."
        : `Uploading & verifying ${imageFiles.length} traffic images...`
    );

    try {
      let uploadedRecords = [];
      let failedCount = 0;

      if (isSingleOnly) {
        const lbl = labelFiles.find((lf) => getStem(lf.name) === getStem(imageFiles[0].name))
          || (labelFiles.length === 1 ? labelFiles[0] : null);
        const data = await API.uploadImage(imageFiles[0], lbl);
        uploadedRecords = [data];
      } else {
        const batchRes = await API.uploadBatch(imageFiles, labelFiles);
        uploadedRecords = batchRes.items || [];
        failedCount = batchRes.failed_count || 0;
      }

      const fileByName = new Map();
      imageFiles.forEach((f) => fileByName.set(f.name, f));

      const newItems = uploadedRecords.map((data) => ({
        originalImageId: data.image_id,
        originalImageUrl: data.url || API.getImageUrl(data.image_id),
        originalFilename: data.filename,
        originalWidth: data.width,
        originalHeight: data.height,
        originalBBoxes: data.boxes || [],
        originalQcReport: data.qc_report || null,
        originalFile: fileByName.get(data.filename) || null,

        augmentedImageId: null,
        augmentedImageUrl: null,
        augmentedBBoxes: [],
        rejectedBBoxes: [],
        qcReport: null,
        structuralAudit: null,
        augmentationType: null,
        mode: null,
      }));

      if (appendMode) {
        const prevLen = state.batchItems.length;
        state.batchItems.push(...newItems);
        state.selectedIndex = prevLen;
      } else {
        state.batchItems = newItems;
        state.selectedIndex = 0;
      }

      renderBatchQueue();
      renderBatchResults();
      selectBatchItem(state.selectedIndex);
      updateControlsForBatch();

      const msg = failedCount > 0
        ? `Uploaded ${newItems.length} image(s) (${failedCount} skipped due to invalid format).`
        : newItems.length === 1
        ? `Image uploaded (${newItems[0].originalWidth}×${newItems[0].originalHeight})`
        : `${newItems.length} traffic images uploaded and queued for batch augmentation.`;
      showToast(msg, "success");
      document.getElementById("studioSection")?.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      hideLoader();
    }
  }

  function clearBatch() {
    state.batchItems = [];
    state.selectedIndex = -1;
    state.originalImageId = null;
    state.originalImageUrl = null;
    state.originalFile = null;
    state.originalBBoxes = [];
    state.augmentedImageId = null;
    state.augmentedImageUrl = null;
    state.augmentedBBoxes = [];

    els.sourceSpecs.classList.remove("active");
    els.qcPanel.style.display = "none";
    els.genaiAuditCard.style.display = "none";
    renderBatchQueue();
    renderBatchResults();
    setViewMode(state.viewMode);
    updateControlsForBatch();
    updateHeroContext(null, 0, 0, 0);
    showToast("Input queue cleared.", "info");
  }

  function removeBatchItem(idx) {
    if (idx < 0 || idx >= state.batchItems.length) return;
    state.batchItems.splice(idx, 1);
    if (state.batchItems.length === 0) {
      clearBatch();
      return;
    }
    const nextIdx = Math.min(state.selectedIndex, state.batchItems.length - 1);
    renderBatchQueue();
    renderBatchResults();
    selectBatchItem(Math.max(0, nextIdx));
    updateControlsForBatch();
  }

  function selectBatchItem(idx) {
    if (idx < 0 || idx >= state.batchItems.length) return;
    state.selectedIndex = idx;
    const item = state.batchItems[idx];

    state.originalImageId = item.originalImageId;
    state.originalImageUrl = item.originalImageUrl;
    state.originalFile = item.originalFile;
    state.originalWidth = item.originalWidth;
    state.originalHeight = item.originalHeight;
    state.originalFilename = item.originalFilename;
    state.originalBBoxes = item.originalBBoxes || [];

    state.augmentedImageId = item.augmentedImageId;
    state.augmentedImageUrl = item.augmentedImageUrl;
    state.augmentedBBoxes = item.augmentedBBoxes || [];
    state.rejectedBBoxes = item.rejectedBBoxes || [];

    els.specFilename.textContent = item.originalFilename || item.originalImageId;
    els.specDims.textContent = item.originalWidth ? `${item.originalWidth} × ${item.originalHeight} px` : "-";
    els.specBoxes.textContent = `${state.originalBBoxes.length} vehicle boxes`;
    if (item.originalQcReport && item.originalQcReport.metrics) {
      els.specBlur.textContent = `Sharpness: ${Math.round(item.originalQcReport.metrics.blur_variance || 0)}`;
    } else {
      els.specBlur.textContent = "-";
    }
    els.sourceSpecs.classList.add("active");

    updateHeroContext(item.originalFilename || item.originalImageId, item.originalWidth, item.originalHeight, state.originalBBoxes.length);

    if (item.augmentedImageUrl) {
      displayComparisonPair(item.originalImageUrl, item.augmentedImageUrl, true);
      if (item.qcReport) updateQCCards(item.qcReport);
      else els.qcPanel.style.display = "none";
      updateGenAIAuditCard(item.structuralAudit);
    } else {
      displayComparisonPair(item.originalImageUrl, item.originalImageUrl, false);
      els.qcPanel.style.display = "none";
      els.genaiAuditCard.style.display = "none";
    }

    renderBatchQueue();
    renderBatchResults();
    updateControlsForBatch();
  }

  function renderBatchQueue() {
    if (!els.batchQueuePanel || !els.batchQueueList) return;
    if (state.batchItems.length === 0) {
      els.batchQueuePanel.classList.remove("active");
      els.batchQueueList.innerHTML = "";
      return;
    }

    els.batchQueuePanel.classList.add("active");
    els.batchQueueCount.textContent = `Input Queue (${state.batchItems.length})`;
    els.batchQueueList.innerHTML = "";

    state.batchItems.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = `batch-queue-item${idx === state.selectedIndex ? " active" : ""}`;
      const statusDone = Boolean(item.augmentedImageUrl);
      row.innerHTML = `
        <img class="batch-queue-thumb" src="${item.originalImageUrl}" alt="${item.originalFilename || "frame"}" />
        <div class="batch-queue-info">
          <div class="batch-queue-name">${item.originalFilename || item.originalImageId}</div>
          <div class="batch-queue-meta">${item.originalWidth}×${item.originalHeight} · ${item.originalBBoxes.length} box</div>
        </div>
        <span class="batch-queue-status${statusDone ? " done" : ""}">${statusDone ? "DONE" : "READY"}</span>
        <button type="button" class="batch-queue-remove" title="Remove from queue" aria-label="Remove image">✕</button>
      `;
      row.addEventListener("click", (e) => {
        if (e.target.closest(".batch-queue-remove")) return;
        selectBatchItem(idx);
      });
      row.querySelector(".batch-queue-remove").addEventListener("click", (e) => {
        e.stopPropagation();
        removeBatchItem(idx);
      });
      els.batchQueueList.appendChild(row);
    });
  }

  function renderBatchResults() {
    if (!els.batchResultsSection || !els.batchResultsGrid) return;
    const doneItems = state.batchItems
      .map((item, idx) => ({ item, idx }))
      .filter(({ item }) => Boolean(item.augmentedImageUrl));

    if (state.batchItems.length <= 1 || doneItems.length === 0) {
      els.batchResultsSection.style.display = "none";
      els.batchResultsGrid.innerHTML = "";
      return;
    }

    els.batchResultsSection.style.display = "block";
    els.batchResultsTitle.textContent = `Batch Augmented Outputs (${doneItems.length} of ${state.batchItems.length})`;

    const passedCount = doneItems.filter(({ item }) => !item.qcReport || item.qcReport.overall_passed).length;
    if (els.batchQcSummary) {
      els.batchQcSummary.textContent = `${passedCount}/${doneItems.length} PASSED QC`;
      els.batchQcSummary.className = `qc-pill ${passedCount === doneItems.length ? "pass" : "warn"}`;
    }

    els.batchResultsGrid.innerHTML = "";
    doneItems.forEach(({ item, idx }) => {
      const card = document.createElement("div");
      card.className = `batch-card${idx === state.selectedIndex ? " active" : ""}`;
      const qcOk = !item.qcReport || item.qcReport.overall_passed;
      const pillClass = qcOk ? "pass" : "fail";
      const pillText = qcOk ? "PASS" : "FLAGGED";
      const ssimTxt = item.structuralAudit
        ? `SSIM ${item.structuralAudit.ssim_score.toFixed(2)}`
        : `${item.augmentationType || item.mode || "AUG"}`;

      card.innerHTML = `
        <div class="batch-card-media">
          <img class="batch-card-thumb" src="${item.augmentedImageUrl}" alt="${item.originalFilename || "augmented"}" loading="lazy" />
          <span class="qc-pill ${pillClass} batch-card-badge">${pillText}</span>
        </div>
        <div class="batch-card-body">
          <div class="batch-card-title">${item.originalFilename || item.originalImageId}</div>
          <div class="batch-card-footer">
            <span class="batch-card-meta">${ssimTxt.toUpperCase()}</span>
            <button type="button" class="btn-mini btn-card-dl" title="Download this augmented output">Save</button>
          </div>
        </div>
      `;

      card.addEventListener("click", (e) => {
        if (e.target.closest(".btn-card-dl")) return;
        selectBatchItem(idx);
        document.getElementById("viewerWrapper")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });

      card.querySelector(".btn-card-dl").addEventListener("click", (e) => {
        e.stopPropagation();
        triggerFileDownload(item.augmentedImageUrl, item.augmentedImageId || "augmented_traffic.png");
      });

      els.batchResultsGrid.appendChild(card);
    });
  }

  function updateControlsForBatch() {
    const count = state.batchItems.length;
    const hasInputs = count > 0;
    els.btnApplyCV.disabled = !hasInputs;
    els.btnApplyGenAI.disabled = !hasInputs;

    if (els.btnApplyCVLabel) {
      els.btnApplyCVLabel.textContent = count > 1 ? `Apply CV to All (${count} Images)` : "Apply CV Augmentation";
    }
    if (els.btnApplyGenAILabel) {
      els.btnApplyGenAILabel.textContent = count > 1 ? `Synthesize All (${count} Images)` : "Synthesize Cloud Variation";
    }

    const doneItems = state.batchItems.filter((it) => Boolean(it.augmentedImageUrl));
    const activeHasAug = Boolean(state.augmentedImageUrl);
    els.btnDownloadImg.disabled = !activeHasAug;
    els.btnDownloadLabels.disabled = !state.augmentedBBoxes || state.augmentedBBoxes.length === 0;
    els.btnChainAugment.disabled = !activeHasAug && doneItems.length === 0;

    if (count > 1 && doneItems.length > 0) {
      els.btnChainAugment.textContent = `Chain All (${doneItems.length})`;
    } else {
      els.btnChainAugment.textContent = "Chain (Use as New Input)";
    }

    if (els.btnDownloadZip) {
      if (doneItems.length >= 2) {
        els.btnDownloadZip.style.display = "inline-flex";
        els.btnDownloadZip.disabled = false;
        els.btnDownloadZip.textContent = `Download All (${doneItems.length} Outputs .zip)`;
      } else {
        els.btnDownloadZip.style.display = "none";
        els.btnDownloadZip.disabled = true;
      }
    }
  }

  // =========================================================================
  // Augmentation (Single + Batch)
  // =========================================================================
  function buildCVPayload(imageId) {
    const payload = {
      image_id: imageId,
      augmentation_type: state.activeTransform,
      intensity: parseFloat(els.intensitySlider.value),
    };
    if (els.seedInput.value) payload.seed = parseInt(els.seedInput.value, 10);
    if (state.activeTransform === "rain") payload.angle = parseFloat(els.rainAngleSlider.value);
    else if (state.activeTransform === "night") payload.preserve_highlights = els.nightLightsCheck.checked;
    else if (state.activeTransform === "brightness" || state.activeTransform === "contrast") {
      payload.brightness = parseFloat(els.brightnessSlider.value);
      payload.contrast = parseFloat(els.contrastSlider.value);
    } else if (state.activeTransform === "shadows") payload.shadow_type = els.shadowTypeSelect.value;
    else if (state.activeTransform === "perspective") {
      payload.tilt_factor = parseFloat(els.perspTiltSlider.value);
      payload.pan_factor = parseFloat(els.perspPanSlider.value);
    }
    return payload;
  }

  function setupAugmentationTriggers() {
    els.tabCV.addEventListener("click", () => switchMode("cv"));
    els.tabGenAI.addEventListener("click", () => switchMode("genai"));

    els.transformItems.forEach((btn) => {
      btn.addEventListener("click", () => {
        els.transformItems.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.activeTransform = btn.dataset.transform;
        updateContextualControls(state.activeTransform);
      });
    });

    els.presetButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        els.presetButtons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const val = parseFloat(btn.dataset.val);
        els.intensitySlider.value = val;
        els.intensityVal.textContent = val.toFixed(2);
      });
    });

    els.intensitySlider.addEventListener("input", (e) => {
      els.intensityVal.textContent = parseFloat(e.target.value).toFixed(2);
      els.presetButtons.forEach((b) => b.classList.remove("active"));
    });

    els.rainAngleSlider.addEventListener("input", (e) => { els.rainAngleVal.textContent = `${e.target.value}°`; });
    els.brightnessSlider.addEventListener("input", (e) => { els.brightnessVal.textContent = parseFloat(e.target.value).toFixed(2); });
    els.contrastSlider.addEventListener("input", (e) => { els.contrastVal.textContent = parseFloat(e.target.value).toFixed(2); });
    els.perspTiltSlider.addEventListener("input", (e) => { els.perspTiltVal.textContent = parseFloat(e.target.value).toFixed(2); });
    els.perspPanSlider.addEventListener("input", (e) => { els.perspPanVal.textContent = parseFloat(e.target.value).toFixed(2); });
    els.genaiGuidanceSlider.addEventListener("input", (e) => { els.genaiGuidanceVal.textContent = parseFloat(e.target.value).toFixed(1); });
    els.genaiImgGuidanceSlider.addEventListener("input", (e) => { els.genaiImgGuidanceVal.textContent = parseFloat(e.target.value).toFixed(1); });

    const updateGenAIPromptVisibility = () => {
      if (els.genaiCustomPromptGroup) els.genaiCustomPromptGroup.style.display = els.genaiInstructionSelect.value === "custom" ? "block" : "none";
    };
    els.genaiInstructionSelect.addEventListener("change", updateGenAIPromptVisibility);
    updateGenAIPromptVisibility();

    const updateGenAIModelVisibility = () => {
      if (els.genaiCustomModelGroup && els.genaiModelSelect) els.genaiCustomModelGroup.style.display = els.genaiModelSelect.value === "custom" ? "block" : "none";
    };
    if (els.genaiModelSelect) { els.genaiModelSelect.addEventListener("change", updateGenAIModelVisibility); updateGenAIModelVisibility(); }

    els.btnApplyCV.addEventListener("click", async () => {
      if (state.batchItems.length === 0 && !state.originalImageId) {
        showToast("Upload a traffic image first.", "error");
        return;
      }

      const isBatch = state.batchItems.length > 1;
      showLoader(
        isBatch
          ? `Applying ${state.activeTransform} to ${state.batchItems.length} frames...`
          : `Applying ${state.activeTransform} transformation...`
      );

      try {
        if (isBatch) {
          const payload = buildCVPayload(null);
          delete payload.image_id;
          payload.mode = "cv";
          payload.image_ids = state.batchItems.map((it) => it.originalImageId);

          const batchRes = await API.augmentBatch(payload);
          applyBatchResultsToState(batchRes.results || [], "cv");
          showToast(
            `Batch complete: ${batchRes.total_succeeded}/${batchRes.total_requested} augmented (${state.activeTransform}).`,
            "success"
          );
        } else {
          const payload = buildCVPayload(state.originalImageId);
          const res = await API.augmentCV(payload);
          setAugmentedResult(res, "cv");
          showToast(`Augmentation complete: ${res.augmentation_type}`, "success");
        }
        await loadHistory();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        hideLoader();
      }
    });

    els.btnApplyGenAI.addEventListener("click", async () => {
      if (state.batchItems.length === 0 && !state.originalImageId) {
        showToast("Upload a traffic image first.", "error");
        return;
      }
      let instruction = els.genaiInstructionSelect.value;
      if (instruction === "custom") {
        instruction = els.genaiCustomPrompt.value.trim();
        if (!instruction) { showToast("Enter a custom prompt.", "error"); return; }
      }
      let modelName = els.genaiModelSelect ? els.genaiModelSelect.value : "timbrooks/instruct-pix2pix";
      if (modelName === "custom" && els.genaiCustomModel) modelName = els.genaiCustomModel.value.trim() || "timbrooks/instruct-pix2pix";
      const modelDisplay = modelName.split("/").pop();

      const isBatch = state.batchItems.length > 1;
      showLoader(
        isBatch
          ? `Synthesizing ${state.batchItems.length} variations (${modelDisplay})...`
          : `Executing diffusion synthesis (${modelDisplay})...`
      );

      try {
        if (isBatch) {
          const payload = {
            mode: "genai",
            image_ids: state.batchItems.map((it) => it.originalImageId),
            instruction,
            model: modelName,
            fallback: true,
            guidance_scale: parseFloat(els.genaiGuidanceSlider.value),
            image_guidance_scale: parseFloat(els.genaiImgGuidanceSlider.value),
          };
          const batchRes = await API.augmentBatch(payload);
          if (batchRes.status === "unavailable") { showToast(`GenAI Unavailable: ${batchRes.error_message}`, "error"); return; }
          if (batchRes.status === "failed") { showToast(`GenAI Failed: ${batchRes.error_message}`, "error"); return; }

          applyBatchResultsToState(batchRes.results || [], "genai");
          showToast(`Batch synthesis complete: ${batchRes.total_succeeded}/${batchRes.total_requested} variations generated.`, "success");
        } else {
          const payload = {
            image_id: state.originalImageId,
            instruction,
            model: modelName,
            fallback: true,
            guidance_scale: parseFloat(els.genaiGuidanceSlider.value),
            image_guidance_scale: parseFloat(els.genaiImgGuidanceSlider.value),
          };
          const res = await API.augmentGenAI(payload);
          if (res.status === "unavailable") { showToast(`GenAI Unavailable: ${res.error_message}`, "error"); return; }
          if (res.status === "failed") { showToast(`GenAI Failed: ${res.error_message}`, "error"); return; }
          setAugmentedResult(res, "genai");
          if (res.metadata && res.metadata.used_fallback) showToast("Synthesized with neural simulation fallback.", "info");
          else showToast("Cloud Generative variation synthesized!", "success");
        }
        await loadHistory();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        hideLoader();
      }
    });
  }

  function applyBatchResultsToState(results, mode) {
    const bySource = new Map();
    results.forEach((r) => {
      if (r.source_image_id) bySource.set(r.source_image_id, r);
    });

    state.batchItems.forEach((item, idx) => {
      const r = bySource.get(item.originalImageId) || results[idx];
      if (!r || r.status !== "success") return;

      item.augmentedImageId = r.image_id;
      item.augmentedImageUrl = r.url || API.getImageUrl(r.image_id);
      if (Array.isArray(r.bboxes)) item.augmentedBBoxes = r.bboxes;
      else if (mode === "genai") item.augmentedBBoxes = [];
      else item.augmentedBBoxes = [...(item.originalBBoxes || [])];
      item.rejectedBBoxes = r.rejected_bboxes || [];
      item.qcReport = r.qc_report || null;
      item.structuralAudit = r.structural_audit || null;
      item.augmentationType = r.augmentation_type || r.instruction || mode;
      item.mode = mode;
    });

    renderBatchQueue();
    renderBatchResults();
    const targetIdx = state.selectedIndex >= 0 ? state.selectedIndex : 0;
    selectBatchItem(targetIdx);
  }

  function switchMode(mode) {
    state.activeTab = mode;
    els.tabCV.classList.toggle("active", mode === "cv");
    els.tabGenAI.classList.toggle("active", mode === "genai");
    els.cvControls.style.display = mode === "cv" ? "block" : "none";
    els.genaiControls.style.display = mode === "genai" ? "block" : "none";
  }

  function updateContextualControls(transform) {
    els.contextualOptions.forEach((opt) => (opt.style.display = "none"));
    const targetOpt = document.getElementById(`opt_${transform}`);
    if (targetOpt) targetOpt.style.display = "block";
  }

  // =========================================================================
  // Viewer
  // =========================================================================
  function setupViewer() {
    els.btnViewSplit.addEventListener("click", () => setViewMode("split"));
    els.btnViewSide.addEventListener("click", () => setViewMode("side_by_side"));
    els.btnToggleBBoxes.addEventListener("click", () => {
      state.showBBoxes = !state.showBBoxes;
      els.btnToggleBBoxes.classList.toggle("active", state.showBBoxes);
      renderAllCanvases();
    });

    let isDragging = false;
    const updateFromClientX = (clientX) => {
      const rect = els.splitViewer.getBoundingClientRect();
      if (rect.width <= 0) return;
      let percent = ((clientX - rect.left) / rect.width) * 100;
      percent = Math.max(5, Math.min(95, percent));
      state.splitPercent = percent;
      updateSplitHandle(percent);
    };
    const startDrag = (e) => {
      isDragging = true;
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      updateFromClientX(clientX);
      if (e.cancelable) e.preventDefault();
    };
    const stopDrag = () => { isDragging = false; };
    const doDrag = (e) => {
      if (!isDragging) return;
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      updateFromClientX(clientX);
    };

    els.splitViewer.addEventListener("mousedown", startDrag);
    window.addEventListener("mouseup", stopDrag);
    window.addEventListener("mousemove", doDrag);
    els.splitViewer.addEventListener("touchstart", startDrag, { passive: false });
    window.addEventListener("touchend", stopDrag);
    window.addEventListener("touchmove", doDrag, { passive: true });
    updateSplitHandle(50);

    window.addEventListener("resize", () => {
      state.viewMode === "split" ? syncSplitDimensions() : renderAllCanvases();
    });
  }

  function syncSplitDimensions() {
    if (!els.splitAugmentedImg || !els.splitOriginalImg) return;
    const w = els.splitAugmentedImg.clientWidth || els.splitAugmentedImg.offsetWidth;
    const h = els.splitAugmentedImg.clientHeight || els.splitAugmentedImg.offsetHeight;
    if (w > 0 && h > 0) {
      els.splitOriginalImg.style.width = `${w}px`;
      els.splitOriginalImg.style.height = `${h}px`;
      els.splitOriginalImg.style.maxWidth = "none";
      renderAllCanvases();
    }
  }

  function updateSplitHandle(percent) {
    els.splitOverlay.style.width = `${percent}%`;
    els.splitHandle.style.left = `${percent}%`;
    syncSplitDimensions();
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    els.btnViewSplit.classList.toggle("active", mode === "split");
    els.btnViewSide.classList.toggle("active", mode === "side_by_side");
    if (!state.originalImageUrl && !state.augmentedImageUrl) {
      els.emptyViewer.style.display = "flex";
      els.splitViewer.classList.remove("active");
      els.sideBySideViewer.classList.remove("active");
      return;
    }
    els.emptyViewer.style.display = "none";
    if (mode === "split") {
      els.splitViewer.classList.add("active");
      els.sideBySideViewer.classList.remove("active");
      requestAnimationFrame(() => syncSplitDimensions());
    } else {
      els.sideBySideViewer.classList.add("active");
      els.splitViewer.classList.remove("active");
      requestAnimationFrame(() => renderAllCanvases());
    }
  }

  function displayComparisonPair(origUrl, augUrl, isAugmented) {
    els.emptyViewer.style.display = "none";
    if (els.splitRightBadge) els.splitRightBadge.textContent = isAugmented ? "AUGMENTED" : "PREVIEW";
    els.splitOriginalImg.src = origUrl;
    els.splitAugmentedImg.src = augUrl;
    els.sideOrigImg.src = origUrl;
    els.sideAugImg.src = augUrl;
    setViewMode(state.viewMode);

    const sync = () => syncSplitDimensions();
    els.splitAugmentedImg.onload = sync;
    els.splitOriginalImg.onload = sync;
    if (els.splitAugmentedImg.complete) sync();

    const renderSide = () => renderAllCanvases();
    els.sideOrigImg.onload = renderSide;
    els.sideAugImg.onload = renderSide;
    if (els.sideOrigImg.complete && els.sideAugImg.complete) renderSide();
  }

  function setAugmentedResult(res, type) {
    const augUrl = res.url || API.getImageUrl(res.image_id);
    state.augmentedImageUrl = augUrl;
    state.augmentedImageId = res.image_id;

    if (!state.originalImageUrl) {
      const srcUrl = res.source_url || augUrl;
      state.originalImageId = res.source_image_id || res.image_id;
      state.originalImageUrl = srcUrl;
      if (els.btnApplyCV && res.source_image_id) els.btnApplyCV.disabled = false;
      if (els.btnApplyGenAI && res.source_image_id) els.btnApplyGenAI.disabled = false;
      if (res.source_image_id) updateHeroContext(res.source_image_id, "-", "-", 0);
    }

    if (Array.isArray(res.bboxes)) state.augmentedBBoxes = res.bboxes;
    else if (type === "genai") state.augmentedBBoxes = [];
    else if (state.originalBBoxes && state.originalBBoxes.length > 0) state.augmentedBBoxes = [...state.originalBBoxes];
    else state.augmentedBBoxes = [];
    state.rejectedBBoxes = res.rejected_bboxes || [];

    // Update active batch item if present
    if (state.selectedIndex >= 0 && state.batchItems[state.selectedIndex]) {
      const item = state.batchItems[state.selectedIndex];
      item.augmentedImageId = state.augmentedImageId;
      item.augmentedImageUrl = augUrl;
      item.augmentedBBoxes = [...state.augmentedBBoxes];
      item.rejectedBBoxes = [...state.rejectedBBoxes];
      item.qcReport = res.qc_report || null;
      item.structuralAudit = res.structural_audit || null;
      item.augmentationType = res.augmentation_type || res.instruction || type;
      item.mode = type;
      renderBatchQueue();
      renderBatchResults();
    }

    displayComparisonPair(state.originalImageUrl, augUrl, true);
    if (res.qc_report) updateQCCards(res.qc_report);
    updateGenAIAuditCard(res.structural_audit || null);
    updateControlsForBatch();
  }

  function updateGenAIAuditCard(audit) {
    if (audit) {
      els.genaiAuditCard.style.display = "flex";
      els.genaiSsimVal.textContent = audit.ssim_score.toFixed(3);
      els.genaiEdgeVal.textContent = audit.edge_preservation_score.toFixed(3);
      els.genaiReviewPill.textContent = audit.flagged_for_manual_review ? "FLAGGED FOR REVIEW" : "PASS";
      els.genaiReviewPill.className = `qc-pill ${audit.flagged_for_manual_review ? "fail" : "pass"}`;
    } else {
      els.genaiAuditCard.style.display = "none";
    }
  }

  function updateQCCards(qc) {
    els.qcPanel.style.display = "grid";
    const m = qc.metrics || {};
    els.qcBlurVal.textContent = Math.round(m.blur_variance || 0);
    els.qcBrightVal.textContent = Math.round(m.mean_brightness || 0);
    els.qcContrastVal.textContent = Math.round(m.contrast_std || 0);
    els.qcOverallPill.textContent = qc.overall_passed ? "PASSED QC" : "FLAGGED";
    els.qcOverallPill.className = `qc-pill ${qc.overall_passed ? "pass" : "fail"}`;
    const checks = qc.checks || {};
    if (checks.blur) { els.qcBlurPill.textContent = checks.blur.passed ? "PASS" : "FAIL"; els.qcBlurPill.className = `qc-pill ${checks.blur.passed ? "pass" : "fail"}`; }
    if (checks.brightness) { els.qcBrightPill.textContent = checks.brightness.passed ? "PASS" : "FAIL"; els.qcBrightPill.className = `qc-pill ${checks.brightness.passed ? "pass" : "fail"}`; }
    if (checks.contrast) { els.qcContrastPill.textContent = checks.contrast.passed ? "PASS" : "FAIL"; els.qcContrastPill.className = `qc-pill ${checks.contrast.passed ? "pass" : "fail"}`; }
  }

  // =========================================================================
  // Canvas BBox Rendering
  // =========================================================================
  function getRenderedImageBox(img) {
    const cw = img.clientWidth || img.offsetWidth;
    const ch = img.clientHeight || img.offsetHeight;
    const nw = img.naturalWidth || cw;
    const nh = img.naturalHeight || ch;
    if (cw === 0 || ch === 0 || nw === 0 || nh === 0) return { x: 0, y: 0, w: cw, h: ch };
    const imgRatio = nw / nh;
    const boxRatio = cw / ch;
    let drawW = cw, drawH = ch, drawX = 0, drawY = 0;
    if (Math.abs(imgRatio - boxRatio) > 0.005) {
      if (imgRatio > boxRatio) {
        drawW = cw;
        drawH = cw / imgRatio;
        drawY = (ch - drawH) / 2;
      } else {
        drawH = ch;
        drawW = ch * imgRatio;
        drawX = (cw - drawW) / 2;
      }
    }
    return { x: drawX + img.offsetLeft, y: drawY + img.offsetTop, w: drawW, h: drawH };
  }

  function resizeCanvasToImage(canvas, img) {
    if (!canvas || !img) return;
    const box = getRenderedImageBox(img);
    if (box.w <= 0 || box.h <= 0) return;
    canvas.style.position = "absolute";
    canvas.style.left = `${box.x}px`;
    canvas.style.top = `${box.y}px`;
    canvas.style.width = `${box.w}px`;
    canvas.style.height = `${box.h}px`;
    canvas.width = Math.round(box.w);
    canvas.height = Math.round(box.h);
  }

  function renderAllCanvases() {
    if (state.viewMode === "split") {
      resizeCanvasToImage(els.splitOrigCanvas, els.splitOriginalImg);
      resizeCanvasToImage(els.splitAugCanvas, els.splitAugmentedImg);
      renderBBoxes(els.splitOrigCanvas, state.originalBBoxes);
      renderBBoxes(els.splitAugCanvas, state.augmentedImageUrl ? state.augmentedBBoxes : state.originalBBoxes);
    } else {
      resizeCanvasToImage(els.sideOrigCanvas, els.sideOrigImg);
      resizeCanvasToImage(els.sideAugCanvas, els.sideAugImg);
      renderBBoxes(els.sideOrigCanvas, state.originalBBoxes);
      renderBBoxes(els.sideAugCanvas, state.augmentedImageUrl ? state.augmentedBBoxes : state.originalBBoxes);
    }
  }

  function renderBBoxes(canvas, bboxes) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d"); ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!state.showBBoxes || !bboxes || bboxes.length === 0) return;
    const w = canvas.width, h = canvas.height;
    bboxes.forEach((b) => {
      const clsInfo = CLASS_CONFIG[b.class_id] || { name: `cls_${b.class_id}`, color: "#38BDF8" };
      const boxW = b.width * w, boxH = b.height * h;
      const xmin = (b.x_center * w) - (boxW / 2), ymin = (b.y_center * h) - (boxH / 2);
      ctx.lineWidth = 2.5; ctx.strokeStyle = clsInfo.color; ctx.strokeRect(xmin, ymin, boxW, boxH);
      ctx.font = "bold 11px monospace"; const labelText = clsInfo.name.toUpperCase();
      const textMetrics = ctx.measureText(labelText); const pillW = textMetrics.width + 10; const pillH = 16;
      ctx.fillStyle = clsInfo.color; ctx.fillRect(xmin, Math.max(0, ymin - pillH), pillW, pillH);
      ctx.fillStyle = "#0A0E17"; ctx.fillText(labelText, xmin + 5, Math.max(12, ymin - 3));
    });
  }

  // =========================================================================
  // Export & Chaining Actions
  // =========================================================================
  function triggerFileDownload(url, filename) {
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  }

  function setupExportActions() {
    els.btnDownloadImg.addEventListener("click", () => {
      if (!state.augmentedImageUrl) return;
      triggerFileDownload(state.augmentedImageUrl, state.augmentedImageId || "augmented_traffic.png");
      showToast("Download started.", "success");
    });

    els.btnDownloadLabels.addEventListener("click", () => {
      if (!state.augmentedBBoxes || state.augmentedBBoxes.length === 0) return;
      const lines = state.augmentedBBoxes.map((b) => `${b.class_id} ${b.x_center.toFixed(6)} ${b.y_center.toFixed(6)} ${b.width.toFixed(6)} ${b.height.toFixed(6)}`);
      const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
      triggerFileDownload(
        URL.createObjectURL(blob),
        (state.augmentedImageId || "augmented_traffic").replace(/\.[^/.]+$/, "") + ".txt"
      );
      showToast("YOLO annotations downloaded.", "success");
    });

    if (els.btnDownloadZip) {
      els.btnDownloadZip.addEventListener("click", async () => {
        const augIds = state.batchItems.map((it) => it.augmentedImageId).filter(Boolean);
        if (augIds.length === 0) return;
        showLoader(`Packaging ${augIds.length} augmented outputs into ZIP...`);
        try {
          const blob = await API.exportZip(augIds, true);
          const url = URL.createObjectURL(blob);
          triggerFileDownload(url, `trafficaugment_batch_${augIds.length}_images.zip`);
          setTimeout(() => URL.revokeObjectURL(url), 5000);
          showToast(`Downloaded ${augIds.length} augmented images (+ labels) as ZIP.`, "success");
        } catch (err) {
          showToast(err.message, "error");
        } finally {
          hideLoader();
        }
      });
    }

    els.btnChainAugment.addEventListener("click", () => {
      if (state.batchItems.length > 1) {
        let chainedCount = 0;
        state.batchItems.forEach((item) => {
          if (!item.augmentedImageUrl || !item.augmentedImageId) return;
          item.originalImageId = item.augmentedImageId;
          item.originalImageUrl = item.augmentedImageUrl;
          item.originalBBoxes = [...(item.augmentedBBoxes || [])];
          item.originalQcReport = item.qcReport;
          item.originalFile = null;
          item.augmentedImageId = null;
          item.augmentedImageUrl = null;
          item.augmentedBBoxes = [];
          item.qcReport = null;
          item.structuralAudit = null;
          chainedCount++;
        });
        if (chainedCount > 0) {
          renderBatchQueue();
          renderBatchResults();
          selectBatchItem(state.selectedIndex >= 0 ? state.selectedIndex : 0);
          showToast(`Chained all ${chainedCount} outputs as new inputs for multi-pass augmentation!`, "info");
        }
        return;
      }

      if (!state.augmentedImageUrl || !state.augmentedImageId) return;
      if (state.batchItems.length === 1) {
        const it = state.batchItems[0];
        it.originalImageId = state.augmentedImageId;
        it.originalImageUrl = state.augmentedImageUrl;
        it.originalBBoxes = [...state.augmentedBBoxes];
        it.originalFile = null;
        it.augmentedImageId = null;
        it.augmentedImageUrl = null;
        it.augmentedBBoxes = [];
        it.qcReport = null;
        it.structuralAudit = null;
        selectBatchItem(0);
      } else {
        state.originalImageId = state.augmentedImageId;
        state.originalImageUrl = state.augmentedImageUrl;
        state.originalBBoxes = [...state.augmentedBBoxes];
        state.augmentedImageId = null;
        state.augmentedImageUrl = null;
        displayComparisonPair(state.originalImageUrl, state.originalImageUrl, false);
        updateHeroContext(state.originalImageId, state.originalWidth || "-", state.originalHeight || "-", state.originalBBoxes.length);
        updateControlsForBatch();
      }
      showToast("Chained! Augmented image is now the new source.", "info");
    });
  }

  // =========================================================================
  // History
  // =========================================================================
  async function loadHistory() {
    try { const data = await API.getHistory(30); renderHistory(data.records || []); }
    catch (err) { console.warn("Failed to load history:", err); }
  }

  function renderHistory(records) {
    els.historyGrid.innerHTML = "";
    if (records.length === 0) { els.historyGrid.innerHTML = "<p class='history-empty-msg'>No generations recorded yet.</p>"; return; }
    records.forEach((r) => {
      const item = document.createElement("div"); item.className = "history-item";
      const imgUrl = r.url || API.getImageUrl(r.output_image_id);
      const srcUrl = r.source_image_id ? API.getImageUrl(r.source_image_id) : imgUrl;
      const timeStr = r.timestamp ? new Date(r.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : "";
      item.innerHTML = `<img class="history-thumb" src="${imgUrl}" alt="${r.augmentation || r.instruction || 'image'}" loading="lazy" /><div class="history-meta"><div class="history-aug">${r.augmentation || r.instruction || r.type}</div><div class="history-time">${timeStr}</div></div>`;
      item.addEventListener("click", () => {
        setAugmentedResult(
          {
            image_id: r.output_image_id,
            url: imgUrl,
            source_image_id: r.source_image_id,
            source_url: srcUrl,
            augmentation_type: r.augmentation,
            bboxes: [],
          },
          r.type === "generative_ai" ? "genai" : "cv"
        );
        showToast(`Loaded ${r.augmentation || r.instruction || 'generation'} from history`, "info");
      });
      els.historyGrid.appendChild(item);
    });
  }

  els.btnRefreshHistory.addEventListener("click", async () => { await loadHistory(); showToast("History refreshed.", "info"); });

  // =========================================================================
  // Helpers
  // =========================================================================
  function showLoader(msg = "Processing...") { state.isProcessing = true; els.loaderText.textContent = msg; els.loaderOverlay.classList.add("active"); }
  function hideLoader() { state.isProcessing = false; els.loaderOverlay.classList.remove("active"); }

  function showToast(msg, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${type} show`;
    const icon = type === "error" ? "⚠️" : type === "success" ? "✓" : "ℹ️";
    toast.innerHTML = `<span>${icon}</span> <span>${msg}</span>`;
    els.toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(100%)";
      toast.style.transition = "all 0.3s ease";
      setTimeout(() => toast.remove(), 300);
    }, 4000);
  }

  function setupEventListeners() { setupUpload(); setupAugmentationTriggers(); setupViewer(); setupExportActions(); }

  init();
});
