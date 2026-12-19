/**
 * TrafficAugment AI - API Client
 * Clean RESTful client wrapper for backend endpoints.
 */

const API = {
  /**
   * Fetches health telemetry, engine status, and hardware metrics.
   */
  async getHealth() {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`Health check failed: HTTP ${res.status}`);
    return await res.json();
  },

  /**
   * Uploads an image file with optional companion YOLO annotation file.
   * @param {File} imageFile
   * @param {File|null} labelFile
   */
  async uploadImage(imageFile, labelFile = null) {
    const formData = new FormData();
    formData.append("image", imageFile);
    if (labelFile) {
      formData.append("label", labelFile);
    }

    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.message || `Upload failed: HTTP ${res.status}`);
    }
    return data;
  },

  /**
   * Uploads multiple image files with optional matched YOLO annotation files.
   * @param {File[]} imageFiles
   * @param {File[]} labelFiles
   */
  async uploadBatch(imageFiles, labelFiles = []) {
    const formData = new FormData();
    Array.from(imageFiles).forEach((f) => formData.append("images", f));
    Array.from(labelFiles || []).forEach((lf) => formData.append("labels", lf));

    const res = await fetch("/api/upload/batch", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.message || `Batch upload failed: HTTP ${res.status}`);
    }
    return data;
  },

  /**
   * Triggers deterministic CV image augmentation.
   * @param {Object} params
   */
  async augmentCV(params) {
    const res = await fetch("/api/augment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.message || `Augmentation failed: HTTP ${res.status}`);
    }
    return data;
  },

  /**
   * Triggers cloud generative AI environmental synthesis.
   * @param {Object} params
   */
  async augmentGenAI(params) {
    const res = await fetch("/api/augment/genai", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.message || `GenAI request failed: HTTP ${res.status}`);
    }
    return data;
  },

  /**
   * Triggers batch CV or GenAI augmentation across multiple image IDs.
   * @param {Object} params
   */
  async augmentBatch(params) {
    const res = await fetch("/api/augment/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.message || data.error_message || `Batch augmentation failed: HTTP ${res.status}`);
    }
    return data;
  },

  /**
   * Downloads a ZIP archive containing all specified augmented images and labels.
   * @param {string[]} imageIds
   * @param {boolean} includeLabels
   */
  async exportZip(imageIds, includeLabels = true) {
    const res = await fetch("/api/export/zip", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_ids: imageIds, include_labels: includeLabels }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.message || `ZIP export failed: HTTP ${res.status}`);
    }
    return await res.blob();
  },

  /**
   * Retrieves persistent generation history.
   * @param {number} limit
   */
  async getHistory(limit = 50) {
    const res = await fetch(`/api/history?limit=${limit}`);
    if (!res.ok) throw new Error(`Failed to fetch history: HTTP ${res.status}`);
    return await res.json();
  },

  /**
   * Constructs image URL for an image ID.
   * @param {string} imageId
   */
  getImageUrl(imageId) {
    if (!imageId) return "";
    if (imageId.startsWith("/api/image/")) return imageId;
    return `/api/image/${encodeURIComponent(imageId)}`;
  },
};

window.API = API;
