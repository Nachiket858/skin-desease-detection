/**
 * DermAI — Main JavaScript
 * Handles drag-and-drop upload, image preview, form submission with loader.
 */

(function () {
  "use strict";

  // ── DOM References ──────────────────────────────────────────────────────────
  const dropZone     = document.getElementById("drop-zone");
  const fileInput    = document.getElementById("file-input");
  const dropIdle     = document.getElementById("drop-idle");
  const dropPreview  = document.getElementById("drop-preview");
  const previewImg   = document.getElementById("preview-img");
  const previewName  = document.getElementById("preview-filename");
  const btnRemove    = document.getElementById("btn-remove");
  const submitBtn    = document.getElementById("submit-btn");
  const btnText      = submitBtn?.querySelector(".btn-text");
  const btnIcon      = submitBtn?.querySelector(".btn-icon");
  const btnLoader    = document.getElementById("btn-loader");
  const uploadForm   = document.getElementById("upload-form");

  if (!dropZone) return; // Not on upload page

  // ── Drag & Drop ──────────────────────────────────────────────────────────────
  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      handleFile(files[0]);
      // Sync with input element
      const dt = new DataTransfer();
      dt.items.add(files[0]);
      fileInput.files = dt.files;
    }
  });

  // ── File Input Change ────────────────────────────────────────────────────────
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  });

  // ── Handle Selected File ─────────────────────────────────────────────────────
  function handleFile(file) {
    // Validate type
    const allowed = ["image/jpeg", "image/png", "image/bmp", "image/webp", "image/tiff"];
    if (!allowed.includes(file.type)) {
      showDropError("Unsupported file type. Please choose a JPG, PNG, BMP, or WEBP image.");
      return;
    }

    // Validate size (16 MB)
    if (file.size > 16 * 1024 * 1024) {
      showDropError("File exceeds 16 MB. Please upload a smaller image.");
      return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewName.textContent = truncate(file.name, 30);
      dropIdle.classList.add("hidden");
      dropPreview.classList.remove("hidden");
      submitBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  // ── Remove File ──────────────────────────────────────────────────────────────
  btnRemove?.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    fileInput.value = "";
    previewImg.src = "";
    dropPreview.classList.add("hidden");
    dropIdle.classList.remove("hidden");
    submitBtn.disabled = true;
  });

  // ── Form Submit — Show Loader ─────────────────────────────────────────────────
  uploadForm?.addEventListener("submit", () => {
    if (submitBtn.disabled) return;
    btnText.classList.add("hidden");
    btnIcon.classList.add("hidden");
    btnLoader.classList.remove("hidden");
    submitBtn.disabled = true;
  });

  // ── Helpers ───────────────────────────────────────────────────────────────────
  function truncate(str, max) {
    return str.length <= max ? str : str.slice(0, max - 3) + "…";
  }

  function showDropError(msg) {
    const prev = dropZone.querySelector(".drop-error-msg");
    if (prev) prev.remove();
    const el = document.createElement("p");
    el.className = "drop-error-msg";
    el.style.cssText = "color:#ff8080;font-size:13px;margin-top:8px;";
    el.textContent = msg;
    dropIdle.appendChild(el);
    setTimeout(() => el.remove(), 4000);
  }

  // ── Result page: Animate confidence ring ─────────────────────────────────────
  const ringFill = document.querySelector(".ring-fill");
  if (ringFill) {
    const target = parseFloat(ringFill.getAttribute("stroke-dasharray")) || 0;
    ringFill.style.strokeDasharray = "0, 100";
    setTimeout(() => {
      ringFill.style.transition = "stroke-dasharray 1.2s cubic-bezier(0.4, 0, 0.2, 1)";
      ringFill.style.strokeDasharray = `${target}, 100`;
    }, 200);
  }

  // ── Animate prediction bars on result page ───────────────────────────────────
  document.querySelectorAll(".pred-bar").forEach((bar, i) => {
    const target = bar.style.getPropertyValue("--bar-w");
    bar.style.width = "0%";
    setTimeout(() => {
      bar.style.transition = "width 0.8s cubic-bezier(0.4, 0, 0.2, 1)";
      bar.style.width = target;
    }, 200 + i * 80);
  });

})();
