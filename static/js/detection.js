// Real-time sign language detection, stabilization, and sentence formation
document.addEventListener("DOMContentLoaded", () => {
    const startBtn = document.getElementById("startDetectionBtn");
    const stopBtn = document.getElementById("stopDetectionBtn");
    const videoEl = document.getElementById("webcamVideo");
    const canvasEl = document.getElementById("captureCanvas");
    const annotatedPreview = document.getElementById("annotatedPreview");
    const placeholder = document.getElementById("cameraPlaceholder");
    const cameraStatus = document.getElementById("cameraStatus");
    const errorAlert = document.getElementById("cameraErrorAlert");

    const predictedSignEl = document.getElementById("predictedSign");
    const handStatusTextEl = document.getElementById("handStatusText");
    const confidenceEl = document.getElementById("predictionConfidence");
    const confidenceBarEl = document.getElementById("confidenceBar");

    const sentenceOutputEl = document.getElementById("sentenceOutput");
    const signCountBadgeEl = document.getElementById("signCountBadge");
    const addSpaceBtn = document.getElementById("addSpaceBtn");
    const backspaceBtn = document.getElementById("backspaceBtn");
    const copySentenceBtn = document.getElementById("copySentenceBtn");
    const clearSentenceBtn = document.getElementById("clearSentenceBtn");
    const saveSessionBtn = document.getElementById("saveSessionBtn");
    const sessionSaveFeedback = document.getElementById("sessionSaveFeedback");

    if (!startBtn || !videoEl || !canvasEl) return;

    const csrfToken = document.querySelector('meta[name="csrf-token"]')?.getAttribute("content") || "";
    const webcam = new WebcamManager(videoEl, canvasEl);

    let isRunning = false;
    let isRequestPending = false;
    let loopTimer = null;

    // Stabilization state
    const STABILIZATION_REQUIRED = 3;
    let streakLabel = null;
    let streakCount = 0;
    let lastCommittedLabel = null;
    let cooldownFrames = 0;

    // Sentence state
    let recognizedSigns = [];
    let sentenceText = "";

    function updateSentenceUI() {
        sentenceOutputEl.textContent = sentenceText;
        signCountBadgeEl.textContent = `${recognizedSigns.length} sign${recognizedSigns.length === 1 ? "" : "s"}`;
    }

    function commitSign(label) {
        const upper = String(label).toUpperCase();
        if (upper === "SPACE") {
            if (sentenceText && !sentenceText.endsWith(" ")) {
                sentenceText += " ";
                recognizedSigns.push("SPACE");
            }
        } else if (upper === "DEL") {
            if (sentenceText.length > 0) {
                sentenceText = sentenceText.slice(0, -1);
                recognizedSigns.push("DEL");
            }
        } else {
            sentenceText += label;
            recognizedSigns.push(label);
        }
        updateSentenceUI();
    }

    function showError(msg) {
        errorAlert.textContent = msg;
        errorAlert.classList.remove("d-none");
    }

    function hideError() {
        errorAlert.classList.add("d-none");
        errorAlert.textContent = "";
    }

    async function processNextFrame() {
        if (!isRunning || isRequestPending) return;
        const frameData = webcam.captureFrameDataUrl();
        if (!frameData) return;

        isRequestPending = true;
        try {
            const resp = await fetch("/api/predict_frame", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "X-CSRFToken": csrfToken,
                },
                body: JSON.stringify({ image: frameData }),
            });
            const data = await resp.json();

            if (!resp.ok || !data.success) {
                showError(data.error || "Failed to process frame.");
                return;
            }

            if (data.annotated_frame) {
                annotatedPreview.src = data.annotated_frame;
                annotatedPreview.classList.remove("d-none");
                placeholder.classList.add("d-none");
            }

            if (!data.hand_detected) {
                predictedSignEl.textContent = "--";
                handStatusTextEl.textContent = "No hand detected";
                confidenceEl.textContent = "0%";
                confidenceBarEl.style.width = "0%";
                streakLabel = null;
                streakCount = 0;
                cooldownFrames = 0;
                lastCommittedLabel = null;
                return;
            }

            const confPct = Math.round((data.confidence || 0) * 100);
            confidenceEl.textContent = `${confPct}%`;
            confidenceBarEl.style.width = `${confPct}%`;

            if (!data.model_loaded) {
                predictedSignEl.textContent = "?";
                handStatusTextEl.textContent = "Hand detected (model not trained)";
                return;
            }

            const label = data.display_label || data.label || "--";
            predictedSignEl.textContent = label;
            handStatusTextEl.textContent = label === "Uncertain" ? "Low confidence — hold steady" : "Hand tracked";

            if (cooldownFrames > 0) {
                cooldownFrames -= 1;
            }

            if (data.label && label !== "Uncertain") {
                if (data.label === streakLabel) {
                    streakCount += 1;
                } else {
                    streakLabel = data.label;
                    streakCount = 1;
                }

                if (
                    streakCount >= STABILIZATION_REQUIRED &&
                    (data.label !== lastCommittedLabel || cooldownFrames === 0)
                ) {
                    if (data.label !== lastCommittedLabel) {
                        commitSign(data.label);
                        lastCommittedLabel = data.label;
                        cooldownFrames = 8;
                    }
                }
            }
        } catch (err) {
            showError("Network error while communicating with detection server.");
        } finally {
            isRequestPending = false;
        }
    }

    startBtn.addEventListener("click", async () => {
        hideError();
        try {
            await webcam.start();
            isRunning = true;
            startBtn.disabled = true;
            stopBtn.disabled = false;
            cameraStatus.textContent = "Live detection active...";
            loopTimer = setInterval(processNextFrame, 250);
        } catch (err) {
            showError(err.message || "Webcam permission denied or camera unavailable.");
            cameraStatus.textContent = "Camera error.";
        }
    });

    function stopDetection() {
        isRunning = false;
        if (loopTimer) {
            clearInterval(loopTimer);
            loopTimer = null;
        }
        webcam.stop();
        startBtn.disabled = false;
        stopBtn.disabled = true;
        cameraStatus.textContent = "Detection stopped.";
        annotatedPreview.classList.add("d-none");
        placeholder.classList.remove("d-none");
    }

    stopBtn.addEventListener("click", stopDetection);
    window.addEventListener("beforeunload", stopDetection);

    // Sentence controls
    addSpaceBtn?.addEventListener("click", () => {
        sentenceText += " ";
        updateSentenceUI();
    });

    backspaceBtn?.addEventListener("click", () => {
        sentenceText = sentenceText.slice(0, -1);
        updateSentenceUI();
    });

    document.querySelectorAll(".punct-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            sentenceText += btn.dataset.char || "";
            updateSentenceUI();
        });
    });

    clearSentenceBtn?.addEventListener("click", () => {
        sentenceText = "";
        recognizedSigns = [];
        lastCommittedLabel = null;
        sessionSaveFeedback.textContent = "";
        updateSentenceUI();
    });

    copySentenceBtn?.addEventListener("click", async () => {
        if (!sentenceText) return;
        try {
            await navigator.clipboard.writeText(sentenceText);
            sessionSaveFeedback.innerHTML = '<span class="text-success">Copied sentence to clipboard!</span>';
        } catch {
            sessionSaveFeedback.innerHTML = '<span class="text-warning">Unable to copy automatically.</span>';
        }
    });

    saveSessionBtn?.addEventListener("click", async () => {
        if (!sentenceText.trim() && recognizedSigns.length === 0) {
            sessionSaveFeedback.innerHTML = '<span class="text-warning">No recognized signs to save yet.</span>';
            return;
        }
        try {
            const resp = await fetch("/api/save_session", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "X-CSRFToken": csrfToken,
                },
                body: JSON.stringify({
                    recognized_signs: recognizedSigns,
                    sentence: sentenceText.trim(),
                }),
            });
            const data = await resp.json();
            if (resp.ok && data.success) {
                sessionSaveFeedback.innerHTML = '<span class="text-success">Session saved to Detection History!</span>';
            } else {
                sessionSaveFeedback.innerHTML = `<span class="text-danger">${data.error || "Failed to save."}</span>`;
            }
        } catch {
            sessionSaveFeedback.innerHTML = '<span class="text-danger">Error saving session.</span>';
        }
    });

    updateSentenceUI();
});
