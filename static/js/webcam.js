// Webcam MediaDevices manager for capturing frames
class WebcamManager {
    constructor(videoEl, canvasEl) {
        this.video = videoEl;
        this.canvas = canvasEl;
        this.ctx = canvasEl.getContext("2d");
        this.stream = null;
    }

    async start() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            throw new Error("Your browser does not support webcam access (MediaDevices API).");
        }
        this.stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
            audio: false,
        });
        this.video.srcObject = this.stream;
        await this.video.play();
    }

    captureFrameDataUrl() {
        if (!this.stream || this.video.readyState < 2) {
            return null;
        }
        const width = this.video.videoWidth || 640;
        const height = this.video.videoHeight || 480;
        this.canvas.width = width;
        this.canvas.height = height;

        // Mirror horizontally for natural webcam experience
        this.ctx.save();
        this.ctx.scale(-1, 1);
        this.ctx.drawImage(this.video, -width, 0, width, height);
        this.ctx.restore();

        return this.canvas.toDataURL("image/jpeg", 0.78);
    }

    stop() {
        if (this.stream) {
            this.stream.getTracks().forEach((track) => track.stop());
            this.stream = null;
        }
        this.video.srcObject = null;
    }
}
