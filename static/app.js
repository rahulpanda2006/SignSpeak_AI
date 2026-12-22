const video = document.getElementById("video");
const placeholder = document.getElementById("placeholder");
const prediction = document.getElementById("prediction");
const similarity = document.getElementById("similarity");
const message = document.getElementById("message");

let stream = null;
let timer = null;
let busy = false;

async function detectSign() {
    if (!stream || busy || video.readyState < 2) return;

    busy = true;

    try {
        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const ctx = canvas.getContext("2d");
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        const image = canvas.toDataURL("image/jpeg", 0.8);

        const response = await fetch("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ image })
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction failed");
        }

        if (!result.hand_detected) {
            prediction.textContent = "No Hand Detected";
            similarity.textContent = "Confidence: 0%";
        } else {
            prediction.textContent =
                result.prediction === "Unknown"
                    ? "Unknown Sign"
                    : result.prediction + " SIGN DETECTED";

            similarity.textContent =
                "Confidence: " + result.confidence + "%";
        }

    } catch (error) {
        message.textContent = "Detection error: " + error.message;
    } finally {
        busy = false;
    }
}

document.getElementById("startBtn").onclick = async () => {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user" },
            audio: false
        });

        video.srcObject = stream;
        await video.play();

        video.hidden = false;
        placeholder.hidden = true;

        message.textContent = "Camera active. Show your ISL sign.";
        prediction.textContent = "Detecting...";

        if (timer) clearInterval(timer);
        timer = setInterval(detectSign, 300);

    } catch (error) {
        message.textContent = "Camera error: " + error.message;
    }
};

document.getElementById("stopBtn").onclick = () => {
    if (timer) clearInterval(timer);
    timer = null;

    if (stream) {
        stream.getTracks().forEach(track => track.stop());
    }

    stream = null;
    video.srcObject = null;
    video.hidden = true;
    placeholder.hidden = false;

    prediction.textContent = "Camera stopped";
    similarity.textContent = "Confidence: 0%";
    message.textContent = "Click Start Camera to begin.";
};
