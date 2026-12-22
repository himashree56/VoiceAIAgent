/*
 * Isolated Web Audio API waveform visualizer with graceful animation fallback.
 */

export function createWaveformController({
    canvas = typeof document !== "undefined" ? document.getElementById("waveformCanvas") : null,
    win = typeof window !== "undefined" ? window : null,
    nav = typeof navigator !== "undefined" ? navigator : null,
} = {}) {
    let mode = "idle"; // "idle" | "listening" | "speaking" | "thinking"
    let rafId = null;
    let audioCtx = null;
    let analyser = null;
    let mediaStream = null;
    let dataArray = null;
    let phase = 0;

    function getCanvasContext() {
        if (!canvas || typeof canvas.getContext !== "function") {
            return null;
        }
        return canvas.getContext("2d");
    }

    async function startMicrophoneStream() {
        if (!nav?.mediaDevices?.getUserMedia || !win) {
            return false;
        }
        const AudioCtx = win.AudioContext || win.webkitAudioContext;
        if (!AudioCtx) {
            return false;
        }
        try {
            mediaStream = await nav.mediaDevices.getUserMedia({
                audio: { echoCancellation: true, noiseSuppression: true },
            });
            audioCtx = new AudioCtx();
            const source = audioCtx.createMediaStreamSource(mediaStream);
            analyser = audioCtx.createAnalyser();
            analyser.fftSize = 64;
            source.connect(analyser);
            dataArray = new Uint8Array(analyser.frequencyBinCount);
            return true;
        } catch {
            stopMicrophoneStream();
            return false;
        }
    }

    function stopMicrophoneStream() {
        if (mediaStream) {
            for (const track of mediaStream.getTracks()) {
                track.stop();
            }
            mediaStream = null;
        }
        if (audioCtx && typeof audioCtx.close === "function") {
            void audioCtx.close().catch(() => {});
        }
        audioCtx = null;
        analyser = null;
        dataArray = null;
    }

    function drawFrame() {
        const ctx = getCanvasContext();
        if (!ctx || !canvas) {
            return;
        }

        const width = canvas.width;
        const height = canvas.height;
        ctx.clearRect(0, 0, width, height);

        const barCount = 28;
        const barWidth = Math.max(3, Math.floor((width - (barCount - 1) * 4) / barCount));
        const gap = 4;
        const startX = Math.max(0, Math.floor((width - (barCount * barWidth + (barCount - 1) * gap)) / 2));

        let color = "rgba(148, 163, 184, 0.35)";
        if (mode === "listening") {
            color = "#ef4444";
        } else if (mode === "speaking") {
            color = "#f59e0b";
        } else if (mode === "thinking") {
            color = "#6366f1";
        }
        ctx.fillStyle = color;

        let liveBins = null;
        if (mode === "listening" && analyser && dataArray) {
            analyser.getByteTimeDomainData(dataArray);
            liveBins = dataArray;
        }

        phase += mode === "idle" ? 0.03 : 0.14;

        for (let i = 0; i < barCount; i++) {
            let amplitude = 0.12;
            if (liveBins) {
                const sampleIdx = Math.min(liveBins.length - 1, Math.floor((i / barCount) * liveBins.length));
                const deviation = Math.abs(liveBins[sampleIdx] - 128) / 128;
                amplitude = Math.max(0.16, Math.min(1.0, deviation * 2.4));
            } else if (mode === "listening" || mode === "speaking") {
                amplitude = 0.25 + 0.55 * Math.abs(Math.sin(phase + i * 0.45));
            } else if (mode === "thinking") {
                amplitude = 0.18 + 0.28 * Math.abs(Math.sin(phase * 0.7 + i * 0.3));
            } else {
                amplitude = 0.1 + 0.05 * Math.sin(phase + i * 0.3);
            }

            const barHeight = Math.max(4, Math.floor(amplitude * (height - 8)));
            const x = startX + i * (barWidth + gap);
            const y = Math.floor((height - barHeight) / 2);
            ctx.fillRect(x, y, barWidth, barHeight);
        }

        if (win?.requestAnimationFrame && mode !== "idle") {
            rafId = win.requestAnimationFrame(drawFrame);
        } else {
            rafId = null;
        }
    }

    function setMode(nextMode) {
        mode = nextMode || "idle";
        if (rafId && win?.cancelAnimationFrame) {
            win.cancelAnimationFrame(rafId);
            rafId = null;
        }

        if (mode === "listening") {
            void startMicrophoneStream();
        } else {
            stopMicrophoneStream();
        }

        drawFrame();
    }

    function destroy() {
        if (rafId && win?.cancelAnimationFrame) {
            win.cancelAnimationFrame(rafId);
            rafId = null;
        }
        stopMicrophoneStream();
    }

    drawFrame();

    return {
        setMode,
        destroy,
        getMode: () => mode,
    };
}
