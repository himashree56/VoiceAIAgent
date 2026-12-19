import * as defaultSpeechRecognition from "./SpeechRecognition.js";
import * as defaultSpeechSynthesis from "./SpeechSynthesis.js";
import * as defaultUi from "./ui.js";
import * as defaultLlm from "./llm.js";

export const FALLBACK_ERROR_SPEECH = "Sorry, I couldn't get a response right now. Please try again.";

/**
 * Creates the voice assistant controller with injectable dependencies for browser and test use.
 */
export function createVoiceAgent({
    speechRecognition = defaultSpeechRecognition,
    speechSynthesis = defaultSpeechSynthesis,
    ui = defaultUi,
    llm = defaultLlm,
} = {}) {
    let recognizer = null;
    let isListening = false;
    let isThinking = false;
    let hasRecognitionError = false;
    let finalTranscript = "";
    let currentInterim = "";
    let activeRequestId = 0;

    function initialize() {
        if (!speechRecognition.isSpeechRecognitionSupported()) {
            ui.setStatus("❌ Voice recognition is not supported in this browser. Please use Google Chrome or Microsoft Edge.");
            ui.setListenDisabled?.(true);
            return false;
        }

        recognizer = speechRecognition.createRecognizer();
        setupRecognizerEvents();

        const listenButton = ui.getListenButton();
        if (listenButton) {
            listenButton.addEventListener("click", handleListenButton);
        }

        if (!speechSynthesis.isSpeechSynthesisSupported()) {
            ui.setStatus("⚠️ Speech Synthesis is unavailable in this browser — responses will be shown as text.");
        } else {
            ui.setStatus("✅ Ready — click the button to start listening.");
        }

        return true;
    }

    function handleListenButton() {
        if (isThinking) {
            return;
        }
        if (isListening) {
            stopListening();
        } else {
            startListening();
        }
    }

    function startListening() {
        if (isThinking || isListening) {
            return;
        }

        // Cancel any ongoing speech and invalidate pending responses before a new turn.
        speechSynthesis.cancelSpeech?.();
        activeRequestId += 1;

        finalTranscript = "";
        currentInterim = "";
        hasRecognitionError = false;

        ui.setTranscript("");
        ui.setResponse("", { isError: false });
        ui.setThinking?.(false);
        ui.setListeningstate(true);
        ui.setStatus("🎙️ Listening... Speak now.");

        try {
            speechRecognition.startRecognition(recognizer);
            isListening = true;
        } catch (err) {
            isListening = false;
            ui.setListeningstate(false);
            ui.setStatus(`❌ Failed to access microphone: ${err.message}`);
        }
    }

    function stopListening() {
        if (!isListening) {
            return;
        }
        isListening = false;
        ui.setListeningstate(false);
        ui.setStatus("⏳ Processing...");
        speechRecognition.stopRecognition(recognizer);
    }

    function setupRecognizerEvents() {
        recognizer.onspeechstart = () => {
            if (isListening) {
                ui.setStatus("🎙️ Voice detected, listening...");
            }
        };

        recognizer.onresult = (event) => {
            let interim = "";

            for (let i = event.resultIndex; i < event.results.length; i++) {
                const transcript = event.results[i][0].transcript;

                if (event.results[i].isFinal) {
                    finalTranscript += transcript + " ";
                } else {
                    interim += transcript;
                }
            }

            currentInterim = interim;
            const fullText = (finalTranscript + interim).trim();
            ui.setTranscript(fullText || "Listening...");
        };

        recognizer.onend = () => {
            if (isListening) {
                try {
                    speechRecognition.startRecognition(recognizer);
                } catch {
                    isListening = false;
                    ui.setListeningstate(false);
                    ui.setStatus("❌ Microphone session ended unexpectedly. Please try again.");
                }
            } else if (!hasRecognitionError) {
                void handleFinalTranscript();
            }
        };

        recognizer.onerror = (event) => {
            isListening = false;
            hasRecognitionError = true;
            ui.setListeningstate(false);

            let errorMessage = `❌ Error: ${event.error}. Please try again.`;
            if (event.error === "not-allowed" || event.error === "service-not-allowed") {
                errorMessage = "❌ Mic blocked! Allow microphone access in your browser settings or URL bar.";
            } else if (event.error === "no-speech") {
                errorMessage = "⚠️ No speech heard. Speak closer to the microphone and try again.";
            } else if (event.error === "audio-capture") {
                errorMessage = "❌ No microphone detected. Please plug in or enable your microphone in Windows.";
            } else if (event.error === "network") {
                errorMessage = "❌ Network error. Speech recognition requires internet connection to reach speech servers.";
            }

            ui.setStatus(errorMessage);
        };
    }

    async function handleFinalTranscript() {
        const text = (finalTranscript + " " + currentInterim).trim();

        if (!text) {
            ui.setStatus("⚠️ No speech detected. Try again.");
            return;
        }

        ui.setTranscript(text);

        const requestId = ++activeRequestId;
        isThinking = true;
        ui.setThinking?.(true);
        ui.setStatus("🤔 Thinking...");

        try {
            const reply = await llm.requestAssistantResponse(text);
            if (requestId !== activeRequestId) {
                return;
            }

            isThinking = false;
            ui.setThinking?.(false);
            ui.setResponse(reply, { isError: false });

            if (speechSynthesis.isSpeechSynthesisSupported()) {
                ui.setStatus("🗣️ Speaking response...");
                const spoken = speechSynthesis.speak(reply, {
                    onEnd: () => {
                        if (requestId === activeRequestId && !isListening && !isThinking) {
                            ui.setStatus("✅ Done — click the button to listen again.");
                        }
                    },
                    onError: () => {
                        if (requestId === activeRequestId && !isListening && !isThinking) {
                            ui.setStatus("✅ Response ready — click the button to listen again.");
                        }
                    },
                });
                if (!spoken) {
                    ui.setStatus("✅ Response ready — click the button to listen again.");
                }
            } else {
                ui.setStatus("✅ Response ready — click the button to listen again.");
            }
        } catch (err) {
            if (requestId !== activeRequestId) {
                return;
            }

            const errorMessage =
                err instanceof Error && err.message
                    ? err.message
                    : "Could not get a response right now. Please try again.";

            ui.setStatus(`❌ ${errorMessage}`);
            ui.setResponse(errorMessage, { isError: true });

            if (speechSynthesis.isSpeechSynthesisSupported()) {
                speechSynthesis.speak(FALLBACK_ERROR_SPEECH);
            }
        } finally {
            if (requestId === activeRequestId) {
                isThinking = false;
                ui.setThinking?.(false);
            }
        }
    }

    return {
        initialize,
        handleListenButton,
        startListening,
        stopListening,
        handleFinalTranscript,
        getState: () => ({ isListening, isThinking, activeRequestId }),
    };
}

if (typeof document !== "undefined") {
    const agent = createVoiceAgent();
    agent.initialize();
}
