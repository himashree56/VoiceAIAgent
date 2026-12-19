import * as defaultSpeechRecognition from "./SpeechRecognition.js";
import * as defaultSpeechSynthesis from "./SpeechSynthesis.js";
import * as defaultUi from "./ui.js";
import * as defaultLlm from "./llm.js";

export const FALLBACK_ERROR_SPEECH = "Sorry, I couldn't get a response right now. Please try again.";
export const DEFAULT_SILENCE_TIMEOUT_MS = 1400;
export const DEFAULT_RESUME_DELAY_MS = 150;
export const DEFAULT_MAX_HISTORY_TURNS = 8;

/**
 * Creates the voice assistant controller with injectable dependencies for browser and test use.
 */
export function createVoiceAgent({
    speechRecognition = defaultSpeechRecognition,
    speechSynthesis = defaultSpeechSynthesis,
    ui = defaultUi,
    llm = defaultLlm,
    silenceTimeoutMs = DEFAULT_SILENCE_TIMEOUT_MS,
    resumeDelayMs = DEFAULT_RESUME_DELAY_MS,
    maxHistoryTurns = DEFAULT_MAX_HISTORY_TURNS,
} = {}) {
    let recognizer = null;
    let sessionActive = false;
    let isListening = false;
    let isThinking = false;
    let isSpeaking = false;
    let hasRecognitionError = false;
    let turnCommitted = false;
    let finalTranscript = "";
    let currentInterim = "";
    let activeRequestId = 0;
    let silenceTimerId = null;
    let resumeTimerId = null;
    let conversationHistory = [];

    function clearSilenceTimer() {
        if (silenceTimerId !== null) {
            clearTimeout(silenceTimerId);
            silenceTimerId = null;
        }
    }

    function clearResumeTimer() {
        if (resumeTimerId !== null) {
            clearTimeout(resumeTimerId);
            resumeTimerId = null;
        }
    }

    function scheduleSilenceCommit() {
        clearSilenceTimer();
        if (!isListening || isThinking || isSpeaking || turnCommitted) {
            return;
        }
        if (!finalTranscript.trim() || currentInterim.trim()) {
            return;
        }
        silenceTimerId = setTimeout(() => {
            silenceTimerId = null;
            commitCurrentUtterance({ keepSessionActive: true });
        }, silenceTimeoutMs);
    }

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

        const clearButton = ui.getClearButton?.();
        if (clearButton) {
            clearButton.addEventListener("click", clearConversation);
        }

        ui.renderConversation?.(conversationHistory);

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

        if (isSpeaking) {
            stopConversation("⏹️ Stopped — click the button to start listening.");
            return;
        }

        if (isListening) {
            const pendingText = (finalTranscript + " " + currentInterim).trim();
            if (pendingText) {
                commitCurrentUtterance({ keepSessionActive: false });
            } else {
                stopConversation("✅ Ready — click the button to start listening.");
            }
            return;
        }

        startListening();
    }

    function startListening() {
        if (isThinking || isListening || isSpeaking) {
            return;
        }
        sessionActive = true;
        startListeningForTurn();
    }

    function startListeningForTurn() {
        if (isThinking || isListening || isSpeaking) {
            return;
        }

        clearSilenceTimer();
        clearResumeTimer();
        // Cancel any ongoing speech and invalidate stale pending responses before listening.
        speechSynthesis.cancelSpeech?.();
        activeRequestId += 1;

        finalTranscript = "";
        currentInterim = "";
        hasRecognitionError = false;
        turnCommitted = false;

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
            sessionActive = false;
            ui.setListeningstate(false);
            ui.setStatus(`❌ Failed to access microphone: ${err.message}`);
        }
    }

    function stopListening() {
        clearSilenceTimer();
        if (!isListening) {
            return;
        }
        isListening = false;
        ui.setListeningstate(false);
        ui.setStatus("⏳ Processing...");
        speechRecognition.stopRecognition(recognizer);
    }

    function stopConversation(statusMessage = "✅ Ready — click the button to start listening.") {
        clearSilenceTimer();
        clearResumeTimer();
        activeRequestId += 1;
        sessionActive = false;
        isSpeaking = false;
        isListening = false;
        turnCommitted = true;
        finalTranscript = "";
        currentInterim = "";

        speechSynthesis.cancelSpeech?.();
        speechRecognition.stopRecognition(recognizer);
        ui.setSpeakingState?.(false);
        ui.setListeningstate(false);
        ui.setStatus(statusMessage);
    }

    function clearConversation() {
        clearSilenceTimer();
        clearResumeTimer();
        activeRequestId += 1;
        sessionActive = false;
        isThinking = false;
        isSpeaking = false;
        isListening = false;
        turnCommitted = true;
        finalTranscript = "";
        currentInterim = "";
        conversationHistory = [];

        speechSynthesis.cancelSpeech?.();
        speechRecognition.stopRecognition(recognizer);
        ui.setThinking?.(false);
        ui.setSpeakingState?.(false);
        ui.setListeningstate(false);
        ui.setTranscript("");
        ui.setResponse("", { isError: false });
        ui.renderConversation?.(conversationHistory);
        ui.setStatus("🗑️ Conversation cleared — click the button to start listening.");
    }

    function commitCurrentUtterance({ keepSessionActive = true } = {}) {
        clearSilenceTimer();
        if (!isListening || isThinking || turnCommitted) {
            return;
        }

        turnCommitted = true;
        sessionActive = keepSessionActive;
        isListening = false;
        ui.setListeningstate(false);
        ui.setStatus("⏳ Processing...");
        speechRecognition.stopRecognition(recognizer);
        void handleFinalTranscript();
    }

    function scheduleResumeListening() {
        clearResumeTimer();
        if (!sessionActive) {
            ui.setStatus("✅ Done — click the button to listen again.");
            return;
        }

        if (resumeDelayMs <= 0) {
            startListeningForTurn();
            return;
        }

        ui.setStatus("🎙️ Resuming listening...");
        resumeTimerId = setTimeout(() => {
            resumeTimerId = null;
            if (sessionActive && !isListening && !isThinking && !isSpeaking) {
                startListeningForTurn();
            }
        }, resumeDelayMs);
    }

    function setupRecognizerEvents() {
        recognizer.onspeechstart = () => {
            if (isListening) {
                clearSilenceTimer();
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

            if (interim.trim()) {
                // User is still mid-sentence; wait until interim words finalize.
                clearSilenceTimer();
            } else if (finalTranscript.trim()) {
                scheduleSilenceCommit();
            }
        };

        recognizer.onend = () => {
            if (isListening && !turnCommitted) {
                try {
                    speechRecognition.startRecognition(recognizer);
                } catch {
                    clearSilenceTimer();
                    isListening = false;
                    sessionActive = false;
                    ui.setListeningstate(false);
                    ui.setStatus("❌ Microphone session ended unexpectedly. Please try again.");
                }
            } else if (!hasRecognitionError && !turnCommitted) {
                turnCommitted = true;
                void handleFinalTranscript();
            }
        };

        recognizer.onerror = (event) => {
            clearSilenceTimer();
            clearResumeTimer();
            isListening = false;
            sessionActive = false;
            hasRecognitionError = true;
            ui.setListeningstate(false);

            let errorMessage = `❌ Error: ${event.error}. Please try again.`;
            if (event.error === "not-allowed" || event.error === "service-not-allowed") {
                errorMessage = "❌ Mic blocked! Allow microphone access in your browser settings or URL bar.";
            } else if (event.error === "no-speech") {
                errorMessage = "⚠️ No speech heard. Click Start Listening to try again.";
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
        finalTranscript = "";
        currentInterim = "";

        if (!text) {
            if (sessionActive) {
                scheduleResumeListening();
            } else {
                ui.setStatus("⚠️ No speech detected. Try again.");
            }
            return;
        }

        ui.setTranscript(text);

        const requestId = ++activeRequestId;
        isThinking = true;
        ui.setThinking?.(true);
        ui.setStatus("🤔 Thinking...");

        const maxMessages = maxHistoryTurns * 2;
        const historyToSend = llm.trimHistory
            ? llm.trimHistory(conversationHistory, maxMessages)
            : conversationHistory.slice(-maxMessages);

        try {
            const reply = await llm.requestAssistantResponse(text, { history: historyToSend });
            if (requestId !== activeRequestId) {
                return;
            }

            isThinking = false;
            ui.setThinking?.(false);

            conversationHistory.push(
                { role: "user", content: text },
                { role: "assistant", content: reply }
            );
            ui.renderConversation?.(conversationHistory);
            ui.setResponse(reply, { isError: false });

            if (speechSynthesis.isSpeechSynthesisSupported()) {
                isSpeaking = true;
                ui.setSpeakingState?.(true);
                ui.setStatus("🗣️ Speaking response...");

                const finishSpeaking = () => {
                    if (requestId !== activeRequestId) {
                        return;
                    }
                    isSpeaking = false;
                    ui.setSpeakingState?.(false);
                    scheduleResumeListening();
                };

                const spoken = speechSynthesis.speak(reply, {
                    onEnd: finishSpeaking,
                    onError: finishSpeaking,
                });
                if (!spoken) {
                    isSpeaking = false;
                    ui.setSpeakingState?.(false);
                    scheduleResumeListening();
                }
            } else {
                scheduleResumeListening();
            }
        } catch (err) {
            if (requestId !== activeRequestId) {
                return;
            }

            sessionActive = false;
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
        stopConversation,
        clearConversation,
        handleFinalTranscript,
        getState: () => ({
            sessionActive,
            isListening,
            isThinking,
            isSpeaking,
            activeRequestId,
            historyLength: conversationHistory.length,
        }),
    };
}

if (typeof document !== "undefined") {
    const agent = createVoiceAgent();
    agent.initialize();
}
