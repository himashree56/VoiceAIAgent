import * as defaultSpeechRecognition from "./SpeechRecognition.js";
import * as defaultSpeechSynthesis from "./SpeechSynthesis.js";
import * as defaultUi from "./ui.js";
import * as defaultLlm from "./llm.js";
import { createWaveformController } from "./vad.js";

export const FALLBACK_ERROR_SPEECH = "Sorry, I couldn't get a response right now. Please try again.";
export const FALLBACK_ERROR_SPEECH_BY_LANG = {
    en: FALLBACK_ERROR_SPEECH,
    hi: "माफ़ कीजिए, अभी मुझे जवाब नहीं मिल पा रहा है। कृपया फिर से प्रयास करें।",
    te: "క్షమించండి, ప్రస్తుతం నేను సమాధానం పొందలేకపోయాను. దయచేసి మళ్ళీ ప్రయత్నించండి.",
};
export const LANGUAGE_LOCALES = {
    auto: "en-IN",
    en: "en-IN",
    hi: "hi-IN",
    te: "te-IN",
};
export const DEFAULT_SILENCE_TIMEOUT_MS = 1400;
export const DEFAULT_RESUME_DELAY_MS = 150;
export const DEFAULT_MAX_HISTORY_TURNS = 8;

/**
 * Creates the VoxAssist voice assistant controller with injectable dependencies.
 */
export function createVoiceAgent({
    speechRecognition = defaultSpeechRecognition,
    speechSynthesis = defaultSpeechSynthesis,
    ui = defaultUi,
    llm = defaultLlm,
    waveform = null,
    silenceTimeoutMs = DEFAULT_SILENCE_TIMEOUT_MS,
    resumeDelayMs = DEFAULT_RESUME_DELAY_MS,
    maxHistoryTurns = DEFAULT_MAX_HISTORY_TURNS,
} = {}) {
    const useFastApiMode = typeof llm.requestAssistantTurn === "function";
    const resolvedWaveform =
        waveform || (typeof document !== "undefined" ? createWaveformController() : null);

    let recognizer = null;
    let recognizerLocale = null;
    let mediaRecorder = null;
    let mediaStream = null;
    let recordedChunks = [];
    let whisperRecordingCancelled = false;
    let sessionActive = false;
    let isListening = false;
    let isThinking = false;
    let isSpeaking = false;
    let isEscalated = false;
    let hasRecognitionError = false;
    let turnCommitted = false;
    let finalTranscript = "";
    let currentInterim = "";
    let activeRequestId = 0;
    let activeAbortController = null;
    let silenceTimerId = null;
    let resumeTimerId = null;
    let sessionId = null;
    let verifiedCustomerId = null;
    let activeOrderId = null;
    let languagePreference = "auto";
    let activeLanguage = "en";
    let speechLocale = "en-IN";
    let demoCustomers = [];
    let customerContext = {};
    let conversationHistory = [];

    function setVisualPipelineState(state, waveformMode) {
        ui.setPipelineState?.(state);
        if (waveformMode) {
            resolvedWaveform?.setMode?.(waveformMode);
        }
    }

    function applyTurnMetadataToContext(turn) {
        const nextOrder = customerContext.order ? { ...customerContext.order } : {};
        let nextReturn = customerContext.returnInfo ? { ...customerContext.returnInfo } : null;
        let nextTicket = customerContext.ticket ? { ...customerContext.ticket } : null;

        if (turn.verified_customer_id && !customerContext.customer) {
            const matched = demoCustomers.find((c) => c.customer_id === turn.verified_customer_id);
            customerContext.customer = matched || { customer_id: turn.verified_customer_id };
        }

        for (const tr of turn.tool_results || []) {
            if (!tr || !tr.data) continue;
            const d = tr.data;
            if (tr.tool_name === "get_order_status" && tr.success) {
                Object.assign(nextOrder, d);
            } else if (tr.tool_name === "get_order_details" && tr.success) {
                Object.assign(nextOrder, d);
            } else if (tr.tool_name === "check_return_eligibility" && tr.success) {
                nextReturn = {
                    eligible: d.eligible,
                    reason: d.reason,
                    return_id: d.active_return_id || nextReturn?.return_id,
                    refund_amount_cents: d.refund_amount_cents,
                };
            } else if (tr.tool_name === "initiate_return" && tr.success) {
                nextReturn = {
                    return_id: d.return_id,
                    status: d.status,
                    refund_amount_cents: d.refund_amount_cents,
                };
                if (nextOrder.order_id === d.order_id) {
                    nextOrder.order_status = "return_requested";
                }
            } else if (tr.tool_name === "cancel_order" && tr.success) {
                Object.assign(nextOrder, {
                    order_id: d.order_id,
                    order_status: d.order_status,
                    payment_status: d.payment_status,
                });
                nextReturn = {
                    status: "cancelled",
                    refund_amount_cents: d.refund_amount_cents,
                };
            } else if ((tr.tool_name === "create_support_ticket" || tr.tool_name === "escalate_to_human") && tr.success) {
                nextTicket = {
                    ticket_id: d.ticket_id,
                    status: d.status || d.escalation_status,
                    is_local_simulation: d.is_local_simulation,
                };
            }
        }

        if (Object.keys(nextOrder).length > 0) {
            customerContext.order = nextOrder;
        }
        if (nextReturn) {
            customerContext.returnInfo = nextReturn;
        }
        if (nextTicket) {
            customerContext.ticket = nextTicket;
        } else if (turn.ticket_id) {
            customerContext.ticket = { ticket_id: turn.ticket_id, status: "escalated_local_queue", is_local_simulation: true };
        }

        ui.renderCustomerContext?.(customerContext);
    }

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

    function abortPendingRequest() {
        if (activeAbortController) {
            activeAbortController.abort();
            activeAbortController = null;
        }
    }

    function scheduleSilenceCommit({ interimOnly = false } = {}) {
        clearSilenceTimer();
        if (!isListening || isThinking || isSpeaking || turnCommitted) {
            return;
        }
        if (interimOnly) {
            if (!currentInterim.trim()) {
                return;
            }
            const interimDelay = Math.max(silenceTimeoutMs * 4, 2400);
            silenceTimerId = setTimeout(() => {
                silenceTimerId = null;
                commitCurrentUtterance({ keepSessionActive: true });
            }, interimDelay);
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

    async function ensureSession() {
        if (!useFastApiMode || sessionId) {
            return sessionId;
        }
        if (typeof llm.createSession === "function") {
            const created = await llm.createSession();
            sessionId = created.session_id;
            ui.setSessionBadge?.(sessionId);
        }
        return sessionId;
    }

    async function bootstrapBackendSession() {
        if (!useFastApiMode) {
            ui.setConnectionStatus?.("Legacy Mode", "");
            return;
        }
        try {
            if (typeof llm.fetchHealth === "function") {
                const health = await llm.fetchHealth();
                if (health.database_reachable) {
                    ui.setConnectionStatus?.("Connected · DB Ready", "ok");
                } else {
                    ui.setConnectionStatus?.("API Connected · DB Offline", "degraded");
                }
            }
            await ensureSession();
            if (typeof llm.fetchDemoCustomers === "function") {
                const payload = await llm.fetchDemoCustomers();
                if (Array.isArray(payload?.customers)) {
                    demoCustomers = payload.customers;
                    ui.populateCustomers?.(payload.customers);
                }
            }
        } catch {
            ui.setConnectionStatus?.("Backend Offline", "degraded");
        }
    }

    function recreateRecognizerForLocale(targetLocale, { stopPrevious = true } = {}) {
        if (!speechRecognition.isSpeechRecognitionSupported()) {
            return null;
        }
        const nextLocale = targetLocale || "en-IN";
        if (recognizer && recognizerLocale === nextLocale) {
            speechRecognition.setRecognitionLanguage?.(recognizer, nextLocale);
            return recognizer;
        }
        if (recognizer) {
            const oldRecognizer = recognizer;
            oldRecognizer.onspeechstart = null;
            oldRecognizer.onresult = null;
            oldRecognizer.onend = null;
            oldRecognizer.onerror = null;
            if (stopPrevious) {
                speechRecognition.stopRecognition(oldRecognizer);
            }
        }
        recognizer = speechRecognition.createRecognizer(nextLocale);
        recognizerLocale = nextLocale;
        if (recognizer) {
            speechRecognition.setRecognitionLanguage?.(recognizer, nextLocale);
            setupRecognizerEvents();
        }
        return recognizer;
    }

    function initialize() {
        const sttSupported = speechRecognition.isSpeechRecognitionSupported();
        if (sttSupported) {
            recreateRecognizerForLocale(speechLocale, { stopPrevious: false });
        } else {
            ui.setListenDisabled?.(true);
        }

        const listenButton = ui.getListenButton();
        if (listenButton && (sttSupported || canUseWhisperRecorder())) {
            listenButton.addEventListener("click", handleListenButton);
        }

        const clearButton = ui.getClearButton?.();
        if (clearButton) {
            clearButton.addEventListener("click", () => {
                void clearConversation();
            });
        }

        const endButton = ui.getEndButton?.();
        if (endButton) {
            endButton.addEventListener("click", () => {
                stopConversation("⏹️ Conversation paused — click Start Listening to resume.");
            });
        }

        const verifyButton = ui.getVerifyButton?.();
        if (verifyButton) {
            verifyButton.addEventListener("click", () => {
                void handleVerifyCustomer();
            });
        }

        const languageSelect = ui.getLanguageSelect?.();
        if (languageSelect) {
            languageSelect.addEventListener("change", () => {
                void handleLanguageChange(languageSelect.value);
            });
        }

        const textForm = ui.getTextInputForm?.();
        if (textForm) {
            textForm.addEventListener("submit", (event) => {
                event?.preventDefault?.();
                void handleTextSubmit();
            });
        }

        ui.renderConversation?.(conversationHistory);
        ui.renderCustomerContext?.(customerContext);
        ui.setEscalationBanner?.(null);
        ui.setLanguageBadge?.(activeLanguage, languagePreference);
        setVisualPipelineState("IDLE", "idle");

        if (!sttSupported) {
            ui.setStatus("❌ Voice recognition is not supported in this browser. Please use Google Chrome or Microsoft Edge.");
        } else if (!speechSynthesis.isSpeechSynthesisSupported()) {
            ui.setStatus("⚠️ Speech Synthesis is unavailable in this browser — responses will be shown as text.");
        } else {
            ui.setStatus("✅ Ready — click the button to start listening.");
        }

        if (useFastApiMode) {
            void bootstrapBackendSession();
        }

        return sttSupported;
    }

    async function handleLanguageChange(newPref) {
        const normalized = ["auto", "en", "hi", "te"].includes(newPref) ? newPref : "auto";
        languagePreference = normalized;
        if (normalized !== "auto") {
            activeLanguage = normalized;
        }
        speechLocale = LANGUAGE_LOCALES[activeLanguage] || "en-IN";
        ui.setLanguageBadge?.(activeLanguage, languagePreference);
        if (recognizer || speechRecognition.isSpeechRecognitionSupported()) {
            const wasListening = isListening && !isThinking && !isSpeaking;
            if (wasListening) {
                turnCommitted = true;
                isListening = false;
            }
            recreateRecognizerForLocale(speechLocale, { stopPrevious: true });
            if (wasListening) {
                setTimeout(() => {
                    if (sessionActive && !isListening && !isThinking && !isSpeaking && !isEscalated) {
                        startListeningForTurn();
                    }
                }, 80);
            }
        }
        if (useFastApiMode && sessionId && typeof llm.updateSessionLanguage === "function") {
            try {
                await llm.updateSessionLanguage(sessionId, { languagePreference: normalized });
            } catch {
                // Next turn will still send languagePreference
            }
        }
    }

    async function handleVerifyCustomer() {
        if (!useFastApiMode || typeof llm.verifyCustomerSession !== "function") {
            return;
        }
        const customerId = ui.getCustomerSelect?.()?.value?.trim() || "";
        const phoneLast4 = ui.getPhoneLast4Input?.()?.value?.trim() || "";
        if (!customerId || !/^\d{4}$/.test(phoneLast4)) {
            ui.setVerificationState?.(verifiedCustomerId, "Select customer & 4 digits");
            return;
        }

        try {
            const sid = await ensureSession();
            const res = await llm.verifyCustomerSession(sid, { customerId, phoneLast4 });
            verifiedCustomerId = res.verified_customer_id;
            const matched = demoCustomers.find((c) => c.customer_id === verifiedCustomerId);
            customerContext.customer = matched || { customer_id: verifiedCustomerId };
            if (matched?.preferred_language && languagePreference === "auto") {
                activeLanguage = matched.preferred_language;
                speechLocale = LANGUAGE_LOCALES[activeLanguage] || "en-IN";
                ui.setLanguageBadge?.(activeLanguage, languagePreference);
                recreateRecognizerForLocale(speechLocale, { stopPrevious: isListening });
            }
            ui.renderCustomerContext?.(customerContext);
            ui.setVerificationState?.(verifiedCustomerId, `Verified: ${verifiedCustomerId}`);
            ui.setStatus(`✅ Verified as ${verifiedCustomerId}. Ready to help.`);
        } catch (err) {
            ui.setVerificationState?.(verifiedCustomerId, err?.message || "Verification failed");
        }
    }

    async function handleTextSubmit() {
        if (isThinking || isEscalated) {
            return;
        }
        const inputEl = ui.getTextInput?.();
        const text = inputEl?.value?.trim() || "";
        if (!text) {
            return;
        }

        if (isListening || isSpeaking) {
            stopConversation("⏳ Processing...");
        }
        sessionActive = false;
        if (inputEl) {
            inputEl.value = "";
        }
        ui.setTranscript(text);
        await submitTranscript(text);
    }

    function getSelectedSttMode() {
        const mode = ui.getSttModeSelect?.()?.value;
        if (mode === "whisper" || mode === "browser") {
            return mode;
        }
        return "browser";
    }

    function canUseWhisperRecorder() {
        return (
            useFastApiMode &&
            typeof llm.transcribeAudio === "function" &&
            typeof navigator !== "undefined" &&
            Boolean(navigator.mediaDevices?.getUserMedia) &&
            typeof MediaRecorder !== "undefined"
        );
    }

    function isWhisperMode() {
        return getSelectedSttMode() === "whisper" && canUseWhisperRecorder();
    }

    function releaseMediaStream() {
        if (mediaStream) {
            try {
                for (const track of mediaStream.getTracks()) {
                    track.stop();
                }
            } catch {
                // Ignore track stop errors
            }
            mediaStream = null;
        }
    }

    function abortWhisperRecording() {
        whisperRecordingCancelled = true;
        recordedChunks = [];
        if (mediaRecorder) {
            try {
                if (mediaRecorder.state !== "inactive") {
                    mediaRecorder.stop();
                }
            } catch {
                // Ignore stop errors
            }
            mediaRecorder = null;
        }
        releaseMediaStream();
    }

    function pickSupportedAudioMimeType() {
        if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
            return "";
        }
        for (const candidate of ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]) {
            if (MediaRecorder.isTypeSupported(candidate)) {
                return candidate;
            }
        }
        return "";
    }

    async function blobToBase64(blob) {
        const bytes = new Uint8Array(await blob.arrayBuffer());
        let binary = "";
        const chunkSize = 8192;
        for (let i = 0; i < bytes.length; i += chunkSize) {
            binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
        }
        return btoa(binary);
    }

    async function startWhisperRecording() {
        if (isThinking || isListening || isSpeaking || isEscalated) {
            return;
        }
        clearSilenceTimer();
        clearResumeTimer();
        speechSynthesis.cancelSpeech?.();
        activeRequestId += 1;
        whisperRecordingCancelled = false;
        recordedChunks = [];

        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaStream = stream;
            const mimeType = pickSupportedAudioMimeType();
            const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
            mediaRecorder = recorder;

            recorder.ondataavailable = (event) => {
                if (event?.data && event.data.size > 0) {
                    recordedChunks.push(event.data);
                }
            };

            recorder.onstop = () => {
                const chunks = recordedChunks;
                const cancelled = whisperRecordingCancelled;
                const actualType = recorder.mimeType || mimeType || "audio/webm";
                recordedChunks = [];
                mediaRecorder = null;
                releaseMediaStream();

                if (cancelled) {
                    return;
                }
                const audioBlob = new Blob(chunks, { type: actualType });
                if (!audioBlob.size) {
                    ui.setStatus("⚠️ No audio captured. Click Start Listening and try again.");
                    setVisualPipelineState("IDLE", "idle");
                    return;
                }
                void handleWhisperAudioBlob(audioBlob, actualType);
            };

            recorder.start();
            isListening = true;
            sessionActive = true;
            ui.setTranscript("");
            ui.setResponse("", { isError: false });
            ui.setThinking?.(false);
            ui.setListeningstate(true);
            setVisualPipelineState("LISTENING", "listening");
            const langLabel = languagePreference === "auto" ? "Auto: EN/HI/TE" : languagePreference.toUpperCase();
            ui.setStatus(`🎙️ Listening (Whisper · ${langLabel})... Click Stop when done.`);
        } catch (err) {
            releaseMediaStream();
            isListening = false;
            sessionActive = false;
            ui.setListeningstate(false);
            setVisualPipelineState("ERROR", "idle");
            ui.setStatus(`❌ Microphone access failed: ${err?.message || "permission denied"}`);
        }
    }

    function stopWhisperRecording() {
        if (!mediaRecorder) {
            isListening = false;
            releaseMediaStream();
            return;
        }
        isListening = false;
        ui.setListeningstate(false);
        ui.setThinking?.(true);
        setVisualPipelineState("TRANSCRIBING", "thinking");
        ui.setStatus("⏳ Transcribing with Whisper...");
        try {
            if (mediaRecorder.state !== "inactive") {
                mediaRecorder.stop();
            }
        } catch {
            releaseMediaStream();
            ui.setThinking?.(false);
        }
    }

    async function handleWhisperAudioBlob(blob, mimeType) {
        try {
            const audioBase64 = await blobToBase64(blob);
            const cleanType = String(mimeType || "audio/webm").split(";")[0].trim();
            const res = await llm.transcribeAudio({
                audioBase64,
                languagePreference,
                contentType: cleanType,
            });
            const text = typeof res?.text === "string" ? res.text.trim() : "";
            if (!text) {
                ui.setThinking?.(false);
                setVisualPipelineState("IDLE", "idle");
                ui.setStatus("⚠️ Could not hear clear speech. Click Start Listening to try again.");
                return;
            }
            if (res.language && languagePreference === "auto" && ["en", "hi", "te"].includes(res.language)) {
                activeLanguage = res.language;
                speechLocale = LANGUAGE_LOCALES[activeLanguage] || "en-IN";
                ui.setLanguageBadge?.(activeLanguage, languagePreference);
            }
            ui.setTranscript(text);
            await submitTranscript(text);
        } catch (err) {
            ui.setThinking?.(false);
            setVisualPipelineState("ERROR", "idle");
            ui.setStatus(`❌ Transcription failed: ${err?.message || "Whisper STT error"}`);
        }
    }

    function handleListenButton() {
        if (isThinking || isEscalated) {
            return;
        }

        if (isSpeaking) {
            stopConversation("⏹️ Stopped — click the button to start listening.");
            return;
        }

        if (isListening) {
            if (mediaRecorder) {
                stopWhisperRecording();
                return;
            }
            const pendingText = (finalTranscript + " " + currentInterim).trim();
            if (pendingText) {
                commitCurrentUtterance({ keepSessionActive: false });
            } else {
                stopConversation("✅ Ready — click the button to start listening.");
            }
            return;
        }

        if (isWhisperMode()) {
            void startWhisperRecording();
            return;
        }

        startListening();
    }

    function startListening() {
        if (isThinking || isListening || isSpeaking || isEscalated || !recognizer) {
            return;
        }
        sessionActive = true;
        startListeningForTurn();
    }

    function startListeningForTurn() {
        if (isThinking || isListening || isSpeaking || isEscalated || !recognizer) {
            return;
        }

        clearSilenceTimer();
        clearResumeTimer();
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
        setVisualPipelineState("LISTENING", "listening");
        ui.setStatus(`🎙️ Listening (${speechLocale})... Speak now.`);

        try {
            recreateRecognizerForLocale(speechLocale, { stopPrevious: false });
            speechRecognition.setRecognitionLanguage?.(recognizer, speechLocale);
            speechRecognition.startRecognition(recognizer);
            isListening = true;
        } catch (err) {
            isListening = false;
            sessionActive = false;
            ui.setListeningstate(false);
            setVisualPipelineState("ERROR", "idle");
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
        if (recognizer) {
            speechRecognition.stopRecognition(recognizer);
        }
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

        abortWhisperRecording();
        speechSynthesis.cancelSpeech?.();
        if (recognizer) {
            speechRecognition.stopRecognition(recognizer);
        }
        ui.setSpeakingState?.(false);
        ui.setListeningstate(false);
        setVisualPipelineState(isEscalated ? "ESCALATED" : "IDLE", "idle");
        ui.setStatus(statusMessage);
    }

    async function clearConversation() {
        clearSilenceTimer();
        clearResumeTimer();
        abortPendingRequest();
        abortWhisperRecording();
        activeRequestId += 1;

        const oldSessionId = sessionId;
        sessionId = null;
        verifiedCustomerId = null;
        activeOrderId = null;
        languagePreference = "auto";
        activeLanguage = "en";
        speechLocale = "en-IN";
        customerContext = {};
        sessionActive = false;
        isThinking = false;
        isSpeaking = false;
        isListening = false;
        isEscalated = false;
        turnCommitted = true;
        finalTranscript = "";
        currentInterim = "";
        conversationHistory = [];

        speechSynthesis.cancelSpeech?.();
        if (recognizer) {
            speechRecognition.stopRecognition(recognizer);
        }
        ui.setThinking?.(false);
        ui.setSpeakingState?.(false);
        ui.setListeningstate(false);
        if (speechRecognition.isSpeechRecognitionSupported()) {
            ui.setListenDisabled?.(false);
        }
        ui.setSendDisabled?.(false);
        ui.setEscalationBanner?.(null);
        ui.setVerificationState?.(null, "Unverified");
        ui.setSessionBadge?.(null);
        ui.setLanguageBadge?.("en", "auto");
        const langSelectEl = ui.getLanguageSelect?.();
        if (langSelectEl) {
            langSelectEl.value = "auto";
        }
        recreateRecognizerForLocale("en-IN", { stopPrevious: true });
        ui.setTranscript("");
        ui.setResponse("", { isError: false });
        ui.renderConversation?.(conversationHistory);
        ui.renderCustomerContext?.(customerContext);
        setVisualPipelineState("IDLE", "idle");
        ui.setStatus("🗑️ Conversation cleared — click the button to start listening.");

        if (useFastApiMode) {
            try {
                if (oldSessionId && typeof llm.deleteSession === "function") {
                    await llm.deleteSession(oldSessionId);
                }
                await ensureSession();
            } catch {
                // Non-fatal; next turn will create a fresh session if needed
            }
        }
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
        if (recognizer) {
            speechRecognition.stopRecognition(recognizer);
        }
        void handleFinalTranscript();
    }

    function scheduleResumeListening(idleStatus = "✅ Done — click the button to listen again.") {
        clearResumeTimer();
        if (!sessionActive || isEscalated || isWhisperMode()) {
            if (!isEscalated) {
                setVisualPipelineState("IDLE", "idle");
                ui.setStatus(idleStatus);
            }
            return;
        }

        if (resumeDelayMs <= 0) {
            startListeningForTurn();
            return;
        }

        ui.setStatus("🎙️ Resuming listening...");
        resumeTimerId = setTimeout(() => {
            resumeTimerId = null;
            if (sessionActive && !isListening && !isThinking && !isSpeaking && !isEscalated) {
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
            if (isListening && fullText) {
                setVisualPipelineState("TRANSCRIBING", "listening");
            }

            if (interim.trim()) {
                scheduleSilenceCommit({ interimOnly: true });
            } else if (finalTranscript.trim()) {
                scheduleSilenceCommit();
            }
        };

        recognizer.onend = () => {
            if (isListening && !turnCommitted) {
                const pending = (finalTranscript + " " + currentInterim).trim();
                if (pending) {
                    commitCurrentUtterance({ keepSessionActive: true });
                    return;
                }
                try {
                    speechRecognition.setRecognitionLanguage?.(recognizer, speechLocale);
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
            setVisualPipelineState("ERROR", "idle");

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
            if (sessionActive && !isEscalated) {
                scheduleResumeListening();
            } else {
                ui.setStatus("⚠️ No speech detected. Try again.");
            }
            return;
        }

        await submitTranscript(text);
    }

    async function submitTranscript(text) {
        ui.setTranscript(text);

        const requestId = ++activeRequestId;
        isThinking = true;
        ui.setThinking?.(true);
        setVisualPipelineState("THINKING", "thinking");
        ui.setStatus("🤔 Thinking...");

        abortPendingRequest();
        const abortController = new AbortController();
        activeAbortController = abortController;

        try {
            let reply;
            let toolsUsed = [];
            let sources = [];
            let escalated = false;
            let ticketId = null;
            let speechQueue = null;
            let speechQueueCompleted = false;

            const finishSpeaking = () => {
                if (requestId !== activeRequestId) {
                    return;
                }
                isSpeaking = false;
                if (!escalated) {
                    ui.setSpeakingState?.(false);
                    scheduleResumeListening();
                } else {
                    setVisualPipelineState("ESCALATED", "idle");
                    ui.setStatus(`🧑‍💼 Escalated (Ticket: ${ticketId || "pending"}). Click Clear for a new session.`);
                }
            };

            if (useFastApiMode) {
                const sid = await ensureSession();
                const canStreamTurn = typeof llm.requestAssistantTurnStream === "function";
                const canQueueSpeech =
                    canStreamTurn &&
                    speechSynthesis.isSpeechSynthesisSupported() &&
                    typeof speechSynthesis.createStreamingSpeechQueue === "function";

                if (canQueueSpeech) {
                    const hasVoice =
                        typeof speechSynthesis.hasVoiceForLanguage === "function"
                            ? speechSynthesis.hasVoiceForLanguage(speechLocale)
                            : true;
                    if (hasVoice) {
                        speechQueue = speechSynthesis.createStreamingSpeechQueue({
                            lang: speechLocale,
                            onStart: () => {
                                if (requestId !== activeRequestId) return;
                                isThinking = false;
                                ui.setThinking?.(false);
                                isSpeaking = true;
                                ui.setSpeakingState?.(true);
                                setVisualPipelineState("SPEAKING", "speaking");
                                ui.setStatus("🗣️ Speaking response...");
                            },
                            onDone: () => {
                                speechQueueCompleted = true;
                                finishSpeaking();
                            },
                            onError: () => {},
                        });
                    }
                }

                let streamedReply = "";
                const turn = canStreamTurn
                    ? await llm.requestAssistantTurnStream({
                          sessionId: sid,
                          transcript: text,
                          languagePreference,
                          signal: abortController.signal,
                          onState: (state) => {
                              if (requestId !== activeRequestId) return;
                              if (state === "TOOL_EXECUTION" || state === "RETRIEVING") {
                                  setVisualPipelineState(state, "thinking");
                              }
                          },
                          onToken: (delta) => {
                              if (requestId !== activeRequestId) return;
                              streamedReply += delta;
                              ui.setResponse(streamedReply, { isError: false });
                          },
                          onSpeechChunk: (sentence) => {
                              if (requestId !== activeRequestId) return;
                              speechQueue?.enqueue(sentence);
                          },
                      })
                    : await llm.requestAssistantTurn({
                          sessionId: sid,
                          transcript: text,
                          languagePreference,
                          signal: abortController.signal,
                      });
                if (requestId !== activeRequestId) {
                    speechQueue?.cancel();
                    return;
                }
                sessionId = turn.session_id || sid;
                const prevVerifiedId = verifiedCustomerId;
                verifiedCustomerId = turn.verified_customer_id ?? verifiedCustomerId;
                if (verifiedCustomerId && verifiedCustomerId !== prevVerifiedId) {
                    ui.setVerificationState?.(verifiedCustomerId, `Verified: ${verifiedCustomerId}`);
                }
                activeOrderId = turn.active_order_id ?? activeOrderId;
                activeLanguage = turn.language || activeLanguage;
                speechLocale = turn.speech_locale || LANGUAGE_LOCALES[activeLanguage] || "en-IN";
                recreateRecognizerForLocale(speechLocale, { stopPrevious: false });
                speechQueue?.setLanguage?.(speechLocale);
                reply = turn.reply;
                toolsUsed = Array.isArray(turn.tools_used) ? turn.tools_used : [];
                sources = Array.isArray(turn.sources) ? turn.sources : [];
                escalated = Boolean(turn.escalated);
                ticketId = turn.ticket_id || null;
                ui.setSessionBadge?.(sessionId);
                ui.setLanguageBadge?.(activeLanguage, languagePreference);
                applyTurnMetadataToContext(turn);
            } else {
                const maxMessages = maxHistoryTurns * 2;
                const historyToSend = llm.trimHistory
                    ? llm.trimHistory(conversationHistory, maxMessages)
                    : conversationHistory.slice(-maxMessages);

                reply = await llm.requestAssistantResponse(text, {
                    history: historyToSend,
                    signal: abortController.signal,
                });
                if (requestId !== activeRequestId) {
                    return;
                }
            }

            isThinking = false;
            ui.setThinking?.(false);

            const assistantEntry = { role: "assistant", content: reply };
            if (toolsUsed.length > 0) {
                assistantEntry.toolsUsed = toolsUsed;
            }
            if (sources.length > 0) {
                assistantEntry.sources = sources;
            }
            conversationHistory.push(
                { role: "user", content: text },
                assistantEntry
            );
            ui.renderConversation?.(conversationHistory);
            ui.setResponse(reply, { isError: false });

            if (escalated) {
                isEscalated = true;
                sessionActive = false;
                setVisualPipelineState("ESCALATED", "idle");
                ui.setEscalationBanner?.(ticketId || "PENDING");
                ui.setListenDisabled?.(true);
                ui.setSendDisabled?.(true);
            }

            if (speechQueue && speechQueue.hasStarted) {
                speechQueue.finishStream();
                if (speechQueueCompleted) {
                    finishSpeaking();
                }
            } else if (speechSynthesis.isSpeechSynthesisSupported()) {
                speechQueue?.cancel();
                const hasVoice =
                    typeof speechSynthesis.hasVoiceForLanguage === "function"
                        ? speechSynthesis.hasVoiceForLanguage(speechLocale)
                        : true;

                if (!hasVoice) {
                    const missingVoiceMsg = `⚠️ No ${activeLanguage.toUpperCase()} voice installed on this device — showing reply as text.`;
                    ui.setStatus(missingVoiceMsg);
                    if (!escalated) {
                        scheduleResumeListening(missingVoiceMsg);
                    }
                } else {
                    isSpeaking = true;
                    if (!escalated) {
                        ui.setSpeakingState?.(true);
                        setVisualPipelineState("SPEAKING", "speaking");
                    }
                    ui.setStatus(escalated ? "🧑‍💼 Escalated to human support..." : "🗣️ Speaking response...");

                    const spoken = speechSynthesis.speak(reply, {
                        lang: speechLocale,
                        onEnd: finishSpeaking,
                        onError: finishSpeaking,
                    });
                    if (!spoken) {
                        finishSpeaking();
                    }
                }
            } else if (!escalated) {
                scheduleResumeListening();
            } else {
                setVisualPipelineState("ESCALATED", "idle");
                ui.setStatus(`🧑‍💼 Escalated (Ticket: ${ticketId || "pending"}). Click Clear for a new session.`);
            }
        } catch (err) {
            if (requestId !== activeRequestId || err?.code === "ABORTED") {
                return;
            }

            sessionActive = false;
            setVisualPipelineState("ERROR", "idle");
            const errorMessage =
                err instanceof Error && err.message
                    ? err.message
                    : "Could not get a response right now. Please try again.";

            ui.setStatus(`❌ ${errorMessage}`);
            ui.setResponse(errorMessage, { isError: true });

            if (speechSynthesis.isSpeechSynthesisSupported()) {
                const fallbackSpeech =
                    FALLBACK_ERROR_SPEECH_BY_LANG[activeLanguage] || FALLBACK_ERROR_SPEECH;
                speechSynthesis.speak(fallbackSpeech, { lang: speechLocale });
            }
        } finally {
            if (requestId === activeRequestId) {
                isThinking = false;
                activeAbortController = null;
                ui.setThinking?.(false);
                if (isEscalated) {
                    ui.setListenDisabled?.(true);
                    ui.setSendDisabled?.(true);
                }
            }
        }
    }

    return {
        initialize,
        handleListenButton,
        handleVerifyCustomer,
        handleLanguageChange,
        handleTextSubmit,
        startListening,
        stopListening,
        stopConversation,
        clearConversation,
        handleFinalTranscript,
        submitTranscript,
        getState: () => ({
            sessionId,
            verifiedCustomerId,
            activeOrderId,
            languagePreference,
            activeLanguage,
            speechLocale,
            sessionActive,
            isListening,
            isThinking,
            isSpeaking,
            isEscalated,
            activeRequestId,
            historyLength: conversationHistory.length,
        }),
    };
}

if (typeof document !== "undefined") {
    const agent = createVoiceAgent();
    agent.initialize();
}
