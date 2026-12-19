import test from "node:test";
import assert from "node:assert/strict";
import { createVoiceAgent, FALLBACK_ERROR_SPEECH } from "../js/app.js";
import { requestAssistantResponse, LlmClientError, trimHistory } from "../js/llm.js";
import { speak, cancelSpeech } from "../js/SpeechSynthesis.js";

function createMockUi() {
    const listenListeners = {};
    const clearListeners = {};
    const button = {
        disabled: false,
        addEventListener(event, fn) {
            listenListeners[event] = fn;
        },
        click() {
            listenListeners.click?.();
        },
    };
    const clearButton = {
        addEventListener(event, fn) {
            clearListeners[event] = fn;
        },
        click() {
            clearListeners.click?.();
        },
    };
    const state = {
        status: "",
        transcript: "",
        response: "",
        responseIsError: false,
        isListening: false,
        isSpeaking: false,
        isThinking: false,
        thinkingHistory: [],
        conversation: [],
    };

    return {
        state,
        button,
        clearButton,
        setStatus(msg) {
            state.status = msg;
        },
        setTranscript(text) {
            state.transcript = text;
        },
        setResponse(text, { isError = false } = {}) {
            state.response = text;
            state.responseIsError = isError;
        },
        setListeningstate(listening) {
            state.isListening = listening;
            if (listening) {
                state.isSpeaking = false;
            }
        },
        setSpeakingState(speaking) {
            state.isSpeaking = speaking;
            if (speaking) {
                state.isListening = false;
            }
        },
        setThinking(thinking) {
            state.isThinking = thinking;
            state.thinkingHistory.push(thinking);
            button.disabled = Boolean(thinking);
        },
        setListenDisabled(disabled) {
            button.disabled = Boolean(disabled);
        },
        renderConversation(messages) {
            state.conversation = messages.map((m) => ({ ...m }));
        },
        getListenButton() {
            return button;
        },
        getClearButton() {
            return clearButton;
        },
    };
}

function createMockRecognition() {
    const recognizer = {
        onspeechstart: null,
        onresult: null,
        onend: null,
        onerror: null,
        started: false,
    };

    return {
        recognizer,
        isSpeechRecognitionSupported: () => true,
        createRecognizer: () => recognizer,
        startRecognition: (r) => {
            r.started = true;
        },
        stopRecognition: (r) => {
            r.started = false;
            r.onend?.();
        },
    };
}

function createMockSynthesis({ supported = true, autoEnd = true } = {}) {
    const spoken = [];
    let cancelled = 0;
    let lastCallbacks = null;

    return {
        spoken,
        get cancelled() {
            return cancelled;
        },
        triggerEnd() {
            lastCallbacks?.onEnd?.();
        },
        isSpeechSynthesisSupported: () => supported,
        cancelSpeech: () => {
            cancelled += 1;
        },
        speak: (text, callbacks = {}) => {
            if (!supported) {
                return false;
            }
            spoken.push(text);
            lastCallbacks = callbacks;
            if (autoEnd) {
                callbacks.onEnd?.();
            }
            return true;
        },
    };
}

test("voice loop completes end-to-end: speech -> Thinking -> LLM response -> SpeechSynthesis", async () => {
    const ui = createMockUi();
    const recognition = createMockRecognition();
    const synthesis = createMockSynthesis();

    let resolveLlm;
    let llmCalls = 0;
    const llm = {
        trimHistory,
        requestAssistantResponse: (transcript) => {
            llmCalls += 1;
            assert.equal(transcript, "What time is it?");
            return new Promise((resolve) => {
                resolveLlm = resolve;
            });
        },
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
        silenceTimeoutMs: 5000,
        resumeDelayMs: 0,
    });
    assert.equal(agent.initialize(), true);

    ui.button.click();
    assert.equal(ui.state.isListening, true);
    assert.equal(synthesis.cancelled, 1);

    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: true, 0: { transcript: "What time is it?" } }],
    });
    assert.equal(ui.state.transcript, "What time is it?");

    // Manual Stop with pending transcript sends immediately and ends session after reply
    ui.button.click();
    assert.equal(ui.state.isThinking, true);
    assert.equal(ui.button.disabled, true);
    assert.match(ui.state.status, /Thinking/);

    ui.button.click();
    assert.equal(llmCalls, 1);

    resolveLlm("It is four o'clock.");
    await new Promise((resolve) => setTimeout(resolve, 0));

    assert.equal(ui.state.isThinking, false);
    assert.equal(ui.button.disabled, false);
    assert.equal(ui.state.response, "It is four o'clock.");
    assert.equal(ui.state.responseIsError, false);
    assert.deepEqual(synthesis.spoken, ["It is four o'clock."]);
    assert.deepEqual(ui.state.conversation, [
        { role: "user", content: "What time is it?" },
        { role: "assistant", content: "It is four o'clock." },
    ]);
    assert.match(ui.state.status, /Done/);
});

test("silence after isFinal commits utterance, stops mic during speech, and resumes listening after", async () => {
    const ui = createMockUi();
    const recognition = createMockRecognition();
    const synthesis = createMockSynthesis({ autoEnd: false });

    const seenHistories = [];
    const llm = {
        trimHistory,
        requestAssistantResponse: async (transcript, { history }) => {
            seenHistories.push({ transcript, history });
            if (transcript === "My favorite color is blue.") {
                return "Got it, blue is your favorite color.";
            }
            return "You just told me your favorite color is blue.";
        },
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
        silenceTimeoutMs: 25,
        resumeDelayMs: 0,
    });
    agent.initialize();

    ui.button.click();
    assert.equal(recognition.recognizer.started, true);

    // Interim speech should NOT commit yet
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: false, 0: { transcript: "My favorite" } }],
    });
    await new Promise((resolve) => setTimeout(resolve, 40));
    assert.equal(seenHistories.length, 0);
    assert.equal(recognition.recognizer.started, true);

    // Final speech followed by silence commits automatically
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: true, 0: { transcript: "My favorite color is blue." } }],
    });
    await new Promise((resolve) => setTimeout(resolve, 45));

    // Mic must be stopped while assistant is speaking
    assert.equal(recognition.recognizer.started, false);
    assert.equal(ui.state.isSpeaking, true);
    assert.deepEqual(synthesis.spoken, ["Got it, blue is your favorite color."]);

    // When TTS finishes, mic resumes automatically
    synthesis.triggerEnd();
    assert.equal(ui.state.isSpeaking, false);
    assert.equal(recognition.recognizer.started, true);

    // Second turn sends prior history so assistant has memory
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: true, 0: { transcript: "What did I just tell you?" } }],
    });
    await new Promise((resolve) => setTimeout(resolve, 45));

    assert.equal(seenHistories.length, 2);
    assert.deepEqual(seenHistories[1].history, [
        { role: "user", content: "My favorite color is blue." },
        { role: "assistant", content: "Got it, blue is your favorite color." },
    ]);
    assert.equal(ui.state.conversation.length, 4);

    // Clear resets conversation memory and visible transcript
    ui.clearButton.click();
    assert.deepEqual(ui.state.conversation, []);
    assert.equal(agent.getState().historyLength, 0);
    assert.equal(recognition.recognizer.started, false);
});

test("conversation history sent to LLM is capped to maxHistoryTurns", async () => {
    const ui = createMockUi();
    const recognition = createMockRecognition();
    const synthesis = createMockSynthesis();

    const receivedHistories = [];
    const llm = {
        trimHistory,
        requestAssistantResponse: async (transcript, { history }) => {
            receivedHistories.push(history);
            return `Reply to ${transcript}`;
        },
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
        silenceTimeoutMs: 5000,
        resumeDelayMs: 0,
        maxHistoryTurns: 2,
    });
    agent.initialize();

    for (const prompt of ["Turn 1", "Turn 2", "Turn 3", "Turn 4"]) {
        ui.button.click();
        recognition.recognizer.onresult({
            resultIndex: 0,
            results: [{ isFinal: true, 0: { transcript: prompt } }],
        });
        ui.button.click();
        await new Promise((resolve) => setTimeout(resolve, 0));
    }

    // 4th call should receive only the last 2 turns (Turn 2 & Turn 3 = 4 messages)
    assert.equal(receivedHistories[3].length, 4);
    assert.deepEqual(receivedHistories[3], [
        { role: "user", content: "Turn 2" },
        { role: "assistant", content: "Reply to Turn 2" },
        { role: "user", content: "Turn 3" },
        { role: "assistant", content: "Reply to Turn 3" },
    ]);
});

test("LLM failure clears Thinking state, displays error, speaks fallback, and allows retry", async () => {
    const ui = createMockUi();
    const recognition = createMockRecognition();
    const synthesis = createMockSynthesis();

    let attempt = 0;
    const llm = {
        trimHistory,
        requestAssistantResponse: async () => {
            attempt += 1;
            if (attempt === 1) {
                throw new LlmClientError("Rate limit reached. Please try again.", {
                    code: "RATE_LIMIT",
                    status: 429,
                });
            }
            return "Second attempt succeeded.";
        },
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
        silenceTimeoutMs: 5000,
        resumeDelayMs: 0,
    });
    agent.initialize();

    ui.button.click();
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: true, 0: { transcript: "Hello" } }],
    });
    ui.button.click();
    await new Promise((resolve) => setTimeout(resolve, 0));

    assert.equal(ui.state.isThinking, false);
    assert.equal(ui.button.disabled, false);
    assert.equal(ui.state.responseIsError, true);
    assert.equal(ui.state.response, "Rate limit reached. Please try again.");
    assert.match(ui.state.status, /Rate limit reached/);
    assert.deepEqual(synthesis.spoken, [FALLBACK_ERROR_SPEECH]);

    ui.button.click();
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: true, 0: { transcript: "Try again" } }],
    });
    ui.button.click();
    await new Promise((resolve) => setTimeout(resolve, 0));

    assert.equal(ui.state.isThinking, false);
    assert.equal(ui.state.responseIsError, false);
    assert.equal(ui.state.response, "Second attempt succeeded.");
    assert.deepEqual(synthesis.spoken, [FALLBACK_ERROR_SPEECH, "Second attempt succeeded."]);
});

test("handles unsupported SpeechSynthesis gracefully while still displaying reply", async () => {
    const ui = createMockUi();
    const recognition = createMockRecognition();
    const synthesis = createMockSynthesis({ supported: false });
    const llm = {
        trimHistory,
        requestAssistantResponse: async () => "Here is a text-only response.",
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
        silenceTimeoutMs: 5000,
        resumeDelayMs: 0,
    });
    assert.equal(agent.initialize(), true);
    assert.match(ui.state.status, /Speech Synthesis is unavailable/);

    ui.button.click();
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: true, 0: { transcript: "Hi" } }],
    });
    ui.button.click();
    await new Promise((resolve) => setTimeout(resolve, 0));

    assert.equal(ui.state.isThinking, false);
    assert.equal(ui.state.response, "Here is a text-only response.");
    assert.deepEqual(synthesis.spoken, []);
});

test("requestAssistantResponse aborts on timeout and throws TIMEOUT error", async () => {
    const hangingFetch = (_url, { signal }) =>
        new Promise((_resolve, reject) => {
            signal.addEventListener("abort", () => {
                const err = new Error("The operation was aborted.");
                err.name = "AbortError";
                reject(err);
            });
        });

    await assert.rejects(
        () => requestAssistantResponse("Hello", { timeoutMs: 20, fetchImpl: hangingFetch }),
        (err) => err instanceof LlmClientError && err.code === "TIMEOUT" && err.status === 504
    );
});

test("SpeechSynthesis.speak cancels prior speech before speaking and handles unsupported engine", () => {
    const calls = [];
    const mockSynthesis = {
        getVoices: () => [{ lang: "en-US", name: "Mock English" }],
        cancel: () => calls.push("cancel"),
        speak: (u) => calls.push(`speak:${u.text}`),
    };
    class MockUtterance {
        constructor(text) {
            this.text = text;
        }
    }

    const ok = speak("Hello world", { synthesis: mockSynthesis, UtteranceCtor: MockUtterance });
    assert.equal(ok, true);
    assert.deepEqual(calls, ["cancel", "speak:Hello world"]);

    cancelSpeech(mockSynthesis);
    assert.deepEqual(calls, ["cancel", "speak:Hello world", "cancel"]);

    const unsupported = speak("Hello world", { synthesis: null, UtteranceCtor: MockUtterance });
    assert.equal(unsupported, false);
});
