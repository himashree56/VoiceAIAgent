import test from "node:test";
import assert from "node:assert/strict";
import { createVoiceAgent, FALLBACK_ERROR_SPEECH } from "../js/app.js";
import { requestAssistantResponse, LlmClientError } from "../js/llm.js";
import { speak, cancelSpeech } from "../js/SpeechSynthesis.js";

function createMockUi() {
    const listeners = {};
    const button = {
        disabled: false,
        addEventListener(event, fn) {
            listeners[event] = fn;
        },
        click() {
            listeners.click?.();
        },
    };
    const state = {
        status: "",
        transcript: "",
        response: "",
        responseIsError: false,
        isListening: false,
        isThinking: false,
        thinkingHistory: [],
    };

    return {
        state,
        button,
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
        },
        setThinking(thinking) {
            state.isThinking = thinking;
            state.thinkingHistory.push(thinking);
            button.disabled = Boolean(thinking);
        },
        setListenDisabled(disabled) {
            button.disabled = Boolean(disabled);
        },
        getListenButton() {
            return button;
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

function createMockSynthesis({ supported = true } = {}) {
    const spoken = [];
    let cancelled = 0;

    return {
        spoken,
        get cancelled() {
            return cancelled;
        },
        isSpeechSynthesisSupported: () => supported,
        cancelSpeech: () => {
            cancelled += 1;
        },
        speak: (text, { onEnd } = {}) => {
            if (!supported) {
                return false;
            }
            spoken.push(text);
            onEnd?.();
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
    });
    assert.equal(agent.initialize(), true);

    // Start listening
    ui.button.click();
    assert.equal(ui.state.isListening, true);
    assert.equal(synthesis.cancelled, 1);

    // Simulate recognized speech
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: true, 0: { transcript: "What time is it?" } }],
    });
    assert.equal(ui.state.transcript, "What time is it?");

    // Stop listening -> triggers Thinking state and pending LLM request
    ui.button.click();
    assert.equal(ui.state.isThinking, true);
    assert.equal(ui.button.disabled, true);
    assert.match(ui.state.status, /Thinking/);

    // Duplicate click while thinking is ignored
    ui.button.click();
    assert.equal(llmCalls, 1);

    // Resolve LLM reply
    resolveLlm("It is four o'clock.");
    await new Promise((resolve) => setTimeout(resolve, 0));

    assert.equal(ui.state.isThinking, false);
    assert.equal(ui.button.disabled, false);
    assert.equal(ui.state.response, "It is four o'clock.");
    assert.equal(ui.state.responseIsError, false);
    assert.deepEqual(synthesis.spoken, ["It is four o'clock."]);
    assert.match(ui.state.status, /Done/);
});

test("LLM failure clears Thinking state, displays error, speaks fallback, and allows retry", async () => {
    const ui = createMockUi();
    const recognition = createMockRecognition();
    const synthesis = createMockSynthesis();

    let attempt = 0;
    const llm = {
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
    });
    agent.initialize();

    // First attempt fails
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

    // User can retry without refreshing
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
        requestAssistantResponse: async () => "Here is a text-only response.",
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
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
