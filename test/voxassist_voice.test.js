import test from "node:test";
import assert from "node:assert/strict";
import { createVoiceAgent } from "../js/app.js";
import { requestAssistantTurn, requestAssistantTurnStream, LlmClientError } from "../js/llm.js";
import { createStreamingSpeechQueue, hasVoiceForLanguage } from "../js/SpeechSynthesis.js";
import { createWaveformController } from "../js/vad.js";

function createPhase5MockUi() {
    const listeners = {};
    const makeControl = (name) => ({
        value: "",
        disabled: false,
        addEventListener(event, fn) {
            listeners[`${name}:${event}`] = fn;
        },
        trigger(event, payload) {
            return listeners[`${name}:${event}`]?.(payload);
        },
    });

    const listenButton = makeControl("listen");
    const clearButton = makeControl("clear");
    const verifyButton = makeControl("verify");
    const customerSelect = makeControl("customerSelect");
    const phoneLast4Input = makeControl("phoneLast4");
    const textInputForm = makeControl("textForm");
    const textInput = makeControl("textInput");

    const state = {
        status: "",
        transcript: "",
        response: "",
        responseIsError: false,
        isListening: false,
        isSpeaking: false,
        isThinking: false,
        sendDisabled: false,
        verificationText: "",
        escalationTicket: null,
        customers: [],
        conversation: [],
    };

    return {
        state,
        listenButton,
        clearButton,
        verifyButton,
        customerSelect,
        phoneLast4Input,
        textInputForm,
        textInput,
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
            if (listening) state.isSpeaking = false;
        },
        setSpeakingState(speaking) {
            state.isSpeaking = speaking;
            if (speaking) state.isListening = false;
        },
        setThinking(thinking) {
            state.isThinking = thinking;
            listenButton.disabled = Boolean(thinking);
            state.sendDisabled = Boolean(thinking);
        },
        setListenDisabled(disabled) {
            listenButton.disabled = Boolean(disabled);
        },
        setSendDisabled(disabled) {
            state.sendDisabled = Boolean(disabled);
        },
        setVerificationState(_id, msg) {
            state.verificationText = msg;
        },
        setEscalationBanner(ticketId) {
            state.escalationTicket = ticketId;
        },
        populateCustomers(customers) {
            state.customers = customers;
        },
        renderConversation(messages) {
            state.conversation = messages.map((m) => ({ ...m }));
        },
        getListenButton: () => listenButton,
        getClearButton: () => clearButton,
        getVerifyButton: () => verifyButton,
        getCustomerSelect: () => customerSelect,
        getPhoneLast4Input: () => phoneLast4Input,
        getTextInputForm: () => textInputForm,
        getTextInput: () => textInput,
    };
}

function createMockRecognition() {
    const recognizer = {
        onspeechstart: null,
        onresult: null,
        onend: null,
        onerror: null,
        started: false,
        lang: "en-US",
    };
    return {
        recognizer,
        isSpeechRecognitionSupported: () => true,
        createRecognizer: () => recognizer,
        setRecognitionLanguage: (r, lang) => {
            r.lang = lang;
        },
        startRecognition: (r) => {
            r.started = true;
        },
        stopRecognition: (r) => {
            r.started = false;
            r.onend?.();
        },
    };
}

function createMockSynthesis({ autoEnd = false } = {}) {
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
        isSpeechSynthesisSupported: () => true,
        cancelSpeech: () => {
            cancelled += 1;
        },
        speak: (text, callbacks = {}) => {
            spoken.push(text);
            lastCallbacks = callbacks;
            if (autoEnd) callbacks.onEnd?.();
            return true;
        },
    };
}

test("requestAssistantTurn sends JSON to /api/assistant/turn and normalizes errors and timeouts", async () => {
    let captured;
    const mockFetch = async (url, options) => {
        captured = { url, method: options.method, body: JSON.parse(options.body) };
        return {
            ok: true,
            status: 200,
            json: async () => ({
                session_id: "sess-1",
                reply: "Your order ORD1005 is in transit.",
                tools_used: ["get_order_status"],
                sources: [],
                escalated: false,
            }),
        };
    };

    const turn = await requestAssistantTurn({
        sessionId: "sess-1",
        transcript: "Where is ORD1005?",
        fetchImpl: mockFetch,
    });
    assert.equal(captured.url, "/api/assistant/turn");
    assert.equal(captured.method, "POST");
    assert.deepEqual(captured.body, { session_id: "sess-1", transcript: "Where is ORD1005?" });
    assert.equal(turn.reply, "Your order ORD1005 is in transit.");

    // 503 database error
    await assert.rejects(
        () =>
            requestAssistantTurn({
                sessionId: "sess-1",
                transcript: "Hi",
                fetchImpl: async () => ({
                    ok: false,
                    status: 503,
                    json: async () => ({ error: "Database unavailable", code: "DATABASE_UNAVAILABLE" }),
                }),
            }),
        (err) => err instanceof LlmClientError && err.status === 503 && err.code === "DATABASE_UNAVAILABLE"
    );

    // Timeout abort
    await assert.rejects(
        () =>
            requestAssistantTurn({
                sessionId: "sess-1",
                transcript: "Hi",
                timeoutMs: 15,
                fetchImpl: (_u, { signal }) =>
                    new Promise((_res, rej) => {
                        signal.addEventListener("abort", () => {
                            const e = new Error("Aborted");
                            e.name = "AbortError";
                            rej(e);
                        });
                    }),
            }),
        (err) => err instanceof LlmClientError && err.code === "TIMEOUT" && err.status === 504
    );
});

test("Phase 5 FastAPI voice loop: session bootstrap, verify, tool/RAG turn, TTS pause/resume, escalation, and clear", async () => {
    const ui = createPhase5MockUi();
    const recognition = createMockRecognition();
    const synthesis = createMockSynthesis({ autoEnd: false });

    let sessionSeq = 0;
    const deletedSessions = [];
    const llm = {
        createSession: async () => ({ session_id: `sess-${++sessionSeq}` }),
        fetchDemoCustomers: async () => ({
            customers: [{ customer_id: "CUST101", name: "Aarav Sharma", preferred_language: "en" }],
        }),
        verifyCustomerSession: async (sid, { customerId, phoneLast4 }) => {
            assert.equal(sid, "sess-1");
            assert.equal(customerId, "CUST101");
            assert.equal(phoneLast4, "4821");
            return { verified_customer_id: "CUST101" };
        },
        deleteSession: async (sid) => {
            deletedSessions.push(sid);
            return { deleted: true };
        },
        requestAssistantTurn: async ({ sessionId, transcript }) => {
            if (transcript.includes("human")) {
                return {
                    session_id: sessionId,
                    reply: "Connecting you to human support under ticket TKT999.",
                    tools_used: ["escalate_to_human"],
                    sources: [],
                    escalated: true,
                    ticket_id: "TKT999",
                    verified_customer_id: "CUST101",
                };
            }
            return {
                session_id: sessionId,
                reply: "Electronics have a 14-day return window.",
                tools_used: ["search_faq"],
                sources: [{ doc_id: "POL-RET-001", category: "return_policy", score: 0.65 }],
                escalated: false,
                verified_customer_id: "CUST101",
            };
        },
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
        silenceTimeoutMs: 20,
        resumeDelayMs: 0,
    });
    assert.equal(agent.initialize(), true);
    await new Promise((r) => setTimeout(r, 0));

    assert.equal(agent.getState().sessionId, "sess-1");
    assert.equal(ui.state.customers.length, 1);

    // Demo customer verification
    ui.customerSelect.value = "CUST101";
    ui.phoneLast4Input.value = "4821";
    await agent.handleVerifyCustomer();
    assert.equal(agent.getState().verifiedCustomerId, "CUST101");
    assert.equal(ui.state.verificationText, "Verified: CUST101");

    // Voice turn via silence detection
    ui.listenButton.trigger("click");
    assert.equal(recognition.recognizer.started, true);
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: true, 0: { transcript: "What is the electronics return window?" } }],
    });
    await new Promise((r) => setTimeout(r, 40));

    assert.equal(recognition.recognizer.started, false);
    assert.equal(ui.state.isSpeaking, true);
    assert.deepEqual(ui.state.conversation[1].toolsUsed, ["search_faq"]);
    assert.equal(ui.state.conversation[1].sources[0].doc_id, "POL-RET-001");

    // Button Stop Speaking cancels TTS without resuming mic
    ui.listenButton.trigger("click");
    assert.equal(ui.state.isSpeaking, false);
    assert.equal(recognition.recognizer.started, false);

    // Secondary text fallback triggers escalation
    ui.textInput.value = "Connect me to a human agent";
    await agent.handleTextSubmit();
    assert.equal(agent.getState().isEscalated, true);
    assert.equal(ui.state.escalationTicket, "TKT999");
    assert.equal(ui.listenButton.disabled, true);
    assert.equal(ui.state.sendDisabled, true);

    // Clear resets ephemeral session and unlocks controls for a new session
    await agent.clearConversation();
    assert.deepEqual(deletedSessions, ["sess-1"]);
    assert.equal(agent.getState().sessionId, "sess-2");
    assert.equal(agent.getState().isEscalated, false);
    assert.equal(ui.listenButton.disabled, false);
    assert.equal(ui.state.escalationTicket, null);
});

test("Phase 6 multilingual switching, TTS voice check, and graceful missing OS voice fallback", async () => {
    const ui = createPhase5MockUi();
    const recognition = createMockRecognition();
    const synthesis = {
        spoken: [],
        isSpeechSynthesisSupported: () => true,
        hasVoiceForLanguage: (locale) => locale !== "te-IN",
        cancelSpeech: () => {},
        speak: (text, { lang, onEnd } = {}) => {
            synthesis.spoken.push({ text, lang });
            onEnd?.();
            return true;
        },
    };

    const patchedLanguages = [];
    const llm = {
        createSession: async () => ({ session_id: "sess-lang" }),
        fetchDemoCustomers: async () => ({ customers: [] }),
        updateSessionLanguage: async (sid, { languagePreference }) => {
            patchedLanguages.push({ sid, languagePreference });
            return { session_id: sid, language_preference: languagePreference };
        },
        requestAssistantTurn: async ({ sessionId, transcript, languagePreference }) => {
            if (languagePreference === "hi") {
                return {
                    session_id: sessionId,
                    reply: "आपका ऑर्डर रास्ते में है।",
                    language: "hi",
                    language_preference: "hi",
                    speech_locale: "hi-IN",
                    tools_used: [],
                    sources: [],
                    escalated: false,
                };
            }
            return {
                session_id: sessionId,
                reply: "మీ ఆర్డర్ రవాణాలో ఉంది.",
                language: "te",
                language_preference: "te",
                speech_locale: "te-IN",
                tools_used: [],
                sources: [],
                escalated: false,
            };
        },
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
        silenceTimeoutMs: 20,
        resumeDelayMs: 0,
    });
    agent.initialize();
    await new Promise((r) => setTimeout(r, 0));

    // Switch to Hindi
    await agent.handleLanguageChange("hi");
    assert.equal(recognition.recognizer.lang, "hi-IN");
    assert.deepEqual(patchedLanguages, [{ sid: "sess-lang", languagePreference: "hi" }]);

    ui.textInput.value = "Where is ORD1005?";
    await agent.handleTextSubmit();
    assert.equal(synthesis.spoken.length, 1);
    assert.equal(synthesis.spoken[0].lang, "hi-IN");

    // Switch to Telugu where OS voice is unavailable -> graceful text fallback notice, no speak()
    await agent.handleLanguageChange("te");
    assert.equal(recognition.recognizer.lang, "te-IN");
    ui.textInput.value = "ORD1005 status?";
    await agent.handleTextSubmit();
    assert.equal(synthesis.spoken.length, 1);
    assert.match(ui.state.status, /No TE voice installed/);
    assert.equal(ui.state.response, "మీ ఆర్డర్ రవాణాలో ఉంది.");

    // Direct helper test on hasVoiceForLanguage
    const mockSynth = { getVoices: () => [{ lang: "en-IN" }, { lang: "hi-IN" }] };
    assert.equal(hasVoiceForLanguage("hi-IN", mockSynth), true);
    assert.equal(hasVoiceForLanguage("te-IN", mockSynth), false);
});

test("Phase 7 SaaS dashboard: connection pill, Customer Context sync, pipeline states, and waveform modes", async () => {
    const ui = createPhase5MockUi();
    ui.state.connectionLabel = "";
    ui.state.sessionBadge = "";
    ui.state.pipelineStates = [];
    ui.state.customerContext = {};
    ui.setConnectionStatus = (label, variant) => {
        ui.state.connectionLabel = `${label}:${variant}`;
    };
    ui.setSessionBadge = (sid) => {
        ui.state.sessionBadge = sid;
    };
    ui.setPipelineState = (st) => {
        ui.state.pipelineStates.push(st);
    };
    ui.renderCustomerContext = (ctx) => {
        ui.state.customerContext = structuredClone(ctx);
    };

    const waveformModes = [];
    const waveform = {
        setMode: (mode) => waveformModes.push(mode),
    };

    const recognition = createMockRecognition();
    const synthesis = createMockSynthesis({ autoEnd: true });
    const llm = {
        fetchHealth: async () => ({ status: "ok", database_reachable: true }),
        createSession: async () => ({ session_id: "sess-dash-1" }),
        fetchDemoCustomers: async () => ({
            customers: [{ customer_id: "CUST101", name: "Aarav Sharma", preferred_language: "en" }],
        }),
        requestAssistantTurn: async () => ({
            session_id: "sess-dash-1",
            reply: "Order ORD1005 is in transit.",
            language: "en",
            language_preference: "auto",
            speech_locale: "en-IN",
            verified_customer_id: "CUST101",
            active_order_id: "ORD1005",
            tools_used: ["get_order_status"],
            tool_results: [
                {
                    tool_name: "get_order_status",
                    success: true,
                    data: {
                        order_id: "ORD1005",
                        order_status: "in_transit",
                        estimated_delivery: "2026-12-22",
                    },
                },
            ],
            sources: [],
            escalated: false,
        }),
    };

    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: synthesis,
        ui,
        llm,
        waveform,
        silenceTimeoutMs: 5000,
        resumeDelayMs: 0,
    });
    agent.initialize();
    await new Promise((r) => setTimeout(r, 0));

    assert.equal(ui.state.connectionLabel, "Connected · DB Ready:ok");
    assert.equal(ui.state.sessionBadge, "sess-dash-1");

    ui.textInput.value = "Where is ORD1005?";
    await agent.handleTextSubmit();

    assert.equal(ui.state.customerContext.customer.name, "Aarav Sharma");
    assert.equal(ui.state.customerContext.order.order_id, "ORD1005");
    assert.equal(ui.state.customerContext.order.order_status, "in_transit");
    assert.ok(ui.state.pipelineStates.includes("THINKING"));
    assert.ok(ui.state.pipelineStates.includes("SPEAKING"));
    assert.ok(waveformModes.includes("thinking"));
    assert.ok(waveformModes.includes("speaking"));

    // Waveform controller degrades cleanly without browser AudioContext
    const wf = createWaveformController({ canvas: null, win: null, nav: null });
    wf.setMode("listening");
    assert.equal(wf.getMode(), "listening");
    wf.destroy();
});

test("SSE streaming turn and sequential streaming TTS queue lower time-to-first-audio", async () => {
    const spokenSentences = [];
    let cancelCount = 0;
    const fakeSynthesis = {
        getVoices: () => [{ name: "English", lang: "en-IN" }],
        cancel: () => {
            cancelCount += 1;
        },
        speak: (utt) => {
            spokenSentences.push(utt.text);
            queueMicrotask(() => utt.onend?.());
        },
    };
    class FakeUtterance {
        constructor(text) {
            this.text = text;
        }
    }

    let queueDone = false;
    const q = createStreamingSpeechQueue({
        lang: "en-IN",
        synthesis: fakeSynthesis,
        UtteranceCtor: FakeUtterance,
        onDone: () => {
            queueDone = true;
        },
    });
    q.enqueue("First sentence.");
    q.enqueue("Second sentence!");
    q.finishStream();
    await new Promise((r) => setTimeout(r, 20));
    assert.deepEqual(spokenSentences, ["First sentence.", "Second sentence!"]);
    assert.equal(cancelCount, 1);
    assert.equal(queueDone, true);

    // SSE client parses streamed events and resolves final turn
    const encoder = new TextEncoder();
    const ssePayload = [
        'data: {"type":"state","state":"THINKING"}\n\n',
        'data: {"type":"token","delta":"Order ORD1005 is in transit."}\n\n',
        'data: {"type":"speech_chunk","index":0,"text":"Order ORD1005 is in transit."}\n\n',
        'data: {"type":"final","turn":{"session_id":"s-sse","reply":"Order ORD1005 is in transit.","language":"en","speech_locale":"en-IN","tools_used":["get_order_status"],"tool_results":[],"sources":[],"escalated":false}}\n\n',
    ];
    let chunkIdx = 0;
    const observedTokens = [];
    const observedChunks = [];
    const turn = await requestAssistantTurnStream({
        sessionId: "s-sse",
        transcript: "Where is ORD1005?",
        onToken: (d) => observedTokens.push(d),
        onSpeechChunk: (s) => observedChunks.push(s),
        fetchImpl: async () => ({
            ok: true,
            status: 200,
            body: {
                getReader: () => ({
                    read: async () =>
                        chunkIdx < ssePayload.length
                            ? { value: encoder.encode(ssePayload[chunkIdx++]), done: false }
                            : { value: undefined, done: true },
                }),
            },
        }),
    });
    assert.equal(turn.reply, "Order ORD1005 is in transit.");
    assert.deepEqual(observedTokens, ["Order ORD1005 is in transit."]);
    assert.deepEqual(observedChunks, ["Order ORD1005 is in transit."]);
});

test("Hindi and Telugu SpeechRecognition locale syncing and interim onend commit", async () => {
    const ui = createPhase5MockUi();
    const recognition = createMockRecognition();
    const langHistory = [];
    recognition.setRecognitionLanguage = (r, lang) => {
        r.lang = lang;
        langHistory.push(lang);
    };
    const synthesis = createMockSynthesis({ autoEnd: true });
    const submitted = [];

    const llm = {
        createSession: async () => ({ session_id: "sess-hi-te" }),
        fetchDemoCustomers: async () => ({
            customers: [{ customer_id: "CUST102", name: "Priya Nair", preferred_language: "hi" }],
        }),
        verifyCustomerSession: async (_sid, { customerId }) => ({
            verified_customer_id: customerId,
        }),
        updateSessionLanguage: async () => ({}),
        requestAssistantTurn: async ({ transcript }) => {
            submitted.push(transcript);
            return {
                session_id: "sess-hi-te",
                reply: "మీ ఆర్డర్ ORD1007 రిటర్న్ పెండింగ్‌లో ఉంది.",
                language: "te",
                speech_locale: "te-IN",
                verified_customer_id: "CUST102",
                tools_used: ["get_order_status"],
                tool_results: [],
                sources: [],
                escalated: false,
            };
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
    await new Promise((r) => setTimeout(r, 0));

    // Customer verification automatically syncs preferred Hindi locale when language is auto
    ui.customerSelect.value = "CUST102";
    ui.phoneLast4Input.value = "7390";
    await agent.handleVerifyCustomer();
    assert.equal(recognition.recognizer.lang, "hi-IN");

    // Switching language to Telugu updates recognizer.lang immediately
    await agent.handleLanguageChange("te");
    assert.equal(recognition.recognizer.lang, "te-IN");

    // Start listening shows active locale and onend commits interim Telugu speech cleanly
    agent.startListening();
    assert.match(ui.state.status, /te-IN/);
    recognition.recognizer.onresult({
        resultIndex: 0,
        results: [{ isFinal: false, 0: { transcript: "నా ఆర్డర్ ORD1007 ఎక్కడ ఉంది" } }],
    });
    recognition.recognizer.onend();
    await new Promise((r) => setTimeout(r, 0));

    assert.deepEqual(submitted, ["నా ఆర్డర్ ORD1007 ఎక్కడ ఉంది"]);
    assert.ok(langHistory.includes("hi-IN"));
    assert.ok(langHistory.includes("te-IN"));

    // Switching back to Auto preserves activeLanguage (te-IN) instead of resetting to en-IN
    await agent.handleLanguageChange("auto");
    assert.equal(agent.getState().speechLocale, "te-IN");
    assert.equal(recognition.recognizer.lang, "te-IN");

    // Clear resets language preference, activeLanguage, speechLocale, and dropdown back to en-IN
    await agent.clearConversation();
    assert.equal(agent.getState().languagePreference, "auto");
    assert.equal(agent.getState().activeLanguage, "en");
    assert.equal(agent.getState().speechLocale, "en-IN");
    assert.equal(recognition.recognizer.lang, "en-IN");
});

test("recreates SpeechRecognition instance when switching locale and detaches old handlers", async () => {
    const ui = createPhase5MockUi();
    const createdInstances = [];
    const recognition = {
        isSpeechRecognitionSupported: () => true,
        createRecognizer: (lang) => {
            const inst = {
                lang,
                onspeechstart: null,
                onresult: null,
                onend: null,
                onerror: null,
                stopped: false,
            };
            createdInstances.push(inst);
            return inst;
        },
        setRecognitionLanguage: (r, lang) => {
            r.lang = lang;
        },
        startRecognition: () => {},
        stopRecognition: (r) => {
            r.stopped = true;
            r.onend?.();
        },
    };
    const agent = createVoiceAgent({
        speechRecognition: recognition,
        speechSynthesis: createMockSynthesis({ autoEnd: true }),
        ui,
        llm: {
            createSession: async () => ({ session_id: "sess-rec" }),
            fetchDemoCustomers: async () => ({ customers: [] }),
        },
        silenceTimeoutMs: 5000,
        resumeDelayMs: 0,
    });
    agent.initialize();
    assert.equal(createdInstances.length, 1);
    assert.equal(createdInstances[0].lang, "en-IN");

    await agent.handleLanguageChange("hi");
    assert.equal(createdInstances.length, 2);
    assert.equal(createdInstances[0].stopped, true);
    assert.equal(createdInstances[0].onend, null);
    assert.equal(createdInstances[1].lang, "hi-IN");

    await agent.handleLanguageChange("te");
    assert.equal(createdInstances.length, 3);
    assert.equal(createdInstances[1].stopped, true);
    assert.equal(createdInstances[2].lang, "te-IN");
});

test("ui.js module-level exports match every createUi() method including getSttModeSelect", async () => {
    const uiModule = await import("../js/ui.js");
    const instance = uiModule.createUi(null);
    for (const key of Object.keys(instance)) {
        assert.equal(
            typeof uiModule[key],
            "function",
            `Expected js/ui.js to export ${key} at module level`
        );
    }
});
