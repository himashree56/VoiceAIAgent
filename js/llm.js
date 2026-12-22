export const DEFAULT_LLM_TIMEOUT_MS = 180000;
export const MAX_HISTORY_TURNS = 8;
export const MAX_HISTORY_MESSAGES = MAX_HISTORY_TURNS * 2;

export class LlmClientError extends Error {
    constructor(message, { code = "LLM_ERROR", status = 0 } = {}) {
        super(message);
        this.name = "LlmClientError";
        this.code = code;
        this.status = status;
    }
}

/**
 * Keeps only valid user/assistant entries capped to the most recent turns.
 */
export function trimHistory(history, maxMessages = MAX_HISTORY_MESSAGES) {
    if (!Array.isArray(history) || maxMessages <= 0) {
        return [];
    }

    const valid = [];
    for (const entry of history) {
        const role = entry?.role;
        const content = typeof entry?.content === "string" ? entry.content.trim() : "";
        if ((role === "user" || role === "assistant") && content) {
            valid.push({ role, content });
        }
    }

    return valid.slice(-maxMessages);
}

async function fetchJsonWithTimeout(
    url,
    {
        method = "GET",
        body,
        timeoutMs = DEFAULT_LLM_TIMEOUT_MS,
        fetchImpl = fetch,
        signal,
    } = {}
) {
    const controller = new AbortController();
    let timedOut = false;

    const onExternalAbort = () => controller.abort();
    if (signal) {
        if (signal.aborted) {
            controller.abort();
        } else {
            signal.addEventListener("abort", onExternalAbort, { once: true });
        }
    }

    const effectiveTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : DEFAULT_LLM_TIMEOUT_MS;
    const timeoutId = setTimeout(() => {
        timedOut = true;
        controller.abort();
    }, effectiveTimeout);

    let response;
    try {
        const options = { method, signal: controller.signal };
        if (body !== undefined) {
            options.headers = { "Content-Type": "application/json" };
            options.body = JSON.stringify(body);
        }
        response = await fetchImpl(url, options);
    } catch (err) {
        if (timedOut || err?.name === "TimeoutError") {
            throw new LlmClientError("Request timed out. Please try again.", {
                code: "TIMEOUT",
                status: 504,
            });
        }
        if (err?.name === "AbortError") {
            throw new LlmClientError("Request was cancelled.", {
                code: "ABORTED",
                status: 0,
            });
        }
        throw new LlmClientError("Network error. Check your connection and try again.", {
            code: "NETWORK_ERROR",
            status: 0,
        });
    } finally {
        clearTimeout(timeoutId);
        if (signal) {
            signal.removeEventListener("abort", onExternalAbort);
        }
    }

    let payload = null;
    try {
        payload = await response.json();
    } catch {
        payload = null;
    }

    if (!response.ok) {
        const message =
            typeof payload?.error === "string" && payload.error.trim()
                ? payload.error.trim()
                : "Request failed. Please try again.";
        throw new LlmClientError(message, {
            code: payload?.code || "API_ERROR",
            status: response.status,
        });
    }

    return payload;
}

/**
 * Legacy helper: sends transcript + capped history to /api/chat and returns the reply string.
 */
export async function requestAssistantResponse(
    transcript,
    {
        history = [],
        endpoint = "/api/chat",
        timeoutMs = DEFAULT_LLM_TIMEOUT_MS,
        fetchImpl = fetch,
        signal,
    } = {}
) {
    const cleaned = typeof transcript === "string" ? transcript.trim() : "";
    if (!cleaned) {
        throw new LlmClientError("No speech detected. Try again.", { code: "EMPTY_INPUT" });
    }

    const cappedHistory = trimHistory(history);
    const payload = await fetchJsonWithTimeout(endpoint, {
        method: "POST",
        body: { transcript: cleaned, history: cappedHistory },
        timeoutMs,
        fetchImpl,
        signal,
    });

    const reply = typeof payload?.reply === "string" ? payload.reply.trim() : "";
    if (!reply) {
        throw new LlmClientError("Received an empty or invalid response. Please try again.", {
            code: "INVALID_RESPONSE",
            status: 502,
        });
    }

    return reply;
}

/**
 * Sends a voice/text turn to FastAPI POST /api/assistant/turn using ordinary JSON.
 */
export async function requestAssistantTurn({
    sessionId = null,
    transcript,
    languagePreference = null,
    endpoint = "/api/assistant/turn",
    timeoutMs = DEFAULT_LLM_TIMEOUT_MS,
    fetchImpl = fetch,
    signal,
} = {}) {
    const cleaned = typeof transcript === "string" ? transcript.trim() : "";
    if (!cleaned) {
        throw new LlmClientError("No speech detected. Try again.", { code: "EMPTY_INPUT" });
    }

    const body = { transcript: cleaned };
    if (sessionId) {
        body.session_id = sessionId;
    }
    if (languagePreference) {
        body.language_preference = languagePreference;
    }

    const payload = await fetchJsonWithTimeout(endpoint, {
        method: "POST",
        body,
        timeoutMs,
        fetchImpl,
        signal,
    });

    const reply = typeof payload?.reply === "string" ? payload.reply.trim() : "";
    if (!reply) {
        throw new LlmClientError("Received an empty or invalid response. Please try again.", {
            code: "INVALID_RESPONSE",
            status: 502,
        });
    }

    return payload;
}

/**
 * Streams an agent turn over SSE (/api/assistant/turn/stream) for lower time-to-first-audio.
 */
export async function requestAssistantTurnStream({
    sessionId = null,
    transcript,
    languagePreference = null,
    onState,
    onToolCall,
    onToken,
    onSpeechChunk,
    endpoint = "/api/assistant/turn/stream",
    timeoutMs = DEFAULT_LLM_TIMEOUT_MS,
    fetchImpl = fetch,
    signal,
} = {}) {
    const cleaned = typeof transcript === "string" ? transcript.trim() : "";
    if (!cleaned) {
        throw new LlmClientError("No speech detected. Try again.", { code: "EMPTY_INPUT" });
    }

    const body = { transcript: cleaned };
    if (sessionId) {
        body.session_id = sessionId;
    }
    if (languagePreference) {
        body.language_preference = languagePreference;
    }

    const controller = new AbortController();
    let timedOut = false;
    const onExternalAbort = () => controller.abort();
    if (signal) {
        if (signal.aborted) {
            controller.abort();
        } else {
            signal.addEventListener("abort", onExternalAbort, { once: true });
        }
    }

    const effectiveTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : DEFAULT_LLM_TIMEOUT_MS;
    const timeoutId = setTimeout(() => {
        timedOut = true;
        controller.abort();
    }, effectiveTimeout);

    try {
        const response = await fetchImpl(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
            signal: controller.signal,
        });

        if (!response.ok) {
            let errPayload = null;
            try {
                errPayload = await response.json();
            } catch {
                errPayload = null;
            }
            const errMsg = errPayload?.error || `Request failed with status ${response.status}.`;
            throw new LlmClientError(errMsg, {
                code: errPayload?.code || "HTTP_ERROR",
                status: response.status,
            });
        }

        if (!response.body || typeof response.body.getReader !== "function") {
            return await requestAssistantTurn({
                sessionId,
                transcript: cleaned,
                languagePreference,
                timeoutMs,
                fetchImpl,
                signal: controller.signal,
            });
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let finalTurn = null;

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });

            const frames = buffer.split("\n\n");
            buffer = frames.pop() || "";
            for (const frame of frames) {
                const lines = frame
                    .split("\n")
                    .filter((l) => l.startsWith("data:"))
                    .map((l) => l.slice(5).trim());
                if (lines.length === 0) continue;
                let event;
                try {
                    event = JSON.parse(lines.join("\n"));
                } catch {
                    continue;
                }
                if (event.type === "state") {
                    onState?.(event.state);
                } else if (event.type === "tool_call") {
                    onToolCall?.(event.tool_name);
                } else if (event.type === "token") {
                    onToken?.(event.delta || "");
                } else if (event.type === "speech_chunk") {
                    onSpeechChunk?.(event.text || "", event.index ?? 0);
                } else if (event.type === "error") {
                    throw new LlmClientError(event.error || "Streaming turn failed.", {
                        code: event.code || "LLM_ERROR",
                        status: event.status || 502,
                    });
                } else if (event.type === "final") {
                    finalTurn = event.turn;
                }
            }
        }

        if (!finalTurn || typeof finalTurn.reply !== "string" || !finalTurn.reply.trim()) {
            throw new LlmClientError("Received an empty streamed response. Please try again.", {
                code: "INVALID_RESPONSE",
                status: 502,
            });
        }
        return finalTurn;
    } catch (err) {
        if (err instanceof LlmClientError) {
            throw err;
        }
        if (timedOut || err?.name === "TimeoutError") {
            throw new LlmClientError("Request timed out. Please try again.", {
                code: "TIMEOUT",
                status: 504,
            });
        }
        if (err?.name === "AbortError") {
            throw new LlmClientError("Request was cancelled.", {
                code: "ABORTED",
                status: 0,
            });
        }
        throw new LlmClientError("Network error. Check your connection and try again.", {
            code: "NETWORK_ERROR",
            status: 0,
        });
    } finally {
        clearTimeout(timeoutId);
        if (signal) {
            signal.removeEventListener("abort", onExternalAbort);
        }
    }
}

export async function createSession({
    languagePreference = "auto",
    timeoutMs = 10000,
    fetchImpl = fetch,
} = {}) {
    return fetchJsonWithTimeout("/api/sessions", {
        method: "POST",
        body: { language_preference: languagePreference },
        timeoutMs,
        fetchImpl,
    });
}

export async function verifyCustomerSession(
    sessionId,
    { customerId, phoneLast4, timeoutMs = 10000, fetchImpl = fetch } = {}
) {
    return fetchJsonWithTimeout(`/api/sessions/${encodeURIComponent(sessionId)}/verify`, {
        method: "POST",
        body: { customer_id: customerId, phone_last4: phoneLast4 },
        timeoutMs,
        fetchImpl,
    });
}

export async function deleteSession(sessionId, { timeoutMs = 10000, fetchImpl = fetch } = {}) {
    return fetchJsonWithTimeout(`/api/sessions/${encodeURIComponent(sessionId)}`, {
        method: "DELETE",
        timeoutMs,
        fetchImpl,
    });
}

export async function updateSessionLanguage(
    sessionId,
    { languagePreference, timeoutMs = 10000, fetchImpl = fetch } = {}
) {
    return fetchJsonWithTimeout(`/api/sessions/${encodeURIComponent(sessionId)}/language`, {
        method: "PATCH",
        body: { language_preference: languagePreference },
        timeoutMs,
        fetchImpl,
    });
}

export async function fetchDemoCustomers({ timeoutMs = 10000, fetchImpl = fetch } = {}) {
    return fetchJsonWithTimeout("/api/customers", {
        method: "GET",
        timeoutMs,
        fetchImpl,
    });
}

export async function fetchHealth({ timeoutMs = 5000, fetchImpl = fetch } = {}) {
    return fetchJsonWithTimeout("/api/health", {
        method: "GET",
        timeoutMs,
        fetchImpl,
    });
}

/**
 * Sends recorded audio (base64) to local faster-whisper backend POST /api/speech/transcribe.
 */
export async function transcribeAudio({
    audioBase64,
    languagePreference = "auto",
    contentType = "audio/webm",
    timeoutMs = 120000,
    fetchImpl = fetch,
} = {}) {
    return fetchJsonWithTimeout("/api/speech/transcribe", {
        method: "POST",
        body: {
            audio_base64: audioBase64,
            language: languagePreference,
            content_type: contentType,
        },
        timeoutMs,
        fetchImpl,
    });
}
