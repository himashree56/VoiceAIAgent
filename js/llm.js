export const DEFAULT_LLM_TIMEOUT_MS = 30000;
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

/**
 * Sends transcribed speech and capped prior history to /api/chat with timeout and abort handling.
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
        response = await fetchImpl(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ transcript: cleaned, history: cappedHistory }),
            signal: controller.signal,
        });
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
                : "Could not get a response from the assistant. Please try again.";
        throw new LlmClientError(message, {
            code: payload?.code || "API_ERROR",
            status: response.status,
        });
    }

    const reply = typeof payload?.reply === "string" ? payload.reply.trim() : "";
    if (!reply) {
        throw new LlmClientError("Received an empty or invalid response. Please try again.", {
            code: "INVALID_RESPONSE",
            status: response.status,
        });
    }

    return reply;
}
