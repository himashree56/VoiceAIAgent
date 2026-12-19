export const DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434";
export const DEFAULT_OLLAMA_MODEL = "llama3.2:3b";
export const DEFAULT_TIMEOUT_MS = 30000;
export const MAX_HISTORY_TURNS = 8;
export const MAX_HISTORY_MESSAGES = MAX_HISTORY_TURNS * 2;

export const VOICE_ASSISTANT_SYSTEM_PROMPT =
    "You are a helpful voice assistant. Answer clearly and concisely in 1 to 2 natural spoken sentences. Avoid markdown, bullet points, or emojis.";

export class LlmServiceError extends Error {
    constructor(message, { status = 502, code = "LLM_ERROR" } = {}) {
        super(message);
        this.name = "LlmServiceError";
        this.status = status;
        this.code = code;
    }
}

/**
 * Normalizes and caps prior conversation messages to the most recent turns.
 */
export function sanitizeHistory(history, maxMessages = MAX_HISTORY_MESSAGES) {
    if (!Array.isArray(history) || maxMessages <= 0) {
        return [];
    }

    const valid = [];
    for (const item of history) {
        const role = item?.role;
        const content = typeof item?.content === "string" ? item.content.trim() : "";
        if ((role === "user" || role === "assistant") && content) {
            valid.push({ role, content });
        }
    }

    return valid.slice(-maxMessages);
}

/**
 * Calls the local Ollama /api/chat endpoint with capped conversation history and returns a concise spoken reply.
 */
export async function generateOllamaReply({
    transcript,
    history = [],
    baseUrl = process.env.OLLAMA_URL || DEFAULT_OLLAMA_URL,
    model = process.env.OLLAMA_MODEL || DEFAULT_OLLAMA_MODEL,
    timeoutMs = Number(process.env.LLM_TIMEOUT_MS) || DEFAULT_TIMEOUT_MS,
    fetchImpl = fetch,
} = {}) {
    const cleanedTranscript = typeof transcript === "string" ? transcript.trim() : "";
    if (!cleanedTranscript) {
        throw new LlmServiceError("Transcript cannot be empty.", {
            status: 400,
            code: "EMPTY_INPUT",
        });
    }

    const safeHistory = sanitizeHistory(history);
    const normalizedBaseUrl = (baseUrl || DEFAULT_OLLAMA_URL).trim().replace(/\/+$/, "");
    const selectedModel = (model || DEFAULT_OLLAMA_MODEL).trim();
    const controller = new AbortController();
    const effectiveTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : DEFAULT_TIMEOUT_MS;
    const timeoutId = setTimeout(() => controller.abort(), effectiveTimeout);

    let response;
    try {
        response = await fetchImpl(`${normalizedBaseUrl}/api/chat`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                model: selectedModel,
                messages: [
                    { role: "system", content: VOICE_ASSISTANT_SYSTEM_PROMPT },
                    ...safeHistory,
                    { role: "user", content: cleanedTranscript },
                ],
                stream: false,
            }),
            signal: controller.signal,
        });
    } catch (err) {
        if (err?.name === "AbortError" || err?.name === "TimeoutError") {
            throw new LlmServiceError("Ollama took too long to respond. Please try again.", {
                status: 504,
                code: "TIMEOUT",
            });
        }
        throw new LlmServiceError("Could not connect to Ollama. Make sure Ollama is running locally.", {
            status: 502,
            code: "OLLAMA_UNAVAILABLE",
        });
    } finally {
        clearTimeout(timeoutId);
    }

    let payload = null;
    try {
        payload = await response.json();
    } catch {
        payload = null;
    }

    if (!response.ok) {
        throw mapOllamaHttpError(response.status, payload, selectedModel);
    }

    const reply = extractReplyText(payload);
    if (!reply) {
        throw new LlmServiceError("Received an empty or invalid response from Ollama.", {
            status: 502,
            code: "INVALID_RESPONSE",
        });
    }

    return reply;
}

function mapOllamaHttpError(status, payload, model) {
    const apiError = typeof payload?.error === "string" ? payload.error : "";

    if (status === 404 || /not found/i.test(apiError)) {
        return new LlmServiceError(
            `Ollama model '${model}' is unavailable. Run 'ollama pull ${model}' or update OLLAMA_MODEL.`,
            { status: 502, code: "MODEL_UNAVAILABLE" }
        );
    }

    return new LlmServiceError("Ollama returned an error. Please try again.", {
        status: 502,
        code: "UPSTREAM_ERROR",
    });
}

function extractReplyText(payload) {
    const content = payload?.message?.content;
    if (typeof content !== "string") {
        return "";
    }
    return content.trim();
}
