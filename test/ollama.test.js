import test from "node:test";
import assert from "node:assert/strict";
import { generateOllamaReply, LlmServiceError, VOICE_ASSISTANT_SYSTEM_PROMPT } from "../lib/ollama.js";

test("generateOllamaReply sends transcript to Ollama /api/chat and returns trimmed reply", async () => {
    let capturedUrl;
    let capturedOptions;

    const mockFetch = async (url, options) => {
        capturedUrl = url;
        capturedOptions = options;
        return {
            ok: true,
            status: 200,
            json: async () => ({
                message: { role: "assistant", content: "  The weather looks sunny today.  " },
            }),
        };
    };

    const reply = await generateOllamaReply({
        transcript: "What is the weather like?",
        baseUrl: "http://127.0.0.1:11434/",
        model: "llama3.2:3b",
        fetchImpl: mockFetch,
    });

    assert.equal(reply, "The weather looks sunny today.");
    assert.equal(capturedUrl, "http://127.0.0.1:11434/api/chat");
    assert.equal(capturedOptions.method, "POST");

    const sentBody = JSON.parse(capturedOptions.body);
    assert.equal(sentBody.model, "llama3.2:3b");
    assert.equal(sentBody.stream, false);
    assert.equal(sentBody.messages[0].role, "system");
    assert.equal(sentBody.messages[0].content, VOICE_ASSISTANT_SYSTEM_PROMPT);
    assert.deepEqual(sentBody.messages[1], { role: "user", content: "What is the weather like?" });
});

test("generateOllamaReply rejects empty input", async () => {
    await assert.rejects(
        () => generateOllamaReply({ transcript: "   " }),
        (err) => err instanceof LlmServiceError && err.code === "EMPTY_INPUT" && err.status === 400
    );
});

test("generateOllamaReply maps 404 or missing model to MODEL_UNAVAILABLE", async () => {
    const mockFetch = async () => ({
        ok: false,
        status: 404,
        json: async () => ({ error: "model 'unknown-model' not found" }),
    });

    await assert.rejects(
        () => generateOllamaReply({ transcript: "Hi", model: "unknown-model", fetchImpl: mockFetch }),
        (err) => err instanceof LlmServiceError && err.code === "MODEL_UNAVAILABLE" && err.status === 502
    );
});

test("generateOllamaReply handles malformed or empty Ollama response", async () => {
    const mockFetch = async () => ({
        ok: true,
        status: 200,
        json: async () => ({ message: { content: "   " } }),
    });

    await assert.rejects(
        () => generateOllamaReply({ transcript: "Hi", fetchImpl: mockFetch }),
        (err) => err instanceof LlmServiceError && err.code === "INVALID_RESPONSE"
    );
});

test("generateOllamaReply handles connection errors when Ollama is not running", async () => {
    const mockFetch = async () => {
        throw new TypeError("fetch failed");
    };

    await assert.rejects(
        () => generateOllamaReply({ transcript: "Hi", fetchImpl: mockFetch }),
        (err) => err instanceof LlmServiceError && err.code === "OLLAMA_UNAVAILABLE" && err.status === 502
    );
});

test("generateOllamaReply aborts and maps timeout errors", async () => {
    const slowFetch = (_url, { signal }) =>
        new Promise((_resolve, reject) => {
            signal.addEventListener("abort", () => {
                const abortErr = new Error("Aborted");
                abortErr.name = "AbortError";
                reject(abortErr);
            });
        });

    await assert.rejects(
        () => generateOllamaReply({ transcript: "Hi", timeoutMs: 20, fetchImpl: slowFetch }),
        (err) => err instanceof LlmServiceError && err.code === "TIMEOUT" && err.status === 504
    );
});
