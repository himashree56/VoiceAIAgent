import test from "node:test";
import assert from "node:assert/strict";
import { createAppServer } from "../server.js";
import { LlmServiceError } from "../lib/ollama.js";

async function startTestServer(replyGenerator) {
    const server = createAppServer({ replyGenerator });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    const { port } = server.address();
    return {
        baseUrl: `http://127.0.0.1:${port}`,
        close: () => new Promise((resolve) => server.close(resolve)),
    };
}

test("POST /api/chat returns LLM reply on valid transcript and forwards history", async () => {
    let receivedHistory;
    const srv = await startTestServer(async ({ transcript, history }) => {
        receivedHistory = history;
        return `Answer to: ${transcript}`;
    });
    try {
        const history = [
            { role: "user", content: "My name is Alex" },
            { role: "assistant", content: "Nice to meet you, Alex." },
        ];
        const res = await fetch(`${srv.baseUrl}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ transcript: "What is my name?", history }),
        });
        assert.equal(res.status, 200);
        const data = await res.json();
        assert.deepEqual(data, { reply: "Answer to: What is my name?" });
        assert.deepEqual(receivedHistory, history);
    } finally {
        await srv.close();
    }
});

test("POST /api/chat propagates LlmServiceError status and code", async () => {
    const srv = await startTestServer(async () => {
        throw new LlmServiceError("Ollama unavailable", { status: 502, code: "OLLAMA_UNAVAILABLE" });
    });
    try {
        const res = await fetch(`${srv.baseUrl}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ transcript: "Hello" }),
        });
        assert.equal(res.status, 502);
        const data = await res.json();
        assert.deepEqual(data, { error: "Ollama unavailable", code: "OLLAMA_UNAVAILABLE" });
    } finally {
        await srv.close();
    }
});

test("POST /api/chat returns 400 for invalid JSON", async () => {
    const srv = await startTestServer(async () => "unused");
    try {
        const res = await fetch(`${srv.baseUrl}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: "{not-json",
        });
        assert.equal(res.status, 400);
        const data = await res.json();
        assert.equal(data.code, "INVALID_JSON");
    } finally {
        await srv.close();
    }
});

test("GET / serves index.html and blocks sensitive files", async () => {
    const srv = await startTestServer(async () => "unused");
    try {
        const indexRes = await fetch(`${srv.baseUrl}/`);
        assert.equal(indexRes.status, 200);
        const html = await indexRes.text();
        assert.match(html, /Voice Agent/);

        const envRes = await fetch(`${srv.baseUrl}/.env`);
        assert.equal(envRes.status, 404);

        const serverJsRes = await fetch(`${srv.baseUrl}/server.js`);
        assert.equal(serverJsRes.status, 404);
    } finally {
        await srv.close();
    }
});
