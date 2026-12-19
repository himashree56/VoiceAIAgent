import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadEnvFile } from "./lib/env.js";
import { generateOllamaReply, LlmServiceError } from "./lib/ollama.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
};

const MAX_BODY_BYTES = 64 * 1024;

function sendJson(res, statusCode, body) {
    const json = JSON.stringify(body);
    res.writeHead(statusCode, {
        "Content-Type": "application/json; charset=utf-8",
        "Content-Length": Buffer.byteLength(json),
    });
    res.end(json);
}

function readJsonBody(req) {
    return new Promise((resolve, reject) => {
        let size = 0;
        const chunks = [];

        req.on("data", (chunk) => {
            size += chunk.length;
            if (size > MAX_BODY_BYTES) {
                reject(new LlmServiceError("Request body is too large.", { status: 413, code: "PAYLOAD_TOO_LARGE" }));
                req.destroy();
                return;
            }
            chunks.push(chunk);
        });

        req.on("end", () => {
            try {
                const raw = Buffer.concat(chunks).toString("utf8");
                const parsed = raw ? JSON.parse(raw) : {};
                resolve(parsed);
            } catch {
                reject(new LlmServiceError("Invalid JSON request body.", { status: 400, code: "INVALID_JSON" }));
            }
        });

        req.on("error", () => {
            reject(new LlmServiceError("Failed to read request body.", { status: 400, code: "READ_ERROR" }));
        });
    });
}

function serveStaticFile(reqPath, rootDir, res) {
    const cleanPath = reqPath === "/" ? "/index.html" : reqPath;
    let decodedPath;
    try {
        decodedPath = decodeURIComponent(cleanPath);
    } catch {
        res.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Bad Request");
        return;
    }
    const resolvedPath = path.resolve(rootDir, `.${decodedPath}`);

    // Prevent directory traversal outside the project root and block sensitive files.
    const relative = path.relative(rootDir, resolvedPath);
    const baseName = path.basename(resolvedPath);
    if (
        relative.startsWith("..") ||
        path.isAbsolute(relative) ||
        baseName.startsWith(".env") ||
        relative.startsWith(".git") ||
        relative.startsWith("lib") ||
        relative.startsWith("test") ||
        baseName === "server.js" ||
        baseName === "package.json"
    ) {
        res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Not Found");
        return;
    }

    fs.readFile(resolvedPath, (err, content) => {
        if (err) {
            res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
            res.end("Not Found");
            return;
        }
        const ext = path.extname(resolvedPath).toLowerCase();
        const contentType = MIME_TYPES[ext] || "application/octet-stream";
        res.writeHead(200, { "Content-Type": contentType });
        res.end(content);
    });
}

/**
 * Creates the HTTP server handling static frontend files and POST /api/chat.
 */
export function createAppServer({
    rootDir = __dirname,
    replyGenerator = generateOllamaReply,
} = {}) {
    return http.createServer(async (req, res) => {
        const url = new URL(req.url || "/", "http://localhost");

        if (url.pathname === "/api/chat") {
            if (req.method !== "POST") {
                sendJson(res, 405, { error: "Method not allowed.", code: "METHOD_NOT_ALLOWED" });
                return;
            }

            try {
                const body = await readJsonBody(req);
                const transcript = typeof body?.transcript === "string" ? body.transcript : "";
                const history = Array.isArray(body?.history) ? body.history : [];
                const reply = await replyGenerator({ transcript, history });
                sendJson(res, 200, { reply });
            } catch (err) {
                if (err instanceof LlmServiceError) {
                    sendJson(res, err.status, { error: err.message, code: err.code });
                    return;
                }
                sendJson(res, 500, { error: "Unexpected server error.", code: "INTERNAL_ERROR" });
            }
            return;
        }

        if (req.method !== "GET" && req.method !== "HEAD") {
            res.writeHead(405, { "Content-Type": "text/plain; charset=utf-8" });
            res.end("Method Not Allowed");
            return;
        }

        serveStaticFile(url.pathname, rootDir, res);
    });
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
    loadEnvFile(path.join(__dirname, ".env"));
    const port = Number(process.env.PORT) || 3000;
    const server = createAppServer();
    server.listen(port, () => {
        console.log(`VoiceAIAgent server running at http://localhost:${port}`);
    });
}
