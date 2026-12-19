# Voice AI Agent

A lightweight browser-based voice assistant built with HTML, CSS, vanilla ES-module JavaScript, the Web Speech API (`SpeechRecognition` and `SpeechSynthesis`), and a minimal Node.js server connected to a local **Ollama** model.

## Features

- **Voice Input (STT):** Captures live microphone speech and streams interim/final transcripts via the browser Web Speech API.
- **Local LLM Responses (Ollama):** Sends the finalized transcript to `/api/chat`, which calls your local Ollama server (`llama3.2:3b` by default) with a concise 1–2 sentence voice-assistant prompt.
- **Spoken Output (TTS):** Speaks the displayed response aloud using `window.speechSynthesis` and cancels overlapping speech when starting a new turn.
- **Thinking State:** Displays a clear `"Thinking..."` indicator and disables duplicate submissions while waiting for the LLM.
- **Graceful Error Handling:** Enforces a configurable request timeout (30 seconds by default to accommodate local model loading), displays understandable error messages, speaks a concise fallback message on LLM failures, and lets users retry without refreshing.

## Project Structure

- `index.html` — Page layout (`#status`, `#transcript`, `#ListenButton`, `#thinking`, `#response`)
- `css/style.css` — Dark glassmorphism UI, listening pulse, and Thinking spinner styles
- `js/app.js` — Main voice interaction state machine
- `js/SpeechRecognition.js` — Web Speech API recognition wrapper
- `js/SpeechSynthesis.js` — Web Speech API synthesis wrapper
- `js/llm.js` — Frontend `/api/chat` client with timeout and abort handling
- `js/ui.js` — DOM update helpers
- `server.js` — Minimal Node.js static file + `POST /api/chat` server
- `lib/ollama.js` — Isolated local Ollama integration and error/timeout handling
- `lib/env.js` — Minimal `.env` file loader
- `test/` — Automated unit tests using Node's built-in test runner (`node --test`)

## Prerequisites

- **Node.js 20+** (for built-in `fetch`, `AbortController`, and `node --test`)
- **Ollama** running locally (`http://127.0.0.1:11434`) with a chat model installed (e.g., `ollama pull llama3.2:3b`)
- **Google Chrome** or **Microsoft Edge** (for Web Speech API `SpeechRecognition`)

## Setup & Running

1. Verify Ollama is running and has your chosen model installed:

   ```bash
   ollama list
   ```

   If needed, pull the default model:

   ```bash
   ollama pull llama3.2:3b
   ```

2. (Optional) Copy `.env.example` to `.env` in the `VoiceAIAgent` directory to customize the Ollama URL, model, port, or timeout:

   ```bash
   cp .env.example .env
   ```

3. Start the server:

   ```bash
   npm start
   ```

4. Open [http://localhost:3000](http://localhost:3000) in **Google Chrome** or **Microsoft Edge**, allow microphone access, click **Start Listening**, speak, and click **Stop Listening**.

## Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `OLLAMA_URL` | No | `http://127.0.0.1:11434` | Local Ollama server base URL |
| `OLLAMA_MODEL` | No | `llama3.2:3b` | Installed Ollama model name |
| `PORT` | No | `3000` | Port for the local HTTP server |
| `LLM_TIMEOUT_MS` | No | `30000` | Timeout in milliseconds for Ollama requests |

## Running Tests

```bash
npm test
```
