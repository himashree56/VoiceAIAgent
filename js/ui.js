/*
 * DOM manipulation helpers for the Voice Agent UI.
 */

function getElements(doc = typeof document !== "undefined" ? document : null) {
    if (!doc) {
        return {};
    }
    return {
        statusElement: doc.getElementById("status"),
        transcriptElement: doc.getElementById("transcript"),
        responseElement: doc.getElementById("response"),
        listenButtonElement: doc.getElementById("ListenButton"),
        thinkingElement: doc.getElementById("thinking"),
    };
}

export function createUi(doc) {
    const {
        statusElement,
        transcriptElement,
        responseElement,
        listenButtonElement,
        thinkingElement,
    } = getElements(doc);

    return {
        setStatus(message) {
            if (statusElement) {
                statusElement.textContent = message;
            }
        },
        setTranscript(text) {
            if (transcriptElement) {
                transcriptElement.textContent = text;
            }
        },
        setResponse(text, { isError = false } = {}) {
            if (responseElement) {
                responseElement.textContent = text;
                responseElement.classList.toggle("error", Boolean(isError && text));
            }
        },
        setListeningstate(isListening) {
            if (listenButtonElement) {
                listenButtonElement.textContent = isListening ? "🛑 Stop Listening" : "🎙️ Start Listening";
                listenButtonElement.classList.toggle("listening", Boolean(isListening));
            }
        },
        setThinking(isThinking) {
            if (thinkingElement) {
                thinkingElement.hidden = !isThinking;
            }
            if (listenButtonElement) {
                listenButtonElement.disabled = Boolean(isThinking);
            }
        },
        setListenDisabled(disabled) {
            if (listenButtonElement) {
                listenButtonElement.disabled = Boolean(disabled);
            }
        },
        getListenButton() {
            return listenButtonElement || null;
        },
    };
}

const defaultUi = createUi();

export function setStatus(message) {
    defaultUi.setStatus(message);
}

export function setTranscript(text) {
    defaultUi.setTranscript(text);
}

export function setResponse(text, options) {
    defaultUi.setResponse(text, options);
}

export function setListeningstate(isListening) {
    defaultUi.setListeningstate(isListening);
}

export function setThinking(isThinking) {
    defaultUi.setThinking(isThinking);
}

export function setListenDisabled(disabled) {
    defaultUi.setListenDisabled(disabled);
}

export function getListenButton() {
    return defaultUi.getListenButton();
}
