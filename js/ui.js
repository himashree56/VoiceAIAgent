/*
 * DOM manipulation helpers for the Voice Agent UI.
 */

function getElements(doc = typeof document !== "undefined" ? document : null) {
    if (!doc) {
        return {};
    }
    return {
        doc,
        statusElement: doc.getElementById("status"),
        transcriptElement: doc.getElementById("transcript"),
        responseElement: doc.getElementById("response"),
        listenButtonElement: doc.getElementById("ListenButton"),
        thinkingElement: doc.getElementById("thinking"),
        conversationElement: doc.getElementById("conversation"),
        clearButtonElement: doc.getElementById("ClearHistoryButton"),
    };
}

export function createUi(inputDoc) {
    const {
        doc,
        statusElement,
        transcriptElement,
        responseElement,
        listenButtonElement,
        thinkingElement,
        conversationElement,
        clearButtonElement,
    } = getElements(inputDoc);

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
                listenButtonElement.classList.remove("speaking");
                listenButtonElement.textContent = isListening ? "🛑 Stop Listening" : "🎙️ Start Listening";
                listenButtonElement.classList.toggle("listening", Boolean(isListening));
            }
        },
        setSpeakingState(isSpeaking) {
            if (listenButtonElement) {
                listenButtonElement.classList.remove("listening");
                listenButtonElement.classList.toggle("speaking", Boolean(isSpeaking));
                listenButtonElement.textContent = isSpeaking ? "🛑 Stop Speaking" : "🎙️ Start Listening";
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
        renderConversation(messages = []) {
            if (!conversationElement || !doc) {
                return;
            }

            conversationElement.replaceChildren();

            if (!Array.isArray(messages) || messages.length === 0) {
                const empty = doc.createElement("p");
                empty.className = "conversation-empty";
                empty.textContent = "No messages yet.";
                conversationElement.appendChild(empty);
                return;
            }

            for (const entry of messages) {
                const wrapper = doc.createElement("div");
                const roleClass = entry.role === "assistant" ? "assistant" : "user";
                wrapper.className = `chat-message ${roleClass}`;

                const roleLabel = doc.createElement("span");
                roleLabel.className = "chat-role";
                roleLabel.textContent = roleClass === "assistant" ? "Assistant" : "You";

                const textBody = doc.createElement("span");
                textBody.className = "chat-text";
                textBody.textContent = entry.content;

                wrapper.appendChild(roleLabel);
                wrapper.appendChild(textBody);
                conversationElement.appendChild(wrapper);
            }

            conversationElement.scrollTop = conversationElement.scrollHeight;
        },
        getListenButton() {
            return listenButtonElement || null;
        },
        getClearButton() {
            return clearButtonElement || null;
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

export function setSpeakingState(isSpeaking) {
    defaultUi.setSpeakingState(isSpeaking);
}

export function setThinking(isThinking) {
    defaultUi.setThinking(isThinking);
}

export function setListenDisabled(disabled) {
    defaultUi.setListenDisabled(disabled);
}

export function renderConversation(messages) {
    defaultUi.renderConversation(messages);
}

export function getListenButton() {
    return defaultUi.getListenButton();
}

export function getClearButton() {
    return defaultUi.getClearButton();
}
