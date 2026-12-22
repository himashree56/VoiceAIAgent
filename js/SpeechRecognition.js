/*
 * Browser Web Speech API SpeechRecognition wrapper with provider abstraction.
 */

function getSpeechRecognitionCtor() {
    if (typeof window === "undefined") {
        return undefined;
    }
    return window.SpeechRecognition || window.webkitSpeechRecognition;
}

export function isSpeechRecognitionSupported() {
    return !!getSpeechRecognitionCtor();
}

export function createRecognizer(lang) {
    const SpeechRecognition = getSpeechRecognitionCtor();
    if (!SpeechRecognition) {
        return null;
    }

    const recognizer = new SpeechRecognition();
    recognizer.continuous = true;
    recognizer.interimResults = true;
    recognizer.lang = lang || (typeof navigator !== "undefined" && navigator.language) || "en-US";

    return recognizer;
}

export function setRecognitionLanguage(recognizer, langCode) {
    if (recognizer && typeof langCode === "string" && langCode.trim()) {
        recognizer.lang = langCode.trim();
    }
}

export function startRecognition(recognizer) {
    try {
        recognizer.start();
    } catch (e) {
        if (e.name !== "InvalidStateError") {
            throw e;
        }
    }
}

export function stopRecognition(recognizer) {
    try {
        recognizer.stop();
    } catch {
        // Ignore if already stopped
    }
}

export function createWebSpeechRecognizerProvider() {
    return {
        name: "web-speech-stt",
        isSupported: isSpeechRecognitionSupported,
        createRecognizer,
        setLanguage: setRecognitionLanguage,
        start: startRecognition,
        stop: stopRecognition,
    };
}
