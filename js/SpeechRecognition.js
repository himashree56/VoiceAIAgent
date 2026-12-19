/*
isSpeechRecognitionSupported()
        ↓
Can this browser recognize speech?

createRecognizer()
        ↓
Create and configure the recognizer

startRecognition()
        ↓
Start microphone recognition

stopRecognition()
        ↓
Stop microphone recognition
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

export function createRecognizer() {
    const SpeechRecognition = getSpeechRecognitionCtor();
    if (!SpeechRecognition) {
        return null;
    }

    const recognizer = new SpeechRecognition();
    recognizer.continuous = true;
    recognizer.interimResults = true;
    recognizer.lang = (typeof navigator !== "undefined" && navigator.language) || "en-US";

    return recognizer;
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
