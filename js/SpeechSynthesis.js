/*
isSpeechSynthesisSupported()
        ↓
Can this browser use text-to-speech?

getEnglishVoices()
        ↓
Which English voice should we use?

speak(text, options)
        ↓
Cancel any active speech -> choose voice -> speak the text
*/

function getSynthesisApi() {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
        return null;
    }
    return window.speechSynthesis;
}

export function isSpeechSynthesisSupported() {
    return getSynthesisApi() !== null;
}

if (typeof window !== "undefined" && "speechSynthesis" in window) {
    window.speechSynthesis.onvoiceschanged = () => {
        window.speechSynthesis.getVoices();
    };
}

export function getEnglishVoices(synthesis = getSynthesisApi()) {
    if (!synthesis || typeof synthesis.getVoices !== "function") {
        return undefined;
    }
    const voices = synthesis.getVoices();
    return voices.find((voice) => voice.lang && voice.lang.startsWith("en"));
}

export function cancelSpeech(synthesis = getSynthesisApi()) {
    if (!synthesis || typeof synthesis.cancel !== "function") {
        return;
    }
    try {
        synthesis.cancel();
    } catch {
        // Ignore synthesis cancel errors on unsupported/uninitialized engines
    }
}

export function speak(
    text,
    {
        onEnd,
        onError,
        synthesis = getSynthesisApi(),
        UtteranceCtor = typeof SpeechSynthesisUtterance !== "undefined" ? SpeechSynthesisUtterance : null,
    } = {}
) {
    const cleaned = typeof text === "string" ? text.trim() : "";
    if (!cleaned || !synthesis || !UtteranceCtor) {
        return false;
    }

    cancelSpeech(synthesis);

    const utterance = new UtteranceCtor(cleaned);
    const voice = getEnglishVoices(synthesis);
    if (voice) {
        utterance.voice = voice;
    }

    utterance.pitch = 1.3;
    utterance.rate = 1.0;
    utterance.volume = 1.0;

    if (typeof onEnd === "function") {
        utterance.onend = onEnd;
    }
    if (typeof onError === "function") {
        utterance.onerror = onError;
    }

    synthesis.speak(utterance);
    return true;
}
