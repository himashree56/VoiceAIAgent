/*
 * Browser Web Speech API SpeechSynthesis wrapper with provider abstraction.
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

export function getVoiceForLanguage(langCode = "en", synthesis = getSynthesisApi()) {
    if (!synthesis || typeof synthesis.getVoices !== "function") {
        return undefined;
    }
    const voices = synthesis.getVoices();
    const normalized = String(langCode || "en").toLowerCase();
    const base = normalized.split("-")[0];

    return (
        voices.find((voice) => voice.lang && voice.lang.toLowerCase() === normalized) ||
        voices.find((voice) => voice.lang && voice.lang.toLowerCase().startsWith(base))
    );
}

export function getEnglishVoices(synthesis = getSynthesisApi()) {
    return getVoiceForLanguage("en", synthesis);
}

export function hasVoiceForLanguage(langCode = "en", synthesis = getSynthesisApi()) {
    if (!synthesis || typeof synthesis.getVoices !== "function") {
        return false;
    }
    const voices = synthesis.getVoices();
    if (!Array.isArray(voices) || voices.length === 0) {
        // Voices may still be loading asynchronously; allow speak() attempt.
        return true;
    }
    return Boolean(getVoiceForLanguage(langCode, synthesis));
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
        lang = "en",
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
    const voice = getVoiceForLanguage(lang, synthesis);
    if (voice) {
        utterance.voice = voice;
        utterance.lang = voice.lang;
    } else if (lang) {
        utterance.lang = lang;
    }

    utterance.pitch = 1.1;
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

export function createStreamingSpeechQueue({
    lang = "en",
    onStart,
    onDone,
    onError,
    synthesis = getSynthesisApi(),
    UtteranceCtor = typeof SpeechSynthesisUtterance !== "undefined" ? SpeechSynthesisUtterance : null,
} = {}) {
    const queue = [];
    let currentLang = lang;
    let playing = false;
    let streamEnded = false;
    let cancelled = false;
    let startedNotified = false;

    function maybeComplete() {
        if (!playing && streamEnded && queue.length === 0) {
            onDone?.();
        }
    }

    function playNext() {
        if (cancelled || playing) {
            return;
        }
        const nextText = queue.shift();
        if (!nextText) {
            maybeComplete();
            return;
        }
        if (!synthesis || !UtteranceCtor) {
            queue.length = 0;
            streamEnded = true;
            onDone?.();
            return;
        }

        if (!startedNotified) {
            startedNotified = true;
            cancelSpeech(synthesis);
            onStart?.();
        }

        playing = true;
        const utterance = new UtteranceCtor(nextText);
        const voice = getVoiceForLanguage(currentLang, synthesis);
        if (voice) {
            utterance.voice = voice;
            utterance.lang = voice.lang;
        } else if (currentLang) {
            utterance.lang = currentLang;
        }
        utterance.pitch = 1.1;
        utterance.rate = 1.0;
        utterance.volume = 1.0;

        const advance = () => {
            playing = false;
            if (!cancelled) {
                playNext();
            }
        };
        utterance.onend = advance;
        utterance.onerror = (err) => {
            onError?.(err);
            advance();
        };

        synthesis.speak(utterance);
    }

    return {
        setLanguage(nextLang) {
            if (nextLang) {
                currentLang = nextLang;
            }
        },
        enqueue(sentence) {
            if (cancelled || typeof sentence !== "string") {
                return false;
            }
            const cleaned = sentence.trim();
            if (!cleaned) {
                return false;
            }
            queue.push(cleaned);
            playNext();
            return true;
        },
        finishStream() {
            streamEnded = true;
            maybeComplete();
        },
        cancel() {
            cancelled = true;
            queue.length = 0;
            playing = false;
            cancelSpeech(synthesis);
        },
        get hasStarted() {
            return startedNotified;
        },
    };
}

export function createBrowserSpeechSynthesisProvider() {
    return {
        name: "web-speech-tts",
        isSupported: isSpeechSynthesisSupported,
        getVoiceForLanguage,
        cancel: cancelSpeech,
        speak,
        createStreamingSpeechQueue,
    };
}
