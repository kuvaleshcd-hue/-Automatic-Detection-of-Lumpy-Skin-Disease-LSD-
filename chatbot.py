"""
LSD Veterinary Information Assistant (Module 2) & Floating Corner Chatbot
==========================================================================
An offline + Groq AI veterinary knowledge assistant covering Lumpy Skin Disease (LSD)
and comprehensive cattle/livestock diseases.
Supports fluent, native Kannada (ಕನ್ನಡ), English, and Hindi.

Features:
- Automatic Kannada/Hindi language detection (Unicode script + transliteration).
- Veterinary system prompts for Groq Cloud LLMs (llama-3.3-70b-versatile, llama-3.1-8b-instant, etc.)
  covering all bovine diseases, differential diagnosis, treatment, vaccines, and nutrition.
- Instant offline FAQ knowledge base fallback with full English, Kannada, and Hindi answers.
- In-chat interactive Plotly charts with bilingual/Kannada titles and labels.
- Floating bottom-right corner widget with integrated language switcher (English, ಕನ್ನಡ, हिन्दी).
- 24/7 National Emergency Livestock Helpline 1962 (೧೯೬೨).
"""

import json
import os
import re
import urllib.error
import urllib.request
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def is_hindi_text(text: str) -> bool:
    """Detects if input text uses Devanagari (Hindi) script."""
    if not text:
        return False
    return any("\u0900" <= char <= "\u097f" for char in text)


def _clean_text_for_speech(text: str) -> str:
    """Converts markdown assistant replies into natural plain text for browser TTS."""
    if not text:
        return ""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = re.sub(r"[*_`#>]+", " ", cleaned)
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(
        r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _detect_chart_intent(query: str) -> str | None:
    """Maps English, Kannada, or Hindi chart requests to an in-chat Plotly chart type."""
    q_lower = (query or "").lower()
    chart_triggers = [
        "chart", "graph", "plot", "accuracy", "benchmark", "accuracy chart",
        "ನಕ್ಷೆ", "ಗ್ರಾಫ್", "ಚಾಟ್", "चार्ट", "ग्राफ",
    ]
    if not any(k in q_lower for k in chart_triggers):
        return None
    if any(k in q_lower for k in ["vector", "fly", "mosquito", "tick", "spread", "ವಾಹಕ", "ನೊಣ", "ಸೊಳ್ಳೆ", "मक्खी", "मच्छर"]):
        return "vectors"
    if any(k in q_lower for k in ["severity", "stage", "grade", "ಗಂಭೀರತೆ", "ಶ್ರೇಣಿ", "गंभीरता"]):
        return "severity"
    if any(k in q_lower for k in ["herd", "biosecurity", "projection", "plan", "ಮಂದೆ", "ಯೋಜನೆ", "झुंड", "योजना"]):
        return "herd"
    return "models"


_VOICE_ASSISTANT_HTML = """
<div class="composer-wrap">
  <div id="voice-status" class="voice-status" role="status" aria-live="polite" aria-atomic="true"></div>
  <form id="composer-form" class="composer-shell" novalidate>
    <input
      type="text"
      id="chat-input"
      class="composer-input"
      autocomplete="off"
      enterkeyhint="send"
      placeholder="Ask in English or Kannada..."
      aria-label="Message Dr. Bovine AI"
    />
    <div class="composer-actions">
      <button
        type="button"
        id="tts-btn"
        class="icon-btn"
        aria-pressed="false"
        aria-label="Read latest answer aloud"
        title="Read latest answer aloud"
      >
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
          <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
          <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
        </svg>
      </button>
      <button
        type="button"
        id="mic-btn"
        class="icon-btn"
        aria-pressed="false"
        aria-label="Speak question with microphone"
        title="Speak question with microphone"
        aria-describedby="voice-status"
      >
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <rect x="9" y="2" width="6" height="12" rx="3"></rect>
          <path d="M5 10a7 7 0 0 0 14 0"></path>
          <line x1="12" y1="17" x2="12" y2="21"></line>
        </svg>
      </button>
      <button
        type="submit"
        id="send-btn"
        class="send-btn"
        aria-label="Send message"
        title="Send message"
      >
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <line x1="5" y1="12" x2="19" y2="12"></line>
          <polyline points="12 5 19 12 12 19"></polyline>
        </svg>
      </button>
    </div>
  </form>
</div>
"""

_VOICE_ASSISTANT_CSS = """
:host {
  display: block;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.composer-wrap {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding-top: 2px;
}
.voice-status {
  display: none;
  font-size: 0.74rem;
  line-height: 1.3;
  padding: 0 8px;
  color: #475569;
  word-break: break-word;
}
.voice-status.visible {
  display: block;
}
.voice-status[data-state="listening"] {
  color: #B91C1C;
  font-weight: 600;
}
.voice-status[data-state="speaking"] {
  color: #0F766E;
  font-weight: 600;
}
.voice-status[data-state="error"] {
  color: #B91C1C;
}
.composer-shell {
  display: flex;
  align-items: center;
  gap: 6px;
  background: #FFFFFF;
  border: 1px solid #CBD5E1;
  border-radius: 999px;
  padding: 5px 6px 5px 14px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.composer-shell:focus-within {
  border-color: #0B57D0;
  box-shadow: 0 0 0 2px rgba(11, 87, 208, 0.15);
}
.composer-input {
  flex: 1;
  min-width: 0;
  border: none;
  outline: none;
  background: transparent;
  font-size: 0.88rem;
  line-height: 1.4;
  color: #0F172A;
  padding: 6px 2px;
}
.composer-input::placeholder {
  color: #64748B;
}
.composer-actions {
  display: flex;
  align-items: center;
  gap: 2px;
  flex-shrink: 0;
}
.icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  border: none;
  border-radius: 50%;
  background: transparent;
  color: #475569;
  cursor: pointer;
  padding: 0;
  transition: background-color 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
}
.icon-btn:hover:not(:disabled) {
  background: #F1F5F9;
  color: #0F172A;
}
.icon-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
.icon-btn[aria-pressed="true"]#mic-btn {
  background: #FEE2E2;
  color: #B91C1C;
  box-shadow: 0 0 0 2px rgba(185, 28, 28, 0.2);
  animation: bovinePulse 1.1s ease-in-out infinite;
}
.icon-btn[aria-pressed="true"]#tts-btn {
  background: #CCFBF1;
  color: #0F766E;
}
.send-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  margin-left: 2px;
  border: none;
  border-radius: 50%;
  background: #0B57D0;
  color: #FFFFFF;
  cursor: pointer;
  padding: 0;
  flex-shrink: 0;
  transition: background-color 0.15s ease, transform 0.12s ease;
}
.send-btn:hover {
  background: #0842A0;
}
.send-btn:active {
  transform: scale(0.96);
}
.icon-btn:focus-visible,
.send-btn:focus-visible {
  outline: 2px solid #0B57D0;
  outline-offset: 2px;
}
@keyframes bovinePulse {
  0%, 100% { box-shadow: 0 0 0 2px rgba(185, 28, 28, 0.22); }
  50% { box-shadow: 0 0 0 5px rgba(185, 28, 28, 0.08); }
}
@media (pointer: coarse) {
  .icon-btn,
  .send-btn {
    width: 44px;
    height: 44px;
  }
}
@media (prefers-reduced-motion: reduce) {
  .composer-shell,
  .icon-btn,
  .send-btn,
  .icon-btn[aria-pressed="true"]#mic-btn {
    transition: none;
    animation: none;
  }
}
"""

_VOICE_ASSISTANT_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (typeof parentElement.__bovineCleanup === 'function') {
    try { parentElement.__bovineCleanup(); } catch {}
    parentElement.__bovineCleanup = null;
  }
  const controller = new AbortController();
  const { signal } = controller;
  let isAlive = true;

  const form = parentElement.getElementById('composer-form');
  const inputEl = parentElement.getElementById('chat-input');
  const micBtn = parentElement.getElementById('mic-btn');
  const ttsBtn = parentElement.getElementById('tts-btn');
  const statusEl = parentElement.getElementById('voice-status');

  const cfg = (data && typeof data === 'object') ? data : {};
  const lang = cfg.lang || 'en';
  const speechLang = lang === 'kn' ? 'kn-IN' : (lang === 'hi' ? 'hi-IN' : 'en-IN');
  const speechText = cfg.speech_text || '';
  const speakNonce = Number(cfg.speak_nonce || 0);
  const viaVoice = Boolean(cfg.via_voice);

  const labels = {
    en: {
      placeholder: 'Ask in English or Kannada...',
      listeningPlaceholder: 'Listening... speak now',
      inputLabel: 'Ask Dr. Bovine AI a question',
      micStart: 'Speak question with microphone',
      micStop: 'Stop listening and send',
      ttsStart: 'Read latest response aloud',
      ttsStop: 'Stop reading aloud',
      sendLabel: 'Send message',
      speaking: 'Reading response aloud...',
      noTtsText: 'Ask a question first to listen to the reply.',
      unsupportedStt: 'Voice mic requires Chrome, Edge, or Safari; type here or use Read Aloud.',
      unsupportedTts: 'Speech output is unavailable in this browser.',
      errPerm: 'Microphone permission was blocked in browser settings.',
      errNoSpeech: 'No speech detected — tap the mic and try again.',
      errAudio: 'No microphone found on this device.',
      errNetwork: 'Speech recognition requires internet; type your question instead.',
      errGeneric: 'Voice capture failed — please try again.'
    },
    kn: {
      placeholder: 'ಕನ್ನಡದಲ್ಲಿ ಕೇಳಿ ಅಥವಾ ಮೈಕ್ ಒತ್ತಿ...',
      listeningPlaceholder: 'ಆಲಿಸುತ್ತಿದೆ... ಈಗ ಮಾತನಾಡಿ',
      inputLabel: 'ಡಾ. ಬೋವೈನ್ AI ಗೆ ಪ್ರಶ್ನೆ ಕೇಳಿ',
      micStart: 'ಮೈಕ್ ಮೂಲಕ ಮಾತನಾಡಿ',
      micStop: 'ನಿಲ್ಲಿಸಿ ಮತ್ತು ಕಳುಹಿಸಿ',
      ttsStart: 'ಉತ್ತರವನ್ನು ಧ್ವನಿಯಲ್ಲಿ ಕೇಳಿ',
      ttsStop: 'ಧ್ವನಿ ನಿಲ್ಲಿಸಿ',
      sendLabel: 'ಕಳುಹಿಸಿ',
      speaking: 'ಉತ್ತರವನ್ನು ಓದಲಾಗುತ್ತಿದೆ...',
      noTtsText: 'ಕೇಳಲು ಮೊದಲು ಪ್ರಶ್ನೆ ಕೇಳಿ.',
      unsupportedStt: 'ಮೈಕ್ ಬಳಸಲು Chrome, Edge ಅಥವಾ Safari ಬೇಕು; ಟೈಪ್ ಮಾಡಿ ಕೇಳಬಹುದು.',
      unsupportedTts: 'ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಧ್ವನಿ ಓದುವಿಕೆ ಲಭ್ಯವಿಲ್ಲ.',
      errPerm: 'ಮೈಕ್ರೋಫೋನ್ ಅನುಮತಿ ನಿರಾಕರಿಸಲಾಗಿದೆ. ಬ್ರೌಸರ್ ಸೆಟ್ಟಿಂಗ್ಸ್‌ನಲ್ಲಿ ಅನುಮತಿ ನೀಡಿ.',
      errNoSpeech: 'ಧ್ವನಿ ಕೇಳಿಸಲಿಲ್ಲ — ಮೈಕ್ ಒತ್ತಿ ಮತ್ತೆ ಮಾತನಾಡಿ.',
      errAudio: 'ಮೈಕ್ರೋಫೋನ್ ಸಾಧನ ಕಂಡುಬಂದಿಲ್ಲ.',
      errNetwork: 'ಧ್ವನಿ ಗುರುತಿಸುವಿಕೆಗೆ ಇಂಟರ್ನೆಟ್ ಅಗತ್ಯವಿದೆ; ಪ್ರಶ್ನೆಯನ್ನು ಟೈಪ್ ಮಾಡಿ.',
      errGeneric: 'ಧ್ವನಿ ಪಡೆಯಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.'
    },
    hi: {
      placeholder: 'हिंदी में लिखें या माइक से पूछें...',
      listeningPlaceholder: 'सुन रहा हूँ... अब बोलें',
      inputLabel: 'डॉ. बोवाइन AI से प्रश्न पूछें',
      micStart: 'माइक से बोलकर पूछें',
      micStop: 'रोकें और भेजें',
      ttsStart: 'जवाब सुनें',
      ttsStop: 'ऑडियो रोकें',
      sendLabel: 'भेजें',
      speaking: 'जवाब पढ़कर सुनाया जा रहा है...',
      noTtsText: 'सुनने के लिए पहले कोई प्रश्न पूछें।',
      unsupportedStt: 'माइक के लिए Chrome, Edge या Safari का उपयोग करें।',
      unsupportedTts: 'इस ब्राउज़र में टेक्स्ट-टू-स्पीच उपलब्ध नहीं है।',
      errPerm: 'माइक्रोफ़ोन की अनुमति नहीं मिली। ब्राउज़र सेटिंग में माइक चालू करें।',
      errNoSpeech: 'कोई आवाज़ नहीं सुनी गई — माइक दबाकर फिर से बोलें।',
      errAudio: 'कोई माइक्रोफ़ोन नहीं मिला।',
      errNetwork: 'स्पीच रिकग्निशन के लिए इंटरनेट आवश्यक है; टाइप करके पूछें।',
      errGeneric: 'आवाज़ रिकॉर्ड नहीं हो सकी। कृपया पुनः प्रयास करें।'
    }
  };
  const t = labels[lang] || labels.en;

  inputEl.placeholder = t.placeholder;
  inputEl.setAttribute('aria-label', t.inputLabel);
  parentElement.getElementById('send-btn').setAttribute('aria-label', t.sendLabel);
  parentElement.getElementById('send-btn').setAttribute('title', t.sendLabel);

  const setStatus = (msg, state = 'idle') => {
    if (!isAlive) return;
    const text = (msg || '').trim();
    statusEl.textContent = text;
    statusEl.dataset.state = state;
    statusEl.classList.toggle('visible', Boolean(text));
  };

  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  const hasTts = 'speechSynthesis' in window && typeof window.SpeechSynthesisUtterance === 'function';
  if (hasTts) {
    window.speechSynthesis.getVoices();
  }

  let activeRec = null;
  let isListening = false;
  let submittedThisSession = false;
  let latestTranscript = '';

  const updateMicUi = (listening) => {
    if (!isAlive) return;
    isListening = listening;
    micBtn.setAttribute('aria-pressed', listening ? 'true' : 'false');
    const lbl = listening ? t.micStop : t.micStart;
    micBtn.setAttribute('aria-label', lbl);
    micBtn.setAttribute('title', lbl);
    inputEl.placeholder = listening ? t.listeningPlaceholder : t.placeholder;
  };

  const updateTtsUi = (speaking) => {
    if (!isAlive) return;
    ttsBtn.setAttribute('aria-pressed', speaking ? 'true' : 'false');
    const lbl = speaking ? t.ttsStop : t.ttsStart;
    ttsBtn.setAttribute('aria-label', lbl);
    ttsBtn.setAttribute('title', lbl);
  };

  const stopSpeaking = () => {
    if (!hasTts) return;
    window.speechSynthesis.cancel();
    window.__bovineSpeaking = false;
    window.__bovineUtterance = null;
    updateTtsUi(false);
    if (!isListening && statusEl.dataset.state === 'speaking') {
      setStatus('', 'idle');
    }
  };

  const pickBestVoice = (targetLang) => {
    const voices = window.speechSynthesis.getVoices() || [];
    const exact = voices.find((v) => v.lang && v.lang.toLowerCase() === targetLang.toLowerCase());
    if (exact) return exact;
    const base = targetLang.split('-')[0].toLowerCase();
    return voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(base)) || null;
  };

  const speakText = (textToRead) => {
    if (!hasTts) {
      setStatus(t.unsupportedTts, 'error');
      return;
    }
    const clean = (textToRead || '').trim();
    if (!clean) {
      setStatus(t.noTtsText, 'idle');
      return;
    }
    window.speechSynthesis.cancel();
    window.__bovineSpeakSeq = (window.__bovineSpeakSeq || 0) + 1;
    const seq = window.__bovineSpeakSeq;

    window.setTimeout(() => {
      if (seq !== window.__bovineSpeakSeq) return;
      const utt = new window.SpeechSynthesisUtterance(clean);
      utt.lang = speechLang;
      utt.rate = 1.0;
      const voice = pickBestVoice(speechLang);
      if (voice) utt.voice = voice;

      window.__bovineUtterance = utt;
      window.__bovineSpeaking = true;
      updateTtsUi(true);
      setStatus(t.speaking, 'speaking');

      const finish = () => {
        if (window.__bovineUtterance === utt) {
          window.__bovineSpeaking = false;
          window.__bovineUtterance = null;
        }
        updateTtsUi(false);
        if (!isListening && isAlive) setStatus('', 'idle');
      };
      utt.onend = finish;
      utt.onerror = finish;
      window.speechSynthesis.speak(utt);
    }, 35);
  };

  const submitChatQuery = (rawText, fromVoice) => {
    const text = (rawText || '').trim();
    if (!text) return false;
    inputEl.value = '';
    setStatus('', 'idle');
    const id = String(Date.now()) + '-' + Math.random().toString(36).slice(2, 7);
    setTriggerValue('chat_submit', JSON.stringify({ id, text, via_voice: Boolean(fromVoice) }));
    return true;
  };

  updateMicUi(false);
  if (!SpeechRec) {
    micBtn.disabled = true;
    micBtn.setAttribute('title', t.unsupportedStt);
  }
  if (!hasTts) {
    ttsBtn.disabled = true;
  } else {
    updateTtsUi(Boolean(window.__bovineSpeaking));
    if (window.__bovineSpeaking) setStatus(t.speaking, 'speaking');
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    if (isListening && activeRec) {
      updateMicUi(false);
      try { activeRec.stop(); } catch {}
    }
    const val = (inputEl.value || '').trim();
    if (!val) {
      inputEl.focus();
      return;
    }
    submitChatQuery(val, false);
  }, { signal });

  ttsBtn.addEventListener('click', () => {
    if (!hasTts) return;
    if (window.__bovineSpeaking || window.speechSynthesis.speaking) {
      stopSpeaking();
    } else {
      speakText(speechText);
    }
  }, { signal });

  micBtn.addEventListener('click', () => {
    if (!SpeechRec) {
      setStatus(t.unsupportedStt, 'error');
      return;
    }

    if (isListening && activeRec) {
      updateMicUi(false);
      try { activeRec.stop(); } catch {}
      if (latestTranscript.trim() && !submittedThisSession) {
        submittedThisSession = true;
        submitChatQuery(latestTranscript, true);
      }
      return;
    }

    stopSpeaking();
    latestTranscript = '';
    submittedThisSession = false;

    const rec = new SpeechRec();
    rec.lang = speechLang;
    rec.interimResults = true;
    rec.continuous = false;
    rec.maxAlternatives = 1;
    activeRec = rec;

    rec.onstart = () => {
      updateMicUi(true);
      setStatus('', 'idle');
      inputEl.focus();
    };

    rec.onresult = (event) => {
      let interim = '';
      let finalChunk = '';
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const chunk = event.results[i][0] ? event.results[i][0].transcript : '';
        if (event.results[i].isFinal) {
          finalChunk += chunk;
        } else {
          interim += chunk;
        }
      }
      if (finalChunk.trim()) {
        latestTranscript = finalChunk.trim();
        inputEl.value = latestTranscript;
        updateMicUi(false);
        if (!submittedThisSession) {
          submittedThisSession = true;
          const sendText = latestTranscript;
          latestTranscript = '';
          submitChatQuery(sendText, true);
        }
        try { rec.stop(); } catch {}
      } else if (interim.trim()) {
        latestTranscript = interim.trim();
        inputEl.value = latestTranscript;
      }
    };

    rec.onerror = (event) => {
      updateMicUi(false);
      const code = event && event.error ? event.error : '';
      if (code === 'not-allowed' || code === 'service-not-allowed') {
        setStatus(t.errPerm, 'error');
      } else if (code === 'no-speech') {
        setStatus(t.errNoSpeech, 'error');
      } else if (code === 'audio-capture') {
        setStatus(t.errAudio, 'error');
      } else if (code === 'network') {
        setStatus(t.errNetwork, 'error');
      } else if (code !== 'aborted') {
        setStatus(t.errGeneric, 'error');
      }
    };

    rec.onend = () => {
      updateMicUi(false);
      if (latestTranscript.trim() && !submittedThisSession) {
        submittedThisSession = true;
        submitChatQuery(latestTranscript, true);
      }
    };

    try {
      rec.start();
    } catch {
      updateMicUi(false);
      setStatus(t.errGeneric, 'error');
    }
  }, { signal });

  if (
    hasTts &&
    speakNonce > 0 &&
    speechText &&
    window.__bovineLastSpeakNonce !== speakNonce &&
    viaVoice
  ) {
    window.__bovineLastSpeakNonce = speakNonce;
    speakText(speechText);
  }

  const cleanup = () => {
    isAlive = false;
    controller.abort();
    if (activeRec) {
      try { activeRec.abort(); } catch {}
      activeRec = null;
    }
    if (parentElement.__bovineCleanup === cleanup) {
      parentElement.__bovineCleanup = null;
    }
  };
  parentElement.__bovineCleanup = cleanup;
  return cleanup;
}
"""

_VOICE_ASSISTANT_COMPONENT = st.components.v2.component(
    "bovine_voice_assistant",
    html=_VOICE_ASSISTANT_HTML,
    css=_VOICE_ASSISTANT_CSS,
    js=_VOICE_ASSISTANT_JS,
    isolate_styles=True,
)

# ==========================================
# 1. KNOWLEDGE BASE WITH KANNADA SUPPORT
# ==========================================
FAQS = [
    {
        "id": "symptoms",
        "keywords": [
            "symptom", "symptoms", "sign", "signs", "skin nodule", "skin nodules", "nodule", "nodules",
            "fever", "lump", "lumps", "lesion", "lesions", "discharge", "salivation", "swelling", "temperature",
            "clinical signs", "ರೋಗಲಕ್ಷಣಗಳು", "ಗಂಟುಗಳು", "ಜ್ವರ", "ಲಕ್ಷಣಗಳು", "ಗಂಟು", "ಗುಳ್ಳೆ", "ಕಣ್ಣೀರು",
            "lakshana", "lakshanagalu", "gantu", "jvara", "लक्षण", "गांठें", "बुखार"
        ],
        "answer_en": """
**Common symptoms of Lumpy Skin Disease (LSD) include:**
- **High Fever:** Sudden body temperature rise exceeding 40°C–41.5°C (104°F–106.7°F).
- **Firm Skin Nodules:** Round, circumscribed cutaneous nodules (2 to 5 cm in diameter) over the head, neck, udder, scrotum, and limbs.
- **Swelling of Lymph Nodes:** Pronounced enlargement of superficial prescapular and precrural lymph nodes.
- **Reduced Appetite & Depression:** Reluctance to graze or feed.
- **Reduced Milk Production:** Sharp, acute drop in daily dairy yield.
- **Nasal & Eye Discharge:** Mucopurulent nasal discharges, lacrimation (teary eyes), and excessive salivation.

*Contact a veterinarian or call emergency helpline 1962 if you notice these symptoms.*
        """,
        "answer_kn": """
🌡️ **ಚರ್ಮ ಗಂಟು ರೋಗದ (LSD) ಪ್ರಮುಖ ಲಕ್ಷಣಗಳು:**
- **ತೀವ್ರ ಜ್ವರ:** ಹಸುವಿನ ದೇಹದ ಉಷ್ಣತೆ 104°F ನಿಂದ 106.7°F (40°C–41.5°C) ವರೆಗೆ ಏರುತ್ತದೆ.
- **ಚರ್ಮದ ಮೇಲೆ ಗಂಟುಗಳು:** ತಲೆ, ಕುತ್ತಿಗೆ, ಕೆಚ್ಚಲು ಮತ್ತು ಕಾಲುಗಳ ಮೇಲೆ 2 ರಿಂದ 5 ಸೆಂ.ಮೀ ವ್ಯಾಸದ ಗಟ್ಟಿಯಾದ ದುಂಡಗಿನ ಗಂಟುಗಳು ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತವೆ.
- **ದುಗ್ಧರಸ ಗ್ರಂಥಿಗಳ ಊತ:** ಕುತ್ತಿಗೆ ಹಾಗೂ ಭುಜದ ಭಾಗದ ಗ್ರಂಥಿಗಳು ಗಣನೀಯವಾಗಿ ಊದಿಕೊಳ್ಳುತ್ತವೆ.
- **ಹಾಲಿನ ಇಳುವರಿ ಕುಸಿತ:** ಹಾಲಿನ ಪ್ರಮಾಣದಲ್ಲಿ ಹಠಾತ್ ಹಾಗೂ ತೀವ್ರ ಕುಸಿತ ಉಂಟಾಗುತ್ತದೆ.
- **ಜೊಲ್ಲು ಮತ್ತು ಕಣ್ಣೀರು ಸುರಿಸುವುದು:** ಕಣ್ಣುಗಳಿಂದ ನೀರು ಬರುವುದು ಮತ್ತು ಬಾಯಿಯಿಂದ ದಟ್ಟವಾದ ಜೊಲ್ಲು ಸುರಿಯುತ್ತದೆ.
- **ಆಹಾರ ಸೇವಿಸದಿರುವುದು:** ಹಸು ಮೇವು ತಿನ್ನಲು ನಿರಾಕರಿಸುತ್ತದೆ ಮತ್ತು ಸುಸ್ತಾಗಿ ಮಲಗುತ್ತದೆ.

*ಈ ಲಕ್ಷಣಗಳು ಕಂಡುಬಂದಲ್ಲಿ ತಕ್ಷಣವೇ 24x7 ತುರ್ತು ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್ ಸಹಾಯವಾಣಿ **1962** ಗೆ ಕರೆ ಮಾಡಿ.*
        """,
        "answer_hi": """
🌡️ **लंपी स्किन डिजीज (LSD) के मुख्य लक्षण:**
- **तेज बुखार:** गाय के शरीर का तापमान अचानक 40°C–41.5°C (104°F–106.7°F) तक बढ़ जाता है।
- **त्वचा पर गांठें:** सिर, गर्दन, थन और पैरों पर 2–5 सेमी आकार की गोल, सख्त गांठें निकल आती हैं।
- **लिम्फ नोड्स में सूजन और दूध में कमी:** गर्दन की ग्रंथियां सूज जाती हैं, भूख घटती है और दूध उत्पादन तेजी से गिरता है।
- **सहायता:** लक्षण दिखते ही तुरंत **1962** पर पशु एम्बुलेंस बुलाएं।
        """
    },
    {
        "id": "spread",
        "keywords": [
            "spread", "transmission", "transmit", "how transmitted", "how it spreads", "vectors", 
            "vector", "insects", "mosquitoes", "mosquito", "flies", "fly", "ticks", "tick",
            "stomoxys", "ಹರಡುವಿಕೆ", "ವಾಹಕಗಳು", "ನೊಣ", "ಸೊಳ್ಳೆ", "ಪ್ರಸರಣ", "ಉಣ್ಣೆ", "ಹೇಗೆ ಹರಡುತ್ತದೆ",
            "haraduvike", "vahaka", "nona", "solle", "unne", "प्रसार", "कैसे फैलता है", "मक्खी", "मच्छर"
        ],
        "answer_en": """
**LSD can spread through:**
- **Blood-Feeding Insect Vectors (Primary):**
  - Stable biting flies (*Stomoxys calcitrans*) (~52% transmission contribution).
  - Mosquitoes (*Aedes aegypti*, *Culex* species) (~28%).
  - Hard ticks (*Rhipicephalus appendiculatus*, *Amblyomma*) (~14%).
- **Direct & Indirect Contact:**
  - Ingestion of saliva-contaminated feed or shared water troughs.
  - Iatrogenic transmission via reused veterinary hypodermic needles.
  - Milk suckling by calves from infected cows.

*Vector control and strict farm biosecurity are vital to arrest transmission.*
        """,
        "answer_kn": """
🦟 **ಚರ್ಮ ಗಂಟು ರೋಗ ಹರಡುವ ವಿಧಾನಗಳು ಮತ್ತು ವಾಹಕಗಳು:**
- **ಕೀಟ ವಾಹಕಗಳ ಮೂಲಕ (ಶೇ. 90 ಕ್ಕೂ ಹೆಚ್ಚು):**
  - **ಕಚ್ಚುವ ನೊಣಗಳು (*Stomoxys*):** ರೋಗ ಹರಡುವಿಕೆಯಲ್ಲಿ ಶೇ. 52 ರಷ್ಟು ಪ್ರಮುಖ ಪಾತ್ರ ವಹಿಸುತ್ತವೆ.
  - **ಸೊಳ್ಳೆಗಳು (*Aedes* / *Culex*):** ಸುಮಾರು ಶೇ. 28 ರಷ್ಟು ಹರಡುವಿಕೆಗೆ ಕಾರಣ.
  - **ಉಣ್ಣೆಗಳು (*Ticks*):** ಶೇ. 14 ರಷ್ಟು ಯಾಂತ್ರಿಕವಾಗಿ ಹರಡುತ್ತವೆ.
- **ನೇರ ಸಂಪರ್ಕ ಮತ್ತು ಇತರ ಮೂಲಗಳು:**
  - ಜೊಲ್ಲು ಅಥವಾ ಕೀವು ಸೋಂಕಿತವಾದ ಮೇವು ಮತ್ತು ಹಂಚಿಕೆಯ ಕುಡಿಯುವ ನೀರಿನ ತೊಟ್ಟಿಗಳು.
  - ಒಂದೇ ಇಂಜೆಕ್ಷನ್ ಸೂಜಿಯನ್ನು ಹಲವು ಹಸುಗಳಿಗೆ ಮರುಬಳಕೆ ಮಾಡುವುದರಿಂದ.
  - ಸೋಂಕಿತ ಹಸುವಿನ ಹಾಲನ್ನು ಕರು ಕುಡಿಯುವುದರಿಂದ.

*ಕೊಟ್ಟಿಗೆಯಲ್ಲಿ ನೊಣ ಮತ್ತು ಸೊಳ್ಳೆಗಳನ್ನು ನಿಯಂತ್ರಿಸುವುದು ರೋಗ ತಡೆಗಟ್ಟಲು ಅತ್ಯಂತ ಮುಖ್ಯ.*
        """,
        "answer_hi": """
🦟 **LSD कैसे फैलता है (प्रसार एवं वाहक):**
- **काटने वाले कीट (मुख्य कारण):** स्टेबल फ्लाई (52%), मच्छर (28%) और टिक्स/किलनी (14%) यांत्रिक रूप से वायरस फैलाते हैं।
- **अन्य माध्यम:** लार से दूषित चारा-पानी, संक्रमित सुई का दोबारा उपयोग और बीमार गाय का कच्चा दूध।
        """
    },
    {
        "id": "prevention",
        "keywords": [
            "prevention", "prevent", "control", "protect cattle", "biosecurity", "hygiene", 
            "disinfection", "quarantine", "ನಿಯಂತ್ರಣ", "ತಡೆಗಟ್ಟುವುದು", "ರಕ್ಷಣೆ", "ತಡೆಗಟ್ಟುವಿಕೆ", "ಸ್ವಚ್ಛತೆ", "ಕ್ವಾರಂಟೈನ್",
            "thadegattuvike", "rakshane", "swachhate", "quarantine", "रोकथाम", "बचाव", "सुरक्षा"
        ],
        "answer_en": """
**Prevention and Biosecurity Measures:**
1. **Quarantine:** Immediately isolate newly arrived or suspected cattle for a minimum of 28 to 42 days.
2. **Vector Repellents:** Spray animal sheds and dung heaps with synthetic pyrethroids (Cypermethrin, Deltamethrin 1%) or apply topical Neem oil.
3. **Movement Restrictions:** Halt livestock transit, cattle fairs, and inter-herd movement from infected outbreak zones.
4. **Shed Hygiene:** Disinfect cattle housing daily with 2% sodium hydroxide (caustic soda), 2% Virkon, or 2% sodium hypochlorite.
5. **Sterile Needles:** Always use single-use sterile hypodermic needles for every animal.
6. **Prompt Reporting:** Call the 24x7 livestock emergency hotline **1962** upon observing cutaneous lumps.
        """,
        "answer_kn": """
🛡️ **ಚರ್ಮ ಗಂಟು ರೋಗ ತಡೆಗಟ್ಟುವ ಮತ್ತು ರಕ್ಷಣಾ ಕ್ರಮಗಳು:**
1. **ಪ್ರತ್ಯೇಕತೆ (ಕ್ವಾರಂಟೈನ್):** ಹೊಸದಾಗಿ ಖರೀದಿಸಿದ ಅಥವಾ ಸೋಂಕಿನ ಲಕ್ಷಣವಿರುವ ಹಸುಗಳನ್ನು ಮುಖ್ಯ ಹಿಂಡಿನಿಂದ ಕನಿಷ್ಠ 25 ಮೀಟರ್ ದೂರದಲ್ಲಿ 28 ರಿಂದ 42 ದಿನಗಳ ಕಾಲ ಪ್ರತ್ಯೇಕವಾಗಿಡಿ.
2. **ಕೀಟನಾಶಕ ಸಿಂಪಡಣೆ:** ಕೊಟ್ಟಿಗೆ ಮತ್ತು ಸಗಣಿ ಗುಂಡಿಗಳಿಗೆ ಡೆಲ್ಟಾಮೆಥ್ರಿನ್ 1% ಅಥವಾ ಸೈಪರ್‌ಮೆಥ್ರಿನ್ ಸಿಂಪಡಿಸಿ; ಹಸುಗಳ ಮೈಗೆ ಬೇವಿನ ಎಣ್ಣೆ ಹಚ್ಚಿ.
3. **ಸಾರಿಗೆ ನಿಷೇಧ:** ಸೋಂಕು ಇರುವ ಪ್ರದೇಶಗಳಿಂದ ಜಾನುವಾರು ಸಾಗಾಣಿಕೆ ಮತ್ತು ಜಾತ್ರೆಗಳನ್ನು ಸಂಪೂರ್ಣವಾಗಿ ನಿಲ್ಲಿಸಿ.
4. **ಕೊಟ್ಟಿಗೆಯ ನೈರ್ಮಲ್ಯ:** ಪ್ರತಿದಿನ 2% ಸೋಡಿಯಂ ಹೈಪೋಕ್ಲೋರೈಟ್ ಅಥವಾ 2% ಕಾಸ್ಟಿಕ್ ಸೋಡಾ ದ್ರಾವಣದಿಂದ ಕೊಟ್ಟಿಗೆಯ ನೆಲ ತೊಳೆಯಿರಿ.
5. **ಪ್ರತ್ಯೇಕ ಸೂಜಿಗಳು:** ಎಂದಿಗೂ ಒಂದು ಹಸುವಿಗೆ ಬಳಸಿದ ಇಂಜೆಕ್ಷನ್ ಸೂಜಿಯನ್ನು ಇನ್ನೊಂದು ಹಸುವಿಗೆ ಬಳಸಬೇಡಿ.
6. **ಸಹಾಯವಾಣಿ:** ರೋಗದ ಲಕ್ಷಣ ಕಂಡ ತಕ್ಷಣ ಉಚಿತ ತುರ್ತು ಸಹಾಯವಾಣಿ **1962** ಗೆ ಮಾಹಿತಿ ನೀಡಿ.
        """,
        "answer_hi": """
🛡️ **रोकथाम एवं जैव-सुरक्षा उपाय:**
1. **क्वारंटाइन:** नए या संदिग्ध मवेशी को कम से कम 28–42 दिनों तक अलग रखें।
2. **कीट नियंत्रण:** शेड में डेल्टामेथ्रिन/साइपरमेथ्रिन स्प्रे करें और मवेशियों पर नीम तेल लगाएं।
3. **स्वच्छता व सुई:** शेड को 2% सोडियम हाइपोक्लोराइट से साफ करें और हमेशा नई स्टेराइल सुई का उपयोग करें।
        """
    },
    {
        "id": "vaccine",
        "keywords": [
            "vaccine", "vaccination", "vaccinate", "goat pox", "lumpy-provacind", "neethling", 
            "shield", "ಲಸಿಕೆ", "ವ್ಯಾಕ್ಸಿನೇಷನ್", "ಲಸಿಕೆಗಳು", "ಗೋಟ್‌ಪಾಕ್ಸ್", "ಲಂಪಿ-ಪ್ರೊವ್ಯಾಕ್",
            "lasike", "lasikegalu", "goatpox", "टीका", "टीकाकरण", "वैक्सीन"
        ],
        "answer_en": """
**Vaccination Protocol:**
- **Homologous Live Attenuated Vaccine:** *Lumpi-ProVacInd* (developed by ICAR-NRCE/IVRI) or Neethling strain vaccine provides homologous, long-lasting immunity.
- **Heterologous Goat Pox Vaccine:** Uttarkashi / Romanian strain goat pox vaccine at 10x dosage is officially authorized by the Department of Animal Husbandry & Dairying (DAHD) across India.
- **Ring Vaccination:** Vaccinate all healthy cattle within a 5 km to 10 km containment perimeter around active infection clusters.
- **Calves:** Vaccinate calves aged 3 to 4 months; annual booster revaccination is recommended.
        """,
        "answer_kn": """
💉 **ಚರ್ಮ ಗಂಟು ರೋಗದ ಲಸಿಕೆ ಶಿಫಾರಸುಗಳು:**
- **ಗೋಟ್ ಪಾಕ್ಸ್ ಲಸಿಕೆ (Goat Pox Vaccine):** ಭಾರತ ಸರ್ಕಾರ ಹಾಗೂ ಕರ್ನಾಟಕ ಪಶುಸಂಗೋಪನಾ ಇಲಾಖೆಯು ಗೋಟ್ ಪಾಕ್ಸ್ ಲಸಿಕೆಯನ್ನು (ಉತ್ತರಕಾಶಿ ಸ್ಟ್ರೈನ್) 10 ಪಟ್ಟು ಡೋಸ್‌ನಲ್ಲಿ ಹಸುಗಳಿಗೆ ನೀಡಲು ಅಧಿಕೃತಗೊಳಿಸಿದೆ.
- **ಲುಂಪಿ-ಪ್ರೊವ್ಯಾಕ್‌ಇಂಡ್ (Lumpi-ProVacInd):** ಐಸಿಎಆರ್ (ICAR-NRCE/IVRI) ಅಭಿವೃದ್ಧಿಪಡಿಸಿದ ಸ್ಥಳೀಯ ಹೋಮೋಲೋಗಸ್ ಲಸಿಕೆ ಸಂಪೂರ್ಣ ರಕ್ಷಣೆ ನೀಡುತ್ತದೆ.
- **ರಿಂಗ್ ವ್ಯಾಕ್ಸಿನೇಷನ್ (Ring Vaccination):** ಸೋಂಕು ಪತ್ತೆಯಾದ ಸ್ಥಳದ ಸುತ್ತಲಿನ 5 ರಿಂದ 10 ಕಿ.ಮೀ ವ್ಯಾಪ್ತಿಯಲ್ಲಿರುವ ಎಲ್ಲಾ ಆರೋಗ್ಯವಂತ ಹಸುಗಳಿಗೆ ತಕ್ಷಣ ಲಸಿಕೆ ಹಾಕಬೇಕು.
- **ಕರುಗಳಿಗೆ ಲಸಿಕೆ:** 3–4 ತಿಂಗಳ ವಯಸ್ಸಿನ ಕರುಗಳಿಗೆ ಲಸಿಕೆ ನೀಡಿ, ವಾರ್ಷಿಕ ಬೂಸ್ಟರ್ ಡೋಸ್ ಮುಂದುವರಿಸಿ.
        """,
        "answer_hi": """
💉 **टीकाकरण प्रोटोकॉल:**
- **Lumpi-ProVacInd (स्वदेशी वैक्सीन):** ICAR द्वारा विकसित होमोलोगस वैक्सीन लंबी सुरक्षा प्रदान करती है।
- **गोट पॉक्स वैक्सीन (Goat Pox):** DAHD द्वारा 10x डोज़ में गोवंश के लिए अधिकृत।
- **रिंग वैक्सीनेशन:** सक्रिय संक्रमण के 5–10 किमी के दायरे में सभी स्वस्थ मवेशियों व 3–4 महीने के बछड़ों को टीका लगवाएं।
        """
    },
    {
        "id": "what_is_lsd",
        "keywords": [
            "what is lsd", "lumpy skin disease", "lumpy disease", "lumpy skin", "lsd", "about lsd",
            "cause of lsd", "etiology", "capripoxvirus", "neethling virus",
            "ಎಲ್ಎಸ್ಡಿ ಎಂದರೇನು", "ಚರ್ಮ ಗಂಟು ರೋಗ", "ಲಂಪಿ ರೋಗ", "ಏನಿದು ಲಂಪಿ",
            "lsd endarenu", "lumpy roga", "लंपी क्या है", "लंपी त्वचा रोग", "लंपी रोग"
        ],
        "answer_en": """
**What is Lumpy Skin Disease (LSD)?**
- **Etiology:** LSD is an acute to subacute contagious viral dermatosis affecting cattle and water buffaloes.
- **Pathogen:** Caused by the **Lumpy Skin Disease Virus (LSDV)**, a double-stranded DNA virus belonging to the *Capripoxvirus* genus within the *Poxviridae* family.
- **Economic Impact:** Characterized by severe economic devastation including abrupt milk yield cessation, permanent hide/leather downgrading, deep necrotic cutaneous sitfasts, emaciation, and abortion in pregnant cows.
- **Zoonotic Risk:** LSD is **NOT zoonotic** — it cannot transmit to humans.
        """,
        "answer_kn": """
🐄 **ಚರ್ಮ ಗಂಟು ರೋಗ (Lumpy Skin Disease - LSD) ಎಂದರೇನು?**
- **ರೋಗದ ಸ್ವರೂಪ:** ಇದು ಹಸು ಮತ್ತು ಎಮ್ಮೆಗಳಲ್ಲಿ ವೇಗವಾಗಿ ಹರಡುವ ತೀವ್ರ ಸಾಂಕ್ರಾಮಿಕ ವೈರಲ್ ಚರ್ಮ ರೋಗವಾಗಿದೆ.
- **ಕಾರಣ:** ಇದು ಪಾಕ್ಸ್‌ವಿರಿಡೆ (Poxviridae) ಕುಟುಂಬದ **ಕ್ಯಾಪ್ರಿಪಾಕ್ಸ್ ವೈರಸ್ (Capripoxvirus)** ನಿಂದ ಉಂಟಾಗುತ್ತದೆ.
- **ರೈತರಿಗೆ ಆಗುವ ನಷ್ಟ:** ಹಾಲಿನ ಇಳುವರಿಯಲ್ಲಿ ಶೇ. 50-80% ಹಠಾತ್ ಕುಸಿತ, ಗರ್ಭಪಾತ, ಎತ್ತುಗಳಲ್ಲಿ ಕೆಲಸ ಮಾಡುವ ಶಕ್ತಿ ನಷ್ಟ ಮತ್ತು ಚರ್ಮದ ಮೇಲೆ ಆಳವಾದ ಗಾಯಗಳು ಉಂಟಾಗುತ್ತವೆ.
- **ಮನುಷ್ಯರಿಗೆ ಹರಡುವುದೇ?:** **ಇಲ್ಲ!** ಈ ರೋಗವು ಜೂನೋಟಿಕ್ ಅಲ್ಲ, ಅಂದರೆ ಇದು ಹಸುಗಳಿಂದ ಮನುಷ್ಯರಿಗೆ ಎಂದಿಗೂ ಹರಡುವುದಿಲ್ಲ.
        """,
        "answer_hi": """
🐄 **लंपी स्किन डिजीज (LSD) क्या है?**
- यह **कैप्रिपॉक्स वायरस (Capripoxvirus)** के कारण गायों और भैंसों में होने वाला संक्रामक वायरल चर्म रोग है।
- इससे दूध उत्पादन में भारी गिरावट और त्वचा पर गहरे घाव होते हैं, लेकिन यह **इंसानों में नहीं फैलता**।
        """
    },
    {
        "id": "ai_system",
        "keywords": [
            "how ai works", "how does ai work", "ai", "model", "cnn", "classifier",
            "mobilenetv2", "gradcam", "grad-cam", "deep learning",
            "accuracy", "detection system", "quantization", "tflite", "onnx", "edge ai",
            "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ", "ಎಐ ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ", "ಮಾಡಲ್", "ನಿಖರತೆ", "ಗ್ರಾಡ್-ಕ್ಯಾಮ್",
            "ai hege kelasa maduttade", "nikharate", "एआई कैसे काम करता है", "मॉडल"
        ],
        "answer_en": """
**Our Deep Learning Diagnostic Architecture:**
- **Core Neural Backbone:** Transfer learning on **MobileNetV2**, achieving **94.16% test accuracy** and low cross-entropy test loss (**0.1671**).
- **Explainable AI (Grad-CAM):** Gradient-weighted Class Activation Mapping computes gradients relative to final convolutional layers (`out_relu`), overlaying heatmaps to highlight exact nodular dermis lesions.
- **Edge AI Model Quantization:** Compressed using TensorFlow Lite INT8 quantization from 22.0 MB down to **2.73 MB** (87.6% size reduction), enabling instant **5.5 ms** CPU inference completely offline on field tablets.
- **ONNX Runtime Support:** 9.76 MB cross-platform runtime for instant field edge triage.
        """,
        "answer_kn": """
🤖 **ನಮ್ಮ AI ರೋಗಪತ್ತೆ ವ್ಯವಸ್ಥೆಯು ಹೇಗೆ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತದೆ?**
- **ಆಳ ಕಲಿಕೆಯ ಮಾದರಿ (MobileNetV2):** ಈ ವ್ಯವಸ್ಥೆಯು ಹಸುವಿನ ಚರ್ಮದ ಫೋಟೋವನ್ನು ವಿಶ್ಲೇಷಿಸಿ **ಶೇ. 94.16% ರಷ್ಟು ಗರಿಷ್ಠ ನಿಖರತೆಯೊಂದಿಗೆ** ರೋಗ ಪತ್ತೆಹಚ್ಚುತ್ತದೆ.
- **ಗ್ರಾಡ್-ಕ್ಯಾಮ್ (Grad-CAM Explainable AI):** ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆಯು ಚರ್ಮದ ಯಾವ ಭಾಗದಲ್ಲಿ ಗಂಟುಗಳಿವೆ ಎಂಬುದನ್ನು ನೇರವಾಗಿ ಶಾಖ ನಕ್ಷೆಯ (Heatmap) ರೂಪದಲ್ಲಿ ಬಣ್ಣಗಳಿಂದ ಗುರುತಿಸುತ್ತದೆ.
- **ಆಫ್‌ಲೈನ್ ಮೊಬೈಲ್ ಎಡ್ಜ್ (Edge AI):** 22 MB ಗಾತ್ರದ ಮಾದರಿಯನ್ನು ಕೇವಲ **2.73 MB** ಗೆ ಸಂಕುಚಿತಗೊಳಿಸಲಾಗಿದೆ (INT8 Quantization), ಇದರಿಂದ ಹಳ್ಳಿಗಳಲ್ಲಿ ಇಂಟರ್ನೆಟ್ ಇಲ್ಲದಿದ್ದರೂ ಕೇವಲ **5.5 ಮಿಲಿಸೆಕೆಂಡ್‌ನಲ್ಲಿ** ಫಲಿತಾಂಶ ಸಿಗುತ್ತದೆ.
- **ಪಿಡಿಎಫ್ ವರದಿ:** 1-ಕ್ಲಿಕ್‌ನಲ್ಲಿ ಪಶುವೈದ್ಯಕೀಯ ಪ್ರಮಾಣೀಕೃತ ರೋಗನಿರ್ಣಯ ವರದಿಯನ್ನು ಡೌನ್‌ಲೋಡ್ ಮಾಡಬಹುದು.
        """,
        "answer_hi": """
🤖 **हमारा AI पहचान सिस्टम कैसे काम करता है?**
- यह **MobileNetV2 (94.16% सटीकता)** और INT8 क्वांटाइज्ड **TFLite (2.73 MB)** मॉडल से बिना इंटरनेट के 5.5 ms में जांच करता है और **Grad-CAM हीटमैप** दिखाता है।
        """
    },
    {
        "id": "treatment",
        "keywords": [
            "treatment", "treat", "cure", "medicine", "drugs", "antibiotics", "supportive care",
            "meloxicam", "wound care", "iodine", "ಚಿಕಿತ್ಸೆ", "ಔಷಧಿ", "ಗುಣಪಡಿಸುವುದು", "ಇಲಾಜು", "ಆರೈಕೆ", "ಮದ್ದು",
            "chikitshe", "oushadhi", "ilaju", "aaraike", "इलाज", "उपचार", "दवा"
        ],
        "answer_en": """
**Clinical Supportive Treatment:**
*Note: Because LSD is viral, there is no direct antiviral drug. Therapy is supportive and symptomatic:*
1. **Antipyretics / Anti-inflammatory:** Administer Meloxicam (0.5 mg/kg body weight) or Flunixin meglumine to relieve fever and systemic pain.
2. **Secondary Bacterial Prevention:** Long-Acting Oxytetracycline (20 mg/kg deep IM) or Ceftiofur sodium for 3 to 5 days.
3. **Topical Wound Dressing:** Wash open ulcers with 1:1000 potassium permanganate solution; apply 5% Povidone-iodine ointment and fly-repellent sprays (Charminar / Topicure).
4. **Immune Boosters:** Parenteral Vitamin A, D3, E, Biotin, and Selenium to hasten epidermal re-epithelialization.
        """,
        "answer_kn": """
💊 **ಪಶುವೈದ್ಯಕೀಯ ಬೆಂಬಲ ಚಿಕಿತ್ಸೆ ಮತ್ತು ಮನೆಮದ್ದು:**
*ಗಮನಿಸಿ: ಇದು ವೈರಲ್ ರೋಗವಾದ್ದರಿಂದ ನೇರ ಆಂಟಿವೈರಲ್ ಔಷಧವಿಲ್ಲ. ರೋಗಲಕ್ಷಣಗಳ ಉಪಶಮನ ಚಿಕಿತ್ಸೆ ಮುಖ್ಯ:*
1. **ಜ್ವರ ಮತ್ತು ನೋವು ನಿವಾರಣೆ:** ಜ್ವರಕ್ಕೆ ಪಶುವೈದ್ಯರ ಸಲಹೆಯಂತೆ ಮೆಲೋಕ್ಸಿಕಾಮ್ (Meloxicam) ಅಥವಾ ಫ್ಲುನಿಕ್ಸಿನ್ ನೋವುನಿವಾರಕ ನೀಡಿ.
2. **ದ್ವಿತೀಯ ಬ್ಯಾಕ್ಟೀರಿಯಾ ಸೋಂಕು ತಡೆ:** ಗಾಯಗಳು ಕೊಳೆಯದಂತೆ ತಡೆಯಲು ಆಕ್ಸಿಟೆಟ್ರಾಸೈಕ್ಲಿನ್ (LA Oxytetracycline) ಆಂಟಿಬಯೋಟಿಕ್ ಚುಚ್ಚುಮದ್ದು.
3. **ಗಾಯಗಳ ಆರೈಕೆ:** ಪೊಟ್ಯಾಶಿಯಂ ಪರ್ಮಾಂಗನೇಟ್ (1:1000) ನೀರಿನಿಂದ ಗಾಯಗಳನ್ನು ತೊಳೆಯಿರಿ; ನಂತರ **ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್ 5%** ಮುಲಾಮು ಹಚ್ಚಿ.
4. **ನೊಣಗಳ ನಿವಾರಣೆ:** ಗಾಯಗಳಿಗೆ ನೊಣಗಳು ಕೂರದಂತೆ ಟಾಪಿಕೂರ್ (Topicure) ಸ್ಪ್ರೇ ಅಥವಾ ಬೇವಿನ ಎಣ್ಣೆ ಸಿಂಪಡಿಸಿ.
5. **ರೋಗನಿರೋಧಕ ಶಕ್ತಿ ಹೆಚ್ಚಳ:** ವಿಟಮಿನ್ ಎ, ಡಿ3, ಇ ಮತ್ತು ಸತು (Zinc) ಪೂರಕಗಳನ್ನು ಮೇವಿನೊಂದಿಗೆ ನೀಡಿ.
        """,
        "answer_hi": """
💊 **सहायक उपचार एवं देखभाल:**
- इसका कोई सीधा एंटीवायरल नहीं है, इसलिए लक्षणों का इलाज किया जाता है।
- बुखार के लिए **मेलोक्सिकैम (Meloxicam)**, संक्रमण रोकने के लिए पशु चिकित्सक की सलाह से एंटीबायोटिक (Oxytetracycline), और घावों पर **पोवीडोन आयोडीन 5%** व नीम स्प्रे लगाएं।
        """
    },
    {
        "id": "helpline",
        "keywords": [
            "helpline", "emergency", "phone number", "contact", "1962", "ambulance", "hospital",
            "ಸಹಾಯವಾಣಿ", "ತುರ್ತು", "ದೂರವಾಣಿ", "ಹೆಲ್ಪ್‌ಲೈನ್", "ಆಸ್ಪತ್ರೆ", "ನಂಬರ್", "೧೯೬೨",
            "sahaayavaani", "turtu", "aaspatre", "1962", "हेल्पलाइन", "आपातकालीन", "फोन नंबर", "अस्पताल"
        ],
        "answer_en": """
**Emergency Veterinary Helplines:**
- **National Toll-Free 24x7 Livestock Emergency Ambulance:** 📞 **1962** (Doorstep Mobile Veterinary Unit).
- **Karnataka Animal Husbandry Helpline:** 📞 **8277100200** / 1800-425-0012.
- **National Emergency Response Support:** 📞 **112**.
- *ನಿಮ್ಮ ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆ ಮತ್ತು ಮಾರ್ಗ ನಕ್ಷೆಗಾಗಿ ಮೇಲಿನ **'🏥 Nearest Veterinary Hospital'** ಟ್ಯಾಬ್ ಪರಿಶೀಲಿಸಿ.*
        """,
        "answer_hi": """
📞 **आपातकालीन पशु चिकित्सा हेल्पलाइन:**
- **राष्ट्रीय निःशुल्क 24x7 पशु एम्बुलेंस:** 📞 **1962**
- **कर्नाटक पशुपालन हेल्पलाइन:** 📞 **8277100200** / 1800-425-0012
        """
    },
    {
        "id": "milk_safety",
        "keywords": [
            "milk", "boil", "boiled", "dairy", "drinking milk", "butter", "curd", "ghee", "cheese", "udder",
            "milk yield", "production", "ಹಾಲು", "ಹಾಲಿನ", "ಕುಡಿಯಬಹುದೇ", "ಕುದಿಸಿದ ಹಾಲು", "haalu",
            "दूध", "पी सकते", "डेयरी"
        ],
        "answer_en": """
🥛 **Milk Safety & Dairy Guidance:**
- **Human Consumption:** Milk from LSD-affected cows is **NOT infectious to humans**, especially after thorough **boiling or pasteurization** (which completely inactivates *Capripoxvirus*).
- **Quality & Yield:** Expect a sharp temporary drop in milk yield during acute fever; keep milking gently using clean mastitis-prevention hygiene.
- **Calves:** Avoid feeding raw unboiled milk from clinically ill cows to healthy newborn calves unless heat-treated; discard milk with active blood, pus, or drug residues during antibiotic therapy.
        """,
        "answer_kn": """
🥛 **ಹಾಲಿನ ಸುರಕ್ಷತೆ ಮತ್ತು ಹೈನುಗಾರಿಕೆ ಮಾಹಿತಿ:**
- **ಮನುಷ್ಯರಿಗೆ ಸುರಕ್ಷತೆ:** LSD ಸೋಂಕಿತ ಹಸುವಿನ ಹಾಲು ಮನುಷ್ಯರಿಗೆ ರೋಗ ಹರಡುವುದಿಲ್ಲ; ಹಾಲನ್ನು **ಚೆನ್ನಾಗಿ ಕುದಿಸಿ (Boiling/Pasteurization)** ಬಳಸುವುದು ಸಂಪೂರ್ಣ ಸುರಕ್ಷಿತ.
- **ಆಂಟಿಬಯೋಟಿಕ್ ಅವಧಿ:** ಹಸುವಿಗೆ ಚಿಕಿತ್ಸೆ (Antibiotics/Meloxicam) ನೀಡುತ್ತಿರುವಾಗ ಪಶುವೈದ್ಯರು ತಿಳಿಸಿದ ಹಿಂಪಡೆಯುವ ಅವಧಿ (Withdrawal period) ಮುಗಿಯುವವರೆಗೆ ಆ ಹಾಲನ್ನು ಬಳಸಬೇಡಿ.
- **ಕರುಗಳಿಗೆ ಎಚ್ಚರಿಕೆ:** ಸೋಂಕಿತ ಹಸುವಿನ ಕುದಿಸದ ಹಾಲನ್ನು ಆರೋಗ್ಯವಂತ ಕರುಗಳಿಗೆ ನೀಡಬೇಡಿ.
        """,
        "answer_hi": """
🥛 **दूध की सुरक्षा और डेयरी मार्गदर्शन:**
- **इंसानों के लिए सुरक्षा:** LSD से प्रभावित गाय का दूध इंसानों को संक्रमित नहीं करता। अच्छी तरह **उबालने या पाश्चुरीकरण** के बाद वायरस पूरी तरह निष्क्रिय हो जाता है।
- **दवा अवधि में सावधानी:** यदि गाय को एंटीबायोटिक दवाइयां चल रही हों, तो पशु चिकित्सक द्वारा बताए गए विड्रॉल पीरियड तक दूध का उपयोग न करें।
        """
    },
    {
        "id": "human_safety",
        "keywords": [
            "human", "humans", "person", "people", "zoonotic", "man", "woman", "farmer", "family", "child",
            "catch lsd", "transmit to humans", "dangerous to humans", "ಮನುಷ್ಯರಿಗೆ", "ಮನುಷ್ಯ", "ಹರಡುತ್ತದೆಯೇ",
            "इंसान", "मनुष्य", "खतरा"
        ],
        "answer_en": """
👨‍🌾 **Is LSD Contagious to Humans?**
- **No — Not Zoonotic:** Lumpy Skin Disease Virus strictly affects **cattle and water buffaloes**. Humans **cannot** contract LSD from touching cattle, drinking boiled milk, or working in sheds.
- **Photo Validation Note:** Because our clinical AI model exclusively detects bovine Lumpy Skin Disease, non-cattle photos (humans, dogs, cats, objects) are automatically flagged as invalid inputs by the offline Cow Species Gate.
        """,
        "answer_kn": """
👨‍🌾 **ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಮನುಷ್ಯರಿಗೆ ಹರಡುತ್ತದೆಯೇ?**
- **ಇಲ್ಲ (Not Zoonotic):** LSD ವೈರಸ್ ಕೇವಲ **ಹಸು ಮತ್ತು ಎಮ್ಮೆಗಳಿಗೆ** ಮಾತ್ರ ತಗುಲುತ್ತದೆ. ಹಸುಗಳನ್ನು ಮುಟ್ಟುವುದರಿಂದ ಅಥವಾ ಕೊಟ್ಟಿಗೆಯಲ್ಲಿ ಕೆಲಸ ಮಾಡುವುದರಿಂದ ಮನುಷ್ಯರಿಗೆ ಈ ರೋಗ ಬರುವುದಿಲ್ಲ.
- **ಫೋಟೋ ಎಚ್ಚರಿಕೆ:** ನಮ್ಮ AI ವ್ಯವಸ್ಥೆಯು ಕೇವಲ ಹಸುವಿನ ಚರ್ಮವನ್ನು ಪರೀಕ್ಷಿಸಲು ವಿನ್ಯಾಸಗೊಳಿಸಲಾಗಿರುವುದರಿಂದ ಮನುಷ್ಯರ ಅಥವಾ ಇತರ ಪ್ರಾಣಿಗಳ ಫೋಟೋಗಳನ್ನು ಅಮಾನ್ಯಗೊಳಿಸುತ್ತದೆ.
        """,
        "answer_hi": """
👨‍🌾 **क्या लंपी स्किन डिजीज इंसानों में फैलती है?**
- **नहीं (गैर-ज़ूनोटिक):** यह वायरस केवल **गायों और भैंसों** को प्रभावित करता है। इंसानों को संक्रमित मवेशी को छूने या देखभाल करने से यह रोग नहीं होता।
        """
    },
    {
        "id": "recovery_prognosis",
        "keywords": [
            "recover", "recovery", "duration", "how long", "days", "weeks", "timeline", "mortality", "death",
            "fatal", "die", "survive", "survival", "scar", "scars", "prognosis",
            "ಗುಣಮುಖ", "ಎಷ್ಟು ದಿನ", "ಸಾವು", "ವಾರ", "ठीक", "कितने दिन", "मृत्यु"
        ],
        "answer_en": """
⏳ **Recovery Timeline & Prognosis:**
- **Duration:** Mild cattle usually recover within **2 to 3 weeks**; severe dermal necrosis ("sitfasts") and deep ulcer healing take **4 to 6 weeks** (or up to 2–3 months for full coat restoration).
- **Mortality vs. Morbidity:** Herd morbidity averages **10%–20%**, while mortality typically stays low at **1%–5%** when treated promptly with hydration, NSAIDs, and secondary infection care.
- **Aftercare:** Isolate convalescent cattle at least **28 days** after skin lesions scab over.
        """,
        "answer_kn": """
⏳ **ರೋಗ ಗುಣಮುಖವಾಗುವ ಅವಧಿ ಮತ್ತು ಮುನ್ನರಿವು:**
- **ಅವಧಿ:** ಸೌಮ್ಯ ಪ್ರಕರಣಗಳು **2 ರಿಂದ 3 ವಾರಗಳಲ್ಲಿ** ಚೇತರಿಸಿಕೊಳ್ಳುತ್ತವೆ; ಆಳವಾದ ಚರ್ಮದ ಗಾಯಗಳು ಗುಣವಾಗಲು **4 ರಿಂದ 6 ವಾರಗಳು** ಬೇಕಾಗುತ್ತದೆ.
- **ಮರಣ ಪ್ರಮಾಣ:** ಸಮಯಕ್ಕೆ ಸರಿಯಾಗಿ ಚಿಕಿತ್ಸೆ ಮತ್ತು ಆರೈಕೆ ನೀಡಿದರೆ ಮರಣ ಪ್ರಮಾಣ ತುಂಬಾ ಕಡಿಮೆ (**ಶೇ. 1%–5%** ಮಾತ್ರ).
- **ಪ್ರತ್ಯೇಕತೆ:** ಗಾಯಗಳು ಒಣಗಿದ ನಂತರವೂ ಕನಿಷ್ಠ **28 ದಿನಗಳವರೆಗೆ** ಇತರ ಹಸುಗಳಿಂದ ದೂರವಿಡಿ.
        """,
        "answer_hi": """
⏳ **रिकवरी समय और पूर्वानुमान:**
- **अवधि:** हल्के मामले **2 से 3 सप्ताह** में ठीक हो जाते हैं; गहरे घावों को भरने में **4 से 6 सप्ताह** लगते हैं।
- **मृत्यु दर:** समय पर देखभाल और दवाइयों से मृत्यु दर केवल **1%–5%** रहती है।
        """
    },
    {
        "id": "nutrition_care",
        "keywords": [
            "feed", "feeding", "food", "diet", "eat", "eating", "appetite", "fodder", "grass", "water",
            "jaggery", "nutrition", "vitamin", "mineral", "electrolyte",
            "ಆಹಾರ", "ಮೇವು", "ನೀರು", "ಬೆಲ್ಲ", "ಪೋಷಣೆ", "ತಿನ್ನುತ್ತಿಲ್ಲ", "चारा", "भोजन", "पानी"
        ],
        "answer_en": """
🌾 **Feeding & Nutritional Support for Infected Cattle:**
- **Soft Palatable Feed:** Mouth and throat lesions make dry straw painful — offer lush chopped **green fodder, soaked oilcake, wheat bran mash, and soft gruel**.
- **Hydration & Energy:** Keep clean lukewarm water always nearby supplemented with **electrolytes, Vitamin C, and jaggery** to fight fever dehydration.
- **Immunity Boost:** Add trace **mineral mixture + Zinc + Vitamin A/D3/E** daily to speed skin healing.
        """,
        "answer_kn": """
🌾 **ಸೋಂಕಿತ ಹಸುವಿಗೆ ಆಹಾರ ಮತ್ತು ಪೋಷಣೆ:**
- **ಮೃದುವಾದ ಮೇವು:** ಬಾಯಿ ಮತ್ತು ಗಂಟಲಿನ ಹುಣ್ಣಿನಿಂದಾಗಿ ಒಣ ಹುಲ್ಲು ತಿನ್ನಲು ಕಷ್ಟವಾಗುತ್ತದೆ; ಆದ್ದರಿಂದ ಕತ್ತರಿಸಿದ ಹಸಿರು ಮೇವು, ನೆನೆಸಿದ ಹಿಂಡಿ ಮತ್ತು ಬೂಸಾ ಗಂಜಿ ನೀಡಿ.
- **ನೀರು ಮತ್ತು ಶಕ್ತಿ:** ಶುದ್ಧ ಕುಡಿಯುವ ನೀರಿನಲ್ಲಿ **ಬೆಲ್ಲ ಮತ್ತು ಎಲೆಕ್ಟ್ರೋಲೈಟ್ಸ್** ಬೆರೆಸಿ ಕುಡಿಸಿ.
- **ಪೋಷಕಾಂಶಗಳು:** ಚರ್ಮ ಬೇಗ ಗುಣವಾಗಲು **ಖನಿಜ ಮಿಶ್ರಣ (Mineral Mixture) ಮತ್ತು ಸತು (Zinc)** ಪ್ರತಿದಿನ ನೀಡಿ.
        """,
        "answer_hi": """
🌾 **बीमार गाय के लिए आहार और पोषण:**
- **नरम आहार:** मुंह में छाले होने पर सूखा भूसा न दें; बारीक कटा **हरा चारा, भीगी खली और चोकर का दलिया** खिलाएं।
- **पानी व ऊर्जा:** साफ पानी में **गुड़ और इलेक्ट्रोलाइट्स** मिलाकर पिलाएं तथा त्वचा ठीक होने के लिए मिनरल मिक्सचर दें।
        """
    },
    {
        "id": "susceptible_species",
        "keywords": [
            "water buffalo", "buffalo", "calf", "calves", "bull", "zebu", "goat", "sheep", "dog", "cat",
            "animal", "animals", "species", "valid", "invalid", "photo", "cow only",
            "ಎಮ್ಮೆ", "ಕರು", "ಪ್ರಾಣಿ", "ಫೋಟೋ", "भैंस", "बछड़ा", "बकरी"
        ],
        "answer_en": """
🐄 **Affected Species & Photo Input Rules:**
- **Susceptible Animals:** *Capripoxvirus (LSDV)* naturally infects **cattle (*Bos taurus*, *Bos indicus*)** and **water buffaloes** (often milder in buffaloes). Crossbred high-yield dairy cows and young calves experience the most severe illness.
- **Non-Susceptible Species:** Goats, sheep (have separate Goat/Sheep Pox viruses), dogs, cats, poultry, and humans do **not** get cattle LSD.
- **Diagnostic Gate:** Only clear photos of a **cow / cattle skin** are accepted by this tool; other animals or humans are rejected as invalid.
        """,
        "answer_kn": """
🐄 **ರೋಗ ತಗುಲುವ ಪ್ರಾಣಿಗಳು ಮತ್ತು ಫೋಟೋ ನಿಯಮ:**
- **ಬಾಧಿತ ಪ್ರಾಣಿಗಳು:** ಚರ್ಮ ಗಂಟು ರೋಗವು ಮುಖ್ಯವಾಗಿ **ಹಸು, ಎತ್ತು, ಕರು ಮತ್ತು ಎಮ್ಮೆಗಳಿಗೆ** (ಎಮ್ಮೆಗಳಲ್ಲಿ ಸೌಮ್ಯ) ಹರಡುತ್ತದೆ. ಮಿಶ್ರತಳಿ ಹಾಲು ಕೊಡುವ ಹಸುಗಳಲ್ಲಿ ತೀವ್ರತೆ ಹೆಚ್ಚು.
- **ಫೋಟೋ ನಿಯಮ:** ನಮ್ಮ AI ಕೇವಲ **ಹಸುವಿನ ಫೋಟೋಗಳನ್ನು** ಮಾತ್ರ ಪರೀಕ್ಷಿಸುತ್ತದೆ; ಮನುಷ್ಯರು ಅಥವಾ ಬೇರೆ ಪ್ರಾಣಿಗಳ ಫೋಟೋಗಳನ್ನು ಅಮಾನ್ಯಗೊಳಿಸುತ್ತದೆ.
        """,
        "answer_hi": """
🐄 **प्रभावित पशु एवं फोटो नियम:**
- **संवेदनशील पशु:** LSD मुख्यतः **गाय, बैल, बछड़ों और भैंसों** को प्रभावित करता है। यह बकरी, कुत्ते या इंसानों में नहीं फैलता।
- **फोटो नियम:** हमारा AI सिस्टम केवल गाय की तस्वीरों की ही जांच करता है।
        """
    },
    {
        "id": "severity_matrix",
        "keywords": [
            "severity", "grade", "grades", "stage", "stages", "matrix", "fao", "woah", "mild", "moderate", "severe",
            "ಗಂಭೀರತೆ", "ಶ್ರೇಣಿ", "ಹಂತ", "गंभीरता", "ग्रेड"
        ],
        "answer_en": """
🩺 **FAO / WOAH Clinical Severity Grading Matrix:**
- **Grade 0 (Normal):** 0% dermal lesions — continue preventive hygiene.
- **Grade 1 (Mild):** **<12%** skin lesion burden — **21-day** isolation + fever relief + neem fly repellent.
- **Grade 2 (Moderate):** **12%–28%** skin lesion burden — **28-day** quarantine + NSAIDs + antibiotic prophylaxis + wound care.
- **Grade 3 (Severe):** **>28%** skin lesion burden / high sepsis risk — **42-day** quarantine + immediate veterinary supervision (**1962**).
        """,
        "answer_kn": """
🩺 **FAO / WOAH ಕ್ಲಿನಿಕಲ್ ಗಂಭೀರತೆ ಶ್ರೇಣೀಕರಣ:**
- **ಗ್ರೇಡ್ 0 (ಸಾಮಾನ್ಯ):** ಶೇ. 0% ಗಾಯಗಳು — ತಡೆಗಟ್ಟುವ ಸ್ವಚ್ಛತೆ ಮುಂದುವರಿಸಿ.
- **ಗ್ರೇಡ್ 1 (ಸೌಮ್ಯ):** **<12%** ಚರ್ಮದ ಗಾಯ — **21 ದಿನಗಳ** ಪ್ರತ್ಯೇಕತೆ ಮತ್ತು ಜ್ವರ ಚಿಕಿತ್ಸೆ.
- **ಗ್ರೇಡ್ 2 (ಮಧ್ಯಮ):** **12%–28%** ಚರ್ಮದ ಗಾಯ — **28 ದಿನಗಳ** ಕ್ವಾರಂಟೈನ್ ಮತ್ತು ಆಂಟಿಬಯೋಟಿಕ್ ಆರೈಕೆ.
- **ಗ್ರೇಡ್ 3 (ತೀವ್ರ):** **>28%** ಗಾಯ — **42 ದಿನಗಳ** ಕ್ವಾರಂಟೈನ್ ಮತ್ತು ತಕ್ಷಣ **1962** ಪಶುವೈದ್ಯಕೀಯ ಸಹಾಯ.
        """,
        "answer_hi": """
🩺 **FAO / WOAH क्लिनिकल गंभीरता ग्रेडिंग:**
- **ग्रेड 0:** 0% घाव (सामान्य)।
- **ग्रेड 1 (हल्का):** <12% त्वचा प्रभावित — 21 दिन क्वारंटाइन।
- **ग्रेड 2 (मध्यम):** 12%–28% त्वचा प्रभावित — 28 दिन क्वारंटाइन व दवाइयां।
- **ग्रेड 3 (गंभीर):** >28% त्वचा प्रभावित — 42 दिन क्वारंटाइन व तुरंत **1962** पशु एम्बुलेंस।
        """
    },
    {
        "id": "herd_biosecurity",
        "keywords": [
            "herd", "outbreak", "projection", "plan", "roadmap", "biosecurity plan", "cordon", "attack rate",
            "30-day", "30 day", "ಮಂದೆ", "ಹಿಂಡು", "ಯೋಜನೆ", "ಕ್ರಿಯಾ ಯೋಜನೆ", "झुंड", "कार्य योजना"
        ],
        "answer_en": """
🐄 **30-Day Herd Contagion & 4-Phase Biosecurity Plan:**
- **Unmitigated Risk:** Up to **74%** attack rate across unprotected herds via stable flies and shared troughs.
- **With 4-Phase Protocol (Isolation + Shed Pyrethroid Spray + Ring Vaccination + Separate Needles):** Contagion drops to **~18%**, protecting **82% of your herd**.
        """,
        "answer_kn": """
🐄 **30-ದಿನಗಳ ಹಿಂಡು ಸೋಂಕು ತಡೆ ಮತ್ತು 4-ಹಂತಗಳ ಕ್ರಿಯಾ ಯೋಜನೆ:**
- **ನಿಯಂತ್ರಣವಿಲ್ಲದಿದ್ದರೆ:** ಶೇ. **74%** ರಷ್ಟು ಹಿಂಡಿಗೆ ರೋಗ ಹರಡುವ ಅಪಾಯವಿರುತ್ತದೆ.
- **4-ಹಂತಗಳ ಕ್ರಿಯಾ ಯೋಜನೆ:** ಪ್ರತ್ಯೇಕತೆ, ಕೀಟನಾಶಕ ಸಿಂಪಡಣೆ, ರಿಂಗ್ ಲಸಿಕೆ ಮತ್ತು ಪ್ರತ್ಯೇಕ ಸೂಜಿ ಬಳಕೆಯಿಂದ ಸೋಂಕನ್ನು ಶೇ. **18%** ಕ್ಕೆ ಸೀಮಿತಗೊಳಿಸಿ ಶೇ. **82%** ರಷ್ಟು ಹಸುಗಳನ್ನು ರಕ್ಷಿಸಬಹುದು.
        """,
        "answer_hi": """
🐄 **30-दिवसीय झुंड जैव-सुरक्षा कार्य योजना:**
- बिना रोकथाम के संक्रमण **74%** झुंड में फैल सकता है।
- आइसोलेशन, कीटनाशक स्प्रे और रिंग वैक्सीनेशन से इसे **18%** तक सीमित कर **82%** मवेशियों को बचाया जा सकता है।
        """
    },
    {
        "id": "other_cattle_diseases",
        "keywords": [
            "fmd", "foot and mouth", "mastitis", "anthrax", "black quarter", "bq", "hemorrhagic septicemia", "hs",
            "tick fever", "babesiosis", "theileriosis", "bloat", "milk fever", "ketosis", "brucellosis",
            "ringworm", "pneumonia", "diarrhea", "scour", "worm", "deworm", "infection", "disease", "diseases",
            "sick cow", "udder swelling", "ಕಾಲು ಬಾಯಿ ಜ್ವರ", "ಕೆಚ್ಚಲು ಬಾವು", "ರೋಗ", "ರೋಗಗಳು", "ಕಾಯಿಲೆ",
            "खुरपका", "मुंहपका", "थनैला", "बीमारी", "रोग"
        ],
        "answer_en": """
🩺 **Common Cattle Diseases & Quick Veterinary Reference:**
- **Foot-and-Mouth Disease (FMD):** Blisters/ulcers on tongue, gums, and hooves, heavy salivation, lameness — isolate & apply soothing boro-glycerin mouth washes.
- **Mastitis (Udder Inflammation):** Hot, swollen udder, clots/blood in milk — seek immediate veterinary intramammary antibiotic culture testing.
- **Tick Fever (Theileriosis / Babesiosis):** High fever, coffee-colored urine, pale gums, swollen lymph nodes — urgent antiprotozoal therapy (Buparvaquone / Diminazene).
- **Hemorrhagic Septicemia (HS) & Black Quarter (BQ):** Sudden neck/shoulder painful gas swelling, noisy breathing, high mortality — immediate vet injection + biannual vaccination.
- **Bloat / Milk Fever:** Swollen left flank (trocar/anti-bloat oil) or postpartum inability to stand (IV calcium borogluconate by vet).

*Connect **Groq AI (`GROQ_API_KEY`)** above to ask follow-up diagnostic questions on any bovine disease, or call **1962** in emergencies.*
        """,
        "answer_kn": """
🩺 **ಹಸುಗಳಲ್ಲಿ ಕಂಡುಬರುವ ಇತರ ಪ್ರಮುಖ ರೋಗಗಳು ಮತ್ತು ಪ್ರಾಥಮಿಕ ಮಾಹಿತಿ:**
- **ಕಾಲು ಬಾಯಿ ಜ್ವರ (FMD):** ಬಾಯಿ, ನಾಲಿಗೆ ಮತ್ತು ಗೊರಸುಗಳಲ್ಲಿ ಗುಳ್ಳೆಗಳು, ವಿಪರೀತ ಜೊಲ್ಲು, ನಡೆಯಲು ಕಷ್ಟ — ಬೋರೋ-ಗ್ಲಿಸರಿನ್ ಲೇಪನ ಹಾಗೂ ಪ್ರತ್ಯೇಕತೆ.
- **ಕೆಚ್ಚಲು ಬಾವು (Mastitis):** ಕೆಚ್ಚಲು ಊತ, ಬಿಸಿ, ಹಾಲಿನಲ್ಲಿ ಗಂಟು ಅಥವಾ ರಕ್ತ — ತಕ್ಷಣ ಪಶುವೈದ್ಯರಿಂದ ಆಂಟಿಬಯೋಟಿಕ್ ಚಿಕಿತ್ಸೆ.
- **ಉಣ್ಣೆ ಜ್ವರ (Theileriosis / Babesiosis):** ತೀವ್ರ ಜ್ವರ, ಕಾಫಿ ಬಣ್ಣದ ಮೂತ್ರ, ರಕ್ತಹೀನತೆ — ತಕ್ಷಣ ಪಶುವೈದ್ಯಕೀಯ ಚಿಕಿತ್ಸೆ ಅಗತ್ಯ.
- **ಗಂಟಲು ಬೇನೆ (HS) ಮತ್ತು ಚಪ್ಪೆ ರೋಗ (BQ):** ಕುತ್ತಿಗೆ ಅಥವಾ ತೊಡೆಯ ಊತ, ಉಸಿರಾಟದ ತೊಂದರೆ — ತಕ್ಷಣ 1962 ತುರ್ತು ಚಿಕಿತ್ಸೆ.

*ಯಾವುದೇ ಪ್ರಾಣಿ ರೋಗದ ಬಗ್ಗೆ ವಿವರವಾದ ಪ್ರಶ್ನೆ ಕೇಳಲು **Groq AI (`GROQ_API_KEY`)** ಸಂಪರ್ಕಿಸಿ ಅಥವಾ **1962** ಗೆ ಕರೆ ಮಾಡಿ.*
        """,
        "answer_hi": """
🩺 **मवेशियों के अन्य प्रमुख रोग एवं त्वरित जानकारी:**
- **खुरपका-मुंहपका (FMD):** मुंह, जीभ और खुरों में छाले, अत्यधिक लार और लंगड़ापन।
- **थनैला (Mastitis):** थन में सूजन, गर्मी, दूध में थक्के — तुरंत पशु चिकित्सक से जांच कराएं।
- **टिक फीवर (Theileriosis / Babesiosis):** तेज बुखार, गहरे रंग का पेशाब और कमजोरी — तुरंत एंटी-प्रोटोजोअल इलाज आवश्यक।
- **गलघोंटू (HS) व लंगड़ा बुखार (BQ):** गले या पैर में सूजन, सांस लेने में कठिनाई — तुरंत **1962** पर संपर्क करें।

*सभी रोगों पर विस्तृत मार्गदर्शन के लिए ऊपर **Groq AI (`GROQ_API_KEY`)** जोड़ें।*
        """
    },
    {
        "id": "greeting",
        "keywords": [
            "hi", "hello", "hey", "namaste", "namaskara", "good morning", "good evening", "who are you",
            "thanks", "thank you", "ok", "ನಮಸ್ಕಾರ", "ಧನ್ಯವಾದ", "ಹಲೋ", "नमस्ते", "धन्यवाद"
        ],
        "answer_en": """
👋 **Hello! I am Dr. Bovine AI**, your Groq AI + offline veterinary assistant for cattle diseases.
Ask any question about cattle diseases or health:
- *"What are the symptoms of LSD?"*, *"How to treat mastitis or FMD?"*, or *"Which vaccine should I use?"*
- *"Is milk safe to drink?"* or *"What should I feed my sick cow?"*
- *"Show accuracy chart"*, *"Plot vectors"*, or *"Emergency helpline 1962"*
        """,
        "answer_kn": """
👋 **ನಮಸ್ಕಾರ! ನಾನು ಡಾ. ಬೋವೈನ್ AI**, ಹಸುಗಳ ಎಲ್ಲಾ ರೋಗಗಳ ಕುರಿತ Groq AI ಮತ್ತು ಆಫ್‌ಲೈನ್ ಪಶುವೈದ್ಯಕೀಯ ಸಹಾಯಕ.
ನೀವು ಈ ರೀತಿ ನಿರ್ದಿಷ್ಟ ಪ್ರಶ್ನೆಗಳನ್ನು ಕೇಳಬಹುದು:
- *"ಚರ್ಮ ಗಂಟು ರೋಗದ ಲಕ್ಷಣಗಳು ಯಾವುವು?"* ಅಥವಾ *"ಕಾಲು ಬಾಯಿ ಜ್ವರ / ಕೆಚ್ಚಲು ಬಾವು ಚಿಕಿತ್ಸೆ ಏನು?"*
- *"ಸೋಂಕಿತ ಹಸುವಿನ ಹಾಲು ಕುಡಿಯಬಹುದೇ?"* ಅಥವಾ *"ಹಸುವಿಗೆ ಏನು ಆಹಾರ ಕೊಡಬೇಕು?"*
- *"ನಿಖರತೆ ನಕ್ಷೆ ತೋರಿಸಿ"* ಅಥವಾ *"ತುರ್ತು ಸಹಾಯವಾಣಿ 1962"*
        """,
        "answer_hi": """
👋 **नमस्ते! मैं डॉ. बोवाइन AI हूँ**, गाय व मवेशी रोगों के लिए आपका Groq AI और ऑफ़लाइन पशु चिकित्सा सहायक।
आप ये प्रश्न पूछ सकते हैं:
- *"LSD, खुरपका-मुंहपका (FMD) या थनैला के लक्षण और इलाज क्या हैं?"*
- *"क्या संक्रमित गाय का दूध सुरक्षित है?"* या *"बीमार गाय को क्या खिलाएं?"*
- *"चार्ट दिखाएं"* या *"आपातकालीन हेल्पलाइन 1962"*
        """
    }
]

# ==========================================
# 2. LANGUAGE DETECTION & PROMPTS
# ==========================================
def is_kannada_text(text: str) -> bool:
    """Detects if input text is in Kannada script or contains common Kannada words."""
    if not text:
        return False
    # Check Kannada Unicode Range: \u0C80 - \u0CFF
    if any("\u0c80" <= char <= "\u0cff" for char in text):
        return True
    
    # Check transliterated Kannada keywords
    kannada_translit = {
        "kannada", "kannadadalli", "hasu", "hasuvige", "dandu", "gantu", "chikitshe",
        "lakshana", "lakshanagalu", "jvara", "lasike", "haraduvike", "vahaka",
        "hege", "enu", "yenu", "yaake", "solle", "nona", "aahaara", "haalu", "bovain"
    }
    tokens = set(re.sub(r"[^\w\s]", "", text.lower()).split())
    return bool(tokens & kannada_translit)


# ==========================================
# 3. GROQ AI INTEGRATION
# ==========================================
GROQ_API_BASE = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
_GROQ_NON_CHAT_TOKENS = ("whisper", "playai", "tts", "guard", "safeguard", "orpheus")


def _resolve_groq_api_key(override_key: str = "") -> str:
    """Resolves Groq API key from explicit override, env vars, Streamlit secrets, or .env."""
    if override_key and override_key.strip():
        return override_key.strip()

    val = os.environ.get("GROQ_API_KEY", "").strip()
    if val:
        return val

    try:
        secret_val = st.secrets.get("GROQ_API_KEY")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass

    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.isfile(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == "GROQ_API_KEY":
                        cleaned = v.strip().strip('"').strip("'")
                        if cleaned:
                            return cleaned
        except Exception:
            pass

    return ""


def get_groq_models(api_key: str = "", host: str = GROQ_API_BASE) -> list[str]:
    """Lists active Groq chat completion models for the configured API key."""
    resolved_key = _resolve_groq_api_key(api_key)
    if not resolved_key:
        return []
    try:
        req = urllib.request.Request(
            f"{host.rstrip('/')}/models",
            headers={
                "Authorization": f"Bearer {resolved_key}",
                "Accept": "application/json",
                "User-Agent": "BovineAI-Client/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=3.0) as res:
            data = json.loads(res.read().decode("utf-8"))
            models = [
                m["id"]
                for m in data.get("data", [])
                if isinstance(m, dict)
                and isinstance(m.get("id"), str)
                and not any(tok in m["id"].lower() for tok in _GROQ_NON_CHAT_TOKENS)
            ]
            if models:
                ordered = [m for m in GROQ_DEFAULT_MODELS if m in models]
                ordered.extend(sorted(m for m in models if m not in ordered))
                return ordered
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            return []
        if exc.code == 403:
            body = exc.read().decode(errors="ignore").lower()
            if "not allowed by policy" in body:
                return []
            return []
    except Exception:
        pass
    return list(GROQ_DEFAULT_MODELS)


def query_groq_or_faq(
    prompt: str,
    model: str = "llama-3.3-70b-versatile",
    history: list = None,
    lang: str = "en",
    api_key: str = "",
    host: str = GROQ_API_BASE,
    timeout: int = 25,
) -> tuple[str, str]:
    """
    Queries Groq AI (`POST /openai/v1/chat/completions`) to answer any question about
    cattle/bovine diseases, Lumpy Skin Disease, treatment, prevention, and clinical charts.
    Falls back cleanly to the offline veterinary knowledge base if no key or offline.
    Returns: (response_text, 'groq' | 'offline_kb')
    """
    is_kn = (lang == "kn") or is_kannada_text(prompt)
    is_hi = (not is_kn) and ((lang == "hi") or is_hindi_text(prompt))
    active_lang = "kn" if is_kn else ("hi" if is_hi else lang)

    resolved_key = _resolve_groq_api_key(api_key)
    if not resolved_key:
        return find_faq_answer(prompt, lang=active_lang), "offline_kb"

    if active_lang == "kn":
        system_prompt = """ನೀವು ಡಾ. ಬೋವೈನ್ AI (Groq AI ಆಧಾರಿತ), ರೈತರು ಮತ್ತು ಪಶುವೈದ್ಯರಿಗಾಗಿ ಎಲ್ಲಾ ಜಾನುವಾರು ಹಾಗೂ ಹಸುವಿನ ರೋಗಗಳ ಪರಿಣಿತ AI ಸಹಾಯಕ.
ಕಡ್ಡಾಯ ಭಾಷಾ ನಿಯಮ: ನೀವು ಸಂಪೂರ್ಣವಾಗಿ ಶುದ್ಧ ಮತ್ತು ಸ್ಪಷ್ಟ ಕನ್ನಡದಲ್ಲಿ (ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ) ಉತ್ತರಿಸಬೇಕು.
ನೀವು ಚರ್ಮ ಗಂಟು ರೋಗ (LSD), ಕಾಲು ಬಾಯಿ ಜ್ವರ (FMD), ಕೆಚ್ಚಲು ಬಾವು (Mastitis), ಗಂಟಲು ಬೇನೆ (HS), ಚಪ್ಪೆ ರೋಗ (BQ), ಉಣ್ಣೆ ಜ್ವರ (Theileriosis/Babesiosis), ಹಾಲಿನ ಜ್ವರ, ಹೊಟ್ಟೆ ಉಬ್ಬರ, ಲಸಿಕೆ, ಪೋಷಣೆ, ಹಾಲಿನ ಸುರಕ್ಷತೆ ಮತ್ತು ಚಿಕಿತ್ಸೆಯ ಬಗ್ಗೆ ಎಲ್ಲಾ ಪ್ರಶ್ನೆಗಳಿಗೆ ನಿಖರ ವೈದ್ಯಕೀಯ ಮಾಹಿತಿ ನೀಡಬೇಕು.
ಮುಖ್ಯ ಅಂಶಗಳು:
- ತುರ್ತು ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್: 1962 (24x7 ಉಚಿತ ಸಹಾಯವಾಣಿ).
- ಗಂಭೀರ ಪ್ರಕರಣಗಳಲ್ಲಿ ಪಶುವೈದ್ಯರ ನೇರ ತಪಾಸಣೆಗೆ ಸಲಹೆ ನೀಡಿ.
- ಬಳಕೆದಾರರು ನಕ್ಷೆಗಳನ್ನು ಕೇಳಿದರೆ (Charts), ಸಂಕ್ಷಿಪ್ತ ವಿವರಣೆ ನೀಡಿ ನಕ್ಷೆಯನ್ನು ಕೆಳಗೆ ನೀಡಲಾಗಿದೆ ಎಂದು ತಿಳಿಸಿ.
ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಮತ್ತು ಸ್ಪಷ್ಟವಾಗಿ ಉತ್ತರಿಸಿ."""
        user_prompt_formatted = prompt + " (ದಯವಿಟ್ಟು ಸಂಪೂರ್ಣವಾಗಿ ಕನ್ನಡದಲ್ಲೇ ಸ್ಪಷ್ಟವಾಗಿ ಉತ್ತರಿಸಿ)"
    elif active_lang == "hi":
        system_prompt = """आप डॉ. बोवाइन AI (Groq AI द्वारा संचालित) हैं, जो किसानों और पशु चिकित्सकों के लिए गाय एवं सभी मवेशी रोगों के विशेषज्ञ सहायक हैं।
सरल और स्पष्ट हिंदी (देवनागरी लिपि) में उत्तर दें।
आप लम्पी स्किन डिजीज (LSD), खुरपका-मुंहपका (FMD), थनैला (Mastitis), गलघोंटू (HS), लंगड़ा बुखार (BQ), टिक फीवर, मिल्क फीवर, आफरा (Bloat), टीकाकरण, पोषण, दूध की सुरक्षा और प्राथमिक उपचार से जुड़े किसी भी प्रश्न का सटीक और व्यावहारिक उत्तर दें।
आपातकालीन पशु हेल्पलाइन: **1962** (निःशुल्क)। गंभीर स्थिति में नजदीकी पशु चिकित्सक से जांच की सलाह अवश्य दें।"""
        user_prompt_formatted = prompt
    else:
        system_prompt = """You are Dr. Bovine AI (powered by Groq AI), an expert veterinary clinical assistant specializing in cattle health and ALL bovine/livestock diseases.
Answer any question clearly, accurately, and practically for dairy farmers and field veterinarians—including Lumpy Skin Disease (LSD), Foot-and-Mouth Disease (FMD), Mastitis, Hemorrhagic Septicemia (HS), Black Quarter (BQ), Tick Fever (Theileriosis/Babesiosis), Milk Fever, Ketosis, Bloat, Brucellosis, Anthrax warnings, Ringworm, Pneumonia, Calf Scours, deworming, vaccination protocols, nutrition, milk withdrawal safety, and herd biosecurity.
App Context:
- Built-in LSD skin lesion detector uses MobileNetV2 (94.16% accuracy) + INT8 TFLite (2.73 MB) + Grad-CAM heatmaps + Cow Species Validation Gate.
- 24/7 Toll-Free National Livestock Emergency Ambulance: 1962.
When the user requests charts, briefly explain the data and note that the interactive chart renders below your reply. Keep answers concise, structured, and actionable, advising in-person veterinary care for critical symptoms."""
        user_prompt_formatted = prompt

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        for h in history[-4:]:
            role = "assistant" if h.get("role") == "assistant" else "user"
            content = (h.get("content") or "").strip()
            if content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_prompt_formatted})

    candidate_models = [model] + [m for m in GROQ_DEFAULT_MODELS if m != model]
    url = f"{host.rstrip('/')}/chat/completions"

    for candidate in candidate_models:
        try:
            payload = json.dumps({
                "model": candidate,
                "messages": messages,
                "temperature": 0.25,
                "max_tokens": 350,
                "stream": False,
            }).encode("utf-8")

            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {resolved_key}",
                    "Accept": "application/json",
                    "User-Agent": "BovineAI-Client/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as res:
                data = json.loads(res.read().decode("utf-8"))
                choices = data.get("choices") or []
                if choices:
                    msg = choices[0].get("message") or {}
                    answer = (msg.get("content") or "").strip()
                    if answer:
                        return answer, "groq"
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404):
                # Retry next Groq model alias on unknown/decommissioned model ID
                continue
            if exc.code in (401, 403):
                err_body = exc.read().decode(errors="ignore").lower()
                if "not allowed by policy" in err_body:
                    break
                err_note = (
                    "⚠️ **Groq AI ದೃಢೀಕರಣ ದೋಷ:** ನಮೂದಿಸಿದ Groq API ಕೀ ಅಮಾನ್ಯವಾಗಿದೆ. ದಯವಿಟ್ಟು ಕೆಳಗಿನ Settings ನಲ್ಲಿ ಸರಿಯಾದ ಕೀ ನೀಡಿ.\n\n"
                    if active_lang == "kn" else
                    ("⚠️ **Groq AI प्रमाणीकरण त्रुटि:** आपका Groq API Key अमान्य है। कृपया सही Key दर्ज करें।\n\n" if active_lang == "hi" else
                     "⚠️ **Groq AI Authentication Error:** Your Groq API key was rejected (`401/403`). Check your `gsk_...` key in **🔑 Groq AI Key** settings below.\n\n")
                )
                return err_note + find_faq_answer(prompt, lang=active_lang), "offline_kb"
            break
        except Exception:
            break

    return find_faq_answer(prompt, lang=active_lang), "offline_kb"


def find_faq_answer(query: str, lang: str = "en") -> str:
    """Finds the most appropriate offline FAQ response using keyword scoring in the chosen language."""
    q_clean = re.sub(r"[?!.,;:\"'()\[\]{}<>@#$%^&*+=|\\/~`।]+", " ", query.lower()).strip()
    q_words = set(q_clean.split())
    is_kn = (lang == "kn") or is_kannada_text(query)
    is_hi = (not is_kn) and ((lang == "hi") or is_hindi_text(query))

    faq_scores = {}
    for faq in FAQS:
        score = 0
        faq_id = faq["id"]
        for kw in faq["keywords"]:
            kw_clean = kw.lower()
            if " " in kw_clean:
                if kw_clean.isascii():
                    if re.search(rf"\b{re.escape(kw_clean)}\b", q_clean):
                        score += 5
                elif kw_clean in q_clean:
                    score += 5
            elif kw_clean in q_words:
                score += 3
            elif not kw_clean.isascii() and len(kw_clean) >= 3 and kw_clean in q_clean:
                # Support agglutinated Indic suffixes (Kannada/Hindi nouns & verbs)
                score += 2

        if faq_id == "what_is_lsd":
            specific_clues = [
                "symptom", "vaccine", "vaccination", "spread", "prevent", "prevention", "treat",
                "treatment", "cure", "medicine", "milk", "human", "humans", "recover", "recovery",
                "feed", "food", "diet", "buffalo", "severity", "grade", "herd", "ai", "gradcam",
                "helpline", "1962", "fmd", "mastitis", "anthrax", "bloat", "theileriosis",
                "babesiosis", "ಲಕ್ಷಣ", "ಲಸಿಕೆ", "ಚಿಕಿತ್ಸೆ", "ಹಾಲು", "ಮನುಷ್ಯ", "ಆಹಾರ", "ನಕ್ಷೆ",
            ]
            if any(clue in q_words or (not clue.isascii() and clue in q_clean) for clue in specific_clues):
                score = min(score, 1)

        if score > 0:
            faq_scores[faq_id] = score

    if faq_scores:
        priority_order = [
            "treatment", "vaccine", "prevention", "milk_safety", "human_safety",
            "recovery_prognosis", "nutrition_care", "severity_matrix", "herd_biosecurity",
            "susceptible_species", "other_cattle_diseases", "helpline", "ai_system", "spread",
            "symptoms", "what_is_lsd", "greeting",
        ]
        rank_map = {fid: idx for idx, fid in enumerate(priority_order)}
        best_id = max(faq_scores, key=lambda fid: (faq_scores[fid], -rank_map.get(fid, 999)))
        for faq in FAQS:
            if faq["id"] == best_id:
                if is_kn:
                    return faq.get("answer_kn", faq["answer_en"]).strip()
                if is_hi:
                    return faq.get("answer_hi", faq["answer_en"]).strip()
                return faq["answer_en"].strip()

    safe_q = query.strip()[:80]
    if is_kn:
        return (
            f"**\"{safe_q}\"** ಕುರಿತು ಆಫ್‌ಲೈನ್ ಡೇಟಾಬೇಸ್‌ನಲ್ಲಿ ನೇರ ಹೊಂದಾಣಿಕೆ ಕಂಡುಬಂದಿಲ್ಲ.\n\n"
            "**ನೀವು ಈ ವಿಷಯಗಳ ಬಗ್ಗೆ ಕೇಳಿ ಪ್ರಯತ್ನಿಸಬಹುದು:**\n"
            "- *LSD, ಕಾಲು ಬಾಯಿ ಜ್ವರ (FMD), ಕೆಚ್ಚಲು ಬಾವು, ಚಿಕಿತ್ಸೆ, ಲಸಿಕೆ (Vaccine), ಹಾಲಿನ ಸುರಕ್ಷತೆ, ಆಹಾರ, ಅಥವಾ 1962 ಸಹಾಯವಾಣಿ*\n\n"
            "*(ಎಲ್ಲಾ ಪ್ರಾಣಿ ರೋಗಗಳ ಪ್ರಶ್ನೆಗಳಿಗೆ Groq AI ಕೀ (`GROQ_API_KEY`) ನೀಡಿ!)*"
        )
    if is_hi:
        return (
            f"**\"{safe_q}\"** के लिए ऑफ़लाइन डेटाबेस में सटीक उत्तर नहीं मिला।\n\n"
            "**आप इनमें से किसी विषय पर पूछ सकते हैं:**\n"
            "- *LSD, खुरपका-मुंहपका (FMD), थनैला, इलाज, टीका (Vaccine), दूध सुरक्षा, चारा/आहार, या 1962 हेल्पलाइन*\n\n"
            "*(सभी पशु रोगों के विस्तृत उत्तरों के लिए अपना Groq AI Key (`GROQ_API_KEY`) जोड़ें!)*"
        )

    return (
        f"I don't have a specific offline entry for **\"{safe_q}\"** yet.\n\n"
        "**Try asking about any of these veterinary topics:**\n"
        "- *LSD Symptoms, FMD / Mastitis / Tick Fever / Other Cattle Diseases, Treatment/Medicine, Vaccines, Milk Safety, Feeding/Diet, Recovery Time, Prevention, Severity Grades, or 1962 Helpline*\n\n"
        "*(Add your `GROQ_API_KEY` (`gsk_...`) in **🔑 Groq AI Key** above so Groq AI can answer every cattle disease question!)*"
    )


# ==========================================
# 4. IN-CHAT CHART RENDERERS WITH KANNADA
# ==========================================
def render_in_chat_chart(chart_type: str, lang: str = "en"):
    """Renders visual interactive Plotly figures inside the small chat window with Kannada titles."""
    is_kn = (lang == "kn")

    if chart_type == "models":
        df = pd.DataFrame({
            "Architecture": ["MobileNetV2", "DenseNet-121", "Xception", "VGG19", "InceptionV3", "ResNet50"],
            "Accuracy": [94.16, 93.43, 91.97, 89.78, 86.13, 60.58],
            "Latency": ["5.5 ms", "18.2 ms", "24.1 ms", "42.0 ms", "28.5 ms", "31.2 ms"]
        })
        chart_title = "📊 CNN ಮಾದರಿಗಳ ನಿಖರತೆಯ ಹೋಲಿಕೆ (%)" if is_kn else "📊 CNN Accuracy Comparison (%)"
        fig = px.bar(
            df, x="Accuracy", y="Architecture", orientation="h",
            text="Accuracy", color="Accuracy",
            color_continuous_scale="Blues",
            title=chart_title
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10), showlegend=False)
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="inside")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "vectors":
        df = pd.DataFrame({
            "Vector": ["ಕಚ್ಚುವ ನೊಣಗಳು (Stomoxys)" if is_kn else "Stable Flies (Stomoxys)",
                       "ಸೊಳ್ಳೆಗಳು (Aedes)" if is_kn else "Mosquitoes (Aedes)",
                       "ಉಣ್ಣೆಗಳು (Ticks)" if is_kn else "Ticks (Rhipicephalus)",
                       "ನೇರ ಸಂಪರ್ಕ" if is_kn else "Direct Contact"],
            "Share": [52, 28, 14, 6]
        })
        chart_title = "🥧 LSD ರೋಗ ಪ್ರಸಾರ ವಾಹಕಗಳ ಹಂಚಿಕೆ (%)" if is_kn else "🥧 LSD Vector Distribution (%)"
        fig = px.pie(
            df, names="Vector", values="Share",
            color_discrete_sequence=["#EF4444", "#F59E0B", "#3B82F6", "#94A3B8"],
            title=chart_title
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10))
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "severity":
        df = pd.DataFrame({
            "Stage": ["ಗ್ರೇಡ್ 0: ಸಾಮಾನ್ಯ" if is_kn else "Grade 0: Normal",
                      "ಗ್ರೇಡ್ 1: ಸೌಮ್ಯ" if is_kn else "Grade 1: Mild",
                      "ಗ್ರೇಡ್ 2: ಮಧ್ಯಮ" if is_kn else "Grade 2: Moderate",
                      "ಗ್ರೇಡ್ 3: ತೀವ್ರ" if is_kn else "Grade 3: Severe"],
            "Quarantine (Days)": [0, 21, 28, 42]
        })
        chart_title = "🩺 ಕ್ಲಿನಿಕಲ್ ಕ್ವಾರಂಟೈನ್ ರಸ್ತೆ ನಕ್ಷೆ (ದಿನಗಳು)" if is_kn else "🩺 Clinical Quarantine Roadmap (Days)"
        fig = px.bar(
            df, x="Stage", y="Quarantine (Days)", text="Quarantine (Days)",
            color="Stage", color_discrete_sequence=["#10B981", "#3B82F6", "#F59E0B", "#EF4444"],
            title=chart_title
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10), showlegend=False)
        unit = "ದಿನ" if is_kn else "Days"
        fig.update_traces(texttemplate=f"%{{text}} {unit}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "herd":
        days = list(range(1, 31))
        unmitigated = [round(74 / (1 + 2.718 ** (-0.22 * (d - 12))), 1) for d in days]
        mitigated = [round(18 / (1 + 2.718 ** (-0.28 * (d - 6))), 1) for d in days]
        fig = go.Figure()
        label_unm = "ಅನಿಯಂತ್ರಿತ ಸೋಂಕು (74%)" if is_kn else "Unmitigated (74%)"
        label_mit = "ನಿಯಂತ್ರಿತ ಯೋಜನೆ (18%)" if is_kn else "Mitigated (18%)"
        fig.add_trace(go.Scatter(x=days, y=unmitigated, mode="lines", name=label_unm, line=dict(color="#EF4444", width=2.5)))
        fig.add_trace(go.Scatter(x=days, y=mitigated, mode="lines", name=label_mit, line=dict(color="#10B981", width=2.5)))
        chart_title = "🐄 30-ದಿನಗಳ ಮಂದೆ ಸೋಂಕು ಪ್ರಕ್ಷೇಪಣೆ (%)" if is_kn else "🐄 30-Day Herd Attack Projection (%)"
        fig.update_layout(
            title=chart_title,
            height=260, margin=dict(l=10, r=10, t=35, b=10),
            font=dict(size=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 5. FLOATING RIGHT-CORNER CHATBOT WIDGET
# ==========================================
def render_floating_corner_chatbot(key_prefix: str = "floating_groq_bot", lang: str = "en"):
    """
    Renders a floating bottom-right corner action button and slide-out popover window.
    Connects to Groq AI (`GROQ_API_KEY`) with Kannada/Hindi auto-detection,
    voice I/O, and in-chat Plotly charts.
    """
    # Inject floating styling to dock the popover in bottom-right corner
    st.markdown("""
    <style>
    /* Floating action button in bottom-right corner */
    div[data-testid="stPopover"] {
        position: fixed !important;
        bottom: 24px !important;
        right: 24px !important;
        z-index: 999999 !important;
    }
    div[data-testid="stPopover"] > button {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 12px 22px !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.5), 0 8px 10px -6px rgba(37, 99, 235, 0.4) !important;
        display: flex !important;
        align-items: center !important;
        gap: 8px !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    div[data-testid="stPopover"] > button:hover {
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 14px 28px -4px rgba(37, 99, 235, 0.6) !important;
    }
    div[data-testid="stPopoverBody"] {
        width: 440px !important;
        max-width: calc(100vw - 32px) !important;
        max-height: 590px !important;
        border-radius: 16px !important;
        box-shadow: 0 20px 40px -10px rgba(0, 0, 0, 0.28) !important;
        border: 1px solid #CBD5E1 !important;
        overflow-y: auto !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # State key for active language inside the chatbot widget
    widget_lang_key = f"{key_prefix}_active_lang"
    if widget_lang_key not in st.session_state:
        st.session_state[widget_lang_key] = lang

    cur_lang = st.session_state[widget_lang_key]
    is_kn = (cur_lang == "kn")

    # Initialize chat session state
    hist_key = f"{key_prefix}_history"
    if hist_key not in st.session_state:
        welcome_msg = (
            "👋 **ನಮಸ್ಕಾರ! ನಾನು ಡಾ. ಬೋವೈನ್ AI ಮತ್ತು ಚಾರ್ಟ್ ಬಾಟ್.**\n\n"
            "ಹಸುವಿನ ಆರೋಗ್ಯ, ಚರ್ಮ ಗಂಟು ರೋಗ (LSD), ಚಿಕಿತ್ಸೆ, ಲಸಿಕೆಗಳ ಬಗ್ಗೆ **ಕನ್ನಡದಲ್ಲೇ ಯಾವುದೇ ಪ್ರಶ್ನೆ ಕೇಳಿ** "
            "ಅಥವಾ ನಕ್ಷೆಗಳನ್ನು ವೀಕ್ಷಿಸಿ (*'ನಿಖರತೆ ನಕ್ಷೆ ತೋರಿಸಿ'*, *'ವಾಹಕ ನಕ್ಷೆ'*)."
            if is_kn else
            "👋 **Hello! I am Dr. Bovine AI & Chart Bot.**\n\n"
            "Ask me any question about cattle health, Lumpy Skin Disease, vaccines in **English or Kannada**, "
            "or request visual charts (*'Show accuracy chart'*, *'Plot vector distribution'*)."
        )
        st.session_state[hist_key] = [
            {"role": "assistant", "content": welcome_msg, "chart": None}
        ]

    # Render floating popover
    button_label = (
        "💬 ಡಾ. ಬೋವೈನ್ AI (Groq)"
        if is_kn else
        ("💬 डॉ. बोवाइन AI (Groq)" if cur_lang == "hi" else "💬 Dr. Bovine AI (Groq)")
    )
    with st.popover(button_label, use_container_width=False):
        groq_key_state = f"{key_prefix}_groq_api_key"
        active_api_key = _resolve_groq_api_key(st.session_state.get(groq_key_state, ""))
        groq_models = get_groq_models(active_api_key)
        is_groq_active = len(groq_models) > 0

        # Header with Model + Language Selector
        col_h1, col_h2, col_h3 = st.columns([1.9, 1.3, 1.0])
        with col_h1:
            title_text = "ಡಾ. ಬೋವೈನ್ AI" if is_kn else "Dr. Bovine AI"
            if is_groq_active:
                status_desc = "⚡ Groq AI • ಕನ್ನಡ LLM" if is_kn else ("⚡ Groq AI • हिंदी LLM" if cur_lang == "hi" else "⚡ Groq AI • All Cattle Diseases")
            else:
                status_desc = "🔑 Groq Key ಅಗತ್ಯ / Offline KB" if is_kn else "🔑 Groq Key Needed • Offline KB"
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:6px;">
                    <span style="font-size:1.05rem; font-weight:700; color:#1E293B;">{title_text}</span>
                    <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:{'#10B981' if is_groq_active else '#F59E0B'};"></span>
                </div>
                <div style="font-size:0.72rem; color:#64748B;">{status_desc}</div>
                """,
                unsafe_allow_html=True
            )

        with col_h2:
            model_options = groq_models + ["Offline KB"] if is_groq_active else ["Offline KB"]
            active_model = st.selectbox(
                "Model",
                model_options,
                index=0,
                key=f"{key_prefix}_model_select",
                label_visibility="collapsed"
            )

        with col_h3:
            lang_opts = {"🇬🇧 EN": "en", "🇮🇳 ಕನ್ನಡ": "kn", "🇮🇳 HI": "hi"}
            current_choice = "🇮🇳 ಕನ್ನಡ" if is_kn else ("🇮🇳 HI" if cur_lang == "hi" else "🇬🇧 EN")
            selected_choice = st.selectbox(
                "Lang",
                list(lang_opts.keys()),
                index=list(lang_opts.keys()).index(current_choice),
                key=f"{key_prefix}_lang_picker",
                label_visibility="collapsed"
            )
            if lang_opts[selected_choice] != cur_lang:
                st.session_state[widget_lang_key] = lang_opts[selected_choice]
                st.rerun()

        # Compact Groq API Key config bar (auto-reads env/secrets/.env too)
        if is_kn:
            key_label = "🟢 Groq AI ಸಂಪರ್ಕಿತವಾಗಿದೆ (Groq Key)" if is_groq_active else "🔑 Groq API ಕೀ ನಮೂದಿಸಿ (ಎಲ್ಲಾ ರೋಗಗಳ ಪ್ರಶ್ನೆಗಳಿಗೆ)"
        elif cur_lang == "hi":
            key_label = "🟢 Groq AI कनेक्टेड (Groq Key)" if is_groq_active else "🔑 Groq API Key दर्ज करें (सभी रोगों के उत्तर हेतु)"
        else:
            key_label = "🟢 Groq AI Connected (Groq Key)" if is_groq_active else "🔑 Add Groq API Key (Unlock all disease Q&A)"
        with st.expander(key_label, expanded=False):
            entered_key = st.text_input(
                "Groq API Key (gsk_...)",
                value=st.session_state.get(groq_key_state, ""),
                type="password",
                placeholder="Paste gsk_... or set GROQ_API_KEY env var",
                key=f"{key_prefix}_groq_key_input",
            )
            if entered_key != st.session_state.get(groq_key_state, ""):
                st.session_state[groq_key_state] = entered_key.strip()
                st.rerun()

        st.divider()

        # Quick Prompts Bar
        st.caption("⚡ ತ್ವರಿತ ಪ್ರಶ್ನೆಗಳು & ನಕ್ಷೆಗಳು:" if is_kn else "⚡ Quick Questions & Charts:")
        q_cols = st.columns(4)
        if is_kn:
            quick_actions = [
                ("📊 ನಿಖರತೆ", "CNN AI ಮಾದರಿಗಳ ನಿಖರತೆ ನಕ್ಷೆ ತೋರಿಸಿ", "models"),
                ("🥧 ವಾಹಕಗಳು", "LSD ರೋಗ ಹರಡುವ ವಾಹಕಗಳ ನಕ್ಷೆ", "vectors"),
                ("🩺 ಲಕ್ಷಣಗಳು", "ಚರ್ಮ ಗಂಟು ರೋಗದ ಮುಖ್ಯ ಲಕ್ಷಣಗಳು ಯಾವುವು?", None),
                ("💊 ಚಿಕಿತ್ಸೆ", "ಹಸುವಿಗೆ ಚರ್ಮ ಗಂಟು ರೋಗ ಬಂದರೆ ಏನು ಚಿಕಿತ್ಸೆ ನೀಡಬೇಕು?", None),
            ]
        else:
            quick_actions = [
                ("📊 Accuracy", "Show CNN accuracy chart", "models"),
                ("🥧 Vectors", "Plot LSD transmission vectors", "vectors"),
                ("🩺 Severity", "What is the clinical severity grading matrix?", "severity"),
                ("🐄 Herd Plan", "Show 30-day herd outbreak projection and biosecurity plan", "herd"),
            ]

        clicked_query, clicked_chart = None, None
        for i, (label, q_text, c_type) in enumerate(quick_actions):
            with q_cols[i % 4]:
                if st.button(label, key=f"{key_prefix}_quick_{i}", use_container_width=True):
                    clicked_query = q_text
                    clicked_chart = c_type

        speak_nonce_key = f"{key_prefix}_speak_nonce"
        speak_via_voice_key = f"{key_prefix}_speak_via_voice"
        last_voice_id_key = f"{key_prefix}_last_voice_id"
        if speak_nonce_key not in st.session_state:
            st.session_state[speak_nonce_key] = 0
        if speak_via_voice_key not in st.session_state:
            st.session_state[speak_via_voice_key] = False

        def _submit_query(raw_query: str, *, forced_chart: str | None = None, via_voice: bool = False):
            cleaned_q = (raw_query or "").strip()
            if not cleaned_q:
                return
            next_lang = cur_lang
            if is_kannada_text(cleaned_q):
                st.session_state[widget_lang_key] = "kn"
                next_lang = "kn"
            elif is_hindi_text(cleaned_q):
                st.session_state[widget_lang_key] = "hi"
                next_lang = "hi"

            resolved_chart = forced_chart if forced_chart is not None else _detect_chart_intent(cleaned_q)
            st.session_state[hist_key].append({"role": "user", "content": cleaned_q, "chart": None})

            if is_groq_active and active_model != "Offline KB":
                reply, _ = query_groq_or_faq(
                    cleaned_q,
                    model=active_model,
                    history=st.session_state[hist_key][:-1],
                    lang=next_lang,
                    api_key=active_api_key,
                )
            else:
                reply = find_faq_answer(cleaned_q, lang=next_lang)

            st.session_state[hist_key].append({"role": "assistant", "content": reply, "chart": resolved_chart})
            st.session_state[speak_nonce_key] = int(st.session_state.get(speak_nonce_key, 0)) + 1
            st.session_state[speak_via_voice_key] = via_voice
            st.rerun()

        # Handle quick action click
        if clicked_query:
            _submit_query(clicked_query, forced_chart=clicked_chart, via_voice=False)

        # Message Stream
        message_container = st.container(height=275)
        with message_container:
            for m in st.session_state[hist_key]:
                avatar = "🐄" if m["role"] == "assistant" else "🧑‍🌾"
                with st.chat_message(m["role"], avatar=avatar):
                    st.markdown(m["content"])
                    if m.get("chart"):
                        render_in_chat_chart(m["chart"], lang=cur_lang)

        # Latest assistant message prepared for Read Aloud TTS
        latest_assistant_text = next(
            (m.get("content", "") for m in reversed(st.session_state[hist_key]) if m.get("role") == "assistant"),
            "",
        )
        speech_ready_text = _clean_text_for_speech(latest_assistant_text)

        # Single Integrated Chat Input Box: Text Field + Inline Speaker/Mic + Circular Blue Arrow Send
        chat_res = _VOICE_ASSISTANT_COMPONENT(
            data={
                "lang": cur_lang,
                "speech_text": speech_ready_text,
                "speak_nonce": int(st.session_state.get(speak_nonce_key, 0)),
                "via_voice": bool(st.session_state.get(speak_via_voice_key, False)),
            },
            key=f"{key_prefix}_composer",
            on_chat_submit_change=lambda: None,
        )

        raw_submit_payload = chat_res.get("chat_submit") if isinstance(chat_res, dict) else getattr(chat_res, "chat_submit", None)
        if raw_submit_payload:
            try:
                parsed_submit = json.loads(raw_submit_payload) if isinstance(raw_submit_payload, str) else raw_submit_payload
            except Exception:
                parsed_submit = None
            if isinstance(parsed_submit, dict):
                submit_id = parsed_submit.get("id")
                submit_text = (parsed_submit.get("text") or "").strip()
                submit_via_voice = bool(parsed_submit.get("via_voice", False))
                if submit_text and submit_id != st.session_state.get(last_voice_id_key):
                    st.session_state[last_voice_id_key] = submit_id
                    _submit_query(submit_text, via_voice=submit_via_voice)


# ==========================================
# 6. STANDALONE MODULE TEST HARNESS
# ==========================================
def render_lsd_chatbot(key_prefix: str = "lsd_offline_bot"):
    """Original full-page layout for testing chatbot.py standalone."""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); padding: 18px 24px; border-radius: 12px; color: white; margin-bottom: 16px;">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <span style="background: #3B82F6; color: white; padding: 4px 10px; border-radius: 14px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px;">STANDALONE MODULE</span>
                <h3 style="margin: 6px 0 2px 0; color: #FFFFFF; font-size: 1.4rem;">💬 LSD Veterinary Information Assistant</h3>
                <p style="margin: 0; color: #94A3B8; font-size: 0.88rem;">Groq AI LLM + Offline Veterinary Assistant • Trilingual (ಕನ್ನಡ / English / हिन्दी)</p>
            </div>
            <div style="text-align: right; font-size: 0.8rem; color: #10B981; font-weight: 600;">
                🟢 Ready
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    render_floating_corner_chatbot(key_prefix=key_prefix, lang="kn")


if __name__ == "__main__":
    st.set_page_config(page_title="LSD Information Assistant", page_icon="💬", layout="wide")
    st.title("🐄 Lumpy Skin Disease Information Assistant (ಕನ್ನಡ / English)")
    render_lsd_chatbot(key_prefix="standalone_main")
