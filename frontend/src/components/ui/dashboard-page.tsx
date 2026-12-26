import React, { useState, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { LogOut, ExternalLink, ShieldCheck, MessageSquare, X, ArrowRight, Bot, Sparkles, BarChart2, PieChart, Activity, RefreshCw, Mic, MicOff, Plus, Settings2, Volume2, VolumeX, KeyRound } from 'lucide-react'
import { getEnvStreamlitUrl, getStreamlitEmbedUrl, getStreamlitUrl, isLocalHost, saveStreamlitUrl } from '@/config'

type Language = 'en' | 'kn' | 'hi'

const GROQ_DEFAULT_MODELS = [
  'llama-3.3-70b-versatile',
  'llama-3.1-8b-instant',
  'openai/gpt-oss-120b',
  'openai/gpt-oss-20b'
]

interface ChatMessage {
  id: string
  role: 'bot' | 'user'
  text: string
  time: string
  chartType?: 'models' | 'vectors' | 'loss' | 'severity' | 'herd'
  modelSource?: 'groq' | 'offline_kb'
}

export function DashboardPage() {
  const navigate = useNavigate()
  const [user, setUser] = useState<{ email: string; name: string } | null>(null)
  const [chatOpen, setChatOpen] = useState(false)
  const [lang, setLang] = useState<Language>(() => {
    return (localStorage.getItem('app_lang') as Language) || 'en'
  })
  const [inputMsg, setInputMsg] = useState('')
  const [isTyping, setIsTyping] = useState(false)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const messagesEndRef = useRef<HTMLDivElement>(null)

  // Speech-to-Text (Voice Recognition) & Text-to-Speech (Read Aloud) state
  const [isListening, setIsListening] = useState(false)
  const recognitionRef = useRef<any>(null)
  const [autoSpeak, setAutoSpeak] = useState<boolean>(() => {
    try { return localStorage.getItem('bovine_auto_speak') === '1' } catch { return false }
  })
  const [speakingMsgId, setSpeakingMsgId] = useState<string | null>(null)
  const handleSendRef = useRef<(textToSend?: string, forceChart?: 'models' | 'vectors' | 'loss' | 'severity' | 'herd', viaVoice?: boolean) => void>(() => {})

  const stopSpeaking = () => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel()
    }
    setSpeakingMsgId(null)
  }

  const speakBotReply = (rawText: string, msgId: string, speechLangOverride?: Language) => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window) || typeof window.SpeechSynthesisUtterance !== 'function') {
      return
    }
    const clean = rawText
      .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
      .replace(/[*_`#>]+/g, ' ')
      .replace(/[\u{1F300}-\u{1FAFF}\u2600-\u27BF\uFE0F]/gu, ' ')
      .replace(/\s+/g, ' ')
      .trim()
    if (!clean) return

    const targetLang = speechLangOverride || lang
    const bcp47 = targetLang === 'kn' ? 'kn-IN' : targetLang === 'hi' ? 'hi-IN' : 'en-IN'
    window.speechSynthesis.cancel()
    window.setTimeout(() => {
      const utterance = new window.SpeechSynthesisUtterance(clean)
      utterance.lang = bcp47
      const voices = window.speechSynthesis.getVoices() || []
      const base = bcp47.split('-')[0]
      const matched = voices.find((v) => v.lang.toLowerCase() === bcp47.toLowerCase()) || voices.find((v) => v.lang.toLowerCase().startsWith(base))
      if (matched) utterance.voice = matched
      utterance.onend = () => setSpeakingMsgId((prev) => (prev === msgId ? null : prev))
      utterance.onerror = () => setSpeakingMsgId((prev) => (prev === msgId ? null : prev))
      setSpeakingMsgId(msgId)
      window.speechSynthesis.speak(utterance)
    }, 30)
  }

  useEffect(() => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.getVoices()
    }
    return () => {
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel()
      }
      if (recognitionRef.current) {
        try { recognitionRef.current.abort() } catch {}
      }
    }
  }, [])

  // Groq AI state
  const [groqApiKey, setGroqApiKey] = useState<string>(() => {
    const envKey = (import.meta.env.VITE_GROQ_API_KEY || '').trim()
    if (envKey) return envKey
    try { return (localStorage.getItem('groq_api_key') || '').trim() } catch { return '' }
  })
  const [keyDraft, setKeyDraft] = useState<string>(groqApiKey)
  const [showKeyConfig, setShowKeyConfig] = useState<boolean>(false)
  const [groqStatus, setGroqStatus] = useState<'connected' | 'checking' | 'offline'>('offline')
  const [groqModels, setGroqModels] = useState<string[]>([])
  const [selectedModel, setSelectedModel] = useState<string>('llama-3.3-70b-versatile')

  // Streamlit backend URL resolution (VITE_STREAMLIT_URL in prod, localhost:8501 locally)
  const [streamlitUrl, setStreamlitUrl] = useState<string>(() => getStreamlitUrl())
  const [streamlitInput, setStreamlitInput] = useState<string>(() => getStreamlitUrl())
  const [editingBackend, setEditingBackend] = useState(false)
  const envStreamlitConfigured = Boolean(getEnvStreamlitUrl())
  const streamlitEmbedUrl = getStreamlitEmbedUrl(streamlitUrl)

  const handleSaveStreamlitUrl = (e: React.FormEvent) => {
    e.preventDefault()
    const cleaned = streamlitInput.trim()
    if (!cleaned || (!cleaned.startsWith('https://') && !cleaned.startsWith('http://'))) {
      return
    }
    const saved = saveStreamlitUrl(cleaned)
    setStreamlitUrl(saved)
    setStreamlitInput(saved)
    setEditingBackend(false)
  }

  useEffect(() => {
    const raw = localStorage.getItem('auth_user')
    if (raw) {
      try {
        setUser(JSON.parse(raw))
      } catch (e) {
        setUser({ email: 'kuvaleshcd@gmail.com', name: 'Kuvalesh CD' })
      }
    } else {
      setUser({ email: 'kuvaleshcd@gmail.com', name: 'Kuvalesh CD' })
    }
  }, [])

  // Discover active Groq chat models when an API key is configured
  const checkGroq = async (overrideKey?: string) => {
    const activeKey = (overrideKey !== undefined ? overrideKey : groqApiKey).trim()
    if (!activeKey) {
      setGroqModels([])
      setGroqStatus('offline')
      return
    }
    setGroqStatus('checking')
    const headers: Record<string, string> = {
      Authorization: `Bearer ${activeKey}`,
      Accept: 'application/json'
    }
    const skipTokens = ['whisper', 'playai', 'tts', 'guard', 'safeguard', 'orpheus']
    try {
      let res: Response | null = null
      if (import.meta.env.DEV) {
        try {
          res = await fetch('/groq/openai/v1/models', { headers })
        } catch {
          res = null
        }
      }
      if (!res || !res.ok) {
        res = await fetch('https://api.groq.com/openai/v1/models', { headers })
      }

      if (res && res.ok) {
        const data = await res.json()
        const fetched: string[] = (data.data || [])
          .map((m: any) => m?.id)
          .filter((id: any): id is string => typeof id === 'string' && !skipTokens.some((tok) => id.toLowerCase().includes(tok)))
        const merged = fetched.length > 0
          ? [...GROQ_DEFAULT_MODELS.filter((m) => fetched.includes(m)), ...fetched.filter((m) => !GROQ_DEFAULT_MODELS.includes(m))]
          : [...GROQ_DEFAULT_MODELS]
        setGroqModels(merged)
        setGroqStatus('connected')
        setSelectedModel((prev) => (merged.includes(prev) ? prev : merged[0]))
        return
      }
      if (res && (res.status === 401 || res.status === 403)) {
        setGroqModels([])
        setGroqStatus('offline')
        return
      }
      setGroqModels([...GROQ_DEFAULT_MODELS])
      setGroqStatus('connected')
    } catch {
      setGroqModels([...GROQ_DEFAULT_MODELS])
      setGroqStatus('connected')
    }
  }

  useEffect(() => {
    checkGroq()
  }, [])

  useEffect(() => {
    const initialWelcome: Record<Language, string> = {
      en: "👋 Hello! I am Dr. Bovine AI powered by Groq AI. Ask me any question about cattle diseases (LSD, FMD, Mastitis, Tick Fever, Bloat, treatments, vaccines) or request visual charts!",
      kn: "👋 ನಮಸ್ಕಾರ! ನಾನು Groq AI ಆಧಾರಿತ ಡಾ. ಬೋವೈನ್ AI. ಹಸುಗಳ ಯಾವುದೇ ರೋಗಗಳು, ಚಿಕಿತ್ಸೆ, ಲಸಿಕೆಗಳ ಬಗ್ಗೆ ಪ್ರಶ್ನೆ ಕೇಳಿ ಅಥವಾ ನಕ್ಷೆಗಳನ್ನು ವೀಕ್ಷಿಸಿ!",
      hi: "👋 नमस्ते! मैं Groq AI द्वारा संचालित डॉ. बोवाइन AI हूँ। गाय व मवेशियों के किसी भी रोग, लक्षण, इलाज या चार्ट के बारे में पूछें!"
    }
    setMessages([
      {
        id: 'msg-0',
        role: 'bot',
        text: initialWelcome[lang],
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }
    ])
  }, [lang])

  useEffect(() => {
    if (chatOpen) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages, chatOpen])

  const handleLogout = () => {
    localStorage.removeItem('auth_user')
    navigate('/')
  }

  // Detect Kannada script or common Kannada transliteration
  const isKannadaText = (text: string) => {
    if (!text) return false
    if (/[\u0C80-\u0CFF]/.test(text)) return true
    const knKeywords = ['kannada', 'hasu', 'hasuvige', 'chikitshe', 'lakshana', 'gantu', 'jvara', 'lasike', 'haradu', 'hege', 'enu', 'yenu', 'yaake']
    const tokens = text.toLowerCase().split(/\s+/)
    return tokens.some(t => knKeywords.includes(t))
  }

  // Toggle Speech-to-Text (Microphone Recognition)
  const toggleListening = () => {
    if (isListening) {
      if (recognitionRef.current) {
        try {
          recognitionRef.current.stop()
        } catch (e) {
          console.warn(e)
        }
      }
      setIsListening(false)
      return
    }

    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!SpeechRecognition) {
      alert(
        lang === 'kn'
          ? "ನಿಮ್ಮ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಧ್ವನಿ ಗುರುತಿಸುವಿಕೆ (Speech Recognition) ಬೆಂಬಲವಿಲ್ಲ. ದಯವಿಟ್ಟು Google Chrome ಬಳಸಿ."
          : "Speech recognition is not supported in this browser. Please use Google Chrome or Edge."
      )
      return
    }

    try {
      const recognition = new SpeechRecognition()
      recognitionRef.current = recognition
      // Automatically adapt recognition language: Kannada (kn-IN), Hindi (hi-IN), English (en-IN)
      recognition.lang = lang === 'kn' ? 'kn-IN' : lang === 'hi' ? 'hi-IN' : 'en-IN'
      recognition.continuous = false
      recognition.interimResults = true
      recognition.maxAlternatives = 1

      recognition.onstart = () => {
        setIsListening(true)
      }

      recognition.onresult = (event: any) => {
        let interimTranscript = ''
        let finalTranscript = ''
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const piece = event.results[i][0]?.transcript || ''
          if (event.results[i].isFinal) {
            finalTranscript += piece
          } else {
            interimTranscript += piece
          }
        }
        if (finalTranscript.trim()) {
          const cleaned = finalTranscript.trim()
          setInputMsg('')
          setIsListening(false)
          try { recognition.stop() } catch {}
          handleSendRef.current(cleaned, undefined, true)
        } else if (interimTranscript) {
          setInputMsg(interimTranscript)
        }
      }

      recognition.onerror = (event: any) => {
        console.warn('Speech recognition error:', event.error)
        setIsListening(false)
      }

      recognition.onend = () => {
        setIsListening(false)
      }

      recognition.start()
    } catch (err) {
      console.error('Failed to start speech recognition', err)
      setIsListening(false)
    }
  }

  const handleSendMessage = async (textToSend?: string, forceChart?: 'models' | 'vectors' | 'loss' | 'severity' | 'herd', viaVoice: boolean = false) => {
    const query = textToSend || inputMsg
    if (!query.trim() && !forceChart) return

    const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      text: query,
      time: now
    }

    setMessages(prev => [...prev, userMsg])
    if (!textToSend) setInputMsg('')
    setIsTyping(true)

    // Auto-detect Kannada language from user's input
    const userWantsKannada = (lang === 'kn') || isKannadaText(query)
    const activeLang: Language = userWantsKannada ? 'kn' : lang
    if (userWantsKannada && lang !== 'kn') {
      setLang('kn')
      localStorage.setItem('app_lang', 'kn')
    }

    const qLower = query.toLowerCase()
    let detectedChart: 'models' | 'vectors' | 'loss' | 'severity' | 'herd' | undefined = forceChart

    if (!detectedChart) {
      if (qLower.includes('vector') || qLower.includes('spread') || qLower.includes('fly') || qLower.includes('mosquito') || qLower.includes('tick') || qLower.includes('stomoxys') || qLower.includes('ವಾಹಕ') || qLower.includes('ಪ್ರಸಾರ') || qLower.includes('ನೊಣ') || qLower.includes('ಸೊಳ್ಳೆ') || qLower.includes('वाहक')) {
        detectedChart = 'vectors'
      } else if (qLower.includes('sever') || qLower.includes('grade') || qLower.includes('stage') || qLower.includes('fao') || qLower.includes('burden') || qLower.includes('ಗಂಭೀರತೆ') || qLower.includes('ತೀವ್ರತೆ') || qLower.includes('ಶ್ರೇಣಿ') || qLower.includes('गंभीरता') || qLower.includes('ग्रेड')) {
        detectedChart = 'severity'
      } else if (qLower.includes('herd') || qLower.includes('plan') || qLower.includes('attack') || qLower.includes('cordon') || qLower.includes('biosecurity') || qLower.includes('ಮಂದೆ') || qLower.includes('ಯೋಜನೆ') || qLower.includes('ರಕ್ಷಣೆ') || qLower.includes('झुंड') || qLower.includes('योजना')) {
        detectedChart = 'herd'
      } else if (qLower.includes('loss') || qLower.includes('ನಷ್ಟ') || qLower.includes('लॉस')) {
        detectedChart = 'loss'
      } else if (qLower.includes('chart') || qLower.includes('graph') || qLower.includes('plot') || qLower.includes('accuracy') || qLower.includes('benchmark') || qLower.includes('cnn') || qLower.includes('model') || qLower.includes('ನಕ್ಷೆ') || qLower.includes('ಗ್ರಾಫ್') || qLower.includes('ಚಾಟ್') || qLower.includes('ನಿಖರತೆ') || qLower.includes('चार्ट') || qLower.includes('सटीकता')) {
        detectedChart = 'models'
      }
    }

    let replyText = ""
    let source: 'groq' | 'offline_kb' = 'offline_kb'

    // 1. Query Groq AI if an API key is available and not switched to Offline KB
    const activeGroqKey = groqApiKey.trim()
    if (activeGroqKey && groqStatus === 'connected' && selectedModel !== 'offline') {
      const systemPrompt = activeLang === 'kn'
        ? `ನೀವು ಡಾ. ಬೋವೈನ್ AI (Groq AI ಆಧಾರಿತ), ರೈತರು ಮತ್ತು ಪಶುವೈದ್ಯರಿಗಾಗಿ ಹಸುಗಳ ಎಲ್ಲಾ ರೋಗಗಳ ಪರಿಣಿತ AI ಸಹಾಯಕ.
ಕಡ್ಡಾಯ ಭಾಷಾ ನಿಯಮ: ನೀವು ಸಂಪೂರ್ಣವಾಗಿ ಶುದ್ಧ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಬೇಕು.
ಚರ್ಮ ಗಂಟು ರೋಗ (LSD), ಕಾಲು ಬಾಯಿ ಜ್ವರ (FMD), ಕೆಚ್ಚಲು ಬಾವು (Mastitis), ಗಂಟಲು ಬೇನೆ (HS), ಚಪ್ಪೆ ರೋಗ (BQ), ಉಣ್ಣೆ ಜ್ವರ, ಹಾಲಿನ ಜ್ವರ, ಹೊಟ್ಟೆ ಉಬ್ಬರ, ಲಸಿಕೆ, ಪೋಷಣೆ ಮತ್ತು ಚಿಕಿತ್ಸೆಯ ಬಗ್ಗೆ ನಿಖರ ಉತ್ತರ ನೀಡಿ. ತುರ್ತು ಸಹಾಯವಾಣಿ: 1962.`
        : `You are Dr. Bovine AI (powered by Groq AI), an expert veterinary clinical assistant answering all questions about cattle health and ALL bovine diseases—including Lumpy Skin Disease (LSD), Foot-and-Mouth Disease (FMD), Mastitis, Hemorrhagic Septicemia (HS), Black Quarter (BQ), Tick Fever (Theileriosis/Babesiosis), Milk Fever, Ketosis, Bloat, Brucellosis, Anthrax warnings, Ringworm, Calf Scours, vaccines, nutrition, and milk safety.
App Context: Built-in LSD detector uses MobileNetV2 (94.16% accuracy) + INT8 TFLite (2.73 MB) + Grad-CAM + Cow Species Gate. Emergency 24/7 Livestock Ambulance: 1962.
When the user asks for charts, acknowledge that the interactive chart renders below your response.
Respond in ${activeLang === 'hi' ? 'Hindi (हिन्दी)' : 'English'}. Keep answers clear, accurate, and actionable.`

      const promptToSend = activeLang === 'kn'
        ? `${query} (ದಯವಿಟ್ಟು ಕನ್ನಡದಲ್ಲೇ ಉತ್ತರಿಸಿ)`
        : query

      const conversation = [
        { role: 'system', content: systemPrompt },
        ...messages.slice(-4).map(m => ({
          role: m.role === 'user' ? 'user' : 'assistant',
          content: m.text
        })),
        { role: 'user', content: promptToSend }
      ]

      const candidateModels = [selectedModel, ...GROQ_DEFAULT_MODELS.filter((m) => m !== selectedModel)]
      for (const candidateModel of candidateModels) {
        try {
          const reqBody = {
            model: candidateModel,
            messages: conversation,
            temperature: 0.25,
            max_tokens: 350,
            stream: false
          }

          let response: Response | null = null
          if (import.meta.env.DEV) {
            try {
              response = await fetch('/groq/openai/v1/chat/completions', {
                method: 'POST',
                headers: {
                  'Content-Type': 'application/json',
                  Authorization: `Bearer ${activeGroqKey}`
                },
                body: JSON.stringify(reqBody)
              })
            } catch {
              response = null
            }
          }
          if (!response || (!response.ok && response.status !== 400 && response.status !== 401 && response.status !== 403 && response.status !== 404)) {
            response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                Authorization: `Bearer ${activeGroqKey}`
              },
              body: JSON.stringify(reqBody)
            })
          }

          if (response && response.ok) {
            const data = await response.json()
            replyText = (data.choices?.[0]?.message?.content || '').trim()
            if (replyText) {
              source = 'groq'
              break
            }
          } else if (response && (response.status === 400 || response.status === 404)) {
            continue
          } else if (response && (response.status === 401 || response.status === 403)) {
            setGroqStatus('offline')
            break
          } else {
            break
          }
        } catch (err) {
          console.warn('Groq AI chat failed, using offline veterinary KB fallback', err)
          break
        }
      }
    }

    // 2. Fallback to deterministic offline veterinary knowledge base if Groq returned empty
    if (!replyText) {
      source = 'offline_kb'
      if (detectedChart === 'vectors') {
        replyText = lang === 'kn'
          ? "🥧 **ರೋಗ ಹರಡುವ ವಾಹಕಗಳ ನಕ್ಷೆ:** ಕಚ್ಚುವ ನೊಣಗಳು (Stomoxys) ಶೇ. 52 ಕ್ಕಿಂತ ಹೆಚ್ಚು ಪ್ರಮುಖ ವಾಹಕಗಳಾಗಿವೆ:"
          : lang === 'hi'
          ? "🥧 **रोग प्रसार वाहक चार्ट:** खून चूसने वाली मक्खियां (Stomoxys) 52% से अधिक प्रसार के लिए जिम्मेदार हैं:"
          : "🥧 **LSD Transmission Vectors Breakdown:** Stable flies (*Stomoxys*) contribute over 52% of mechanical transmission:"
      } else if (detectedChart === 'loss') {
        replyText = lang === 'kn'
          ? "📉 **ಮಾದರಿ ಪರೀಕ್ಷಾ ನಷ್ಟ (Loss) ಗ್ರಾಫ್:** MobileNetV2 ಅತ್ಯಂತ ಕಡಿಮೆ ನಷ್ಟ (0.1671) ದಾಖಲಿಸಿದೆ:"
          : lang === 'hi'
          ? "📉 **मॉडल परीक्षण हानि (Loss) चार्ट:** MobileNetV2 का लॉस सबसे कम (0.1671) है:"
          : "📉 **Model Test Loss Comparison:** MobileNetV2 achieves the lowest cross-entropy test loss (0.1671):"
      } else if (detectedChart === 'severity') {
        replyText = lang === 'kn'
          ? "🩺 **FAO / WOAH ಕ್ಲಿನಿಕಲ್ ಗಂಭೀರತೆ ಶ್ರೇಣೀಕರಣ:**\n• **ಗ್ರೇಡ್ 0:** 0% ಗಾಯಗಳು, ಸಾಮಾನ್ಯ.\n• **ಗ್ರೇಡ್ 1:** <12% ಚರ್ಮ ಗಾಯ, 21 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್.\n• **ಗ್ರೇಡ್ 2:** 12-28% ಚರ್ಮ ಗಾಯ, 28 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್.\n• **ಗ್ರೇಡ್ 3:** >28% ತೀವ್ರ ಗಾಯ, 42 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್ + 1962 ಆಂಬ್ಯುಲೆನ್ಸ್."
          : lang === 'hi'
          ? "🩺 **FAO / WOAH क्लिनिकल गंभीरता ग्रेडिंग प्रणाली:**\n• **ग्रेड 0:** 0% घाव, 100% सामान्य।\n• **ग्रेड 1:** <12% त्वचा प्रभावित, 21 दिन क्वारंटाइन।\n• **ग्रेड 2:** 12-28% त्वचा प्रभावित, 28 दिन क्वारंटाइन।\n• **ग्रेड 3:** >28% गंभीर घाव, 42 दिन क्वारंटाइन + 1962 सहायता।"
          : "🩺 **FAO / WOAH Clinical Severity Grading Matrix:**\n• **Grade 0 (Normal):** 0% lesion burden, healthy.\n• **Grade 1 (Mild):** <12% dermis coverage, 21-day quarantine.\n• **Grade 2 (Moderate):** 12-28% coverage, 28-day quarantine, prophylactic antibiotics.\n• **Grade 3 (Severe):** >28% coverage, 42-day quarantine, emergency 1962 dispatch."
      } else if (detectedChart === 'herd') {
        replyText = lang === 'kn'
          ? "🐄 **ಮಂದೆ ಹರಡುವಿಕೆ ಅಪಾಯ ಮತ್ತು 4-ಹಂತಗಳ ಕ್ರಿಯಾ ಯೋಜನೆ:**\n• ಅನ್-ಮಿಟಿಗೇಟೆಡ್ ಸೋಂಕು: ಶೇ. 74% ಮಂದೆ ಬಾಧಿತ.\n• 4-ಹಂತಗಳ ನಿಯಂತ್ರಣ ಯೋಜನೆ: ಶೇ. 18% ಕ್ಕೆ ನಿಯಂತ್ರಣ (82% ರಕ್ಷಣೆ)!"
          : lang === 'hi'
          ? "🐄 **झुंड संचरण जोखिम एवं 4-चरणीय जैव-सुरक्षा योजना:**\n• अनियंत्रित प्रसार: 74% मवेशी प्रभावित।\n• 4-चरणीय कार्य योजना: केवल 18% तक सीमित (82% झुंड सुरक्षित)!"
          : "🐄 **Herd Contagion Risk & 4-Phase Biosecurity Roadmap:**\n• Unmitigated Outbreak: 74% attack rate across the herd.\n• 4-Phase Mitigated Action: Confined to 18% (82% of herd protected)!"
      } else if (detectedChart === 'models') {
        replyText = lang === 'kn'
          ? "📊 **CNN ಮಾದರಿಗಳ ನಿಖರತೆಯ ನಕ್ಷೆ:** MobileNetV2 94.16% ನೊಂದಿಗೆ ಅಗ್ರಸ್ಥಾನದಲ್ಲಿದೆ:"
          : lang === 'hi'
          ? "📊 **CNN मॉडल सटीकता चार्ट:** MobileNetV2 94.16% सटीकता के साथ शीर्ष पर है:"
          : "📊 **CNN Architectures Benchmark Chart:** MobileNetV2 achieves top diagnostic accuracy at 94.16%:"
      } else if (qLower.includes('symptom') || qLower.includes('nodule') || qLower.includes('fever') || qLower.includes('ಲಕ್ಷಣ') || qLower.includes('ಗಂಟು') || qLower.includes('लक्षण')) {
        replyText = lang === 'kn'
          ? "🌡️ **ಮುಖ್ಯ ಲಕ್ಷಣಗಳು:** ತಲೆ, ಕುತ್ತಿಗೆ ಹಾಗೂ ಕಾಲುಗಳ ಮೇಲೆ 2–5 ಸೆಂ.ಮೀ ದುಂಡಗಿನ ಗಂಟುಗಳು, 104°F-106.7°F ತೀವ್ರ ಜ್ವರ, ಜೊಲ್ಲು ಸುರಿಸುವುದು ಮತ್ತು ಹಾಲಿನ ಇಳುವರಿ ಹಠಾತ್ ಕುಸಿತ."
          : lang === 'hi'
          ? "🌡️ **मुख्य लक्षण:** त्वचा पर 2-5 सेमी की गोल गांठें, 104°F-106.7°F तेज बुखार, मुंह से लार बहना और दूध उत्पादन में भारी गिरावट।"
          : "🌡️ **Key Symptoms:** 2–5 cm circumscribed cutaneous nodules on head, neck, udder, and limbs; high fever (>104°F / 40°C); swollen lymph nodes; excessive salivation; and sudden drop in milk yield."
      } else if (qLower.includes('treat') || qLower.includes('cure') || qLower.includes('medicine') || qLower.includes('ಚಿಕಿತ್ಸೆ') || qLower.includes('ಇಲಾಜು') || qLower.includes('इलाज')) {
        replyText = lang === 'kn'
          ? "💊 **ಚಿಕಿತ್ಸೆ:** ನೇರ ಆಂಟಿವೈರಲ್ ಔಷಧವಿಲ್ಲ. ಸೋಂಕಿತ ಹಸುವನ್ನು ತಕ್ಷಣ ಪ್ರತ್ಯೇಕಿಸಿ, ಜ್ವರಕ್ಕೆ ಮೆಲೋಕ್ಸಿಕಾಮ್ ನೀಡಿ, ಗಾಯಗಳಿಗೆ ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್ ಸಿಂಪಡಿಸಿ."
          : lang === 'hi'
          ? "💊 **उपचार:** कोई सीधा एंटीवायरल नहीं है। मवेशी को तुरंत अलग करें, बुखार के लिए दर्द निवारक (NSAIDs) दें और घावों पर पोवीडोन आयोडीन लगाएं।"
          : "💊 **Treatment Protocol:** No direct antiviral exists. Strict quarantine is required. Administer NSAIDs (Meloxicam) for fever, apply topical Povidone-iodine to open lesions, and broad-spectrum antibiotics to stop secondary bacterial infection."
      } else if (qLower.includes('vaccine') || qLower.includes('vaccination') || qLower.includes('lumpi') || qLower.includes('goat pox') || qLower.includes('ಲಸಿಕೆ') || qLower.includes('टीका')) {
        replyText = lang === 'kn'
          ? "💉 **ಲಸಿಕೆ ಶಿಫಾರಸು:** ಗೋಟ್ ಪಾಕ್ಸ್ ಲಸಿಕೆ (10x ಡೋಸ್) ಅಥವಾ ಲುಂಪಿ-ಪ್ರೊವ್ಯಾಕ್‌ಇಂಡ್ ಲಸಿಕೆಯನ್ನು 5–10 ಕಿ.ಮೀ ವ್ಯಾಪ್ತಿಯಲ್ಲಿ ನೀಡಬೇಕು."
          : lang === 'hi'
          ? "💉 **टीकाकरण:** गोट पॉक्स वैक्सीन (10x खुराक) या Lumpi-ProVacInd 5–10 किमी के दायरे में सभी स्वस्थ मवेशियों को लगवाएं।"
          : "💉 **Vaccination Protocol:** Administer homologous *Lumpi-ProVacInd* or authorized Goat Pox Vaccine (10x dosage) across a 5–10 km containment ring around active cases."
      } else if (qLower.includes('milk') || qLower.includes('boil') || qLower.includes('dairy') || qLower.includes('ಹಾಲು') || qLower.includes('दूध')) {
        replyText = lang === 'kn'
          ? "🥛 **ಹಾಲಿನ ಸುರಕ್ಷತೆ:** LSD ಹಾಲು ಮನುಷ್ಯರಿಗೆ ರೋಗ ಹರಡುವುದಿಲ್ಲ; ಹಾಲನ್ನು ಚೆನ್ನಾಗಿ ಕುದಿಸಿ ಬಳಸುವುದು ಸುರಕ್ಷಿತ (ಆಂಟಿಬಯೋಟಿಕ್ ಅವಧಿ ಗಮನಿಸಿ)."
          : lang === 'hi'
          ? "🥛 **दूध की सुरक्षा:** अच्छी तरह उबालने के बाद दूध पूरी तरह सुरक्षित है; LSD मनुष्यों में नहीं फैलती।"
          : "🥛 **Milk Safety:** Boiling or pasteurizing milk completely inactivates LSD virus; LSD does not infect humans (observe drug withdrawal times during antibiotics)."
      } else if (qLower.includes('human') || qLower.includes('people') || qLower.includes('zoonotic') || qLower.includes('ಮನುಷ್ಯ') || qLower.includes('इंसान')) {
        replyText = lang === 'kn'
          ? "👨‍🌾 **ಮನುಷ್ಯರಿಗೆ ಅಪಾಯವಿದೆಯೇ?** ಇಲ್ಲ, LSD ಹಸು ಮತ್ತು ಎಮ್ಮೆಗಳಿಗೆ ಮಾತ್ರ ಬರುತ್ತದೆ; ಮನುಷ್ಯರಿಗೆ ಹರಡುವುದಿಲ್ಲ."
          : lang === 'hi'
          ? "👨‍🌾 **इंसानों के लिए सुरक्षा:** नहीं, LSD ज़ूनोटिक नहीं है और मनुष्यों में नहीं फैलती।"
          : "👨‍🌾 **Non-Zoonotic Safety:** LSD strictly infects cattle and water buffaloes — humans cannot catch it from contact or boiled dairy."
      } else if (qLower.includes('prevent') || qLower.includes('quarantine') || qLower.includes('biosecurity') || qLower.includes('protect') || qLower.includes('ತಡೆಗಟ್ಟ') || qLower.includes('रोकथाम') || qLower.includes('बचाव')) {
        replyText = lang === 'kn'
          ? "🛡️ **ರಕ್ಷಣಾ ಕ್ರಮಗಳು:** ಸೋಂಕಿತ ಹಸುವನ್ನು 28–42 ದಿನ ಪ್ರತ್ಯೇಕಿಸಿ, ಕೊಟ್ಟಿಗೆಗೆ 2% ಸೋಡಿಯಂ ಹೈಪೋಕ್ಲೋರೈಟ್ ಹಾಗೂ ನೊಣ-ನಿವಾರಕ ಸಿಂಪಡಿಸಿ, ಪ್ರತ್ಯೇಕ ಸೂಜಿ ಬಳಸಿ."
          : lang === 'hi'
          ? "🛡️ **रोकथाम:** संक्रमित मवेशी को 28–42 दिन अलग रखें, शेड को कीटाणुरहित करें, मक्खी-मच्छर स्प्रे करें और नई सुई ही इस्तेमाल करें।"
          : "🛡️ **Prevention & Biosecurity:** Quarantine suspect cattle 28–42 days, disinfect sheds with 2% hypochlorite, spray pyrethroid fly/mosquito repellents, and never reuse hypodermic needles."
      } else if (qLower.includes('recover') || qLower.includes('how long') || qLower.includes('duration') || qLower.includes('mortality') || qLower.includes('ಗುಣಮುಖ') || qLower.includes('ठीक')) {
        replyText = lang === 'kn'
          ? "⏳ **ಚೇತರಿಕೆ ಅವಧಿ:** ಸೌಮ್ಯ ಪ್ರಕರಣಗಳು 2–3 ವಾರಗಳಲ್ಲಿ ಮತ್ತು ಗಾಯಗಳು 4–6 ವಾರಗಳಲ್ಲಿ ಗುಣವಾಗುತ್ತವೆ; ಮರಣ ಪ್ರಮಾಣ ಶೇ. 1–5% ಮಾತ್ರ."
          : lang === 'hi'
          ? "⏳ **रिकवरी समय:** हल्के मामले 2–3 सप्ताह में और घाव 4–6 सप्ताह में ठीक होते हैं; समय पर देखभाल से मृत्यु दर 1–5% रहती है।"
          : "⏳ **Recovery & Prognosis:** Mild cases recover in 2–3 weeks, while dermal nodules heal in 4–6 weeks. Mortality stays low (1%–5%) with supportive care."
      } else if (qLower.includes('feed') || qLower.includes('food') || qLower.includes('diet') || qLower.includes('nutrition') || qLower.includes('ಆಹಾರ') || qLower.includes('ಮೇವು') || qLower.includes('चारा')) {
        replyText = lang === 'kn'
          ? "🌾 **ಆಹಾರ ಆರೈಕೆ:** ಕತ್ತರಿಸಿದ ಹಸಿರು ಮೇವು, ನೆನೆಸಿದ ಹಿಂಡಿ-ಬೂಸಾ ಗಂಜಿ, ಬೆಲ್ಲದ ನೀರು ಹಾಗೂ ಖನಿಜ ಮಿಶ್ರಣ ನೀಡಿ."
          : lang === 'hi'
          ? "🌾 **आहार सहायता:** नरम हरा चारा, भीगी खली, चोकर दलिया और गुड़-इलेक्ट्रोलाइट पानी पिलाएं।"
          : "🌾 **Nutritional Support:** Offer soft chopped green fodder, soaked oilcake mash, lukewarm water with jaggery/electrolytes, and daily Zinc + mineral mixture."
      } else if (qLower.includes('hospital') || qLower.includes('clinic') || qLower.includes('1962') || qLower.includes('ಆಸ್ಪತ್ರೆ') || qLower.includes('ಅಸ್ಪತಾಲ್') || qLower.includes('अस्पताल')) {
        replyText = lang === 'kn'
          ? "🏥 **ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು & 1962 ಸಹಾಯವಾಣಿ:**\n- **ರಾಷ್ಟ್ರೀಯ ಟೋಲ್-ಫ್ರೀ ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್ (24x7):** 📞 **1962** (ಮನೆಬಾಗಿಲಿಗೆ ಸೇವೆ)\n- **ಕರ್ನಾಟಕ ಪಶುಸಂಗೋಪನೆ:** **8277100200**"
          : lang === 'hi'
          ? "🏥 **नजदीकी पशु अस्पताल एवं 1962 हेल्पलाइन:**\n- **राष्ट्रीय टोल-फ्री पशु एम्बुलेंस (24x7):** 📞 **1962**\n- **कर्नाटक पशुपालन हेल्पलाइन:** **8277100200**"
          : "🏥 **Nearest Veterinary Hospitals & Emergency Dispatch:**\n- **National Livestock Emergency Helpline (24x7):** 📞 **1962** (Toll-Free Doorstep Ambulance)\n- **Karnataka State Helpline:** **8277100200**"
      } else if (qLower.includes('fmd') || qLower.includes('mastitis') || qLower.includes('bloat') || qLower.includes('tick') || qLower.includes('anthrax') || qLower.includes('milk fever') || qLower.includes('disease')) {
        replyText = lang === 'kn'
          ? "🩺 **ಇತರ ಜಾನುವಾರು ರೋಗಗಳು:** ಕಾಲು ಬಾಯಿ ಜ್ವರ (FMD - ಬಾಯಿ/ಗೊರಸು ಹುಣ್ಣು), ಕೆಚ್ಚಲು ಬಾವು (Mastitis - ಕೆಚ್ಚಲು ಊತ), ಉಣ್ಣೆ ಜ್ವರ ಮತ್ತು ಹೊಟ್ಟೆ ಉಬ್ಬರ ಕುರಿತು ಪ್ರಾಥಮಿಕ ಚಿಕಿತ್ಸೆಗೆ ತಕ್ಷಣ 1962 ಪಶು ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ. ಎಲ್ಲಾ ರೋಗಗಳ ವಿವರವಾದ ಉತ್ತರಗಳಿಗೆ ಮೇಲಿನ 🔑 ಕೀ ಬಟನ್ ಮೂಲಕ Groq AI ಕೀ ಸೇರಿಸಿ."
          : lang === 'hi'
          ? "🩺 **मवेशियों के अन्य रोग:** खुरपका-मुंहपका (FMD), थनैला (Mastitis), टिक फीवर और आफरा (Bloat) जैसे रोगों में तुरंत **1962** पर पशु चिकित्सक से सलाह लें। सभी रोगों के विस्तृत AI उत्तरों के लिए ऊपर 🔑 बटन से अपना Groq AI Key जोड़ें।"
          : "🩺 **Cattle Diseases Quick Guide:** For FMD (mouth/hoof blisters), Mastitis (hot swollen udder), Tick Fever (dark urine/anemia), HS/BQ (neck/leg swelling), or Bloat, isolate immediately and call **1962**. Add your `gsk_...` API key via the 🔑 icon above so Groq AI can answer every disease question in detail."
      } else if (qLower.includes('what is') || qLower.includes('about lsd') || qLower.includes('lumpy') || qLower.includes('capripox') || qLower.includes('ಎಂದರೇನು') || qLower.includes('क्या है')) {
        replyText = lang === 'kn'
          ? "🐄 **ಚರ್ಮ ಗಂಟು ರೋಗ (LSD):** ಇದು ಕ್ಯಾಪ್ರಿಪಾಕ್ಸ್ ವೈರಸ್‌ನಿಂದ ಹಸು ಮತ್ತು ಎಮ್ಮೆಗಳಲ್ಲಿ ಹರಡುವ ಸಾಂಕ್ರಾಮಿಕ ಚರ್ಮ ರೋಗ; ಮನುಷ್ಯರಿಗೆ ಹರಡುವುದಿಲ್ಲ."
          : lang === 'hi'
          ? "🐄 **लंपी स्किन डिजीज (LSD):** यह कैप्रिपॉक्स वायरस से गायों और भैंसों में फैलने वाला संक्रामक चर्म रोग है; यह इंसानों में नहीं फैलता।"
          : "🐄 **What is LSD?** Lumpy Skin Disease is an acute viral disease caused by *Capripoxvirus* affecting cattle and buffaloes, spread primarily by biting flies and mosquitoes (not zoonotic)."
      } else {
        replyText = lang === 'kn'
          ? `"${query}" ಬಗ್ಗೆ ಆಫ್‌ಲೈನ್‌ನಲ್ಲಿ ನಿಖರ ಮಾಹಿತಿ ಸಿಗಲಿಲ್ಲ. ಎಲ್ಲಾ ಜಾನುವಾರು ರೋಗಗಳ ಪ್ರಶ್ನೆಗಳಿಗೆ ಮೇಲಿನ 🔑 ಬಟನ್ ಮೂಲಕ Groq AI ಕೀ ಸೇರಿಸಿ, ಅಥವಾ ಲಕ್ಷಣಗಳು, ಚಿಕಿತ್ಸೆ, ಲಸಿಕೆ, ಹಾಲು, ಆಹಾರ, 1962 ಕೇಳಿ.`
          : lang === 'hi'
          ? `"${query}" के लिए ऑफ़लाइन सटीक उत्तर नहीं मिला। सभी रोगों के विस्तृत उत्तरों के लिए ऊपर 🔑 बटन से अपना Groq AI Key जोड़ें या लक्षण, इलाज, टीका, दूध, 1962 के बारे में पूछें।`
          : `No exact offline entry found for "${query}". Click the 🔑 icon above to add your Groq API key (gsk_...) for answers to every cattle disease question, or ask about LSD symptoms, FMD, mastitis, vaccines, milk safety, nutrition, 1962 helpline, or charts.`
      }
    }

    setIsTyping(false)
    const botMsgId = `bot-${Date.now()}`
    setMessages(prev => [
      ...prev,
      {
        id: botMsgId,
        role: 'bot',
        text: replyText,
        chartType: detectedChart,
        modelSource: source,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }
    ])
    if (viaVoice || autoSpeak) {
      speakBotReply(replyText, botMsgId, activeLang)
    }
  }

  handleSendRef.current = handleSendMessage

  return (
    <div className="h-screen w-screen flex flex-col bg-white overflow-hidden relative">
      {/* Sleek Top Auth Status Bar */}
      <div className="h-10 bg-slate-900 text-white px-4 flex items-center justify-between text-xs z-50 shrink-0 border-b border-slate-800">
        <div className="flex items-center gap-2">
          <span className="text-sm">🐄</span>
          <span className="font-semibold text-slate-200">LSD AI Clinical Suite</span>
          <span className="hidden sm:inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
            <ShieldCheck className="w-3 h-3" />
            Authenticated Session
          </span>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-slate-400 hidden md:inline">
            Logged in as: <strong className="text-slate-200">{user?.name || user?.email || 'Kuvalesh CD'}</strong>
          </span>
          {!envStreamlitConfigured && streamlitUrl && (
            <button
              type="button"
              onClick={() => setEditingBackend(!editingBackend)}
              className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition cursor-pointer"
              title="Configure Streamlit Backend URL"
            >
              <Settings2 className="w-3 h-3" />
              <span className="hidden sm:inline">Backend URL</span>
            </button>
          )}
          {streamlitUrl && (
            <a
              href={streamlitUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-blue-600 hover:bg-blue-500 text-white font-medium transition"
            >
              Direct Window <ExternalLink className="w-3 h-3" />
            </a>
          )}
          <button
            onClick={handleLogout}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition cursor-pointer"
          >
            <LogOut className="w-3 h-3" />
            Sign Out
          </button>
        </div>
      </div>

      {/* Embedded Streamlit Application or Backend URL Setup */}
      <div className="flex-1 w-full h-[calc(100vh-2.5rem)] relative">
        {streamlitEmbedUrl && !editingBackend ? (
          <iframe
            src={streamlitEmbedUrl}
            title="Lumpy Skin Disease Detection"
            className="w-full h-full border-0"
            allow="camera; microphone; clipboard-write; display-capture"
          />
        ) : (
          <div className="h-full w-full flex items-center justify-center bg-slate-50 p-6">
            <div className="max-w-lg w-full bg-white rounded-2xl border border-slate-200 shadow-sm p-6 space-y-4">
              <div className="flex items-center gap-2 text-blue-700 font-bold text-base">
                <Settings2 className="w-5 h-5" />
                <span>Connect Streamlit Diagnostic Engine</span>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">
                Enter your deployed Streamlit Community Cloud URL (for example{' '}
                <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800">
                  https://your-app.streamlit.app
                </code>
                ), or set <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800">VITE_STREAMLIT_URL</code> in Vercel Environment Variables and redeploy.
              </p>
              <form onSubmit={handleSaveStreamlitUrl} className="space-y-3">
                <input
                  type="url"
                  required
                  value={streamlitInput}
                  onChange={(e) => setStreamlitInput(e.target.value)}
                  placeholder="https://your-app.streamlit.app"
                  className="w-full px-3.5 py-2.5 text-sm border border-slate-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none"
                />
                <div className="flex items-center gap-2">
                  <button
                    type="submit"
                    className="px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold transition cursor-pointer"
                  >
                    Connect Backend
                  </button>
                  {streamlitUrl && (
                    <button
                      type="button"
                      onClick={() => setEditingBackend(false)}
                      className="px-4 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold transition cursor-pointer"
                    >
                      Cancel
                    </button>
                  )}
                </div>
              </form>
            </div>
          </div>
        )}
      </div>

      {/* Floating Chatbot Bubble Trigger in Bottom-Right Corner */}
      <div className="fixed bottom-6 right-6 z-50">
        <button
          onClick={() => setChatOpen(!chatOpen)}
          className="w-14 h-14 rounded-full bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white shadow-2xl flex items-center justify-center transition-all hover:scale-105 cursor-pointer relative"
          aria-label="Open AI Veterinary Chatbot & Chart Bot"
        >
          {chatOpen ? (
            <X className="w-6 h-6" />
          ) : (
            <>
              <MessageSquare className="w-6 h-6" />
              <span
                className={`absolute -top-1 -right-1 w-4 h-4 rounded-full border-2 border-white ${
                  groqStatus === 'connected' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                }`}
                title={groqStatus === 'connected' ? 'Groq AI Active' : 'Offline Veterinary KB (Click 🔑 to connect Groq AI)'}
              ></span>
            </>
          )}
        </button>
      </div>

      {/* Floating Small Box in the Right Corner */}
      {chatOpen && (
        <div className="fixed bottom-24 right-6 w-96 max-w-[calc(100vw-3rem)] h-[540px] max-h-[calc(100vh-7.5rem)] bg-white rounded-2xl shadow-2xl border border-slate-200 flex flex-col z-50 overflow-hidden font-sans animate-in fade-in slide-in-from-bottom-6 duration-200">
          {/* Header with Title, Model Selector & Language */}
          <div className="bg-gradient-to-r from-blue-700 to-indigo-800 text-white p-3.5 flex items-center justify-between shrink-0 shadow-md">
            <div className="flex items-center gap-2">
              <div className="w-8 h-8 rounded-full bg-white/20 backdrop-blur-md flex items-center justify-center shrink-0">
                <Bot className="w-4 h-4 text-white" />
              </div>
              <div>
                <div className="flex items-center gap-1.5">
                  <h4 className="font-bold text-xs">Dr. Bovine AI & Chart Bot</h4>
                  <span
                    className={`w-2 h-2 rounded-full ${
                      groqStatus === 'connected' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                    }`}
                    title={groqStatus === 'connected' ? `Groq AI Active (${selectedModel})` : 'Offline KB'}
                  ></span>
                </div>
                <div className="flex items-center gap-1 text-[10px] text-blue-200">
                  <span>{groqStatus === 'connected' ? '⚡ Groq AI:' : '📶 Offline:'}</span>
                  {groqStatus === 'connected' && groqModels.length > 0 ? (
                    <select
                      value={selectedModel}
                      onChange={(e) => setSelectedModel(e.target.value)}
                      className="bg-black/30 text-white border border-white/20 rounded px-1 py-0 text-[10px] outline-none cursor-pointer max-w-[110px] truncate"
                    >
                      {groqModels.map((m) => (
                        <option key={m} value={m} className="text-black">
                          {m}
                        </option>
                      ))}
                      <option value="offline" className="text-black">Offline KB</option>
                    </select>
                  ) : (
                    <span className="text-[10px] font-medium text-amber-200">Veterinary KB</span>
                  )}
                  <button
                    type="button"
                    onClick={() => checkGroq()}
                    title="Refresh Groq AI connection"
                    className="p-0.5 hover:text-white transition cursor-pointer"
                  >
                    <RefreshCw className="w-2.5 h-2.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowKeyConfig(!showKeyConfig)}
                    title={groqApiKey ? "Update Groq API Key" : "Add Groq API Key"}
                    aria-label="Configure Groq API Key"
                    aria-expanded={showKeyConfig}
                    className="p-0.5 hover:text-white transition cursor-pointer"
                  >
                    <KeyRound className="w-2.5 h-2.5" />
                  </button>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  const next = !autoSpeak
                  setAutoSpeak(next)
                  try { localStorage.setItem('bovine_auto_speak', next ? '1' : '0') } catch {}
                  if (!next) stopSpeaking()
                }}
                aria-pressed={autoSpeak}
                aria-label={autoSpeak ? "Disable automatic voice replies" : "Enable automatic voice replies"}
                title={autoSpeak ? "Auto-speak replies: ON" : "Auto-speak replies: OFF"}
                className={`p-1 rounded transition cursor-pointer ${autoSpeak ? 'bg-emerald-500/30 text-emerald-100 ring-1 ring-emerald-300/60' : 'hover:bg-white/20 text-blue-100'}`}
              >
                {autoSpeak ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              </button>
              <select
                value={lang}
                onChange={(e) => {
                  const newL = e.target.value as Language
                  setLang(newL)
                  localStorage.setItem('app_lang', newL)
                }}
                className="bg-black/20 text-white border border-white/20 rounded px-1.5 py-0.5 text-xs outline-none cursor-pointer"
              >
                <option value="en" className="text-black">🇬🇧 EN</option>
                <option value="kn" className="text-black">🇮🇳 ಕನ್ನಡ</option>
                <option value="hi" className="text-black">🇮🇳 हिन्दी</option>
              </select>
              <button
                type="button"
                onClick={() => {
                  stopSpeaking()
                  setChatOpen(false)
                }}
                aria-label="Close Dr. Bovine AI chat"
                className="p-1 rounded hover:bg-white/20 transition cursor-pointer"
              >
                <X className="w-4 h-4 text-white" />
              </button>
            </div>
          </div>

          {/* Optional Inline Groq AI API Key Config Bar */}
          {showKeyConfig && (
            <form
              onSubmit={(e) => {
                e.preventDefault()
                const cleaned = keyDraft.trim()
                setGroqApiKey(cleaned)
                try {
                  if (cleaned) localStorage.setItem('groq_api_key', cleaned)
                  else localStorage.removeItem('groq_api_key')
                } catch {}
                setShowKeyConfig(false)
                checkGroq(cleaned)
              }}
              className="px-3 py-2 bg-slate-900 text-white border-b border-slate-700 flex items-center gap-1.5 shrink-0"
            >
              <input
                type="password"
                value={keyDraft}
                onChange={(e) => setKeyDraft(e.target.value)}
                placeholder="Paste Groq API key (gsk_...)"
                aria-label="Groq API key"
                className="flex-1 bg-slate-800 border border-slate-600 rounded px-2 py-1 text-[11px] text-white placeholder-slate-400 outline-none focus:border-blue-400"
              />
              <button
                type="submit"
                className="px-2.5 py-1 rounded bg-blue-600 hover:bg-blue-500 text-[11px] font-semibold text-white cursor-pointer"
              >
                Save
              </button>
            </form>
          )}

          {/* Quick Prompts Bar */}
          <div className="px-3 py-2 bg-slate-50 border-b border-slate-200 flex gap-1.5 overflow-x-auto text-[11px] shrink-0">
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "CNN ನಿಖರತೆ ನಕ್ಷೆ ತೋರಿಸಿ" : lang === 'hi' ? "CNN सटीकता चार्ट दिखाओ" : "Show Accuracy Chart", 'models')}
              className="px-2.5 py-1 rounded-full bg-blue-50 border border-blue-200 hover:border-blue-400 text-blue-700 whitespace-nowrap shadow-sm hover:bg-blue-100 transition cursor-pointer font-medium"
            >
              📊 {lang === 'kn' ? 'ನಿಖರತೆ ನಕ್ಷೆ' : lang === 'hi' ? 'सटीकता चार्ट' : 'Accuracy Chart'}
            </button>
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ರೋಗ ಹರಡುವ ವಾಹಕಗಳ ನಕ್ಷೆ" : lang === 'hi' ? "रोग प्रसार वाहक चार्ट" : "Vector Breakdown Chart", 'vectors')}
              className="px-2.5 py-1 rounded-full bg-indigo-50 border border-indigo-200 hover:border-indigo-400 text-indigo-700 whitespace-nowrap shadow-sm hover:bg-indigo-100 transition cursor-pointer font-medium"
            >
              🥧 {lang === 'kn' ? 'ವಾಹಕ ನಕ್ಷೆ' : lang === 'hi' ? 'वाहक चार्ट' : 'Vectors Chart'}
            </button>
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ಕ್ಲಿನಿಕಲ್ ಗಂಭೀರತೆ ಶ್ರೇಣೀಕರಣ ವಿವರ" : lang === 'hi' ? "क्लिनिकल गंभीरता ग्रेडिंग विवरण" : "Clinical Severity Grading Matrix", 'severity')}
              className="px-2.5 py-1 rounded-full bg-amber-50 border border-amber-200 hover:border-amber-400 text-amber-700 whitespace-nowrap shadow-sm hover:bg-amber-100 transition cursor-pointer font-medium"
            >
              🩺 {lang === 'kn' ? 'ಗಂಭೀರತೆ ಶ್ರೇಣಿ' : lang === 'hi' ? 'गंभीरता ग्रेड' : 'Severity Grading'}
            </button>
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ಮಂದೆ ಅಪಾಯ ಮತ್ತು ಕ್ರಿಯಾ ಯೋಜನೆ" : lang === 'hi' ? "झुंड जोखिम एवं कार्य योजना" : "Herd Risk & Biosecurity Plan", 'herd')}
              className="px-2.5 py-1 rounded-full bg-emerald-50 border border-emerald-200 hover:border-emerald-400 text-emerald-700 whitespace-nowrap shadow-sm hover:bg-emerald-100 transition cursor-pointer font-medium"
            >
              🐄 {lang === 'kn' ? 'ಮಂದೆ ಅಪಾಯ & ಯೋಜನೆ' : lang === 'hi' ? 'झुंड जोखिम & योजना' : 'Herd Risk & Plan'}
            </button>
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ಲಕ್ಷಣಗಳೇನು?" : lang === 'hi' ? "लक्षण क्या हैं?" : "What are the symptoms?")}
              className="px-2.5 py-1 rounded-full bg-white border border-slate-200 hover:border-blue-400 text-slate-700 whitespace-nowrap shadow-sm hover:bg-blue-50 transition cursor-pointer"
            >
              🌡️ {lang === 'kn' ? 'ಲಕ್ಷಣಗಳು' : lang === 'hi' ? 'लक्षण' : 'Symptoms'}
            </button>
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ಚಿಕಿತ್ಸೆ ಹೇಗೆ?" : lang === 'hi' ? "इलाज कैसे करें?" : "How to treat LSD?")}
              className="px-2.5 py-1 rounded-full bg-white border border-slate-200 hover:border-blue-400 text-slate-700 whitespace-nowrap shadow-sm hover:bg-blue-50 transition cursor-pointer"
            >
              💊 {lang === 'kn' ? 'ಚಿಕಿತ್ಸೆ' : lang === 'hi' ? 'उपचार' : 'Treatment'}
            </button>
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ಸಹಾಯವಾಣಿ ಸಂಖ್ಯೆ?" : lang === 'hi' ? "हेल्पलाइन नंबर?" : "Emergency helpline")}
              className="px-2.5 py-1 rounded-full bg-white border border-slate-200 hover:border-blue-400 text-slate-700 whitespace-nowrap shadow-sm hover:bg-blue-50 transition cursor-pointer"
            >
              📞 1962
            </button>
          </div>

          {/* Messages Feed */}
          <div className="flex-1 p-3 overflow-y-auto space-y-3 bg-slate-50/50 text-xs">
            {messages.map(m => (
              <div
                key={m.id}
                className={`flex gap-2 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {m.role === 'bot' && (
                  <div className="w-6 h-6 rounded-full bg-blue-100 flex items-center justify-center shrink-0 mt-0.5">
                    <Sparkles className="w-3.5 h-3.5 text-blue-600" />
                  </div>
                )}
                <div
                  className={`p-3 rounded-2xl max-w-[85%] leading-relaxed ${
                    m.role === 'user'
                      ? 'bg-blue-600 text-white rounded-br-xs shadow-sm'
                      : 'bg-white text-slate-800 border border-slate-200 rounded-bl-xs shadow-sm'
                  }`}
                >
                  <p className="whitespace-pre-wrap">{m.text}</p>

                  {/* Render Visual In-Chat Charts */}
                  {m.chartType === 'models' && (
                    <div className="mt-2.5 pt-2 border-t border-slate-100 space-y-1.5">
                      <div className="flex items-center justify-between text-[10px] font-semibold text-slate-500 mb-1">
                        <span>Model Architecture</span>
                        <span>Accuracy (%)</span>
                      </div>
                      {[
                        { name: 'MobileNetV2', acc: 94.16, color: 'bg-emerald-500', best: true },
                        { name: 'DenseNet-121', acc: 93.43, color: 'bg-teal-500' },
                        { name: 'Xception', acc: 91.97, color: 'bg-blue-500' },
                        { name: 'VGG19', acc: 89.78, color: 'bg-indigo-500' },
                        { name: 'InceptionV3', acc: 86.13, color: 'bg-amber-500' },
                        { name: 'ResNet50', acc: 60.58, color: 'bg-rose-500' },
                      ].map((item) => (
                        <div key={item.name} className="space-y-0.5">
                          <div className="flex justify-between items-center text-[10px]">
                            <span className="font-medium text-slate-700 flex items-center gap-1">
                              {item.name}
                              {item.best && (
                                <span className="text-[8px] bg-emerald-100 text-emerald-700 px-1 rounded font-bold">TOP</span>
                              )}
                            </span>
                            <span className="font-semibold text-slate-800">{item.acc}%</span>
                          </div>
                          <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className={`h-full ${item.color} rounded-full transition-all duration-500`}
                              style={{ width: `${item.acc}%` }}
                            ></div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {m.chartType === 'vectors' && (
                    <div className="mt-2.5 pt-2 border-t border-slate-100 space-y-1.5">
                      <div className="flex items-center justify-between text-[10px] font-semibold text-slate-500 mb-1">
                        <span>Transmission Vector</span>
                        <span>Share (%)</span>
                      </div>
                      {[
                        { name: 'Biting Stable Flies (Stomoxys)', share: 52, color: 'bg-rose-500' },
                        { name: 'Mosquitoes (Aedes/Culex)', share: 28, color: 'bg-amber-500' },
                        { name: 'Ticks (Rhipicephalus)', share: 14, color: 'bg-blue-500' },
                        { name: 'Direct Saliva & Contact', share: 6, color: 'bg-slate-400' },
                      ].map((item) => (
                        <div key={item.name} className="space-y-0.5">
                          <div className="flex justify-between items-center text-[10px]">
                            <span className="font-medium text-slate-700">{item.name}</span>
                            <span className="font-semibold text-slate-800">{item.share}%</span>
                          </div>
                          <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className={`h-full ${item.color} rounded-full transition-all duration-500`}
                              style={{ width: `${item.share}%` }}
                            ></div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {m.chartType === 'severity' && (
                    <div className="mt-2.5 pt-2 border-t border-slate-100 space-y-1.5">
                      <div className="flex items-center justify-between text-[10px] font-semibold text-slate-500 mb-1">
                        <span>Clinical Severity Stage</span>
                        <span>Quarantine Days</span>
                      </div>
                      {[
                        { name: 'Grade 0: Normal', days: '0 Days', burden: '0%', color: 'bg-emerald-500' },
                        { name: 'Grade 1: Mild', days: '21 Days', burden: '<12%', color: 'bg-blue-500' },
                        { name: 'Grade 2: Moderate', days: '28 Days', burden: '12-28%', color: 'bg-amber-500' },
                        { name: 'Grade 3: Severe', days: '42 Days', burden: '>28%', color: 'bg-rose-500' },
                      ].map((item) => (
                        <div key={item.name} className="flex items-center justify-between p-1 rounded bg-slate-50 text-[10px]">
                          <span className="font-medium text-slate-700 flex items-center gap-1.5">
                            <span className={`w-2 h-2 rounded-full ${item.color}`}></span>
                            {item.name}
                          </span>
                          <span className="font-bold text-slate-800">{item.days}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {m.chartType === 'herd' && (
                    <div className="mt-2.5 pt-2 border-t border-slate-100 space-y-2">
                      <div className="text-[10px] font-semibold text-slate-500">30-Day Outbreak Projection</div>
                      <div className="p-1.5 rounded bg-rose-50 border border-rose-100 text-[10px]">
                        <div className="flex justify-between font-semibold text-rose-700">
                          <span>🚨 Unmitigated Attack:</span>
                          <span>74% herd</span>
                        </div>
                        <div className="w-full h-1 bg-rose-200 rounded-full mt-1">
                          <div className="h-full bg-rose-600 rounded-full" style={{ width: '74%' }}></div>
                        </div>
                      </div>
                      <div className="p-1.5 rounded bg-emerald-50 border border-emerald-100 text-[10px]">
                        <div className="flex justify-between font-semibold text-emerald-700">
                          <span>🛡️ 4-Phase Mitigated:</span>
                          <span>18% (82% saved)</span>
                        </div>
                        <div className="w-full h-1 bg-emerald-200 rounded-full mt-1">
                          <div className="h-full bg-emerald-600 rounded-full" style={{ width: '18%' }}></div>
                        </div>
                      </div>
                    </div>
                  )}

                  <div className="flex items-center justify-between text-[9px] mt-1.5 text-slate-400">
                    <span>{m.modelSource === 'groq' ? '⚡ Groq AI' : '📶 Offline'}</span>
                    <div className="flex items-center gap-2">
                      {m.role === 'bot' && (
                        <button
                          type="button"
                          onClick={() => speakingMsgId === m.id ? stopSpeaking() : speakBotReply(m.text, m.id)}
                          aria-pressed={speakingMsgId === m.id}
                          aria-label={speakingMsgId === m.id ? "Stop reading message aloud" : "Read message aloud"}
                          className="inline-flex items-center gap-0.5 text-slate-500 hover:text-blue-600 transition cursor-pointer font-medium"
                        >
                          {speakingMsgId === m.id ? <VolumeX className="w-3 h-3 text-teal-600" /> : <Volume2 className="w-3 h-3" />}
                          <span>
                            {speakingMsgId === m.id
                              ? (lang === 'kn' ? 'ನಿಲ್ಲಿಸಿ' : lang === 'hi' ? 'रोकें' : 'Stop')
                              : (lang === 'kn' ? 'ಕೇಳಿ' : lang === 'hi' ? 'सुनें' : 'Listen')}
                          </span>
                        </button>
                      )}
                      <span>{m.time}</span>
                    </div>
                  </div>
                </div>
              </div>
            ))}
            {isTyping && (
              <div className="flex items-center gap-1.5 text-slate-400 text-[11px] p-2 bg-white rounded-xl w-max border border-slate-200">
                <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce"></div>
                <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce [animation-delay:0.2s]"></div>
                <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce [animation-delay:0.4s]"></div>
                <span>Dr. Bovine AI ({selectedModel}) is thinking...</span>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* ChatGPT-Style Input Bar with Speech-to-Text */}
          <div className="p-3 bg-white border-t border-slate-200 shrink-0">
            {isListening && (
              <div className="mb-2 flex items-center justify-between px-2.5 py-1 bg-red-50 border border-red-200 rounded-lg text-[11px] text-red-600 animate-pulse">
                <div className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-red-500 animate-ping"></span>
                  <span className="font-semibold">
                    {lang === 'kn' ? "🎙️ ಧ್ವನಿ ಆಲಿಸುತ್ತಿದೆ... ಮಾತನಾಡಿ (ಕನ್ನಡ)" : "🎙️ Listening... Speak your question now"}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={toggleListening}
                  className="text-[10px] text-red-700 underline font-medium cursor-pointer"
                >
                  {lang === 'kn' ? "ನಿಲ್ಲಿಸಿ" : "Stop"}
                </button>
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault()
                if (isListening && recognitionRef.current) {
                  recognitionRef.current.stop()
                }
                handleSendMessage()
              }}
              className="flex items-center gap-1 bg-slate-50 border border-slate-200 focus-within:border-[#0B57D0] focus-within:bg-white rounded-full pl-2.5 pr-1.5 py-1 transition shadow-xs"
            >
              <button
                type="button"
                onClick={() => handleSendMessage(undefined, 'models')}
                title={lang === 'kn' ? "ತ್ವರಿತ ನಕ್ಷೆ" : "Quick Chart Menu"}
                className="text-slate-400 hover:text-blue-600 transition p-1 rounded-lg hover:bg-slate-200/50 cursor-pointer shrink-0"
              >
                <Plus className="w-4 h-4" />
              </button>

              <input
                type="text"
                value={inputMsg}
                onChange={(e) => setInputMsg(e.target.value)}
                placeholder={
                  isListening
                    ? (lang === 'kn' ? "ಮಾತನಾಡಿ... ಧ್ವನಿ ಪಠ್ಯವಾಗುತ್ತಿದೆ..." : "Listening... speak now...")
                    : (lang === 'kn' ? "ಕನ್ನಡದಲ್ಲಿ ಕೇಳಿ ಅಥವಾ ಮಾತನಾಡಿ..." : lang === 'hi' ? "बोलें या प्रश्न टाइप करें..." : "Ask Dr. Bovine or speak with mic...")
                }
                className="flex-1 bg-transparent border-0 text-xs outline-none text-slate-800 placeholder-slate-400 py-1"
              />

              {/* Mic Speech-to-Text Button */}
              <button
                type="button"
                onClick={toggleListening}
                aria-pressed={isListening}
                aria-label={isListening ? "Stop voice input" : "Speak question with microphone"}
                title={isListening ? "Stop listening" : (lang === 'kn' ? "ಧ್ವನಿ ಮೂಲಕ ಪ್ರಶ್ನೆ ಕೇಳಿ (Speech to Text)" : "Ask with voice (Speech to Text)")}
                className={`w-8 h-8 rounded-full transition cursor-pointer flex items-center justify-center shrink-0 ${
                  isListening
                    ? "bg-red-100 text-red-700 animate-pulse ring-2 ring-red-300"
                    : "text-slate-500 hover:text-slate-800 hover:bg-slate-200/60"
                }`}
              >
                {isListening ? (
                  <MicOff className="w-4 h-4" />
                ) : (
                  <Mic className="w-4 h-4" />
                )}
              </button>

              {/* Circular Blue Arrow Send Button */}
              <button
                type="submit"
                aria-label="Send message"
                disabled={!inputMsg.trim()}
                className="w-8 h-8 rounded-full bg-[#0B57D0] hover:bg-[#0842A0] text-white flex items-center justify-center shrink-0 disabled:opacity-45 disabled:hover:bg-[#0B57D0] transition cursor-pointer shadow-xs"
              >
                <ArrowRight className="w-4 h-4" />
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}
