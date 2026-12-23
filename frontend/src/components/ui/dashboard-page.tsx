import React, { useState, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { LogOut, ExternalLink, ShieldCheck, MessageSquare, X, Send, Bot, Sparkles, BarChart2, PieChart, Activity, RefreshCw, Mic, MicOff, Plus, Settings2 } from 'lucide-react'
import { getEnvStreamlitUrl, getStreamlitEmbedUrl, getStreamlitUrl, isLocalHost, saveStreamlitUrl } from '@/config'

type Language = 'en' | 'kn' | 'hi'

interface ChatMessage {
  id: string
  role: 'bot' | 'user'
  text: string
  time: string
  chartType?: 'models' | 'vectors' | 'loss' | 'severity' | 'herd'
  modelSource?: 'ollama' | 'offline_kb'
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

  // Speech-to-Text (Voice Recognition) state
  const [isListening, setIsListening] = useState(false)
  const recognitionRef = useRef<any>(null)

  // Local LLM (Ollama) state
  const [ollamaStatus, setOllamaStatus] = useState<'connected' | 'checking' | 'offline'>('checking')
  const [ollamaModels, setOllamaModels] = useState<string[]>([])
  const [selectedModel, setSelectedModel] = useState<string>('llama3.2:latest')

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

  // Discover local Ollama models on mount (only in local/HTTP environments)
  const checkOllama = async () => {
    if (!import.meta.env.DEV && !isLocalHost() && window.location.protocol === 'https:') {
      setOllamaStatus('offline')
      return
    }
    setOllamaStatus('checking')
    try {
      let res: Response | null = null
      if (import.meta.env.DEV) {
        try {
          res = await fetch('/ollama/api/tags')
        } catch {
          res = null
        }
      }
      if (!res || !res.ok) {
        res = await fetch('http://127.0.0.1:11434/api/tags')
      }

      if (res && res.ok) {
        const contentType = res.headers.get('content-type') || ''
        if (!contentType.includes('application/json')) {
          setOllamaStatus('offline')
          return
        }
        const data = await res.json()
        const models = (data.models || []).map((m: any) => m.name)
        if (models.length > 0) {
          setOllamaModels(models)
          setOllamaStatus('connected')
          if (models.includes('llama3.2:latest')) {
            setSelectedModel('llama3.2:latest')
          } else if (models.includes('llama3:latest')) {
            setSelectedModel('llama3:latest')
          } else {
            setSelectedModel(models[0])
          }
          return
        }
      }
      setOllamaStatus('offline')
    } catch {
      setOllamaStatus('offline')
    }
  }

  useEffect(() => {
    checkOllama()
  }, [])

  useEffect(() => {
    const initialWelcome: Record<Language, string> = {
      en: "👋 Hello! I am Dr. Bovine AI, your intelligent veterinary chatbot & chart generator powered by local Ollama. Ask me any question or request visual charts (e.g. 'Show accuracy chart', 'What are LSD symptoms?').",
      kn: "👋 ನಮಸ್ಕಾರ! ನಾನು ಡಾ. ಬೋವೈನ್ AI, ನಿಮ್ಮ ಪಶುವೈದ್ಯಕೀಯ ಚಾಟ್‌ಬಾಟ್ ಮತ್ತು ನಕ್ಷೆ ಜನರೇಟರ್ (Ollama LLM). ನೀವು ಯಾವುದೇ ಪ್ರಶ್ನೆ ಕೇಳಬಹುದು ಅಥವಾ ನಕ್ಷೆಗಳನ್ನು ವೀಕ್ಷಿಸಬಹುದು!",
      hi: "👋 नमस्ते! मैं डॉ. बोवाइन AI हूँ, आपका पशु चिकित्सा चैटबॉट एवं चार्ट बॉट (Ollama LLM द्वारा संचालित)। आप मुझसे कोई भी सवाल पूछ सकते हैं या चार्ट मांग सकते हैं!"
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
        for (let i = event.resultIndex; i < event.results.length; i++) {
          interimTranscript += event.results[i][0].transcript
        }
        if (interimTranscript) {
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

  const handleSendMessage = async (textToSend?: string, forceChart?: 'models' | 'vectors' | 'loss' | 'severity' | 'herd') => {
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
    let source: 'ollama' | 'offline_kb' = 'offline_kb'

    // 1. Try local Ollama LLM if connected and not manually set to offline
    if (ollamaStatus === 'connected' && selectedModel !== 'offline') {
      try {
        const systemPrompt = activeLang === 'kn'
          ? `ನೀವು ಡಾ. ಬೋವೈನ್ AI (Dr. Bovine AI), ಕರ್ನಾಟಕದ ಹೈನುಗಾರರು ಮತ್ತು ಪಶುವೈದ್ಯರಿಗಾಗಿ ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಕುರಿತ ಪರಿಣಿತ AI ಸಹಾಯಕ.
ಕಡ್ಡಾಯ ಭಾಷಾ ನಿಯಮ: ನೀವು ಸಂಪೂರ್ಣವಾಗಿ ಶುದ್ಧ ಕನ್ನಡದಲ್ಲೇ (ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ) ಉತ್ತರಿಸಬೇಕು. ಯಾವುದೇ ಕಾರಣಕ್ಕೂ ಇಂಗ್ಲಿಷ್ ವಾಕ್ಯಗಳನ್ನು ಬಳಸಬೇಡಿ.
ಮುಖ್ಯ ಪಶುವೈದ್ಯಕೀಯ ಸತ್ಯಗಳು:
- LSD ಕ್ಯಾಪ್ರಿಪಾಕ್ಸ್ ವೈರಸ್‌ನಿಂದ ಹರಡುತ್ತದೆ; ಕಚ್ಚುವ ನೊಣಗಳು (ಶೇ. 52), ಸೊಳ್ಳೆಗಳು (ಶೇ. 28), ಉಣ್ಣೆಗಳು (ಶೇ. 14) ಪ್ರಮುಖ ವಾಹಕಗಳು.
- ಮುಖ್ಯ ಲಕ್ಷಣ: 104°F ಜ್ವರ, ಚರ್ಮದ ಮೇಲೆ 2-5 ಸೆಂ.ಮೀ ದುಂಡಗಿನ ಗಂಟುಗಳು, ಹಾಲಿನ ಇಳುವರಿ ಕುಸಿತ.
- ಚಿಕಿತ್ಸೆ: ಸೋಂಕಿತ ಹಸುವನ್ನು ಪ್ರತ್ಯೇಕಿಸಿ, ಜ್ವರಕ್ಕೆ ಮೆಲೋಕ್ಸಿಕಾಮ್, ಗಾಯಗಳಿಗೆ ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್.
- ಲಸಿಕೆ: ಗೋಟ್ ಪಾಕ್ಸ್ ಲಸಿಕೆ ಅಥವಾ ಲುಂಪಿ-ಪ್ರೊವ್ಯಾಕ್‌ಇಂಡ್.
- ತುರ್ತು ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್: 1962 (ಉಚಿತ ಟೋಲ್-ಫ್ರೀ).
ಸಂಕ್ಷಿಪ್ತವಾಗಿ, 2 ರಿಂದ 3 ಸ್ಪಷ್ಟ ಕನ್ನಡ ವಾಕ್ಯಗಳಲ್ಲಿ ಉತ್ತರಿಸಿ.`
          : `You are Dr. Bovine AI, an expert veterinary clinical assistant and epidemiological chart specialist for cattle and bovine Lumpy Skin Disease (LSD, Capripoxvirus, Neethling strain).
Always provide clinically accurate, structured, helpful guidance for field veterinarians and dairy farmers.
Key clinical facts:
- LSD is caused by Capripoxvirus and transmitted mechanically by stable flies (Stomoxys calcitrans 52%), mosquitoes (Aedes/Culex 28%), and ticks (14%).
- Symptoms: acute high fever (>40°C), firm cutaneous nodules (2-5 cm), sitfast necrosis, enlarged prescapular lymph nodes, milk drop.
- AI Model: MobileNetV2 with 94.16% test accuracy, compressed via INT8 quantization to 2.73 MB (5.5 ms CPU latency) for 100% offline field triage.
- Severity stages: Grade 0 (Negative), Grade 1 Mild (<12% dermis, 21-day quarantine), Grade 2 Moderate (12-28% dermis, 28-day quarantine), Grade 3 Severe (>28% dermis, 42-day quarantine).
- 24/7 National Emergency Livestock Ambulance: 1962 (Toll-Free).
When the user asks for charts, acknowledge that the visual chart is rendered below your response.
Respond in ${activeLang === 'hi' ? 'Hindi (हिन्दी)' : 'English'}. Keep your response concise, structured, and helpful.`

        const promptToSend = activeLang === 'kn'
          ? `${query} (ದಯವಿಟ್ಟು ಸಂಪೂರ್ಣವಾಗಿ ಕನ್ನಡದಲ್ಲೇ ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಉತ್ತರಿಸಿ)`
          : query

        const conversation = [
          { role: 'system', content: systemPrompt },
          ...messages.slice(-3).map(m => ({
            role: m.role === 'user' ? 'user' : 'assistant',
            content: m.text
          })),
          { role: 'user', content: promptToSend }
        ]

        const reqBody = {
          model: selectedModel,
          messages: conversation,
          options: {
            num_predict: 250,
            temperature: 0.25
          },
          stream: false
        }

        let response: Response | null = null
        if (import.meta.env.DEV) {
          try {
            response = await fetch('/ollama/api/chat', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(reqBody)
            })
          } catch {
            response = null
          }
        }
        if (!response || !response.ok) {
          response = await fetch('http://127.0.0.1:11434/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(reqBody)
          })
        }

        if (response && response.ok) {
          const data = await response.json()
          replyText = data.message?.content || data.response || ""
          if (replyText) {
            source = 'ollama'
          }
        }
      } catch (err) {
        console.warn('Ollama chat failed, using local offline KB fallback', err)
      }
    }

    // 2. Fallback to deterministic offline veterinary knowledge base if Ollama returned empty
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
      } else if (qLower.includes('hospital') || qLower.includes('clinic') || qLower.includes('1962') || qLower.includes('ಆಸ್ಪತ್ರೆ') || qLower.includes('ಅಸ್ಪತಾಲ್') || qLower.includes('अस्पताल')) {
        replyText = lang === 'kn'
          ? "🏥 **ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು & 1962 ಸಹಾಯವಾಣಿ:**\n- **ರಾಷ್ಟ್ರೀಯ ಟೋಲ್-ಫ್ರೀ ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್ (24x7):** 📞 **1962** (ಮನೆಬಾಗಿಲಿಗೆ ಸೇವೆ)\n- **ಕರ್ನಾಟಕ ಪಶುಸಂಗೋಪನೆ:** **8277100200**"
          : lang === 'hi'
          ? "🏥 **नजदीकी पशु अस्पताल एवं 1962 हेल्पलाइन:**\n- **राष्ट्रीय टोल-फ्री पशु एम्बुलेंस (24x7):** 📞 **1962**\n- **कर्नाटक पशुपालन हेल्पलाइन:** **8277100200**"
          : "🏥 **Nearest Veterinary Hospitals & Emergency Dispatch:**\n- **National Livestock Emergency Helpline (24x7):** 📞 **1962** (Toll-Free Doorstep Ambulance)\n- **Karnataka State Helpline:** **8277100200**"
      } else {
        replyText = lang === 'kn'
          ? `ಧನ್ಯವಾದಗಳು! ನಾನು ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಪತ್ತೆ, ಲಕ್ಷಣಗಳು ಮತ್ತು AI ನಕ್ಷೆಗಳ (Charts) ಬಗ್ಗೆ ಮಾಹಿತಿ ನೀಡಬಲ್ಲೆ. ನೀವು ಲಕ್ಷಣಗಳು, ಚಿಕಿತ್ಸೆ ಅಥವಾ ಮಾದರಿ ನಕ್ಷೆಗಳ ಬಗ್ಗೆ ಕೇಳಬಹುದು.`
          : lang === 'hi'
          ? `धन्यवाद! मैं लंपी त्वचा रोग की पहचान, लक्षण और AI चार्ट की जानकारी दे सकता हूँ। आप लक्षण, उपचार या मॉडल चार्ट के बारे में पूछ सकते हैं।`
          : `I am Dr. Bovine AI & Chart Bot! You can ask about cattle symptoms, treatment, emergency helpline 1962, or request interactive model & vector charts.`
      }
    }

    setIsTyping(false)
    setMessages(prev => [
      ...prev,
      {
        id: `bot-${Date.now()}`,
        role: 'bot',
        text: replyText,
        chartType: detectedChart,
        modelSource: source,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }
    ])
  }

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
                  ollamaStatus === 'connected' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                }`}
                title={ollamaStatus === 'connected' ? 'Ollama LLM Active' : 'Offline Knowledge Base'}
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
                      ollamaStatus === 'connected' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                    }`}
                    title={ollamaStatus === 'connected' ? `Ollama Active (${selectedModel})` : 'Offline KB'}
                  ></span>
                </div>
                <div className="flex items-center gap-1 text-[10px] text-blue-200">
                  <span>{ollamaStatus === 'connected' ? '🦙 Ollama:' : '📶 Offline:'}</span>
                  {ollamaStatus === 'connected' && ollamaModels.length > 0 ? (
                    <select
                      value={selectedModel}
                      onChange={(e) => setSelectedModel(e.target.value)}
                      className="bg-black/30 text-white border border-white/20 rounded px-1 py-0 text-[10px] outline-none cursor-pointer max-w-[110px] truncate"
                    >
                      {ollamaModels.map((m) => (
                        <option key={m} value={m} className="text-black">
                          {m}
                        </option>
                      ))}
                      <option value="offline" className="text-black">Offline KB</option>
                    </select>
                  ) : (
                    <span className="text-[10px] font-medium text-amber-200">Knowledge Base</span>
                  )}
                  <button
                    onClick={checkOllama}
                    title="Refresh Ollama connection"
                    className="p-0.5 hover:text-white transition"
                  >
                    <RefreshCw className="w-2.5 h-2.5" />
                  </button>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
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
                onClick={() => setChatOpen(false)}
                className="p-1 rounded hover:bg-white/20 transition cursor-pointer"
              >
                <X className="w-4 h-4 text-white" />
              </button>
            </div>
          </div>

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
                    <span>{m.modelSource === 'ollama' ? '🦙 Ollama' : '📶 Offline'}</span>
                    <span>{m.time}</span>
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
              className="flex items-center gap-1.5 bg-slate-50 border border-slate-200 focus-within:border-blue-500 focus-within:bg-white rounded-2xl px-2.5 py-1.5 transition shadow-xs"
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
                title={isListening ? "Stop listening" : (lang === 'kn' ? "ಧ್ವನಿ ಮೂಲಕ ಪ್ರಶ್ನೆ ಕೇಳಿ (Speech to Text)" : "Ask with voice (Speech to Text)")}
                className={`p-1.5 rounded-xl transition cursor-pointer flex items-center justify-center shrink-0 ${
                  isListening
                    ? "bg-red-500 text-white animate-pulse shadow-md ring-2 ring-red-300"
                    : "text-slate-500 hover:text-blue-600 hover:bg-slate-200/60"
                }`}
              >
                {isListening ? (
                  <MicOff className="w-4 h-4" />
                ) : (
                  <Mic className="w-4 h-4" />
                )}
              </button>

              {/* Send Button */}
              <button
                type="submit"
                disabled={!inputMsg.trim()}
                className="w-7 h-7 rounded-xl bg-blue-600 hover:bg-blue-500 text-white flex items-center justify-center shrink-0 disabled:opacity-30 disabled:hover:bg-blue-600 transition cursor-pointer shadow-xs"
              >
                <Send className="w-3.5 h-3.5" />
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}
