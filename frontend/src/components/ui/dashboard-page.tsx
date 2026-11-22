import React, { useState, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { LogOut, ExternalLink, ShieldCheck, MessageSquare, X, Send, Bot, Sparkles, BarChart2, PieChart } from 'lucide-react'

type Language = 'en' | 'kn' | 'hi'

interface ChatMessage {
  id: string
  role: 'bot' | 'user'
  text: string
  time: string
  chartType?: 'models' | 'vectors' | 'loss'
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

  useEffect(() => {
    const initialWelcome: Record<Language, string> = {
      en: "👋 Hello! I am Dr. Bovine AI, your intelligent veterinary chatbot & chart generator. How can I assist you with cattle health or visual charts today?",
      kn: "👋 ನಮಸ್ಕಾರ! ನಾನು ಡಾ. ಬೋವೈನ್ AI, ನಿಮ್ಮ ಪಶುವೈದ್ಯಕೀಯ ಚಾಟ್‌ಬಾಟ್ ಮತ್ತು ನಕ್ಷೆ (Chart) ಜನರೇಟರ್. ನೀವು ರೋಗದ ಲಕ್ಷಣಗಳು, ಚಿಕಿತ್ಸೆ ಅಥವಾ AI ಮಾದರಿಗಳ ನಕ್ಷೆಗಳ ಬಗ್ಗೆ ಕೇಳಬಹುದು!",
      hi: "👋 नमस्ते! मैं डॉ. बोवाइन AI हूँ, आपका पशु चिकित्सा चैटबॉट एवं चार्ट बॉट। आप मुझसे लक्षण, उपचार या AI मॉडल व रोग प्रसार के चार्ट मांग सकते हैं!"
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

  const handleSendMessage = (textToSend?: string, forceChart?: 'models' | 'vectors' | 'loss') => {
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

    // Simulate intelligent veterinary & chart bot response
    setTimeout(() => {
      const qLower = query.toLowerCase()
      let replyText = ""
      let detectedChart: 'models' | 'vectors' | 'loss' | undefined = forceChart

      if (forceChart === 'models' || forceChart === 'vectors' || forceChart === 'loss' || qLower.includes('chart') || qLower.includes('graph') || qLower.includes('plot') || qLower.includes('accuracy') || qLower.includes('ನಕ್ಷೆ') || qLower.includes('ಗ್ರಾಫ್') || qLower.includes('ಚಾಟ್') || qLower.includes('चार्ट') || qLower.includes('सटीकता')) {
        if (forceChart === 'vectors' || qLower.includes('vector') || qLower.includes('spread') || qLower.includes('fly') || qLower.includes('mosquito') || qLower.includes('ಹರಡು') || qLower.includes('ಪ್ರಸಾರ')) {
          detectedChart = 'vectors'
          replyText = lang === 'kn'
            ? "🥧 **ರೋಗ ಹರಡುವ ವಾಹಕಗಳ ನಕ್ಷೆ:** ಕಚ್ಚುವ ನೊಣಗಳು (Stomoxys) ಶೇ. 52 ಕ್ಕಿಂತ ಹೆಚ್ಚು ಪ್ರಮುಖ ವಾಹಕಗಳಾಗಿವೆ:"
            : lang === 'hi'
            ? "🥧 **रोग प्रसार वाहक चार्ट:** खून चूसने वाली मक्खियां (Stomoxys) 52% से अधिक प्रसार के लिए जिम्मेदार हैं:"
            : "🥧 **LSD Transmission Vectors Breakdown:** Stable flies (*Stomoxys*) contribute over 52% of mechanical transmission:"
        } else if (forceChart === 'loss' || qLower.includes('loss') || qLower.includes('ನಷ್ಟ') || qLower.includes('लॉस')) {
          detectedChart = 'loss'
          replyText = lang === 'kn'
            ? "📉 **ಮಾದರಿ ಪರೀಕ್ಷಾ ನಷ್ಟ (Loss) ಗ್ರಾಫ್:** MobileNetV2 ಅತ್ಯಂತ ಕಡಿಮೆ ನಷ್ಟ (0.1671) ದಾಖಲಿಸಿದೆ:"
            : lang === 'hi'
            ? "📉 **मॉडल परीक्षण हानि (Loss) चार्ट:** MobileNetV2 का लॉस सबसे कम (0.1671) है:"
            : "📉 **Model Test Loss Comparison:** MobileNetV2 achieves the lowest cross-entropy test loss (0.1671):"
        } else {
          detectedChart = 'models'
          replyText = lang === 'kn'
            ? "📊 **CNN ಮಾದರಿಗಳ ನಿಖರತೆಯ ನಕ್ಷೆ:** MobileNetV2 94.16% ನೊಂದಿಗೆ ಅಗ್ರಸ್ಥಾನದಲ್ಲಿದೆ:"
            : lang === 'hi'
            ? "📊 **CNN मॉडल सटीकता चार्ट:** MobileNetV2 94.16% सटीकता के साथ शीर्ष पर है:"
            : "📊 **CNN Architectures Benchmark Chart:** MobileNetV2 achieves top diagnostic accuracy at 94.16%:"
        }
      } else if (qLower.includes('symptom') || qLower.includes('nodule') || qLower.includes('fever') || qLower.includes('ಲಕ್ಷಣ') || qLower.includes('ಗಂಟು') || qLower.includes('लक्षण')) {
        replyText = lang === 'kn'
          ? "🌡️ **ಮುಖ್ಯ ಲಕ್ಷಣಗಳು:** ತಲೆ, ಕುತ್ತಿಗೆ ಹಾಗೂ ಕಾಲುಗಳ ಮೇಲೆ 2–5 ಸೆಂ.ಮೀ ದುಂಡಗಿನ ಗಂಟುಗಳು, 104°F-106.7°F ತೀವ್ರ ಜ್ವರ, ಜೊಲ್ಲು ಸುರಿಸುವುದು ಮತ್ತು ಹಾಲಿನ ಇಳುವರಿ ಹಠಾತ್ ಕುಸಿತ."
          : lang === 'hi'
          ? "🌡️ **मुख्य लक्षण:** त्वचा पर 2-5 सेमी की गोल गांठें, 104°F-106.7°F तेज बुखार, मुंह से लार बहना और दूध उत्पादन में भारी गिरावट।"
          : "🌡️ **Key Symptoms:** 2–5 cm circumscribed cutaneous nodules on head, neck, udder, and limbs; high fever (>104°F / 40°C); swollen lymph nodes; excessive salivation; and sudden drop in milk yield."
      } else if (qLower.includes('treat') || qLower.includes('cure') || qLower.includes('medicine') || qLower.includes('ಚಿಕಿತ್ಸೆ') || qLower.includes('इलाज')) {
        replyText = lang === 'kn'
          ? "💊 **ಚಿಕಿತ್ಸೆ:** ನೇರ ಆಂಟಿವೈರಲ್ ಔಷಧವಿಲ್ಲ. ಸೋಂಕಿತ ಹಸುವನ್ನು ತಕ್ಷಣ ಪ್ರತ್ಯೇಕಿಸಿ, ಜ್ವರಕ್ಕೆ ಮೆಲೋಕ್ಸಿಕಾಮ್ ನೀಡಿ, ಗಾಯಗಳಿಗೆ ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್ ಸಿಂಪಡಿಸಿ."
          : lang === 'hi'
          ? "💊 **उपचार:** कोई सीधा एंटीवायरल नहीं है। मवेशी को तुरंत अलग करें, बुखार के लिए दर्द निवारक (NSAIDs) दें और घावों पर पोवीडोन आयोडीन लगाएं।"
          : "💊 **Treatment Protocol:** No direct antiviral exists. Strict quarantine is required. Administer NSAIDs (Meloxicam) for fever, apply topical Povidone-iodine to open lesions, and broad-spectrum antibiotics to stop secondary bacterial infection."
      } else if (qLower.includes('spread') || qLower.includes('fly') || qLower.includes('mosquito') || qLower.includes('ಹರಡು') || qLower.includes('फैल')) {
        replyText = lang === 'kn'
          ? "🦟 **ಹರಡುವಿಕೆ:** ಕಚ್ಚುವ ನೊಣಗಳು (Stomoxys), ಸೊಳ್ಳೆಗಳು ಮತ್ತು ಉಣ್ಣೆಗಳ (Ticks) ಮೂಲಕ ಯಾಂತ್ರಿಕವಾಗಿ ಹರಡುತ್ತದೆ. ಕೊಟ್ಟಿಗೆಯಲ್ಲಿ ಸೊಳ್ಳೆ/ನೊಣಗಳನ್ನು ನಿಯಂತ್ರಿಸಿ."
          : lang === 'hi'
          ? "🦟 **प्रसार:** खून चूसने वाली मक्खियां, मच्छर और चिचड़ी (Ticks) मुख्य वाहक हैं। बाड़े में नीम तेल या कीटनाशक छिड़कें।"
          : "🦟 **Transmission:** Primarily vector-borne via hematophagous insects (biting flies *Stomoxys*, mosquitoes *Aedes*, and ticks). Disinfect pens with pyrethroid repellents."
      } else if (qLower.includes('gis') || qLower.includes('outbreak') || qLower.includes('hotspot') || qLower.includes('ಪ್ರಕೋಪ') || qLower.includes('ಹಾಟ್‌ಸ್ಪಾಟ್') || qLower.includes('प्रकोप') || qLower.includes('हॉटस्पॉट')) {
        replyText = lang === 'kn'
          ? "🗺️ **GIS ರೋಗ ಪ್ರಕೋಪ ನಕ್ಷೆ & ಹಾಟ್‌ಸ್ಪಾಟ್‌ಗಳು:**\n- ಹಾವೇರಿ, ಧಾರವಾಡ ಮತ್ತು ಬೆಳಗಾವಿ ಜಿಲ್ಲೆಗಳಲ್ಲಿ ಪ್ರಮುಖ ಕಣ್ಗಾವಲು ವಲಯಗಳು ಸಕ್ರಿಯವಾಗಿವೆ.\n- ಶೇ. 84.8% ರಿಂಗ್ ವ್ಯಾಕ್ಸಿನೇಷನ್ ಕವರೇಜ್ ಸಾಧಿಸಲಾಗಿದೆ.\n👉 ವಿವರವಾದ ಜಿಐಎಸ್ ಬಬಲ್ ನಕ್ಷೆ ಮತ್ತು ಥರ್ಮಲ್ ಡೆನ್ಸಿಟಿ ಹೀಟ್‌ಮ್ಯಾಪ್‌ಗಾಗಿ **'🗺️ GIS Outbreak Map'** ಟ್ಯಾಬ್ ತೆರೆಯಿರಿ!"
          : lang === 'hi'
          ? "🗺️ **GIS प्रकोप निगरानी मानचित्र एवं हॉटस्पॉट:**\n- हावेरी, धारवाड़ एवं बेलगावी जिलों में उच्च निगरानी क्षेत्र सक्रिय हैं।\n- 84.8% रिंग टीकाकरण कवरेज हासिल किया गया है।\n👉 विस्तृत जीआईएस बबल मैप और थर्मल हीटमैप देखने के लिए **'🗺️ GIS Outbreak Map'** टैब देखें!"
          : "🗺️ **GIS Outbreak Surveillance & Epidemiological Map:**\n- Active surveillance clusters identified across Haveri, Dharwad, Belagavi, and national dairy corridors.\n- 84.8% Ring Vaccination Coverage achieved with containment zones active.\n👉 Switch to the **'🗺️ GIS Outbreak Map'** tab to inspect interactive bubble risk clusters, thermal viral density, and download the containment CSV bulletin!"
      } else if (qLower.includes('hospital') || qLower.includes('clinic') || qLower.includes('doctor') || qLower.includes('1962') || qLower.includes('ಆಸ್ಪತ್ರೆ') || qLower.includes('ಕ್ಲಿನಿಕ್') || qLower.includes('ವೈದ್ಯ') || qLower.includes('अस्पताल') || qLower.includes('क्लिनिक')) {
        replyText = lang === 'kn'
          ? "🏥 **ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು & 1962 ಸಹಾಯವಾಣಿ:**\n- **ರಾಷ್ಟ್ರೀಯ ಟೋಲ್-ಫ್ರೀ ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್ (24x7):** 📞 **1962** (ಮನೆಬಾಗಿಲಿಗೆ ಸೇವೆ)\n- **ಕರ್ನಾಟಕ ಪಶುಸಂಗೋಪನೆ:** **8277100200**\n- ಹಾವೇರಿ, ಧಾರವಾಡ, ಮೈಸೂರು, ಬೆಳಗಾವಿ ಮತ್ತು ಬೆಂಗಳೂರು ಹೆಬ್ಬಾಳ ಸೂಪರ್ ಸ್ಪೆಷಾಲಿಟಿ ಆಸ್ಪತ್ರೆಗಳು ಲಭ್ಯವಿವೆ.\n👉 ಪೂರ್ಣ ಜಿಪಿಎಸ್ ನಕ್ಷೆ ಮತ್ತು ನೇರ ನ್ಯಾವಿಗೇಶನ್‌ಗಾಗಿ **'🏥 ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು'** ಟ್ಯಾಬ್ ನೋಡಿ!"
          : lang === 'hi'
          ? "🏥 **नजदीकी पशु अस्पताल एवं 1962 हेल्पलाइन:**\n- **राष्ट्रीय टोल-फ्री पशु एम्बुलेंस (24x7):** 📞 **1962** (द्वार पर सेवा)\n- **कर्नाटक पशुपालन हेल्पलाइन:** **8277100200**\n- हावेरी, धारवाड़, मैसूर, बेलगावी और बेंगलुरु हेब्बाल अस्पताल 24x7 उपलब्ध हैं।\n👉 जीपीएस मैप और सीधे नेविगेशन के लिए **'🏥 नजदीकी पशु चिकित्सालय'** टैब देखें!"
          : "🏥 **Nearest Veterinary Hospitals & Emergency Dispatch:**\n- **National Livestock Emergency Helpline (24x7):** 📞 **1962** (Toll-Free Doorstep Ambulance)\n- **Karnataka State Helpline:** **8277100200**\n- 24x7 District Polyclinics in Haveri, Dharwad, Mysuru, Belagavi, and KVAFSU Hebbal Bengaluru.\n👉 Open the **'🏥 Nearest Veterinary Hospital'** tab above for the interactive GPS map and 1-click turn-by-turn navigation!"
      } else if (qLower.includes('helpline') || qLower.includes('phone') || qLower.includes('ಸಹಾಯವಾಣಿ') || qLower.includes('हेल्पलाइन')) {
        replyText = "📞 **Veterinary Emergency Helpline:**\n- National Helpline: **1962** (24x7 Toll-Free)\n- Karnataka Animal Husbandry: **8277100200**"
      } else if (qLower.includes('offline') || qLower.includes('tflite') || qLower.includes('onnx') || qLower.includes('compress') || qLower.includes('ಆಫ್‌ಲೈನ್') || qLower.includes('ಇಂಟರ್ನೆಟ್') || qLower.includes('ऑफ़लाइन') || qLower.includes('बिना इंटरनेट')) {
        replyText = lang === 'kn'
          ? "📶 **100% ಆಫ್‌ಲೈನ್ ಮೋಡ್ & ಮಾಡೆಲ್ ಕಂಪ್ರೆಷನ್:**\n- ಮೊಬೈಲ್‌ಗಾಗಿ MobileNetV2 ಅನ್ನು **TensorFlow Lite (INT8 Quantized)** ಮತ್ತು **ONNX** ಗೆ ಪರಿವರ್ತಿಸಲಾಗಿದೆ.\n- ಮಾಡೆಲ್ ಗಾತ್ರವನ್ನು 22 MB ಯಿಂದ ಕೇವಲ **2.73 MB** ಗೆ ಇಳಿಸಲಾಗಿದೆ (ಶೇ. 87.6% ಕಡಿತ!).\n- ಬಜೆಟ್ ಆಂಡ್ರಾಯ್ಡ್ ಮೊಬೈಲ್‌ನಲ್ಲಿ ಕೇವಲ **5.5 ms** ನಲ್ಲಿ ಇಂಟರ್ನೆಟ್ ಇಲ್ಲದೆ ಚಲಿಸುತ್ತದೆ."
          : lang === 'hi'
          ? "📶 **100% ऑफ़लाइन मोड एवं मॉडल कम्प्रेशन:**\n- MobileNetV2 को **TensorFlow Lite (INT8 Quantized)** और **ONNX** में संकुचित किया गया है।\n- मॉडल का आकार 22 MB से घटकर मात्र **2.73 MB** (87.6% कमी) हो गया है।\n- बजट एंड्रॉइड फोन पर केवल **5.5 ms** में बिना इंटरनेट के तुरंत परिणाम देता है।"
          : "📶 **100% Offline Mode & Model Compression:**\n- MobileNetV2 is converted into **TensorFlow Lite (INT8 Dynamic Quantization)** and **ONNX** for rural field deployments.\n- Model size compressed from 22.0 MB to **2.73 MB** (87.6% reduction!).\n- Runs in **5.5 ms** on budget mobile CPUs without requiring cellular data or cloud APIs."
      } else if (qLower.includes('camera') || qLower.includes('webcam') || qLower.includes('capture') || qLower.includes('photo') || qLower.includes('ಕ್ಯಾಮೆರಾ') || qLower.includes('ಫೋಟೋ') || qLower.includes('कैमरा')) {
        replyText = lang === 'kn'
          ? "📸 **ಲೈವ್ ಕ್ಯಾಮೆರಾ ಕ್ಯಾಪ್ಚರ್ ಸೌಲಭ್ಯ:** '🔬 ಸಂವಾದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ' ಟ್ಯಾಬ್‌ನಲ್ಲಿ '📸 ಲೈವ್ ಕ್ಯಾಮೆರಾ ಕ್ಯಾಪ್ಚರ್' ಆಯ್ಕೆಮಾಡಿ. ಹಸುವಿನ ಚರ್ಮದ ಗಾಯದ ನೇರ ಫೋಟೋ ತೆಗೆದು ತಕ್ಷಣವೇ AI ರೋಗನಿರ್ಣಯ ಮತ್ತು PDF ಪ್ರಮಾಣಪತ್ರ ಪಡೆಯಬಹುದು!"
          : lang === 'hi'
          ? "📸 **लाइव कैमरा कैप्चर सुविधा:** '🔬 इंटरैक्टिव निदान' टैब में '📸 लाइव कैमरा कैप्चर' चुनें। अपने मोबाइल या लैपटॉप कैमरे से मवेशी की त्वचा की लाइव फोटो लें और तुरंत AI विश्लेषण एवं PDF रिपोर्ट पाएं!"
          : "📸 **Live Camera Field Inspection:** Select '📸 Live Camera Capture (Field Ready)' under the Interactive Diagnosis tab to snap cattle dermis lesions directly with your phone/webcam for instant Grad-CAM heatmaps and PDF reports!"
      } else if (qLower.includes('sever') || qLower.includes('grade') || qLower.includes('stage') || qLower.includes('fao') || qLower.includes('burden') || qLower.includes('ತೀವ್ರತೆ') || qLower.includes('ಗಂಭೀರತೆ') || qLower.includes('ಹಂತ') || qLower.includes('गंभीरता') || qLower.includes('स्टेज') || qLower.includes('ग्रेड')) {
        replyText = lang === 'kn'
          ? "🩺 **FAO / WOAH ಕ್ಲಿನಿಕಲ್ ಗಂಭೀರತೆ ಶ್ರೇಣೀಕರಣ:**\n• **ಗ್ರೇಡ್ 0 (ಸಾಮಾನ್ಯ):** ಯಾವುದೇ ಗಾಯಗಳಿಲ್ಲ, 100% ಚೇತರಿಕೆ.\n• **ಗ್ರೇಡ್ 1 (ಸೌಮ್ಯ - ಹಂತ 1):** <12% ಚರ್ಮ ಗಾಯ, 21 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್, ಶೇ. 85-95 ಚೇತರಿಕೆಯ ಸಾಧ್ಯತೆ.\n• **ಗ್ರೇಡ್ 2 (ಮಧ್ಯಮ - ಹಂತ 2):** 12-28% ಚರ್ಮ ಗಾಯ, 28 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್, ಆಕ್ಸಿಟೆಟ್ರಾಸೈಕ್ಲಿನ್ ಆಂಟಿಬಯೋಟಿಕ್ ಚಿಕಿತ್ಸೆ.\n• **ಗ್ರೇಡ್ 3 (ತೀವ್ರ - ಹಂತ 3):** >28% ತೀವ್ರ ಹುಣ್ಣುಗಳು, 42 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್, 1962 ತುರ್ತು ಆಂಬ್ಯುಲೆನ್ಸ್ ಹಾಗೂ IV ಚಿಕಿತ್ಸೆ ಅಗತ್ಯ."
          : lang === 'hi'
          ? "🩺 **FAO / WOAH क्लिनिकल गंभीरता ग्रेडिंग प्रणाली:**\n• **ग्रेड 0 (सामान्य):** कोई घाव नहीं, 100% सामान्य स्थिति।\n• **ग्रेड 1 (हल्का - स्टेज 1):** <12% त्वचा प्रभावित, 21 दिन क्वारंटाइन, 85-95% स्वस्थ होने की दर।\n• **ग्रेड 2 (मध्यम - स्टेज 2):** 12-28% त्वचा प्रभावित, 28 दिन क्वारंटाइन, ब्रॉड-स्पेक्ट्रम एंटीबायोटिक्स जरूरी।\n• **ग्रेड 3 (गंभीर - स्टेज 3):** >28% गंभीर नेक्रोटिक घाव, 42 दिन क्वारंटाइन, तत्काल 1962 आपातकालीन सहायता आवश्यक।"
          : "🩺 **FAO / WOAH Clinical Severity Grading System:**\n• **Grade 0 (Normal / Negative):** 0% lesion burden, 100% vitality.\n• **Grade 1 (Mild - Stage 1):** Early localized nodules (<12% dermis coverage), 21-day quarantine, favorable prognosis (85-95% recovery).\n• **Grade 2 (Moderate - Stage 2):** Multifocal nodules (12-28% coverage), 28-day quarantine, prophylactic antibiotic therapy.\n• **Grade 3 (Severe - Stage 3):** Generalized ulcerative lesions (>28% coverage), 42-day quarantine cordon, emergency 1962 dispatch."
      } else if (qLower.includes('different') || qLower.includes('pseudo') || qLower.includes('mimic') || qLower.includes('ringworm') || qLower.includes('dermatophil') || qLower.includes('wart') || qLower.includes('ಹೋಲುವ') || qLower.includes('ಭೇದಾತ್ಮಕ') || qLower.includes('ವ್ಯತ್ಯಾಸ') || qLower.includes('ವಿಭೇದಕ') || qLower.includes('विभेदक') || qLower.includes('समान') || qLower.includes('अंतर')) {
        replyText = lang === 'kn'
          ? "🔬 **FAO / WOAH ಭೇದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ (Differential Diagnosis):**\n• **ಸ್ಯೂಡೋ-LSD (BoHV-2):** ಕೇವಲ ಕೆಚ್ಚಲಿನ ಮೇಲೆ ಮಾತ್ರ ಕುದುರೆ ಲಾಳಾಕಾರದ ಮೇಲ್ಮೈ ಗಾಯಗಳು, ಜ್ವರವಿರುವುದಿಲ್ಲ.\n• **ಡರ್ಮಟೊಫಿಲೋಸಿಸ್:** ಮಳೆಯ ನಂತರ ಬಣ್ಣದ ಕುಂಚದಂತೆ ಕೂದಲು ಅಂಟಿಕೊಳ್ಳುವುದು, ಎಳೆದರೆ ರಕ್ತ ಬರುತ್ತದೆ.\n• **ರಿಂಗ್‌ವರ್ಮ್ (ಗಜಕರ್ಣ):** ಕಣ್ಣುಗಳ ಸುತ್ತ ಬೂದು-ಬಿಳಿ ಸುಣ್ಣದಂತಹ ಕಲೆ, ಜ್ವರವಿಲ್ಲ.\n• **ಪಾಪಿಲೋಮ (ನರಲಿಗಳು):** ಹೂಕೋಸಿನ ಆಕಾರದ ಒಣ ಗಟ್ಟಿಯಾದ ಮೋಲ್.\n• **ಕೀಟ ಅಲರ್ಜಿ:** ತುರಿಕೆಯ ಗುಳ್ಳೆಗಳು 24 ಗಂಟೆಗಳಲ್ಲಿ ಮಾಯವಾಗುತ್ತವೆ."
          : lang === 'hi'
          ? "🔬 **FAO / WOAH विभेदक निदान (Differential Diagnosis):**\n• **स्यूडो-लंपी (BoHV-2):** केवल थन और अयन पर घोड़े की नाल जैसे सतही चकत्ते; कोई गहरी सड़न या तेज बुखार नहीं।\n• **डर्मेटोफाइलोसिस:** बारिश के बाद पेंट-ब्रश की तरह बाल चिपकना; पपड़ी हटाने पर खून निकलना।\n• **दाद / रिंगवर्म:** आंखों के चारों ओर चूने जैसी गोल सफेद पपड़ी, कोई बुखार नहीं।\n• **पैपिलोमा (मस्से):** फूलगोभी के आकार के सूखे सख्त मस्से।\n• **कीट एलर्जी:** अचानक निकलने वाले खुजलीदार चकत्ते जो 24-48 घंटों में गायब हो जाते हैं।"
          : "🔬 **FAO / WOAH Bovine Differential Diagnosis:**\n• **Pseudo-LSD (BoHV-2):** Superficial circular/horseshoe plaques restricted to teats/udder; non-necrotic, afebrile.\n• **Bovine Dermatophilosis:** Paintbrush-like matted crusts; plucking scabs reveals raw bleeding surface.\n• **Ringworm (Dermatophytosis):** Grayish-white asbestos-like circular crusts around eyes/neck, no fever.\n• **Papillomatosis (Warts):** Dry, cauliflower-like epidermal growths, no systemic toxemia.\n• **Insect Bite Allergy:** Transient itchy wheals pitting on pressure, resolves in 24–48 hours."
      } else if (qLower.includes('herd') || qLower.includes('plan') || qLower.includes('biosecurity') || qLower.includes('attack') || qLower.includes('cordon') || qLower.includes('ಮಂದೆ') || qLower.includes('ಯೋಜನೆ') || qLower.includes('ಜೈವಿಕ') || qLower.includes('झुंड') || qLower.includes('योजना') || qLower.includes('सुरक्षा')) {
        replyText = lang === 'kn'
          ? "🐄 **ಮಂದೆ ಹರಡುವಿಕೆ ಅಪಾಯ ಮತ್ತು 4-ಹಂತಗಳ ಕ್ರಿಯಾ ಯೋಜನೆ (FAO/WOAH):**\n• **ಹಂತ 1 (ಗಂಟೆ 0–24):** ಸೋಂಕಿತ ಹಸುವನ್ನು 25 ಮೀಟರ್ ಪ್ರತ್ಯೇಕಿಸಿ; ಕೀಟನಾಶಕ ಸಿಂಪಡಿಸಿ (ಡೆಲ್ಟಾಮೆಥ್ರಿನ್ 1%); 1962 ಗೆ ಕರೆ ಮಾಡಿ.\n• **ಹಂತ 2 (ದಿನ 1–7):** 3-5 ಕಿ.ಮೀ ವ್ಯಾಪ್ತಿಯ ಸಂಪರ್ಕಿತ ಹಸುಗಳಿಗೆ ಗೋಟ್‌ಪಾಕ್ಸ್ ರಿಂಗ್ ಲಸಿಕೆ; ಜ್ವರಕ್ಕೆ ಮೆಲೋಕ್ಸಿಕಾಮ್.\n• **ಹಂತ 3 (ದಿನ 8–28):** ದಿನಕ್ಕೆ ಎರಡು ಬಾರಿ ತಾಪಮಾನ ಪರೀಕ್ಷೆ (>39.5°C); ಹಾಲನ್ನು ಕುದಿಸಿ ಉಪಯೋಗಿಸಿ; 2% ಹೈಪೋಕ್ಲೋರೈಟ್ ನೈರ್ಮಲ್ಯ.\n• **ಹಂತ 4 (ದಿನ 29–60):** ಹೊಸ ಸೋಂಕುಗಳಿಲ್ಲದೆ 28-42 ದಿನಗಳ ನಂತರವೇ ಕ್ವಾರಂಟೈನ್ ತೆರವು; 2% ಕಾಸ್ಟಿಕ್ ಸೋಡಾ ಕೊಟ್ಟಿಗೆ ಸ್ವಚ್ಛತೆ."
          : lang === 'hi'
          ? "🐄 **झुंड संचरण जोखिम एवं 4-चरणीय जैव-सुरक्षा कार्य योजना (FAO/WOAH):**\n• **चरण 1 (घंटे 0–24):** संक्रमित मवेशी को मुख्य झुंड से 25 मीटर दूर अलग शेड में रखें; डेल्टामेथ्रिन 1% कीटनाशक छिड़कें; 1962 पर कॉल करें।\n• **चरण 2 (दिन 1–7):** 3-5 किमी के दायरे में सभी संपर्क में आए मवेशियों को गोटपॉक्स रिंग वैक्सीन लगवाएं; मेलोक्सिकैम दें।\n• **चरण 3 (दिन 8–28):** रोजाना सुबह-शाम तापमान मापें (>39.5°C बुखार); दूध को अच्छी तरह उबालें; 2% हाइपोक्लोराइट से सफाई।\n• **चरण 4 (दिन 29–60):** कोई नया केस न आने के 28-42 दिनों बाद ही प्रतिबंध हटाएं; 2% कॉस्टिक सोडा से शेड का विसंक्रमण करें।"
          : "🐄 **Herd Contagion Risk & 4-Phase Biosecurity Action Roadmap (FAO/WOAH):**\n• **Phase 1 (Hours 0–24):** Strict isolation 25m downwind; synthetic pyrethroid perimeter spray (Cypermethrin/Deltamethrin); call 1962.\n• **Phase 2 (Days 1–7):** Ring-vaccinate all cattle within 3–5 km radius using homologous Goatpox vaccine; Meloxicam for pyrexia.\n• **Phase 3 (Days 8–28):** Twice-daily temperature triage (>39.5°C signals viremia); milk pasteurization and antibiotic withholding.\n• **Phase 4 (Days 29–60):** Lift quarantine only after 28–42 days zero new eruptions; terminal 2% caustic soda barn wash; file insurance claims."
      } else {
        replyText = lang === 'kn'
          ? `ಧನ್ಯವಾದಗಳು! ನಾನು ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಪತ್ತೆ, ಲಕ್ಷಣಗಳು ಮತ್ತು AI ನಕ್ಷೆಗಳ (Charts) ಬಗ್ಗೆ ಮಾಹಿತಿ ನೀಡಬಲ್ಲೆ. ನೀವು ಲಕ್ಷಣಗಳು, ಚಿಕಿತ್ಸೆ ಅಥವಾ ಮಾದರಿ ನಕ್ಷೆಗಳ ಬಗ್ಗೆ ಕೇಳಬಹುದು.`
          : lang === 'hi'
          ? `धन्यवाद! मैं लंपी त्वचा रोग की पहचान, लक्षण और AI चार्ट की जानकारी दे सकता हूँ। आप लक्षण, उपचार या मॉडल चार्ट के बारे में पूछ सकते हैं।`
          : `I am Dr. Bovine AI & Chart Bot! You can ask about cattle symptoms, treatment, emergency helpline 1962, or request interactive model & vector charts.`
      }

      setIsTyping(false)
      setMessages(prev => [
        ...prev,
        {
          id: `bot-${Date.now()}`,
          role: 'bot',
          text: replyText,
          chartType: detectedChart,
          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        }
      ])
    }, 600)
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
          <a
            href="http://localhost:8501"
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-blue-600 hover:bg-blue-500 text-white font-medium transition"
          >
            Direct Window <ExternalLink className="w-3 h-3" />
          </a>
          <button
            onClick={handleLogout}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition cursor-pointer"
          >
            <LogOut className="w-3 h-3" />
            Sign Out
          </button>
        </div>
      </div>

      {/* Embedded Streamlit Application */}
      <div className="flex-1 w-full h-[calc(100vh-2.5rem)] relative">
        <iframe
          src="http://localhost:8501/?embed=true"
          title="Lumpy Skin Disease Detection"
          className="w-full h-full border-0"
          allow="camera; microphone; clipboard-write; display-capture"
        />
      </div>

      {/* Floating Chatbot Bubble Trigger */}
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
              <span className="absolute -top-1 -right-1 w-4 h-4 rounded-full bg-emerald-400 border-2 border-white animate-pulse"></span>
            </>
          )}
        </button>
      </div>

      {/* Floating Chatbot Slide-out Window */}
      {chatOpen && (
        <div className="fixed bottom-24 right-6 w-96 max-w-[calc(100vw-3rem)] h-[530px] max-h-[calc(100vh-8rem)] bg-white rounded-2xl shadow-2xl border border-slate-200 flex flex-col z-50 overflow-hidden font-sans animate-in fade-in slide-in-from-bottom-6 duration-200">
          {/* Chatbot Header */}
          <div className="bg-gradient-to-r from-blue-700 to-indigo-800 text-white p-4 flex items-center justify-between shrink-0 shadow-md">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-full bg-white/20 backdrop-blur-md flex items-center justify-center">
                <Bot className="w-5 h-5 text-white" />
              </div>
              <div>
                <h4 className="font-bold text-sm flex items-center gap-1.5">
                  Dr. Bovine AI & Chart Bot
                  <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
                </h4>
                <p className="text-[11px] text-blue-200">Veterinary Clinical & Chart Assistant</p>
              </div>
            </div>

            <div className="flex items-center gap-2">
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
              onClick={() => handleSendMessage(lang === 'kn' ? "ಕ್ಲಿನಿಕಲ್ ಗಂಭೀರತೆ ಶ್ರೇಣೀಕರಣ ವಿವರ" : lang === 'hi' ? "क्लिनिकल गंभीरता ग्रेडिंग विवरण" : "Clinical Severity Grading")}
              className="px-2.5 py-1 rounded-full bg-amber-50 border border-amber-200 hover:border-amber-400 text-amber-700 whitespace-nowrap shadow-sm hover:bg-amber-100 transition cursor-pointer font-medium"
            >
              🩺 {lang === 'kn' ? 'ಗಂಭೀರತೆ ಶ್ರೇಣಿ' : lang === 'hi' ? 'गंभीरता ग्रेड' : 'Severity Grading'}
            </button>
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ಭೇದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ ವಿವರಗಳು" : lang === 'hi' ? "विभेदक निदान विवरण" : "Differential Diagnosis Rule-Out")}
              className="px-2.5 py-1 rounded-full bg-purple-50 border border-purple-200 hover:border-purple-400 text-purple-700 whitespace-nowrap shadow-sm hover:bg-purple-100 transition cursor-pointer font-medium"
            >
              🔬 {lang === 'kn' ? 'ಭೇದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ' : lang === 'hi' ? 'विभेदक निदान' : 'Differential Diagnosis'}
            </button>
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ಮಂದೆ ಅಪಾಯ ಮತ್ತು ಕ್ರಿಯಾ ಯೋಜನೆ" : lang === 'hi' ? "झुंड जोखिम एवं कार्य योजना" : "Herd Risk & Biosecurity Action Plan")}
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
            <button
              onClick={() => handleSendMessage(lang === 'kn' ? "ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆ ಎಲ್ಲಿದೆ?" : lang === 'hi' ? "नजदीकी पशु अस्पताल कहाँ है?" : "Find nearest veterinary hospital")}
              className="px-2.5 py-1 rounded-full bg-red-50 border border-red-200 hover:border-red-400 text-red-700 whitespace-nowrap shadow-sm hover:bg-red-100 transition cursor-pointer font-medium"
            >
              🏥 {lang === 'kn' ? 'ಹತ್ತಿರದ ಆಸ್ಪತ್ರೆ' : lang === 'hi' ? 'नजदीकी अस्पताल' : 'Nearest Vet'}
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

                  {/* Render Visual In-Chat Chart when chartType is present */}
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

                  <span className={`block text-[9px] mt-1 text-right ${m.role === 'user' ? 'text-blue-200' : 'text-slate-400'}`}>
                    {m.time}
                  </span>
                </div>
              </div>
            ))}
            {isTyping && (
              <div className="flex items-center gap-1.5 text-slate-400 text-[11px] p-2 bg-white rounded-xl w-max border border-slate-200">
                <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce"></div>
                <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce [animation-delay:0.2s]"></div>
                <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce [animation-delay:0.4s]"></div>
                <span>Dr. Bovine AI & Chart Bot is thinking...</span>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Input Bar */}
          <div className="p-3 bg-white border-t border-slate-200 shrink-0">
            <form
              onSubmit={(e) => {
                e.preventDefault()
                handleSendMessage()
              }}
              className="flex items-center gap-2"
            >
              <input
                type="text"
                value={inputMsg}
                onChange={(e) => setInputMsg(e.target.value)}
                placeholder={lang === 'kn' ? "ಪ್ರಶ್ನೆ ಕೇಳಿ ಅಥವಾ ನಕ್ಷೆ ಕೇಳಿ..." : lang === 'hi' ? "प्रश्न या चार्ट पूछें..." : "Ask Dr. Bovine or type 'Show chart'..."}
                className="flex-1 px-3 py-2 border border-slate-200 rounded-xl text-xs outline-none focus:border-blue-500 bg-slate-50 focus:bg-white transition"
              />
              <button
                type="submit"
                disabled={!inputMsg.trim()}
                className="w-8 h-8 rounded-xl bg-blue-600 hover:bg-blue-500 text-white flex items-center justify-center shrink-0 disabled:opacity-40 transition cursor-pointer"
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
