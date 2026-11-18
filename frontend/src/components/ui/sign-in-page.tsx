'use client'

import React, { useState } from 'react'
import { Eye, EyeOff, ArrowLeft, Globe } from 'lucide-react'
import { useNavigate } from 'react-router-dom'

type Language = 'en' | 'kn' | 'hi'

const TRANSLATIONS: Record<Language, {
  welcome: string
  noAccount: string
  signUp: string
  emailLabel: string
  emailPlaceholder: string
  passwordLabel: string
  passwordPlaceholder: string
  rememberMe: string
  forgotPassword: string
  signInBtn: string
  signingIn: string
  heroTag: string
  heroTitle: string
  heroDesc: string
}> = {
  en: {
    welcome: 'Welcome Back',
    noAccount: "Don't have an account?",
    signUp: 'Sign up',
    emailLabel: 'Email Address',
    emailPlaceholder: 'Email Address',
    passwordLabel: 'Password',
    passwordPlaceholder: 'Password',
    rememberMe: 'Remember me',
    forgotPassword: 'Forgot password?',
    signInBtn: 'Sign In',
    signingIn: 'Signing In...',
    heroTag: 'Veterinary AI Diagnostic Platform',
    heroTitle: 'Automated Lumpy Skin Disease Detection',
    heroDesc: 'Harnessing deep learning and mobile convolutional networks for real-time bovine dermatological surveillance and diagnosis.'
  },
  kn: {
    welcome: 'ಮರಳಿ ಸ್ವಾಗತ (Welcome Back)',
    noAccount: 'ಖಾತೆ ಇಲ್ಲವೇ?',
    signUp: 'ಸೈನ್ ಅಪ್ ಮಾಡಿ',
    emailLabel: 'ಇಮೇಲ್ ವಿಳಾಸ',
    emailPlaceholder: 'ನಿಮ್ಮ ಇಮೇಲ್ ವಿಳಾಸ',
    passwordLabel: 'ಪಾಸ್‌ವರ್ಡ್',
    passwordPlaceholder: 'ಪಾಸ್‌ವರ್ಡ್ ನಮೂದಿಸಿ',
    rememberMe: 'ನನ್ನನ್ನು ನೆನಪಿಡಿ',
    forgotPassword: 'ಪಾಸ್‌ವರ್ಡ್ ಮರೆತಿರಾ?',
    signInBtn: 'ಸೈನ್ ಇನ್',
    signingIn: 'ಸೈನ್ ಇನ್ ಆಗುತ್ತಿದೆ...',
    heroTag: 'ಪಶುವೈದ್ಯಕೀಯ AI ರೋಗನಿರ್ಣಯ ವ್ಯವಸ್ಥೆ',
    heroTitle: 'ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಸ್ವಯಂಚಾಲಿತ ಪತ್ತೆ',
    heroDesc: 'ಹಸುಗಳಲ್ಲಿ ಚರ್ಮ ಗಂಟು ರೋಗದ ಗಾಯಗಳನ್ನು ನೈಜ ಸಮಯದಲ್ಲಿ ಪತ್ತೆಹಚ್ಚಲು ಡೀಪ್ ಲರ್ನಿಂಗ್ ಕನ್ವಲ್ಯೂಷನಲ್ ನೆಟ್‌ವರ್ಕ್.'
  },
  hi: {
    welcome: 'वापसी पर स्वागत है',
    noAccount: 'क्या आपके पास खाता नहीं है?',
    signUp: 'साइन अप करें',
    emailLabel: 'ईमेल पता',
    emailPlaceholder: 'अपना ईमेल पता दर्ज करें',
    passwordLabel: 'पासवर्ड',
    passwordPlaceholder: 'पासवर्ड दर्ज करें',
    rememberMe: 'मुझे याद रखें',
    forgotPassword: 'पासवर्ड भूल गए?',
    signInBtn: 'साइन इन करें',
    signingIn: 'साइन इन हो रहा है...',
    heroTag: 'पशु चिकित्सा AI नैदानिक प्रणाली',
    heroTitle: 'लंपी त्वचा रोग (LSD) की स्वचालित पहचान',
    heroDesc: 'मवेशियों में लंपी वायरस के त्वचा घावों की वास्तविक समय में पहचान के लिए डीप लर्निंग नेटवर्क।'
  }
}

export function LoginPage() {
  const navigate = useNavigate()
  const [showPassword, setShowPassword] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [lang, setLang] = useState<Language>(() => {
    return (localStorage.getItem('app_lang') as Language) || 'en'
  })

  const [formData, setFormData] = useState({
    email: '',
    password: '',
    rememberMe: false
  })

  const t = TRANSLATIONS[lang]

  const handleLangChange = (newLang: Language) => {
    setLang(newLang)
    localStorage.setItem('app_lang', newLang)
  }

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const { name, value, type, checked } = e.target
    setFormData(prev => ({
      ...prev,
      [name]: type === 'checkbox' ? checked : value
    }))
  }

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    setIsLoading(true)
    
    const username = formData.email ? formData.email.split('@')[0] : 'User'
    const displayName = username.charAt(0).toUpperCase() + username.slice(1)
    
    localStorage.setItem('auth_user', JSON.stringify({
      email: formData.email,
      name: displayName,
      token: 'jwt-auth-session-' + Date.now()
    }))

    setTimeout(() => {
      setIsLoading(false)
      navigate('/dashboard')
    }, 400)
  }

  const handleForgotPassword = () => {
    const promptMsg = lang === 'kn'
      ? "ದಯವಿಟ್ಟು ನಿಮ್ಮ ಇಮೇಲ್ ವಿಳಾಸವನ್ನು ನಮೂದಿಸಿ:"
      : lang === 'hi'
      ? "कृपया अपना पंजीकृत ईमेल पता दर्ज करें:"
      : "Please enter your registered email address:"
    
    const emailPrompt = prompt(promptMsg, formData.email)
    if (emailPrompt) {
      const confirmMsg = lang === 'kn'
        ? `ಪಾಸ್‌ವರ್ಡ್ ಮರುಪಡೆಯುವಿಕೆ ವಿವರಗಳನ್ನು ಕಳುಹಿಸಲಾಗಿದೆ: ${emailPrompt}`
        : lang === 'hi'
        ? `पासवर्ड रीसेट निर्देश यहाँ भेजे गए हैं: ${emailPrompt}`
        : `Password recovery instructions have been sent to: ${emailPrompt}`
      alert(confirmMsg)
    }
  }

  return (
    <div className="h-screen w-screen bg-gradient-to-br from-slate-900 via-blue-900 to-slate-800 flex overflow-hidden">
      {/* Left Panel - Image Section */}
      <div className="flex-1 relative overflow-hidden hidden md:block">
        {/* Back Button */}
        <div className="absolute top-6 left-6 z-10">
          <button
            type="button"
            onClick={() => navigate('/dashboard')}
            className="w-10 h-10 bg-black/20 backdrop-blur-sm rounded-full flex items-center justify-center hover:bg-black/30 transition-all cursor-pointer"
            aria-label="Go to Dashboard"
          >
            <ArrowLeft className="w-5 h-5 text-white" />
          </button>
        </div>

        <div className="absolute inset-0">
          <img
            src="https://images.unsplash.com/photo-1546445317-29f4545e9d53?q=80&w=1600&auto=format&fit=crop"
            alt="Veterinary Clinical Research"
            className="w-full h-full object-cover"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-slate-950/80 via-slate-900/30 to-transparent flex flex-col justify-end p-12 text-white">
            <span className="text-xs uppercase font-semibold tracking-wider bg-blue-500/30 text-blue-300 px-3 py-1 rounded-full w-max mb-4 backdrop-blur-md border border-blue-400/20">
              {t.heroTag}
            </span>
            <h2 className="text-3xl font-bold mb-2">{t.heroTitle}</h2>
            <p className="text-slate-300 text-sm max-w-md">
              {t.heroDesc}
            </p>
          </div>
        </div>
      </div>

      {/* Right Panel - Form Section */}
      <div className="flex-1 flex items-center justify-center bg-white px-6">
        <div className="w-full max-w-md p-4 sm:p-8">
          {/* Language Selector Bar */}
          <div className="flex justify-end mb-4">
            <div className="inline-flex items-center gap-1.5 bg-slate-100 border border-slate-200 rounded-lg px-2 py-1 text-xs">
              <Globe className="w-3.5 h-3.5 text-slate-500" />
              <select
                value={lang}
                onChange={(e) => handleLangChange(e.target.value as Language)}
                className="bg-transparent text-slate-800 font-medium outline-none cursor-pointer"
              >
                <option value="en">🇬🇧 English</option>
                <option value="kn">🇮🇳 ಕನ್ನಡ (Kannada)</option>
                <option value="hi">🇮🇳 हिन्दी (Hindi)</option>
              </select>
            </div>
          </div>

          <div className="mb-6">
            <h1 className="text-3xl font-bold text-gray-900 mb-2">
              {t.welcome}
            </h1>
            <p className="text-gray-600">
              {t.noAccount}{' '}
              <button
                type="button"
                onClick={() => navigate('/signup')}
                className="text-blue-600 hover:text-blue-700 font-medium cursor-pointer"
              >
                {t.signUp}
              </button>
            </p>
          </div>

          {/* Form */}
          <form onSubmit={handleSubmit} className="space-y-6">
            {/* Email */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                {t.emailLabel}
              </label>
              <input
                type="email"
                name="email"
                value={formData.email}
                onChange={handleInputChange}
                placeholder={t.emailPlaceholder}
                className="w-full px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none transition"
                required
              />
            </div>

            {/* Password */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                {t.passwordLabel}
              </label>
              <div className="relative">
                <input
                  type={showPassword ? 'text' : 'password'}
                  name="password"
                  value={formData.password}
                  onChange={handleInputChange}
                  placeholder={t.passwordPlaceholder}
                  className="w-full px-4 py-3 pr-12 border border-gray-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none transition"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowPassword(!showPassword)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 p-1 hover:bg-gray-100 rounded-full cursor-pointer"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? (
                    <EyeOff className="w-5 h-5 text-gray-500" />
                  ) : (
                    <Eye className="w-5 h-5 text-gray-500" />
                  )}
                </button>
              </div>
            </div>

            {/* Remember Me + Forgot Password */}
            <div className="flex items-center justify-between">
              <label className="flex items-center space-x-2 text-sm text-gray-600 cursor-pointer">
                <input
                  type="checkbox"
                  name="rememberMe"
                  checked={formData.rememberMe}
                  onChange={handleInputChange}
                  className="w-4 h-4 text-blue-600 border-gray-300 rounded cursor-pointer"
                />
                <span>{t.rememberMe}</span>
              </label>
              <button
                type="button"
                onClick={handleForgotPassword}
                className="text-sm text-blue-600 hover:text-blue-700 font-medium cursor-pointer"
              >
                {t.forgotPassword}
              </button>
            </div>

            {/* Submit */}
            <button
              type="submit"
              disabled={isLoading}
              className="w-full bg-black text-white py-3 px-4 rounded-xl font-medium hover:bg-gray-800 transition-colors cursor-pointer shadow-md flex items-center justify-center gap-2 disabled:opacity-70"
            >
              {isLoading ? (
                <>
                  <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin"></div>
                  {t.signingIn}
                </>
              ) : (
                t.signInBtn
              )}
            </button>
          </form>
        </div>
      </div>
    </div>
  )
}
