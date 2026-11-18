'use client'

import React, { useState } from 'react'
import { Eye, EyeOff, ArrowLeft, Globe } from 'lucide-react'
import { useNavigate } from 'react-router-dom'

type Language = 'en' | 'kn' | 'hi'

const TRANSLATIONS: Record<Language, {
  title: string
  hasAccount: string
  signIn: string
  nameLabel: string
  namePlaceholder: string
  emailLabel: string
  emailPlaceholder: string
  passwordLabel: string
  passwordPlaceholder: string
  confirmPasswordLabel: string
  confirmPasswordPlaceholder: string
  agreeTerms: string
  termsLink: string
  andWord: string
  privacyLink: string
  createAccountBtn: string
  heroTag: string
  heroTitle: string
  heroDesc: string
}> = {
  en: {
    title: 'Create an Account',
    hasAccount: 'Already have an account?',
    signIn: 'Sign in',
    nameLabel: 'Full Name',
    namePlaceholder: 'Dr. John Doe / Farm Manager',
    emailLabel: 'Email Address',
    emailPlaceholder: 'veterinarian@livestock.com',
    passwordLabel: 'Password',
    passwordPlaceholder: 'Create strong password',
    confirmPasswordLabel: 'Confirm Password',
    confirmPasswordPlaceholder: 'Repeat password',
    agreeTerms: 'I agree to the',
    termsLink: 'Terms of Service',
    andWord: 'and',
    privacyLink: 'Privacy Policy',
    createAccountBtn: 'Create Account',
    heroTag: 'Join the Network',
    heroTitle: 'Empowering Bovine Healthcare',
    heroDesc: 'Create your account to access our automated lesion classification models, real-time diagnostic reporting, and epidemiological analytics.'
  },
  kn: {
    title: 'ಖಾತೆಯನ್ನು ರಚಿಸಿ',
    hasAccount: 'ಈಗಾಗಲೇ ಖಾತೆ ಹೊಂದಿದ್ದೀರಾ?',
    signIn: 'ಸೈನ್ ಇನ್ ಮಾಡಿ',
    nameLabel: 'ಪೂರ್ಣ ಹೆಸರು',
    namePlaceholder: 'ಡಾ. ಹೆಸರು / ರೈತರು',
    emailLabel: 'ಇಮೇಲ್ ವಿಳಾಸ',
    emailPlaceholder: 'ನಿಮ್ಮ ಇಮೇಲ್ ವಿಳಾಸ',
    passwordLabel: 'ಪಾಸ್‌ವರ್ಡ್',
    passwordPlaceholder: 'ಪಾಸ್‌ವರ್ಡ್ ರಚಿಸಿ',
    confirmPasswordLabel: 'ಪಾಸ್‌ವರ್ಡ್ ದೃಢೀಕರಿಸಿ',
    confirmPasswordPlaceholder: 'ಪಾಸ್‌ವರ್ಡ್ ಮತ್ತೊಮ್ಮೆ ನಮೂದಿಸಿ',
    agreeTerms: 'ನಾನು ನಿಯಮಗಳನ್ನು ಒಪ್ಪುತ್ತೇನೆ:',
    termsLink: 'ಸೇವಾ ನಿಯಮಗಳು',
    andWord: 'ಮತ್ತು',
    privacyLink: 'ಗೌಪ್ಯತೆ ನೀತಿ',
    createAccountBtn: 'ಖಾತೆಯನ್ನು ರಚಿಸಿ',
    heroTag: 'ನೆಟ್‌ವರ್ಕ್‌ಗೆ ಸೇರಿ',
    heroTitle: 'ಜಾನುವಾರು ಆರೋಗ್ಯ ಸಂರಕ್ಷಣೆ',
    heroDesc: 'ಸ್ವಯಂಚಾಲಿತ ಚರ್ಮ ಗಂಟು ರೋಗ ಪತ್ತೆ ಮಾದರಿಗಳು ಮತ್ತು ಕ್ಲಿನಿಕಲ್ ವರದಿಗಳನ್ನು ಪಡೆಯಲು ಖಾತೆಯನ್ನು ರಚಿಸಿ.'
  },
  hi: {
    title: 'खाता बनाएं',
    hasAccount: 'क्या पहले से खाता है?',
    signIn: 'साइन इन करें',
    nameLabel: 'पूरा नाम',
    namePlaceholder: 'डॉक्टर का नाम / किसान',
    emailLabel: 'ईमेल पता',
    emailPlaceholder: 'अपना ईमेल दर्ज करें',
    passwordLabel: 'पासवर्ड',
    passwordPlaceholder: 'मजबूत पासवर्ड बनाएं',
    confirmPasswordLabel: 'पासवर्ड की पुष्टि करें',
    confirmPasswordPlaceholder: 'पासवर्ड पुनः दर्ज करें',
    agreeTerms: 'मैं सहमत हूँ:',
    termsLink: 'सेवा की शर्तें',
    andWord: 'और',
    privacyLink: 'गोपनीयता नीति',
    createAccountBtn: 'खाता बनाएं',
    heroTag: 'नेटवर्क से जुड़ें',
    heroTitle: 'पशु स्वास्थ्य सशक्तिकरण',
    heroDesc: 'स्वचालित त्वचा घाव पहचान मॉडल और वास्तविक समय की नैदानिक रिपोर्ट के लिए अपना खाता बनाएं।'
  }
}

export function SignUpPage() {
  const navigate = useNavigate()
  const [showPassword, setShowPassword] = useState(false)
  const [showConfirmPassword, setShowConfirmPassword] = useState(false)
  const [lang, setLang] = useState<Language>(() => {
    return (localStorage.getItem('app_lang') as Language) || 'en'
  })

  const [formData, setFormData] = useState({
    fullName: '',
    email: '',
    password: '',
    confirmPassword: '',
    agreeTerms: false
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
    if (formData.password !== formData.confirmPassword) {
      const matchErr = lang === 'kn'
        ? "ಪಾಸ್‌ವರ್ಡ್‌ಗಳು ಹೊಂದಿಕೆಯಾಗುತ್ತಿಲ್ಲ!"
        : lang === 'hi'
        ? "पासवर्ड मेल नहीं खा रहे हैं!"
        : "Passwords do not match!"
      alert(matchErr)
      return
    }

    const displayName = formData.fullName || (formData.email ? formData.email.split('@')[0] : 'Member')
    localStorage.setItem('auth_user', JSON.stringify({
      email: formData.email,
      name: displayName,
      token: 'jwt-auth-session-' + Date.now()
    }))

    const successMsg = lang === 'kn'
      ? "ಖಾತೆಯನ್ನು ಯಶಸ್ವಿಯಾಗಿ ರಚಿಸಲಾಗಿದೆ! ದಯವಿಟ್ಟು ಸೈನ್ ಇನ್ ಮಾಡಿ."
      : lang === 'hi'
      ? "खाता सफलतापूर्वक बन गया! कृपया साइन इन करें।"
      : "Account created successfully! Please sign in with your credentials."
    alert(successMsg)
    navigate('/')
  }

  return (
    <div className="h-screen w-screen bg-gradient-to-br from-slate-900 via-blue-900 to-slate-800 flex overflow-y-auto">
      {/* Left Panel - Image Section */}
      <div className="flex-1 relative overflow-hidden hidden md:block">
        {/* Back Button */}
        <div className="absolute top-6 left-6 z-10">
          <button
            onClick={() => navigate('/')}
            className="w-10 h-10 bg-black/20 backdrop-blur-sm rounded-full flex items-center justify-center hover:bg-black/30 transition-all cursor-pointer"
            aria-label="Go back"
          >
            <ArrowLeft className="w-5 h-5 text-white" />
          </button>
        </div>

        <div className="absolute inset-0">
          <img
            src="https://images.unsplash.com/photo-1546445317-29f4545e9d53?q=80&w=1600&auto=format&fit=crop"
            alt="Veterinary Research"
            className="w-full h-full object-cover"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-slate-950/80 via-slate-900/30 to-transparent flex flex-col justify-end p-12 text-white">
            <span className="text-xs uppercase font-semibold tracking-wider bg-emerald-500/30 text-emerald-300 px-3 py-1 rounded-full w-max mb-4 backdrop-blur-md border border-emerald-400/20">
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
      <div className="flex-1 flex items-center justify-center bg-white px-6 py-10 overflow-y-auto">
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
              {t.title}
            </h1>
            <p className="text-gray-600">
              {t.hasAccount}{' '}
              <button
                type="button"
                onClick={() => navigate('/')}
                className="text-blue-600 hover:text-blue-700 font-medium cursor-pointer"
              >
                {t.signIn}
              </button>
            </p>
          </div>

          {/* Form */}
          <form onSubmit={handleSubmit} className="space-y-4">
            {/* Full Name */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                {t.nameLabel}
              </label>
              <input
                type="text"
                name="fullName"
                value={formData.fullName}
                onChange={handleInputChange}
                placeholder={t.namePlaceholder}
                className="w-full px-4 py-2.5 border border-gray-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none transition"
                required
              />
            </div>

            {/* Email */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                {t.emailLabel}
              </label>
              <input
                type="email"
                name="email"
                value={formData.email}
                onChange={handleInputChange}
                placeholder={t.emailPlaceholder}
                className="w-full px-4 py-2.5 border border-gray-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none transition"
                required
              />
            </div>

            {/* Password */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                {t.passwordLabel}
              </label>
              <div className="relative">
                <input
                  type={showPassword ? 'text' : 'password'}
                  name="password"
                  value={formData.password}
                  onChange={handleInputChange}
                  placeholder={t.passwordPlaceholder}
                  className="w-full px-4 py-2.5 pr-12 border border-gray-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none transition"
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

            {/* Confirm Password */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                {t.confirmPasswordLabel}
              </label>
              <div className="relative">
                <input
                  type={showConfirmPassword ? 'text' : 'password'}
                  name="confirmPassword"
                  value={formData.confirmPassword}
                  onChange={handleInputChange}
                  placeholder={t.confirmPasswordPlaceholder}
                  className="w-full px-4 py-2.5 pr-12 border border-gray-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none transition"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowConfirmPassword(!showConfirmPassword)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 p-1 hover:bg-gray-100 rounded-full cursor-pointer"
                  aria-label={showConfirmPassword ? "Hide password" : "Show password"}
                >
                  {showConfirmPassword ? (
                    <EyeOff className="w-5 h-5 text-gray-500" />
                  ) : (
                    <Eye className="w-5 h-5 text-gray-500" />
                  )}
                </button>
              </div>
            </div>

            {/* Agree Terms */}
            <div className="flex items-center space-x-2 pt-1">
              <input
                type="checkbox"
                name="agreeTerms"
                checked={formData.agreeTerms}
                onChange={handleInputChange}
                className="w-4 h-4 text-blue-600 border-gray-300 rounded cursor-pointer"
                required
              />
              <label className="text-xs text-gray-600">
                {t.agreeTerms}{' '}
                <a href="#" className="text-blue-600 hover:underline">
                  {t.termsLink}
                </a>{' '}
                {t.andWord}{' '}
                <a href="#" className="text-blue-600 hover:underline">
                  {t.privacyLink}
                </a>
              </label>
            </div>

            {/* Submit */}
            <button
              type="submit"
              className="w-full bg-black text-white py-3 px-4 rounded-xl font-medium hover:bg-gray-800 transition-colors cursor-pointer shadow-md mt-2"
            >
              {t.createAccountBtn}
            </button>
          </form>
        </div>
      </div>
    </div>
  )
}
