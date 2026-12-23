const STREAMLIT_STORAGE_KEY = 'lsd_streamlit_url'

function normalizeUrl(url: string): string {
  return url.trim().replace(/\/+$/, '')
}

export function isLocalHost(): boolean {
  if (typeof window === 'undefined') return false
  const host = window.location.hostname
  return host === 'localhost' || host === '127.0.0.1' || host === '0.0.0.0'
}

export function getEnvStreamlitUrl(): string {
  const raw = import.meta.env.VITE_STREAMLIT_URL
  return typeof raw === 'string' ? normalizeUrl(raw) : ''
}

export function getSavedStreamlitUrl(): string {
  if (typeof window === 'undefined') return ''
  try {
    const saved = localStorage.getItem(STREAMLIT_STORAGE_KEY)
    return saved ? normalizeUrl(saved) : ''
  } catch {
    return ''
  }
}

export function saveStreamlitUrl(url: string): string {
  const normalized = normalizeUrl(url)
  if (typeof window !== 'undefined') {
    if (normalized) {
      localStorage.setItem(STREAMLIT_STORAGE_KEY, normalized)
    } else {
      localStorage.removeItem(STREAMLIT_STORAGE_KEY)
    }
  }
  return normalized
}

export function getStreamlitUrl(): string {
  const envUrl = getEnvStreamlitUrl()
  if (envUrl) return envUrl

  const savedUrl = getSavedStreamlitUrl()
  if (savedUrl) return savedUrl

  if (isLocalHost()) {
    return 'http://localhost:8501'
  }

  return ''
}

export function getStreamlitEmbedUrl(baseUrl?: string): string {
  const target = normalizeUrl(baseUrl ?? getStreamlitUrl())
  if (!target) return ''
  const separator = target.includes('?') ? '&' : '?'
  return `${target}${separator}embed=true`
}
