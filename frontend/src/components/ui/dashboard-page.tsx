import React, { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { LogOut, ExternalLink, ShieldCheck } from 'lucide-react'

export function DashboardPage() {
  const navigate = useNavigate()
  const [user, setUser] = useState<{ email: string; name: string } | null>(null)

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

  const handleLogout = () => {
    localStorage.removeItem('auth_user')
    navigate('/')
  }

  return (
    <div className="h-screen w-screen flex flex-col bg-white overflow-hidden">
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
        />
      </div>
    </div>
  )
}
