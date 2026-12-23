import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { getStreamlitUrl } from '@/config'
import {
  Activity,
  Award,
  ShieldCheck,
  Cpu,
  Layers,
  FileText,
  Sparkles,
  ExternalLink,
  ArrowRight,
  CheckCircle2,
  AlertTriangle,
  Smartphone,
  Stethoscope,
  Globe,
  BookOpen,
  Download,
  BarChart3
} from 'lucide-react'

export function LandingPage() {
  const [activeTab, setActiveTab] = useState<'overview' | 'benchmarks' | 'architecture' | 'innovations'>('overview')
  const streamlitUrl = getStreamlitUrl()

  const benchmarks = [
    {
      name: 'MobileNetV2 (Selected Engine)',
      accuracy: '94.16%',
      loss: '0.1671',
      params: '2.2 M',
      latency: '5.5 ms',
      badge: 'Best Accuracy & Edge Efficiency',
      highlight: true
    },
    {
      name: 'DenseNet-121',
      accuracy: '93.43%',
      loss: '0.1742',
      params: '7.0 M',
      latency: '12.8 ms',
      badge: 'Dense Feature Reuse',
      highlight: false
    },
    {
      name: 'Xception',
      accuracy: '91.97%',
      loss: '0.2014',
      params: '20.8 M',
      latency: '18.5 ms',
      badge: 'Depthwise Separable',
      highlight: false
    },
    {
      name: 'VGG19',
      accuracy: '89.78%',
      loss: '0.2450',
      params: '143.6 M',
      latency: '38.2 ms',
      badge: 'Deep Baseline',
      highlight: false
    },
    {
      name: 'InceptionV3',
      accuracy: '86.13%',
      loss: '0.3120',
      params: '21.8 M',
      latency: '16.4 ms',
      badge: 'Multi-scale Inception',
      highlight: false
    },
    {
      name: 'ResNet50',
      accuracy: '60.58%',
      loss: '0.5810',
      params: '23.5 M',
      latency: '14.1 ms',
      badge: 'Residual Learning',
      highlight: false
    }
  ]

  const innovations = [
    {
      icon: <Sparkles className="w-5 h-5 text-amber-500" />,
      title: 'Explainable AI (XAI) via Grad-CAM',
      desc: 'Generates gradient-weighted class activation heatmaps overlaying raw cattle dermis photos, providing transparent localization of nodular circumscribed eruptions.',
      tag: 'Neural Interpretability'
    },
    {
      icon: <Smartphone className="w-5 h-5 text-emerald-500" />,
      title: '100% Offline Edge Compression',
      desc: 'MobileNetV2 compressed from 22.0 MB to 2.73 MB via INT8 Dynamic Quantization (TFLite & ONNX), executing in 5.5 ms on budget mobile CPUs without internet.',
      tag: 'Rural Edge AI'
    },
    {
      icon: <Stethoscope className="w-5 h-5 text-blue-500" />,
      title: 'FAO / WOAH Clinical Severity Telemetry',
      desc: 'Quantifies dermis surface area coverage (%) and peak necrotic ulceration cores (%) directly from activation arrays to stage disease into Grades 0 to 3.',
      tag: 'Clinical Telemetry'
    },
    {
      icon: <ShieldCheck className="w-5 h-5 text-purple-500" />,
      title: 'Differential Diagnosis & Rule-Out Matrix',
      desc: 'Bayesian discriminative engine distinguishing Capripoxvirus from 5 primary mimics (Pseudo-LSD BoHV-2, Dermatophilosis, Ringworm, Warts, and Insect Allergies).',
      tag: 'Diagnostic Precision'
    },
    {
      icon: <Activity className="w-5 h-5 text-rose-500" />,
      title: 'Herd Transmission Risk & Action Planner',
      desc: 'Evaluates R₀ transmission models, 30-day projected attack rates, milk production loss (Liters), and outputs a 4-phase time-bound biosecurity quarantine roadmap.',
      tag: 'Epidemic Containment'
    },
    {
      icon: <FileText className="w-5 h-5 text-indigo-500" />,
      title: 'Certified 1-Page A4 PDF Diagnostic Reports',
      desc: 'Deterministic single-page clinical certificates with animal ear tag ID, visual heatmaps, clinical findings, biosecurity cordons, and 1962 helpline contacts.',
      tag: 'Field Certification'
    }
  ]

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans selection:bg-blue-600 selection:text-white">
      {/* Top Academic Header / Navigation Bar */}
      <header className="sticky top-0 z-50 bg-white/90 backdrop-blur-md border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-600 flex items-center justify-center text-white shadow-md shadow-blue-500/20">
              <span className="text-xl">🐄</span>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-extrabold text-base tracking-tight text-slate-900">LSD AI Clinical Suite</span>
                <span className="px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider bg-blue-100 text-blue-700 rounded-full border border-blue-200">
                  Academic Project
                </span>
              </div>
              <p className="text-xs text-slate-500 hidden sm:block">Deep Learning & Explainable Veterinary Decision Support</p>
            </div>
          </div>

          <div className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a href="#overview" className="hover:text-blue-600 transition">Overview</a>
            <a href="#architecture" className="hover:text-blue-600 transition">Pipeline</a>
            <a href="#benchmarks" className="hover:text-blue-600 transition">Benchmarks</a>
            <a href="#innovations" className="hover:text-blue-600 transition">Innovations</a>
            <a href="#references" className="hover:text-blue-600 transition">References</a>
          </div>

          <div className="flex items-center gap-3">
            {streamlitUrl && (
              <a
                href={streamlitUrl}
                target="_blank"
                rel="noreferrer"
                className="hidden lg:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 hover:border-slate-400 text-xs font-semibold text-slate-700 bg-white shadow-sm hover:bg-slate-50 transition"
              >
                Direct Streamlit <ExternalLink className="w-3.5 h-3.5 text-slate-400" />
              </a>
            )}

            <Link
              to="/dashboard"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-bold shadow-md shadow-blue-600/25 transition-all hover:scale-[1.02] cursor-pointer"
            >
              <span>Launch Live Suite</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section id="overview" className="relative pt-12 pb-20 overflow-hidden bg-gradient-to-b from-blue-50/60 via-white to-slate-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center max-w-3xl mx-auto space-y-5">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-50 border border-blue-200 text-blue-700 text-xs font-semibold">
              <Award className="w-3.5 h-3.5 text-blue-600" />
              <span>Final Year Capstone Project • Department of Computer Science & Engineering</span>
            </div>

            <h1 className="text-3xl sm:text-4xl md:text-5xl font-black text-slate-900 tracking-tight leading-[1.15]">
              Automatic Detection of <span className="bg-gradient-to-r from-blue-600 to-indigo-600 bg-clip-text text-transparent">Bovine Lumpy Skin Disease</span> Using Deep Learning
            </h1>

            <p className="text-base sm:text-lg text-slate-600 leading-relaxed max-w-2xl mx-auto font-normal">
              A comprehensive clinical decision support system combining <strong>Transfer Learning CNNs (94.16% Acc)</strong>, <strong>Explainable AI (Grad-CAM)</strong>, <strong>FAO/WOAH Severity Telemetry</strong>, and <strong>Offline Edge Inference (2.7MB)</strong> for precision veterinary diagnostics.
            </p>

            <div className="pt-2 flex flex-wrap items-center justify-center gap-3">
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 text-white font-bold text-sm shadow-xl shadow-blue-500/20 transition-all hover:shadow-2xl hover:scale-105"
              >
                <span>🚀 Launch Interactive Diagnostic Suite</span>
                <ArrowRight className="w-4 h-4" />
              </Link>

              <a
                href="#benchmarks"
                className="inline-flex items-center gap-2 px-5 py-3 rounded-xl border border-slate-300 hover:border-slate-400 bg-white text-slate-700 font-semibold text-sm shadow-sm hover:bg-slate-50 transition"
              >
                <BarChart3 className="w-4 h-4 text-slate-500" />
                <span>View Evaluation Metrics</span>
              </a>

              <Link
                to="/login"
                className="inline-flex items-center gap-1.5 px-4 py-3 rounded-xl text-slate-600 hover:text-blue-600 text-sm font-medium hover:bg-blue-50/50 transition"
              >
                <span>Auth Portal</span>
                <ExternalLink className="w-3.5 h-3.5 text-slate-400" />
              </Link>
            </div>
          </div>

          {/* 4 Academic KPI Highlights Cards */}
          <div className="mt-14 grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="bg-white p-5 rounded-2xl border border-slate-200/80 shadow-sm hover:shadow-md transition">
              <div className="flex items-center justify-between text-blue-600 mb-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Benchmark Accuracy</span>
                <Award className="w-5 h-5 text-blue-600" />
              </div>
              <div className="text-3xl font-black text-slate-900">94.16%</div>
              <p className="text-xs text-slate-500 mt-1">MobileNetV2 (Loss: 0.1671) on test partition</p>
            </div>

            <div className="bg-white p-5 rounded-2xl border border-slate-200/80 shadow-sm hover:shadow-md transition">
              <div className="flex items-center justify-between text-emerald-600 mb-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Edge Compression</span>
                <Smartphone className="w-5 h-5 text-emerald-600" />
              </div>
              <div className="text-3xl font-black text-slate-900">2.73 MB</div>
              <p className="text-xs text-slate-500 mt-1">INT8 Quantized TFLite (87.6% smaller)</p>
            </div>

            <div className="bg-white p-5 rounded-2xl border border-slate-200/80 shadow-sm hover:shadow-md transition">
              <div className="flex items-center justify-between text-purple-600 mb-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Inference Latency</span>
                <Cpu className="w-5 h-5 text-purple-600" />
              </div>
              <div className="text-3xl font-black text-slate-900">5.5 ms</div>
              <p className="text-xs text-slate-500 mt-1">Real-time CPU execution with 0% cloud APIs</p>
            </div>

            <div className="bg-white p-5 rounded-2xl border border-slate-200/80 shadow-sm hover:shadow-md transition">
              <div className="flex items-center justify-between text-amber-600 mb-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Clinical Differentials</span>
                <Stethoscope className="w-5 h-5 text-amber-600" />
              </div>
              <div className="text-3xl font-black text-slate-900">6 Pathologies</div>
              <p className="text-xs text-slate-500 mt-1">FAO/WOAH rule-out against look-alikes</p>
            </div>
          </div>
        </div>
      </section>

      {/* Problem Statement & Clinical Motivation */}
      <section className="py-16 bg-white border-y border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid md:grid-cols-2 gap-10 items-center">
            <div className="space-y-4">
              <span className="text-xs font-extrabold uppercase tracking-widest text-blue-600">Problem Statement & Clinical Motivation</span>
              <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight">
                Addressing the Diagnostic Dilemma in Bovine Capripoxvirus Outbreaks
              </h2>
              <p className="text-sm text-slate-600 leading-relaxed">
                <strong>Lumpy Skin Disease (LSD)</strong> is a devastating transboundary viral infection in cattle caused by <em>Capripoxvirus</em>. Transmitted primarily through hematophagous insect vectors (<em>Stomoxys calcitrans</em> biting stable flies, mosquitoes, and ticks), it leads to severe cutaneous lesions, high pyrexia (&gt;40°C), dramatic milk yield reduction (up to 65%), infertility, and trade embargoes.
              </p>
              <p className="text-sm text-slate-600 leading-relaxed">
                In field conditions across rural dairy belts, laboratory PCR confirmation takes 3 to 7 days. Concurrently, benign look-alikes—such as <strong>Pseudo-LSD (BoHV-2)</strong>, <strong>Bovine Dermatophilosis</strong>, and <strong>Ringworm</strong>—present near-identical circular lesions, causing diagnostic confusion and either premature mass panic or catastrophic containment delays.
              </p>

              <div className="pt-2 space-y-2 text-xs font-medium text-slate-700">
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
                  <span>Instant non-invasive visual screening within <strong>5.5 milliseconds</strong></span>
                </div>
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
                  <span>Transparent visual explanation through <strong>Grad-CAM lesion attention maps</strong></span>
                </div>
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
                  <span>Automated veterinary decision support with <strong>FAO/WOAH Staging & 1-page PDF certification</strong></span>
                </div>
              </div>
            </div>

            {/* Diagnostic Matrix Preview Card */}
            <div className="bg-slate-900 text-white rounded-2xl p-6 shadow-xl border border-slate-800 space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-5 h-5 text-emerald-400" />
                  <span className="font-bold text-sm">System Validation Matrix</span>
                </div>
                <span className="text-[11px] font-mono text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
                  WOAH Terrestrial Compliant
                </span>
              </div>

              <div className="space-y-3 text-xs">
                <div className="p-3 rounded-lg bg-slate-800/60 border border-slate-700/60 flex justify-between items-center">
                  <div>
                    <div className="font-bold text-slate-200">Index Pathology</div>
                    <div className="text-slate-400 text-[11px]">Capripoxvirus (LSDV / Neethling)</div>
                  </div>
                  <span className="px-2 py-1 rounded bg-rose-500/20 text-rose-300 font-bold">Primary Target</span>
                </div>

                <div className="p-3 rounded-lg bg-slate-800/60 border border-slate-700/60 flex justify-between items-center">
                  <div>
                    <div className="font-bold text-slate-200">Pseudo-LSD Mimic</div>
                    <div className="text-slate-400 text-[11px]">Bovine Herpesvirus 2 (BoHV-2)</div>
                  </div>
                  <span className="px-2 py-1 rounded bg-amber-500/20 text-amber-300 font-semibold">Rule-Out Model</span>
                </div>

                <div className="p-3 rounded-lg bg-slate-800/60 border border-slate-700/60 flex justify-between items-center">
                  <div>
                    <div className="font-bold text-slate-200">Dermatophilosis Mimic</div>
                    <div className="text-slate-400 text-[11px]">Dermatophilus congolensis (Actinomycete)</div>
                  </div>
                  <span className="px-2 py-1 rounded bg-blue-500/20 text-blue-300 font-semibold">Paintbrush Rule-Out</span>
                </div>

                <div className="p-3 rounded-lg bg-slate-800/60 border border-slate-700/60 flex justify-between items-center">
                  <div>
                    <div className="font-bold text-slate-200">Explainable AI Engine</div>
                    <div className="text-slate-400 text-[11px]">Grad-CAM on Outermost Conv Layer</div>
                  </div>
                  <span className="px-2 py-1 rounded bg-emerald-500/20 text-emerald-300 font-semibold">Active Localization</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* End-to-End System Architecture / Methodology Pipeline */}
      <section id="architecture" className="py-16 bg-slate-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center max-w-2xl mx-auto mb-12 space-y-2">
            <span className="text-xs font-extrabold uppercase tracking-widest text-blue-600">Engineering Methodology</span>
            <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight">
              Modular Deep Learning & Clinical Pipeline
            </h2>
            <p className="text-sm text-slate-500">
              A 7-stage architectural workflow designed for real-world field deployment from dermis image acquisition to certified clinical sign-off.
            </p>
          </div>

          <div className="grid md:grid-cols-4 sm:grid-cols-2 gap-4">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm hover:border-blue-300 transition relative">
              <span className="absolute top-3 right-3 text-xs font-mono font-bold text-slate-300">01</span>
              <div className="w-9 h-9 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center font-bold text-sm mb-3">
                📸
              </div>
              <h3 className="font-bold text-sm text-slate-900">Dermis Image Capture</h3>
              <p className="text-xs text-slate-500 mt-1">High-res file upload or real-time HTML5 smartphone webcam capture with auto-rescaling to 224×224 px.</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm hover:border-blue-300 transition relative">
              <span className="absolute top-3 right-3 text-xs font-mono font-bold text-slate-300">02</span>
              <div className="w-9 h-9 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center font-bold text-sm mb-3">
                ⚡
              </div>
              <h3 className="font-bold text-sm text-slate-900">Edge Deep Inference</h3>
              <p className="text-xs text-slate-500 mt-1">MobileNetV2 neural feature extraction with INT8 quantized TFLite and ONNX runtime options.</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm hover:border-blue-300 transition relative">
              <span className="absolute top-3 right-3 text-xs font-mono font-bold text-slate-300">03</span>
              <div className="w-9 h-9 rounded-lg bg-amber-50 text-amber-600 flex items-center justify-center font-bold text-sm mb-3">
                🔥
              </div>
              <h3 className="font-bold text-sm text-slate-900">Grad-CAM XAI Maps</h3>
              <p className="text-xs text-slate-500 mt-1">Gradient-weighted backpropagation through final convolutional layers localizing nodular hotspots.</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm hover:border-blue-300 transition relative">
              <span className="absolute top-3 right-3 text-xs font-mono font-bold text-slate-300">04</span>
              <div className="w-9 h-9 rounded-lg bg-emerald-50 text-emerald-600 flex items-center justify-center font-bold text-sm mb-3">
                🩺
              </div>
              <h3 className="font-bold text-sm text-slate-900">FAO / WOAH Staging</h3>
              <p className="text-xs text-slate-500 mt-1">Lesion burden (%) & necrotic core density (%) compute Grade 0 to Grade 3 severity and quarantine days.</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm hover:border-blue-300 transition relative">
              <span className="absolute top-3 right-3 text-xs font-mono font-bold text-slate-300">05</span>
              <div className="w-9 h-9 rounded-lg bg-purple-50 text-purple-600 flex items-center justify-center font-bold text-sm mb-3">
                🔬
              </div>
              <h3 className="font-bold text-sm text-slate-900">Differential Rule-Out</h3>
              <p className="text-xs text-slate-500 mt-1">Bayesian discrimination against BoHV-2, Dermatophilosis, Ringworm, Warts, and insect allergies.</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm hover:border-blue-300 transition relative">
              <span className="absolute top-3 right-3 text-xs font-mono font-bold text-slate-300">06</span>
              <div className="w-9 h-9 rounded-lg bg-rose-50 text-rose-600 flex items-center justify-center font-bold text-sm mb-3">
                🐄
              </div>
              <h3 className="font-bold text-sm text-slate-900">Herd Risk & Plan</h3>
              <p className="text-xs text-slate-500 mt-1">Epidemiological R₀ attack rate, milk loss forecast, and 4-phase biosecurity ring cordon roadmap.</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm hover:border-blue-300 transition relative">
              <span className="absolute top-3 right-3 text-xs font-mono font-bold text-slate-300">07</span>
              <div className="w-9 h-9 rounded-lg bg-sky-50 text-sky-600 flex items-center justify-center font-bold text-sm mb-3">
                🗺️
              </div>
              <h3 className="font-bold text-sm text-slate-900">GIS & GPS Clinic Routing</h3>
              <p className="text-xs text-slate-500 mt-1">Geospatial cluster surveillance, 1962 emergency mobile ambulance dispatch, and turn-by-turn routing.</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm hover:border-blue-300 transition relative">
              <span className="absolute top-3 right-3 text-xs font-mono font-bold text-slate-300">08</span>
              <div className="w-9 h-9 rounded-lg bg-teal-50 text-teal-600 flex items-center justify-center font-bold text-sm mb-3">
                📑
              </div>
              <h3 className="font-bold text-sm text-slate-900">1-Page Certified PDF</h3>
              <p className="text-xs text-slate-500 mt-1">Deterministic single-page A4 diagnostic certificate with ear tag metadata, heatmaps, and doctor signature block.</p>
            </div>
          </div>
        </div>
      </section>

      {/* Model Benchmarks & Comparison Table */}
      <section id="benchmarks" className="py-16 bg-white border-t border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center max-w-2xl mx-auto mb-10 space-y-2">
            <span className="text-xs font-extrabold uppercase tracking-widest text-blue-600">Empirical Research Findings</span>
            <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight">
              Transfer Learning Architecture Benchmarks
            </h2>
            <p className="text-sm text-slate-500">
              Comparative evaluation of 6 fine-tuned Convolutional Neural Networks on bovine dermatological test sets.
            </p>
          </div>

          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-700 font-bold uppercase tracking-wider border-b border-slate-200">
                  <tr>
                    <th className="py-3.5 px-4">CNN Architecture</th>
                    <th className="py-3.5 px-4">Test Accuracy</th>
                    <th className="py-3.5 px-4">Test Loss</th>
                    <th className="py-3.5 px-4">Parameter Count</th>
                    <th className="py-3.5 px-4">Edge Latency (ms)</th>
                    <th className="py-3.5 px-4">Architectural Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {benchmarks.map((b, idx) => (
                    <tr
                      key={idx}
                      className={b.highlight ? "bg-blue-50/60 font-semibold text-blue-950" : "hover:bg-slate-50/50 text-slate-700"}
                    >
                      <td className="py-3 px-4 flex items-center gap-2">
                        {b.highlight && <span className="w-2 h-2 rounded-full bg-blue-600"></span>}
                        <span>{b.name}</span>
                      </td>
                      <td className="py-3 px-4 font-bold text-slate-900">{b.accuracy}</td>
                      <td className="py-3 px-4 font-mono">{b.loss}</td>
                      <td className="py-3 px-4">{b.params}</td>
                      <td className="py-3 px-4 font-mono">{b.latency}</td>
                      <td className="py-3 px-4">
                        <span className={`inline-block px-2.5 py-0.5 rounded-full text-[11px] font-medium ${
                          b.highlight
                            ? "bg-blue-600 text-white shadow-xs"
                            : "bg-slate-100 text-slate-600"
                        }`}>
                          {b.badge}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="p-4 bg-slate-50 border-t border-slate-200 text-xs text-slate-600 flex flex-col sm:flex-row items-center justify-between gap-2">
              <span className="font-medium">
                💡 <strong>Academic Note:</strong> MobileNetV2 achieved the pareto-optimal frontier: <strong>94.16% accuracy</strong> with only <strong>2.2M parameters</strong>, making it optimal for INT8 edge quantization.
              </span>
              <Link
                to="/dashboard"
                className="text-blue-600 hover:text-blue-700 font-bold inline-flex items-center gap-1 shrink-0"
              >
                Inspect Live Charts <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Novel Contributions & Clinical Innovations */}
      <section id="innovations" className="py-16 bg-slate-50 border-t border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center max-w-2xl mx-auto mb-12 space-y-2">
            <span className="text-xs font-extrabold uppercase tracking-widest text-blue-600">Key Scientific & Clinical Contributions</span>
            <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight">
              Beyond Toy Benchmarks: Production Clinical CDSS
            </h2>
            <p className="text-sm text-slate-500">
              Six production-grade modules elevating this project from a standard classification script into an operational veterinary decision support system.
            </p>
          </div>

          <div className="grid md:grid-cols-3 sm:grid-cols-2 gap-5">
            {innovations.map((item, idx) => (
              <div
                key={idx}
                className="bg-white p-6 rounded-2xl border border-slate-200/90 shadow-sm hover:shadow-md transition flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between mb-4">
                    <div className="w-10 h-10 rounded-xl bg-slate-50 border border-slate-100 flex items-center justify-center">
                      {item.icon}
                    </div>
                    <span className="text-[10px] font-mono font-bold tracking-wider uppercase px-2 py-0.5 rounded bg-slate-100 text-slate-600">
                      {item.tag}
                    </span>
                  </div>

                  <h3 className="font-bold text-sm text-slate-900 mb-2 leading-snug">
                    {item.title}
                  </h3>

                  <p className="text-xs text-slate-600 leading-relaxed">
                    {item.desc}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Interactive Live CTA Section */}
      <section className="py-14 bg-gradient-to-r from-blue-700 via-indigo-700 to-blue-800 text-white">
        <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 text-center space-y-5">
          <span className="px-3 py-1 rounded-full bg-white/10 text-white border border-white/20 text-xs font-bold uppercase tracking-wider">
            Ready for Evaluation & Live Demonstration
          </span>

          <h2 className="text-2xl sm:text-3xl md:text-4xl font-black tracking-tight">
            Experience the End-to-End Clinical Diagnostic Suite
          </h2>

          <p className="text-sm sm:text-base text-blue-100 max-w-2xl mx-auto leading-relaxed">
            Test the live image classification engine with original cattle images, inspect Grad-CAM heatmaps, verify differential diagnosis against mimics, and generate certified 1-page PDF reports.
          </p>

          <div className="pt-2 flex flex-wrap items-center justify-center gap-4">
            <Link
              to="/dashboard"
              className="px-6 py-3.5 rounded-xl bg-white text-blue-700 font-extrabold text-sm shadow-xl hover:bg-blue-50 transition transform hover:-translate-y-0.5 cursor-pointer"
            >
              Open Live Dashboard
            </Link>

            {streamlitUrl && (
              <a
                href={streamlitUrl}
                target="_blank"
                rel="noreferrer"
                className="px-6 py-3.5 rounded-xl bg-blue-900/60 hover:bg-blue-900 text-white border border-white/20 font-bold text-sm transition"
              >
                Direct Streamlit Engine ↗
              </a>
            )}
          </div>
        </div>
      </section>

      {/* Academic Citation & References Footer */}
      <footer id="references" className="bg-white border-t border-slate-200 py-10 text-xs text-slate-500">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-6">
          <div className="grid md:grid-cols-3 gap-6 pb-6 border-b border-slate-200">
            <div>
              <h4 className="font-bold text-slate-800 mb-2">Project Metadata</h4>
              <p className="leading-relaxed">
                <strong>Project Title:</strong> Automatic Detection of Lumpy Skin Disease Using Deep Learning Techniques<br />
                <strong>Primary Architecture:</strong> MobileNetV2 (94.16% Acc, Loss 0.1671)<br />
                <strong>Author / Student:</strong> Kuvalesh CD<br />
                <strong>Institutional Affiliation:</strong> Department of Computer Science & Engineering
              </p>
            </div>

            <div>
              <h4 className="font-bold text-slate-800 mb-2">Technical Standards & Regulatory Compliance</h4>
              <ul className="space-y-1">
                <li>• <strong>FAO Animal Health Manual 20:</strong> Lumpy Skin Disease Field Manual for Veterinarians</li>
                <li>• <strong>WOAH Terrestrial Manual (Chapter 3.4.12):</strong> Capripoxvirus Triage Standards</li>
                <li>• <strong>Government of India (DAHD):</strong> National LSD Advisory & 1962 Helpline Integration</li>
                <li>• <strong>IEEE / CVPR:</strong> Explainable Artificial Intelligence (Grad-CAM) Guidelines</li>
              </ul>
            </div>

            <div>
              <h4 className="font-bold text-slate-800 mb-2">Quick Navigation</h4>
              <div className="flex flex-col space-y-1.5 font-medium text-slate-600">
                <Link to="/dashboard" className="hover:text-blue-600">→ Live Diagnostic Dashboard</Link>
                {streamlitUrl && (
                  <a href={streamlitUrl} target="_blank" rel="noreferrer" className="hover:text-blue-600">→ Direct Streamlit App</a>
                )}
                <Link to="/login" className="hover:text-blue-600">→ Authentication & Security Portal</Link>
                <a href="https://github.com/kuvaleshcd-hue/-Automatic-Detection-of-Lumpy-Skin-Disease-LSD-" target="_blank" rel="noreferrer" className="hover:text-blue-600">→ GitHub Source Repository ↗</a>
              </div>
            </div>
          </div>

          <div className="flex flex-col sm:flex-row items-center justify-between text-[11px] text-slate-400">
            <span>© 2026 Kuvalesh CD. Developed for Academic Research & Demonstration.</span>
            <span className="flex items-center gap-1 mt-2 sm:mt-0">
              Built with <span className="text-rose-500">♥</span> using TensorFlow, PyTorch, React & Tailwind CSS
            </span>
          </div>
        </div>
      </footer>
    </div>
  )
}
