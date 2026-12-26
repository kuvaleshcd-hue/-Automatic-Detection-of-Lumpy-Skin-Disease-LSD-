# Cloud Deployment Guide (Streamlit Community Cloud + Vercel)

This repository is configured for split cloud deployment:
- **Backend & ML Diagnostics (`app.py`)** -> **Streamlit Community Cloud**
- **Frontend Portal & Auth UI (`frontend/`)** -> **Vercel**

---

## Step 1: Deploy the Python ML Backend on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** -> **Yup, I have an app**.
3. Configure the deployment:
   - **Repository:** `kuvaleshcd-hue/-Automatic-Detection-of-Lumpy-Skin-Disease-LSD-`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings**:
   - **Python version:** `3.11` or `3.12` (required for TensorFlow & Keras 3.15).
5. Click **Deploy!** and copy your live app URL (e.g. `https://<your-app>.streamlit.app`).
   - Make sure the Streamlit app visibility is **Public** so Vercel can embed it via `?embed=true`.

---

## Step 2: Deploy the React Frontend on Vercel

1. Go to [vercel.com/new](https://vercel.com/new) and import `kuvaleshcd-hue/-Automatic-Detection-of-Lumpy-Skin-Disease-LSD-`.
2. Configure the project:
   - **Root Directory:** `frontend`
   - **Framework Preset:** `Vite` (auto-detected via `frontend/vercel.json`)
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
3. Under **Environment Variables**, add:
   - **Key:** `VITE_STREAMLIT_URL`
   - **Value:** `https://<your-app>.streamlit.app` *(your Step 1 URL, no trailing slash)*
4. Click **Deploy** and copy your live Vercel URL (e.g. `https://<your-frontend>.vercel.app`).

---

## Step 3: Link Back from Streamlit to Vercel (Optional)

In your Streamlit Community Cloud app -> **Settings** -> **Secrets**, add:

```toml
FRONTEND_URL = "https://<your-frontend>.vercel.app"
```

This adds a link in the standalone Streamlit sidebar back to your Vercel Auth Portal.

---

## Notes

- **Local development** continues to work seamlessly via `./run.sh` (`localhost:5173` <-> `localhost:8501`).
- **Dr. Bovine AI Chatbot:** Connects to **Groq AI** when `GROQ_API_KEY` (or `VITE_GROQ_API_KEY`) is configured or entered in the chat widget, and automatically falls back to its built-in trilingual offline veterinary knowledge base (English, Kannada, Hindi) otherwise.
