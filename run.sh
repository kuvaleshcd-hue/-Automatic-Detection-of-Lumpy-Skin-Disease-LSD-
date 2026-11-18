#!/bin/bash
# ==============================================================================
# Automatic Detection of Lumpy Skin Disease (LSD) - One-Click Launcher
# ==============================================================================

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "======================================================================"
echo "🐄 Starting Automatic Detection of Lumpy Skin Disease Platform"
echo "======================================================================"

# 1. Check Python virtual environment
if [ -d "$PROJECT_DIR/.venv" ]; then
    PYTHON_EXEC="$PROJECT_DIR/.venv/bin/python"
    STREAMLIT_EXEC="$PROJECT_DIR/.venv/bin/streamlit"
else
    PYTHON_EXEC="python3"
    STREAMLIT_EXEC="streamlit"
fi

# 2. Check if Streamlit port 8501 is occupied
if lsof -Pi :8501 -sTCP:LISTEN -t >/dev/null ; then
    echo "ℹ️  Streamlit is already running on port 8501."
else
    echo "🚀 Starting Streamlit Clinical Diagnostic Backend (Port 8501)..."
    STREAMLIT_CONFIG_DIR="$PROJECT_DIR/.streamlit" \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    MPLCONFIGDIR=/tmp \
    "$STREAMLIT_EXEC" run app.py --server.port 8501 --server.headless true &
    STREAMLIT_PID=$!
fi

# 3. Check if frontend node_modules exist
if [ ! -d "$PROJECT_DIR/frontend/node_modules" ]; then
    echo "📦 Installing React frontend dependencies..."
    cd "$PROJECT_DIR/frontend" && npm install && cd "$PROJECT_DIR"
fi

# 4. Check if Vite port 5173 is occupied
if lsof -Pi :5173 -sTCP:LISTEN -t >/dev/null ; then
    echo "ℹ️  Frontend is already running on port 5173."
else
    echo "🚀 Starting React Auth & Diagnostic Dashboard (Port 5173)..."
    cd "$PROJECT_DIR/frontend"
    node ./node_modules/vite/bin/vite.js --port 5173 --host &
    FRONTEND_PID=$!
    cd "$PROJECT_DIR"
fi

# Give servers 2 seconds to initialize
sleep 2

echo ""
echo "======================================================================"
echo "✅ Both Services are Active and Ready!"
echo "----------------------------------------------------------------------"
echo "🌐 React Auth & Diagnostic Hub : http://localhost:5173"
echo "🔬 Streamlit Core Suite        : http://localhost:8501"
echo "======================================================================"
echo ""

# Attempt to open browser automatically on macOS
if command -v open >/dev/null 2>&1; then
    open "http://localhost:5173"
fi

# Graceful cleanup on Ctrl+C
cleanup() {
    echo ""
    echo "🛑 Stopping background services..."
    [ -n "$STREAMLIT_PID" ] && kill "$STREAMLIT_PID" 2>/dev/null
    [ -n "$FRONTEND_PID" ] && kill "$FRONTEND_PID" 2>/dev/null
    echo "Done."
    exit 0
}

trap cleanup INT TERM

# Keep script running to maintain logs if spawned in terminal
wait
