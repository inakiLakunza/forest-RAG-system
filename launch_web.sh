#!/bin/bash

# Launch script for Forest RAG Web Interface

echo "================================================"
echo "  Forest RAG System - Web Interface Launcher"
echo "================================================"
echo ""

# Check if Flask is installed
if ! python3 -c "import flask" 2>/dev/null; then
    echo "❌ Flask not found. Installing..."
    pip install flask
fi

# Check if .env exists
if [ ! -f .env ]; then
    echo "❌ .env file not found!"
    echo "Please create a .env file with your OPENAI_API_KEY"
    exit 1
fi

# Check if templates folder exists
if [ ! -d templates ]; then
    echo "📁 Creating templates folder..."
    mkdir templates
fi

# Check if uploads folder exists
if [ ! -d uploads ]; then
    echo "📁 Creating uploads folder..."
    mkdir uploads
fi

# Check if database exists
if [ ! -f database/forest_species.db ]; then
    echo "❌ Database not found!"
    echo "Please run setup scripts first:"
    echo "  python scripts/2_setup_databases.py"
    echo "  python scripts/3_process_and_embed.py"
    echo "  python scripts/4_build_knowledge_graph.py"
    exit 1
fi

echo "✅ All checks passed!"
echo ""
echo "🚀 Starting web server..."
echo "   Access at: http://localhost:5000"
echo "   Press Ctrl+C to stop"
echo ""

# Launch the app
python3 app.py