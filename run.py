"""
TopicLens Entry Point
Run with: python run.py
"""

import uvicorn
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

if __name__ == "__main__":
    print("""
║         TopicLens  🔬                   ║
║  NLP Topic Modeling Engine               ║
║  API docs:  http://localhost:8000/docs   ║
║  Frontend:  http://localhost:8000        ║
    """)

    uvicorn.run(
        "backend.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
