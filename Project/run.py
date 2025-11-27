"""
Run script for AeroVision application.
Starts the FastAPI backend server with the frontend served statically.
"""

import os
import sys
import webbrowser
import time
from threading import Timer

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))


def open_browser():
    """Open browser after short delay"""
    webbrowser.open('http://localhost:8000')


def main():
    import uvicorn
    
    # Optionally open browser
    if '--open' in sys.argv or '-o' in sys.argv:
        Timer(1.5, open_browser).start()
    
    print("\n" + "="*60)
    print("  AeroVision - Radar Object Classification System")
    print("="*60)
    print("\n  Starting server at http://localhost:8000")
    print("  Press Ctrl+C to stop\n")
    print("="*60 + "\n")
    
    # Run the server
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


if __name__ == "__main__":
    main()
