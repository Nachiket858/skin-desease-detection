"""
Application entry point.

Run with:
    python run.py
Or in production:
    gunicorn -w 1 -b 0.0.0.0:5000 run:app
"""
from app import create_app

app = create_app()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,     # Set True only during development
        threaded=True,   # Allow concurrent requests while model is loaded
    )
