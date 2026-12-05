"""Entry point for TrustShield AI."""
import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"\n  TrustShield AI  ->  http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=debug)
