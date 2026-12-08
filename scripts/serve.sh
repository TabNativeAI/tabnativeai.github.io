#!/bin/sh
# Serve the web app on http://localhost:8080 (OPFS needs a secure context; localhost is one).
# Sends Cache-Control: no-cache so a rebuilt app is picked up on reload.
cd "$(dirname "$0")/../web" && exec python3 -c '
import http.server, sys
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
' "${PORT:-8080}"
