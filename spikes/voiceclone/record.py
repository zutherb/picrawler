"""Read sentences aloud in the browser, one WAV each, as training data for the own voice.

    python3 record.py [--out ~/voiceclone-recordings/NAME] [--sentences sentences_de.txt] [--port 8095]

Opens http://127.0.0.1:8095 : space ends a sentence and shows the next one, "R" says it again,
arrow keys go back and forth. It goes on where it was left. Nothing but the standard library;
the server listens on this computer only. The recordings are a person's voice: they stay out of git.
Result: wavs/NNN.wav (mono, 16 bit, the microphone's rate) and metadata.csv (NNN.wav|text),
the format of prepare.py.
"""
import argparse
import http.server
import io
import json
import pathlib
import re
import wave
import webbrowser

HERE = pathlib.Path(__file__).resolve().parent
MAX_BYTES = 20 << 20
PAGE = (HERE / "record.html")


class Takes:
    def __init__(self, out, sentences):
        self.out, self.sentences = out, sentences
        (out / "wavs").mkdir(parents=True, exist_ok=True)

    def path(self, number):
        return self.out / "wavs" / ("%03d.wav" % (number + 1))

    def done(self):
        return [self.path(i).exists() for i in range(len(self.sentences))]

    def save(self, number, data):
        with wave.open(io.BytesIO(data)) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or not w.getnframes():
                raise ValueError("expected mono, 16 bit")
        part = self.path(number).with_suffix(".part")
        part.write_bytes(data)
        part.replace(self.path(number))
        (self.out / "metadata.csv").write_text("".join(
            "%s|%s\n" % (self.path(i).name, text) for i, text in enumerate(self.sentences) if self.path(i).exists()), "utf-8")


class Handler(http.server.BaseHTTPRequestHandler):

    def reply(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def ours(self):
        """Only this page: no other web site may write here, also not by a name that points to this computer."""
        port = self.server.server_address[1]
        hosts = ["127.0.0.1:%d" % port, "localhost:%d" % port]
        return self.headers.get("Host") in hosts and self.headers.get("Origin", "http://" + hosts[0]) in ["http://" + h for h in hosts]

    def do_GET(self):
        if not self.ours():
            self.reply(403, b"{}")
        elif self.path == "/":
            self.reply(200, PAGE.read_bytes(), "text/html")
        elif self.path == "/state":
            takes = self.server.takes
            self.reply(200, json.dumps({"sentences": takes.sentences, "done": takes.done()}).encode())
        else:
            self.reply(404, b"{}")

    def do_POST(self):
        found = re.fullmatch(r"/take/(\d{1,4})", self.path)
        size = int(self.headers.get("Content-Length") or 0)
        takes = self.server.takes
        if not self.ours() or not found or int(found.group(1)) >= len(takes.sentences) or not 0 < size <= MAX_BYTES:
            self.close_connection = True
            self.reply(400, b"{}")
            return
        try:
            takes.save(int(found.group(1)), self.rfile.read(size))
        except (ValueError, EOFError, wave.Error) as e:
            self.reply(400, json.dumps({"error": str(e)}).encode())
            return
        self.reply(200, b"{}")

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path.home() / "voiceclone-recordings" / "de")
    parser.add_argument("--sentences", type=pathlib.Path, default=HERE / "sentences_de.txt")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    sentences = [s.strip() for s in args.sentences.read_text("utf-8").splitlines() if s.strip()]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.takes = Takes(args.out.expanduser(), sentences)
    url = "http://127.0.0.1:%d" % args.port
    print("%s  %d sentences, %d recorded, in %s" % (url, len(sentences), sum(server.takes.done()), server.takes.out), flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
