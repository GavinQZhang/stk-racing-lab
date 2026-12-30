"""Local demo server with byte-range support for seeking to an overtake."""

from __future__ import annotations

import argparse
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


def bounds(header, size):
    """An inclusive start and end for one HTTP byte range."""
    if not header:
        return 0, size - 1
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match or size <= 0:
        raise ValueError("Invalid byte range")
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), size - 1) if last else size - 1
    else:
        start = max(0, size - int(last))
        end = size - 1
    if start < 0 or end < start or start >= size:
        raise ValueError("Unsatisfiable byte range")
    return start, end


def published(root):
    files = {"/": root / "index.html"}
    for document in [
        "index.html",
        "compare.html",
        "lab.html",
        "hard.html",
        "world.html",
        "choices.html",
        "sectors.html",
        "challenge.html",
        "failure.html",
    ]:
        if (root / document).is_file():
            files["/" + document] = root / document
    for name in ("media", "results", "agents"):
        for item in (root / name).rglob("*"):
            if item.is_file() and item.suffix in (
                ".mp4",
                ".vtt",
                ".csv",
                ".json",
                ".png",
                ".jpg",
                ".gif",
                ".zip",
                ".npz",
            ):
                files["/" + item.relative_to(root).as_posix()] = item
    return files


def handler(root):
    assets = published(root)

    class Preview(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def respond(self, send):
            path = assets.get(unquote(urlsplit(self.path).path))
            if not path or not path.is_file():
                self.send_error(404)
                return
            size = path.stat().st_size
            header = self.headers.get("Range")
            try:
                start, end = bounds(header, size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206 if header else 200)
            if header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_header(
                "Content-Type",
                mime + ("; charset=utf-8" if mime.startswith("text/") else ""),
            )
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            if send:
                with path.open("rb") as f:
                    f.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        data = f.read(min(remaining, 65536))
                        if not data:
                            break
                        try:
                            self.wfile.write(data)
                        except (ConnectionResetError, BrokenPipeError):
                            break
                        remaining -= len(data)

    return Preview


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8139)
    a = p.parse_args()
    with ThreadingHTTPServer(
        ("127.0.0.1", a.port), handler(Path(__file__).resolve().parents[1])
    ) as server:
        print(
            f"STK Racing Lab  http://127.0.0.1:{server.server_port}/    Ctrl+C to stop",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
