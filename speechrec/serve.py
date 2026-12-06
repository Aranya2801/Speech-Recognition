"""Small web demo: record from the microphone in the browser, get the digits back.

    python -m speechrec.serve --checkpoint checkpoints/conformer_mct.pt
    # then open http://localhost:8000
"""
from __future__ import annotations

import argparse
import io
import os
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from .data import load_wav
from .infer import Recognizer

WEB = Path(__file__).resolve().parent.parent / "web"
MAX_BYTES = 10 * 1024 * 1024


def create_app(checkpoint: str) -> FastAPI:
    app = FastAPI(title="speechrec", docs_url="/docs")
    rec = Recognizer(checkpoint)

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/health")
    def health():
        return {"ok": True, "model": rec.cfg["name"]}

    @app.post("/api/transcribe")
    async def transcribe(request: Request):
        body = await request.body()
        if not body:
            raise HTTPException(400, "send a WAV file as the request body")
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "file too large (10 MB max)")
        try:
            audio = load_wav(io.BytesIO(body))
        except Exception as exc:  # scipy raises ValueError for most bad headers, but not all
            raise HTTPException(400, f"could not read WAV: {exc}") from exc
        if len(audio) < 800:
            raise HTTPException(400, "audio shorter than 0.1 s")
        return asdict(rec.transcribe(audio))

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("SPEECHREC_CHECKPOINT", "checkpoints/conformer_mct.pt"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    import uvicorn

    uvicorn.run(create_app(args.checkpoint), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
