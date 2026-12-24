"""
api.py

Web server for the Argument Coach app: a JSON API around the scorer and the
feedback engine, plus the built React front end (web/dist) when present.

Usage:
    uv run cmv-coach                 # http://localhost:8000
    uv run cmv-coach --port 8001

Development: run this, then `npm run dev` in web/ (Vite proxies /api here).
"""

import argparse
import os
import sys

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)  # model and data paths are relative to the project root

from feedback import analyze, load_reference  # noqa: E402
from predict import load_scorer  # noqa: E402

MAX_CHARS = 10_000
WEB_DIST = os.path.join(ROOT, "web", "dist")


class ScoreRequest(BaseModel):
    op: str = Field("", max_length=MAX_CHARS, description="the post being replied to")
    reply: str = Field(..., max_length=MAX_CHARS, description="the reply to score")


app = FastAPI(title="Argument Coach")
SCORER = load_scorer()
REFERENCE = load_reference()


@app.get("/api/health")
def health():
    return {"ok": True, "reference_replies": REFERENCE["n_reference_replies"]}


@app.post("/api/score")
def score_reply(req: ScoreRequest):
    if len(req.reply.split()) < 3:
        raise HTTPException(status_code=422, detail="Write at least a sentence to score.")
    return analyze(SCORER, REFERENCE, req.op, req.reply)


if os.path.isdir(WEB_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(WEB_DIST, "assets")), name="assets")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB_DIST, "index.html"))


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not os.path.isdir(WEB_DIST):
        print("web/dist not found: serving the API only. Build the UI with `cd web && npm install && npm run build`.")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
