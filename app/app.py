"""PhishLens web application (Flask).

Routes
  GET  /                 single-page interface
  POST /api/check        {"url": "..."} -> verdict, risk score and reasons
  POST /api/batch        {"urls": ["...", ...]} (up to 100) -> list of results
  GET  /api/history      last 20 checks saved on this computer
  DELETE /api/history    clear the history
  GET  /api/health       simple status check

Run:  python app/app.py   then open http://127.0.0.1:5000
"""

from __future__ import annotations

import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, g, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phishlens.predictor import Predictor  # noqa: E402

DB_PATH = ROOT / "app" / "history.db"
MAX_BATCH = 100

app = Flask(__name__)
predictor = Predictor()


def db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config.get("DB_PATH", DB_PATH))
        g.db.execute("""CREATE TABLE IF NOT EXISTS checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            checked_at TEXT, url TEXT, host TEXT, risk REAL, verdict TEXT)""")
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def _save(result: dict):
    conn = db()
    conn.execute("INSERT INTO checks (checked_at, url, host, risk, verdict) VALUES (?,?,?,?,?)",
                 (datetime.now().isoformat(timespec="seconds"), result["url"], result["host"],
                  result["risk"], result["verdict"]))
    conn.commit()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.post("/api/check")
def check():
    data = request.get_json(silent=True) or {}
    url = str(data.get("url", "")).strip()
    if not url:
        return jsonify(error="Please paste a link to check."), 400
    if len(url) > 2048:
        return jsonify(error="That link is too long to check."), 400
    start = time.perf_counter()
    try:
        result = predictor.check(url)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
    _save(result)
    return jsonify(result)


@app.post("/api/batch")
def batch():
    data = request.get_json(silent=True) or {}
    urls = [str(u).strip() for u in data.get("urls", []) if str(u).strip()]
    if not urls:
        return jsonify(error="No links found."), 400
    if len(urls) > MAX_BATCH:
        return jsonify(error=f"Please check at most {MAX_BATCH} links at a time."), 400
    out = []
    for u in urls:
        try:
            r = predictor.check(u)
            out.append({k: r[k] for k in ("url", "host", "risk", "verdict")})
        except ValueError as exc:
            out.append({"url": u, "error": str(exc)})
    return jsonify(results=out)


@app.get("/api/history")
def history():
    rows = db().execute("SELECT checked_at, url, risk, verdict FROM checks ORDER BY id DESC LIMIT 20").fetchall()
    return jsonify(history=[dict(zip(("checked_at", "url", "risk", "verdict"), r)) for r in rows])


@app.delete("/api/history")
def clear_history():
    conn = db()
    conn.execute("DELETE FROM checks")
    conn.commit()
    return jsonify(status="cleared")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
