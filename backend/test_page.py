"""Offline tests: the backend serves the page, and the built page is current.

Run:
    pytest test_page.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

import main

client = TestClient(main.app)


def test_the_page_is_served():
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"] and '/app.js' in page.text
    script = client.get("/app.js")
    assert script.status_code == 200 and "javascript" in script.headers["content-type"]
    assert client.get("/api/status").json()["status"] == "ok"


def test_the_built_page_matches_its_source():
    """If this fails: cd web-build && npm install && npm run build"""
    source = Path(main.__file__).resolve().parent.parent / "prediction-market-platform.jsx"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest in (main.WEB / "app.js").read_text(encoding="utf-8").splitlines()[0]


def test_other_websites_cannot_read_your_data():
    allowed = lambda origin: client.get("/api/status", headers={"Origin": origin}).headers.get("access-control-allow-origin")
    assert allowed("http://localhost:5173") and allowed("http://127.0.0.1:3000")
    assert allowed("https://example.com") is None and allowed("http://localhost.example.com") is None
