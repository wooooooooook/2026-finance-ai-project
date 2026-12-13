"""공통 유틸: 경로, .env 로드, OpenDART 호출 카운터."""
import os
import time
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
RAW26 = ROOT / "raw_2026"
WORK = ROOT / "work"
DISC = RAW / "debt_disclosure"
EXCLUDE = {"004730", "217590"}


def load_env():
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()

# --- OpenDART 호출 카운터 (일자별 파일에 누적) ---
DART_LIMIT = 19000  # 키당 약 20,000건 → 여유 두고 19,000에서 멈춤
_counter_file = WORK / "dart_call_count.json"


def _load_count():
    today = time.strftime("%Y-%m-%d")
    if _counter_file.exists():
        d = json.loads(_counter_file.read_text())
        if d.get("date") == today:
            return d
    return {"date": today, "count": 0}


def dart_get(url, params, delay=0.25, retries=3):
    d = _load_count()
    if d["count"] >= DART_LIMIT:
        raise RuntimeError(f"OpenDART 일일 호출 한도 도달: {d['count']}")
    params = dict(params)
    params["crtfc_key"] = os.environ["OPENDART_API_KEY"]
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            d["count"] += 1
            _counter_file.parent.mkdir(exist_ok=True)
            _counter_file.write_text(json.dumps(d))
            time.sleep(delay)
            return r
        except Exception as e:  # noqa
            last = e
            time.sleep(2 * (i + 1))
    raise last


def dart_count():
    return _load_count()["count"]
