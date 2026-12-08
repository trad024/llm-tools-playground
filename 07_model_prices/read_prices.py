"""Read Groq's model list + prices from Groq's own docs page; record price, date read, URL.
Run: python 07_model_prices/read_prices.py   -> prices.json + index.html (open it in a browser)
"""
import datetime
import hashlib
import html
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from lmnr import Laminar, observe

HERE = Path(__file__).resolve().parent
URL = "https://console.groq.com/docs/models"

ROW = re.compile(
    r"(?<!\S)(?P<id>[a-z0-9][\w.\-/]*) (?P<speed>\d+|-) "
    r"(?:(?P<contact>Contact Sales) Contact Sales"
    r"|\$(?P<inp>[\d.]+) input \$(?P<out>[\d.]+) output"
    r"|\$(?P<unit>[\d.]+) per (?P<per>hour|1M characters))"
    r"(?: (?P<limits>[\d.]+K [A-Z]+ [\d.]+K? RPM))? (?P<ctx>[\d,]+|-) (?P<maxc>[\d,]+|-)")


def page_text(raw: str) -> str:
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", raw, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw)))


@observe(name="read_prices", tags=["model-prices"])  # the returned snapshot is stored as the span output
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read().decode("utf-8", "ignore")
    text = page_text(raw)
    read_on = datetime.date.today().isoformat()
    sections = {"production": ("Production Models", "Preview Models"), "preview": ("Preview Models", "Deprecated Models")}
    rows = []
    for tier, (a, b) in sections.items():
        chunk = text[text.index(a):text.index(b)]
        for m in ROW.finditer(chunk):
            d = m.groupdict()
            price = ("contact sales" if d["contact"] else
                     {"input_per_1M_usd": float(d["inp"]), "output_per_1M_usd": float(d["out"])} if d["inp"] else
                     {f"usd_per_{d['per'].replace(' ', '_')}": float(d["unit"])})
            rows.append({"model_id": d["id"], "status": tier, "price": price, "rate_limit": d["limits"],
                         "context": d["ctx"], "max_completion": d["maxc"], "date_read": read_on, "source_url": URL})
    assert rows, "no rows parsed: page layout changed"
    # Cross-check with the provider's own API: which of these models does my account actually get?
    api = set()
    try:
        req = urllib.request.Request("https://api.groq.com/openai/v1/models", headers={
            "Authorization": "Bearer " + os.environ["GROQ_API_KEY"], "User-Agent": "stage4-price-check"})
        api = {m["id"] for m in json.load(urllib.request.urlopen(req, timeout=20))["data"]}
    except Exception as e:  # no key / offline: the page just omits the check
        print("API check skipped:", e)
    for r in rows:
        r["served_to_my_account"] = (r["model_id"] in api) if api else None
    snap = {"source_url": URL, "date_read": read_on, "page_sha256": hashlib.sha256(text.encode()).hexdigest()[:12],
            "models": rows, "served_but_not_in_docs": sorted(api - {r["model_id"] for r in rows})}
    (HERE / "prices.json").write_text(json.dumps(snap, indent=1), encoding="utf-8")
    html_out = (HERE / "template.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(snap))
    (HERE / "index.html").write_text(html_out, encoding="utf-8")
    print(f"{len(rows)} models -> prices.json, index.html (API check: {len(api)} served)")
    return snap


if __name__ == "__main__":
    load_dotenv(HERE.parent / ".env")
    if os.getenv("LMNR_PROJECT_API_KEY"):
        Laminar.initialize(
            project_api_key=os.environ["LMNR_PROJECT_API_KEY"],
            base_url=os.getenv("LMNR_BASE_URL", "http://localhost"),
            http_port=int(os.getenv("LMNR_HTTP_PORT", "8000")),
            grpc_port=int(os.getenv("LMNR_GRPC_PORT", "8001")))
    main()
    Laminar.flush()
