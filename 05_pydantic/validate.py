"""Validate Stage 3 extraction outputs against the Meeting schema.
Valid records -> out/valid.jsonl ; invalid records are rejected and logged -> out/rejected.log + out/rejected.jsonl
Usage: python 05_pydantic/validate.py [results_dir]
"""
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from schemas import Meeting, Settings

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DEFAULT_RESULTS = Path(r"C:\Users\Moataz\prompt_lab\results")  # Stage 3 output, read-only


def check(raw: str) -> Meeting:
    """Strict: the output must be bare JSON matching the schema (no fences, no extra text)."""
    return Meeting.model_validate_json(raw)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(HERE.parent / ".env")
    try:
        Settings.from_env()
        print("config: OK")
    except ValidationError as e:
        print("config: INVALID ->", "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))

    results = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESULTS
    OUT.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(OUT / "rejected.log", "w", "utf-8")])
    log = logging.getLogger("validate")

    stats = {}
    with open(OUT / "valid.jsonl", "w", encoding="utf-8") as ok, open(OUT / "rejected.jsonl", "w", encoding="utf-8") as bad:
        for vdir in sorted(p for p in results.iterdir() if p.is_dir()):
            s = stats.setdefault(vdir.name, {"valid": 0, "rejected": 0})
            for f in sorted(vdir.glob("*.json"), key=lambda p: (p.stem != "injection", p.stem.zfill(3))):
                rec = json.loads(f.read_text(encoding="utf-8"))
                try:
                    m = check(rec["output"])
                    ok.write(json.dumps({"version": vdir.name, "id": rec["id"], **m.model_dump()}) + "\n")
                    s["valid"] += 1
                except ValidationError as e:
                    reasons = [f"{'.'.join(map(str, x['loc'])) or '<root>'}: {x['msg']}" for x in e.errors()]
                    log.warning(f"REJECTED {vdir.name}/{f.name} | {'; '.join(reasons)}")
                    bad.write(json.dumps({"version": vdir.name, "id": rec["id"], "reasons": reasons}) + "\n")
                    s["rejected"] += 1

    print(f"\n{'version':8}{'valid':>6}{'rejected':>10}")
    for v, s in stats.items():
        print(f"{v:8}{s['valid']:>6}{s['rejected']:>10}")
    print("\nlogged to 05_pydantic/out/rejected.log")


if __name__ == "__main__":
    main()
