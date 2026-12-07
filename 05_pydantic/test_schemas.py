"""Offline check: python 05_pydantic/test_schemas.py"""
import json
from pydantic import ValidationError
from validate import check

item = {"task": "Do X", "owner": "Ann", "deadline": None, "status": "committed"}
ok = lambda **kw: json.dumps({"action_items": [{**item, **kw}], "decisions": [], "open_questions": []})

check(ok())                                                  # valid
check(ok(owner=None, status="unassigned"))                   # valid unassigned
bad = [
    ok(status="done"),                                       # status not allowed
    ok(owner=None),                                          # owner null but status committed
    ok(status="unassigned"),                                 # has owner but unassigned
    ok(task="  "),                                           # blank task
    ok(priority="high"),                                     # extra key
    '{"action_items": [], "decisions": []}',                 # missing field
    "```json\n" + ok() + "\n```",                            # code fence = not bare JSON
    "not json",
]
for raw in bad:
    try:
        check(raw)
    except ValidationError:
        continue
    raise AssertionError(f"should have been rejected: {raw[:60]}")
print("schema tests passed")
