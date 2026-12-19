"""Mock order system: a JSON file with idempotent creation (key = session_id + snapshot hash)."""
from __future__ import annotations

import json
import random
from pathlib import Path


class OrderStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"orders": {}, "keys": {}, "complaints": {}}

    def _save(self, db: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(db, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def _new_id(taken: dict) -> str:
        while True:
            oid = str(random.randint(100000, 999999))
            if oid not in taken:
                return oid

    def create_order(self, key: str, record: dict) -> tuple[str, bool]:
        """Returns (order_id, created). A repeated key returns the original order and creates nothing."""
        db = self._load()
        if key in db["keys"]:
            return db["keys"][key], False
        oid = self._new_id(db["orders"])
        db["orders"][oid] = {"order_id": oid, "idempotency_key": key, **record}
        db["keys"][key] = oid
        self._save(db)
        return oid, True

    def create_complaint(self, record: dict) -> str:
        db = self._load()
        db.setdefault("complaints", {})
        cid = self._new_id(db["complaints"])
        db["complaints"][cid] = {"complaint_id": cid, **record}
        self._save(db)
        return cid

    def orders(self) -> dict:
        return self._load()["orders"]
