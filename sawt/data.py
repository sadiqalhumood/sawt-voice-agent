"""Loads the restaurant systems: menu CSV, branches and delivery zones. Read-only after load."""
from __future__ import annotations

import csv
import difflib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .arabic import normalize, tokens

DATA_DIR = Path(os.environ.get("SAWT_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
BRANCH_IDS = ["ruh_olaya", "ruh_narjis", "ruh_malqa", "jed_rawdah"]


@dataclass
class Option:
    id: str
    name_ar: str
    name_en: str
    delta: float
    price_with_option: float  # straight from the CSV, used to cross-check our math


@dataclass
class OptionGroup:
    id: str
    name_ar: str
    required: bool
    min: int
    max: int
    options: dict[str, Option] = field(default_factory=dict)


@dataclass
class Item:
    id: str
    name_ar: str
    name_en: str
    category_id: str
    category_ar: str
    base_price: float
    available: dict[str, bool]
    groups: dict[str, OptionGroup] = field(default_factory=dict)
    search_tokens: set[str] = field(default_factory=set)


def _b(v: str) -> bool:
    return v.strip().lower() == "true"


class Catalog:
    def __init__(self, data_dir: Path | str = DATA_DIR):
        data_dir = Path(data_dir)
        self.items: dict[str, Item] = {}
        with open(data_dir / "menu.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                item = self.items.get(r["item_id"])
                if item is None:
                    item = Item(r["item_id"], r["item_name_ar"], r["item_name_en"], r["category_id"], r["category_ar"],
                                float(r["base_price_sar"]), {b: _b(r[f"available_{b}"]) for b in BRANCH_IDS})
                    self.items[item.id] = item
                g = item.groups.get(r["option_group_id"])
                if g is None:
                    g = OptionGroup(r["option_group_id"], r["option_group_name_ar"], _b(r["option_group_required"]),
                                    int(r["option_group_min_select"]), int(r["option_group_max_select"]))
                    item.groups[g.id] = g
                g.options[r["option_id"]] = Option(r["option_id"], r["option_name_ar"], r["option_name_en"],
                                                   float(r["option_price_delta_sar"]), float(r["item_price_with_option_sar"]))
        for item in self.items.values():
            item.search_tokens = set(tokens(f"{item.name_ar} {item.name_en} {item.category_ar} {item.category_id.replace('_', ' ')}"))
        self.branches = {b["id"]: b for b in json.loads((data_dir / "branches.json").read_text(encoding="utf-8"))}
        self.zones = {z["id"]: z for z in json.loads((data_dir / "zones.json").read_text(encoding="utf-8"))}

    # ------------------------------------------------------------ name resolution
    @staticmethod
    def _resolve(query: str, candidates: dict[str, list[str]], cutoff: float = 0.75) -> str | None:
        """Return the id whose normalized name/alias matches the query exactly, as a substring, or fuzzily."""
        q = normalize(query).removeprefix("حي ").strip()
        q_noal = q[2:] if q.startswith("ال") else q
        names = {}
        for cid, labels in candidates.items():
            for label in labels:
                n = normalize(label)
                names[n] = cid
                names[n[2:] if n.startswith("ال") else n] = cid
        if q in names:
            return names[q]
        if q_noal in names:
            return names[q_noal]
        for n, cid in names.items():
            if len(n) >= 4 and (n in q.split() or f" {n} " in f" {q} "):
                return cid
        best = difflib.get_close_matches(q_noal, list(names), n=1, cutoff=cutoff)
        return names[best[0]] if best else None

    def resolve_zone(self, area: str) -> str | None:
        return self._resolve(area, {z["id"]: [z["id"], z["name_ar"], z["name_en"], *z["aliases"]] for z in self.zones.values()})

    def resolve_branch(self, name: str) -> str | None:
        return self._resolve(name, {b["id"]: [b["id"], b["name_ar"], b["name_en"], *b["aliases"]] for b in self.branches.values()})

    def search(self, query: str, limit: int = 5) -> list[tuple[float, Item]]:
        q_tokens = tokens(query)
        q_norm = " ".join(q_tokens)
        scored = []
        for item in self.items.values():
            name = " ".join(tokens(item.name_ar)) + " " + normalize(item.name_en)
            score = 0.0
            if q_norm and q_norm in name:
                score += 3
            for qt in q_tokens:
                if qt in item.search_tokens:
                    score += 1
                elif len(qt) >= 3 and difflib.get_close_matches(qt, item.search_tokens, n=1, cutoff=0.8):
                    score += 0.6
            if score:
                scored.append((score, item))
        scored.sort(key=lambda s: (-s[0], s[1].base_price))
        return scored[:limit]
