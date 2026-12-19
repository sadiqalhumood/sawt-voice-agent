# Decisions log (one line each)

- Python 3.12 venv via uv; core package has zero runtime dependencies (LLM/STT/TTS HTTP calls use urllib).
- State stores only caller-given facts; branch/fee/ETA/prices/issues/step are recomputed by `derive()` and `current_step()` on every use.
- Required groups `portion`/`size`/`meal` must be asked: the line is kept with a `needs_choice` issue instead of being rejected, so early info is not lost.
- Other required groups default to the first 0-price option (CSV order) and are listed in `defaults_to_mention` for the read-back.
- "عادي"/regular maps to the item's basic size when the item has no `regular` (single/small), because callers say عادي for the default size.
- Option words that match no option of that item (e.g. "بدون صوص" on a burger) are kept as line notes and reported back (`kept_as_note`).
- `selections` is a JSON string array in the tool schema (`'large'`, `'group=value'`) for provider compatibility; Python callers may also pass a dict.
- Adding an item that is unavailable at the already-known branch is rejected with alternatives; items that become unavailable after a branch change are flagged, never deleted.
- Giving a delivery area implies delivery; giving a pickup branch implies pickup. Switching modes clears the other mode's data and suggests the branch nearest the old area (not auto-selected).
- Changing the delivery area clears the old address note (it belonged to the old area).
- `review` step = a read-back happened but the order changed since; a fresh `get_quote` is required.
- Complaint and human handoff are terminal for ordering: `confirm_order` is refused, no order is created.
- After confirmation the order is closed for edits; changes go through `request_human`.
- Order and complaint IDs are random 6-digit numbers checked for uniqueness in `data/orders.json`; idempotency key = session_id:snapshot_hash.
- Delivery fees are whole riyals and include VAT, like menu prices.
- Spoken numbers use Saudi colloquial forms (مية، ميتين، احدعش) with ones before tens; 5+ digit runs are read digit by digit.
