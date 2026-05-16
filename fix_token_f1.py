"""
Patch token_f1 in m3.ipynb to normalize Unicode hyphens before token comparison.
Non-breaking hyphens (U+2011), en-dashes (U+2013), etc. from LLM output
cause exact-match failures against gold answers that use ASCII hyphens.
"""
import json

with open("m3.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

OLD = (
    "def token_f1(pred: str, gold: str) -> float:\n"
    "    pred_tokens = pred.strip().split()\n"
    "    gold_tokens = gold.strip().split()\n"
)

NEW = (
    "def _normalize_hyphens(text: str) -> str:\n"
    "    # Collapse non-breaking hyphen, en-dash, em-dash → ASCII hyphen\n"
    "    for ch in ('\\u2011', '\\u2013', '\\u2014', '\\u2012'):\n"
    "        text = text.replace(ch, '-')\n"
    "    return text\n"
    "\n"
    "def token_f1(pred: str, gold: str) -> float:\n"
    "    pred_tokens = _normalize_hyphens(pred).strip().split()\n"
    "    gold_tokens = _normalize_hyphens(gold).strip().split()\n"
)

patched = 0
for cell in nb["cells"]:
    src = "".join(cell.get("source", []))
    if OLD.replace("\n", "") in src.replace("\n", ""):
        # Rebuild source lines with the patch applied
        full = "".join(cell["source"])
        full_new = full.replace(
            "def token_f1(pred: str, gold: str) -> float:\n"
            "    pred_tokens = pred.strip().split()\n"
            "    gold_tokens = gold.strip().split()\n",
            NEW,
        )
        cell["source"] = [line + "\n" for line in full_new.split("\n")]
        # Fix last line (no trailing newline)
        if cell["source"]:
            cell["source"][-1] = cell["source"][-1].rstrip("\n")
        patched += 1

print(f"Cells patched: {patched}")

with open("m3.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Done.")
