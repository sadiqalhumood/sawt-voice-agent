"""Arabic text helpers: normalization for matching, digit handling, and spoken numbers for TTS."""
from __future__ import annotations

import re
import unicodedata

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # tashkeel + tatweel
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_PUNCT = re.compile(r"[^\w\s]")

# Saudi dialect / loanword spellings -> the spelling used in the menu. Keys and values are normalized forms.
DIALECT_ALIASES = {
    "برقر": "برجر", "بيرقر": "برجر", "همبرقر": "برجر", "همبرجر": "برجر", "burger": "برجر",
    "ببسي": "غازي", "بيبسي": "غازي", "بيبسى": "غازي", "كولا": "غازي", "سفن": "غازي", "pepsi": "غازي", "cola": "غازي",
    "مويه": "مياه", "مويا": "مياه", "ماي": "مياه", "موي": "مياه", "water": "مياه",
    "شاورمه": "شاورما", "شورما": "شاورما", "shawarma": "شاورما",
    "سندوتش": "ساندويتش", "ساندوتش": "ساندويتش", "سندويش": "ساندويتش", "سندويتش": "ساندويتش",
    "بروست": "بروستد", "رز": "ارز", "عيش": "ارز", "كبسة": "كبسه", "مندى": "مندي",
    "باستا": "باستا", "مكرونه": "مكرونه", "معكرونه": "مكرونه",
    "كرك": "كرك", "قهوه": "قهوه", "شاهي": "شاي", "دجاجه": "دجاج", "فراخ": "دجاج",
}


def to_western_digits(text: str) -> str:
    return text.translate(_DIGITS)


def normalize(text: str) -> str:
    """Normalize for matching: strip diacritics, unify alef/ya/ta-marbuta, western digits, lowercase."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _DIACRITICS.sub("", text).translate(_LETTERS).translate(_DIGITS).lower()
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    """Normalized tokens with dialect aliases applied and the definite article stripped."""
    out = []
    for tok in normalize(text).split():
        tok = DIALECT_ALIASES.get(tok, tok)
        if tok.startswith("ال") and len(tok) > 4:
            tok = tok[2:]
        tok = DIALECT_ALIASES.get(tok, tok)
        out.append(tok)
    return out


def normalize_transcript(text: str) -> str:
    """Post-STT cleanup: unify digits and whitespace but keep the Arabic spelling for the LLM."""
    return " ".join(to_western_digits(text or "").split())


# ---------------------------------------------------------------- spoken numbers (Saudi register)
_ONES = ["صفر", "واحد", "اثنين", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة",
         "احدعش", "اثنعش", "ثلطعش", "اربعطعش", "خمسطعش", "ستطعش", "سبعطعش", "ثمنطعش", "تسعطعش"]
_TENS = {20: "عشرين", 30: "ثلاثين", 40: "أربعين", 50: "خمسين", 60: "ستين", 70: "سبعين", 80: "ثمانين", 90: "تسعين"}
_HUNDREDS = {1: "مية", 2: "ميتين", 3: "ثلاثمية", 4: "أربعمية", 5: "خمسمية", 6: "ستمية", 7: "سبعمية", 8: "ثمانمية", 9: "تسعمية"}


def _below_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens * 10] if ones == 0 else f"{_ONES[ones]} و{_TENS[tens * 10]}"


def _below_1000(n: int) -> str:
    h, rest = divmod(n, 100)
    parts = [_HUNDREDS[h]] if h else []
    if rest:
        parts.append(_below_100(rest))
    return " و".join(parts)


def number_to_words(n: int) -> str:
    """125 -> 'مية وخمسة وعشرين' (spoken Saudi form, ones before tens)."""
    if n < 0:
        return "سالب " + number_to_words(-n)
    if n < 1000:
        return _below_1000(n) if n else _ONES[0]
    if n >= 1_000_000:
        return " ".join(_ONES[int(d)] for d in str(n))
    th, rest = divmod(n, 1000)
    if th == 1:
        head = "ألف"
    elif th == 2:
        head = "ألفين"
    elif th <= 10:
        head = f"{_below_100(th)} آلاف"
    else:
        head = f"{_below_1000(th)} ألف"
    return head if rest == 0 else f"{head} و{_below_1000(rest)}"


def digits_to_words(s: str) -> str:
    """Read an ID digit by digit: '482913' -> 'أربعة، ثمانية، اثنين، ...'."""
    return "، ".join(_ONES[int(d)] for d in s if d.isdigit())


_NUM = re.compile(r"(?<![\d.])(\d+)(?:\.(\d{1,2}))?(?!\d)(\s*ريال)?")


def speakable(text: str) -> str:
    """Prepare an Arabic reply for TTS: 5+ digit runs (order IDs, phones) digit by digit,
    other numbers as words, 'SAR' as ريال."""
    text = re.sub(r"[*_#`]+", "", to_western_digits(text)).replace("SAR", "ريال").replace("ر.س", "ريال")
    text = " ".join(text.split())
    text = text.replace("×", " ")

    def repl(m: re.Match) -> str:
        whole, frac, riyal = m.group(1), m.group(2), m.group(3) or ""
        if len(whole) >= 5 and not frac:
            return digits_to_words(whole) + riyal
        words = number_to_words(int(whole)) + riyal
        if frac and int(frac):
            words += f" و{number_to_words(int(frac.ljust(2, '0')))} هللة"
        return words

    return _NUM.sub(repl, text)
