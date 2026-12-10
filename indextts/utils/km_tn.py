"""Khmer text and number normalization utilities for IndexTTS-2.5."""

import re
from typing import Dict, Tuple

KHMER_TO_ASCII_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

_UNITS = (
    "",
    "មួយ",
    "ពីរ",
    "បី",
    "បួន",
    "ប្រាំ",
    "ប្រាំមួយ",
    "ប្រាំពីរ",
    "ប្រាំបី",
    "ប្រាំបួន",
)

_DIGITS = ("សូន្យ",) + _UNITS[1:]

_TENS: Dict[int, str] = {
    2: "ម្ភៃ",
    3: "សាមសិប",
    4: "សែសិប",
    5: "ហាសិប",
    6: "ហុកសិប",
    7: "ចិតសិប",
    8: "ប៉ែតសិប",
    9: "កៅសិប",
}

KHMER_MONTHS: Dict[int, str] = {
    1: "មករា",
    2: "កុម្ភៈ",
    3: "មីនា",
    4: "មេសា",
    5: "ឧសភា",
    6: "មិថុនា",
    7: "កក្កដា",
    8: "សីហា",
    9: "កញ្ញា",
    10: "តុលា",
    11: "វិច្ឆិកា",
    12: "ធ្នូ",
}

_PROTECTED_PATTERN = re.compile(r"<\|[^|\n]+\|>|<[^|>\n]+\|[^>\n]+>")
_KHMER_INTER_SPACE_RE = re.compile(r"(?<=[\u1780-\u17ff])\s+(?=[\u1780-\u17ff])")
_DATE_YMD_PATTERN = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_DATE_DMY_PATTERN = re.compile(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?!\d)")
_TIME_PATTERN = re.compile(r"(ម៉ោង\s*)?(?<!\d)(\d{1,2}):(\d{2})(?!\d)")

_NUM_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_PERCENT_PATTERN = re.compile(rf"(?<![A-Za-z0-9])(-?{_NUM_CORE})%")
_RIEL_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9])(-?{_NUM_CORE})\s*៛|៛\s*(-?{_NUM_CORE})(?![A-Za-z0-9])"
)
_DOLLAR_PATTERN = re.compile(
    rf"\$\s*(-?{_NUM_CORE})(?![A-Za-z0-9])|(?<![A-Za-z0-9])(-?{_NUM_CORE})\s*\$"
)
_NUMBER_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9])-?\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])-?\d+(?:\.\d+)?(?![A-Za-z0-9])"
)


def khmer_digits_to_ascii(text: str) -> str:
    """Convert Khmer digits (០-៩) to ASCII digits (0-9)."""
    return text.translate(KHMER_TO_ASCII_DIGITS)


def number_to_khmer(n: int) -> str:
    """Convert an integer into spoken Khmer words."""
    if n < 0:
        return "ដក" + number_to_khmer(-n)
    if n == 0:
        return "សូន្យ"
    if n < 10:
        return _UNITS[n]
    if n < 20:
        rem = n % 10
        return "ដប់" + (_UNITS[rem] if rem else "")
    if n < 100:
        rem = n % 10
        return _TENS[n // 10] + (_UNITS[rem] if rem else "")

    for unit_val, unit_word in (
        (1_000_000, "លាន"),
        (100_000, "សែន"),
        (10_000, "ម៉ឺន"),
        (1_000, "ពាន់"),
        (100, "រយ"),
    ):
        if n >= unit_val:
            head = n // unit_val
            rem = n % unit_val
            head_words = number_to_khmer(head) if unit_val == 1_000_000 else _UNITS[head]
            return head_words + unit_word + (number_to_khmer(rem) if rem else "")

    return ""


def decimal_to_khmer(num_str: str) -> str:
    """Convert an integer or decimal string (with optional commas/sign) to Khmer words."""
    clean = num_str.replace(",", "").strip()
    prefix = ""
    if clean.startswith("-"):
        prefix = "ដក"
        clean = clean[1:]

    if "." in clean:
        int_part, frac_part = clean.split(".", 1)
        int_words = number_to_khmer(int(int_part)) if int_part else "សូន្យ"
        frac_words = "".join(_DIGITS[int(ch)] for ch in frac_part)
        return f"{prefix}{int_words}ចុច{frac_words}"

    return prefix + number_to_khmer(int(clean))


def _idx_to_alpha(n: int) -> str:
    s = ""
    while True:
        s = chr(ord("a") + n % 26) + s
        n = n // 26 - 1
        if n < 0:
            break
    return s


def _protect_special_tags(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace special tokens and pronunciation tags with alpha-only placeholders."""
    placeholders: Dict[str, str] = {}

    def _replace(match: re.Match) -> str:
        key = f"KMPROTECTED{_idx_to_alpha(len(placeholders))}KMPROTECTED"
        placeholders[key] = match.group(0)
        return key

    return _PROTECTED_PATTERN.sub(_replace, text), placeholders


def _restore_special_tags(text: str, placeholders: Dict[str, str]) -> str:
    for key, val in placeholders.items():
        text = text.replace(key, val)
    return text


def _format_khmer_date(day: int, month: int, year: int) -> str:
    return (
        f"ថ្ងៃទី{number_to_khmer(day)} "
        f"ខែ{KHMER_MONTHS[month]} "
        f"ឆ្នាំ{number_to_khmer(year)}"
    )


def collapse_khmer_word_spaces(text: str) -> str:
    """Collapse whitespace inserted between adjacent Khmer characters."""
    if not text:
        return ""
    return _KHMER_INTER_SPACE_RE.sub("", text)


def normalize_khmer_text(text: str) -> str:
    """Normalize Khmer text: clean invisible chars and expand numbers, dates, times, and symbols."""
    if not text:
        return text

    text, placeholders = _protect_special_tags(text)
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ")
    text = re.sub(r"\s+ៗ", "ៗ", text)
    text = khmer_digits_to_ascii(text)

    def _replace_ymd(match: re.Match) -> str:
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return _format_khmer_date(day, month, year)
        return match.group(0)

    def _replace_dmy(match: re.Match) -> str:
        day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return _format_khmer_date(day, month, year)
        return match.group(0)

    def _replace_time(match: re.Match) -> str:
        hour, minute = int(match.group(2)), int(match.group(3))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            hour_words = number_to_khmer(hour)
            if minute == 0:
                return f"ម៉ោង{hour_words}"
            if minute == 30:
                return f"ម៉ោង{hour_words}កន្លះ"
            return f"ម៉ោង{hour_words}{number_to_khmer(minute)}នាទី"
        return match.group(0)

    text = _DATE_YMD_PATTERN.sub(_replace_ymd, text)
    text = _DATE_DMY_PATTERN.sub(_replace_dmy, text)
    text = _TIME_PATTERN.sub(_replace_time, text)
    text = _PERCENT_PATTERN.sub(lambda m: f"{decimal_to_khmer(m.group(1))}ភាគរយ", text)
    text = _RIEL_PATTERN.sub(
        lambda m: f"{decimal_to_khmer(m.group(1) or m.group(2))}រៀល",
        text,
    )
    text = _DOLLAR_PATTERN.sub(
        lambda m: f"{decimal_to_khmer(m.group(1) or m.group(2))}ដុល្លារ",
        text,
    )
    text = _NUMBER_PATTERN.sub(lambda m: decimal_to_khmer(m.group(0)), text)

    text = _restore_special_tags(text, placeholders)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text
