"""Fixed Khmer token table for the opt-in Khmer char tokenizer (v3).

Each Khmer char gets one id, and each subscript form (COENG + consonant)
gets one id. New ids start right after the base tiktoken vocab.

The order of ``KM_TOKENS`` is a model contract: a trained v3 checkpoint
depends on it. Never reorder, insert, or remove entries. To change the
table, add a new version instead.

Stdlib only, so unit tests stay fast.
"""

from typing import Dict, List, Tuple

KM_TOKENS_VERSION = 1

# First new id. Equals the base vocab size (multilingual tiktoken + specials).
KM_BASE_ID = 60509

COENG = "\u17d2"

# U+17B4 / U+17B5 are invisible inherent vowels that Unicode says not to use.
# They fall back to the old byte tokens.
_EXCLUDED = {0x17B4, 0x17B5}

# Consonants U+1780 (ក) .. U+17A2 (អ): 35 chars.
KM_CONSONANTS: Tuple[str, ...] = tuple(chr(cp) for cp in range(0x1780, 0x17A3))

# Single chars U+1780 .. U+17DD. Khmer digits (U+17E0..) are skipped because
# km_tn converts them to ASCII 0-9 before tokenization.
_KM_CHARS: Tuple[str, ...] = tuple(
    chr(cp) for cp in range(0x1780, 0x17DE) if cp not in _EXCLUDED
)

# Subscript pairs: COENG + consonant.
_KM_SUBSCRIPTS: Tuple[str, ...] = tuple(COENG + c for c in KM_CONSONANTS)

KM_TOKENS: Tuple[str, ...] = _KM_CHARS + _KM_SUBSCRIPTS
NUM_KM_TOKENS = len(KM_TOKENS)

KM_TOKEN_TO_ID: Dict[str, int] = {tok: KM_BASE_ID + i for i, tok in enumerate(KM_TOKENS)}
ID_TO_KM_TOKEN: Dict[int, str] = {i: tok for tok, i in KM_TOKEN_TO_ID.items()}

_CONSONANT_SET = frozenset(KM_CONSONANTS)


def is_khmer_char(ch: str) -> bool:
    """True for any char in the Khmer block U+1780..U+17FF."""
    return "\u1780" <= ch <= "\u17ff"


def split_khmer_units(text: str) -> List[str]:
    """Split a Khmer-only run into table units.

    COENG + consonant becomes one unit. Every other char is its own unit.
    Units not in the table (e.g. U+17B4, Khmer digits) are still returned,
    so the caller can fall back to the old byte tokens for them.
    """
    units: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == COENG and i + 1 < n and text[i + 1] in _CONSONANT_SET:
            units.append(text[i : i + 2])
            i += 2
        else:
            units.append(ch)
            i += 1
    return units


def km_ids_for_units(units: List[str]) -> List[int]:
    """Map units to ids. Raises KeyError for units not in the table."""
    return [KM_TOKEN_TO_ID[u] for u in units]
