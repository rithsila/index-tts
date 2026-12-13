import hashlib

from indextts.utils import km_tokens as kt


def test_table_size_and_ids():
    assert kt.KM_BASE_ID == 60509
    assert kt.NUM_KM_TOKENS == 92 + 35 == 127
    ids = list(kt.KM_TOKEN_TO_ID.values())
    assert len(set(ids)) == len(ids)
    assert min(ids) == 60509
    assert max(ids) == 60509 + 127 - 1
    assert len(set(kt.KM_TOKENS)) == len(kt.KM_TOKENS)


def test_table_order_is_frozen():
    # If this fails, the table changed and old v3 checkpoints would break.
    digest = hashlib.sha256("\n".join(kt.KM_TOKENS).encode("utf-8")).hexdigest()
    assert kt.KM_TOKENS[0] == "\u1780"
    assert kt.KM_TOKENS[91] == "\u17dd"
    assert kt.KM_TOKENS[92] == "\u17d2\u1780"
    assert kt.KM_TOKENS[-1] == "\u17d2\u17a2"
    assert digest == EXPECTED_DIGEST


def test_excluded_and_digits_not_in_table():
    for ch in ("\u17b4", "\u17b5", "\u17e0", "\u17e9"):
        assert ch not in kt.KM_TOKEN_TO_ID


def test_cluster_is_two_units():
    assert kt.split_khmer_units("ស្ត") == ["ស", "្ត"]
    assert len(kt.km_ids_for_units(kt.split_khmer_units("ស្ត"))) == 2


def test_suostei():
    units = kt.split_khmer_units("សួស្តី")
    assert units == ["ស", "ួ", "ស", "្ត", "ី"]
    assert "".join(units) == "សួស្តី"


def test_lonely_coeng_is_single_unit():
    assert kt.split_khmer_units("ក្") == ["ក", "្"]
    assert kt.split_khmer_units("្ឥ") == ["្", "ឥ"]


def test_round_trip_sentences():
    sentences = [
        "សួស្តី",
        "ខ្ញុំស្រលាញ់ប្រទេសកម្ពុជា",
        "អ្នកសុខសប្បាយជាទេ",
        "ត្រីនិងបន្លែ",
        "ព្រះរាជាណាចក្រកម្ពុជា",
        "សាស្ត្រាចារ្យ",
        "ស្ត្រី",
        "អំបិល",
        "រៀនភាសាខ្មែរ",
        "ឥឡូវនេះ",
    ]
    for s in sentences:
        ids = kt.km_ids_for_units(kt.split_khmer_units(s))
        assert "".join(kt.ID_TO_KM_TOKEN[i] for i in ids) == s


def test_is_khmer_char():
    assert kt.is_khmer_char("ក")
    assert kt.is_khmer_char("្")
    assert not kt.is_khmer_char("a")
    assert not kt.is_khmer_char("中")
    assert not kt.is_khmer_char(" ")


EXPECTED_DIGEST = "bceb9c9d7f3ad11a2a8de59da90731d2855c22ecb47c17cb48966ed1e2db165f"
