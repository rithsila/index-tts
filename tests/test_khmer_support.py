"""Non-GPU unit tests for Khmer (km) support in IndexTTS-2.5."""

import ast
from pathlib import Path

from indextts.infer_v2_5 import IndexTTS2
from indextts.utils.front import TextNormalizer
from indextts.utils.km_tn import (
    collapse_khmer_word_spaces,
    decimal_to_khmer,
    khmer_digits_to_ascii,
    normalize_khmer_text,
    number_to_khmer,
)
from indextts.utils.tokenizer import LANGUAGE_DICT, lang_to_token


def test_khmer_language_token_registered():
    assert "km" in LANGUAGE_DICT
    assert lang_to_token("km") == LANGUAGE_DICT["km"]
    assert lang_to_token("KM") == LANGUAGE_DICT["km"]
    assert lang_to_token("km") != LANGUAGE_DICT["common"]


def test_front_cleans_khmer_punctuation_and_keeps_repetition_sign():
    tn = TextNormalizer()
    sample = "សួស្តី។ ជម្រាបសួរ៕ ឧទាហរណ៍៖ ផ្លែឈើ ។ល។ ៚ «ឆាប់ៗ»"
    cleaned = tn.clean_pattern.sub(lambda m: tn.char_rep_map[m.group()], sample)
    assert cleaned == "សួស្តី. ជម្រាបសួរ. ឧទាហរណ៍, ផ្លែឈើ … . 'ឆាប់ៗ'"
    assert "ៗ" in cleaned


def test_khmer_digits_and_integers():
    assert khmer_digits_to_ascii("០១២៣៤៥៦៧៨៩") == "0123456789"
    assert number_to_khmer(0) == "សូន្យ"
    assert number_to_khmer(5) == "ប្រាំ"
    assert number_to_khmer(15) == "ដប់ប្រាំ"
    assert number_to_khmer(25) == "ម្ភៃប្រាំ"
    assert number_to_khmer(100) == "មួយរយ"
    assert number_to_khmer(205) == "ពីររយប្រាំ"
    assert number_to_khmer(2026) == "ពីរពាន់ម្ភៃប្រាំមួយ"
    assert number_to_khmer(10_000) == "មួយម៉ឺន"
    assert number_to_khmer(100_000) == "មួយសែន"
    assert number_to_khmer(1_000_000) == "មួយលាន"
    assert number_to_khmer(1_000_000_000) == "មួយពាន់លាន"
    assert number_to_khmer(-5) == "ដកប្រាំ"


def test_khmer_decimals_percentages_and_currencies():
    assert decimal_to_khmer("3.14") == "បីចុចមួយបួន"
    assert normalize_khmer_text("២០២៦") == "ពីរពាន់ម្ភៃប្រាំមួយ"
    assert normalize_khmer_text("៣.១៤") == "បីចុចមួយបួន"
    assert normalize_khmer_text("25%") == "ម្ភៃប្រាំភាគរយ"
    assert normalize_khmer_text("២៥%") == "ម្ភៃប្រាំភាគរយ"
    assert normalize_khmer_text("3.5%") == "បីចុចប្រាំភាគរយ"
    assert normalize_khmer_text("5000៛") == "ប្រាំពាន់រៀល"
    assert normalize_khmer_text("៥,០០០៛") == "ប្រាំពាន់រៀល"
    assert normalize_khmer_text("$10") == "ដប់ដុល្លារ"
    assert normalize_khmer_text("10$") == "ដប់ដុល្លារ"


def test_khmer_dates_times_whitespace_and_tag_preservation():
    assert normalize_khmer_text("01/12/2026") == "ថ្ងៃទីមួយ ខែធ្នូ ឆ្នាំពីរពាន់ម្ភៃប្រាំមួយ"
    assert normalize_khmer_text("២០២៦-១២-០១") == "ថ្ងៃទីមួយ ខែធ្នូ ឆ្នាំពីរពាន់ម្ភៃប្រាំមួយ"
    assert normalize_khmer_text("08:30") == "ម៉ោងប្រាំបីកន្លះ"
    assert normalize_khmer_text("នៅម៉ោង 08:30") == "នៅម៉ោងប្រាំបីកន្លះ"
    assert normalize_khmer_text("10:23") == "ម៉ោងដប់ម្ភៃបីនាទី"
    assert normalize_khmer_text("14:00") == "ម៉ោងដប់បួន"
    assert normalize_khmer_text("សួស្តី\u200bឆាប់ ៗ") == "សួស្តីឆាប់ៗ"
    assert (
        normalize_khmer_text("<|km|> សួស្តី 2026 <test|abc2>")
        == "<|km|> សួស្តី ពីរពាន់ម្ភៃប្រាំមួយ <test|abc2>"
    )


def test_split_text_by_punctuation_supports_khmer():
    text = "សួស្តី។ តើអ្នកសុខសប្បាយទេ៕ មានអ្វីថ្មី៖ សាកល្បង។"
    segments = IndexTTS2.split_text_by_punctuation(text, max_chars=25)
    assert len(segments) >= 2
    assert "".join(segments) == text
    assert segments[0].endswith("។")


def test_webui_lang_dropdown_includes_km():
    webui_path = Path(__file__).resolve().parents[1] / "webui.py"
    tree = ast.parse(webui_path.read_text(encoding="utf-8"), filename=str(webui_path))

    choices = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "lang_dropdown" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "Dropdown"
        ):
            for kw in node.value.keywords:
                if kw.arg == "choices" and isinstance(kw.value, ast.List):
                    choices = [
                        elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant)
                    ]
                    break

    assert choices is not None
    assert "KM" in choices


def test_khmer_time_survives_normalize_before_clean_pattern():
    tn = TextNormalizer()
    normalized = normalize_khmer_text("ម៉ោង 08:30។ 14:00៕")
    cleaned = tn.clean_pattern.sub(lambda m: tn.char_rep_map[m.group()], normalized)
    assert cleaned == "ម៉ោងប្រាំបីកន្លះ. ម៉ោងដប់បួន."


def test_khmer_nbsp_and_collapse_word_spaces():
    assert normalize_khmer_text("សួស្តី\u00a0២០២៦") == "សួស្តី ពីរពាន់ម្ភៃប្រាំមួយ"
    assert collapse_khmer_word_spaces("សួ ស្តី កម្ពុ ជា") == "សួស្តីកម្ពុជា"
