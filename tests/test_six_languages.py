"""Offline non-GPU tests for all 6 IndexTTS-2.5 supported languages."""

import ast
import inspect
from pathlib import Path

from indextts.infer_v2_5 import IndexTTS2
from indextts.utils.tokenizer import LANGUAGE_DICT, lang_to_token
from tools.test_all_languages import (
    DEFAULT_TEST_CASES,
    SUPPORTED_LANGS,
    main as cli_main,
    parse_langs,
    run_dry_run,
)


def test_all_six_languages_have_test_cases_and_tokens():
    assert SUPPORTED_LANGS == ["zh", "en", "ja", "ar", "es", "km"]
    common_token = LANGUAGE_DICT["common"]
    for lang in SUPPORTED_LANGS:
        assert lang in DEFAULT_TEST_CASES
        assert DEFAULT_TEST_CASES[lang].strip()
        assert lang in LANGUAGE_DICT
        assert lang_to_token(lang) != common_token


def test_webui_lang_dropdown_supports_all_six_languages():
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

    assert choices == ["ZH", "EN", "JA", "AR", "ES", "KM"]


def test_dry_run_all_six_languages():
    results = run_dry_run(SUPPORTED_LANGS)
    assert len(results) == 6
    assert [r["lang"] for r in results] == SUPPORTED_LANGS
    assert all(r["status"] == "ok" for r in results)
    assert all(str(r["normalized_text"]).strip() for r in results)
    km_result = next(r for r in results if r["lang"] == "km")
    assert "ប្រាំបីម៉ោងសាមសិបនាទី" in str(km_result["normalized_text"])


def test_cli_dry_run_subset_and_parse_langs():
    assert parse_langs("en, km") == ["en", "km"]
    assert cli_main(["--dry-run", "--langs", "en,km"]) == 0


def test_indextts2_init_accepts_gpt_checkpoint_override():
    sig = inspect.signature(IndexTTS2.__init__)
    assert "gpt_checkpoint" in sig.parameters
    assert sig.parameters["gpt_checkpoint"].default is None
