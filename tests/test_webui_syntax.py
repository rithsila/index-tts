import ast
import os
from pathlib import Path


def _webui_source():
    webui_path = Path(__file__).resolve().parents[1] / "webui.py"
    return webui_path, webui_path.read_text(encoding="utf-8")


def test_webui_python_source_parses():
    webui_path, source = _webui_source()

    assert compile(source, str(webui_path), "exec") is not None


def test_duration_factor_is_only_forwarded_to_v25():
    webui_path, source = _webui_source()
    tree = ast.parse(source, filename=str(webui_path))
    gen_single = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "gen_single"
    )

    infer_kwargs = next(
        node.value for node in ast.walk(gen_single)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "infer_kwargs" for target in node.targets)
    )
    assert isinstance(infer_kwargs, ast.Call)
    assert "duration_factor" not in {
        keyword.arg for keyword in infer_kwargs.keywords if keyword.arg is not None
    }

    v25_branch = next(
        node for node in gen_single.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "IS_V25"
    )
    forwarded_keys = {
        target.slice.value
        for statement in v25_branch.body
        for target in getattr(statement, "targets", [])
        if isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id == "infer_kwargs"
        and isinstance(target.slice, ast.Constant)
    }
    assert {"lang", "duration_factor"} <= forwarded_keys


def test_duration_factor_control_is_hidden_for_v2():
    webui_path, source = _webui_source()
    tree = ast.parse(source, filename=str(webui_path))

    def assigned_component(statements, component_name):
        return any(
            isinstance(statement, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "duration_factor"
                for target in statement.targets
            )
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Attribute)
            and statement.value.func.attr == component_name
            for statement in statements
        )

    duration_control = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "IS_V25"
        and assigned_component(node.body, "Slider")
    )
    assert assigned_component(duration_control.orelse, "State")


def test_resolve_webui_cfg_path_picks_v3_without_importing_webui(tmp_path):
    webui_path, source = _webui_source()
    tree = ast.parse(source, filename=str(webui_path))
    fn_node = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_webui_cfg_path"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns = {"os": os}
    exec(compile(mod, str(webui_path), "exec"), ns)
    resolve = ns["resolve_webui_cfg_path"]

    model_dir = tmp_path / "checkpoints_25"
    model_dir.mkdir()
    default_cfg = model_dir / "config.yaml"
    v3_cfg = model_dir / "config_khmer_v3.yaml"
    default_cfg.write_text("gpt: {}\n", encoding="utf-8")
    v3_cfg.write_text("gpt: {khmer_char_tokens: true}\n", encoding="utf-8")

    assert resolve(str(model_dir)) == str(default_cfg)
    assert resolve(str(model_dir), gpt_checkpoint="checkpoints_25/gpt.pth") == str(default_cfg)
    assert resolve(str(model_dir), gpt_checkpoint="checkpoints_25/khmer_v3/gpt.pth") == str(v3_cfg)
    assert resolve(str(model_dir), cfg_path="custom.yaml", gpt_checkpoint="checkpoints_25/khmer_v3/gpt.pth") == "custom.yaml"


def test_build_tts_uses_resolve_webui_cfg_path():
    webui_path, source = _webui_source()
    tree = ast.parse(source, filename=str(webui_path))
    build_tts = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_tts"
    )
    called = {
        node.func.id
        for node in ast.walk(build_tts)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "resolve_webui_cfg_path" in called
    assert "IndexTTS2" in called
