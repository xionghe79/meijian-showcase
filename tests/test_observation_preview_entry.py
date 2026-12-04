"""Post-result CLI display integration; all sending remains a synthetic Mock."""

import builtins
from importlib import import_module, util
import runpy
import sys
import warnings

import httpx
import pytest

from meijian_v2 import face_observation_remote as remote
from test_face_observation_remote import draft, photo, terminal


def api():
    assert util.find_spec("meijian_v2.observation_preview_ui") is not None, "read-only preview window missing"
    return import_module("meijian_v2.observation_preview_ui")


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("choice", ["SHOW PREVIEW", "SHOW DRAFT", "", "lost_tty", "eof"])
def test_preview_choice_only_displays_the_existing_result(monkeypatch, photo, draft, choice, failure):
    module = api()
    shown, prompts = [], []
    def show(result, *, hidden_text):
        shown.append((result, hidden_text))
        return True
    monkeypatch.setattr(module, "show_observation_preview", show)
    original = remote.main
    def main(argv):
        read = remote.input
        def choose(prompt):
            if "SHOW PREVIEW" in prompt:
                prompts.append(prompt)
                if choice == "eof":
                    raise EOFError
                if choice == "lost_tty":
                    monkeypatch.setattr(remote.sys.stdout, "isatty", lambda: False)
                    return "SHOW PREVIEW"
                return choice
            return read(prompt)
        monkeypatch.setattr(remote, "input", choose, raising=False)
        return original(argv)
    monkeypatch.setattr(remote, "main", main)
    handler = (lambda *args: httpx.Response(503)) if failure else None
    code, calls, options, sessions, output, reads = terminal(remote, monkeypatch, photo, draft, handler=handler)
    assert len(calls) == len(options) == len(reads) == 1
    assert code == (2 if failure else 0)
    assert prompts, "post-result preview choice missing"
    assert len(shown) == (1 if choice == "SHOW PREVIEW" else 0)
    if shown:
        assert shown[0][0] is sessions[0]._last_result
        assert str(photo) in shown[0][1] and photo.name in shown[0][1]
        assert not sessions[0]._photos.is_open
    if failure:
        assert "可见局部轮廓" not in "\n".join(output)


def test_unavailable_preview_is_a_fixed_display_error_without_retry(monkeypatch, photo, draft):
    module = api()
    monkeypatch.setattr(module, "show_observation_preview", lambda *args, **kwargs: False)
    original = remote.main
    def main(argv):
        read = remote.input
        monkeypatch.setattr(remote, "input", lambda prompt: "SHOW PREVIEW" if "SHOW PREVIEW" in prompt else read(prompt))
        return original(argv)
    monkeypatch.setattr(remote, "main", main)
    code, calls, options, sessions, output, reads = terminal(remote, monkeypatch, photo, draft)
    assert code == 0 and len(calls) == len(options) == len(reads) == 1
    assert "OBSERVATION_PREVIEW_DISPLAY_FAILED" in "\n".join(output)


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("fault", ["import", "start", "interrupt"])
def test_preview_exceptions_preserve_completed_analysis_status(monkeypatch, photo, draft, fault, failure):
    module = api()
    original_import = builtins.__import__
    def broken_import(name, *args, **kwargs):
        if name.endswith("observation_preview_ui"):
            raise ModuleNotFoundError("SYNTHETIC-PRIVATE-dependency")
        return original_import(name, *args, **kwargs)
    def broken_start(*args, **kwargs):
        if fault == "interrupt":
            raise KeyboardInterrupt
        raise RuntimeError("SYNTHETIC-PRIVATE-window")
    if fault == "import":
        monkeypatch.setattr(builtins, "__import__", broken_import)
    else:
        monkeypatch.setattr(module, "show_observation_preview", broken_start)
    original_main = remote.main
    def main(argv):
        read = remote.input
        monkeypatch.setattr(remote, "input", lambda prompt: "SHOW PREVIEW" if "SHOW PREVIEW" in prompt else read(prompt))
        return original_main(argv)
    monkeypatch.setattr(remote, "main", main)
    handler = (lambda *args: httpx.Response(503)) if failure else None
    code, calls, options, sessions, output, reads = terminal(remote, monkeypatch, photo, draft, handler=handler)
    text = "\n".join(output)
    assert code == (2 if failure else 0)
    assert "OBSERVATION_PREVIEW_DISPLAY_FAILED" in text
    assert "OBSERVATION_REAL_FAILED" not in text and "SYNTHETIC-PRIVATE" not in text
    result = sessions[0]._last_result
    assert result.error_code == ("PROVIDER_ERROR" if failure else None)
    assert (result.draft is None) is failure and result.remote_api_called is True
    assert len(calls) == len(options) == len(reads) == 1
    assert not sessions[0]._photos.is_open


def test_module_command_dispatches_to_canonical_result_types(monkeypatch, draft):
    """-m must use the same result class as the exact-type preview boundary."""
    from meijian_v2.observation_preview import project_observation_preview
    calls = []
    def canonical_main():
        calls.append(project_observation_preview(remote.RemoteObservationResult(
            remote._parse_draft(draft, "P01"))))
        return 0
    monkeypatch.setattr(remote, "main", canonical_main)
    monkeypatch.setattr(sys, "argv", ["meijian_v2.face_observation_remote"])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*found in sys.modules.*")
        with pytest.raises(SystemExit) as caught:
            runpy.run_module("meijian_v2.face_observation_remote", run_name="__main__")
    assert caught.value.code == 0
    assert len(calls) == 1 and calls[0].status == "draft_available"
