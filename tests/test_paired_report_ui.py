"""Real Tk pair controls with synthetic files and a fake provider only."""

from importlib import import_module, util
import socket
from threading import Event
import time
import tkinter as tk

import httpx
from PIL import Image
import pytest

from meijian_v2 import vision_provider as provider
from test_paired_report_session import paired_candidate, paired_wire_candidate, inject_backend_candidate
from test_face_pilot import cartoon
from test_vision_provider import config, envelope


def api():
    assert util.find_spec("meijian_v2.paired_report_ui") is not None, "paired report UI missing"
    return import_module("meijian_v2.paired_report_ui")


@pytest.fixture(scope="module")
def tk_runtime():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("real IO forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)


@pytest.fixture
def window(tk_runtime):
    app = api().PairedReportWindow(tk.Toplevel(tk_runtime))
    yield app
    app.close()


def prepare(window, monkeypatch, tmp_path, *, handler=None, expect_ready=True):
    module = api()
    paths = (tmp_path / "PRIVATE-FRONT.png", tmp_path / "PRIVATE-PROFILE.png")
    for path, size in zip(paths, [(320, 256), (400, 300)]):
        path.write_bytes(cartoon(size=size))
    picks = iter(map(str, paths))
    monkeypatch.setattr(module.filedialog, "askopenfilename", lambda **kw: next(picks))
    calls, reads = [], []
    monkeypatch.setattr(module, "load_local_config", lambda: reads.append(1) or
        config(provider, model_id="DeepSeek-V4.1-Flash"))
    def wire(request):
        calls.append(request)
        return handler(request) if handler else envelope(paired_wire_candidate())
    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(wire))
    window.select_photo(0)
    window.select_photo(1)
    assert reads == calls == []
    window.source.set("self")
    for var in window.consents.values():
        var.set(True)
    window.views[0].set("front")
    window.views[1].set("left_profile")
    window.mirrors[1].set("not_mirrored")
    window.prepare()
    if expect_ready:
        assert window._session is not None, window.status.cget("text")
    return paths, calls, reads


def send(window):
    window.challenge_entry.insert(0, window._session.challenge)
    window.send()


def finish(window):
    deadline = time.monotonic() + 5
    while window._running and time.monotonic() < deadline:
        window.root.update()
        time.sleep(0.005)
    assert not window._running


def test_initial_window_has_two_unknown_declarations_and_no_io(window):
    assert "双图" in window.root.title() and window._session is None
    assert [v.get() for v in window.views] == ["unknown", "unknown"]
    assert [v.get() for v in window.mirrors] == ["unknown", "unknown"]
    assert len(window.photo_labels) == 2 and not window._photo_images
    assert window.summary.get("1.0", "end-1c") == ""
    assert str(window.send_button.cget("state")) == "disabled"


def test_graph_rule_diagnostic_is_visible_without_model_values_or_retry(window, monkeypatch, tmp_path):
    data = paired_candidate()
    data["observations"][-1]["evidence"][0]["view"] = "front"
    _, calls, _ = prepare(window, monkeypatch, tmp_path, handler=lambda req: envelope(paired_wire_candidate(data)))
    send(window)
    finish(window)
    text = window.details.get("1.0", "end-1c")
    assert "candidate_graph" in text and "evidence_view" in text
    assert "证据视角与对应照片的观察视角不一致" in text
    assert "PRIVATE" not in text and "不会自动重试" in text and len(calls) == 1
    window.send()
    assert len(calls) == 1


def test_retake_failure_reason_is_visible_in_summary_with_specific_detail(window, monkeypatch, tmp_path):
    from test_retake_failure_diagnostics import invalid_retake
    inject_backend_candidate(monkeypatch, invalid_retake())
    _, calls, _ = prepare(window, monkeypatch, tmp_path, handler=lambda req: envelope(paired_wire_candidate(invalid_retake())))
    send(window)
    finish(window)
    summary = window.summary.get("1.0", "end-1c")
    assert "后端补拍方案无法与能力缺口及固定规则一致" in summary
    detail = window.details.get("1.0", "end-1c")
    for token in ("部位：B07", "子区域：nasal_bridge", "建议视角：right_oblique", "transition"):
        assert token in detail
    assert "PRIVATE" not in summary + detail and len(calls) == 1


def test_permitted_view_shows_precise_tuple_and_clears_with_input_change(window, monkeypatch, tmp_path):
    from test_permitted_view_diagnostics import invalid_view_candidate
    _, calls, _ = prepare(window, monkeypatch, tmp_path,
        handler=lambda req: envelope(paired_wire_candidate(invalid_view_candidate("profile"))))
    send(window)
    finish(window)
    text = window.details.get("1.0", "end-1c")
    for value in ("permitted_view", "照片：P02", "B08", "nasal_tip", "contour",
                  "模型观察视角：left_profile", "允许视角：front"):
        assert value in text
    assert "PRIVATE" not in text and len(calls) == 1
    window.views[1].set("unknown")
    assert window.summary.get("1.0", "end-1c") == "" and window._session is None


def test_region_evidence_shows_both_sets_and_differences_then_clears(window, monkeypatch, tmp_path):
    from test_region_evidence_diagnostics import mismatched_candidate
    from test_paired_report_session import inject_backend_candidate
    inject_backend_candidate(monkeypatch, mismatched_candidate("missing"))
    _, calls, _ = prepare(window, monkeypatch, tmp_path,
        handler=lambda req: envelope(paired_wire_candidate(mismatched_candidate("missing"))))
    send(window)
    finish(window)
    text = window.details.get("1.0", "end-1c")
    for value in ("region_evidence", "部位：B07", "部位汇总图号：P01", "观察证据并集：P01, P02",
                  "汇总少填图号：P02", "汇总多填图号：无"):
        assert value in text
    assert "PRIVATE" not in text and len(calls) == 1
    window.mirrors[0].set("mirrored")
    assert window.summary.get("1.0", "end-1c") == "" and window._session is None


def test_two_previews_disclosure_and_same_core03_report(window, monkeypatch, tmp_path):
    _, calls, reads = prepare(window, monkeypatch, tmp_path)
    disclosure = window.disclosure.get("1.0", "end-1c")
    for value in ("P01", "P02", "front", "left_profile", "not_mirrored", "2张", "1笔", "零重试",
        "https://relay.invalid:8443/custom/chat/completions", "meijian.report.paired.prompt.v8", "留存"):
        assert value in disclosure
    assert reads == [1] and calls == [] and len(window._photo_images) == 2
    send(window)
    window.send()
    finish(window)
    assert len(calls) == 1
    summary = window.summary.get("1.0", "end-1c")
    for value in ("4个部位有候选观察", "P01", "P02", "技术质量"):
        assert value in summary
    assert "实际模型版本：未知" in window.details.get("1.0", "end-1c")
    assert "P02" in window.outputs["B07"].get("1.0", "end-1c")
    assert "相对下唇" in window.outputs["C08"].get("1.0", "end-1c")
    assert "补拍" in window.outputs["B04"].get("1.0", "end-1c")
    assert "PRIVATE" not in summary and "未独立验证" in window.notice.cget("text")


@pytest.mark.parametrize("change", ["photo1", "photo2", "view1", "view2", "mirror1", "mirror2", "declaration", "clear"])
def test_any_change_clears_entire_confirmation_report_and_feedback(window, monkeypatch, tmp_path, change):
    paths, calls, _ = prepare(window, monkeypatch, tmp_path)
    send(window)
    finish(window)
    session = window._session
    window.labels["B04"].set("正确")
    if change.startswith("photo"):
        monkeypatch.setattr(api().filedialog, "askopenfilename", lambda **kw: str(paths[1]))
        window.select_photo(int(change[-1]) - 1)
    elif change.startswith("view"):
        window.views[int(change[-1]) - 1].set("unknown")
    elif change.startswith("mirror"):
        window.mirrors[int(change[-1]) - 1].set("mirrored")
    elif change == "declaration":
        window.consents["transfer_consent"].set(False)
    else:
        window.clear()
    assert session._closed and not session._thumbnails
    assert window._session is None and window._report_view is None and not window._photo_images
    assert window.summary.get("1.0", "end-1c") == "" and window.disclosure.get("1.0", "end-1c") == ""
    assert all(v.get() == "未标记" for v in window.labels.values())
    window.send()
    assert len(calls) == 1


def test_retake_rebuilds_the_whole_pair_without_reusing_confirmation(window, monkeypatch, tmp_path):
    paths, calls, reads = prepare(window, monkeypatch, tmp_path)
    old = window._session
    send(window)
    finish(window)
    replacement = tmp_path / "PRIVATE-RETAKE.png"
    replacement.write_bytes(cartoon(size=(500, 300)))
    monkeypatch.setattr(api().filedialog, "askopenfilename", lambda **kw: str(replacement))
    window.select_photo(1)
    window.prepare()
    current = window._session
    assert current is not old and current.confirmation.photo_set_id != old.confirmation.photo_set_id
    assert current.challenge != old.challenge and reads == [1, 1] and len(calls) == 1
    assert [m.output_size for m in current.metadata] == [(320, 256), (500, 300)]
    window.challenge_entry.insert(0, old.challenge)
    window.send()
    finish(window)
    assert len(calls) == 1 and "REMOTE_NOT_AUTHORIZED" in window.details.get("1.0", "end-1c")


@pytest.mark.parametrize("kind", ["service", "contract", "needs_input"])
def test_failures_and_insufficient_evidence_do_not_become_normal(window, monkeypatch, tmp_path, kind):
    data = paired_candidate()
    if kind == "contract":
        del data["photos"][1]["face_count"]
    elif kind == "needs_input":
        data["observations"] = []
        for photo in data['photos']:
            for check in photo['region_checks'].values():
                check.update(visibility='unknown', visible_subregions=[], supported_features=[], reason_codes=['low_detail'])
        for code, result in data["regions"].items():
            result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[],
                evidence_photo_ids=[], limitations=["low_detail"], retake_requirements=[dict(region_code=code,
                    subregion=None, required_view=None, action_code="increase_detail")])
    handler = (lambda req: httpx.Response(503, text="PRIVATE")) if kind == "service" else lambda req: envelope(paired_wire_candidate(data))
    _, calls, _ = prepare(window, monkeypatch, tmp_path, handler=handler)
    send(window)
    finish(window)
    text = window.summary.get("1.0", "end-1c")
    assert len(calls) == 1 and "PRIVATE" not in text
    assert all(str(c.cget("state")) == "disabled" for c in window.label_controls.values())
    if kind == "needs_input":
        assert "4个部位无法确定" in text
    else:
        assert "补拍：" not in text and "可见候选：" not in text
    if kind == "contract":
        detail = window.details.get("1.0", "end-1c")
        assert "missing_field" in detail and "PairedPhotoCandidate.face_count" in detail


@pytest.mark.parametrize("action", ["change", "close", "destroy"])
def test_inflight_invalidation_cannot_publish_late_result(window, monkeypatch, tmp_path, tk_runtime, action):
    entered, release, returned = Event(), Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        returned.set()
        return envelope(paired_wire_candidate())
    _, calls, _ = prepare(window, monkeypatch, tmp_path, handler=handler)
    session = window._session
    send(window)
    assert entered.wait(5)
    old_queue, poll = window._queue, window._poll_id
    started = time.monotonic()
    if action == "change":
        window.mirrors[1].set("mirrored")
    elif action == "destroy":
        window.root.destroy()
    else:
        window.close()
    assert time.monotonic() - started < 1 and session._closed and not session._thumbnails
    assert window._session is None and window._report_view is None and not window._photo_images
    assert poll not in tk_runtime.tk.call("after", "info")
    release.set()
    assert returned.wait(5)
    tk_runtime.update()
    assert len(calls) == 1 and old_queue.empty()


@pytest.mark.parametrize("size", ["1260x900", "1000x740"])
def test_two_previews_fit_available_space_and_report_remains_readable(window, monkeypatch, tmp_path, size):
    prepare(window, monkeypatch, tmp_path)
    window.root.geometry(size)
    window.root.update()
    assert all(label.winfo_width() >= 400 for label in window.photo_labels)
    for dimensions in ((900, 900), (300, 900), (900, 300)):
        for pid in ("P01", "P02"):
            window._session._thumbnails[pid].close()
            window._session._thumbnails[pid] = Image.new("RGB", dimensions)
        window._resize_photo()
        for pid, label in zip(("P01", "P02"), window.photo_labels):
            image = window._photo_images[pid]
            assert image.width() <= label.winfo_width() and image.height() <= label.winfo_height()
            assert abs(image.width() / image.height() - dimensions[0] / dimensions[1]) < 0.03
    assert window.summary.winfo_width() >= 400 and window.summary.winfo_height() >= 100


def test_missing_consent_or_second_picture_never_reads_configuration(window, monkeypatch):
    monkeypatch.setattr(api(), "load_local_config", lambda: pytest.fail("incomplete consent read config"))
    monkeypatch.setattr(api().filedialog, "askopenfilename", lambda **kw: "")
    window.select_photo(0)
    window.prepare()
    assert window._session is None


def test_oversize_prepare_explains_smaller_mode_without_issuing_confirmation(window, monkeypatch, tmp_path):
    monkeypatch.setattr(provider, "MAX_REQUEST_BYTES", 100)
    _, calls, _ = prepare(window, monkeypatch, tmp_path, expect_ready=False)
    assert window._session is None and str(window.send_button.cget("state")) == "disabled"
    assert calls == [] and "REQUEST_TOO_LARGE" in window.status.cget("text")
    assert "2048" in window.status.cget("text") and "尚未外传" in window.status.cget("text")
    assert window.challenge_entry.get() == "" and window.disclosure.get("1.0", "end-1c") == ""


def test_explicit_smaller_mode_invalidates_entire_binding_and_is_disclosed(window, monkeypatch, tmp_path):
    _, calls, _ = prepare(window, monkeypatch, tmp_path)
    old = window._session
    assert hasattr(window, "reduce_images"), "explicit smaller-image choice missing"
    assert not window.reduce_images.get()
    window.reduce_images.set(True)
    assert old._closed and window._session is None and not window._photo_images
    window.prepare()
    current = window._session
    assert current is not None and current.challenge != old.challenge and calls == []
    assert current._photos.preprocess_version == "meijian.media.v1.max_edge_2048"
    disclosure = window.disclosure.get("1.0", "end-1c")
    assert "2048" in disclosure and "可能减少细节" in disclosure and "MiB" in disclosure
    assert "meijian.media.v1.max_edge_2048" in disclosure
