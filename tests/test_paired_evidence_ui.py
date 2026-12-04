"""Observation-to-photo interaction on real Tk with synthetic Mock results."""

import pytest

from test_paired_report_ui import tk_runtime, window, offline, prepare, send, finish
from test_paired_report_session import paired_candidate, paired_wire_candidate
from test_vision_provider import envelope


def ready(window, monkeypatch, tmp_path, candidate=None):
    _, calls, _ = prepare(window, monkeypatch, tmp_path,
        handler=None if candidate is None else lambda request: envelope(paired_wire_candidate(candidate)))
    send(window)
    finish(window)
    assert hasattr(window, "observation_lists"), "interactive report missing"
    return calls


def select(window, code, oid):
    tree = window.observation_lists[code]
    window._notebook.select(tree.master)
    window.root.update()
    tree.selection_set(oid)
    tree.event_generate("<<TreeviewSelect>>")
    window.root.update()


def test_short_summary_and_separate_technical_detail(window, monkeypatch, tmp_path):
    calls = ready(window, monkeypatch, tmp_path)
    text = window.summary.get("1.0", "end-1c")
    assert "仅部分可评估" in text and "4个部位有候选观察" in text
    assert "提示词版本" not in text and "candidate_only" not in text
    assert "P02：通过已实现的技术检查" in text
    assert "部分可见" in window.outputs["B08"].get("1.0", "end-1c")
    detail = window.details.get("1.0", "end-1c")
    assert "提示词版本" in detail and "meijian.report.paired.prompt.v8" in detail
    assert "2048" in window.disclosure.get("1.0", "end-1c") and len(calls) == 1


def test_selection_uses_observation_evidence_and_single_viewer(window, monkeypatch, tmp_path):
    calls = ready(window, monkeypatch, tmp_path)
    select(window, "C08", "O_C08")
    assert "当前观察依据" in window.evidence_captions[0].cget("text")
    assert "未被当前观察引用" in window.evidence_captions[1].cget("text")
    assert set(window.evidence_buttons["C08"]) == {"P01"}
    window.evidence_buttons["C08"]["P01"].invoke()
    old = window._viewer
    assert old is not None and "P01" in old.description.cget("text")
    select(window, "C08", "SIDE_C08")
    assert set(window.evidence_buttons["C08"]) == {"P02"}
    assert window._viewer is old and "P02" in old.description.cget("text")
    assert "下唇" in window.outputs["C08"].get("1.0", "end-1c")
    window.labels["C08"].set("正确")
    window.reveal()
    assert window._viewer is None and not window.observation_lists["C08"].selection()
    assert window.labels["C08"].get() == "正确" and len(calls) == 1


def test_one_observation_can_show_two_photos(window, monkeypatch, tmp_path):
    data = paired_candidate()
    part = data["photos"][1]["region_checks"]["B04"]
    part.update(visibility="partial", visible_subregions=["alar_base"],
        supported_features=[dict(subregion="alar_base", features=["shadow"])])
    obs = next(o for o in data["observations"] if o["region_code"] == "B04")
    obs["evidence"].append(dict(photo_id="P02", view="left_profile", subregion="alar_base"))
    data["regions"]["B04"]["evidence_photo_ids"] = ["P02", "P01"]
    calls = ready(window, monkeypatch, tmp_path, data)
    select(window, "B04", "O_B04")
    assert list(window.evidence_buttons["B04"]) == ["P01", "P02"]
    window.evidence_buttons["B04"]["P02"].invoke()
    assert "P02" in window._viewer.description.cget("text") and len(calls) == 1


def test_empty_candidate_has_only_region_evidence_controls(window, monkeypatch, tmp_path):
    data = paired_candidate()
    data["observations"] = [o for o in data["observations"] if o["region_code"] != "B07"]
    data["regions"]["B07"].update(conclusion="no_candidate_returned", observation_ids=[])
    ready(window, monkeypatch, tmp_path, data)
    assert not window.observation_lists["B07"].get_children()
    assert set(window.evidence_buttons["B07"]) == {"P01", "P02"}
    window.evidence_buttons["B07"]["P02"].invoke()
    assert "部位评估依据" in window._viewer.description.cget("text")
    assert "不代表正常" in window.summary.get("1.0", "end-1c")


@pytest.mark.parametrize("action", ["change", "clear", "close", "destroy"])
def test_invalidation_releases_viewer_and_old_callbacks(window, monkeypatch, tmp_path, action):
    calls = ready(window, monkeypatch, tmp_path)
    select(window, "C08", "SIDE_C08")
    window.evidence_buttons["C08"]["P02"].invoke()
    viewer, session, result = window._viewer, window._session, window._result
    if action == "change":
        window.views[0].set("unknown")
    elif action == "destroy":
        window.root.destroy()
    else:
        getattr(window, action)()
    assert viewer._closed and viewer._photo is None and window._viewer is None
    assert not session._thumbnails and window._report_view is None
    window._show_evidence(session, result, "C08", "SIDE_C08", "P02")
    assert window._viewer is None and len(calls) == 1


def test_tampered_result_removes_published_report_and_viewer(window, monkeypatch, tmp_path):
    calls = ready(window, monkeypatch, tmp_path)
    select(window, "C08", "SIDE_C08")
    session, result = window._session, window._result
    result._response.observations.clear()
    window._show_evidence(session, result, "C08", "SIDE_C08", "P02")
    assert window._viewer is None and window._report_view is None
    assert window.summary.get("1.0", "end-1c") == "" and window.details.get("1.0", "end-1c") == ""
    assert len(calls) == 1


def test_navigation_round_trip_restores_region_scope_and_keeps_feedback(window, monkeypatch, tmp_path):
    calls = ready(window, monkeypatch, tmp_path)
    select(window, "C08", "SIDE_C08")
    window.labels["C08"].set("正确")
    window.reveal()
    tree = window.observation_lists["C08"]
    window._notebook.select(tree.master)
    window.root.update()
    assert not tree.selection()
    assert set(window.evidence_buttons["C08"]) == {"P01", "P02"}, "unselected region still hides other evidence"
    text = window.outputs["C08"].get("1.0", "end-1c")
    assert "轮廓较圆润" in text and "相对下唇" in text
    assert window.labels["C08"].get() == "正确" and len(calls) == 1


@pytest.mark.parametrize("size", ["1260x900", "1000x740"])
def test_evidence_controls_and_summary_fit_supported_sizes(window, monkeypatch, tmp_path, size):
    ready(window, monkeypatch, tmp_path)
    window.root.geometry(size)
    select(window, "C08", "SIDE_C08")
    window.root.update()
    tree = window.observation_lists["C08"]
    button = window.evidence_buttons["C08"]["P02"]
    assert tree.winfo_height() >= 40 and window.outputs["C08"].winfo_height() >= 40
    assert button.winfo_ismapped()
    assert button.winfo_rooty() + button.winfo_height() <= window.root.winfo_rooty() + window.root.winfo_height()
    assert window.label_controls["C08"].winfo_ismapped(), "existing feedback must remain reachable"
