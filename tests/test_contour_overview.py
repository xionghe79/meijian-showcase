"""D03 projection through the local paired report and synthetic evidence."""

from dataclasses import replace
import tkinter as tk

import pytest

from meijian_v2.paired_report_ui import PairedReportWindow
from test_evidence_viewer import tk_runtime
from test_paired_report_session import pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_preauricular_transition_paired_report import preauricular_candidate
from test_vision_provider import envelope

SOURCES = ("FOREHEAD_PROFILE", "MALAR_PROFILE", "JAWLINE")
SEGMENTS = ("forehead_profile_segment", "lateral_malar_contour", "jawline_chin_transition")


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_d03_projects_only_available_segments(pictures, monkeypatch, count):
    data = preauricular_candidate()
    removed = set(SEGMENTS[count:])
    data["observations"] = [obs for obs in data["observations"] if obs["observation_id"] not in removed]
    if count:
        data["regions"]["FOREHEAD_PROFILE"]["assessment"] = "partial"
        forehead = next(obs for obs in data["observations"] if obs["observation_id"] == SEGMENTS[0])
        forehead["uncertainty_codes"].append("perspective_sensitive")
    for code in SOURCES:
        region = data["regions"][code]
        if removed.intersection(region["observation_ids"]):
            region["observation_ids"] = [oid for oid in region["observation_ids"] if oid not in removed]
            region.update(assessment="partial", evidence_photo_ids=[])
            if not region["observation_ids"]:
                region["conclusion"] = "undetermined"
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True,
                                handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert len(calls) == 1 and len(report.regions) == 31
        assert result._response.schema_version == "meijian.vision.v25"
        assert report.fullness_summary
        assert "侧面轮廓概览" in report.overview
        assert ("同图可见三段轮廓" in report.overview) == (count == 3)
        if count:
            group, = report.contour_overview
            assert group.photo_id == "P02"
            assert tuple(item.region_code for item in group.items) == SOURCES[:count]
            assert "来源部位仅部分可评估" in group.items[0].text
            assert "局限" in group.items[0].text
            assert "观察受视角影响" in group.items[0].text
            for item in group.items:
                session.evidence_image(result, region_code=item.region_code,
                                       observation_id=item.observation_id, photo_id=item.photo_id).close()
            if count < 3:
                assert "下脸缺少合格观察" in report.overview
        else:
            assert report.contour_overview == ()
            assert "当前缺少可引用的侧面轮廓观察" in report.overview
    finally:
        session.close()


def test_d03_projection_never_pools_photos_or_other_views(pictures, monkeypatch):
    from meijian_v2.structured_report import _contour_overview, _contour_text

    session, _, _ = prepare(pictures, monkeypatch, preauricular_transition=True,
                             handler=lambda _: envelope(preauricular_candidate()))
    try:
        report = session.project(session.execute_once(session.challenge))
        forehead, malar, jaw = (next(r for r in report.regions if r.code == code) for code in SOURCES)
        obs, = malar.observations
        evidence, = obs.evidence
        split = replace(malar, observations=(replace(obs, evidence=(replace(evidence, photo_id="P01"),)),))
        groups = _contour_overview((forehead, split, jaw), ("P01", "P02"))
        assert [(g.photo_id, len(g.items)) for g in groups] == [("P01", 1), ("P02", 2)]
        assert "同图可见三段轮廓" not in _contour_text(groups)
        for view in ("front", "left_oblique"):
            other = replace(malar, observations=(replace(obs, evidence=(replace(evidence, view=view),)),))
            assert len(_contour_overview((forehead, other, jaw), ("P01", "P02"))[0].items) == 2
    finally:
        session.close()


def test_d03_does_not_publish_evidence_with_conflicting_view(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True,
                                views=("front", "right_profile"),
                                handler=lambda _: envelope(preauricular_candidate()))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert len(calls) == 1
        assert result.error_code == "MODEL_OUTPUT_INVALID"
        assert report.contour_overview is None
        assert "侧面轮廓概览" not in report.overview
    finally:
        session.close()


def test_d03_window_keeps_both_summaries_and_evidence_readable(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), preauricular_transition=True)
    try:
        window.root.geometry("1000x740")
        prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(preauricular_candidate()))
        send(window)
        finish(window)
        window.root.update()
        text = window.summary.get("1.0", "end")
        assert "局部轮廓分布" in text and "侧面轮廓概览" in text
        assert window.summary.winfo_height() >= 240
        frame = window._fullness_evidence
        links = [button for button in frame.winfo_children() if button.cget("text").startswith("P02")]
        assert len(links) == 3
        links[0].invoke()
        assert "额部侧面轮廓" in window._viewer.description.cget("text")
        window.views[1].set("unknown")
        assert window._viewer is None and not frame.winfo_children()
    finally:
        window.close()
