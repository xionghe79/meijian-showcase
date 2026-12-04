"""D02 report projection with synthetic photos and a mocked provider."""

from copy import deepcopy
from dataclasses import replace
import tkinter as tk

import pytest

from meijian_v2.paired_report_ui import PairedReportWindow
from meijian_v2.structured_report import StructuredReportError
from meijian_v2.vision_provider import ProviderError
from test_evidence_viewer import tk_runtime
from test_mandibular_angle_paired_report import mandibular_angle_candidate
from test_mentolabial_paired_report import MISSING
from test_paired_report_session import pictures, prepare
from test_paired_report_ui import finish, prepare as prepare_window, send
from test_preauricular_transition_paired_report import preauricular_candidate
from test_vision_provider import envelope

SOURCES = ("CHEEK", "CHEEK_HOLLOW", "PERICOMMISSURAL_FULLNESS")


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_d02_projects_published_front_observations(pictures, monkeypatch, count):
    data = preauricular_candidate()
    removed = SOURCES[count:]
    data["observations"] = [o for o in reversed(data["observations"]) if o["region_code"] not in removed]
    for code in removed:
        data["regions"][code].update(assessment="partial", conclusion="undetermined",
                                    observation_ids=[], evidence_photo_ids=[])
    if count:
        data["regions"]["CHEEK"]["assessment"] = "partial"
        cheek = next(o for o in data["observations"] if o["region_code"] == "CHEEK")
        cheek["uncertainty_codes"].append("light_sensitive")
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True,
                                handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert result._response.schema_version == "meijian.vision.v25"
        assert len(report.regions) == 31 and len(calls) == 1
        assert report.display_version == "meijian.report.view.v3"
        assert "局部轮廓分布" in report.overview
        if not count:
            assert report.fullness_summary == ()
            assert "当前缺少支持轮廓分布的局部观察" in report.overview
            return
        group, = report.fullness_summary
        assert group.photo_id == "P01"
        assert group.has_distribution is (count >= 2)
        assert ("同图覆盖不足" in report.overview) is (count == 1)
        assert tuple(item.region_code for item in group.items) == SOURCES[:count]
        assert "来源部位仅部分可评估" in group.items[0].text
        assert "局限" in group.items[0].text
        assert "观察受光线影响" in group.items[0].text
        for item in group.items:
            session.evidence_image(result, region_code=item.region_code,
                                   observation_id=item.observation_id, photo_id=item.photo_id).close()
        item = group.items[0]
        with pytest.raises(StructuredReportError):
            session.evidence_image(replace(result), region_code=item.region_code,
                                   observation_id=item.observation_id, photo_id=item.photo_id)
        for ids in (
            dict(region_code=item.region_code, observation_id=item.observation_id, photo_id="P02"),
            dict(region_code="NASOLABIAL_FOLD", observation_id=item.observation_id, photo_id=item.photo_id),
        ):
            with pytest.raises(StructuredReportError):
                session.evidence_image(result, **ids)
        assert all(entry.basis.region_code != "D02" for entry in session.project_guidance(result).items)
    finally:
        session.close()


@pytest.mark.parametrize("case", ["v24", "failed", "out_of_scope", "needs_input"])
def test_d02_report_status_and_version_gates(pictures, monkeypatch, case):
    data = mandibular_angle_candidate() if case == "v24" else preauricular_candidate()
    if case == "failed":
        data["observations"][-1]["evidence"][0]["photo_id"] = "P99"
    elif case in {"out_of_scope", "needs_input"}:
        face = (dict(face_count=2, face_assessability="multiple_faces") if case == "out_of_scope"
                else dict(face_count=None, face_assessability="unknown"))
        data["photos"][0].update(face)
        for photo in data["photos"]:
            photo["region_checks"] = {code: deepcopy(MISSING) for code in data["regions"]}
        data["regions"] = {code: dict(assessment="unassessable", conclusion="undetermined",
                                     observation_ids=[], evidence_photo_ids=[]) for code in data["regions"]}
        data["observations"] = []
    session, calls, _ = prepare(pictures, monkeypatch, mandibular_angle=case == "v24",
                                preauricular_transition=case != "v24", handler=lambda _: envelope(data))
    try:
        report = session.project(session.execute_once(session.challenge))
        assert len(calls) == 1
        if case != "v24":
            assert report.status == case, report.full_text
        else:
            assert report.error_code is None, report.full_text
        if case == "needs_input":
            assert report.fullness_summary == ()
            assert report.contour_overview == ()
            assert report.display_version == "meijian.report.view.v3"
            assert "当前缺少支持轮廓分布的局部观察" in report.overview
        else:
            assert report.fullness_summary is None
            assert report.contour_overview is None
            assert report.display_version == "meijian.report.view.v1"
            assert "局部轮廓分布" not in report.overview
            assert "侧面轮廓概览" not in report.overview
    finally:
        session.close()


def test_d02_does_not_pool_observations_from_two_front_photos(pictures, monkeypatch):
    data = preauricular_candidate()
    front = data["photos"][0]
    data["photos"] = []
    for pid, code in (("P01", "CHEEK"), ("P02", "CHEEK_HOLLOW")):
        checks = {region: deepcopy(MISSING) for region in data["regions"]}
        checks[code] = deepcopy(front["region_checks"][code])
        data["photos"].append(dict(front, photo_id=pid, region_checks=checks))
    data["observations"] = [o for o in data["observations"] if o["region_code"] in SOURCES[:2]]
    next(o for o in data["observations"] if o["region_code"] == "CHEEK_HOLLOW")["evidence"][0]["photo_id"] = "P02"
    for code, region in data["regions"].items():
        if code not in SOURCES[:2]:
            region.update(assessment="unassessable", conclusion="undetermined",
                          observation_ids=[], evidence_photo_ids=[])
    session, calls, _ = prepare(pictures, monkeypatch, preauricular_transition=True, views=("front", "front"),
                                handler=lambda _: envelope(data))
    try:
        result = session.execute_once(session.challenge)
        report = session.project(result)
        assert result.error_code is None, report.full_text
        assert len(calls) == 1
        assert [(group.photo_id, [item.region_code for item in group.items]) for group in report.fullness_summary] == [
            ("P01", ["CHEEK"]), ("P02", ["CHEEK_HOLLOW"])]
        assert "同图可见分布" not in report.overview
        assert report.overview.count("同图覆盖不足") == 2
    finally:
        session.close()


def test_d02_groups_by_photo_and_filters_attributes(pictures, monkeypatch):
    from meijian_v2.structured_report import _fullness_summary

    session, _, _ = prepare(pictures, monkeypatch, preauricular_transition=True,
                             handler=lambda _: envelope(preauricular_candidate()))
    try:
        report = session.project(session.execute_once(session.challenge))
        cheek, hollow, corner = (next(r for r in report.regions if r.code == code) for code in SOURCES)
        obs, = hollow.observations
        ev, = obs.evidence
        hollow = replace(hollow, observations=(replace(obs, evidence=(replace(ev, photo_id="P02"),)),))
        obs, = corner.observations
        ev, = obs.evidence
        excluded = (
            replace(obs, appearance="rounded"),
            replace(obs, feature="crease"),
            replace(obs, subregion="upper_cheek"),
            replace(obs, evidence=(replace(ev, subregion="upper_cheek"),)),
            replace(obs, evidence=(replace(ev, view="left_profile"),)),
        )
        for observation in excluded:
            invalid_corner = replace(corner, observations=(observation,))
            groups = _fullness_summary((cheek, hollow, invalid_corner), ("P02", "P01"))
            assert [group.photo_id for group in groups] == ["P02", "P01"]
            assert [[item.region_code for item in group.items] for group in groups] == [
                ["CHEEK_HOLLOW"], ["CHEEK"]]
            assert all(not group.has_distribution for group in groups)
        duplicated = []
        for region in (cheek, corner):
            obs, = region.observations
            ev, = obs.evidence
            duplicated.append(replace(region, observations=(
                replace(obs, evidence=(ev, replace(ev, photo_id="P02"))),)))
        groups = _fullness_summary(duplicated, ("P02", "P01"))
        assert [group.photo_id for group in groups] == ["P02", "P01"]
        assert all(group.has_distribution for group in groups)
    finally:
        session.close()


def test_d02_window_links_and_invalidates_evidence(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), preauricular_transition=True)
    try:
        _, calls, _ = prepare_window(window, monkeypatch, tmp_path,
                                     handler=lambda _: envelope(preauricular_candidate()))
        send(window)
        finish(window)
        assert "局部轮廓分布" in window.summary.get("1.0", "end")
        frame = window._fullness_evidence
        links = [button for button in frame.winfo_children() if button.cget("text").startswith("P01")]
        assert len(links) == 3
        links[0].invoke()
        assert window._viewer is not None
        session, result = window._session, window._result
        item = window._report_view.fullness_summary[0].items[0]
        region = next(r for r in window._report_view.regions if r.code == item.region_code)
        observation = next(o for o in region.observations if o.observation_id == item.observation_id)
        assert observation.text in window._viewer.description.cget("text")
        window.views[0].set("unknown")
        assert frame.winfo_children() == [] and window._viewer is None
        assert window.summary.get("1.0", "end-1c") == ""
        with pytest.raises(ProviderError, match="EXECUTION_CANCELLED"):
            session.evidence_image(result, region_code=item.region_code,
                                   observation_id=item.observation_id, photo_id=item.photo_id)
        assert len(calls) == 1
    finally:
        window.close()


def test_d02_report_has_reading_space_at_minimum_window_size(tk_runtime, monkeypatch, tmp_path):
    window = PairedReportWindow(tk.Toplevel(tk_runtime), preauricular_transition=True)
    try:
        window.root.geometry("1000x740")
        prepare_window(window, monkeypatch, tmp_path, handler=lambda _: envelope(preauricular_candidate()))
        send(window)
        finish(window)
        window.root.update()
        assert window.summary.winfo_viewable() and window.summary.winfo_height() >= 240
        assert window._notebook.identify(12, 12) == ""
        assert window._report_section.get() == "整体小结"
        assert not window._setup_panel.winfo_ismapped()

        window._report_section.current(len(window._notebook.tabs()) - 1)
        window._report_section.event_generate("<<ComboboxSelected>>")
        window.root.update()
        assert window.details.winfo_viewable()
        window.reveal_button.invoke()
        window.root.update()
        assert window.summary.winfo_viewable() and window._report_section.get() == "整体小结"

        window._setup_toggle.invoke()
        window.root.update()
        assert window._setup_panel.winfo_viewable()
        window.views[0].set("unknown")
        window.root.update()
        assert window._setup_panel.winfo_viewable() and not window._setup_toggle.winfo_ismapped()
        assert not window.summary.get("1.0", "end-1c")
    finally:
        window.close()
