"""Pure structured report projection; generated/contract data, never human images."""

from dataclasses import FrozenInstanceError
from importlib import import_module, util
import sys

import pytest

from conftest import make_complete
from meijian_v2.report_demo import SyntheticReportSession
from meijian_v2.vision_validation import validate_candidate


def api():
    assert util.find_spec("meijian_v2.structured_report") is not None, "structured report missing"
    return import_module("meijian_v2.structured_report")


def strict(sample="partial"):
    return SyntheticReportSession(sample).analyze(confirmed=True)


def test_partial_report_has_overview_four_regions_evidence_and_actions():
    source = strict()
    report = api().build_structured_report(source._response, source._request)
    assert report.status == "partial" and report.error_code is None
    assert "4个部位有候选观察" in report.overview
    assert [r.code for r in report.regions] == ["B04", "B07", "B08", "C08"]
    assert "鼻尖" in report.regions[2].text and "轮廓较圆润" in report.regions[2].text
    assert "P01" in report.regions[2].text and "正面" in report.regions[2].text
    assert "补拍" in report.regions[2].text and "仅为候选观察" in report.regions[2].text
    assert "技术质量" in report.full_text and "实际模型版本：未知" in report.full_text
    assert "未独立验证" in report.notice and "meijian.vision.v1" in report.full_text


def test_insufficient_input_is_not_empty_normal():
    source = strict("needs_input")
    report = api().build_structured_report(source._response, source._request)
    assert report.status == "needs_input" and "4个部位无法确定" in report.overview
    assert "无法确定结论" in report.regions[0].text
    assert "提高照片细节清晰度" in report.regions[0].text
    assert "无可用结论证据" in report.regions[0].text


def test_explicit_empty_and_not_requested_remain_distinct(context, draft):
    make_complete(context, draft)
    draft["observations"] = []
    draft["regions"]["B08"].update(conclusion="no_candidate_returned", observation_ids=[])
    response = validate_candidate(draft, context)
    report = api().build_structured_report(response, context.request)
    assert "1个部位本次未返回候选" in report.overview and "3个部位未请求" in report.overview
    assert report.regions[0].conclusion == "not_requested"
    assert "本次未返回候选观察" in report.regions[2].text
    assert "不等于正常" in report.notice
    assert "P1" in report.regions[2].text and "P2" in report.regions[2].text


@pytest.mark.parametrize("bad", ["draft", "foreign_photo", "wrong_subregion", "front_projection", "unknown_side", "extra_text"])
def test_drafts_and_invalid_graphs_never_become_reports(bad):
    module = api()
    source = strict()
    response = source._response.model_dump()
    obs = response["observations"][0]
    if bad == "draft":
        response = {"B04": {"description": "PRIVATE"}}
    elif bad == "foreign_photo":
        obs["evidence"][0]["photo_id"] = "FOREIGN"
    elif bad == "wrong_subregion":
        obs["evidence"][0]["subregion"] = "chin"
    elif bad == "front_projection":
        response["observations"][-1].update(feature="relative_projection", appearance="anterior", reference="lower_lip")
    elif bad == "unknown_side":
        obs["side"] = "left"
    else:
        obs["description"] = "PRIVATE-TREATMENT"
    # Revalidate exact response objects too; model_copy/model_construct confer no trust.
    if bad != "draft":
        response = source._response.model_copy(update=response)
    with pytest.raises(module.StructuredReportError, match="^STRUCTURED_REPORT_INVALID$") as caught:
        module.build_structured_report(response, source._request)
    assert caught.value.__context__ is None


def test_projection_has_no_io_and_returns_independent_frozen_snapshot():
    source = strict()
    module = api()
    active = [True]
    def audit(event, args):
        if active[0] and (event == "open" or event.startswith("socket.") or event.startswith("subprocess.")):
            raise AssertionError("projection performed IO")
    sys.addaudithook(audit)
    try:
        report = module.build_structured_report(source._response, source._request)
    finally:
        active[0] = False
    original = report.full_text
    source._response.observations.clear()
    assert report.full_text == original
    with pytest.raises(FrozenInstanceError):
        report.status = "completed"
