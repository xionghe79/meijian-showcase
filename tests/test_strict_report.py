"""Chinese reporting uses synthetic strict contracts and fake HTTP only."""

from copy import deepcopy
from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_complete
from meijian_v2.face_observation_pilot import ObservationDraft
from meijian_v2.face_pilot import _report, format_summary
from meijian_v2.vision_validation import ContractValidationError, validate_candidate, validate_response
from test_face_pilot import cartoon
from test_face_remote import console, setup


def report_for(response, context, error_code=None):
    return _report(SimpleNamespace(response=response, error_code=error_code), context)


@pytest.mark.parametrize("branch,expected", [
    ("complete", "本次观察流程完整"),
    ("partial", "本次仅获得部分结果"),
    ("unassessable", "无法评估"),
    ("empty", "本次未返回候选观察"),
    ("failed", "执行失败，未生成分析结果"),
])
def test_report_distinguishes_result_branches(draft, context, branch, expected):
    if branch == "failed":
        report = report_for(None, context, "MODEL_OUTPUT_INVALID")
    else:
        if branch in {"complete", "empty"}:
            make_complete(context, draft)
        if branch in {"unassessable", "empty"}:
            draft["observations"] = []
            draft["regions"]["B08"].update(observation_ids=[])
            if branch == "empty":
                draft["regions"]["B08"]["conclusion"] = "no_candidate_returned"
            else:
                draft["regions"]["B08"].update(assessment="unassessable", conclusion="undetermined",
                    evidence_photo_ids=[])
        report = report_for(validate_candidate(draft, context), context)
    text = format_summary(report)
    assert expected in text
    assert "B04 鼻基底：未请求" in text
    assert "不等于正常" in text and "不等于未见问题" in text
    assert "未见异常" not in text and "建议治疗" not in text
    if branch == "failed":
        assert "MODEL_OUTPUT_INVALID" in text
        assert "候选观察：" not in text and "补拍：" not in text


def test_partial_observation_has_chinese_evidence_and_versions(draft, context):
    report = report_for(validate_candidate(draft, context), context)
    text = format_summary(report)
    for expected in ("鼻尖", "轮廓", "圆润", "中线", "证据：P1", "正面", "仅为候选观察",
                     "缺少所需视角", "补充拍摄", "meijian.vision.v1", context.request_id,
                     "synthetic-model", "test.v1", "v1.0", "实际模型版本：未知"):
        assert expected in text
    assert "P2" not in text and "骨骼" not in text and "注射" not in text


def test_unknown_side_stays_unknown(draft, context):
    context.photo_checks[0].orientation_status = "unknown"
    draft["observations"][0]["side"] = "unknown"
    text = format_summary(report_for(validate_candidate(draft, context), context))
    assert "方向：左右未知" in text and "方向状态：未知" in text
    assert "方向：左侧" not in text and "方向：右侧" not in text


@pytest.mark.parametrize("action,view,expected", [
    ("even_lighting", None, "使用均匀光线"),
    ("remove_occlusion", None, "移除遮挡"),
    ("increase_detail", None, "提高照片细节清晰度"),
    ("add_view", "left_profile", "补充拍摄；所需视角：左侧面"),
    ("confirm_orientation", None, "确认拍摄方向及是否镜像"),
    ("single_person", None, "仅一人入镜"),
    ("add_view", "unknown", "所需视角：无法确定"),
])
def test_retake_uses_only_supplied_action_and_view(draft, context, action, view, expected):
    draft["regions"]["B08"]["retake_requirements"] = [dict(region_code="B08",
        subregion="columella", required_view=view, action_code=action)]
    if action != "add_view":
        draft["regions"]["B08"]["retake_requirements"].append(dict(region_code="B08",
            subregion="columella", required_view=None, action_code="add_view"))
    text = format_summary(report_for(validate_candidate(draft, context), context))
    assert expected in text and "鼻小柱" in text
    if view is None:
        assert "所需视角：无法确定" in text
        assert "所需视角：左侧面" not in text


@pytest.mark.parametrize("feature,appearance,side,subregion,expected", [
    ("contour", "concave", "midline", "nasal_tip", "轮廓呈凹形"),
    ("contour", "convex", "midline", "nasal_tip", "轮廓呈凸形"),
    ("shadow", "darker", "midline", "nasal_tip", "可见较暗光影"),
    ("transition", "interrupted", "midline", "nasal_tip", "可见衔接不连续"),
    ("asymmetry", "different", "bilateral", "nasal_ala", "两侧可见外观存在差异"),
])
def test_attributes_render_neutral_appearance(draft, context, feature, appearance, side, subregion, expected):
    obs = draft["observations"][0]
    obs.update(feature=feature, appearance=appearance, side=side, subregion=subregion)
    obs["evidence"][0]["subregion"] = subregion
    for item in draft["photos"][0]["region_checks"]["B08"]["supported_features"]:
        item["features"] = ["contour", "transition", "asymmetry", "shadow"]
    text = format_summary(report_for(validate_candidate(draft, context), context))
    assert expected in text
    assert all(word not in text for word in ("骨骼", "病因是", "建议注射", "建议治疗", "毫米"))


@pytest.mark.parametrize("mutation", ["status", "evidence", "medical", "left", "retake"])
def test_report_revalidates_mutated_strict_result(draft, context, mutation):
    response = validate_candidate(draft, context)
    report = report_for(response, context)
    # Mutation after projection must not bypass the strict graph on display.
    response = report._response
    if mutation == "status":
        response.status = "completed"
    elif mutation == "evidence":
        response.observations[0].evidence[0].photo_id = "FOREIGN-PHOTO"
    elif mutation == "medical":
        response.observations[0].appearance = "PRIVATE-建议注射治疗"
    elif mutation == "left":
        response.photos[0].orientation_status = "unknown"
        response.observations[0].side = "left"
    else:
        response.regions["B08"].retake_requirements[0].action_code = "even_lighting"
    with pytest.raises(ContractValidationError, match="^VISION_CONTRACT_INVALID$") as caught:
        format_summary(report)
    assert "PRIVATE" not in str(caught.value)


def test_projection_rejects_invalid_graph_before_building_report(draft, context):
    response = validate_candidate(draft, context)
    response.observations[0].evidence[0].photo_id = "FOREIGN-PHOTO"
    with pytest.raises(ContractValidationError):
        report_for(response, context)


def test_light_draft_cannot_enter_strict_report(context):
    draft = ObservationDraft("P1", ())
    with pytest.raises(ContractValidationError):
        report_for(draft, context)
    with pytest.raises(ContractValidationError):
        format_summary(draft)


def test_legacy_projection_fields_cannot_publish_injected_text(draft, context):
    report = report_for(validate_candidate(draft, context), context)
    report.regions["B08"]["observations"][0]["appearance"] = "PRIVATE-建议注射治疗"
    text = format_summary(report)
    assert "圆润" in text and "PRIVATE" not in text and "建议注射" not in text


@pytest.mark.parametrize("changes", [dict(status="failed"), dict(error_code="MODEL_OUTPUT_INVALID")])
def test_mismatched_failure_metadata_cannot_publish_success(draft, context, changes):
    report = report_for(validate_candidate(draft, context), context)
    with pytest.raises(ContractValidationError):
        format_summary(replace(report, **changes))


@pytest.mark.parametrize("appearance,expected", [("anterior", "偏前"), ("posterior", "偏后")])
def test_chin_projection_keeps_supplied_lower_lip_reference(draft, context, appearance, expected):
    context.request.requested_regions = ["C08"]
    context.request.photos[0].declared_view = "left_profile"
    photo = draft["photos"][0]
    photo["observed_view"] = "left_profile"
    photo["region_checks"]["C08"] = dict(visibility="partial", visible_subregions=["chin"],
        supported_features=[dict(subregion="chin", features=["relative_projection"])], reason_codes=["missing_view"])
    from conftest import empty_region
    draft["regions"]["B08"] = empty_region()
    draft["regions"]["C08"] = dict(assessment="partial", conclusion="candidate_observed", observation_ids=["O1"],
        evidence_photo_ids=["P1"], limitations=["missing_view"], retake_requirements=[dict(region_code="C08",
            subregion="chin", required_view="front", action_code="add_view")])
    obs = draft["observations"][0]
    obs.update(region_code="C08", subregion="chin", feature="relative_projection", appearance=appearance, reference="lower_lip")
    obs["evidence"][0].update(subregion="chin", view="left_profile")
    text = format_summary(report_for(validate_candidate(draft, context), context))
    assert f"相对下唇的可见位置{expected}" in text and "参照：下唇" in text
    assert "骨性" not in text and "毫米" not in text


def test_projection_has_no_io_or_logging(draft, context, monkeypatch, capsys, caplog):
    report = report_for(validate_candidate(draft, context), context)
    def forbidden(*args, **kwargs):
        pytest.fail("projection must not access files, configuration or model executor")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr("meijian_v2.vision_provider.load_local_config", forbidden)
    monkeypatch.setattr("meijian_v2.vision_provider._VisionAdapter.execute", forbidden)
    assert "候选观察：鼻尖" in format_summary(report)
    assert capsys.readouterr().out == "" and caplog.text == ""


@pytest.mark.parametrize("photo_retake", [False, True])
def test_validated_failed_response_is_not_a_photo_result(draft, context, photo_retake):
    payload = validate_candidate(draft, context).model_dump()
    payload.update(status="failed", observations=[], error=dict(code="PROVIDER_TIMEOUT", retryable=True))
    payload["regions"]["B08"].update(assessment="unassessable", conclusion="undetermined",
        observation_ids=[], evidence_photo_ids=[], limitations=["provider_failure"], retake_requirements=[])
    if photo_retake:
        payload["photos"][0]["retake_requirements"] = [dict(region_code="B08", subregion=None,
            required_view="front", action_code="add_view")]
    response = validate_response(payload, context.request)
    text = format_summary(report_for(response, context))
    assert "执行失败，未生成分析结果" in text and "PROVIDER_TIMEOUT" in text
    assert "候选观察：" not in text and "补拍：" not in text


@pytest.mark.parametrize("invalid", [False, True, "retake"])
def test_existing_single_photo_cli_displays_report_or_fixed_failure(tmp_path, draft, monkeypatch, invalid):
    remote = import_module("meijian_v2.face_remote")
    picture = tmp_path / "SYNTHETIC-ONLY.png"
    picture.write_bytes(cartoon())
    answer = deepcopy(draft)
    if invalid == "retake":
        answer["regions"]["B08"]["retake_requirements"][0].update(
            action_code="even_lighting", required_view=None)
    elif invalid:
        answer["observations"][0]["appearance"] = "PRIVATE-建议治疗"
    from test_face_pilot import candidate
    from test_vision_provider import envelope
    session, calls = setup(remote, picture, draft, monkeypatch,
        handler=lambda r: envelope(candidate(answer)))
    cfg = session._adapter.config
    session.close()
    monkeypatch.setattr(remote.secrets, "token_hex", lambda n: "synthetic-confirm")
    replies = iter(("2", "I AGREE", "front", "unknown", "FACE CONFIRM synthetic-confirm"))
    printed = []
    exit_code = console(remote, monkeypatch, cfg, picker=lambda: picture,
        read=lambda prompt: next(replies), write=printed.append)
    text = "\n".join(printed)
    assert exit_code == (2 if invalid else 0) and len(calls) == 1
    assert "执行失败，未生成分析结果" in text if invalid else "候选观察：鼻尖" in text
    assert "PRIVATE" not in text and str(picture) not in text and picture.name not in text
    if invalid:
        assert "候选观察：" not in text


def test_existing_synthetic_contract_example_is_rendered_without_new_evidence():
    from meijian_v2.vision_contract import AnalysisRequest
    payload = json.loads((Path(__file__).parents[1] / "contracts/vision-response-v1.example.json").read_text())
    request = AnalysisRequest(schema_version="meijian.vision.v1", requested_regions=["B04", "B07", "B08", "C08"],
        photos=[dict(photo_id=p["photo_id"], declared_view=p["declared_view"], declared_mirror=p["declared_mirror"])
                for p in payload["photos"]], declarations={})
    response = validate_response(payload, request)
    from meijian_v2.strict_report import format_response
    text = format_response(response, request)
    assert "无法评估" in text and "候选观察：" not in text
    assert "P02" not in text and "P01" in text
