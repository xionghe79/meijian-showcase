"""V2-02E: bounded, unreviewed observation drafts; exact MockTransport only."""

import argparse
from dataclasses import dataclass, field, replace
import io
import json
import sys
from typing import cast
import unicodedata

import httpx
from PIL import Image, ImageDraw

from .media import MemoryPhotoSet, load_photos
from .vision_contract import AnalysisRequest, Provenance
from .vision_provider import OfflineVisionAdapter, ProviderConfig, ProviderError, _require

PILOT_REGIONS = {
    "B04": "鼻基底：鼻翼周围、鼻子与上唇及面部连接区域",
    "B07": "鼻根、鼻梁、鼻背",
    "B08": "鼻头、鼻翼、鼻小柱",
    "C08": "下巴、颏部",
}
PROMPT_VERSION = "meijian.observation.prompt.v1"
VALIDATOR_VERSION = "meijian.observation.validator.v1"
VISIBILITY = frozenset({"clear", "partial", "not_visible", "unable_to_assess"})
ADDITIONAL_VIEW = frozenset({"needed", "not_needed", "unknown"})
FIELDS = frozenset({"visibility", "description", "uncertainty", "additional_view"})


@dataclass(frozen=True, slots=True)
class RegionObservation:
    region_code: str
    visibility: str
    description: str = field(repr=False)
    uncertainty: str = field(repr=False)
    additional_view: str


@dataclass(frozen=True, slots=True)
class ObservationDraft:
    photo_id: str
    regions: tuple[RegionObservation, ...] = field(repr=False)
    prompt_version: str = PROMPT_VERSION
    trust: str = field(default="unreviewed_model_draft", init=False)


@dataclass(frozen=True, slots=True)
class ObservationResult:
    draft: ObservationDraft | None = field(default=None, repr=False)
    error_code: str | None = None
    remote_api_called: bool = False
    provenance: Provenance | None = field(default=None, repr=False)


def _text(value, *, allow_empty=False):
    _require(type(value) is str and len(value) <= 512, "MODEL_OUTPUT_INVALID")
    _require(allow_empty or bool(value.strip()), "MODEL_OUTPUT_INVALID")
    _require(not any(unicodedata.category(c).startswith("C") for c in value), "MODEL_OUTPUT_INVALID")
    return value


def _parse_draft(data, photo_id):
    _require(type(data) is dict and set(data) == set(PILOT_REGIONS), "MODEL_OUTPUT_INVALID")
    regions = []
    for code in PILOT_REGIONS:
        item = data[code]
        _require(type(item) is dict and set(item) == FIELDS, "MODEL_OUTPUT_INVALID")
        visibility, additional_view = item["visibility"], item["additional_view"]
        _require(type(visibility) is str and visibility in VISIBILITY, "MODEL_OUTPUT_INVALID")
        _require(type(additional_view) is str and additional_view in ADDITIONAL_VIEW, "MODEL_OUTPUT_INVALID")
        regions.append(RegionObservation(code, visibility,
            _text(item["description"], allow_empty=visibility in {"not_visible", "unable_to_assess"}),
            _text(item["uncertainty"]), additional_view))
    return ObservationDraft(photo_id, tuple(regions))


def check_observation_input(photos, request):
    _require(type(photos) is MemoryPhotoSet and photos.is_open and len(photos.photos) == 1
             and type(request) is AnalysisRequest and len(request.photos) == 1
             and set(request.requested_regions) == set(PILOT_REGIONS), "MODEL_INPUT_LIMIT")


def observation_instructions(context):
    system = (
        "你是图像内容描述助手，只描述图像中直接可见的中性外观。不要猜测被遮挡或看不清的结构。"
        "不推断身份、年龄、健康、病因或内部组织，不评价颜值，不给诊断、治疗、剂量、效果承诺或坐标。"
        "对以下部位逐项检查：" + json.dumps(PILOT_REGIONS, ensure_ascii=False) + "。"
        "只返回一个 JSON 对象，以这四个部位编号为键，每项仅包含四个字段："
        "visibility（clear=清楚可见、partial=部分可见、not_visible=不可见、"
        "unable_to_assess=无法判断）；description（直接可见的外观描述）；"
        "uncertainty（无法判断的内容、角度或遮挡的限制，必须明确说明）；"
        "additional_view（needed=需要补充角度、not_needed=不需要、unknown=无法确定）。"
        "每段文字不超过512字符，单行，不输出控制字符。clear/partial 的描述不能为空；"
        "不可见或无法判断时允许 description 为空，uncertainty 仍须说明限制。"
        "不要为了完成任务凑观察，不把不可见、无法判断或未返回等同于正常。"
        "不要添加照片证据、版本、报告状态或其他字段。")
    return system, "请观察本次单张照片 " + context.request.photos[0].photo_id + "；输出仅为未审阅草稿。"


class ObservationPilotAdapter(OfflineVisionAdapter):
    """Trusted backend API, never a real-send adapter or a report publisher.

    Callers own a MemoryPhotoSet context manager and explicitly confirm its
    preview before authorize(). No client boolean grants a real capability.
    """

    def _provenance(self, photos):
        return super()._provenance(photos).model_copy(update={
            "prompt_version": PROMPT_VERSION, "validator_version": VALIDATOR_VERSION})

    def create_context(self, photos, request):
        check_observation_input(photos, request)
        return super().create_context(photos, request)

    def _check_binding(self, photos, context):
        super()._check_binding(photos, context)
        check_observation_input(photos, context.request)

    def confirmation(self, photos, context):
        return replace(super().confirmation(photos, context), purpose="face_observation_mock_only")

    def _instructions(self, context):
        return observation_instructions(context)

    def _validate_output(self, data, context):
        return _parse_draft(data, context.request.photos[0].photo_id)

    def execute(self, execution):
        result = super().execute(execution)
        # The shared executor still owns authorization, admission and publication.
        return ObservationResult(cast(ObservationDraft | None, result.response),
                                 result.error_code, result.remote_api_called, result.provenance)


def format_summary(result):
    """Fixed metadata only: arbitrary draft prose must not become terminal logs."""
    lines = ["美见简单观察：仅 Mock；未审阅草稿，不能作为可信报告；真人视觉能力未验证",
             "稳定错误码：" + (result.error_code or "none")]
    by_region = {r.region_code: r for r in result.draft.regions} if result.draft else {}
    for code in PILOT_REGIONS:
        item = by_region.get(code)
        lines.append(f"{code}：{item.visibility if item else 'not_evaluated'}；补充角度："
                     f"{item.additional_view if item else 'unknown'}")
    lines.extend(["文字草稿仅保留在内存，不自动显示或保存；无结果不代表正常",
                  "本次真实调用：0；Mock 最多1次；自动重试0"])
    return "\n".join(lines)


def _demo_image():
    with Image.new("RGB", (320, 256), "white") as image, io.BytesIO() as out:
        ImageDraw.Draw(image).ellipse((80, 10, 240, 245), outline="black")
        image.save(out, format="PNG")
        return out.getvalue()


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print("OBSERVATION_ARGUMENT_INVALID", file=sys.stderr)
        raise SystemExit(2)


def main(argv=None):
    parser = _Parser(description="仅内存合成图与固定 Mock 回复的观察演示", allow_abbrev=False)
    parser.add_argument("--demo", action="store_true", required=True)
    parser.parse_args(argv)
    try:
        config = ProviderConfig(endpoint="https://offline.invalid/chat/completions",
            api_key="synthetic-offline-key", model_id="synthetic-observation-model")
        reply = {code: dict(visibility="unable_to_assess", description="",
            uncertainty="固定 Mock 回复；合成图不能证明真人部位可见性", additional_view="unknown")
            for code in PILOT_REGIONS}
        def wire(request):
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(reply)}}]})
        adapter = ObservationPilotAdapter(config, transport=httpx.MockTransport(wire))
        with load_photos([_demo_image()]) as photos:
            request = AnalysisRequest(schema_version="meijian.vision.v1", requested_regions=list(PILOT_REGIONS),
                photos=[dict(photo_id="P01", declared_view="unknown", declared_mirror="unknown")],
                declarations=dict(processing_consent=True, transfer_consent=True, adult_confirmed=True,
                    photo_source="self", same_person_same_session=True))
            context = adapter.create_context(photos, request)
            preview = adapter.confirmation(photos, context)
            print("仅合成图、固定 Mock 回复；不是模型视觉结果；不读取真人照片或 .env。")
            print(f"模拟服务：{preview.endpoint}；模型：{preview.model_id}；匿名照片P01，共1张；"
                  "用途：离线观察草稿测试；最多1次 Mock，真实请求0，费用0。")
            _require(input("仅同意本次 Mock 时输入 MOCK CONFIRM：") == "MOCK CONFIRM", "REMOTE_NOT_AUTHORIZED")
            execution = adapter.authorize(photos, context, processing_approved=True, transfer_approved=True)
            result = adapter.execute(execution)
        print(format_summary(result))
        return 0 if result.error_code is None else 2
    except ProviderError as error:
        print(str(error))
    except (EOFError, KeyboardInterrupt):
        print("EXECUTION_CANCELLED")
    except Exception:
        print("OBSERVATION_DEMO_FAILED")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
