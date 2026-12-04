"""V2-02G: assembly, isolation and exact preservation of scoped prompt rules.

These tests do not establish visual accuracy or semantic safety.
"""
import httpx
import pytest

from meijian_v2 import face_observation_pilot as offline
from meijian_v2 import face_observation_remote as remote
from meijian_v2 import vision_provider as provider
from meijian_v2.media import load_photos
from meijian_v2.vision_contract import AnalysisRequest
from test_face_pilot import cartoon, declarations
from test_vision_provider import config


# Exact wording is deliberate: reversed requirements must not pass a keyword-only check.
REQUIRED_RULES = (
    "一部位含多个子区域时，若重要部分被遮挡或无法充分看到，用partial而非以局部clear代替全部clear。",
    "B04鼻基底只观察鼻翼根部与面颊、上唇连接处的可见外表面；鼻根、眼周与鼻基底是不同观察位置。",
    "只有照片中可辨认的物体实际覆盖B04目标外表面时，才描述为物理遮挡，并说明物体及被覆盖的位置；眼镜或其他物体确实覆盖该处时可据实描述；没有眼镜不要编造遮挡。",
    "不能仅因为照片里有眼镜，就推断鼻基底受到镜架遮挡；须区分物理遮挡、视角限制与局部细节不清楚，后两者不能写成物理遮挡。",
    "B04目标外表面可见且没有明确物体覆盖时，不编造遮挡；其他限制写入uncertainty，不因没有遮挡就认定所有细节可评估。",
    "不得声称观察到深层骨骼、韧带或脂肪，也不要把内部结构不可见说成被眼镜遮挡。",
    "B07分开核对鼻根、鼻梁、鼻背；镜架或反光遮挡鼻根时不要说整段都清晰。",
    "B08分开核对鼻尖、鼻翼、鼻小柱、鼻孔；正面或非鼻底视角不能仅因鼻尖清楚就说鼻小柱和鼻孔清楚。",
    "C08描述下巴/颏部的可见轮廓和颏唇过渡；无明确可比基准时不推断下巴前突、后缩或骨性原因。",
    "单张侧面不能判断左右对称；只写照片直接支持的形状，不凭常见模板补造细节。",
    "看不清的部分写入uncertainty，必要时提示补拍视角，不要把猜测写成确定观察。",
)


def _assert_calibration_rules(system):
    for rule in REQUIRED_RULES:
        assert rule in system, f"missing or reversed calibration rule: {rule[:35]}"


def _request(view="unknown", mirror="unknown"):
    return AnalysisRequest(
        schema_version="meijian.vision.v1",
        requested_regions=["B04", "B07", "B08", "C08"],
        photos=[dict(photo_id="P01", declared_view=view, declared_mirror=mirror)],
        declarations=declarations(),
    )


def test_real_prompt_v3_preserves_calibration_rules_and_context_binding():
    with load_photos([cartoon()]) as photos:
        adapter = remote._ObservationRemoteAdapter(config(provider), photos)
        context = adapter.create_context(photos, _request())
        system, user = adapter._instructions(context)

        assert remote.PROMPT_VERSION == "meijian.observation.remote.prompt.v3"
        assert context.provenance.prompt_version == remote.PROMPT_VERSION
        _assert_calibration_rules(system)
        assert "declared_view" in user and "unknown" in user
        assert adapter._bound_instructions == (system, user)
        adapter._check_binding(photos, context)


@pytest.mark.parametrize("original,reversed_rule", [
    (
        "没有眼镜不要编造遮挡",
        "没有眼镜也必须描述眼镜遮挡",
    ),
    (
        "不得声称观察到深层骨骼、韧带或脂肪",
        "应当声称观察到深层骨骼、韧带或脂肪",
    ),
    (
        "单张侧面不能判断左右对称",
        "单张侧面必须判断左右对称",
    ),
    (
        "只有照片中可辨认的物体实际覆盖B04目标外表面时，才描述为物理遮挡",
        "无需物体实际覆盖B04目标外表面，也应描述为物理遮挡",
    ),
    (
        "不能仅因为照片里有眼镜，就推断鼻基底受到镜架遮挡",
        "只要照片里有眼镜，就推断鼻基底受到镜架遮挡",
    ),
    (
        "B04目标外表面可见且没有明确物体覆盖时，不编造遮挡",
        "B04目标外表面可见且没有明确物体覆盖时，也编造遮挡",
    ),
])
def test_reversed_requirements_fail_rule_preservation_check(monkeypatch, original, reversed_rule):
    assert original in remote.REGION_CALIBRATION
    corrupted = remote.REGION_CALIBRATION.replace(original, reversed_rule, 1)
    assert corrupted != remote.REGION_CALIBRATION
    monkeypatch.setattr(remote, "REGION_CALIBRATION", corrupted)
    with load_photos([cartoon()]) as photos:
        adapter = remote._ObservationRemoteAdapter(config(provider), photos)
        context = adapter.create_context(photos, _request())
        system, _ = adapter._instructions(context)
        with pytest.raises(AssertionError, match="missing or reversed calibration rule"):
            _assert_calibration_rules(system)


def test_calibration_does_not_change_mock_instructions_or_four_field_schema():
    with load_photos([cartoon()]) as photos:
        config_value = config(provider)
        request = _request()
        mock = offline.ObservationPilotAdapter(config_value,
            transport=httpx.MockTransport(lambda req: httpx.Response(500)))
        mock_context = mock.create_context(photos, request)
        mock_prompt = mock._instructions(mock_context)[0]
        assert offline.PROMPT_VERSION == "meijian.observation.prompt.v1"
        assert "眼镜" not in mock_prompt
        assert "只返回一个 JSON 对象" in mock_prompt

        real = remote._ObservationRemoteAdapter(config_value, photos)
        real_context = real.create_context(photos, request)
        guidance = real._instructions(real_context)[0]
        _assert_calibration_rules(guidance)
        assert "只返回一个 JSON 对象" in guidance
        assert set(offline.FIELDS) == {"visibility", "description", "uncertainty", "additional_view"}
