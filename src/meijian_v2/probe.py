"""Synthetic probe preview by default; real sending needs separate confirmation."""

import argparse
from dataclasses import dataclass, replace
import json
import secrets
import sys
from typing import Literal

import httpx

from .media import load_photos
from .probe_geometry import (
    GeometryResponse, PROMPT_VERSION, SYNTHETIC_VERSION, VALIDATOR_VERSION,
    assess_geometry, mock_geometry_response as _mock_geometry_response, render_image as synthetic_image,
)
from .vision_provider import (
    ProviderConfig, ProviderError, _VisionAdapter, _json, load_local_config,
)
from .vision_validation import validate_authorization


class _GeometryProbeAdapter(_VisionAdapter):
    """Geometry-specific prompt and validation; transport/consent limits are shared."""

    def _provenance(self, photos):
        return super()._provenance(photos).model_copy(update={
            "prompt_version": PROMPT_VERSION, "validator_version": VALIDATOR_VERSION})

    def _instructions(self, context):
        system = ("Inspect the supplied image and identify every foreground geometric shape. "
            "Report its color, shape and count, grouped by color and shape; ignore the background. "
            "Use square for equal-sided rectangles, rectangle otherwise; circle for equal axes, "
            "ellipse otherwise. Return only JSON conforming to this schema, no prose or extra fields: "
            + _json(GeometryResponse.model_json_schema()).decode())
        return system, _json({"image_id": context.request.photos[0].photo_id}).decode()

    def _validate_output(self, data, context):
        validate_authorization(context, remote=context.remote_api_called)
        return assess_geometry(data, remote_api_called=context.remote_api_called)


@dataclass(frozen=True, slots=True)
class ProbeReport:
    mode: str
    endpoint: str
    config_source: str
    model_id: str
    protocol: str
    config_version: str
    request_bytes: int
    image_bytes: int
    mock_transport_calls: int
    probe_status: Literal["request_failed", "visual_mismatch", "visual_passed"] | None
    prompt_version: str
    preprocess_version: str
    validator_version: str
    synthetic_version: str = SYNTHETIC_VERSION
    network_allowed: bool = False
    remote_api_calls: int = 0
    planned_model_calls: int = 1
    max_retries: int = 0
    compatibility: str = "unverified"
    resolved_model_revision: str | None = None
    error_code: str | None = None


def _probe_request():
    return dict(schema_version="meijian.vision.v1", requested_regions=["B08"],
        photos=[dict(photo_id="P01", declared_view="unknown", declared_mirror="unknown")],
        declarations=dict(processing_consent=True, transfer_consent=True, adult_confirmed=True,
                          same_person_same_session=True, photo_source="self"))


def _make_report(adapter, photos, context, *, mode, config_source, calls=0, status=None):
    return ProbeReport(mode=mode, endpoint=adapter.config.endpoint,
        config_source=config_source, model_id=adapter.config.model_id, protocol=adapter.config.protocol,
        config_version=adapter.config.version, request_bytes=len(adapter._request_body(photos, context)),
        image_bytes=len(photos.photos[0].read_bytes()), mock_transport_calls=calls,
        probe_status=status, prompt_version=context.provenance.prompt_version,
        preprocess_version=context.provenance.preprocess_version,
        validator_version=context.provenance.validator_version)


def prepare_probe(*, config=None, run_mock=False):
    """Preview by default; supplied backend config never enables real transport.

    Simulated declarations/approval are for this generated-image Mock only. They
    cannot grant permission for future remote execution or real photographs.
    """
    config_source = "synthetic_placeholder" if config is None else "explicit_backend_config"
    if config is None:
        config = ProviderConfig(endpoint="https://mock.invalid/chat/completions",
                                api_key=secrets.token_urlsafe(24), model_id="synthetic-mock-model")
    calls = 0
    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
            "message": {"role": "assistant", "content": json.dumps(_mock_geometry_response())}}]})
    adapter = _GeometryProbeAdapter(config, transport=httpx.MockTransport(handler))
    with load_photos([synthetic_image()]) as photos:
        context = adapter.create_context(photos, _probe_request())
        # Reuse the exact bounded serializer; never print or retain its image data.
        report = _make_report(adapter, photos, context, mode="preview", config_source=config_source)
        status = None
        code = None
        if run_mock:
            execution = adapter.authorize(photos, context, processing_approved=True, transfer_approved=True)
            result = adapter.execute(execution)
            code = result.error_code
            status = result.response.status if result.response else "request_failed"
        return replace(report, mode="mock" if run_mock else "preview", mock_transport_calls=calls,
                       probe_status=status, error_code=code)


def format_summary(report):
    source = ("占位地址，非实际服务；未读取.env" if report.config_source == "synthetic_placeholder"
              else "显式后端配置；不会因配置存在而联网")
    mode = {"preview": "仅预览", "mock": "Mock演练", "remote_pending": "真实发送待单独确认",
            "remote": "真实发送尝试结果"}[report.mode]
    outcome = "未执行"
    if report.probe_status == "request_failed":
        outcome = "API/协议请求失败：" + report.error_code
    elif report.probe_status == "visual_mismatch":
        outcome = "模型响应合法，但视觉识别错误"
    elif report.probe_status == "visual_passed":
        outcome = "Mock答案比对自检通过" if report.mode == "mock" else "本次基础几何视觉识别通过"
    network = "本次许可已消费，禁止继续发送" if report.mode == "remote" else "禁止"
    return "\n".join([
        "美见合成图探针：" + mode,
        "网络：" + network,
        f"服务地址：{report.endpoint}", f"配置来源：{source}",
        "用途：仅非真人基础几何视觉探针，不用于真人分析或医学判断",
        f"模型：{report.model_id}；协议：{report.protocol}",
        f"图片：1张程序生成的非真人、非人脸PNG，320×256，{report.image_bytes}字节；受控几何图形",
        "请求内容类别：内存PNG的Base64、几何识别提示词/schema、图像编号元数据；不含期望答案，不回显正文",
        "鉴权类别：Bearer凭据（不显示）；Mock声明不构成真实外传授权",
        f"完整请求体：{report.request_bytes}字节；配置版本：{report.config_version}",
        f"预计调用次数：真实探针规划上限：{report.planned_model_calls}；"
        f"本次真实调用：{report.remote_api_calls}；Mock调用：{report.mock_transport_calls}；自动重试：0",
        ("费用风险：本次预览/Mock不产生模型费用；未来真实请求可能计费，失败或超时也可能计费；"
         if report.mode in {"preview", "mock"} else
         "费用风险：真实请求可能计费，失败或超时也可能计费；") +
        "价格未知，不估算金额，需另行确认服务/图片/次数/费用",
        "结果：" + outcome,
        ("实际模型未验证；" if report.mode in {"preview", "mock"} else "仅限本次基础几何样本；") +
        "服务商整体兼容性未验证；实际权重revision未知；不能推断真人效果或允许真人调用",
        f"版本：{report.synthetic_version} / {report.prompt_version} / "
        f"{report.preprocess_version} / {report.validator_version}",
    ])


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Unknown options may contain paths or secrets; never reflect argv values.
        self.exit(2, "PROBE_ARGUMENT_INVALID\n")


def main(argv=None):
    parser = _Parser(description="非真人图探针；默认不读配置、不联网，真实发送须另行确认。", allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mock", action="store_true", help="通过假transport演练一次；真实调用仍为0")
    modes.add_argument("--send-real", action="store_true", help="仅在交互式终端单独确认后发送一次合成图")
    parser.add_argument("--load-local-config", action="store_true", help="显式读取新项目.env；单独使用不联网")
    args = parser.parse_args(argv)
    if args.send_real and not args.load_local_config:
        parser.error("explicit config required")
    try:
        config = load_local_config() if args.load_local_config else None
        if args.send_real:
            from .probe_remote import RemoteProbeSession
            with RemoteProbeSession(config) as session:
                print(format_summary(session.preview), flush=True)
                if not (sys.stdin.isatty() and sys.stdout.isatty()):
                    raise ProviderError("REMOTE_NOT_AUTHORIZED")
                reply = input("确认上述服务/用途、处理并外传1张合成图、接受最多1次请求费用未知及失败也可能计费。"
                              f"输入【{session.confirmation_phrase}】继续，其他输入取消：")
                session.confirm(reply)
                report = session.execute()
                print(format_summary(report))
                return int(report.probe_status != "visual_passed")
        report = prepare_probe(config=config, run_mock=args.mock)
        print(format_summary(report))
        return int(report.probe_status in {"request_failed", "visual_mismatch"})
    except ProviderError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("EXECUTION_CANCELLED", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
