"""02F: terminal-owned one-shot face observation, never an automatic caller."""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import secrets
import sys
from threading import RLock
from time import monotonic
import unicodedata
import weakref

import httpx

from .face_observation_pilot import (
    ObservationDraft, PILOT_REGIONS, _parse_draft, check_observation_input, observation_instructions,
)
from .face_pilot import PilotError, load_selected_photo
from .vision_contract import AnalysisRequest, Provenance
from .vision_provider import (
    AUTHORIZATION_TTL_SECONDS, ProviderConfig, ProviderError, _VisionAdapter,
    _photo_digest, _require, load_local_config,
)

PROMPT_VERSION = "meijian.observation.remote.prompt.v3"
VALIDATOR_VERSION = "meijian.observation.remote.validator.v1"
PURPOSE = "single_authorized_face_observation_draft"
SHOW_DRAFT_ENABLED = True

# V2-02G: calibrate only the real-photo observation prompt. No new fields, no model claims.
REGION_CALIBRATION = (
    "四部位观察细则（不增加JSON字段）："
    "先根据照片辨别大致角度，用户声明unknown不等于确认视角或镜像。"
    "一部位含多个子区域时，若重要部分被遮挡或无法充分看到，用partial而非以局部clear代替全部clear。"
    "B04鼻基底只观察鼻翼根部与面颊、上唇连接处的可见外表面；鼻根、眼周与鼻基底是不同观察位置。"
    "只有照片中可辨认的物体实际覆盖B04目标外表面时，才描述为物理遮挡，并说明物体及被覆盖的位置；眼镜或其他物体确实覆盖该处时可据实描述；没有眼镜不要编造遮挡。"
    "不能仅因为照片里有眼镜，就推断鼻基底受到镜架遮挡；须区分物理遮挡、视角限制与局部细节不清楚，后两者不能写成物理遮挡。"
    "B04目标外表面可见且没有明确物体覆盖时，不编造遮挡；其他限制写入uncertainty，不因没有遮挡就认定所有细节可评估。"
    "不得声称观察到深层骨骼、韧带或脂肪，也不要把内部结构不可见说成被眼镜遮挡。"
    "B07分开核对鼻根、鼻梁、鼻背；镜架或反光遮挡鼻根时不要说整段都清晰。"
    "B08分开核对鼻尖、鼻翼、鼻小柱、鼻孔；正面或非鼻底视角不能仅因鼻尖清楚就说鼻小柱和鼻孔清楚。"
    "C08描述下巴/颏部的可见轮廓和颏唇过渡；无明确可比基准时不推断下巴前突、后缩或骨性原因。"
    "单张侧面不能判断左右对称；只写照片直接支持的形状，不凭常见模板补造细节。"
    "看不清的部分写入uncertainty，必要时提示补拍视角，不要把猜测写成确定观察。"
)


@dataclass(frozen=True, slots=True)
class RemoteObservationResult:
    draft: ObservationDraft | None = field(default=None, repr=False)
    error_code: str | None = None
    failure_phase: str | None = None
    remote_api_called: bool = False
    provenance: Provenance | None = field(default=None, repr=False)


class _ObservationRemoteAdapter(_VisionAdapter):
    """Preparation only. The terminal's local subtype alone supplies a real wire."""

    def __init__(self, config, photos, *, clock=monotonic):
        super().__init__(config, clock=clock)
        self._photos_ref = weakref.ref(photos)
        self._initial_digest = _photo_digest(photos)
        self._bound_instructions = None

    def _provenance(self, photos):
        return super()._provenance(photos).model_copy(update={
            "prompt_version": PROMPT_VERSION, "validator_version": VALIDATOR_VERSION})

    def create_context(self, photos, request):
        check_observation_input(photos, request)
        context = super().create_context(photos, request)
        self._bound_instructions = self._instructions(context)
        return context

    def _check_binding(self, photos, context):
        _require(photos is self._photos_ref() and photos.is_open
                 and _photo_digest(photos) == self._initial_digest, "PHOTO_SET_INVALID")
        super()._check_binding(photos, context)
        check_observation_input(photos, context.request)
        _require(self._bound_instructions is not None
                 and self._instructions(context) == self._bound_instructions, "REMOTE_NOT_AUTHORIZED")

    def confirmation(self, photos, context):
        from dataclasses import replace
        return replace(super().confirmation(photos, context), purpose=PURPOSE,
            transfer_content="one normalized face PNG; four-region unreviewed observation draft",
            fee_notice="one real request; zero retries; failure may be billed; retention/training unknown")

    def _instructions(self, context):
        system, text = observation_instructions(context)
        system += "真实观察规则：not_visible 或 unable_to_assess 时 description 必须为空字符串，不得给具体外观观察。" + REGION_CALIBRATION
        metadata = context.request.photos[0].model_dump(mode="json")
        return system, text + " 用户声明（不等于独立方向核实）：" + json.dumps(metadata, ensure_ascii=False)

    def _validate_output(self, data, context):
        draft = _parse_draft(data, context.request.photos[0].photo_id)
        _require(all(not r.description.strip() for r in draft.regions
                     if r.visibility in {"not_visible", "unable_to_assess"}), "MODEL_OUTPUT_INVALID")
        return ObservationDraft(draft.photo_id, draft.regions, prompt_version=PROMPT_VERSION)

    def authorize(self, *args, **kwargs):
        raise ProviderError("REMOTE_NOT_AUTHORIZED")

    def _new_transport(self, tls):
        raise ProviderError("REMOTE_NOT_AUTHORIZED")

    def __repr__(self):
        return "_ObservationRemoteAdapter(<restricted>)"


class _ObservationRemoteSession:
    """Own lifetime, never sign a real permission for a normal library caller."""

    def __init__(self, photos, *, config, request, clock=monotonic):
        self._lock = RLock()
        self._clock = clock
        self._photos = photos
        self._used = self._closed = self._confirmed = False
        self._execution = None
        self._adapter = _ObservationRemoteAdapter(config, photos, clock=clock)
        self._context = self._adapter.create_context(photos, request)
        self._source_photos, self._source_context = photos, self._context
        self._snapshot = self._context.model_dump(mode="python")
        self._instructions_snapshot = self._adapter._bound_instructions
        self._preview = self._adapter.confirmation(photos, self._context)

    def _check_preview(self):
        _require(not self._closed, "EXECUTION_CANCELLED")
        _require(self._photos is self._source_photos and self._context is self._source_context,
                 "REMOTE_NOT_AUTHORIZED")
        _require(self._adapter.config.version == self._preview.config_version, "CONFIG_CHANGED")
        _require(self._context.model_dump(mode="python") == self._snapshot, "REMOTE_NOT_AUTHORIZED")
        self._adapter._check_binding(self._photos, self._context)
        _require(self._adapter.confirmation(self._photos, self._context) == self._preview
                 and self._adapter._instructions(self._context) == self._instructions_snapshot,
                 "REMOTE_NOT_AUTHORIZED")

    def execute(self):
        with self._lock:
            _require(self._confirmed, "REMOTE_NOT_AUTHORIZED")
            _require(not self._used, "EXECUTION_USED")
            _require(not self._closed, "EXECUTION_CANCELLED")
            self._used = True
        try:
            result = self._adapter.execute(self._execution)
            return RemoteObservationResult(result.response, result.error_code, result.failure_phase,
                                           result.remote_api_called, result.provenance)
        finally:
            self.close()

    def cancel(self):
        self.close()

    def revoke(self):
        with self._lock:
            if self._execution is not None:
                self._execution.revoke()
            self.close()

    def close(self):
        with self._lock:
            if self._execution is not None:
                self._execution.cancel()
            self._closed = True
            self._source_photos.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return "_ObservationRemoteSession(<restricted>)"

    def __reduce_ex__(self, protocol):
        raise TypeError("OBSERVATION_SESSION_NOT_SERIALIZABLE")


def format_summary(result):
    lines = ["美见四部位真人观察：未审阅草稿；不是可信报告或医学结论；真人准确性未验证",
             "匿名照片：P01；稳定错误码：" + (result.error_code or "none")]
    if result.failure_phase:
        lines.append("脱敏失败阶段：" + result.failure_phase)
    regions = {r.region_code: r for r in result.draft.regions} if result.draft else {}
    for code in PILOT_REGIONS:
        item = regions.get(code)
        lines.append(f"{code}：{item.visibility if item else 'not_evaluated'}；模型候选补角意见："
                     f"{item.additional_view if item else 'unknown'}")
    lines.extend(["not_needed 不构成无需补拍的结论；无结果、不可见或无法判断均不代表正常。",
                  f"本次真实调用：{int(result.remote_api_called)}；最多1次；自动重试0；失败也可能收费。"])
    return "\n".join(lines)


def _screen_text(value, hidden):
    """Conservative screen hygiene, never a claim of semantic/medical safety."""
    text = unicodedata.normalize("NFC", value)
    text = " ".join("".join(c for c in text if not unicodedata.category(c).startswith("C")).split())
    inspected = unicodedata.normalize("NFKC", text)
    compact = "".join(inspected.casefold().split())
    words = "".join(c for c in inspected.casefold() if c.isalnum())
    hidden_words = ["".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())
                    for s in hidden if s]
    if any("".join(unicodedata.normalize("NFKC", s).casefold().split()) in compact for s in hidden if s):
        return "[已隐藏敏感内容]"
    if any(s in words for s in hidden_words if s):
        return "[已隐藏敏感内容]"
    # Only disambiguate known anatomical separators in otherwise Chinese prose.
    # Other separators, file suffixes and explicit path labels remain conservative.
    path_text = inspected.replace("下巴/颏部", "下巴、颏部").replace("鼻头/鼻翼", "鼻头、鼻翼")
    if (not re.fullmatch(r"[\u4e00-\u9fff\s,;!?()，。；！？、（）“”‘’]+", path_text)
            or re.search(r"路径|目录|文件", compact)):
        path_text = inspected
    encoded = "".join(c for c in inspected if c.isalnum() or c in "+/_-=" or ord(c) > 127)
    if re.search(r"data:|file:|https?://|authorization|bearer|api[_ -]?key|[A-Za-z]:[/\\]|\\\\|"
                 r"//|[/\\~][\w.]", path_text, re.IGNORECASE
                 ) or re.search(r"[A-Za-z0-9+/_-]{32,}={0,2}", encoded):
        return "[已隐藏敏感或编码内容]"
    return text[:512]


def _show_draft(draft, config, selected):
    hidden = (config.api_key.get_secret_value(), str(selected), Path(selected).name)
    print("以下文字未经审核/不可作为医学结论；请对照本次照片逐项人工核对，勿据此执行建议。")
    for item in draft.regions:
        print(f"{item.region_code} 外观草稿：" + _screen_text(item.description, hidden))
        print(f"{item.region_code} 无法判断/局限：" + _screen_text(item.uncertainty, hidden))


def _pick_photo():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        return filedialog.askopenfilename(parent=root, title="选择本次已授权的单张面部照片",
            filetypes=[("JPEG / PNG", "*.jpg *.jpeg *.png")]) or None
    finally:
        root.destroy()


def _tty():
    return sys.stdin.isatty() and sys.stdout.isatty()


def _console_real():
    _require(_tty(), "REMOTE_NOT_AUTHORIZED")
    print("美见 V2：单张四部位观察用途；请求模型 DeepSeek-V4.1-Flash，最终中转站/endpoint 将在发送前完整披露。")
    print("中转站与上游可能保存、训练使用或转交照片，政策未知；发送后不能保证撤回。最多1次收费请求，失败也可能计费，无重试。")
    print("只生成未审阅实验草稿，不作医学诊断、病因、治疗或颜值结论；默认不显示或保存模型文字。")
    source = input("来源：1 本人 / 2 已取得本次合法授权的他人；其他输入取消：")
    if source not in {"1", "2"}:
        print("EXECUTION_CANCELLED")
        return 1
    if input("确认被摄者成年、同次单人照片、具备本次处理及第三方外传许可，接受上述风险，并同意读取本地配置用于最终预览，输入 I AGREE：") != "I AGREE":
        print("EXECUTION_CANCELLED")
        return 1
    view = input("声明视角 front/left_oblique/right_oblique/left_profile/right_profile/unknown，回车 unknown：") or "unknown"
    mirror = input("声明镜像 mirrored/not_mirrored/unknown，回车 unknown：") or "unknown"
    if view not in {"front", "left_oblique", "right_oblique", "left_profile", "right_profile", "unknown"} or mirror not in {
            "mirrored", "not_mirrored", "unknown"}:
        print("OBSERVATION_DECLARATION_INVALID")
        return 2
    _require(_tty(), "REMOTE_NOT_AUTHORIZED")
    selected = _pick_photo()
    if not selected:
        print("EXECUTION_CANCELLED")
        return 1
    try:
        _require(_tty(), "REMOTE_NOT_AUTHORIZED")
        with load_selected_photo(selected) as photos:
            config = load_local_config()
            _require(config.model_id == "DeepSeek-V4.1-Flash", "MODEL_CONFIG_INVALID")
            request = AnalysisRequest(schema_version="meijian.vision.v1", requested_regions=list(PILOT_REGIONS),
                photos=[dict(photo_id="P01", declared_view=view, declared_mirror=mirror)],
                declarations=dict(processing_consent=True, transfer_consent=True, adult_confirmed=True,
                    same_person_same_session=True, photo_source="self" if source == "1" else "authorized_subject"))
            with _ObservationRemoteSession(photos, config=config, request=request) as session:
                preview = session._preview
                details = photos.photos[0].metadata
                print(f"服务地址：{preview.endpoint}；模型请求 ID：{preview.model_id}；协议：{preview.protocol}")
                print(f"用途：{preview.purpose}；Prompt：{PROMPT_VERSION}；真实模型 revision：unknown")
                print(f"匿名P01，1张；尺寸：{details.output_size[0]}x{details.output_size[1]}；像素："
                      f"{details.output_size[0] * details.output_size[1]}；最终PNG字节：{len(photos._buffers[0])}")
                print(f"技术质检：{details.technical_quality}；声明视角：{view}；镜像：{mirror}；技术质检不等于人脸可评估。")
                print("第三方留存/训练/转交未知，不保证撤回；本次最多1次真实请求，自动重试0，失败也可能收费。")
                phrase = "OBSERVATION CONFIRM " + secrets.token_hex(16)
                deadline = session._clock() + AUTHORIZATION_TTL_SECONDS
                if input("输入【" + phrase + "】发送；其他输入取消：") != phrase:
                    print("EXECUTION_CANCELLED")
                    return 1
                _require(_tty(), "REMOTE_NOT_AUTHORIZED")
                with session._lock, photos._lock:
                    _require(session._clock() < deadline, "AUTHORIZATION_EXPIRED")
                    session._check_preview()

                    class TerminalObservationAdapter(_ObservationRemoteAdapter):
                        _remote = True

                        def _new_transport(self, tls):
                            return httpx.HTTPTransport(verify=tls, trust_env=False, retries=0,
                                limits=httpx.Limits(max_connections=1, max_keepalive_connections=0))

                    adapter = TerminalObservationAdapter(config, photos, clock=session._clock)
                    adapter._bound_instructions = session._instructions_snapshot
                    _require(adapter.confirmation(photos, session._context) == preview, "REMOTE_NOT_AUTHORIZED")
                    session._execution = _VisionAdapter.authorize(adapter, photos, session._context,
                        processing_approved=True, transfer_approved=True)
                    session._adapter, session._confirmed = adapter, True
                try:
                    result = session.execute()
                except (KeyboardInterrupt, EOFError):
                    result = RemoteObservationResult(error_code="EXECUTION_CANCELLED",
                        remote_api_called=session._execution._remote_api_called,
                        provenance=session._context.provenance.model_copy(deep=True))
                    print(format_summary(result))
                    return 1
                print(format_summary(result))
                if SHOW_DRAFT_ENABLED and _tty():
                    try:
                        show = input("仅本机查看只读预览时输入 SHOW PREVIEW；终端受限文字输入 SHOW DRAFT；其他输入跳过：")
                    except (EOFError, KeyboardInterrupt):
                        show = ""
                    if show == "SHOW PREVIEW" and _tty():
                        try:
                            from .observation_preview_ui import show_observation_preview
                            displayed = show_observation_preview(result, hidden_text=(config.api_key.get_secret_value(),
                                str(selected), Path(selected).name))
                        except (Exception, KeyboardInterrupt):
                            displayed = False
                        if not displayed:
                            print("OBSERVATION_PREVIEW_DISPLAY_FAILED")
                    elif show == "SHOW DRAFT" and result.draft is not None and _tty():
                        _show_draft(result.draft, config, selected)
                return 0 if result.error_code is None else 2
    finally:
        selected = config = request = phrase = result = session = None


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "OBSERVATION_ARGUMENT_INVALID\n")


def main(argv=None):
    parser = _Parser(description="One-shot authorized face observation draft", allow_abbrev=False)
    parser.add_argument("--send-real", action="store_true")
    parser.add_argument("--load-local-config", action="store_true")
    args = parser.parse_args(argv)
    if not (args.send_real and args.load_local_config):
        print("OBSERVATION_REAL_DISABLED")
        return 2
    if not _tty():
        print("OBSERVATION_TTY_REQUIRED")
        return 2
    try:
        return _console_real()
    except (ProviderError, PilotError) as error:
        print("OBSERVATION_REAL_FAILED：" + str(error))
    except (EOFError, KeyboardInterrupt):
        print("EXECUTION_CANCELLED")
        return 1
    except Exception:
        print("OBSERVATION_REAL_FAILED")
    return 2


if __name__ == "__main__":
    # Keep -m results identical to the exact backend types used by the preview.
    from .face_observation_remote import main as run
    raise SystemExit(run())
