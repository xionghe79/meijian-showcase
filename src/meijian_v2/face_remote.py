"""V2-02D: one explicitly selected face photograph, one confirmed remote attempt.

This module has no startup/config/file/network side effects. The only public CLI
requires an interactive terminal and uses a local file picker, never a path flag.
The general OfflineVisionAdapter remains incapable of real HTTP.
"""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import secrets
import sys
from threading import RLock
from time import monotonic
import weakref

import httpx

from .face_pilot import REGIONS, _report, format_summary, load_selected_photo, PilotError
from .vision_contract import AnalysisRequest, CandidateData
from .vision_provider import (
    AUTHORIZATION_TTL_SECONDS, ProviderConfig, ProviderError, _VisionAdapter,
    _photo_digest, _require, load_local_config,
)
from .vision_validation import parse


class _FaceRemoteAdapter(_VisionAdapter):
    """Single-photo preparation only; no real wire or approval authority."""

    def __init__(self, config, photos, *, clock=monotonic):
        super().__init__(config, clock=clock)
        self._photos_ref = weakref.ref(photos)
        self._initial_digest = _photo_digest(photos)

    def _check_binding(self, photos, context):
        _require(photos is self._photos_ref() and photos.is_open
                 and len(photos.photos) == 1
                 and _photo_digest(photos) == self._initial_digest, "PHOTO_SET_INVALID")
        super()._check_binding(photos, context)

    def _check_candidate_contract(self, data):
        # Canonical fields AND internal semantic/cross-field invariants.
        parse(CandidateData, data)

    def confirmation(self, photos, context):
        return replace(super().confirmation(photos, context),
            purpose="single_authorized_face_photo_experiment",
            transfer_content="one explicitly selected normalized face PNG and bounded visual instructions",
            fee_notice="one real request, no retries; failure may be billed; third-party retention/training policy unverified")

    def authorize(self, *args, **kwargs):
        raise ProviderError("REMOTE_NOT_AUTHORIZED")

    def _new_transport(self, tls):
        raise ProviderError("REMOTE_NOT_AUTHORIZED")

    def __repr__(self):
        return "_FaceRemoteAdapter(<restricted>)"


class _FaceRemoteSession:
    """Preparation/lifetime only; ordinary callers cannot approve real sending.

    The terminal workflow owns real capability creation and never returns it.
    This constrains application paths, not arbitrary local code execution.
    """

    def __init__(self, selected_path, *, config, declarations,
                 declared_view="unknown", declared_mirror="unknown",
                 preprocess_config=None, clock=monotonic):
        self._lock = RLock()
        self._used = False
        self._closed = False
        self._confirmed = False
        self._execution = None
        self._photos = None
        self._clock = clock
        try:
            with ExitStack() as resources:
                _require(type(config) is ProviderConfig, "MODEL_NOT_CONFIGURED")
                request = parse(AnalysisRequest, dict(schema_version="meijian.vision.v1",
                    requested_regions=list(REGIONS), photos=[dict(photo_id="P01",
                        declared_view=declared_view, declared_mirror=declared_mirror)],
                    declarations=declarations))
                approval = request.declarations
                _require(approval.processing_consent and approval.transfer_consent
                    and approval.adult_confirmed and approval.same_person_same_session
                    and approval.photo_source in {"self", "authorized_subject"},
                    "REMOTE_NOT_AUTHORIZED")
                self._photos = resources.enter_context(
                    load_selected_photo(selected_path, preprocess_config))
                self._adapter = _FaceRemoteAdapter(config, self._photos, clock=clock)
                self._context = self._adapter.create_context(self._photos, request)
                self._preview = self._adapter.confirmation(self._photos, self._context)
                # Successful initialization transfers photo ownership to close().
                resources.pop_all()
        finally:
            selected_path = declarations = config = preprocess_config = None

    @property
    def preview(self):
        return self._preview

    @property
    def photo_details(self):
        # Only anonymous safe metadata, no pathname/filename or original EXIF.
        photo = self._photos.photos[0].metadata
        return {"photo_id": photo.photo_id, "pixels": photo.output_size,
                "normalized_png_bytes": len(self._photos._buffers[0]),
                "technical_quality": photo.technical_quality}

    def execute(self):
        with self._lock:
            _require(not self._closed, "EXECUTION_CANCELLED")
            _require(self._confirmed, "REMOTE_NOT_AUTHORIZED")
            _require(not self._used, "EXECUTION_USED")
            self._used = True
        try:
            result = self._adapter.execute(self._execution)
            report = _report(result, self._context)
            return replace(report, data_kind="remote_face_pilot",
                           remote_api_called=result.remote_api_called)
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
            if self._photos is not None:
                self._photos.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __repr__(self):
        return "_FaceRemoteSession(<opaque>)"

    def __reduce_ex__(self, protocol):
        raise TypeError("FACE_REMOTE_NOT_SERIALIZABLE")


def _pick_photo():
    """Windows local file dialog; path never appears in argv or stdout."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        return filedialog.askopenfilename(parent=root, title="选择已授权的单张面部照片",
            filetypes=[("JPEG / PNG", "*.jpg *.jpeg *.png")]) or None
    finally:
        root.destroy()


def _console_real(config):
    """Only application authority: complete terminal flow, no supplied callbacks.

    The real adapter exists only here after the final human input. No importable
    signer/real adapter, reusable module token, or exposed session phrase is an
    application authorization source. Tests must explicitly patch IO boundaries.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("FACE_TTY_REQUIRED")
        return 2

    read, write = input, print

    write("美见 V2 真人单图实验：默认不会自动发送；本次最多一次真实收费调用。")
    write("数据将经指定中转站发送给上游。对方是否保存、用于训练或如何删除尚未核实；本地不保存图片不代表第三方不保存。")
    write("本程序不提供医学诊断、治疗方案或颜值评分；模型观察仅作实验候选。")
    write("只有你有权使用并外传该照片、确认被摄者为成年人且接受以上风险时才继续。")
    source = read("照片来源：输入 1（本人）或 2（已取得本次授权的他人）；其他输入取消：")
    if source not in {"1", "2"}:
        write("EXECUTION_CANCELLED")
        return 1
    attested = read("已核对本次照片的处理和第三方外传授权并接受未知留存风险，输入 I AGREE 继续：")
    if attested != "I AGREE":
        write("EXECUTION_CANCELLED")
        return 1
    declared_view = read("声明照片视角（front/left_oblique/right_oblique/left_profile/right_profile/unknown），直接回车=unknown：") or "unknown"
    declared_mirror = read("声明是否镜像（mirrored/not_mirrored/unknown），直接回车=unknown：") or "unknown"
    if declared_view not in {"front", "left_oblique", "right_oblique",
                             "left_profile", "right_profile", "unknown"} or declared_mirror not in {
                             "mirrored", "not_mirrored", "unknown"}:
        write("FACE_DECLARATION_INVALID")
        return 2
    write("将打开本地文件选择窗口，路径不会显示在终端或作为命令行参数。")
    selected = _pick_photo()
    if not selected:
        write("EXECUTION_CANCELLED")
        return 1
    declarations = dict(processing_consent=True, transfer_consent=True,
        adult_confirmed=True, same_person_same_session=True,
        photo_source="self" if source == "1" else "authorized_subject")
    try:
        with _FaceRemoteSession(selected, config=config, declarations=declarations,
                 declared_view=declared_view, declared_mirror=declared_mirror) as session:
            preview, details = session.preview, session.photo_details
            write("即将真实发送：")
            write(f"服务地址：{preview.endpoint}")
            write(f"模型请求 ID：{preview.model_id}；协议：{preview.protocol}")
            write(f"用途：{preview.purpose}；照片数：{preview.photo_count}；匿名编号：{details['photo_id']}")
            write(f"图片尺寸：{details['pixels'][0]}x{details['pixels'][1]}；规范化 PNG 字节：{details['normalized_png_bytes']}")
            write("本次真实请求上限：1；自动重试：0；实际费用未知，失败也可能收费。")
            write("上游和中转站的图片留存、训练、删除政策未核实，请自行承担此风险。")
            write("只有输入本次随机确认短语才会发送。")
            phrase = "FACE CONFIRM " + secrets.token_hex(8)
            deadline = session._clock() + AUTHORIZATION_TTL_SECONDS
            reply = read("输入【" + phrase + "】继续，其他输入取消：")
            if reply != phrase:
                write("EXECUTION_CANCELLED")
                return 1
            _require(sys.stdin.isatty() and sys.stdout.isatty(), "REMOTE_NOT_AUTHORIZED")
            with session._lock, session._photos._lock:
                _require(not session._closed, "EXECUTION_CANCELLED")
                _require(session._clock() < deadline, "AUTHORIZATION_EXPIRED")
                _require(session._adapter.config.version == preview.config_version, "CONFIG_CHANGED")
                session._adapter._check_binding(session._photos, session._context)

                class TerminalFaceAdapter(_FaceRemoteAdapter):
                    _remote = True

                    def _new_transport(self, tls):
                        return httpx.HTTPTransport(verify=tls, trust_env=False, retries=0,
                            limits=httpx.Limits(max_connections=1, max_keepalive_connections=0))

                adapter = TerminalFaceAdapter(config, session._photos, clock=session._clock)
                _require(adapter.confirmation(session._photos, session._context) == preview,
                         "REMOTE_NOT_AUTHORIZED")
                session._execution = _VisionAdapter.authorize(adapter,
                    session._photos, session._context,
                    processing_approved=True, transfer_approved=True)
                session._adapter = adapter
                session._confirmed = True
            report = session.execute()
            write(format_summary(report))
            return 0 if report.error_code is None else 2
    except (ProviderError, PilotError) as error:
        write("FACE_REAL_FAILED：" + str(error))
        return 2
    finally:
        selected = declarations = reply = phrase = None


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "FACE_ARGUMENT_INVALID\n")


def main(argv=None):
    parser = _Parser(description="One-shot authorized face-photo experiment", allow_abbrev=False)
    parser.add_argument("--send-real", action="store_true")
    parser.add_argument("--load-local-config", action="store_true")
    args = parser.parse_args(argv)
    if not (args.send_real and args.load_local_config):
        print("FACE_REAL_DISABLED：必须同时指定 --send-real --load-local-config")
        return 2
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("FACE_TTY_REQUIRED")
        return 2
    try:
        config = load_local_config()
        return _console_real(config)
    except (ProviderError, PilotError) as error:
        print("FACE_REAL_FAILED：" + str(error))
        return 2
    except (KeyboardInterrupt, EOFError):
        print("EXECUTION_CANCELLED")
        return 1
    except Exception:
        print("FACE_REAL_FAILED")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
