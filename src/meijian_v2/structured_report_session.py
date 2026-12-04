"""Private GUI-only strict report experiment; no startup IO or public sender."""

from dataclasses import astuple, replace
from io import BytesIO
import secrets
from threading import RLock
from time import monotonic

import httpx
from PIL import Image

from .candidate_diagnostics import BACKEND_PLAN_RULES, COVERAGE_REASONS, EVIDENCE_SUPPORT_REASONS, GRAPH_RULES, REGION_CHECK_RULES
from .face_pilot import PilotReport, _report
from .face_remote import _FaceRemoteAdapter, _FaceRemoteSession
from .structured_report import ReportRegion, StructuredReport, StructuredReportError, build_structured_report
from .strict_report import LABELS_BY_VERSION
from .vision_contract import BackendContext, Declarations
from .vision_provider import (
    AUTHORIZATION_TTL_SECONDS, ERROR_CODES, ExecutionResult, ProviderConfig, ProviderError, _VisionAdapter, _require,
)

PROMPT_VERSION = "meijian.report.prompt.v1"
PROVIDER_FAILURE_LABELS = {
    "http_status": "收到非 200 的 HTTP 响应",
    "http_content_encoding": "响应编码不符合接口约定",
    "http_connect": "建立网络连接失败",
    "http_read": "读取网络响应失败",
    "http_transport": "HTTP 传输或协议失败",
    "http_exchange": "HTTP 请求或响应处理失败，具体环节未知",
    "local_prepare": "本地发送准备失败",
    "local_execution": "本地执行处理失败",
    "local_report": "本地报告转换失败",
}
PROVIDER_TIMEOUT_LABELS = {
    "timeout_connect": "建立连接超时",
    "timeout_write": "写入请求超时",
    "timeout_read": "读取响应超时",
    "timeout_pool": "等待可用连接超时",
    "timeout_transport": "传输超时，具体环节未知",
    "timeout_exchange_deadline": "收取或解析 HTTP 响应时已达到本地总时限",
    "timeout_headers_deadline": "收到 HTTP 响应头时已达到本地总时限",
    "timeout_body_deadline": "读取 HTTP 响应体时已达到本地总时限",
    "timeout_json_deadline": "解析 HTTP 响应 JSON 时已达到本地总时限",
    "timeout_candidate_deadline": "收到 HTTP 响应后，在候选处理阶段已达到本地总时限",
    "timeout_validation_deadline": "证据校验或发布前检查时已达到本地总时限",
}
REPORT_RULES = (
    "你正在生成单张授权照片的四部位结构化候选，不生成医学结论或自由文字报告。"
    "输出严格CandidateData，仅photos、regions、observations；所有四部位必须出现。"
    "photo_id只能使用本次输入图号；不输出status、版本、授权、本地技术质量、坐标或description等额外字段。"
    "逐照片、逐部位、逐子区域填写visible_subregions和supported_features；后者是确实支持观察的属性，不是结论。"
    "观察的evidence非空且每项必须为同图号、同observed_view、同subregion，并由该图supported_features支持。"
    "B04为alar_base/nasolabial_junction，B07为nasal_root/nasal_bridge/nasal_dorsum，"
    "B08为nasal_tip/nasal_ala/columella，C08为chin。"
    "不要把阴影当作凹陷或内部结构证据；shadow只允许darker，不能推断病因、骨量、脂肪或治疗。"
    "单张正面不能判断下巴相对下唇前后；relative_projection仅C08/chin且需清晰left_profile/right_profile，"
    "reference必须lower_lip，appearance为anterior/posterior。"
    "B04 contour/transition需斜侧或侧面，B07 contour/transition需侧面；B08鼻尖/鼻翼需正面，鼻小柱需斜侧/侧面。"
    "非unknown已知视角可报告shadow；C08普通轮廓/衔接只用正面或侧面。"
    "当前后端方向未核验，不输出left/right/bilateral或asymmetry观察；side保留unknown，"
    "中线子区域可用midline，B04与nasal_ala不得midline；未知镜像不猜左右。"
    "一张图不足以覆盖整个部位时用partial或unassessable，不强求assessable。"
    "partial+candidate_observed必须有观察、对应引用并说明缺少范围；无可报告观察用partial/unassessable+undetermined。"
    "partial和unassessable均需非空limitations与retake_requirements；missing_view必须有add_view。"
    "补拍只用固定action_code与有依据的required_view，无法确定视角保留null，不编造观察。"
    "no_candidate_returned仅用于具备完整可评估覆盖证据且显式没有观察，绝不表示正常，不能由缺字段或局部不可见推导。"
    "所有观察uncertainty_codes至少含candidate_only；不确定时如实使用固定限制码。"
    "同图同侧同属性维度的矛盾观察不能并存；不要把圆润/凹凸与病理缺陷混为一谈。"
    "眼镜挡住鼻根不等于挡住鼻基底；只对确实覆盖目标外表面的遮挡作声明。"
    "face_count=1对应single_face，0对应no_face，>=2对应multiple_faces，未知为null/unknown；"
    "无单人脸可用证据时不得输出观察；服务错误不由模型生成。"
)


class _StructuredAdapter(_FaceRemoteAdapter):
    def __init__(self, config, photos, *, clock=monotonic):
        super().__init__(config, photos, clock=clock)
        self._bound_instructions = None

    def _provenance(self, photos):
        return super()._provenance(photos).model_copy(update={"prompt_version": PROMPT_VERSION})

    def _instructions(self, context):
        system, text = super()._instructions(context)
        return system + "\n" + REPORT_RULES, text

    def create_context(self, photos, request):
        context = super().create_context(photos, request)
        self._bound_instructions = self._instructions(context)
        return context

    def _check_binding(self, photos, context):
        super()._check_binding(photos, context)
        _require(self._bound_instructions is not None and self._instructions(context) == self._bound_instructions,
                 "REMOTE_NOT_AUTHORIZED")

    def confirmation(self, photos, context):
        return replace(super().confirmation(photos, context), purpose="single_structured_face_report",
            transfer_content="one normalized face PNG; strict CandidateData and deterministic report",
            fee_notice="one paid attempt; zero retries; failure may be billed; retention/training unknown")


def _signature(report):
    return (report.status, report.error_code, report.config_version, report.data_kind, report.remote_api_called,
        report.failure_phase, report.http_status, report.request_id,
        (report.contract_diagnostic.category, report.contract_diagnostic.location,
         astuple(report.contract_diagnostic.view_context) if report.contract_diagnostic.view_context else None,
         astuple(report.contract_diagnostic.evidence_context) if report.contract_diagnostic.evidence_context else None,
         astuple(report.contract_diagnostic.region_check_context) if report.contract_diagnostic.region_check_context else None,
         astuple(report.contract_diagnostic.retake_context) if report.contract_diagnostic.retake_context else None,
         astuple(report.contract_diagnostic.backend_plan_context) if report.contract_diagnostic.backend_plan_context else None,
         astuple(report.contract_diagnostic.support_context) if report.contract_diagnostic.support_context else None,
         astuple(report.contract_diagnostic.observation_limit) if report.contract_diagnostic.observation_limit else None,
         astuple(report.contract_diagnostic.coverage_context) if report.contract_diagnostic.coverage_context else None)
        if report.contract_diagnostic is not None else None, report.provenance.model_dump(),
        report._request.model_dump() if report._request is not None else None,
        report._response.model_dump() if report._response is not None else None)


class _GuiStructuredReportSession:
    """Trusted local window boundary, not protection against arbitrary local Python."""

    def __init__(self, selected_path, *, declarations, view, mirror, config, clock=monotonic):
        self._lock, self._clock = RLock(), clock
        self._sender = self._thumbnail = self._execution = None
        self._result = self._view = self._signature = None
        self._closed = self._used = self._admitted = False
        _require(type(declarations) is Declarations, "REMOTE_NOT_AUTHORIZED")
        declarations = Declarations.model_validate(declarations)
        _require(type(config) is ProviderConfig and config.model_id == "DeepSeek-V4.1-Flash", "MODEL_CONFIG_INVALID")
        try:
            sender = _FaceRemoteSession(selected_path, config=config, declarations=declarations.model_dump(),
                declared_view=view, declared_mirror=mirror, clock=clock)
            self._sender = sender
            photos = sender._photos
            # Establish the NEW instructions/provenance before any disclosure or approval.
            adapter = _StructuredAdapter(config, photos, clock=clock)
            sender._context = adapter.create_context(photos, sender._context.request)
            sender._adapter = adapter
            sender._preview = adapter.confirmation(photos, sender._context)
            self._context, self._prepared_adapter = sender._context, adapter
            self._snapshot = self._context.model_dump(mode="python")
            self._request_id = self._context.request_id
            self._confirmation = sender._preview
            self._instructions = adapter._bound_instructions
            self.metadata = photos.photos[0].metadata
            self.timeout_seconds = config.timeout_seconds
            self._challenge = "REPORT CONFIRM " + secrets.token_hex(16)
            self._deadline = clock() + AUTHORIZATION_TTL_SECONDS
            with BytesIO(photos.photos[0].read_bytes()) as data, Image.open(data) as image:
                image.thumbnail((900, 900))
                self._thumbnail = image.copy()
        except BaseException:
            self.close()
            raise

    @property
    def confirmation(self):
        return self._confirmation

    @property
    def challenge(self):
        return self._challenge

    @property
    def remote_api_called(self):
        with self._lock:
            return self._execution._remote_api_called if self._execution is not None else self._admitted

    def preview_image(self):
        with self._lock:
            _require(not self._closed and self._thumbnail is not None, "EXECUTION_CANCELLED")
            return self._thumbnail.copy()

    def _failure(self, code, *, failure_phase=None):
        called = self._execution._remote_api_called if self._execution is not None else self._admitted
        # Failure display uses our original backend snapshot, never mutated live metadata.
        # This detached context has no media binding/approval event and cannot send.
        context = BackendContext.model_validate(self._snapshot)
        context._request_id = self._request_id
        result = ExecutionResult(error_code=code, remote_api_called=called, failure_phase=failure_phase,
            config_version=self._confirmation.config_version, provenance=context.provenance.model_copy(deep=True))
        return replace(_report(result, context), data_kind="remote_face_pilot", remote_api_called=called)

    def _build_view(self, report):
        _require(type(report) is PilotReport and report.data_kind == "remote_face_pilot"
            and report.request_id == self._request_id and type(report.remote_api_called) is bool
            and report.config_version == self._confirmation.config_version
            and report.provenance.model_dump() == self._snapshot["provenance"]
            and report._request is not None and report._request.model_dump() == self._snapshot["request"],
            "MODEL_OUTPUT_INVALID")
        if report._response is not None:
            _require(report._response.request_id == self._request_id
                and report._response.provenance == report.provenance
                and report._response.remote_api_called == report.remote_api_called
                and report._response.status == report.status and report.error_code is None,
                "MODEL_OUTPUT_INVALID")
            return build_structured_report(report._response, report._request)
        _require(report.status == "failed" and report.error_code in ERROR_CODES, "MODEL_OUTPUT_INVALID")
        from .observation_preview import FAILURE_PHASES
        phase = report.failure_phase
        _require(phase is None or type(phase) is str, "MODEL_OUTPUT_INVALID")
        provider_label = PROVIDER_FAILURE_LABELS.get(phase) if report.error_code == "PROVIDER_ERROR" else None
        timeout_label = PROVIDER_TIMEOUT_LABELS.get(phase) if report.error_code == "PROVIDER_TIMEOUT" else None
        _require(phase is None or phase in FAILURE_PHASES or provider_label is not None or timeout_label is not None,
            "MODEL_OUTPUT_INVALID")
        status = report.http_status
        _require(status is None or (provider_label is not None and type(status) is int and 100 <= status <= 599
            and ((phase == "http_status" and status != 200) or (phase == "http_content_encoding" and status == 200))),
            "MODEL_OUTPUT_INVALID")
        p = report.provenance
        region_names = LABELS_BY_VERSION[report._request.schema_version]
        count = {4: '四', 6: '六', 7: '七', 9: '九', 10: '十', 11: '十一', 12: '十二', 13: '十三', 14: '十四', 15: '十五', 16: '十六', 18: '十八', 19: '十九', 20: '二十', 21: '二十一', 22: '二十二', 23: '二十三', 24: '二十四', 25: '二十五', 26: '二十六', 27: '二十七', 28: '二十八', 29: '二十九', 30: '三十', 31: '三十一', 32: '三十二', 33: '三十三', 34: '三十四'}[len(region_names)]
        summary = f"本次{count}部位报告未生成；这是执行或协议失败，不是照片不足或正常结论。"
        detail = (f"{summary}\n稳定错误码：{report.error_code}；失败阶段：{report.failure_phase or '无'}；"
            f"真实调用标记：{report.remote_api_called}。\n请先处理固定错误，重新发送须重新确认；不会自动重试。\n"
            f"模型请求标识：{p.requested_model}；实际模型版本：{p.resolved_model_revision or '未知'}；"
            f"提示词：{p.prompt_version}；预处理：{p.preprocess_version}；校验器：{p.validator_version}。")
        if report._request.schema_version != 'meijian.vision.v1':
            detail += f"\n契约版本：{report._request.schema_version}；字典版本：{report._request.dictionary_version}。"
        if provider_label is not None or timeout_label is not None:
            detail += f"\n故障说明：{provider_label or timeout_label}。"
        if status is not None:
            detail += f"\nHTTP 状态：{status}。"
        if report.error_code == "MODEL_OUTPUT_INVALID" and report.failure_phase in {"candidate_contract", "candidate_graph"} \
                and report.contract_diagnostic is not None:
            d = report.contract_diagnostic
            label = "关联规则诊断" if report.failure_phase == "candidate_graph" else "候选契约诊断"
            detail += (f"\n{label}：{d.category}；位置：{d.location or 'unknown'}"
                       "（仅首个失败的白名单诊断，不含原始响应或自由文本）。")
            if d.category == "graph_rule" and d.location in GRAPH_RULES:
                detail += f"\n规则说明：{GRAPH_RULES[d.location]}。"
            if d.location == "complete_coverage" and d.coverage_context is not None:
                coverage = d.coverage_context
                target = f"；目标：{coverage.subregion} / {coverage.feature}" if coverage.subregion else ""
                detail += (f"\n完整覆盖检查：{coverage.region_code}；引用照片：{', '.join(coverage.photo_ids) or '无'}"
                           f"{target}；缺失条件：{COVERAGE_REASONS[coverage.reason]}。")
            if d.observation_limit is not None:
                counts = d.observation_limit
                detail += f"\n观察条数超限，实际 {counts.actual_count} 条，上限 {counts.max_count} 条。"
            if d.backend_plan_context is not None:
                b = d.backend_plan_context
                if b.rule in BACKEND_PLAN_RULES:
                    detail += f"\n补拍规划检查：{b.rule}；部位：{b.region_code}；候选状态：{b.assessment}。"
                    if b.conclusion is not None:
                        detail += (f"\n候选结论码：{b.conclusion}；"
                                   f"候选限制码（照片级与该部位合并）：{', '.join(b.reason_codes) or '无'}。")
                    detail += (f"\n规则说明：{BACKEND_PLAN_RULES[b.rule]}。"
                        "\n以上为固定规划诊断，不是照片事实或已发布观察；不含模型原文。")
            if d.retake_context is not None:
                t = d.retake_context
                validation_rule = getattr(t, "validation_rule", None)
                if validation_rule in GRAPH_RULES:
                    detail += f"\n补拍方案复核失败：{validation_rule}。{GRAPH_RULES[validation_rule]}。"
                source = "部位补拍" if t.scope == "region" else f"逐图补拍（{t.photo_id or '未知图号'}）"
                gaps = ", ".join(f"{sub}/{feature}" for sub, feature in t.missing_targets) or "未记录结构能力缺口"
                detail += (f"\n来源：{source}；部位：{t.region_code}；子区域：{t.subregion or '整个部位'}。"
                    f"\n建议视角：{t.required_view or '未指定'}；动作：{t.action_code}。"
                    f"\n结构能力缺口：{gaps}。"
                    "\n以上为被拒绝补拍项的固定字段，不是已发布观察或照片事实；不包含模型原文。")
            if d.region_check_context is not None:
                c = d.region_check_context
                if c.rule in REGION_CHECK_RULES:
                    label = ("逐图规则" if d.location in {"MentolabialCandidatePhoto", "MouthCornerCandidatePhoto", "PerioralLinesCandidatePhoto", "MarionetteLinesCandidatePhoto", "PericommissuralFullnessCandidatePhoto", "CheekHollowCandidatePhoto", "MalarCreaseCandidatePhoto", "MalarProfileCandidatePhoto", "ForeheadProfileCandidatePhoto", "BrowRidgeCandidatePhoto", "MandibularAngleCandidatePhoto", "PreauricularTransitionCandidatePhoto", "TempleContourCandidatePhoto", "SkinTextureCandidatePhoto", "InnerCCandidatePhoto"}
                             else "可见性规则")
                    detail += (f"\n{label}：{c.rule}；规则说明：{REGION_CHECK_RULES[c.rule]}。"
                        f"\n照片：{c.photo_id or '未知'}；部位：{c.region_code or '未知'}。")
                    if c.rule == 'photo_capability_view_or_feature':
                        detail += (f"\n候选观察视角：{c.observed_view or '未记录'}。"
                            f"\n候选支持属性：{', '.join(c.supported_features) if c.supported_features is not None else '未记录'}。")
                    detail += "\n以上为被拒绝候选的字段一致性诊断，不是已发布观察；不包含模型原文。"
            if d.location == "permitted_view" and d.view_context is not None:
                v = d.view_context
                detail += (f"\n照片：{v.photo_id}；部位：{v.region_code} / {v.subregion}；属性：{v.feature}。"
                    f"\n模型观察视角：{v.observed_view}；允许视角：{', '.join(v.allowed_views) or '无'}。"
                    "\n以上为被拒绝候选的固定代码，不是已发布观察；模型观察视角未经独立核验。")
            if d.location == "evidence_support" and d.support_context is not None:
                s = d.support_context
                detail += (f"\n照片：{s.photo_id}；部位：{s.region_code} / {s.subregion}；属性：{s.feature}。"
                    f"\n证据未通过：{EVIDENCE_SUPPORT_REASONS[s.reason]}。"
                    "\n图号按本次输入顺序匿名映射。以上是被拒绝候选的诊断信息。")
            if d.location == "region_evidence" and d.evidence_context is not None:
                e = d.evidence_context
                detail += (f"\n部位：{e.region_code}；部位汇总图号：{', '.join(e.summary_photo_ids) or '无'}。"
                    f"\n观察证据并集：{', '.join(e.observation_photo_ids) or '无'}（仅本次已绑定图号）。"
                    f"\n汇总少填图号：{', '.join(e.missing_photo_ids) or '无'}；"
                    f"汇总多填图号：{', '.join(e.extra_photo_ids) or '无'}。"
                    f"\n未绑定观察证据图号数：{e.unknown_photo_count}。"
                    "\n图号按本次输入顺序匿名映射；仅显示被拒绝候选的集合差异，不是已发布观察。")
        regions = tuple(ReportRegion(code, name, "not_evaluated", "undetermined", "执行失败，未生成部位观察。")
                        for code, name in region_names.items())
        return StructuredReport("failed", summary, regions, detail, self._request_id, report.error_code,
            report.remote_api_called, notice="未通过报告发布检查；无结果不代表正常；不自动重试。")

    def execute_once(self, typed_challenge):
        sender, claimed = self._sender, False
        try:
            with self._lock:
                _require(not self._used, "EXECUTION_USED")
                _require(not self._closed and sender is not None, "EXECUTION_CANCELLED")
                self._used, claimed = True, True
                _require(type(typed_challenge) is str and typed_challenge == self._challenge, "REMOTE_NOT_AUTHORIZED")
                _require(self._clock() < self._deadline, "AUTHORIZATION_EXPIRED")
                with sender._lock, sender._photos._lock:
                    _require(sender._context is self._context and sender._adapter is self._prepared_adapter,
                             "REMOTE_NOT_AUTHORIZED")
                    _require(sender._context.model_dump() == self._snapshot, "REMOTE_NOT_AUTHORIZED")
                    _require(sender._adapter.config.version == self._confirmation.config_version, "CONFIG_CHANGED")
                    sender._adapter._check_binding(sender._photos, sender._context)
                    _require(sender._adapter.confirmation(sender._photos, sender._context) == self._confirmation,
                             "REMOTE_NOT_AUTHORIZED")

                    class GuiReportAdapter(_StructuredAdapter):
                        _remote = True

                        def _new_transport(self, tls):
                            return httpx.HTTPTransport(verify=tls, trust_env=False, retries=0,
                                limits=httpx.Limits(max_connections=1, max_keepalive_connections=0))

                    adapter = GuiReportAdapter(sender._adapter.config, sender._photos, clock=self._clock)
                    adapter._bound_instructions = self._instructions
                    self._execution = _VisionAdapter.authorize(adapter, sender._photos, sender._context,
                        processing_approved=True, transfer_approved=True)
                    sender._execution, sender._adapter, sender._confirmed = self._execution, adapter, True
            result = sender.execute()
        except ProviderError as error:
            code = str(error)
        except Exception:
            code = "PROVIDER_ERROR"
        else:
            code = None
        if code is not None:
            if claimed and sender is not None:
                sender.close()
            result = self._failure(code)
        with self._lock:
            if self._closed:
                return self._failure("EXECUTION_CANCELLED")
            if claimed:
                self._view = self._build_view(result)
                self._signature = _signature(result)
                self._result = result
        return result

    def project(self, report):
        try:
            with self._lock:
                _require(not self._closed and report is self._result and self._view is not None
                    and _signature(report) == self._signature, "MODEL_OUTPUT_INVALID")
                return self._view
        except Exception:
            pass
        raise StructuredReportError()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            execution = self._execution
            if self._sender is not None:
                self._sender.close()
            if execution is not None:
                # Admission and cancellation use this same lock. Only snapshot
                # after cancellation: a request can be admitted during close().
                with execution._lock:
                    self._admitted = execution._remote_api_called
            if self._thumbnail is not None:
                self._thumbnail.close()
            self._sender = self._thumbnail = self._execution = None
            self._result = self._view = self._signature = None

    def cancel(self):
        self.close()

    def __repr__(self):
        return "_GuiStructuredReportSession(<restricted>)"

    def __reduce_ex__(self, protocol):
        raise TypeError("STRUCTURED_REPORT_SESSION_NOT_SERIALIZABLE")
