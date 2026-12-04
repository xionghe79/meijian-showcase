"""Actual paired pipeline; generated files, fake service and no real network."""

import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from importlib import import_module, util
import json
from pathlib import Path
import pickle
import random
import socket
from threading import Event
from typing import get_args

import httpx
from PIL import Image
import pytest

from meijian_v2 import vision_provider as provider
from meijian_v2.media import PreprocessConfig
from meijian_v2.report_demo import _candidate
from meijian_v2.vision_contract import Declarations, Feature, SUBREGIONS, View
from meijian_v2.vision_validation import permitted_view
from test_face_pilot import cartoon
from test_vision_provider import config, envelope


def api():
    assert util.find_spec("meijian_v2.paired_report_session") is not None, "paired report session missing"
    return import_module("meijian_v2.paired_report_session")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("real network/configuration forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(provider, "load_local_config", forbidden)


@pytest.fixture
def pictures(tmp_path):
    paths = (tmp_path / "PRIVATE-FRONT.png", tmp_path / "PRIVATE-PROFILE.png")
    paths[0].write_bytes(cartoon(size=(320, 256)))
    paths[1].write_bytes(cartoon(size=(400, 300)))
    return paths


def paired_candidate():
    data = _candidate("partial")
    front = data["photos"][0]
    front["region_checks"]["B07"]["visible_subregions"] = ["nasal_root", "nasal_bridge", "nasal_dorsum"]
    front["region_checks"]["B07"]["visibility"] = "complete"
    profile = deepcopy(front)
    profile.update(photo_id="P02", observed_view="left_profile")
    profile["region_checks"] = {code: dict(visibility="none", visible_subregions=[],
        supported_features=[], reason_codes=["missing_view"]) for code in data["regions"]}
    for code, subs in [("B07", ["nasal_root", "nasal_bridge", "nasal_dorsum"]), ("C08", ["chin"])]:
        profile["region_checks"][code] = dict(visibility="complete", visible_subregions=subs,
            supported_features=[dict(subregion=sub, features=["contour", "transition"] +
                (["relative_projection"] if code == "C08" else [])) for sub in subs], reason_codes=[])
        obs = deepcopy(next(o for o in data["observations"] if o["region_code"] == code))
        obs.update(observation_id="SIDE_" + code, feature="contour" if code == "B07" else "relative_projection",
            appearance="flat" if code == "B07" else "anterior", reference=None if code == "B07" else "lower_lip")
        obs["evidence"] = [dict(photo_id="P02", view="left_profile", subregion=obs["subregion"])]
        data["observations"].append(obs)
        data["regions"][code].update(assessment="assessable", limitations=[], retake_requirements=[],
            evidence_photo_ids=["P01", "P02"], observation_ids=["O_" + code, "SIDE_" + code])
    data["photos"].append(profile)
    # Existing left_profile cannot be called an absent angle. These oblique
    # views remain missing and can supply B04 contour/B08 columella evidence.
    for code in ("B04", "B08"):
        data["regions"][code]["retake_requirements"][0]["required_view"] = "left_oblique"
    return data


def paired_wire_candidate(data=None):
    """Test-only v6 fixture from shared legacy examples, not a product fallback."""
    result = deepcopy(paired_candidate() if data is None else data)
    for photo in result['photos']:
        photo.pop('retake_requirements', None)
    for region in result['regions'].values():
        region.pop('limitations', None)
        region.pop('retake_requirements', None)
    return result


def inject_backend_candidate(monkeypatch, data):
    """Fault-inject a backend plan to exercise the unchanged final gates.

    Old retake-validator regressions now test faulty backend generation rather
    than asking the v6 model to own retakes. The strict wire is still exercised.
    """
    from meijian_v2.backend_retake_plan import RetakePlan, RETAKE_RULES_VERSION
    class FixturePlan(RetakePlan):
        def candidate(self, wire):
            return deepcopy(data)
    monkeypatch.setattr(api(), 'generate_retake_plan', lambda candidate, context: FixturePlan(RETAKE_RULES_VERSION, ()))


def prepare(pictures, monkeypatch, *, handler=None, clock=None, candidate=None, **changes):
    module = api()
    calls, options = [], []
    def wire(request):
        calls.append(request)
        return handler(request) if handler else envelope(paired_wire_candidate(candidate))
    def factory(**kwargs):
        options.append(kwargs)
        return httpx.MockTransport(wire)
    monkeypatch.setattr(httpx, "HTTPTransport", factory)
    decl = Declarations(processing_consent=True, transfer_consent=True, adult_confirmed=True,
        same_person_same_session=True, photo_source="self")
    kwargs = dict(declarations=decl, views=("front", "left_profile"), mirrors=("unknown", "not_mirrored"),
        config=config(provider, model_id="DeepSeek-V4.1-Flash")) | changes
    if clock:
        kwargs["clock"] = clock
    session = module._GuiPairedReportSession(pictures, **kwargs)
    return session, calls, options


@pytest.mark.parametrize("case,phase", [
    (httpx.ConnectTimeout, "timeout_connect"),
    (httpx.WriteTimeout, "timeout_write"),
    (httpx.ReadTimeout, "timeout_read"),
    (httpx.PoolTimeout, "timeout_pool"),
    (httpx.TimeoutException, "timeout_transport"),
    ("exchange", "timeout_headers_deadline"),
    ("body", "timeout_body_deadline"),
    ("json", "timeout_json_deadline"),
    ("candidate", "timeout_candidate_deadline"),
    ("validation", "timeout_validation_deadline"),
])
def test_paired_timeout_reports_fixed_phase_without_retry(pictures, monkeypatch, case, phase):
    now = [0.0]
    marker = "PRIVATE-TIMEOUT-DETAIL"

    class DelayedBody(httpx.SyncByteStream):
        def __iter__(self):
            yield envelope(paired_wire_candidate()).content
            now[0] = 31.0

    def wire(_):
        if isinstance(case, type):
            raise case(marker)
        if case == "exchange":
            now[0] = 31.0
        if case == "body":
            return httpx.Response(200, stream=DelayedBody())
        return envelope(paired_wire_candidate())

    if case == "json":
        decode = provider._strict_json

        def decode_late(raw):
            result = decode(raw)
            now[0] = 31.0
            return result

        monkeypatch.setattr(provider, "_strict_json", decode_late)
    adapter = api()._PairedStructuredAdapter
    if case in ("candidate", "validation"):
        name = "_check_candidate_contract" if case == "candidate" else "_validate_output"
        original = getattr(adapter, name)

        def finish_late(self, *args):
            result = original(self, *args)
            now[0] = 31.0
            return result

        monkeypatch.setattr(adapter, name, finish_late)
    session, calls, _ = prepare(pictures, monkeypatch, clock=lambda: now[0], handler=wire)
    try:
        result = session.execute_once(session.challenge)
        assert (result.error_code, result.failure_phase, result.remote_api_called) == ("PROVIDER_TIMEOUT", phase, True)
        report = session.project(result).full_text
        assert f"失败阶段：{phase}" in report and "故障说明：" in report
        assert marker not in report and result.http_status is None
        assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
        assert len(calls) == 1
    finally:
        session.close()


def test_single_attempt_binds_two_images_and_projects_complementary_evidence(pictures, monkeypatch):
    session, calls, options = prepare(pictures, monkeypatch)
    assert calls == options == [] and session.confirmation.photo_count == 2
    assert session.confirmation.purpose == "paired_structured_face_report"
    photos = session._photos
    normalized = [p.read_bytes() for p in photos.photos]
    result = session.execute_once(session.challenge)
    view = session.project(result)
    assert result.status == "partial" and result.error_code is None and result.remote_api_called
    assert [r.assessment for r in view.regions] == ["partial", "assessable", "partial", "assessable"]
    assert "P02" in view.regions[1].text and "左侧面" in view.regions[3].text
    assert "P01" in view.regions[1].text and "relative_projection" not in view.regions[3].text
    assert "相对下唇的可见位置偏前" in view.regions[3].text
    assert all(p["orientation_status"] == "unknown" for p in result.photos)
    assert not photos.is_open and len(calls) == 1
    body = json.loads(calls[0].content)
    content = body["messages"][1]["content"]
    assert [base64.b64decode(p["image_url"]["url"].split(",", 1)[1]) for p in content[1:]] == normalized
    assert "P01" in content[0]["text"] and "P02" in content[0]["text"]
    assert "第1张=P01" in body["messages"][0]["content"] and "第2张=P02" in body["messages"][0]["content"]
    assert result.provenance.prompt_version == "meijian.report.paired.prompt.v8"
    assert options[0]["retries"] == 0 and options[0]["verify"].check_hostname and not options[0]["trust_env"]
    for pid, size in [("P01", (320, 256)), ("P02", (400, 300))]:
        image = session.preview_image(pid)
        assert image.size == size
        image.close()
    session.close()


def test_prompt_view_table_matches_canonical_rules_and_is_bound_to_actual_request(pictures, monkeypatch):
    from meijian_v2 import structured_report_session as single
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        system = session._instructions[0]
        table = json.loads(system.split("允许视角表（仅必要条件）：\n", 1)[1])
        expected = {f"{region}/{sub}/{feature}": [v for v in get_args(View)
            if permitted_view(region, sub, feature, v)]
            for region, subs in SUBREGIONS.items() for sub in sorted(subs) for feature in get_args(Feature)}
        assert table == expected
        for rule in ("每一张证据图都必须分别满足允许视角", "observed_view=unknown不能支撑观察",
                     "集合中有侧面图，不代表正面图可支持侧面属性", "不自动授权左右、可见性或完整覆盖"):
            assert rule in system
        assert single.PROMPT_VERSION == "meijian.report.prompt.v1"
        assert "允许视角表（仅必要条件）" not in single.REPORT_RULES
        result = session.execute_once(session.challenge)
        assert result.error_code is None and len(calls) == 1
        assert json.loads(calls[0].content)["messages"][0]["content"] == system
    finally:
        session.close()


@pytest.mark.parametrize("rules", [
    ("evidence_photo_ids由后端按本部位", "observation_ids引用观察的evidence.photo_id去重并集计算",
     "所有观察必须被所属部位恰好引用一次", "不能靠汇总图号增加观察证据或满足完整覆盖",
     "后端不会新增、删除或改写逐条观察证据"),
    ("no_candidate_returned的observation_ids必须为空", "undetermined的observation_ids和evidence_photo_ids都必须为空",
     "部位不得输出limitations或retake_requirements", "不得在任何reason_codes中使用provider_failure"),
    ("当前后端orientation_status固定unknown，B04/B08不得assessable", "B07需正面全亚单位可见及侧面",
     "C08需正面、侧面及relative_projection能力", "任一照片明确多人或全部照片明确无脸时，observations必须为空"),
    ("declared_view与observed_view均非unknown且不同时，该图不能作为观察证据",
     "不得为了匹配声明而改写observed_view", "face_count=1且face_assessability=single_face"),
])
def test_cross_field_rules_are_explicit_in_actual_paired_request(pictures, monkeypatch, rules):
    session, calls, _ = prepare(pictures, monkeypatch)
    try:
        assert all(rule in session._instructions[0] for rule in rules)
        result = session.execute_once(session.challenge)
        assert result.error_code is None and len(calls) == 1
        sent = json.loads(calls[0].content)["messages"][0]["content"]
        assert all(rule in sent for rule in rules)
    finally:
        session.close()


@pytest.mark.parametrize("change", ["wrong", "expired", "closed", "photo1", "photo2", "order", "view1", "view2",
    "mirror1", "mirror2", "declaration", "config", "prompt", "prompt_version", "purpose"])
def test_any_binding_change_or_absent_confirmation_gives_zero_calls(pictures, monkeypatch, change):
    now = [0.0]
    session, calls, options = prepare(pictures, monkeypatch, clock=lambda: now[0])
    phrase = session.challenge
    if change == "wrong":
        phrase = "wrong"
    elif change == "expired":
        now[0] = 120
    elif change == "closed":
        session.close()
    elif change.startswith("photo"):
        session._photos._buffers[int(change[-1]) - 1][0] ^= 1
    elif change == "order":
        session._photos._buffers.reverse()
    elif change.startswith("view"):
        session._context.request.photos[int(change[-1]) - 1].declared_view = "unknown"
    elif change.startswith("mirror"):
        session._context.request.photos[int(change[-1]) - 1].declared_mirror = "mirrored"
    elif change == "declaration":
        session._context.request.declarations.same_person_same_session = False
    elif change == "config":
        session._adapter.config = replace(session._adapter.config, timeout_seconds=31)
    elif change == "purpose":
        session._confirmation = replace(session.confirmation, purpose="changed")
    elif change == "prompt_version":
        monkeypatch.setattr(api(), "PROMPT_VERSION", "changed")
    else:
        monkeypatch.setattr(api(), "REPORT_RULES", "changed")
    result = session.execute_once(phrase)
    assert result.error_code is not None and not result.remote_api_called and calls == options == []
    session.close()


def test_duplicate_does_not_cancel_first_inflight_request(pictures, monkeypatch):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(paired_wire_candidate())
    session, calls, _ = prepare(pictures, monkeypatch, handler=handler)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(session.execute_once, session.challenge)
        assert entered.wait(5)
        duplicate = session.execute_once(session.challenge)
        release.set()
        result = pending.result(5)
    assert duplicate.error_code == "EXECUTION_USED" and len(calls) == 1
    assert result.error_code is None and session.project(result).status == "partial"
    session.close()


def test_close_at_admission_preserves_call_marker_and_drops_report(pictures, monkeypatch):
    factory_entered, admit, sent, response = Event(), Event(), Event(), Event()
    def handler(request):
        sent.set()
        assert response.wait(5)
        return envelope(paired_wire_candidate())
    session, calls, _ = prepare(pictures, monkeypatch, handler=handler)
    factory = httpx.HTTPTransport
    def paused_factory(**kwargs):
        factory_entered.set()
        assert admit.wait(5)
        return factory(**kwargs)
    monkeypatch.setattr(httpx, "HTTPTransport", paused_factory)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(session.execute_once, session.challenge)
        assert factory_entered.wait(5)
        admit.set()
        assert sent.wait(5)
        session.close()
        response.set()
        result = pending.result(5)
    assert len(calls) == 1 and result.remote_api_called and session.remote_api_called
    assert result.error_code == "EXECUTION_CANCELLED" and not session._thumbnails
    with pytest.raises(ValueError):
        session.project(result)


@pytest.mark.parametrize("kind,code", [("service", "PROVIDER_ERROR"), ("missing", "MODEL_OUTPUT_INVALID"),
    ("bad_evidence", "MODEL_OUTPUT_INVALID"), ("side", "MODEL_OUTPUT_INVALID"),
    ("conflict", "MODEL_OUTPUT_INVALID")])
def test_strict_failure_never_salvages_or_retries(pictures, monkeypatch, kind, code, caplog, capsys):
    data = paired_candidate()
    handler = None
    if kind == "service":
        handler = lambda req: httpx.Response(503, text="PRIVATE-UPSTREAM")
    elif kind == "missing":
        del data["photos"][1]["face_count"]
    elif kind == "bad_evidence":
        data["observations"][-1]["evidence"][0]["photo_id"] = "FOREIGN"
    elif kind == "side":
        data["observations"][0]["side"] = "left"
    elif kind == "conflict":
        other = deepcopy(data["observations"][-1])
        other.update(observation_id="CONFLICT", appearance="posterior")
        data["observations"].append(other)
        data["regions"]["C08"]["observation_ids"].append("CONFLICT")
    session, calls, _ = prepare(pictures, monkeypatch, handler=handler, candidate=data)
    result = session.execute_once(session.challenge)
    view = session.project(result)
    assert view.status == "failed" and view.error_code == code and len(calls) == 1
    assert not session._photos.is_open
    assert all("可见候选：" not in r.text and "补拍：" not in r.text for r in view.regions)
    if kind == "missing":
        assert "missing_field" in view.full_text and "PairedPhotoCandidate.face_count" in view.full_text
    captured = capsys.readouterr()
    assert "PRIVATE" not in view.full_text + caplog.text + captured.out + captured.err
    assert session.execute_once(session.challenge).error_code == "EXECUTION_USED"
    assert len(calls) == 1
    session.close()


@pytest.mark.parametrize("change", ["clone", "request", "response", "diagnostic"])
def test_external_or_mutated_report_cannot_be_published(pictures, monkeypatch, change):
    data = paired_candidate()
    if change == "diagnostic":
        del data["photos"][1]["face_count"]
    session, _, _ = prepare(pictures, monkeypatch, candidate=data)
    result = session.execute_once(session.challenge)
    if change == "clone":
        result = replace(result)
    elif change == "request":
        result._request.photos[1].declared_mirror = "mirrored"
    elif change == "diagnostic":
        object.__setattr__(result.contract_diagnostic, "location", "PRIVATE-MUTATED")
    else:
        result._response.observations[-1].appearance = "posterior"
    with pytest.raises(ValueError, match="STRUCTURED_REPORT_INVALID"):
        session.project(result)
    session.close()


def test_execution_has_no_persistence_and_capability_cannot_be_serialized(pictures, monkeypatch):
    session, calls, _ = prepare(pictures, monkeypatch)
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("execution wrote/reopened a file"))
    monkeypatch.setattr("builtins.open", lambda *a, **kw: pytest.fail("execution file IO"))
    with pytest.raises(TypeError):
        pickle.dumps(session)
    assert "PRIVATE" not in repr(session)
    assert session.execute_once(session.challenge).error_code is None and len(calls) == 1
    session.close()


def test_oversize_is_rejected_before_confirmation_and_clears_loaded_pair(pictures, monkeypatch):
    module = api()
    original = module.load_selected_photos
    loaded, transports = [], []
    def observe(*args, **kwargs):
        photos = original(*args, **kwargs)
        loaded.append(photos)
        return photos
    monkeypatch.setattr(module, "load_selected_photos", observe)
    monkeypatch.setattr(provider, "MAX_REQUEST_BYTES", 100)
    monkeypatch.setattr(provider.base64, "b64encode", lambda *a: pytest.fail("oversize allocated Base64"))
    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kw: transports.append(1))
    with pytest.raises(provider.ProviderError, match="^REQUEST_TOO_LARGE$"):
        prepare(pictures, monkeypatch)
    assert len(loaded) == 1 and not loaded[0].is_open and not loaded[0]._buffers and transports == []


def test_real_sized_pair_requires_explicit_smaller_mode_without_changing_sources(tmp_path, monkeypatch):
    paths = (tmp_path / "NOISE-FRONT.jpg", tmp_path / "NOISE-PROFILE.jpg")
    with Image.frombytes("RGB", (3000, 1000), random.Random(731).randbytes(9_000_000)) as image:
        for path in paths:
            image.save(path, format="JPEG", quality=70)
    original_bytes = [path.read_bytes() for path in paths]
    # Actual two-JPEG -> two-PNG -> Base64 limit, without lowering any production cap.
    with pytest.raises(provider.ProviderError, match="^REQUEST_TOO_LARGE$"):
        prepare(paths, monkeypatch)
    session, calls, _ = prepare(paths, monkeypatch, preprocess_config=PreprocessConfig("max_edge_2048"))
    assert calls == [] and 0 < session.request_bytes <= 16 * 1024 * 1024
    assert [p.output_size for p in session.metadata] == [(2048, 683), (2048, 683)]
    result = session.execute_once(session.challenge)
    assert result.error_code is None and len(calls) == 1
    assert len(calls[0].content) == session.request_bytes
    assert result.provenance.preprocess_version == "meijian.media.v1.max_edge_2048"
    assert [path.read_bytes() for path in paths] == original_bytes
    session.close()
