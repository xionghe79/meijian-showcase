"""Offline pilot tests: only generated cartoons and temporary single files."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
import io
import json
import os
from pathlib import Path
import pickle
import stat
from threading import Barrier, Event
from types import SimpleNamespace

import httpx
from PIL import Image, ImageDraw, PngImagePlugin
import pytest

from test_vision_provider import config, envelope
from meijian_v2.vision_provider import ProviderError


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("pilot tests must not access network or actual configuration")
    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("meijian_v2.vision_provider.load_local_config", forbidden)


@pytest.fixture
def pilot():
    return import_module("meijian_v2.face_pilot")


def cartoon(fmt="PNG", size=(320, 256)):
    with Image.new("RGB", size, "white") as image, io.BytesIO() as out:
        draw = ImageDraw.Draw(image)
        draw.ellipse((80, 10, 240, 245), fill="orange")
        draw.ellipse((115, 80, 125, 90), fill="black")
        draw.ellipse((195, 80, 205, 90), fill="black")
        draw.line((160, 100, 150, 150, 170, 150), fill="black", width=3)
        info = PngImagePlugin.PngInfo()
        info.add_text("private", "SENSITIVE-METADATA")
        image.save(out, format=fmt, pnginfo=info if fmt == "PNG" else None)
        return out.getvalue()


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "SENSITIVE-SOURCE.png"
    path.write_bytes(cartoon())
    return path


def declarations(**changes):
    return dict(processing_consent=True, transfer_consent=True, adult_confirmed=True,
                same_person_same_session=True, photo_source="authorized_subject") | changes


def candidate(draft):
    value = deepcopy(draft)
    value["photos"][0]["photo_id"] = "P01"
    value["observations"][0]["evidence"][0]["photo_id"] = "P01"
    for region, result in value["regions"].items():
        if region == "B08":
            result["evidence_photo_ids"] = ["P01"]
        else:
            result.update(assessment="unassessable", conclusion="undetermined",
                limitations=["missing_view"], retake_requirements=[dict(region_code=region,
                    subregion=None, required_view="left_profile", action_code="add_view")])
    return value


def session(pilot, photo, draft, *, handler=None, **options):
    provider = import_module("meijian_v2.vision_provider")
    seen = []
    def wire(request):
        seen.append(request)
        return handler(request) if handler else envelope(candidate(draft))
    value = pilot.FacePilotSession(photo, config=config(provider), transport=httpx.MockTransport(wire),
        declarations=declarations(), **options)
    return value, seen


def approve(value, **options):
    return value.authorize(processing_approved=True, transfer_approved=True, **options)


@pytest.mark.parametrize("fmt,suffix", [("PNG", ".png"), ("JPEG", ".jpg"), ("JPEG", ".JPEG")])
def test_reads_only_named_file_rb_and_normalizes_without_writes(pilot, tmp_path, monkeypatch, fmt, suffix):
    path = tmp_path / ("SENSITIVE-SOURCE" + suffix)
    original = cartoon(fmt)
    path.write_bytes(original)
    before = path.stat().st_mtime_ns
    opened = []
    original_open = Path.open
    def open_one(self, mode="r", *args, **kwargs):
        assert self == path and mode == "rb"
        opened.append(mode)
        return original_open(self, mode, *args, **kwargs)
    monkeypatch.setattr(Path, "open", open_one)
    monkeypatch.setattr(Path, "iterdir", lambda *a: pytest.fail("must not scan directories"))
    with pilot.load_selected_photo(path) as photos:
        assert len(photos.photos) == 1 and photos.photos[0].metadata.photo_id == "P01"
        raw = photos.photos[0].read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            assert image.format == "PNG" and image.size == (320, 256)
            assert not image.info and not image.getexif()
        assert str(path) not in repr(photos)
    assert opened == ["rb"] and not photos.is_open
    with original_open(path, "rb") as source:
        assert source.read() == original
    assert path.stat().st_mtime_ns == before


@pytest.mark.parametrize("case,code", [("missing", "PHOTO_READ_FAILED"), ("directory", "PHOTO_READ_FAILED"),
    ("extension", "PHOTO_READ_FAILED"), ("relative", "PHOTO_READ_FAILED"), ("unc", "PHOTO_READ_FAILED"),
    ("corrupt", "MEDIA_PREPROCESS_FAILED"), ("gif", "MEDIA_PREPROCESS_FAILED"),
    ("oversize", "PHOTO_READ_FAILED")])
def test_bad_file_is_bounded_and_error_contains_no_path_or_metadata(pilot, photo, tmp_path, case, code):
    chosen = photo
    if case == "missing":
        chosen = tmp_path / "PRIVATE-MISSING.jpg"
    elif case == "directory":
        chosen = tmp_path
    elif case == "extension":
        chosen = photo.with_suffix(".txt")
    elif case == "relative":
        chosen = "PRIVATE.jpg"
    elif case == "unc":
        chosen = r"\\PRIVATE-SERVER\share\PRIVATE.jpg"
    elif case == "corrupt":
        photo.write_bytes(b"PRIVATE-INVALID-CONTENT")
    elif case == "gif":
        with Image.new("RGB", (320, 256)) as image:
            image.save(photo, format="GIF")
    else:
        with photo.open("wb") as target:
            target.truncate(8 * 1024 * 1024 + 1)
    with pytest.raises(pilot.PilotError, match=f"^{code}$") as caught:
        pilot.load_selected_photo(chosen)
    assert caught.value.__context__ is None
    assert "PRIVATE" not in repr(caught.value) and str(chosen) not in repr(caught.value)


def test_symlink_is_not_followed(pilot, photo, monkeypatch):
    # Simulate the OS result: creating actual Windows symlinks needs privileges.
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == photo)
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("must not follow link"))
    with pytest.raises(pilot.PilotError, match="PHOTO_READ_FAILED"):
        pilot.load_selected_photo(photo)


def test_preserve_does_not_downscale_but_explicit_mode_can(pilot, photo):
    photo.write_bytes(cartoon(size=(2300, 600)))
    from meijian_v2.media import PreprocessConfig
    with pilot.load_selected_photo(photo) as photos:
        assert photos.photos[0].metadata.output_size == (2300, 600)
    with pilot.load_selected_photo(photo, PreprocessConfig("max_edge_2048")) as photos:
        assert photos.photos[0].metadata.output_size[0] == 2048


def test_four_region_wire_and_validated_human_summary(pilot, photo, draft, capsys, caplog):
    value, seen = session(pilot, photo, draft)
    with value:
        preview = value.confirmation
        assert preview.photo_count == 1 and preview.purpose == "face_pilot_mock_only"
        assert "mock" in preview.fee_notice
        approve(value)
        report = value.execute()
    body = json.loads(seen[0].content)
    metadata = json.loads(body["messages"][1]["content"][0]["text"])
    assert metadata["requested_regions"] == ["B04", "B07", "B08", "C08"]
    assert metadata["photos"] == [dict(photo_id="P01", declared_view="unknown", declared_mirror="unknown")]
    assert "CandidateData" in body["messages"][0]["content"]
    assert report.photo_id == "P01" and report.observed_view == "front"
    assert report.data_kind == "offline_mock" and report.remote_api_called is False
    assert report.status == "partial" and report.error_code is None
    assert set(report.regions) == {"B04", "B07", "B08", "C08"}
    nose = report.regions["B08"]
    assert nose["assessment"] == "partial" and nose["evidence_photo_ids"] == ["P01"]
    assert nose["observations"][0]["appearance"] == "rounded"
    assert nose["observations"][0]["evidence"][0]["photo_id"] == "P01"
    assert report.regions["B07"]["limitations"] == ["missing_view"]
    summary = pilot.format_summary(report)
    assert all(label in summary for label in ("鼻基底", "鼻梁", "鼻头鼻翼", "下巴", "P01", "front"))
    assert "证据：P01" in summary and "无法判断原因：缺少所需视角（missing_view）" in summary
    assert "候选观察：鼻尖" in summary
    assert "Mock" in summary and "未验证" in summary
    assert report.provenance.resolved_model_revision is None
    assert report.config_version == preview.config_version
    assert not value._photos.is_open and len(seen) == 1
    terminal = capsys.readouterr()
    for forbidden in (str(photo), photo.name, "SENSITIVE-METADATA", "data:image", "observation_id"):
        assert forbidden not in summary + repr(report) + terminal.out + terminal.err + caplog.text


@pytest.mark.parametrize("bad", ["front_bridge", "chin_projection", "view_conflict", "unknown_view",
    "left_side", "foreign_photo", "medical", "treatment", "missing_region", "model_status"])
def test_invalid_view_evidence_or_medical_output_is_rejected(pilot, photo, draft, bad):
    answer = candidate(draft)
    options = {}
    obs = answer["observations"][0]
    if bad in {"front_bridge", "chin_projection"}:
        region = "B07" if bad == "front_bridge" else "C08"
        sub = "nasal_bridge" if region == "B07" else "chin"
        answer["regions"][region] = answer["regions"]["B08"]
        answer["regions"][region]["retake_requirements"][0]["region_code"] = region
        answer["regions"]["B08"] = candidate(draft)["regions"]["B07"]
        answer["regions"]["B08"]["retake_requirements"][0]["region_code"] = "B08"
        obs.update(region_code=region, subregion=sub)
        obs["evidence"][0]["subregion"] = sub
        if region == "C08":
            obs.update(feature="relative_projection", appearance="posterior", reference="lower_lip")
        answer["photos"][0]["region_checks"][region] = dict(visibility="partial",
            visible_subregions=[sub], supported_features=[dict(subregion=sub, features=[obs["feature"]])],
            reason_codes=["missing_view"])
    elif bad == "view_conflict":
        options["declared_view"] = "left_profile"
    elif bad == "unknown_view":
        answer["photos"][0]["observed_view"] = "unknown"
        obs["evidence"][0]["view"] = "unknown"
    elif bad == "left_side":
        obs.update(subregion="nasal_ala", side="left")
        obs["evidence"][0]["subregion"] = "nasal_ala"
    elif bad == "foreign_photo":
        obs["evidence"][0]["photo_id"] = "PRIVATE-PHOTO"
    elif bad in {"medical", "treatment"}:
        obs["diagnosis" if bad == "medical" else "treatment"] = "PRIVATE-RAW-RESPONSE"
    elif bad == "missing_region":
        del answer["regions"]["C08"]
    else:
        answer["status"] = "completed"
    value, seen = session(pilot, photo, draft, handler=lambda request: envelope(answer), **options)
    with value:
        approve(value)
        report = value.execute()
    assert report.error_code == "MODEL_OUTPUT_INVALID" and report.status == "failed"
    assert all(not r["observations"] for r in report.regions.values())
    assert "PRIVATE" not in pilot.format_summary(report) + repr(report)
    assert len(seen) == 1


@pytest.mark.parametrize("field,value", [("processing_consent", False), ("adult_confirmed", False),
    ("photo_source", "unknown"), ("same_person_same_session", False), ("transfer_consent", False)])
def test_missing_subject_declarations_zero_reads_and_calls(pilot, photo, monkeypatch, field, value):
    provider = import_module("meijian_v2.vision_provider")
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("must refuse before read"))
    with pytest.raises(provider.ProviderError, match="REMOTE_NOT_AUTHORIZED"):
        pilot.FacePilotSession(photo, config=config(provider),
            transport=httpx.MockTransport(lambda r: pytest.fail("must not call")),
            declarations=declarations(**{field: value}))


@pytest.mark.parametrize("transport", [None, "real", True])
def test_transport_rejected_before_read(pilot, photo, monkeypatch, transport):
    provider = import_module("meijian_v2.vision_provider")
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("must refuse before read"))
    wire = httpx.HTTPTransport() if transport == "real" else transport
    try:
        with pytest.raises(provider.ProviderError, match="OFFLINE_TRANSPORT_REQUIRED"):
            pilot.FacePilotSession(photo, config=config(provider), transport=wire, declarations=declarations())
    finally:
        if isinstance(wire, httpx.HTTPTransport):
            wire.close()


def test_unapproved_and_foreign_geometry_permits_cannot_execute(pilot, photo, draft):
    from meijian_v2 import probe
    value, seen = session(pilot, photo, draft)
    with value:
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            value.execute()
        assert probe.prepare_probe(run_mock=True).probe_status == "visual_passed"
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            value.execute()
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            value.authorize(processing_approved=True, transfer_approved=False)
        assert not seen
        approve(value)
        assert value.execute().error_code is None
        with pytest.raises(ProviderError, match="EXECUTION_USED"):
            value.execute()
    assert len(seen) == 1


@pytest.mark.parametrize("action,code", [("cancel", "EXECUTION_CANCELLED"), ("revoke", "AUTHORIZATION_REVOKED"),
    ("expire", "AUTHORIZATION_EXPIRED"), ("config", "CONFIG_CHANGED"), ("bytes", "PHOTO_SET_INVALID")])
def test_authorization_gates_prevent_calls(pilot, photo, draft, action, code):
    now = [0.0]
    value, seen = session(pilot, photo, draft, clock=lambda: now[0])
    with value:
        approve(value)
        if action in {"cancel", "revoke"}:
            getattr(value, action)()
        elif action == "expire":
            now[0] = 121.0
        elif action == "config":
            from dataclasses import replace
            value._adapter.config = replace(value._adapter.config, model_id="changed")
        else:
            value._photos._buffers[0][0] ^= 1
        report = value.execute()
        assert report.error_code == code
        with pytest.raises(ProviderError, match="AUTHORIZATION_ALREADY_ISSUED"):
            approve(value)
    assert not seen


@pytest.mark.parametrize("kind,code", [("timeout", "PROVIDER_TIMEOUT"), ("http", "PROVIDER_ERROR"),
    ("json", "MODEL_OUTPUT_INVALID"), ("truncated", "RESPONSE_TRUNCATED")])
def test_failure_consumes_once_and_redacts_raw_content(pilot, photo, draft, kind, code):
    def handler(request):
        if kind == "timeout":
            raise httpx.ReadTimeout("PRIVATE-RAW-RESPONSE")
        if kind == "http":
            return httpx.Response(500, text="PRIVATE-RAW-RESPONSE")
        if kind == "truncated":
            return envelope(candidate(draft), finish="length")
        return httpx.Response(200, text="PRIVATE-RAW-RESPONSE")
    value, seen = session(pilot, photo, draft, handler=handler)
    with value:
        approve(value)
        report = value.execute()
        assert report.error_code == code
        assert "PRIVATE" not in repr(report) + pilot.format_summary(report)
        with pytest.raises(ProviderError, match="AUTHORIZATION_ALREADY_ISSUED"):
            approve(value)
    assert len(seen) == 1 and not value._photos.is_open


def test_parallel_approval_issues_once(pilot, photo, draft):
    value, seen = session(pilot, photo, draft)
    barrier = Barrier(2)
    def do_approve():
        barrier.wait()
        try:
            approve(value)
            return "issued"
        except Exception as error:
            return str(error)
    with value, ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: do_approve(), range(2)))
        assert sorted(results) == ["AUTHORIZATION_ALREADY_ISSUED", "issued"]
        assert value.execute().error_code is None
    assert len(seen) == 1


def test_late_cancel_discards_response_and_concurrent_execute_is_blocked(pilot, photo, draft):
    entered, release = Event(), Event()
    def handler(request):
        entered.set()
        assert release.wait(5)
        return envelope(candidate(draft))
    value, seen = session(pilot, photo, draft, handler=handler)
    with value, ThreadPoolExecutor(1) as pool:
        approve(value)
        future = pool.submit(value.execute)
        assert entered.wait(5)
        try:
            with pytest.raises(ProviderError, match="EXECUTION_USED"):
                value.execute()
            value.cancel()
        finally:
            release.set()
        report = future.result(5)
        assert report.error_code == "EXECUTION_CANCELLED"
        assert not report.regions["B08"]["observations"]
    assert len(seen) == 1


def test_request_budget_refuses_without_call_or_resolution_change(pilot, photo, draft, monkeypatch):
    monkeypatch.setattr("meijian_v2.vision_provider.MAX_REQUEST_BYTES", 100)
    value, seen = session(pilot, photo, draft)
    with value:
        approve(value)
        assert value.execute().error_code == "REQUEST_TOO_LARGE"
    assert not seen


def test_session_repr_pickle_and_runtime_writes_are_safe(pilot, photo, draft, monkeypatch):
    value, seen = session(pilot, photo, draft)
    def forbidden(*a, **kw):
        pytest.fail("must not persist evaluation records or payloads")
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr("builtins.open", forbidden)
    with value:
        assert str(photo) not in repr(value)
        with pytest.raises(TypeError):
            pickle.dumps(value)
        approve(value)
        assert value.execute().error_code is None


@pytest.mark.parametrize("region,sub,feature,appearance,view", [
    ("B04", "alar_base", "shadow", "darker", "left_oblique"),
    ("B07", "nasal_bridge", "contour", "flat", "left_profile"),
    ("B08", "nasal_tip", "contour", "rounded", "front"),
    ("C08", "chin", "relative_projection", "posterior", "left_profile"),
])
def test_valid_supported_observation_for_each_region(pilot, photo, draft, region, sub, feature, appearance, view):
    answer = candidate(draft)
    for code, result in answer["regions"].items():
        result.update(assessment="unassessable", conclusion="undetermined", observation_ids=[],
            evidence_photo_ids=[], limitations=["missing_view"], retake_requirements=[dict(
                region_code=code, subregion=None, required_view=None, action_code="add_view")])
    answer["regions"][region].update(assessment="partial", conclusion="candidate_observed",
        observation_ids=["O1"], evidence_photo_ids=["P01"])
    answer["photos"][0]["observed_view"] = view
    answer["photos"][0]["region_checks"][region] = dict(visibility="partial", visible_subregions=[sub],
        supported_features=[dict(subregion=sub, features=[feature])], reason_codes=["missing_view"])
    answer["observations"][0].update(region_code=region, subregion=sub, feature=feature,
        appearance=appearance, side="unknown" if region == "B04" else "midline",
        reference="lower_lip" if feature == "relative_projection" else None,
        evidence=[dict(photo_id="P01", view=view, subregion=sub)])
    value, seen = session(pilot, photo, draft, handler=lambda r: envelope(answer), declared_view=view)
    with value:
        approve(value)
        report = value.execute()
    assert report.error_code is None and report.observed_view == view
    assert report.regions[region]["observations"][0]["feature"] == feature
    assert len(seen) == 1


def test_unknown_view_can_explicitly_refuse_all_observations(pilot, photo, draft):
    answer = candidate(draft)
    answer["observations"] = []
    answer["photos"][0]["observed_view"] = "unknown"
    for code in answer["regions"]:
        answer["regions"][code].update(assessment="unassessable", conclusion="undetermined",
            observation_ids=[], evidence_photo_ids=[], limitations=["orientation_unknown"],
            retake_requirements=[dict(region_code=code, subregion=None, required_view="front",
                                     action_code="confirm_orientation")])
    value, seen = session(pilot, photo, draft, handler=lambda r: envelope(answer))
    with value:
        approve(value)
        report = value.execute()
    assert report.status == "needs_input" and report.observed_view == "unknown"
    assert all(r["conclusion"] == "undetermined" for r in report.regions.values())


def test_decoder_pixel_limit_is_reused(pilot, photo, monkeypatch):
    monkeypatch.setattr("meijian_v2.media.MAX_PIXELS", 100)
    with pytest.raises(pilot.PilotError, match="MEDIA_PREPROCESS_FAILED"):
        pilot.load_selected_photo(photo)


def test_exif_orientation_is_applied_then_removed(pilot, photo):
    with Image.new("RGB", (300, 400), "orange") as image:
        exif = Image.Exif()
        exif[274] = 6
        exif[315] = "SENSITIVE-METADATA"
        image.save(photo, format="JPEG", exif=exif)
    with pilot.load_selected_photo(photo) as photos:
        assert photos.photos[0].metadata.output_size == (400, 300)
        with Image.open(io.BytesIO(photos.photos[0].read_bytes())) as image:
            assert not image.info and not image.getexif()


def test_invalid_config_is_rejected_before_read(pilot, photo, monkeypatch):
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("must refuse before read"))
    with pytest.raises(ProviderError, match="MODEL_NOT_CONFIGURED"):
        pilot.FacePilotSession(photo, config=None, transport=httpx.MockTransport(lambda r: None),
            declarations=declarations())


def test_geometry_execution_is_not_owned_by_face_adapter(pilot, photo, draft):
    from meijian_v2 import probe
    value, seen = session(pilot, photo, draft)
    geometry = probe._GeometryProbeAdapter(value._adapter.config,
        transport=httpx.MockTransport(lambda r: pytest.fail("foreign permit must not send")))
    with value:
        context = geometry.create_context(value._photos, probe._probe_request())
        foreign = geometry.authorize(value._photos, context,
            processing_approved=True, transfer_approved=True)
        assert value._adapter.execute(foreign).error_code == "REMOTE_NOT_AUTHORIZED"
        assert not seen
        approve(value)
        assert value.execute().error_code is None
    assert len(seen) == 1


def test_fresh_session_needs_new_approval_even_for_same_file(pilot, photo, draft):
    first, calls1 = session(pilot, photo, draft)
    with first:
        approve(first)
        assert first.execute().error_code is None
        with pytest.raises(ProviderError, match="AUTHORIZATION_ALREADY_ISSUED"):
            approve(first)
    second, calls2 = session(pilot, photo, draft)
    with second:
        with pytest.raises(ProviderError, match="REMOTE_NOT_AUTHORIZED"):
            second.execute()
        assert not calls2 and second.confirmation.photo_set_id != first.confirmation.photo_set_id
        approve(second)
        assert second.execute().error_code is None
    assert len(calls1) == len(calls2) == 1


def test_late_read_error_is_sanitized_without_exception_chain(pilot, photo, monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("PRIVATE-PATH-AND-ERROR")
    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(pilot.PilotError, match="^PHOTO_READ_FAILED$") as caught:
        pilot.load_selected_photo(photo)
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert "PRIVATE" not in repr(caught.value)


def test_file_growth_is_read_with_hard_cap_and_rejected(pilot, photo, monkeypatch):
    real_open = Path.open
    reads = []
    class GrowingFile:
        def __enter__(self):
            self.source = real_open(photo, "rb")
            return self
        def __exit__(self, *args):
            self.source.close()
        def fileno(self):
            return self.source.fileno()
        def read(self, size):
            reads.append(size)
            return b"x" * size
    monkeypatch.setattr(Path, "open", lambda self, mode: GrowingFile())
    with pytest.raises(pilot.PilotError, match="PHOTO_READ_FAILED"):
        pilot.load_selected_photo(photo)
    assert reads == [8 * 1024 * 1024 + 1]


def changed_stat(info, **changes):
    return SimpleNamespace(**({name: getattr(info, name) for name in dir(info)
                              if name.startswith("st_")} | changes))


def test_p2_1_opened_file_must_match_checked_identity_before_read(pilot, photo, tmp_path, monkeypatch):
    other = tmp_path / "OTHER.png"
    other.write_bytes(photo.read_bytes())
    real_open = Path.open
    opened, reads = [], []
    @contextmanager
    def substituted(self, mode):
        with real_open(other, mode) as source:
            opened.append(source)
            yield SimpleNamespace(fileno=source.fileno,
                read=lambda size: reads.append(size) or source.read(size))
    monkeypatch.setattr(Path, "open", substituted)
    with pytest.raises(pilot.PilotError, match="^PHOTO_READ_FAILED$"):
        pilot.load_selected_photo(photo)
    assert not reads and len(opened) == 1 and opened[0].closed


@pytest.mark.parametrize("component", ["file", "parent"])
def test_p2_1_reparse_components_rejected_before_open(pilot, photo, monkeypatch, component):
    real_stat = Path.stat
    blocked = photo if component == "file" else photo.parent
    def reparse(self, *args, **kwargs):
        info = real_stat(self, *args, **kwargs)
        return changed_stat(info, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT) if self == blocked else info
    monkeypatch.setattr(Path, "stat", reparse)
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("must not open reparse component"))
    with pytest.raises(pilot.PilotError, match="^PHOTO_READ_FAILED$"):
        pilot.load_selected_photo(photo)


@pytest.mark.parametrize("change", ["nonregular", "reparse"])
def test_p2_1_opened_object_must_be_regular_and_not_reparse(pilot, photo, monkeypatch, change):
    real_fstat = os.fstat
    def altered(fd):
        info = real_fstat(fd)
        return changed_stat(info, **({"st_mode": stat.S_IFDIR} if change == "nonregular"
            else {"st_file_attributes": stat.FILE_ATTRIBUTE_REPARSE_POINT}))
    monkeypatch.setattr(os, "fstat", altered)
    with pytest.raises(pilot.PilotError, match="^PHOTO_READ_FAILED$"):
        pilot.load_selected_photo(photo)


@pytest.mark.parametrize("field", ["st_ino", "st_dev", "st_size", "st_mtime_ns", "st_ctime_ns"])
def test_p2_1_handle_changes_during_read_are_rejected(pilot, photo, monkeypatch, field):
    real_fstat = os.fstat
    checks = []
    def changing(fd):
        info = real_fstat(fd)
        checks.append(info)
        return changed_stat(info, **{field: getattr(info, field) + 1}) if len(checks) > 1 else info
    monkeypatch.setattr(os, "fstat", changing)
    with pytest.raises(pilot.PilotError, match="^PHOTO_READ_FAILED$"):
        pilot.load_selected_photo(photo)
    assert len(checks) >= 2


@pytest.mark.parametrize("mutation", ["grow", "same_size_rewrite"])
def test_p2_1_real_file_mutation_during_read_is_rejected(pilot, photo, monkeypatch, mutation):
    real_open = Path.open
    stamp = photo.stat().st_mtime_ns
    opened = []
    @contextmanager
    def changing(self, mode):
        with real_open(self, mode) as source:
            opened.append(source)
            def read(size):
                data = source.read(size)
                with real_open(self, "ab" if mutation == "grow" else "r+b") as writer:
                    writer.write(b"X")
                os.utime(self, ns=(stamp, stamp + 2_000_000_000))
                return data
            yield SimpleNamespace(fileno=source.fileno, read=read)
    monkeypatch.setattr(Path, "open", changing)
    with pytest.raises(pilot.PilotError, match="^PHOTO_READ_FAILED$"):
        pilot.load_selected_photo(photo)
    assert len(opened) == 1 and opened[0].closed


def test_p2_1_path_replacement_during_read_is_rejected(pilot, photo, monkeypatch):
    real_stat, real_open = Path.stat, Path.open
    read_done = [False]
    def replaced(self, *args, **kwargs):
        info = real_stat(self, *args, **kwargs)
        return changed_stat(info, st_ino=info.st_ino + 1) if self == photo and read_done[0] else info
    @contextmanager
    def reading(self, mode):
        with real_open(self, mode) as source:
            def read(size):
                data = source.read(size)
                read_done[0] = True
                return data
            yield SimpleNamespace(fileno=source.fileno, read=read)
    monkeypatch.setattr(Path, "stat", replaced)
    monkeypatch.setattr(Path, "open", reading)
    with pytest.raises(pilot.PilotError, match="^PHOTO_READ_FAILED$"):
        pilot.load_selected_photo(photo)


def test_p2_1_windows_final_target_mismatch_rejected_before_read(pilot, photo, monkeypatch):
    import ctypes
    real_open = Path.open
    reads = []
    @contextmanager
    def reading(self, mode):
        with real_open(self, mode) as source:
            yield SimpleNamespace(fileno=source.fileno,
                read=lambda size: reads.append(size) or source.read(size))
    class FinalPath:
        def __call__(self, handle, buffer, size, flags):
            buffer.value = "\\\\?\\D:\\DIFFERENT-TARGET.png"
            return len(buffer.value)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k:
        SimpleNamespace(GetFinalPathNameByHandleW=FinalPath()))
    monkeypatch.setattr(Path, "open", reading)
    with pytest.raises(pilot.PilotError, match="^PHOTO_READ_FAILED$"):
        pilot.load_selected_photo(photo)
    assert not reads


def test_p2_1_unchanged_regular_file_uses_one_handle(pilot, photo, monkeypatch):
    real_open = Path.open
    opened = []
    def opening(self, mode):
        source = real_open(self, mode)
        opened.append(source)
        return source
    monkeypatch.setattr(Path, "open", opening)
    with pilot.load_selected_photo(photo) as photos:
        assert photos.photos[0].metadata.technical_quality == "accepted"
    assert len(opened) == 1 and opened[0].closed


@pytest.mark.parametrize("stage", ["create_context", "confirmation"])
@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, SystemExit])
def test_p2_2_constructor_failure_closes_every_loaded_photo(pilot, photo, monkeypatch, stage, error_type):
    from meijian_v2.media import load_photos
    photos = load_photos([cartoon(), cartoon(), cartoon()])
    buffers = list(photos._buffers)
    failure = error_type("interrupted initialization")
    monkeypatch.setattr(pilot, "load_selected_photo", lambda *a: photos)
    real_create = pilot.OfflineVisionAdapter.create_context
    if stage == "confirmation":
        def create(adapter, loaded, request):
            # Exercise cleanup of a real multi-photo owner without changing the public API.
            request.photos.extend(request.photos[0].model_copy(update={"photo_id": pid})
                                  for pid in ("P02", "P03"))
            return real_create(adapter, loaded, request)
        monkeypatch.setattr(pilot.OfflineVisionAdapter, "create_context", create)
    def fail(*args):
        raise failure
    monkeypatch.setattr(pilot.OfflineVisionAdapter, stage, fail)
    provider = import_module("meijian_v2.vision_provider")
    try:
        with pytest.raises(error_type) as caught:
            pilot.FacePilotSession(photo, config=config(provider),
                transport=httpx.MockTransport(lambda r: pytest.fail("must not call")),
                declarations=declarations())
        assert caught.value is failure
        assert not photos.is_open and not photos._buffers
        assert len(buffers) == 3 and all(not buffer for buffer in buffers)
    finally:
        photos.close()


@pytest.mark.parametrize("fail_at", [2, 3])
@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, SystemExit])
def test_p2_2_mid_batch_load_failure_closes_all_previous_resources(pilot, photo, monkeypatch, fail_at, error_type):
    from meijian_v2 import media
    real_init, real_prepare = media.MemoryPhotoSet.__init__, media._prepare
    batches, buffers = [], []
    calls = [0]
    failure = error_type("interrupted loading")
    def capture(self, *args):
        real_init(self, *args)
        batches.append(self)
    def prepare(*args):
        calls[0] += 1
        if calls[0] == fail_at:
            raise failure
        metadata, buffer = real_prepare(*args)
        buffers.append(buffer)
        return metadata, buffer
    monkeypatch.setattr(media.MemoryPhotoSet, "__init__", capture)
    monkeypatch.setattr(media, "_prepare", prepare)
    monkeypatch.setattr(pilot, "load_selected_photo", lambda *a:
        media.load_photos([cartoon(), cartoon(), cartoon()]))
    provider = import_module("meijian_v2.vision_provider")
    expected = media.MediaError if error_type is ValueError else error_type
    with pytest.raises(expected) as caught:
        pilot.FacePilotSession(photo, config=config(provider),
            transport=httpx.MockTransport(lambda r: pytest.fail("must not call")),
            declarations=declarations())
    if error_type is not ValueError:
        assert caught.value is failure
    assert len(batches) == 1 and not batches[0].is_open and not batches[0]._buffers
    assert len(buffers) == fail_at - 1 and all(not buffer for buffer in buffers)


@pytest.mark.parametrize("edge,quality,reasons", [
    (64, "limited", ["low_resolution"]), (320, "accepted", [])])
def test_p2_3_summary_preserves_real_local_quality(pilot, photo, draft, edge, quality, reasons):
    photo.write_bytes(cartoon(size=(edge, edge)))
    value, seen = session(pilot, photo, draft)
    with value:
        approve(value)
        report = value.execute()
    check = report.photos[0]
    assert check["photo_id"] == "P01" and check["technical_quality"] == quality
    assert check["quality_reasons"] == reasons
    summary = pilot.format_summary(report)
    quality_text = "技术质量受限（limited）" if quality == "limited" else "通过已实现的技术检查（accepted）"
    assert "技术质量：" + quality_text in summary
    assert "质量限制：" + ("分辨率偏低（low_resolution）" if reasons else "未记录") in summary
    assert check["face_count"] == 1 and check["face_assessability"] == "single_face"
    assert "人脸数：1；人脸可评估状态：单人脸（single_face，模型候选）" in summary
    assert check["region_checks"]["B07"]["reason_codes"] == ["missing_view"]
    assert "逐图部位 B07" in summary and "missing_view" in summary
    assert report.regions["B08"]["evidence_photo_ids"] == ["P01"] and len(seen) == 1


@pytest.mark.parametrize("mirror", ["mirrored", "not_mirrored", "unknown"])
def test_p2_3_summary_preserves_mirror_without_inventing_orientation(pilot, photo, draft, mirror):
    value, _ = session(pilot, photo, draft, declared_view="front", declared_mirror=mirror)
    with value:
        approve(value)
        report = value.execute()
    check = report.photos[0]
    assert check["declared_mirror"] == mirror and check["orientation_status"] == "unknown"
    assert check["declared_view"] == "front" and check["observed_view"] == "front"
    summary = pilot.format_summary(report)
    mirror_text = {"mirrored": "已镜像", "not_mirrored": "未镜像", "unknown": "未知"}[mirror]
    assert f"声明镜像：{mirror_text}（{mirror}）；方向状态：未知（unknown）" in summary


@pytest.mark.parametrize("orientation", ["confirmed", "conflict"])
def test_p2_3_summary_preserves_validated_orientation(pilot, context, draft, orientation):
    from meijian_v2.vision_validation import validate_candidate
    context.photo_checks[0].orientation_status = orientation
    if orientation == "conflict":
        draft["observations"] = []
        draft["regions"]["B08"].update(assessment="unassessable", conclusion="undetermined",
            observation_ids=[], evidence_photo_ids=[], limitations=["orientation_unknown"])
    response = validate_candidate(draft, context)
    report = pilot._report(SimpleNamespace(response=response, error_code=None), context)
    assert report.photos[0]["orientation_status"] == orientation
    orientation_text = "按声明确认（非独立核验）" if orientation == "confirmed" else "方向冲突"
    assert f"方向状态：{orientation_text}（{orientation}）" in pilot.format_summary(report)


def test_p2_3_multiple_photo_summary_binds_checks_by_anonymous_id(pilot, draft):
    from meijian_v2.media import load_photos
    from meijian_v2.vision_contract import AnalysisRequest
    provider = import_module("meijian_v2.vision_provider")
    answer = candidate(draft)
    second = deepcopy(answer["photos"][0])
    second.update(photo_id="P02", face_count=0, face_assessability="no_face",
        observed_view="left_profile", reason_codes=["no_face"], retake_requirements=[dict(
            region_code="B08", subregion=None, required_view="front", action_code="single_person")])
    for check in second["region_checks"].values():
        check.update(visibility="none", visible_subregions=[], supported_features=[], reason_codes=["no_face"])
    answer["photos"].insert(0, second)  # Candidate order differs from input order.
    adapter = provider.OfflineVisionAdapter(config(provider),
        transport=httpx.MockTransport(lambda r: envelope(answer)))
    with load_photos([cartoon(size=(320, 320)), cartoon(size=(64, 64))]) as photos:
        request = AnalysisRequest(schema_version="meijian.vision.v1", requested_regions=list(pilot.REGIONS),
            declarations=declarations(), photos=[dict(photo_id="P01", declared_view="front", declared_mirror="mirrored"),
                dict(photo_id="P02", declared_view="left_profile", declared_mirror="not_mirrored")])
        context = adapter.create_context(photos, request)
        execution = adapter.authorize(photos, context, processing_approved=True, transfer_approved=True)
        result = adapter.execute(execution)
        assert result.error_code is None
        report = pilot._report(result, context)
    assert report.photo_id == "P01" and report.observed_view == "front"
    first, second = report.photos
    assert (first["photo_id"], first["technical_quality"], first["declared_mirror"]) == ("P01", "accepted", "mirrored")
    assert (second["photo_id"], second["technical_quality"], second["face_assessability"]) == ("P02", "limited", "no_face")
    lines = pilot.format_summary(report).splitlines()
    first_line = next(line for line in lines if line.startswith("匿名照片：P01；"))
    second_line = next(line for line in lines if line.startswith("匿名照片：P02；"))
    assert "技术质量：通过已实现的技术检查（accepted）" in first_line and "声明镜像：已镜像（mirrored）" in first_line
    assert "技术质量：技术质量受限（limited）" in second_line and "逐图限制：未检测到人脸（模型候选）（no_face）" in second_line
    assert "single_person" in pilot.format_summary(report)
    assert report.regions["B08"]["evidence_photo_ids"] == ["P01"]


def test_p2_3_summary_excludes_source_metadata_bytes_key_and_raw_reply(pilot, photo, draft, caplog, capsys):
    with Image.new("RGB", (320, 320), "orange") as image:
        exif = Image.Exif()
        exif[274], exif[315] = 6, "PRIVATE-EXIF-ARTIST"
        image.save(photo, format="JPEG", exif=exif)
    value, seen = session(pilot, photo, draft)
    with value:
        approve(value)
        report = value.execute()
    summary = pilot.format_summary(report)
    assert report.photos[0]["technical_quality"] == "accepted"
    safe = summary + repr(report) + json.dumps(report.photos) + caplog.text + str(capsys.readouterr())
    for secret in (str(photo), photo.name, "PRIVATE-EXIF-ARTIST", "SENSITIVE-METADATA",
                   "sk-private", "data:image", "base64", "iVBORw0KGgo", "Exif", '"observations":'):
        assert secret not in safe
    assert seen[0].content.decode() not in safe and str(seen[0].headers["authorization"]) not in safe


def test_p2_3_failed_execution_keeps_local_quality_and_unknown_model_checks(pilot, photo, draft):
    photo.write_bytes(cartoon(size=(64, 64)))
    value, _ = session(pilot, photo, draft, handler=lambda r: httpx.Response(500, text="PRIVATE-RAW"))
    with value:
        approve(value)
        report = value.execute()
    check = report.photos[0]
    assert check["technical_quality"] == "limited" and check["quality_reasons"] == ["low_resolution"]
    assert check["face_count"] is None and check["face_assessability"] == "unknown"
    assert check["observed_view"] == "unknown" and not check["region_checks"]
    assert all(region["assessment"] == "not_evaluated" for region in report.regions.values())
    summary = pilot.format_summary(report)
    assert "人脸数：未知（unknown）" in summary and "PRIVATE-RAW" not in summary
