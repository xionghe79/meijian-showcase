"""Fixed in-memory synthetic samples. No file/config inputs or real transport."""

from io import BytesIO
import json

import httpx
from PIL import Image, ImageDraw

from .face_pilot import REGIONS, _report
from .media import load_photos
from .vision_contract import AnalysisRequest
from .vision_provider import OfflineVisionAdapter, ProviderConfig

SAMPLES = {"partial": "正面合成示意图 · 局部候选",
    "needs_input": "低细节合成示意图 · 无法评估",
    "invalid": "正面合成示意图 · 模拟非法证据",
    "failed": "正面合成示意图 · 模拟服务失败"}


class ReportDemoError(ValueError):
    def __init__(self):
        super().__init__("REPORT_DEMO_INVALID")


def _image(low_detail):
    with Image.new("RGB", (360, 360), "#f1f5f9") as image, BytesIO() as out:
        draw = ImageDraw.Draw(image)
        draw.ellipse((78, 24, 282, 334), fill="#f2d7bd", outline="#78685b", width=3)
        draw.arc((111, 114, 151, 136), 180, 350, fill="#78685b", width=3)
        draw.arc((209, 114, 249, 136), 190, 360, fill="#78685b", width=3)
        draw.line((180, 136, 165, 206, 191, 206), fill="#78685b", width=3)
        draw.arc((146, 245, 214, 270), 0, 180, fill="#78685b", width=3)
        if low_detail:
            image.thumbnail((64, 64))
        image.save(out, format="PNG")
        return out.getvalue()


def _candidate(sample):
    # Fixed Mock claims, not image recognition or a source of human accuracy data.
    specs = {"B04": ("alar_base", "shadow", "darker", "unknown"),
        "B07": ("nasal_bridge", "shadow", "darker", "midline"),
        "B08": ("nasal_tip", "contour", "rounded", "midline"),
        "C08": ("chin", "contour", "rounded", "midline")}
    limited = sample == "needs_input"
    checks, regions, observations = {}, {}, []
    for code, (subregion, feature, appearance, side) in specs.items():
        reason = "low_detail" if limited else "missing_view"
        checks[code] = dict(visibility="unknown" if limited else "partial",
            visible_subregions=[] if limited else [subregion],
            supported_features=[] if limited else [dict(subregion=subregion, features=[feature])],
            reason_codes=[reason])
        oid = "O_" + code
        regions[code] = dict(assessment="unassessable" if limited else "partial",
            conclusion="undetermined" if limited else "candidate_observed",
            observation_ids=[] if limited else [oid], evidence_photo_ids=[] if limited else ["P01"],
            limitations=[reason], retake_requirements=[dict(region_code=code, subregion=None,
                required_view=None if limited else "left_profile",
                action_code="increase_detail" if limited else "add_view")])
        if not limited:
            observations.append(dict(observation_id=oid, region_code=code, subregion=subregion,
                side=side, feature=feature, appearance=appearance, reference=None,
                evidence=[dict(photo_id="P01", view="front", subregion=subregion)],
                uncertainty_codes=["candidate_only"]))
    if sample == "invalid":
        observations[0]["evidence"][0]["photo_id"] = "FOREIGN"
    return dict(photos=[dict(photo_id="P01", face_count=1, face_assessability="single_face",
        observed_view="front", region_checks=checks, reason_codes=[], retake_requirements=[])],
        regions=regions, observations=observations)


class SyntheticReportSession:
    """One explicit confirmation and one Mock execution for one generated photo."""

    def __init__(self, sample):
        self._photos = self._context = self._adapter = None
        if type(sample) is not str or sample not in SAMPLES:
            raise ReportDemoError()
        try:
            self._photos = load_photos([_image(sample == "needs_input")])
            def wire(request):
                if sample == "failed":
                    return httpx.Response(503)
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(_candidate(sample))}}]})
            self._adapter = OfflineVisionAdapter(ProviderConfig(endpoint="https://mock.invalid/report",
                api_key="synthetic-only", model_id="synthetic-mock"), transport=httpx.MockTransport(wire))
            request = AnalysisRequest(schema_version="meijian.vision.v1", requested_regions=list(REGIONS),
                photos=[dict(photo_id="P01", declared_view="front", declared_mirror="unknown")],
                declarations=dict(processing_consent=True, transfer_consent=True, adult_confirmed=True,
                    same_person_same_session=True, photo_source="self"))
            self._context = self._adapter.create_context(self._photos, request)
            return
        except Exception:
            self.close()
        except BaseException:
            self.close()
            raise
        raise ReportDemoError()

    @property
    def photo(self):
        if self._photos is None:
            raise ReportDemoError()
        return self._photos.photos[0]

    def analyze(self, *, confirmed):
        try:
            if confirmed is not True or self._photos is None:
                raise ReportDemoError()
            execution = self._adapter.authorize(self._photos, self._context,
                processing_approved=True, transfer_approved=True)
            return _report(self._adapter.execute(execution), self._context)
        except Exception:
            pass
        finally:
            self.close()
        raise ReportDemoError()

    def close(self):
        if self._photos is not None:
            self._photos.close()
        self._photos = self._context = self._adapter = None
