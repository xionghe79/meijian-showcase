"""Explicit synthetic report fixture; never visual inference or a provider call."""
from dataclasses import asdict
from secrets import token_urlsafe

from fastapi import APIRouter, Request
from PIL import Image, ImageDraw

from . import local_live_api as live, local_mock_api as memory
from .knowledge_retrieval import _retrieve
from .structured_report import (StructuredReport, StructuredReportError, ReportRegion,
                                ReportObservation, ReportEvidence)

router = APIRouter(prefix='/api/v1/live')
NOTICE = '全部为合成演示，不分析真人照片，不调用外部模型。图号对应程序绘制的示意图；报告为固定样例，不证明视觉识别效果。'


class DemoCore:
    def __init__(self):
        self.result = object()
        self.closed = False
        bridge = ReportObservation('demo-bridge','B07','nasal_bridge','unknown','contour','convex',None,
            (ReportEvidence('P02','left_profile','nasal_bridge'),),('candidate_only',),
            '合成演示：鼻梁候选轮廓使用凸形标签。')
        fold = ReportObservation('demo-fold','NASOLABIAL_FOLD','nasolabial_fold_segment','unknown','crease','visible',None,
            (ReportEvidence('P01','front','nasolabial_fold_segment'),),('candidate_only',),
            '合成演示：鼻唇沟候选使用可见折线标签。')
        regions = (
            ReportRegion('B07','鼻根/鼻梁/鼻背','partial','candidate_observed',bridge.text,(bridge,),('P02',),('assessment_incomplete',)),
            ReportRegion('NASOLABIAL_FOLD','鼻唇沟','partial','candidate_observed',fold.text,(fold,),('P01',),('assessment_incomplete',)),
            ReportRegion('B04','鼻基底','unassessable','undetermined','合成演示：没有该部位的证据，无法评估。',limitations=('missing_view',)),
        )
        self._report = StructuredReport('partial',NOTICE,regions,NOTICE,token_urlsafe(24),None,False,notice=NOTICE)

    def project(self, result):
        if self.closed or result is not self.result:
            raise StructuredReportError()
        return self._report

    def project_explanation(self, result, *, observation_id, release_version=None):
        return _retrieve(self.project(result),'meijian.vision.v28',observation_id,release_version=release_version,allow_demo=True)

    def evidence_image(self, result, *, region_code, observation_id, photo_id):
        report = self.project(result)
        allowed = any(r.code==region_code and any(o.observation_id==observation_id and
            any(e.photo_id==photo_id for e in o.evidence) for o in r.observations) for r in report.regions)
        if not allowed:
            raise StructuredReportError()
        image = Image.new('RGB',(640,420),'#f6f7f0')
        draw = ImageDraw.Draw(image)
        draw.text((25,25),f'{photo_id} - SYNTHETIC DIAGRAM - NOT A PHOTO',fill='#263f37')
        draw.ellipse((180,80,450,340),outline='#325d50',width=4)
        if photo_id=='P02': draw.line([(330,130),(390,200),(350,230),(380,270)],fill='#b08035',width=5)
        else: draw.line([(260,230),(280,275)],fill='#b08035',width=5)
        draw.text((25,385),'Fixed example. No face analysis or external API call.',fill='#263f37')
        return image

    def close(self):
        self.closed = True


@router.post('/demo-sessions')
async def create_demo(request: Request):
    memory.guard(request)
    async for chunk in request.stream():
        if chunk:
            memory.fail(422,'DEMO_INPUT_FORBIDDEN')
    with memory._lock:
        made = live.create(request)
        core = DemoCore()
        output = dict(source='synthetic_demo',diagnostic=None,failure_phase=None,
            provenance=dict(requested_model='none: synthetic fixture',resolved_model_revision=None,
                prompt_version='not_used',preprocess_version='not_used',validator_version='synthetic_report_fixture'),
            report=asdict(core.project(core.result)))
        memory._sessions[made['id']].update(state='succeeded',core=core,actual_result=core.result,report=output,demo=True)
        return dict(made,mode='synthetic_demo',remote_api_called=False)
