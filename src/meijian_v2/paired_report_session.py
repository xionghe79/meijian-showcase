"""Private two-photo GUI experiment; one confirmation, one bounded request."""

from dataclasses import asdict, astuple, replace
from io import BytesIO
import json
import secrets
from threading import RLock
from time import monotonic
from typing import get_args
import weakref

import httpx
from PIL import Image

from .face_pilot import _report, load_selected_photos
from .media import PreprocessConfig, load_photos
from .candidate_diagnostics import capture_retake_failure, collect_candidate_diagnostic
from . import (
    brow_region, brow_tail_region, eye_shape_regions, forehead_region, glabella_region, jawline_region, lateral_canthus_region,
    mentolabial_region, midface_regions, mouth_corner_region, oral_regions, tear_trough_region, under_eye_region,
    marionette_lines_region, pericommissural_fullness_region, cheek_hollow_region, malar_crease_region, malar_profile_region, forehead_profile_region, brow_ridge_region, mandibular_angle_region, preauricular_transition_region, temple_contour_region, skin_texture_region, inner_c_region, perioral_lines_region, upper_lid_region,
)
from .backend_retake_plan import (
    PAIRED_CONTRACTS, RETAKE_RULES_VERSION, generate_retake_plan,
    limit_b07_profile_only_assessment, prepare_mentolabial_candidate,
)
from .paired_retake_validation import validate_paired_retakes
from .paired_guidance import build_paired_guidance
from .structured_report_session import _GuiStructuredReportSession, _signature, REPORT_RULES as SINGLE_REPORT_RULES
from .structured_report import StructuredReportError
from .vision_contract import Declarations, Feature, Reason, SUBREGIONS, Uncertainty, VISION_CONTRACTS
from .vision_provider import (
    AUTHORIZATION_TTL_SECONDS, ProviderConfig, ProviderError, _VisionAdapter, _photo_digest, _require,
)
from .vision_validation import ContractValidationError, allowed_views, check, parse

PROMPT_VERSION = "meijian.report.paired.prompt.v8"
REPORT_RULES = SINGLE_REPORT_RULES.replace("单张授权照片", "同一人同次拍摄的两张授权照片").replace(
    "一张图不足以覆盖整个部位时", "两张图有效证据的并集不足以覆盖整个部位时").replace(
    "同图同侧同属性维度", "同侧同属性维度") + (
    "输入图片顺序固定：第1张=P01，第2张=P02；逐图保留证据，不把正面声明套用到侧面。"
    "逐图每个region_checks项还须满足以下四条字段联动规则："
    "supported_features中每个subregion必须出现在同项visible_subregions中；"
    "visibility为none或unknown时，visible_subregions和supported_features必须都为空；"
    "visibility为complete或partial时，visible_subregions必须非空；"
    "visibility不是complete时，reason_codes必须非空，填写本图该部位实际受限原因。"
    "不要为了满足这些规则虚报可见性、支持属性或原因；无法判断时用unknown、空可见/支持列表和有依据的原因。"
    "正面和近90度侧面仅为拍摄目标，实际视角仍须如实填写，未知保留unknown。"
    "同人同次来自用户声明，不宣称独立核验身份。"
    "完整覆盖必须由本次可用证据并集支持；当前后端orientation_status固定unknown，B04/B08不得assessable。"
    "同侧/参照/维度且视角可比的互斥候选不能并存；不可比视角的不同外观必须双方均标perspective_sensitive。"
    "relative_projection的左右profile也可比，anterior/posterior不能靠不确定标记同时保留。"
    "不能为通过校验编造、隐藏或改写观察；证据不足允许无结论。"
    "每条观察的每一张证据图都必须分别满足允许视角，不能只检查其中一张。"
    "集合中有侧面图，不代表正面图可支持侧面属性；可见某子区域不代表可判断该区域的所有属性。"
    "用户declared_view=unknown合法；模型须如实填写observed_view，observed_view=unknown不能支撑观察。"
    "观察证据要求face_count=1且face_assessability=single_face，局部可见且supported_features支持当前属性；"
    "declared_view与observed_view均非unknown且不同时，该图不能作为观察证据；不得为了匹配声明而改写observed_view。"
    "先按各图实际可见性和视角形成有依据的候选；证据不足用受限状态和补拍，不为覆盖四部位编造结果。"
    "photos必须恰含P01/P02各一次；四部位本次都已请求，不得使用not_requested。"
    "observation_id必须唯一，不能换ID重复同一语义观察；所有观察必须被所属部位恰好引用一次，"
    "observation_ids必须引用存在且region_code相同的观察，不跨部位、不游离、不重复引用。"
    "对于candidate_observed，部位evidence_photo_ids由后端按本部位observation_ids引用观察的evidence.photo_id去重并集计算；"
    "该冗余字段可填空列表，填写时只允许本次输入图号；不能靠汇总图号增加观察证据或满足完整覆盖。"
    "每条观察的evidence及所属observation_ids必须如实准确填写，后端不会新增、删除或改写逐条观察证据。"
    "例如观察A仅用P01、观察B仅用P02，后端汇总为[P01,P02]；"
    "若所有被引用观察都仅用P02，后端汇总为[P02]。这只是集合规则示例，不是本次照片观察。"
    "部位assessment/conclusion仅可为assessable/candidate_observed、partial/candidate_observed、"
    "assessable/no_candidate_returned、partial/undetermined、unassessable/undetermined。"
    "candidate_observed必须有非空观察引用及证据；no_candidate_returned的observation_ids必须为空，"
    "但evidence_photo_ids须非空且每张可用、支持该部位属性，并满足完整覆盖；这不表示正常。"
    "undetermined的observation_ids和evidence_photo_ids都必须为空；"
    "partial/undetermined仍须有可用照片显示该部位的子区域，否则用unassessable/undetermined。"
    "所有partial/unassessable均须非空limitations和retake_requirements；"
    "部位retake_requirements的region_code必须等于所属部位，missing_view必须配add_view。"
    "不得在任何reason_codes或limitations中使用provider_failure，服务失败仅由后端处理。"
    "assessable要求引用证据对全部子区域提供符合视角的contour及transition能力；"
    "B07需正面全亚单位可见及侧面逐亚单位contour/transition能力；"
    "C08需正面、侧面及relative_projection能力，不可用观察数量替代覆盖证据。"
    "任一照片明确多人或全部照片明确无脸时，observations必须为空，四部位均为unassessable/undetermined并提供补拍。"
    "无可用单人脸证据也不得输出观察；最终status始终由后端推导，不要输出status或error字段。"
    "请在输出前核对引用、证据集合及状态的一致性；不能通过编造观察、猜测视角或虚报能力满足这些要求。"
)

# v8 derives observed evidence summaries and keeps the incomplete-assessment policy.
# output instructions must not leak from the single-photo/v5 prompt.
for _old in (
    "partial和unassessable均需非空limitations与retake_requirements；missing_view必须有add_view。",
    "补拍只用固定action_code与有依据的required_view，无法确定视角保留null，不编造观察。",
    "所有partial/unassessable均须非空limitations和retake_requirements；",
    "部位retake_requirements的region_code必须等于所属部位，missing_view必须配add_view。",
):
    REPORT_RULES = REPORT_RULES.replace(_old, "")
REPORT_RULES = REPORT_RULES.replace("输出严格CandidateData", "输出严格PairedCandidate").replace(
    "并提供补拍。", "。").replace("证据不足用受限状态和补拍", "证据不足用受限状态").replace(
    "不得在任何reason_codes或limitations中使用provider_failure", "不得在任何reason_codes中使用provider_failure")
REPORT_RULES += (
    "本协议只输出照片可见候选、观察、部位状态和引用。照片不得输出retake_requirements；"
    "部位不得输出limitations或retake_requirements。这些字段仅由后端按能力缺口生成。"
    "partial不自动表示需要补拍；全组能力充分但候选评估仍未完成时，保留实际状态和引用，后端不会凑补拍或升级为完整。"
    "没有观察且未明确返回空候选时仍用undetermined，不等于正常。"
    "assessment_incomplete仅由后端确定，不得出现在照片或region_checks的reason_codes中。"
    f"后端补拍规则版本：{RETAKE_RULES_VERSION}。"
    "下表只列视角必要条件，不自动授权左右、可见性或完整覆盖，仍须满足全部其他规则。"
    "\n允许视角表（仅必要条件）：\n"
) + json.dumps({f"{r}/{s}/{f}": allowed_views(r, s, f)
    for r, subs in SUBREGIONS.items() for s in sorted(subs) for f in get_args(Feature)},
    ensure_ascii=True, separators=(",", ":"))


ORAL_REPORT_RULES = REPORT_RULES.replace("四部位", "六部位").replace(
    "输出严格PairedCandidate", "输出严格OralPairedCandidate").replace(
    RETAKE_RULES_VERSION, oral_regions.RULES_VERSION).replace(
    "assessable要求引用证据对全部子区域提供符合视角的contour及transition能力；",
    "原四部位assessable要求引用证据对全部子区域提供符合视角的contour及transition能力；") + (
    "\n人中仅观察中央沟形，阴影或看不清不能当作凹形或较平。唇红仅观察上、下唇红中央外缘，"
    "排除口角、闭合线、颏唇沟。新部位只允许实际正面图支撑 contour，方向只能 midline 或 unknown。"
    "每个新子区只要求 contour；唇红仅一处有支持时保留 partial。两图及顶层部位均须恰含六键。"
    "不判断长度、比例、饱满度、柔润度。妆容、反光、表情或遮挡影响辨认时保留局限。"
    "新部位允许外观如下："
) + json.dumps(dict(oral_regions.ORAL_REGIONS), ensure_ascii=False, separators=(",", ":"))

JAWLINE_REPORT_RULES = ORAL_REPORT_RULES.replace("六部位", "七部位").replace("六键", "七键").replace(
    "OralPairedCandidate", "JawlinePairedCandidate").replace(oral_regions.RULES_VERSION, jawline_region.RULES_VERSION).replace(
    "新部位", "人中与唇红").replace("新子区", "口周子区").replace(
    "完整覆盖必须由本次可用证据并集支持", "除 JAWLINE 外，完整覆盖必须由本次可用证据并集支持").replace(
    "两张图有效证据的并集不足以覆盖整个部位时", "其他部位的证据并集不足，或 JAWLINE 缺少同图覆盖时") + (
    "\nJAWLINE 只描述侧面图上的下颌缘可见段和与下巴外缘的交接。排除下巴尖、耳前及颈部褶线。"
    "只允许 left_profile 或 right_profile 提供支撑，声明与观察冲突时该图不能作为证据。"
    "每条只引用一张图，JAWLINE 全部观察及部位引用限同一张图，side=unknown，reference=null。"
    "两个目标须由同一侧图支持才可 assessable 和显式空候选；跨图支持分别存在也只能给单图的 partial。"
    "无有效侧面支持时用 unassessable/undetermined。遮挡、暗影或裁切时不能推断交接不连续。"
    "JAWLINE 字典：" + json.dumps({
        sub: {"feature": feature, "appearances": dict(appearances)}
        for sub, (_, feature, appearances) in jawline_region.TARGETS.items()
    }, ensure_ascii=False, separators=(",", ":")))

MIDFACE_REPORT_RULES = JAWLINE_REPORT_RULES.replace(
    "原七部位assessable", "原四部位assessable").replace("七部位", "九部位").replace("七键", "九键").replace(
    "JawlinePairedCandidate", "MidfacePairedCandidate").replace(
    jawline_region.RULES_VERSION, midface_regions.RULES_VERSION) + (
    "\nCHEEK 只描述鼻唇沟走向外侧、眼下区域以外、下颌缘以上的上颊局部可见轮廓。"
    "NASOLABIAL_FOLD 只描述鼻翼根部接点以外、向口角延伸的可辨皮肤表面折线，"
    "鼻翼根旁接点仍归 B04。禁止将暗带、投影、妆容边缘或口角以下线条当作折线。"
    "光线、遮挡、裁切或表情让外观不可辨时，不提供相关能力或观察。"
    "每个新区最多一条观察，仅引用一张本次实际正面、该子区和属性可评估的单人照片；"
    "side=unknown，reference=null。显式空候选也要引用一张具备该属性能力的正面图。"
    "可见不代表支持属性，缺少有效能力时用 unassessable/undetermined；"
    "两张可用正面图都支持属性、且同一局部存在无法消解的外观分歧时，"
    "在相关逐图区记录 conflicting_views，部位使用 partial/undetermined，引用为空。不跨图拼接。"
    "两个新增区域字典：" + json.dumps({
        region: {"subregion": target.subregion, "feature": target.feature, "appearance": target.appearance,
                 "view": midface_regions.VIEW}
        for region, target in midface_regions.TARGETS.items()
    }, ensure_ascii=True, separators=(",", ":"))
)


UPPER_LID_REPORT_RULES = MIDFACE_REPORT_RULES.replace("九部位", "十部位").replace("九键", "十键").replace(
    "MidfacePairedCandidate", "UpperLidPairedCandidate").replace(
    midface_regions.RULES_VERSION, upper_lid_region.RULES_VERSION) + (
    "\nUPPER_EYELID 仅描述自然睁眼时上睫毛缘上方、眉毛下方的一处可辨皮肤折线。"
    "区分睫毛缘、眼线、眼妆边缘、假睫毛和镜片反光。闭眼、眯眼、遮挡或反光使边界不可辨时，不记录属性支持。"
    "只接受实际正面单人图；观察至多一条，证据恰一张；side=unknown，reference=null。"
    "只判断一处可用局部，不比较左右，不判断单双眼皮类型、宽窄或严重程度。"
    "空候选必须引用一张有判读能力的正面图；没有目标能力时用 unassessable/undetermined。"
    "两张可用正面皆有能力且同一处有无法消解的分歧时，在相关逐图区记录 conflicting_views，"
    "部位用 partial/undetermined，引用为空。不同局部不能拼接或用来推断跨图冲突。"
    "上睑字典：" + json.dumps({
        upper_lid_region.REGION: {"subregion": upper_lid_region.TARGET.subregion,
                                  "feature": upper_lid_region.TARGET.feature,
                                  "appearance": upper_lid_region.TARGET.appearance,
                                  "view": midface_regions.VIEW}
    }, ensure_ascii=True, separators=(",", ":"))
)


BROW_REPORT_RULES = UPPER_LID_REPORT_RULES.replace("十部位", "十一部位").replace("十键", "十一键").replace(
    "UpperLidPairedCandidate", "BrowPairedCandidate").replace(
    upper_lid_region.RULES_VERSION, brow_region.RULES_VERSION) + (
    "\nBROW 只描述一处眉毛可见外缘的圆缓弧线。须能复核眉毛外缘；"
    "描眉、滤镜、额发、阴影或反光使真实边缘不可辨时，不记录该属性支持。"
    "排除眉弓、眼窝、眉间及眉眼距离。每区至多一条，证据只用一张实际正面单人图，"
    "side=unknown，reference=null，不比较左右。清楚且没有可报告圆缓弧线时可显式空候选，"
    "引用一张可判断该属性的正面图。范围不足用 unassessable/undetermined。"
    "两张可用正面都有能力且同一局部有无法消解的分歧时，在相关逐图区记录 conflicting_views，"
    "部位用 partial/undetermined，引用为空。不同局部不作冲突或双侧外观比较。"
    "眉部字典：" + json.dumps({
        brow_region.REGION: {"subregion": brow_region.TARGET.subregion, "feature": brow_region.TARGET.feature,
                             "appearance": brow_region.TARGET.appearance, "view": midface_regions.VIEW}
    }, ensure_ascii=True, separators=(",", ":"))
)


FOREHEAD_REPORT_RULES = BROW_REPORT_RULES.replace("十一部位", "十二部位").replace("十一键", "十二键").replace(
    "BrowPairedCandidate", "ForeheadPairedCandidate").replace(
    brow_region.RULES_VERSION, forehead_region.RULES_VERSION) + (
    "\nFOREHEAD 仅描述放松表情的正面照片中眉线上方的一段可辨横向皮肤表面线条。"
    "须看清额部目标和范围锚点。排除眉间线条、发际线、眉缘、妆容或滤镜边缘；"
    "刘海、帽沿、反光或明显抬眉使判读受限时，不记录属性支持。"
    "只描述本次照片，不判断持续性、纹路深浅或额部立体度。每区至多一条，"
    "只用一张实际正面单人图；side=unknown，reference=null。"
    "显式空候选必须引用有判读能力的正面图；缺少能力用 unassessable/undetermined。"
    "两张可用正面均有能力，且同一局部有无法消解的分歧时，在相关逐图区记录 conflicting_views，"
    "部位用 partial/undetermined，引用为空。不同局部不拼接、不比较。"
    "额部字典：" + json.dumps({
        forehead_region.REGION: {"subregion": forehead_region.TARGET.subregion,
                                 "feature": forehead_region.TARGET.feature,
                                 "appearance": forehead_region.TARGET.appearance, "view": midface_regions.VIEW}
    }, ensure_ascii=True, separators=(",", ":"))
)


GLABELLA_REPORT_RULES = FOREHEAD_REPORT_RULES.replace("十二部位", "十三部位").replace("十二键", "十三键").replace(
    "ForeheadPairedCandidate", "GlabellaPairedCandidate").replace(
    forehead_region.RULES_VERSION, glabella_region.RULES_VERSION) + (
    "\n输出前逐条核对十三部位的每条观察：对每个 evidence.photo_id，查同一张 photos 项下的"
    " region_checks[观察的 region_code]。照片须可作为证据，visibility 须为 complete 或 partial，"
    "观察的 subregion 须在 visible_subregions 中，且 supported_features 中同一 subregion 的 features"
    " 须含该观察的 feature。不能用另一张图的支持字段。缺少支持时只保留独立成立的证据；"
    "没有足够证据时省略该观察及其 observation_id 引用，并按已有规则填写部位评估状态。"
    "不能为了补齐字段而添加未经图片支持的能力。"
    "\nGLABELLA 仅描述放松表情的正面照片中，两眉内端之间一段可辨的皮肤表面线条。"
    "排除额部横线、眉缘和鼻根；与光影、妆容或遮挡无法区分时不记录属性支持。"
    "皱眉影响判读时，用现有 quality_limited 记录局限，不记录属性支持或候选观察。"
    "单张照片只描述当次可见线条，不推断持续性、动态变化、严重程度或成因。"
    "每区至多一条，证据只用一张实际正面单人图；side=unknown，reference=null。"
    "显式空候选必须引用一张有本项判读能力的正面图；缺少能力用 unassessable/undetermined。"
    "两张可用正面均有能力且同一局部有无法消解的分歧时，在相关逐图区记录 conflicting_views，"
    "部位用 partial/undetermined，引用为空。"
    "眉间字典：" + json.dumps({
        glabella_region.REGION: {"subregion": glabella_region.TARGET.subregion,
                                 "feature": glabella_region.TARGET.feature,
                                 "appearance": glabella_region.TARGET.appearance, "view": midface_regions.VIEW}
    }, ensure_ascii=True, separators=(",", ":"))
)


LATERAL_CANTHUS_REPORT_RULES = GLABELLA_REPORT_RULES.replace("十三部位", "十四部位").replace("十三键", "十四键").replace(
    "GlabellaPairedCandidate", "LateralCanthusPairedCandidate").replace(
    glabella_region.RULES_VERSION, lateral_canthus_region.RULES_VERSION).replace(
    "不能为通过校验编造、隐藏或改写观察；证据不足允许无结论。",
    "不能为通过校验编造、改写观察或隐瞒证据冲突；证据不足允许无结论。") + (
    "\nobservations 是全组数组，十四部位合计最多 24 条观察。"
    "先为每个确有合规候选的部位选择一条有明确证据的观察，再补充各自有合规证据且提供不同信息的候选，"
    "达到上限即停止添加，无需为了凑数添加观察。"
    "输出前清点 observations，并同步核对各部位的 observation_ids 和对应评估状态。"
    "每条引用必须指向本部位实际输出的观察，每条输出观察仅被所属部位引用一次。"
    "\n十四部位均按字段分别使用固定代码。"
    f"uncertainty_codes 仅可取 {'、'.join(get_args(Uncertainty))}。"
    '每条观察至少填写 ["candidate_only"]，仅在有相应依据时添加同一列表内的其他代码。'
    f"reason_codes 仅可取 {'、'.join(code for code in get_args(Reason) if code not in {'provider_failure', 'assessment_incomplete'})}。"
    "照片及逐图部位的限制写入各自的 reason_codes，例如 quality_limited、missing_view。"
    "输出前按所属字段的允许值逐项核对，代码须精确匹配，禁止自行命名、翻译或使用 null。"
    "\nLATERAL_CANTHUS 仅描述放松表情、自然睁眼的实际正面照片中，"
    "一处上下眼睑外侧相接处以外的邻近皮肤上，能独立辨认的一段细线。"
    "同一线段不能与上睑折线重报；排除睫毛缘、上挑眼线、眼影硬边、眉尾及眼下暗带。"
    "明显笑、眯眼、镜片反光或细节损失妨碍判读时，记录局限，不声明该处属性能力。"
    "每区至多一条，仅引用一张同图具备子区和属性支持的可用实际正面图，side=unknown，reference=null。"
    "可评估只涵盖一处局部，空候选仍须有该能力的正面图；无能力时填 unassessable/undetermined。"
    "只描述当次可见线条，不比较双侧、不计数、不判断深浅、持续性、动态变化或成因。"
    "两张可用正面均有能力且能确认是同一局部的无法消解分歧时，记 conflicting_views 和 partial/undetermined；"
    "不同局部或一张未返回候选不能单独证明冲突。外眼角字典：" + json.dumps({
        lateral_canthus_region.REGION: {"subregion": lateral_canthus_region.TARGET.subregion,
                                      "feature": lateral_canthus_region.TARGET.feature,
                                      "appearance": lateral_canthus_region.TARGET.appearance, "view": midface_regions.VIEW}
    }, ensure_ascii=True, separators=(",", ":"))
)


UNDER_EYE_REPORT_RULES = LATERAL_CANTHUS_REPORT_RULES.replace("十四部位", "十五部位").replace("十四键", "十五键").replace(
    "LateralCanthusPairedCandidate", "UnderEyePairedCandidate").replace(
    lateral_canthus_region.RULES_VERSION, under_eye_region.RULES_VERSION) + (
    "\nPERIORBITAL 只描述实际正面照片中一处眼下可见皮肤相对同图、同侧邻近皮肤较暗。"
    "下睫毛缘以下、上颊轮廓区以上，目标和邻近皮肤须可见，局部光照须可比较。"
    "硬光、曝光、镜片色偏或反光、妆容、滤镜、遮挡妨碍比较时只记录相应局限，不声明 shadow 支持。"
    "排除鼻根或上颊阴影、睫毛缘、眼妆硬边和仅沿泪沟或颊部线条的暗带；不据此判断沟、膨隆、色素或成因。"
    "至多一条观察，仅用一张同图明确支持 under_eye_surface/shadow 的实际正面图，side=unknown，reference=null。"
    "单处有能力可评估；清楚可判读但未返回候选时，空候选仍须引用一张有能力的正面图。"
    "只在两张可用正面均有能力、光照可比、明确为同一局部且分歧无法消解时，记录 conflicting_views 和 partial/undetermined。"
    "无法比较的光照分别记录局限，不跨图比较暗度。眼下字典：" + json.dumps({
        under_eye_region.REGION: {"subregion": under_eye_region.TARGET.subregion,
                                  "feature": under_eye_region.TARGET.feature,
                                  "appearance": under_eye_region.TARGET.appearance, "view": midface_regions.VIEW}
    }, ensure_ascii=True, separators=(",", ":"))
)


BROW_TAIL_REPORT_RULES = UNDER_EYE_REPORT_RULES.replace("十五部位", "十六部位").replace("十五键", "十六键").replace(
    "UnderEyePairedCandidate", "BrowTailPairedCandidate").replace(
    under_eye_region.RULES_VERSION, brow_tail_region.RULES_VERSION) + (
    "\nBROW_TAIL 仅描述实际正面照片中一处眉尾可见外缘与相邻眉身的连续衔接。"
    "相邻眉身、靠颞侧眉尾末段到可见端点都须清楚，可追踪同一条外缘。"
    "刘海、描眉、纹眉、滤镜、反光、模糊或出框导致无法复核时，仅记录局限，不声明此属性支持。"
    "眉身的圆缓弧线归 BROW；同一段外缘不得换名重复报告，只有可分开的眉身弧线与眉尾过渡才分别记录。"
    "眼尾方向、眉尾方向、长度、宽度、密度及眉眼位置关系不在本项范围。"
    "至多一条观察，恰用一张同图明确支持 brow_tail_outline/transition 的实际正面图，side=unknown，reference=null。"
    "清楚可判读但无此连续衔接候选时，空候选仍须引用一张有判读能力的实际正面图。"
    "仅两张有效正面均支持同一局部且有不可消解分歧时，记 conflicting_views 和 partial/undetermined。"
    "眉尾字典：" + json.dumps({
        brow_tail_region.REGION: {"subregion": brow_tail_region.TARGET.subregion,
                                   "feature": brow_tail_region.TARGET.feature,
                                   "appearance": brow_tail_region.TARGET.appearance, "view": midface_regions.VIEW}
    }, ensure_ascii=True, separators=(",", ":"))
)


EYE_SHAPE_REPORT_RULES = BROW_TAIL_REPORT_RULES.replace("十六部位", "十八部位").replace("十六键", "十八键").replace(
    "BrowTailPairedCandidate", "EyeShapePairedCandidate").replace(
    brow_tail_region.RULES_VERSION, eye_shape_regions.RULES_VERSION) + (
    "\nEYE_APERTURE（眼裂上缘）只描述实际正面照片中自然睁眼的一处眼睛开口上缘的圆缓弧段。"
    "沿眼睑与眼睛开口的真实交界判读，区分上方睫毛、眼线和上睑折线；不判断眼裂宽窄、瞳孔暴露或眼尾方向。"
    "\nLOWER_EYELID（下睑邻缘）只描述放松时紧邻下睫毛缘下方的一段圆缓皮肤轮廓。"
    "须看清下睫毛缘及该皮肤带和下方皮肤的边界；眼线、亮带或阴影不能单独支持轮廓。"
    "不要用眼袋、泪沟、眼下明暗或外眼角细线代替此轮廓。两区及上睑折线分开判读，不重复登记同一边界。"
    "闭眼、明显眯眼、笑容挤压、视线偏离、裁切、妆容或反光影响目标时只记相应局限，不借用邻区能力。"
    "每区至多一条，只用一张同图支持该子区 contour 的实际正面单人图，side=unknown，reference=null。"
    "两区独立判断空候选和受限状态。空候选须有该目标的正面能力证据；无能力用 unassessable/undetermined。"
    "仅两张可用正面都支持同一区、确为同一处且分歧无法消解时，记 conflicting_views 和 partial/undetermined。"
    "眼周新增字典：" + json.dumps({
        code: {"subregion": target.subregion, "feature": target.feature,
               "appearance": target.appearance, "view": midface_regions.VIEW}
        for code, target in eye_shape_regions.TARGETS.items()
    }, ensure_ascii=True, separators=(",", ":"))
)


TEAR_TROUGH_REPORT_RULES = EYE_SHAPE_REPORT_RULES.replace("十八部位", "十九部位").replace("十八键", "十九键").replace(
    "EyeShapePairedCandidate", "TearTroughPairedCandidate").replace(
    eye_shape_regions.RULES_VERSION, tear_trough_region.RULES_VERSION) + (
    "\n原四部位须分别核对局部可报告属性与全区覆盖。"
    "B04 和 B08 的局部证据成立时，使用 partial/candidate_observed 的前提是确有合规候选，side=unknown。"
    "方向未确认时不输出双侧比较。局部可判读但无合规候选时，仍可保留 partial/undetermined，并保留实际能力记录。"
    "B04 核对鼻翼根部、鼻唇交界的同图支持与允许视角；B08 分别核对鼻尖、鼻翼和鼻小柱的同图支持。"
    "B07 和 C08 需分别核对覆盖记录和本次候选判断。"
    "B07 核对实际侧面所支持的鼻根、鼻梁及鼻背，C08 核对下巴可用轮廓或侧面下唇参照。"
    "若某条观察证据成立，按实际覆盖填写 assessable 或 partial，并使用 candidate_observed。"
    "引用照片具备完整覆盖，且已完成评估并明确无适用候选时，才使用 assessable/no_candidate_returned。"
    "能力记录充分但候选判断仍未完成时保留 partial/undetermined；不得编造候选、删改证据或把无结论写成空候选。"
    "\nTEAR_TROUGH（眼下内侧折线）只描述一张实际正面照片中，内眼角下方、下睑内侧向上颊过渡处"
    "可单独追踪的一段皮肤折线。内眼角、下睑和邻近上颊须可辨，且线段归属明确。"
    "仅有暗带、亮带或妆容边缘时不声明折线能力；不能用下睑邻缘、眼下明暗、鼻根或上颊轮廓的能力替代。"
    "排除外眼角细线及主要跨越颧颊的线段；同一线段只归一个部位，边界或光影无法区分时保留局限。"
    "只描述当次可见线段，不判断沟深、眼袋、组织状态、持续性、严重程度或成因。"
    "每区至多一条，恰用一张同图支持 inner_under_eye_fold/crease 的实际正面单人图，side=unknown，reference=null。"
    "有判读能力但未返回候选时引用一张有能力的正面图；无能力用 unassessable/undetermined。"
    "只有两张可用正面都支持同一局部、光照可比且分歧无法消解时，才记 conflicting_views 和 partial/undetermined。"
    "眼下内侧折线字典：" + json.dumps({
        tear_trough_region.REGION: {"subregion": tear_trough_region.TARGET.subregion,
                                     "feature": tear_trough_region.TARGET.feature,
                                     "appearance": tear_trough_region.TARGET.appearance, "view": midface_regions.VIEW}
    }, ensure_ascii=True, separators=(",", ":"))
)


MENTOLABIAL_SUBREGION_TABLE = json.dumps({
    region: sorted(subregions)
    for region, subregions in VISION_CONTRACTS[mentolabial_region.SCHEMA_VERSION].subregions.items()
}, separators=(",", ":"))

MENTOLABIAL_REPORT_RULES = TEAR_TROUGH_REPORT_RULES.replace("十九部位", "二十部位").replace(
    "十九键", "二十键").replace("TearTroughPairedCandidate", "MentolabialPairedCandidate").replace(
    tear_trough_region.RULES_VERSION, mentolabial_region.RULES_VERSION) + (
    "\n每张照片的 region_checks 都须列齐下表 20 个部位，即使某部位不可见。"
    "visibility=complete 时必须列齐该部位的全部规定子区。只有部分子区可见时用 partial 并填写实际受限原因。"
    "仅单人图可把部位标为 complete 或 partial。其他照片各部位均用 none 或 unknown，"
    "清空 visible_subregions 和 supported_features，并填写实际原因。"
    "部位与子区表：" + MENTOLABIAL_SUBREGION_TABLE +
    "\nMENTOLABIAL_TRANSITION（下唇至颏部过渡）只描述实际近90°侧面照片上，"
    "可在下唇红缘和颏部起始轮廓之间追踪的一段中央唇下皮肤折线。"
    "同图须看清下唇红缘、唇下皮肤和颏部起始轮廓。自然闭唇且放松；"
    "只有暗带、妆容边缘、锚点被遮、表情挤压或只有正面／斜侧时不声明本属性支持。"
    "若同图该部位有遮挡、细节或质量不足、缺视角或冲突，不能同时声明本属性支持。"
    "只有实际侧面且具备判读条件时，C07 的 supported_features 才可填写"
    " [{\"subregion\":\"central_mentolabial_fold\",\"features\":[\"crease\"]}]。"
    "否则该部位的 supported_features 填空列表，并如实记录可见性和限制。"
    "红唇外缘仍归 VERMILION；颏轮廓及相对下唇的前后位置仍归 C08。"
    "侧面看清下唇红缘可作为 C07 的定位参照；该图的 VERMILION supported_features 仍填空列表。"
    "VERMILION 仅在 observed_view=front 时可逐子区声明轮廓能力，features 必须恰为 [\"contour\"]。"
    "这些能力不能替代 C07 的折线能力；只描述可见线段，不推断内部支撑、沟深、病因或严重程度。"
    "只允许 central_mentolabial_fold / crease / visible，最多一条；恰引用一张同图支持该属性的"
    "实际 left_profile 或 right_profile 单人图，side=midline，reference=null。"
    "清楚可判读但明确无适用候选时，空候选恰引用一张有能力的实际侧面图。"
    "缺能力用 unassessable/undetermined；有能力但本次候选评估未完成时保留 partial/undetermined，"
    "由后端依据实际缺口生成限制及补拍。"
)

MOUTH_CORNER_SUBREGION_TABLE = json.dumps({
    region: sorted(subregions)
    for region, subregions in VISION_CONTRACTS[mouth_corner_region.SCHEMA_VERSION].subregions.items()
}, separators=(",", ":"))

MOUTH_CORNER_REPORT_RULES = MENTOLABIAL_REPORT_RULES.replace("二十部位", "二十一部位").replace(
    "二十键", "二十一键").replace("20 个部位", "21 个部位").replace(
    "MentolabialPairedCandidate", "MouthCornerPairedCandidate").replace(
    mentolabial_region.RULES_VERSION, mouth_corner_region.RULES_VERSION).replace(
    MENTOLABIAL_SUBREGION_TABLE, MOUTH_CORNER_SUBREGION_TABLE) + (
    "\nMOUTH_CORNER（口角形态）只描述自然闭唇且表情放松时，一张实际正面单人图上的一处可辨交会轮廓。"
    "同图须从交会处分别沿上唇和下唇外缘向内追踪短段，确认两条外缘在同一处交会。"
    "仅见闭合线末端、只有一条唇缘、交会点仅部分可辨、笑容牵拉或遮挡影响判断时，"
    "记录真实局限并将该部位的 supported_features 留空。侧面可帮助其他部位，口角能力列表仍填空。"
    "中央红缘归 VERMILION，延伸至口角附近的鼻唇沟归 NASOLABIAL_FOLD，"
    "口角下方皮肤线条也不能作为口角交会轮廓。"
    "口角只允许 oral_commissure / contour / visible，最多一条，"
    "只引用一张同图支持该轮廓的实际正面图，side=unknown，reference=null。"
    "禁止推断上扬、下垂、左右归属及双侧差异。"
    "无可靠能力时用 unassessable/undetermined；具备能力但评估未完成时用 partial/undetermined。"
    "本版口角不输出 no_candidate_returned。"
)

PERIORAL_LINES_REPORT_RULES = MOUTH_CORNER_REPORT_RULES.replace("二十一部位", "二十二部位").replace(
    "二十一键", "二十二键").replace("21 个部位", "22 个部位").replace(
    "二十二部位合计最多 24 条观察",
    f"二十二部位合计最多 {perioral_lines_region.MAX_OBSERVATIONS} 条观察").replace(
    "MouthCornerPairedCandidate", "PerioralLinesPairedCandidate").replace(
    mouth_corner_region.RULES_VERSION, perioral_lines_region.RULES_VERSION).replace(
    MOUTH_CORNER_SUBREGION_TABLE, json.dumps({
        region: sorted(subregions)
        for region, subregions in VISION_CONTRACTS[perioral_lines_region.SCHEMA_VERSION].subregions.items()
    }, separators=(",", ":"))) + (
    "\n全组观察预算包含同一区的多条候选和来自两张图的候选。"
    "先确定保留的观察，再填写部位引用。如果接近输出长度上限，优先省略附加观察，保留完整 JSON。"
    "\nPERIORAL_LINES（口周纹）仅描述自然闭唇、表情放松的实际正面单人图上，上唇红缘上方皮肤的一段短折线。"
    "同图须看清上唇红缘作为位置锚点，并能在皮肤上独立追踪短折线。只看到红唇边界、唇峰、闭合线、"
    "人中沟、鼻唇沟延伸、口角交会、口角下行线或唇下中央折线时，不声明口周纹能力。"
    "表情牵拉、胡须、遮挡、妆容边缘、单条暗带或低细节影响判读时如实记录限制，能力列表填空。"
    "侧面图的本部位能力列表填空。仅允许 upper_perioral_skin / crease / visible，每组最多一条，"
    "引用一张同图明确支持此能力的实际正面图，side=unknown，reference=null。"
    "不报告方向、数量、深浅、严重程度或成因。缺能力用 unassessable/undetermined；"
    "有能力但未发布观察时用 partial/undetermined。C03 不输出 no_candidate_returned。"
)


MARIONETTE_LINES_REPORT_RULES = PERIORAL_LINES_REPORT_RULES.replace("二十二部位", "二十三部位").replace(
    "二十二键", "二十三键").replace("22 个部位", "23 个部位").replace(
    "PerioralLinesPairedCandidate", "MarionetteLinesPairedCandidate").replace(
    perioral_lines_region.RULES_VERSION, marionette_lines_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[perioral_lines_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[marionette_lines_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nMARIONETTE_LINES（木偶纹）仅在自然闭唇、表情放松的实际正面单人图上判读。"
    "同一张图须看清口角锚点，并能在口角下方独立追踪一段下行皮肤折线。"
    "鼻唇沟末端或延续、上唇红缘外短线、唇缘、口角交会、唇下中央折线、"
    "宽轮廓转折、局部凸起和下颌缘均不能充当该折线证据。"
    "表情牵拉、遮挡、低细节或单纯暗带影响判读时记录限制，能力列表填空。侧面图的该部位能力列表填空。"
    "仅允许 mouth_corner_lower_crease / crease / visible，每组最多一条，"
    "引用一张明确支持此能力的实际正面图，side=unknown，reference=null。"
    "不报告方向、长度、深浅、严重程度或成因。缺能力用 unassessable/undetermined；"
    "有能力但未发布观察时用 partial/undetermined。C04 不输出 no_candidate_returned。"
)


PERICOMMISSURAL_FULLNESS_REPORT_RULES = MARIONETTE_LINES_REPORT_RULES.replace(
    "二十三部位", "二十四部位").replace("二十三键", "二十四键").replace(
    "23 个部位", "24 个部位").replace("MarionetteLinesPairedCandidate", "PericommissuralFullnessPairedCandidate").replace(
    marionette_lines_region.RULES_VERSION, pericommissural_fullness_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[marionette_lines_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[pericommissural_fullness_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nPERICOMMISSURAL_FULLNESS（口角囊袋）仅在自然闭唇、表情放松的实际正面单人图上判读。"
    "同图须能定位口角，并分辨其外下方局部皮肤表面的凸起轮廓及与相邻皮肤的过渡。口角仅作位置锚点。"
    "单条木偶纹、鼻唇沟延伸、唇缘交会、整体颊部轮廓和下颌外沿不能充当证据。"
    "与木偶纹同时出现时，须能分别指认折线和局部凸起。"
    "表情牵拉、遮挡、硬阴影或细节不足妨碍判读时记录限制，能力列表填空。侧面图该部位能力列表填空。"
    "仅允许 lower_outer_mouth_corner / contour / visible，每组最多一条，引用一张同图支持的实际正面图，"
    "side=unknown，reference=null。不报告大小、等级、左右比较或成因。"
    "缺能力用 unassessable/undetermined，有能力但未发布观察用 partial/undetermined，不输出 no_candidate_returned。"
)


CHEEK_HOLLOW_REPORT_RULES = PERICOMMISSURAL_FULLNESS_REPORT_RULES.replace(
    "二十四部位", "二十五部位").replace("二十四键", "二十五键").replace(
    "24 个部位", "25 个部位").replace("PericommissuralFullnessPairedCandidate", "CheekHollowPairedCandidate").replace(
    pericommissural_fullness_region.RULES_VERSION, cheek_hollow_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[pericommissural_fullness_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[cheek_hollow_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nCHEEK_HOLLOW（颊凹）只在均匀柔光、表情放松的实际正面单人图上判读。"
    "同图须能定位颊部一处局部内收区域，并辨认与相邻皮肤的轮廓过渡。"
    "孤立暗影、修容、吸腮、表情牵拉、线性折痕或脸部外缘不能作为证据。"
    "和 B01 上颊圆缓轮廓同时报告时，须能分别指认两个目标。"
    "遮挡、硬阴影或低细节导致过渡难辨时记局部限制，能力列表填空；侧面或斜侧图本部位能力列表填空。"
    "仅允许 cheek_hollow_area / contour / inward，每组最多一条，恰引用一张支持本部位能力的实际正面图，"
    "side=unknown，reference=null。不输出深度、体积、左右、组织状态或成因。"
    "缺能力用 unassessable/undetermined，有能力但无可发布观察用 partial/undetermined，不输出 no_candidate_returned。"
    "\n填状态前逐部位核对完整覆盖，适用于全部二十五部位。先保留证据合规的观察，再填写该部位状态。"
    "candidate_observed 只核对该部位保留观察实际引用的照片，就算另一张图有能力也不能借用。"
    "每个必需子区、属性、视角和方向条件须在对应引用图的逐图记录中成立，照片可见或存在一条观察仅说明局部证据。"
    "覆盖不齐且有合规局部观察时使用 partial/candidate_observed；无合规观察时按该部位的受限或待定规则填写。"
    "只有该部位允许显式空候选、已完成判读且所引用图满足完整覆盖时，才使用 assessable/no_candidate_returned。"
    "例如 B07 只有合规侧面观察但缺少满足覆盖要求的正面引用时，应保留该观察并填 partial/candidate_observed。"
    "B05 有合规观察才使用 assessable/candidate_observed，且观察实际引用图须可用、为正面并支持 cheek_hollow_area / contour。"
    "缺少该支持时不提交 B05 观察；支持存在但候选未完成时保留 partial/undetermined。"
)


MALAR_CREASE_REPORT_RULES = CHEEK_HOLLOW_REPORT_RULES.replace(
    "二十五部位", "二十六部位").replace("二十五键", "二十六键").replace(
    "25 个部位", "26 个部位").replace("CheekHollowPairedCandidate", "MalarCreasePairedCandidate").replace(
    cheek_hollow_region.RULES_VERSION, malar_crease_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[cheek_hollow_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[malar_crease_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
).replace(
    "先确定保留的观察，再填写部位引用。如果接近输出长度上限，优先省略附加观察，保留完整 JSON。",
    "先为每个有合规候选的部位保留一条主要观察；没有合规候选的部位按相应规则填写状态。"
    "只用剩余额度补充有独立证据的观察，并遵守各部位上限；同一观察可有多图证据时按部位规则填写，不按照片重复计条。"
    "接近条数或输出长度上限时优先省略附加观察，保留完整 JSON。"
    f"输出前先核对全组总条数，再核对每个部位的 observation_ids。总条数不得超过 {malar_crease_region.MAX_OBSERVATIONS}。"
    "部位引用只保留最终列表中属于该部位的观察。省略观察后，按剩余证据重新判断部位状态和证据覆盖。"
) + (
    "\nMALAR_CREASE（颧颊斜向折线）只在均匀柔光、表情放松的实际正面单人图上判读。"
    "同图要能定位眼下至上颊的过渡，并在颧颊皮肤独立追踪一段有明确归属的斜向折线。"
    "A07 和 B03 同时报告须能分别指认两段折线；同一条线跨区时只归一次，无法区分归属时保留受限。"
    "孤立暗带、修容、镜框、B01 上颊外形、B05 局部内收和鼻唇沟走行不能作为折线证据。"
    "遮挡、表情牵拉或细节不足影响判读时标限制且能力列表填空；侧面或斜侧图本部位能力列表填空。"
    "仅允许 oblique_malar_crease / crease / visible，每组最多一条，恰引用一张支持该能力的实际正面图，"
    "side=unknown，reference=null。不输出深度、严重度、左右比较或成因。"
    "缺能力用 unassessable/undetermined，有能力但无可发布观察用 partial/undetermined，不输出 no_candidate_returned。"
    "\nC08 下巴相对投影须在同一张可用侧面图上辨认 chin 与下唇参照，并在该图 "
    "region_checks.C08.supported_features 的 chin 项中明确列出 relative_projection。"
    "只有这项逐图能力成立才生成 relative_projection 观察，reference=lower_lip，并只引用满足该条件的图。"
    "contour 或 transition 不能替代相对投影能力；不要为已有观察反填未确认的能力。"
    "缺少该能力时省略相对投影观察及其部位引用，保留证据充分的下巴轮廓。"
    "如剩余证据无法满足完整覆盖但仍有合规观察，填写 partial/candidate_observed。"
)


MALAR_PROFILE_REPORT_RULES = MALAR_CREASE_REPORT_RULES.replace(
    "二十六部位", "二十七部位").replace("二十六键", "二十七键").replace(
    "26 个部位", "27 个部位").replace("MalarCreasePairedCandidate", "MalarProfilePairedCandidate").replace(
    malar_crease_region.RULES_VERSION, malar_profile_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[malar_crease_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[malar_profile_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nMALAR_PROFILE（颧颊侧面轮廓）仅从一张可用的实际近90°单人侧面图判读。"
    "颧颊外侧上段及其与相邻侧颊的表面过渡须在同图可辨。B01 上颊外形、B05 局部内收、"
    "B03 折线、C09 下颌外沿和耳前衔接均不能作为 B06 证据。"
    "孤立高光、阴影和妆容分界不足以支持该轮廓。头发遮挡、裁切或细节不足时记录局部限制，能力列表填空。"
    "只允许 left_profile 或 right_profile；正面和斜侧图的该部位能力列表填空。"
    "仅允许 lateral_malar_contour / contour / visible，每组最多一条，恰引用一张支持该能力的侧面图，"
    "side=unknown，reference=null。不输出左右比较、骨点、骨宽、凸出程度或成因。"
    "缺能力用 unassessable/undetermined，有能力但无可发布观察用 partial/undetermined，不输出 no_candidate_returned。"
)


FOREHEAD_PROFILE_REPORT_RULES = MALAR_PROFILE_REPORT_RULES.replace(
    "二十七部位", "二十八部位").replace("二十七键", "二十八键").replace(
    "27 个部位", "28 个部位").replace("MalarProfilePairedCandidate", "ForeheadProfilePairedCandidate").replace(
    malar_profile_region.RULES_VERSION, forehead_profile_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[malar_profile_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[forehead_profile_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nFOREHEAD_PROFILE（额部侧面轮廓）只在表情放松的实际近90°单人侧面图上判读。"
    "同图须能定位眉上额面，并在眉上至发际附近追踪一段连续可辨的圆缓皮肤外缘。"
    "无需看到完整发际线或追到眉弓。发际、眉缘、眉弓转折、额部横线、眉间线和孤立高光均不能充当证据。"
    "刘海、裁切或细节不足使轮廓难辨时记录限制，能力列表填空。正面和斜侧图也填空。"
    "仅允许 forehead_profile_segment / contour / rounded，每组最多一条，"
    "恰引用一张支持该能力的 left_profile 或 right_profile 图，side=unknown，reference=null。"
    "不报告额结节位置、骨性凸出、尺寸、左右比较或成因。"
    "有能力但没有明确可发布的圆缓弧段时使用 partial/undetermined；缺能力用 unassessable/undetermined。"
    "A01 不输出 no_candidate_returned，E01 继续按正面横线规则独立判读。"
)


BROW_RIDGE_REPORT_RULES = FOREHEAD_PROFILE_REPORT_RULES.replace(
    "二十八部位", "二十九部位").replace("二十八键", "二十九键").replace(
    "28 个部位", "29 个部位").replace("ForeheadProfilePairedCandidate", "BrowRidgePairedCandidate").replace(
    forehead_profile_region.RULES_VERSION, brow_ridge_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[forehead_profile_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[brow_ridge_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
).replace(
    f"二十九部位合计最多 {forehead_profile_region.MAX_OBSERVATIONS} 条观察",
    f"二十九部位合计最多 {brow_ridge_region.MAX_OBSERVATIONS} 条观察"
).replace(
    f"总条数不得超过 {forehead_profile_region.MAX_OBSERVATIONS}。",
    f"总条数不得超过 {brow_ridge_region.MAX_OBSERVATIONS}。"
) + (
    "\nBROW_RIDGE（眉上局部轮廓）仅用实际近90°单人侧面图，表情放松。"
    "同图须能定位眉区与邻近眼眶上方，连续追踪紧邻眉上、朝眼眶上方过渡的一段皮肤表面轮廓。"
    "眉毛只用于定位；眉缘、眉尾、眉妆、眉间线、上睑折线、鼻根及额部更高处外缘都不能替代。"
    "A01 和 A02 可以同图报告，但须分别指认额部外缘和眉上过渡。"
    "抬眉、妆容、高光、刘海、镜框或裁切妨碍判读时记录限制，能力列表填空；正面和斜侧也填空。"
    "仅允许 supraorbital_surface_contour / contour / visible，每组最多一条，"
    "恰引用一张支持该能力的 left_profile 或 right_profile 图，side=unknown，reference=null。"
    "不输出骨性高低、凸出程度、尺寸、左右比较或成因。"
    "有能力但没有可发布观察用 partial/undetermined；缺能力用 unassessable/undetermined。"
    "A02 不输出 no_candidate_returned。"
)


MANDIBULAR_ANGLE_REPORT_RULES = BROW_RIDGE_REPORT_RULES.replace(
    "二十九部位", "三十部位").replace("二十九键", "三十键").replace(
    "29 个部位", "30 个部位").replace("BrowRidgePairedCandidate", "MandibularAnglePairedCandidate").replace(
    brow_ridge_region.RULES_VERSION, mandibular_angle_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[brow_ridge_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[mandibular_angle_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nMANDIBULAR_ANGLE（下颌后部局部转折）仅从一张可用的实际近90°单人侧面图判读，表情放松。"
    "同图须能追踪侧脸后下缘和朝下巴延伸的下颌缘，并能在相接处指认一段局部轮廓转折。"
    "同一个后部转折只归 C10；C09 仍可报告其他独立可辨的下颌缘可见段或与下巴的交接。"
    "下巴本身、耳前、颧颊、颈部褶线、发丝和阴影不能作为 C10 证据。遮挡、裁切或细节不足时记录限制，能力列表填空。"
    "正面和斜侧图也填空。仅允许 posterior_jaw_turn / contour / visible，每组最多一条，"
    "恰引用一张支持该能力的 left_profile 或 right_profile 图，side=unknown，reference=null。"
    "不输出正面宽度感、角度、大小、凸出程度、咬肌状态或左右比较。"
    "有能力但没有可发布观察用 partial/undetermined；缺能力用 unassessable/undetermined。"
    "C10 不输出 no_candidate_returned。"
)


PREAURICULAR_TRANSITION_REPORT_RULES = MANDIBULAR_ANGLE_REPORT_RULES.replace(
    "三十部位", "三十一部位").replace("三十键", "三十一键").replace(
    "30 个部位", "31 个部位").replace("MandibularAnglePairedCandidate", "PreauricularTransitionPairedCandidate").replace(
    mandibular_angle_region.RULES_VERSION, preauricular_transition_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[mandibular_angle_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[preauricular_transition_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nPREAURICULAR_TRANSITION（耳前侧颊衔接）仅从一张可用的实际近90°单人侧面图判读。"
    "同图须能定位外耳前缘与相邻侧颊，并连续追踪两者之间紧邻耳前的皮肤过渡。"
    "无需看到整个耳廓或追到下颌缘，不能跨图拼接。B06、C09、C10 的相邻目标可以独立报告，"
    "但不能用颧颊上段、下颌缘与下巴交接或下颌后部转折替代 D01 自己的过渡。"
    "耳轮、耳饰、鬓角和阴影不能作为过渡证据。头发、镜腿、裁切或低细节妨碍判读时记录适用限制，能力列表填空。"
    "正面和斜侧图也填空。仅允许 preauricular_cheek_transition / transition / continuous，每组最多一条，"
    "恰引用一张支持该能力的 left_profile 或 right_profile 图，side=unknown，reference=null。"
    "只描述可见过渡，不输出 interrupted、耳形、组织状态、左右比较或成因。"
    "有能力但无可发布观察用 partial/undetermined；缺能力用 unassessable/undetermined。"
    "D01 不输出 no_candidate_returned。"
    "\nB07 仅从侧面引用合规观察且缺少正面概览引用时，用 partial/candidate_observed。"
    "输入包含正面照片也不能视作已引用该图。保留实际有证据的侧面观察，禁止补造正面观察或引用。"
)


TEMPLE_CONTOUR_REPORT_RULES = PREAURICULAR_TRANSITION_REPORT_RULES.replace(
    "三十一部位", "三十二部位").replace("三十一键", "三十二键").replace(
    "31 个部位", "32 个部位").replace("PreauricularTransitionPairedCandidate", "TempleContourPairedCandidate").replace(
    preauricular_transition_region.RULES_VERSION, temple_contour_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[preauricular_transition_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[temple_contour_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nTEMPLE_CONTOUR（E04 太阳穴轮廓）只用一张可用的实际近90°单人侧面图。"
    "同图定位眉尾外上方颞侧皮肤，辨认与前上额侧及下方颧颊上缘的相邻位置，并独立追踪一段颞侧皮肤轮廓。"
    "A01 额侧、B06 颧颊、D01 耳前、发际、鬓角、镜腿、光影或背景边缘均不能替代 E04。"
    "不能跨图拼接；正面、斜侧和局部受遮挡、裁切、低细节妨碍判读时不声明支持能力。"
    "仅允许 temple_contour_segment / contour / visible，每组最多一条，恰引用一张支持该能力的"
    " left_profile 或 right_profile 图，side=unknown，reference=null。"
    "只描述可见轮廓，不推断凹陷、饱满程度、组织或左右差异。"
    "有能力但无可发布观察用 partial/undetermined；缺能力用 unassessable/undetermined。"
    "E04 不输出 no_candidate_returned。"
)


SKIN_TEXTURE_REPORT_RULES = TEMPLE_CONTOUR_REPORT_RULES.replace(
    "三十二部位", "三十三部位").replace("三十二键", "三十三键").replace(
    "32 个部位", "33 个部位").replace("TempleContourPairedCandidate", "SkinTexturePairedCandidate").replace(
    temple_contour_region.RULES_VERSION, skin_texture_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[temple_contour_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[skin_texture_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nSKIN_TEXTURE（D04 面颊粗略纹理）只从一张可用的实际正面图判读。"
    "子区 image_left_cheek_texture 和 image_right_cheek_texture 均按画面左右命名；side=unknown，reference=null。"
    "逐侧记录能力。仅在缩图中能辨认局部点状表面纹理时，填该子区的 texture 支持及 texture/visible 观察。"
    "每个子区最多一条，恰引用同一张 front。可见面颊但纹理模糊时仅列可见子区，不声明支持，原因填 low_detail。"
    "单侧纹理受限只写 SKIN_TEXTURE 项的 reason_codes；整张图均受限时才写照片级原因。"
    "例如正面图画面左侧纹理可辨、右侧模糊时，即使两块面颊都可见，"
    "supported_features 也只填 image_left_cheek_texture 的 features=[texture]，"
    "SKIN_TEXTURE 的 reason_codes=[low_detail]，仅提交左侧观察；不要因右侧模糊设置照片级 low_detail。"
    "双侧均声明支持时，部位级 reason_codes 留空，单独的 orientation_unknown 可保留。"
    "整张图存在照片级 low_detail、occluded 或 quality_limited 时，D04 不声明支持或观察。"
    "正面之外不声明能力。同组有两张正面时，只选择一张支持 D04 的图，不能跨图拼接。"
    "仅两区均有观察时 assessable；单区有观察用 partial/candidate_observed；"
    "有能力但无观察用 partial/undetermined；无能力用 unassessable/undetermined。"
    "不输出 no_candidate_returned、肤色、光滑、毛孔等级、病因或诊断。"
)


INNER_C_REPORT_RULES = SKIN_TEXTURE_REPORT_RULES.replace(
    "三十三部位", "三十四部位").replace("三十三键", "三十四键").replace(
    "33 个部位", "34 个部位").replace("SkinTexturePairedCandidate", "InnerCPairedCandidate").replace(
    "正面和近90度侧面仅为拍摄目标", "内 C 取证使用斜侧图，另一张可按目标选择正面或近90度侧面").replace(
    "visibility不是complete时，reason_codes必须非空，填写本图该部位实际受限原因。",
    "visibility不是complete时，reason_codes只填写有依据的受限原因；原因不明时必须保留字段并填空数组[]。").replace(
    "不要为了满足这些规则虚报可见性、支持属性或原因；无法判断时用unknown、空可见/支持列表和有依据的原因。",
    "不要为了满足这些规则虚报可见性、支持属性或原因；可见性不明时用unknown、空可见/支持列表，原因不明时不猜测。").replace(
    "只有部分子区可见时用 partial 并填写实际受限原因。",
    "只有部分子区可见时用 partial，reason_codes 按上述规则填写。").replace(
    "清空 visible_subregions 和 supported_features，并填写实际原因。",
    "清空 visible_subregions 和 supported_features，reason_codes 按上述规则填写。").replace(
    f"三十四部位合计最多 {inner_c_region.MAX_OBSERVATIONS} 条观察。",
    f"三十四部位合计最多 {inner_c_region.MAX_OBSERVATIONS} 条观察，这是契约硬上限。").replace(
    "达到上限即停止添加，无需为了凑数添加观察。",
    "生成达到 36 条即停止添加，无需为了凑数添加观察。").replace(
    "只用剩余额度补充有独立证据的观察，并遵守各部位上限；同一观察可有多图证据时按部位规则填写，不按照片重复计条。",
    "以全组合计最多 36 条为生成预算，给契约的 40 条硬上限留出 4 条余量。"
    "若 34 个部位各有一条主要观察，最多再补 2 条。只补能提供独立证据或必要覆盖的观察，并遵守各部位上限。"
    "同一观察可有多图证据时按部位规则填写，不按照片重复计条。"
    "输出前先数 observations，超过 36 条时优先删除附加观察，再按实际保留的观察调整部位引用和状态。").replace(
    skin_texture_region.RULES_VERSION, inner_c_region.RULES_VERSION).replace(
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[skin_texture_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":")),
    json.dumps({region: sorted(subregions) for region, subregions
                in VISION_CONTRACTS[inner_c_region.SCHEMA_VERSION].subregions.items()}, separators=(",", ":"))
) + (
    "\nINNER_C（A03 内 C 单段）仅从一张可用单人斜侧图判读，约46°为已审核样例角度，不估计精确角度。"
    "在靠镜头一侧定位眉头鼻侧毛发缘外的眉弓皮肤转折和鼻根凹弧最低点，"
    "仅在同图起止点与中段可独立连续追踪时声明支持能力。"
    "不沿眉毛边缘、遮挡后推断或用鼻侧阴影接线；鼻根最低点以下留给 B07。"
    "只看到 A02 眉弓局部或 B07 鼻根局部，不能替代两者之间可辨路径。"
    "仅允许 inner_brow_to_nasal_root / transition / continuous，每组最多一条，"
    "恰引用一张支持该能力的 left_oblique 或 right_oblique 图，side=unknown，reference=null。"
    "照片级低细节、遮挡或质量受限时，不声明内 C 能力。"
    "正面和近90°侧面不声明支持；有能力但无观察用 partial/undetermined，"
    "逐图 INNER_C 的 supported_features 仅允许 "
    '[{"subregion":"inner_brow_to_nasal_root","features":["transition"]}]。'
    "observed_view 为 front、left_profile、right_profile 或 unknown 时，此列表必须为空。"
    "contour、crease、shadow 以及混合属性均不用于内 C；逐图支持与观察证据必须分别核对。"
    "缺能力用 unassessable/undetermined。不输出 no_candidate_returned、外 C、整条双 C、评分或医学结论。"
)


def paired_schema_version(*, oral, jawline, midface, upper_lid=False, brow=False, forehead=False, glabella=False,
                          lateral_canthus=False, under_eye=False, brow_tail=False, eye_shape=False,
                          tear_trough=False, mentolabial=False, mouth_corner=False, perioral_lines=False, marionette_lines=False, pericommissural_fullness=False, cheek_hollow=False, malar_crease=False, malar_profile=False, forehead_profile=False, brow_ridge=False, mandibular_angle=False, preauricular_transition=False, temple_contour=False, skin_texture=False, inner_c=False):
    if inner_c:
        return inner_c_region.SCHEMA_VERSION
    if skin_texture:
        return skin_texture_region.SCHEMA_VERSION
    if temple_contour:
        return temple_contour_region.SCHEMA_VERSION
    if preauricular_transition:
        return preauricular_transition_region.SCHEMA_VERSION
    if mandibular_angle:
        return mandibular_angle_region.SCHEMA_VERSION
    if brow_ridge:
        return brow_ridge_region.SCHEMA_VERSION
    if forehead_profile:
        return forehead_profile_region.SCHEMA_VERSION
    if malar_profile:
        return malar_profile_region.SCHEMA_VERSION
    if malar_crease:
        return malar_crease_region.SCHEMA_VERSION
    if cheek_hollow:
        return cheek_hollow_region.SCHEMA_VERSION
    if pericommissural_fullness:
        return pericommissural_fullness_region.SCHEMA_VERSION
    if marionette_lines:
        return marionette_lines_region.SCHEMA_VERSION
    if perioral_lines:
        return perioral_lines_region.SCHEMA_VERSION
    if mouth_corner:
        return mouth_corner_region.SCHEMA_VERSION
    if mentolabial:
        return mentolabial_region.SCHEMA_VERSION
    if tear_trough:
        return tear_trough_region.SCHEMA_VERSION
    if eye_shape:
        return eye_shape_regions.SCHEMA_VERSION
    if brow_tail:
        return brow_tail_region.SCHEMA_VERSION
    if under_eye:
        return under_eye_region.SCHEMA_VERSION
    if lateral_canthus:
        return lateral_canthus_region.SCHEMA_VERSION
    if glabella:
        return glabella_region.SCHEMA_VERSION
    if forehead:
        return forehead_region.SCHEMA_VERSION
    if brow:
        return brow_region.SCHEMA_VERSION
    if upper_lid:
        return upper_lid_region.SCHEMA_VERSION
    if midface:
        return midface_regions.SCHEMA_VERSION
    if jawline:
        return jawline_region.SCHEMA_VERSION
    return oral_regions.SCHEMA_VERSION if oral else "meijian.vision.v1"


class _PairedStructuredAdapter(_VisionAdapter):
    """Preparation only; no ordinary caller can authorize or open a real wire."""

    _diagnose_provider_failure = True

    def __init__(self, config, photos, *, clock=monotonic, schema_version="meijian.vision.v1"):
        super().__init__(config, clock=clock)
        self._schema_version = schema_version
        self._photos_ref = weakref.ref(photos)
        self._initial_digest = _photo_digest(photos)
        self._bound_instructions = None
        self._retake_plan = None

    def _provenance(self, photos):
        versions = {"prompt_version": PROMPT_VERSION}
        for definition in (oral_regions, jawline_region, midface_regions, upper_lid_region,
                           brow_region, forehead_region, glabella_region, lateral_canthus_region,
                           under_eye_region, brow_tail_region, eye_shape_regions, tear_trough_region, mentolabial_region,
                           mouth_corner_region, perioral_lines_region, marionette_lines_region, pericommissural_fullness_region, cheek_hollow_region, malar_crease_region, malar_profile_region, forehead_profile_region, brow_ridge_region, mandibular_angle_region, preauricular_transition_region, temple_contour_region, skin_texture_region, inner_c_region):
            if self._schema_version == definition.SCHEMA_VERSION:
                versions = {"prompt_version": definition.PROMPT_VERSION,
                            "validator_version": definition.VALIDATOR_VERSION}
        return super()._provenance(photos).model_copy(update=versions)

    def _instructions(self, context):
        candidate_type = PAIRED_CONTRACTS[self._schema_version][0]
        rules_version = {
            "meijian.vision.v1": RETAKE_RULES_VERSION,
            oral_regions.SCHEMA_VERSION: oral_regions.RULES_VERSION,
            jawline_region.SCHEMA_VERSION: jawline_region.RULES_VERSION,
            midface_regions.SCHEMA_VERSION: midface_regions.RULES_VERSION,
            upper_lid_region.SCHEMA_VERSION: upper_lid_region.RULES_VERSION,
            brow_region.SCHEMA_VERSION: brow_region.RULES_VERSION,
            forehead_region.SCHEMA_VERSION: forehead_region.RULES_VERSION,
            glabella_region.SCHEMA_VERSION: glabella_region.RULES_VERSION,
            lateral_canthus_region.SCHEMA_VERSION: lateral_canthus_region.RULES_VERSION,
            under_eye_region.SCHEMA_VERSION: under_eye_region.RULES_VERSION,
            brow_tail_region.SCHEMA_VERSION: brow_tail_region.RULES_VERSION,
            eye_shape_regions.SCHEMA_VERSION: eye_shape_regions.RULES_VERSION,
            tear_trough_region.SCHEMA_VERSION: tear_trough_region.RULES_VERSION,
            mentolabial_region.SCHEMA_VERSION: mentolabial_region.RULES_VERSION,
            mouth_corner_region.SCHEMA_VERSION: mouth_corner_region.RULES_VERSION,
            perioral_lines_region.SCHEMA_VERSION: perioral_lines_region.RULES_VERSION,
            marionette_lines_region.SCHEMA_VERSION: marionette_lines_region.RULES_VERSION,
            pericommissural_fullness_region.SCHEMA_VERSION: pericommissural_fullness_region.RULES_VERSION,
            cheek_hollow_region.SCHEMA_VERSION: cheek_hollow_region.RULES_VERSION,
            malar_crease_region.SCHEMA_VERSION: malar_crease_region.RULES_VERSION,
            malar_profile_region.SCHEMA_VERSION: malar_profile_region.RULES_VERSION,
            forehead_profile_region.SCHEMA_VERSION: forehead_profile_region.RULES_VERSION,
            brow_ridge_region.SCHEMA_VERSION: brow_ridge_region.RULES_VERSION,
            mandibular_angle_region.SCHEMA_VERSION: mandibular_angle_region.RULES_VERSION,
            preauricular_transition_region.SCHEMA_VERSION: preauricular_transition_region.RULES_VERSION,
            temple_contour_region.SCHEMA_VERSION: temple_contour_region.RULES_VERSION,
            skin_texture_region.SCHEMA_VERSION: skin_texture_region.RULES_VERSION,
            inner_c_region.SCHEMA_VERSION: inner_c_region.RULES_VERSION,
        }[self._schema_version]
        system = (f"Return ONLY JSON matching {candidate_type.__name__}. Visible candidates only; never infer "
            "causes, diagnoses, treatment, dosage, coordinates, authorization, versions or final status. "
            f"Backend rules: {rules_version}. Backend exclusively generates limitations and retake requirements. Schema: "
            + json.dumps(candidate_type.model_json_schema(), ensure_ascii=True, separators=(",", ":")))
        rules = {
            "meijian.vision.v1": REPORT_RULES,
            oral_regions.SCHEMA_VERSION: ORAL_REPORT_RULES,
            jawline_region.SCHEMA_VERSION: JAWLINE_REPORT_RULES,
            midface_regions.SCHEMA_VERSION: MIDFACE_REPORT_RULES,
            upper_lid_region.SCHEMA_VERSION: UPPER_LID_REPORT_RULES,
            brow_region.SCHEMA_VERSION: BROW_REPORT_RULES,
            forehead_region.SCHEMA_VERSION: FOREHEAD_REPORT_RULES,
            glabella_region.SCHEMA_VERSION: GLABELLA_REPORT_RULES,
            lateral_canthus_region.SCHEMA_VERSION: LATERAL_CANTHUS_REPORT_RULES,
            under_eye_region.SCHEMA_VERSION: UNDER_EYE_REPORT_RULES,
            brow_tail_region.SCHEMA_VERSION: BROW_TAIL_REPORT_RULES,
            eye_shape_regions.SCHEMA_VERSION: EYE_SHAPE_REPORT_RULES,
            tear_trough_region.SCHEMA_VERSION: TEAR_TROUGH_REPORT_RULES,
            mentolabial_region.SCHEMA_VERSION: MENTOLABIAL_REPORT_RULES,
            mouth_corner_region.SCHEMA_VERSION: MOUTH_CORNER_REPORT_RULES,
            perioral_lines_region.SCHEMA_VERSION: PERIORAL_LINES_REPORT_RULES,
            marionette_lines_region.SCHEMA_VERSION: MARIONETTE_LINES_REPORT_RULES,
            pericommissural_fullness_region.SCHEMA_VERSION: PERICOMMISSURAL_FULLNESS_REPORT_RULES,
            cheek_hollow_region.SCHEMA_VERSION: CHEEK_HOLLOW_REPORT_RULES,
            malar_crease_region.SCHEMA_VERSION: MALAR_CREASE_REPORT_RULES,
            malar_profile_region.SCHEMA_VERSION: MALAR_PROFILE_REPORT_RULES,
            forehead_profile_region.SCHEMA_VERSION: FOREHEAD_PROFILE_REPORT_RULES,
            brow_ridge_region.SCHEMA_VERSION: BROW_RIDGE_REPORT_RULES,
            mandibular_angle_region.SCHEMA_VERSION: MANDIBULAR_ANGLE_REPORT_RULES,
            preauricular_transition_region.SCHEMA_VERSION: PREAURICULAR_TRANSITION_REPORT_RULES,
            temple_contour_region.SCHEMA_VERSION: TEMPLE_CONTOUR_REPORT_RULES,
            skin_texture_region.SCHEMA_VERSION: SKIN_TEXTURE_REPORT_RULES,
            inner_c_region.SCHEMA_VERSION: INNER_C_REPORT_RULES,
        }[self._schema_version]
        return system + "\n" + rules, json.dumps(context.request.model_dump(mode="json"), separators=(",", ":"))

    def create_context(self, photos, request):
        context = super().create_context(photos, request)
        self._bound_instructions = self._instructions(context)
        return context

    def _check_binding(self, photos, context):
        _require(context.request.schema_version == self._schema_version, "REMOTE_NOT_AUTHORIZED")
        _require(photos is self._photos_ref() and photos.is_open and len(photos.photos) == 2
            and _photo_digest(photos) == self._initial_digest, "PHOTO_SET_INVALID")
        super()._check_binding(photos, context)
        _require(self._bound_instructions is not None and self._instructions(context) == self._bound_instructions,
            "REMOTE_NOT_AUTHORIZED")

    def _check_candidate_contract(self, data):
        parse(PAIRED_CONTRACTS[self._schema_version][0], data)

    def _prepare_candidate(self, data, context):
        if self._schema_version in {mentolabial_region.SCHEMA_VERSION, mouth_corner_region.SCHEMA_VERSION,
                                    perioral_lines_region.SCHEMA_VERSION, marionette_lines_region.SCHEMA_VERSION, pericommissural_fullness_region.SCHEMA_VERSION, cheek_hollow_region.SCHEMA_VERSION, malar_crease_region.SCHEMA_VERSION, malar_profile_region.SCHEMA_VERSION, forehead_profile_region.SCHEMA_VERSION, brow_ridge_region.SCHEMA_VERSION, mandibular_angle_region.SCHEMA_VERSION, preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
            return prepare_mentolabial_candidate(data, context)
        return data

    def _validate_output(self, data, context):
        candidate = parse(PAIRED_CONTRACTS[self._schema_version][0], data)
        if self._schema_version in {preauricular_transition_region.SCHEMA_VERSION, temple_contour_region.SCHEMA_VERSION, skin_texture_region.SCHEMA_VERSION, inner_c_region.SCHEMA_VERSION}:
            candidate = limit_b07_profile_only_assessment(candidate, context)
        plan = generate_retake_plan(candidate, context)
        response = super()._validate_output(plan.candidate(candidate.model_dump()), context)
        # Keep the final gate unchanged, but identify a generated-plan defect
        # as backend work. Only its fixed retake context escapes the collector.
        invalid = False
        photo_ids = tuple(p.photo_id for p in context.request.photos)
        with collect_candidate_diagnostic(photo_ids=photo_ids, schema_version=response.schema_version) as diagnostic:
            try:
                validate_paired_retakes(response)
            except ContractValidationError:
                invalid = True
        if invalid:
            if diagnostic.detail is not None and diagnostic.detail.retake_context is not None:
                fields = asdict(diagnostic.detail.retake_context)
                if fields['photo_id'] is not None:
                    fields['photo_id'] = photo_ids[int(fields['photo_id'][1:]) - 1]
                capture_retake_failure('backend_retake_plan', **fields)
            check(False, 'backend_retake_plan')
        self._retake_plan = plan
        return response

    def _output_token_limit(self):
        if self._schema_version == inner_c_region.SCHEMA_VERSION:
            return inner_c_region.MAX_OUTPUT_TOKENS
        return super()._output_token_limit()

    def confirmation(self, photos, context):
        purpose = {
            "meijian.vision.v1": "paired_structured_face_report",
            oral_regions.SCHEMA_VERSION: "paired_oral_structured_face_report",
            jawline_region.SCHEMA_VERSION: "paired_jawline_structured_face_report",
            midface_regions.SCHEMA_VERSION: "paired_midface_structured_face_report",
            upper_lid_region.SCHEMA_VERSION: "paired_upper_lid_structured_face_report",
            brow_region.SCHEMA_VERSION: "paired_brow_structured_face_report",
            forehead_region.SCHEMA_VERSION: "paired_forehead_structured_face_report",
            glabella_region.SCHEMA_VERSION: "paired_glabella_structured_face_report",
            lateral_canthus_region.SCHEMA_VERSION: "paired_lateral_canthus_structured_face_report",
            under_eye_region.SCHEMA_VERSION: "paired_under_eye_structured_face_report",
            brow_tail_region.SCHEMA_VERSION: "paired_brow_tail_structured_face_report",
            eye_shape_regions.SCHEMA_VERSION: "paired_eye_shape_structured_face_report",
            tear_trough_region.SCHEMA_VERSION: "paired_tear_trough_structured_face_report",
            mentolabial_region.SCHEMA_VERSION: "paired_mentolabial_structured_face_report",
            mouth_corner_region.SCHEMA_VERSION: "paired_mouth_corner_structured_face_report",
            perioral_lines_region.SCHEMA_VERSION: "paired_perioral_lines_structured_face_report",
            marionette_lines_region.SCHEMA_VERSION: "paired_marionette_lines_structured_face_report",
            pericommissural_fullness_region.SCHEMA_VERSION: "paired_pericommissural_fullness_structured_face_report",
            cheek_hollow_region.SCHEMA_VERSION: "paired_cheek_hollow_structured_face_report",
            malar_crease_region.SCHEMA_VERSION: "paired_malar_crease_structured_face_report",
            malar_profile_region.SCHEMA_VERSION: "paired_malar_profile_structured_face_report",
            forehead_profile_region.SCHEMA_VERSION: "paired_forehead_profile_structured_face_report",
            brow_ridge_region.SCHEMA_VERSION: "paired_brow_ridge_structured_face_report",
            mandibular_angle_region.SCHEMA_VERSION: "paired_mandibular_angle_structured_face_report",
            preauricular_transition_region.SCHEMA_VERSION: "paired_preauricular_transition_structured_face_report",
            temple_contour_region.SCHEMA_VERSION: "paired_temple_contour_structured_face_report",
            skin_texture_region.SCHEMA_VERSION: "paired_skin_texture_structured_face_report",
            inner_c_region.SCHEMA_VERSION: "paired_inner_c_structured_face_report",
        }[self._schema_version]
        contract = PAIRED_CONTRACTS[self._schema_version][0].__name__
        content = f"two ordered normalized face PNGs; strict {contract} and backend retakes"
        if self._schema_version == inner_c_region.SCHEMA_VERSION:
            content += f"; max_tokens={self._output_token_limit()}"
        return replace(super().confirmation(photos, context), purpose=purpose,
            transfer_content=content,
            fee_notice="one paid attempt for both photos; zero retries; failure may be billed; retention/training unknown")

    def authorize(self, *args, **kwargs):
        raise ProviderError("REMOTE_NOT_AUTHORIZED")

    def _new_transport(self, tls):
        raise ProviderError("REMOTE_NOT_AUTHORIZED")


class _GuiPairedReportSession(_GuiStructuredReportSession):
    """Reuse only Core-03 result projection/binding, with a separate pair lifecycle."""

    def __init__(self, selected_paths, *, declarations, views, mirrors, config, clock=monotonic,
                 preprocess_config=None, oral=False, jawline=False, midface=False, upper_lid=False, brow=False,
                 forehead=False, glabella=False, lateral_canthus=False, under_eye=False, brow_tail=False,
                 eye_shape=False, tear_trough=False, mentolabial=False, mouth_corner=False, perioral_lines=False, marionette_lines=False, pericommissural_fullness=False, cheek_hollow=False, malar_crease=False, malar_profile=False, forehead_profile=False, brow_ridge=False, mandibular_angle=False, preauricular_transition=False, temple_contour=False, skin_texture=False, inner_c=False, raw_images=None):
        self._lock, self._clock = RLock(), clock
        self._photos = self._execution = None
        self._thumbnails = {}
        self._result = self._view = self._signature = None
        self._retake_plan = self._retake_snapshot = None
        self._closed = self._used = self._admitted = False
        try:
            _require(type(declarations) is Declarations, "REMOTE_NOT_AUTHORIZED")
            declarations = Declarations.model_validate(declarations)
            _require(declarations.processing_consent and declarations.transfer_consent and declarations.adult_confirmed
                and declarations.same_person_same_session and declarations.photo_source in {"self", "authorized_subject"},
                "REMOTE_NOT_AUTHORIZED")
            _require(type(config) is ProviderConfig and config.model_id == "DeepSeek-V4.1-Flash", "MODEL_CONFIG_INVALID")
            _require(type(views) in {tuple, list} and type(mirrors) in {tuple, list}
                and len(views) == len(mirrors) == 2, "REMOTE_NOT_AUTHORIZED")
            modes = (oral, jawline, midface, upper_lid, brow, forehead, glabella,
                     lateral_canthus, under_eye, brow_tail, eye_shape, tear_trough, mentolabial, mouth_corner,
                     perioral_lines, marionette_lines, pericommissural_fullness, cheek_hollow, malar_crease, malar_profile, forehead_profile, brow_ridge, mandibular_angle, preauricular_transition, temple_contour, skin_texture, inner_c)
            _require(all(type(mode) is bool for mode in modes) and sum(modes) <= 1, "REMOTE_NOT_AUTHORIZED")
            version = paired_schema_version(oral=oral, jawline=jawline, midface=midface,
                                            upper_lid=upper_lid, brow=brow, forehead=forehead, glabella=glabella,
                                            lateral_canthus=lateral_canthus, under_eye=under_eye, brow_tail=brow_tail,
                                            eye_shape=eye_shape, tear_trough=tear_trough, mentolabial=mentolabial,
                                            mouth_corner=mouth_corner, perioral_lines=perioral_lines,
                                            marionette_lines=marionette_lines, pericommissural_fullness=pericommissural_fullness,
                                            cheek_hollow=cheek_hollow, malar_crease=malar_crease, malar_profile=malar_profile, forehead_profile=forehead_profile, brow_ridge=brow_ridge, mandibular_angle=mandibular_angle, preauricular_transition=preauricular_transition, temple_contour=temple_contour, skin_texture=skin_texture, inner_c=inner_c)
            contract = VISION_CONTRACTS[version]
            request = parse(contract.request, dict(
                schema_version=version, requested_regions=list(contract.subregions),
                photos=[dict(photo_id=f"P{i + 1:02}", declared_view=views[i], declared_mirror=mirrors[i]) for i in range(2)],
                declarations=declarations.model_dump()))
            if temple_contour or skin_texture or inner_c:
                fixed = PreprocessConfig("max_edge_1280")
                _require(preprocess_config is None or preprocess_config == fixed, "PHOTO_SET_INVALID")
                preprocess_config = fixed
                config = replace(config, timeout_seconds=temple_contour_region.RESPONSE_TIMEOUT_SECONDS)
            _require(raw_images is None or (selected_paths is None and type(raw_images) in {list, tuple} and len(raw_images) == 2), "PHOTO_SET_INVALID")
            self._photos = (load_selected_photos(selected_paths, preprocess_config) if raw_images is None
                            else load_photos(raw_images, preprocess_config))
            self._adapter = self._prepared_adapter = _PairedStructuredAdapter(config, self._photos, clock=clock,
                schema_version=version)
            self._context = self._adapter.create_context(self._photos, request)
            self._snapshot = self._context.model_dump(mode="python")
            self._request_id = self._context.request_id
            self._confirmation = self._adapter.confirmation(self._photos, self._context)
            self._instructions = self._adapter._bound_instructions
            self.metadata = tuple(p.metadata for p in self._photos.photos)
            self.timeout_seconds = config.timeout_seconds
            self.max_output_tokens = self._adapter._output_token_limit()
            # Reuse the exact Provider budget check before offering any confirmation.
            # The bounded encoded body is transient; no payload is retained here.
            self.request_bytes = len(self._adapter._request_body(self._photos, self._context))
            self._challenge = "PAIR CONFIRM " + secrets.token_hex(16)
            self._deadline = clock() + AUTHORIZATION_TTL_SECONDS
            for photo in self._photos.photos:
                with BytesIO(photo.read_bytes()) as data, Image.open(data) as image:
                    image.thumbnail((2048, 2048))
                    self._thumbnails[photo.metadata.photo_id] = image.copy()
        except BaseException:
            self.close()
            raise
        finally:
            selected_paths = raw_images = declarations = views = mirrors = config = preprocess_config = None

    def preview_image(self, photo_id):
        with self._lock:
            _require(not self._closed and photo_id in self._thumbnails, "EXECUTION_CANCELLED")
            return self._thumbnails[photo_id].copy()

    @property
    def prompt_version(self):
        return self._snapshot["provenance"]["prompt_version"]

    def evidence_image(self, actual_result, *, region_code, observation_id, photo_id):
        """A copy of this result's bound evidence, never a new file read or send."""
        with self._lock:
            _require(not self._closed, "EXECUTION_CANCELLED")
            report = self.project(actual_result)
            region = next((r for r in report.regions if r.code == region_code), None)
            if report.status not in {"completed", "partial"} or region is None or region.conclusion not in {
                    "candidate_observed", "no_candidate_returned"}:
                raise StructuredReportError()
            if observation_id is None:
                allowed = region.evidence_photo_ids
            else:
                obs = next((o for o in region.observations if o.observation_id == observation_id), None)
                if obs is None:
                    raise StructuredReportError()
                allowed = tuple(e.photo_id for e in obs.evidence)
            if photo_id not in allowed:
                raise StructuredReportError()
            return self.preview_image(photo_id)

    def execute_once(self, typed_challenge):
        claimed = False
        adapter = None
        local_phase = "local_prepare"
        try:
            with self._lock:
                _require(not self._used, "EXECUTION_USED")
                _require(not self._closed, "EXECUTION_CANCELLED")
                self._used, claimed = True, True
                _require(type(typed_challenge) is str and typed_challenge == self._challenge, "REMOTE_NOT_AUTHORIZED")
                _require(self._clock() < self._deadline, "AUTHORIZATION_EXPIRED")
                with self._photos._lock:
                    _require(self._adapter is self._prepared_adapter
                        and self._context.model_dump() == self._snapshot, "REMOTE_NOT_AUTHORIZED")
                    _require(self._adapter.config.version == self._confirmation.config_version, "CONFIG_CHANGED")
                    _require(self._adapter.confirmation(self._photos, self._context) == self._confirmation,
                        "REMOTE_NOT_AUTHORIZED")

                    class GuiPairedAdapter(_PairedStructuredAdapter):
                        _remote = True

                        def _new_transport(self, tls):
                            return httpx.HTTPTransport(verify=tls, trust_env=False, retries=0,
                                limits=httpx.Limits(max_connections=1, max_keepalive_connections=0))

                    adapter = GuiPairedAdapter(self._adapter.config, self._photos, clock=self._clock,
                        schema_version=self._context.request.schema_version)
                    adapter._bound_instructions = self._instructions
                    execution = _VisionAdapter.authorize(adapter, self._photos, self._context,
                        processing_approved=True, transfer_approved=True)
                    self._execution = execution
            local_phase = "local_execution"
            executed = adapter.execute(execution)
            local_phase = "local_report"
            result = replace(_report(executed, self._context), data_kind="remote_face_pilot",
                remote_api_called=executed.remote_api_called)
        except ProviderError as error:
            code = str(error)
            result = self._failure(code, failure_phase=local_phase if code == "PROVIDER_ERROR" else None)
        except Exception:
            result = self._failure("PROVIDER_ERROR", failure_phase=local_phase)
        finally:
            if claimed:
                self._photos.close()
        with self._lock:
            if self._closed:
                return self._failure("EXECUTION_CANCELLED")
            if claimed:
                self._retake_plan = adapter._retake_plan if adapter is not None and result._response is not None else None
                self._retake_snapshot = astuple(self._retake_plan) if self._retake_plan is not None else None
                self._view = self._build_view(result)
                self._signature = _signature(result)
                self._result = result
        return result

    def _build_view(self, result):
        view = super()._build_view(result)
        if result._response is not None:
            _require(self._retake_plan is not None and self._retake_plan.version ==
                PAIRED_CONTRACTS[self._context.request.schema_version][1],
                "MODEL_OUTPUT_INVALID")
            detail = (f"\n补拍建议由后端生成；规则版本：{self._retake_plan.version}。"
                "\n有候选部位的证据汇总由后端根据本部位逐条观察计算，未改写观察及其证据。")
            for region in self._retake_plan.incomplete_regions:
                detail += (f"\n{region}：assessment_incomplete；全组能力记录已覆盖要求，"
                    "保留原受限状态及观察引用，未据此要求补拍；不代表正常。")
            for item in self._retake_plan.items:
                detail += (f"\n{item.region_code}/{item.subregion or 'all'}：{item.action_code}；"
                    f"依据：{item.source}/{item.reason}；照片：{item.photo_id or '集合'}；"
                    f"允许视角：{','.join(item.allowed_views) or 'unknown'}。")
            return replace(view, notice=view.notice + "；补拍建议由后端生成。", full_text=view.full_text + detail)
        return view

    def project(self, report):
        current = astuple(self._retake_plan) if self._retake_plan is not None else None
        if current != self._retake_snapshot:
            raise StructuredReportError()
        return super().project(report)

    def project_guidance(self, actual_result):
        """Read guidance only for the live, unchanged result; never authorize a send."""
        with self._lock:
            report = self.project(actual_result)
            return build_paired_guidance(report, self._retake_plan, schema_version=self._context.request.schema_version)

    def project_explanation(self, actual_result, *, observation_id, release_version=None):
        """Read local knowledge for this unchanged result; never send or cache."""
        from .knowledge_retrieval import _retrieve
        with self._lock:
            report = self.project(actual_result)
            return _retrieve(report, self._context.request.schema_version, observation_id,
                             release_version=release_version)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            execution = self._execution
            if execution is not None:
                execution.cancel()
            if self._photos is not None:
                self._photos.close()
            if execution is not None:
                with execution._lock:
                    self._admitted = execution._remote_api_called
            for image in self._thumbnails.values():
                image.close()
            self._thumbnails.clear()
            self._execution = self._result = self._view = self._signature = None
            self._retake_plan = self._retake_snapshot = None

    def __repr__(self):
        return "_GuiPairedReportSession(<restricted>)"
