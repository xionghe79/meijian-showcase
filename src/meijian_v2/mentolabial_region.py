"""Photo-visible central lower-lip-to-chin fold for the twenty-region experiment."""

from types import MappingProxyType

from . import tear_trough_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v14"
DICTIONARY_VERSION = "meijian.region.mentolabial.v1"
PROMPT_VERSION = "meijian.report.paired.mentolabial.prompt.v3"
VALIDATOR_VERSION = "meijian.vision.validator.mentolabial.v5"
RULES_VERSION = "meijian.retake.rules.mentolabial.v1"
REGION = "MENTOLABIAL_TRANSITION"
VIEWS = ("left_profile", "right_profile")
SIDE = "midline"
CAPABILITY_BLOCKERS = frozenset({"occluded", "low_detail", "quality_limited", "missing_view",
                                "view_conflict", "conflicting_views"})
TARGET = MidfaceTarget("下唇至颏部过渡", "central_mentolabial_fold", "唇下中央皮肤折线",
                       "crease", "visible", "本次侧面照片中，下唇与颏部之间可辨认出一段皮肤折线。")
SINGLE_TARGETS = MappingProxyType(dict(tear_trough_region.FRONT_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(tear_trough_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: tear_trough_region.FRONT_TARGETS,
})
