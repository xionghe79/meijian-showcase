"""Photo-visible visible malar contour in profile for the local experiment."""

from types import MappingProxyType

from . import malar_crease_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v21"
DICTIONARY_VERSION = "meijian.region.malar-profile.v1"
PROMPT_VERSION = "meijian.report.paired.malar-profile.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.malar-profile.v1"
RULES_VERSION = "meijian.retake.rules.malar-profile.v1"
MAX_OBSERVATIONS = 32
ALIASES = ("颧骨与颧弓外观",)
VIEWS = ("left_profile", "right_profile")
REGION = "MALAR_PROFILE"
TARGET = MidfaceTarget("颧颊侧面轮廓", "lateral_malar_contour", "颧颊外侧上段", "contour", "visible",
                       "本次侧面照片中，可辨认出一段颧颊外侧上段轮廓及其与相邻侧颊的过渡。")
SINGLE_TARGETS = MappingProxyType(dict(malar_crease_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(malar_crease_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: malar_crease_region.FRONT_TARGETS,
})
