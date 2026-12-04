"""Photo-visible brow-area surface contour in profile for the local experiment."""

from types import MappingProxyType

from . import forehead_profile_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v23"
DICTIONARY_VERSION = "meijian.region.brow-ridge.v1"
PROMPT_VERSION = "meijian.report.paired.brow-ridge.prompt.v2"
VALIDATOR_VERSION = "meijian.vision.validator.brow-ridge.v2"
RULES_VERSION = "meijian.retake.rules.brow-ridge.v1"
MAX_OBSERVATIONS = 40
ALIASES = ("眉弓",)
VIEWS = ("left_profile", "right_profile")
REGION = "BROW_RIDGE"
TARGET = MidfaceTarget("眉上局部轮廓", "supraorbital_surface_contour", "眉上与眼眶上方过渡区", "contour", "visible",
                       "本次侧面照片中，眉上方靠近眼眶处可辨认出一段局部皮肤轮廓。")
SINGLE_TARGETS = MappingProxyType(dict(forehead_profile_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(forehead_profile_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: forehead_profile_region.FRONT_TARGETS_BY_VERSION[forehead_profile_region.SCHEMA_VERSION],
})
