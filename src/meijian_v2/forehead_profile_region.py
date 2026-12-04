"""Photo-visible visible forehead contour in profile for the local experiment."""

from types import MappingProxyType

from . import malar_profile_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v22"
DICTIONARY_VERSION = "meijian.region.forehead-profile.v1"
PROMPT_VERSION = "meijian.report.paired.forehead-profile.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.forehead-profile.v1"
RULES_VERSION = "meijian.retake.rules.forehead-profile.v1"
MAX_OBSERVATIONS = 32
ALIASES = ("额部与额结节",)
VIEWS = ("left_profile", "right_profile")
REGION = "FOREHEAD_PROFILE"
TARGET = MidfaceTarget("额部侧面轮廓", "forehead_profile_segment", "额部侧面可见段", "contour", "rounded",
                       "本次侧面照片中，额部一段可见轮廓较圆缓。")
SINGLE_TARGETS = MappingProxyType(dict(malar_profile_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(malar_profile_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: malar_profile_region.FRONT_TARGETS_BY_VERSION[malar_profile_region.SCHEMA_VERSION],
})
