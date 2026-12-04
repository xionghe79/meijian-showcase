"""Photo-visible posterior jaw turn in profile for the local experiment."""

from types import MappingProxyType

from . import brow_ridge_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v24"
DICTIONARY_VERSION = "meijian.region.mandibular-angle.v1"
PROMPT_VERSION = "meijian.report.paired.mandibular-angle.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.mandibular-angle.v1"
RULES_VERSION = "meijian.retake.rules.mandibular-angle.v1"
MAX_OBSERVATIONS = 40
ALIASES = ("下颌角与面宽",)
VIEWS = ("left_profile", "right_profile")
REGION = "MANDIBULAR_ANGLE"
TARGET = MidfaceTarget("下颌后部局部转折", "posterior_jaw_turn", "下颌后部转折段", "contour", "visible",
                       "本次侧面照片中，下颌后部可辨认出一段局部轮廓转折。")
SINGLE_TARGETS = MappingProxyType(dict(brow_ridge_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(brow_ridge_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: brow_ridge_region.FRONT_TARGETS_BY_VERSION[brow_ridge_region.SCHEMA_VERSION],
})
