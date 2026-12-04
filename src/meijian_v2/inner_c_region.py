"""Photo-visible inner brow-to-nasal-root skin transition for A03."""

from types import MappingProxyType

from . import skin_texture_region, temple_contour_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v28"
DICTIONARY_VERSION = "meijian.region.inner-c.v1"
PROMPT_VERSION = "meijian.report.paired.inner-c.prompt.v4"
VALIDATOR_VERSION = "meijian.vision.validator.inner-c.v6"
RULES_VERSION = "meijian.retake.rules.inner-c.v1"
MAX_OBSERVATIONS = 40
MAX_OUTPUT_TOKENS = 12288
VIEWS = ("left_oblique", "right_oblique")
REGION = "INNER_C"
TARGET = MidfaceTarget("内 C 单段", "inner_brow_to_nasal_root", "眉弓鼻侧至鼻根交接段",
                       "transition", "continuous",
                       "本次斜侧照片中，可连续追踪一段眉弓鼻侧至鼻根的可见皮肤轮廓。")
SINGLE_TARGETS = MappingProxyType(dict(temple_contour_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(skin_texture_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: skin_texture_region.FRONT_TARGETS_BY_VERSION[skin_texture_region.SCHEMA_VERSION],
})
