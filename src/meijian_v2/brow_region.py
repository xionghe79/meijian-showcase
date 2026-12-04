"""Photo-visible eyebrow target for the eleven-region experiment."""

from types import MappingProxyType

from . import midface_regions, upper_lid_region

SCHEMA_VERSION = "meijian.vision.v6"
DICTIONARY_VERSION = "meijian.region.brow.v1"
PROMPT_VERSION = "meijian.report.paired.brow.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.brow.v1"
RULES_VERSION = "meijian.retake.rules.brow.v1"
REGION = "BROW"
TARGET = midface_regions.MidfaceTarget("眉部", "brow_hair_outline", "眉毛可见外缘", "contour", "rounded",
                                     "本次正面照片中，一处可见眉缘呈圆缓弧线。")
FRONT_TARGETS = MappingProxyType(dict(upper_lid_region.FRONT_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(upper_lid_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
