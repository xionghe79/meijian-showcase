"""Photo-visible brow-tail target for the sixteen-region experiment."""

from types import MappingProxyType

from . import midface_regions, under_eye_region

SCHEMA_VERSION = "meijian.vision.v11"
DICTIONARY_VERSION = "meijian.region.brow-tail.v1"
PROMPT_VERSION = "meijian.report.paired.brow-tail.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.brow-tail.v1"
RULES_VERSION = "meijian.retake.rules.brow-tail.v1"
REGION = "BROW_TAIL"
TARGET = midface_regions.MidfaceTarget("眉尾", "brow_tail_outline", "眉尾可见外缘",
                                     "transition", "continuous",
                                     "本次正面照片中，一处眉尾的可见外缘与相邻眉身连续衔接。")
FRONT_TARGETS = MappingProxyType(dict(under_eye_region.FRONT_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(under_eye_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
