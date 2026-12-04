"""Photo-visible forehead target for the twelve-region experiment."""

from types import MappingProxyType

from . import brow_region, midface_regions

SCHEMA_VERSION = "meijian.vision.v7"
DICTIONARY_VERSION = "meijian.region.forehead.v1"
PROMPT_VERSION = "meijian.report.paired.forehead.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.forehead.v1"
RULES_VERSION = "meijian.retake.rules.forehead.v1"
REGION = "FOREHEAD"
TARGET = midface_regions.MidfaceTarget("额部", "forehead_transverse_skin_line", "额部横线可见段",
                                     "crease", "visible",
                                     "本次正面照片中，额部可辨认出一段横向皮肤表面线条。")
FRONT_TARGETS = MappingProxyType(dict(brow_region.FRONT_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(brow_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
