"""Visible lip-edge junction for the twenty-one-region experiment."""

from types import MappingProxyType

from . import mentolabial_region, tear_trough_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v15"
DICTIONARY_VERSION = "meijian.region.mouth-corner.v1"
PROMPT_VERSION = "meijian.report.paired.mouth-corner.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.mouth-corner.v3"
RULES_VERSION = "meijian.retake.rules.mouth-corner.v2"
REGION = "MOUTH_CORNER"
TARGET = MidfaceTarget("口角形态", "oral_commissure", "口角交会处", "contour", "visible",
                       "本次正面照片中，一处口角的上下唇外缘交会轮廓可辨。")
FRONT_TARGETS = MappingProxyType(dict(tear_trough_region.FRONT_TARGETS) | {REGION: TARGET})
SINGLE_TARGETS = MappingProxyType(dict(mentolabial_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(mentolabial_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
