"""Photo-visible short upper perioral skin crease for the local experiment."""

from types import MappingProxyType

from . import mouth_corner_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v16"
DICTIONARY_VERSION = "meijian.region.perioral-lines.v1"
PROMPT_VERSION = "meijian.report.paired.perioral-lines.prompt.v2"
VALIDATOR_VERSION = "meijian.vision.validator.perioral-lines.v2"
RULES_VERSION = "meijian.retake.rules.perioral-lines.v1"
MAX_OBSERVATIONS = 32
REGION = "PERIORAL_LINES"
TARGET = MidfaceTarget("口周纹", "upper_perioral_skin", "上唇红缘外皮肤", "crease", "visible",
                       "本次正面照片中，上唇红缘外侧的皮肤上可辨认出一段短折线。")
FRONT_TARGETS = MappingProxyType(dict(mouth_corner_region.FRONT_TARGETS) | {REGION: TARGET})
SINGLE_TARGETS = MappingProxyType(dict(mouth_corner_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(mouth_corner_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
