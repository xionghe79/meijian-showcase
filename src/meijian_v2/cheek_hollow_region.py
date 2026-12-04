"""Photo-visible local inward cheek contour for the local experiment."""

from types import MappingProxyType

from . import pericommissural_fullness_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v19"
DICTIONARY_VERSION = "meijian.region.cheek-hollow.v1"
PROMPT_VERSION = "meijian.report.paired.cheek-hollow.prompt.v2"
VALIDATOR_VERSION = "meijian.vision.validator.cheek-hollow.v1"
RULES_VERSION = "meijian.retake.rules.cheek-hollow.v1"
MAX_OBSERVATIONS = 32
REGION = "CHEEK_HOLLOW"
TARGET = MidfaceTarget("颊凹", "cheek_hollow_area", "颊面局部内收区", "contour", "inward",
                       "本次正面照片中，一处颊部可见局部内收轮廓。")
FRONT_TARGETS = MappingProxyType(dict(pericommissural_fullness_region.FRONT_TARGETS) | {REGION: TARGET})
SINGLE_TARGETS = MappingProxyType(dict(pericommissural_fullness_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(pericommissural_fullness_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
