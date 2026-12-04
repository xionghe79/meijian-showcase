"""Photo-visible local surface fullness below and outward from the mouth corner for the local experiment."""

from types import MappingProxyType

from . import marionette_lines_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v18"
DICTIONARY_VERSION = "meijian.region.pericommissural-fullness.v1"
PROMPT_VERSION = "meijian.report.paired.pericommissural-fullness.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.pericommissural-fullness.v1"
RULES_VERSION = "meijian.retake.rules.pericommissural-fullness.v1"
MAX_OBSERVATIONS = 32
ALIASES = ("嘟嘟肉",)
REGION = "PERICOMMISSURAL_FULLNESS"
TARGET = MidfaceTarget("口角囊袋", "lower_outer_mouth_corner", "口角外下方", "contour", "visible",
                       "本次正面照片中，一处口角外下方可见局部凸起轮廓。")
FRONT_TARGETS = MappingProxyType(dict(marionette_lines_region.FRONT_TARGETS) | {REGION: TARGET})
SINGLE_TARGETS = MappingProxyType(dict(marionette_lines_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(marionette_lines_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
