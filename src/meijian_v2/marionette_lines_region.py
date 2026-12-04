"""Photo-visible independent skin crease below the mouth corner for the local experiment."""

from types import MappingProxyType

from . import perioral_lines_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v17"
DICTIONARY_VERSION = "meijian.region.marionette-lines.v1"
PROMPT_VERSION = "meijian.report.paired.marionette-lines.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.marionette-lines.v1"
RULES_VERSION = "meijian.retake.rules.marionette-lines.v1"
MAX_OBSERVATIONS = 32
REGION = "MARIONETTE_LINES"
TARGET = MidfaceTarget("木偶纹", "mouth_corner_lower_crease", "口角下方皮肤", "crease", "visible",
                       "本次正面照片中，一处口角下方可辨认出一段皮肤折线。")
FRONT_TARGETS = MappingProxyType(dict(perioral_lines_region.FRONT_TARGETS) | {REGION: TARGET})
SINGLE_TARGETS = MappingProxyType(dict(perioral_lines_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(perioral_lines_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
