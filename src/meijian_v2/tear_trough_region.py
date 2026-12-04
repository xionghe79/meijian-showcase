"""Photo-visible inner under-eye fold for the nineteen-region experiment."""

from types import MappingProxyType

from . import eye_shape_regions, midface_regions

SCHEMA_VERSION = "meijian.vision.v13"
DICTIONARY_VERSION = "meijian.region.tear-trough.v1"
PROMPT_VERSION = "meijian.report.paired.tear-trough.prompt.v2"
VALIDATOR_VERSION = "meijian.vision.validator.tear-trough.v1"
RULES_VERSION = "meijian.retake.rules.tear-trough.v1"
REGION = "TEAR_TROUGH"
TARGET = midface_regions.MidfaceTarget("眼下内侧折线", "inner_under_eye_fold", "眼下内侧皮肤折线",
                                     "crease", "visible",
                                     "本次正面照片中，一处眼下内侧向上颊过渡处可辨认出一段皮肤折线。")
FRONT_TARGETS = MappingProxyType(dict(eye_shape_regions.FRONT_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(eye_shape_regions.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
