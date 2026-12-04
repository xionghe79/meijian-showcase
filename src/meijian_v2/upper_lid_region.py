"""Photo-visible upper eyelid target for the ten-region experiment."""

from types import MappingProxyType

from . import midface_regions

SCHEMA_VERSION = "meijian.vision.v5"
DICTIONARY_VERSION = "meijian.region.upper-lid.v1"
PROMPT_VERSION = "meijian.report.paired.upper-lid.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.upper-lid.v1"
RULES_VERSION = "meijian.retake.rules.upper-lid.v1"
REGION = "UPPER_EYELID"
TARGET = midface_regions.MidfaceTarget("上睑", "upper_eyelid_fold", "上睑折线可见段", "crease", "visible",
                                     "本次正面照片中，一处上睑可辨认出一段皮肤表面折线。")
FRONT_TARGETS = MappingProxyType(dict(midface_regions.TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType({
    midface_regions.SCHEMA_VERSION: midface_regions.TARGETS,
    SCHEMA_VERSION: FRONT_TARGETS,
})
