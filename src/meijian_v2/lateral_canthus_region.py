"""Photo-visible outer-eye target for the fourteen-region experiment."""

from types import MappingProxyType

from . import glabella_region, midface_regions

SCHEMA_VERSION = "meijian.vision.v9"
DICTIONARY_VERSION = "meijian.region.lateral-canthus.v1"
PROMPT_VERSION = "meijian.report.paired.lateral-canthus.prompt.v3"
VALIDATOR_VERSION = "meijian.vision.validator.lateral-canthus.v2"
RULES_VERSION = "meijian.retake.rules.lateral-canthus.v1"
REGION = "LATERAL_CANTHUS"
TARGET = midface_regions.MidfaceTarget("外眼角", "lateral_canthus_skin_line", "外眼角外侧皮肤细线",
                                     "crease", "visible",
                                     "本次正面照片中，一处外眼角外侧皮肤可辨认出一段细线。")
FRONT_TARGETS = MappingProxyType(dict(glabella_region.FRONT_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(glabella_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
