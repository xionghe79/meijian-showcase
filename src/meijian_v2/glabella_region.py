"""Photo-visible glabellar target for the thirteen-region experiment."""

from types import MappingProxyType

from . import forehead_region, midface_regions

SCHEMA_VERSION = "meijian.vision.v8"
DICTIONARY_VERSION = "meijian.region.glabella.v1"
PROMPT_VERSION = "meijian.report.paired.glabella.prompt.v2"
VALIDATOR_VERSION = "meijian.vision.validator.glabella.v1"
RULES_VERSION = "meijian.retake.rules.glabella.v1"
REGION = "GLABELLA"
TARGET = midface_regions.MidfaceTarget("眉间", "glabellar_skin_line", "眉间线条可见段",
                                     "crease", "visible",
                                     "本次正面照片中，两眉之间可辨认出一段皮肤表面线条。")
FRONT_TARGETS = MappingProxyType(dict(forehead_region.FRONT_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(forehead_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
