"""Photo-visible under-eye target for the fifteen-region experiment."""

from types import MappingProxyType

from . import lateral_canthus_region, midface_regions

SCHEMA_VERSION = "meijian.vision.v10"
DICTIONARY_VERSION = "meijian.region.under-eye.v1"
PROMPT_VERSION = "meijian.report.paired.under-eye.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.under-eye.v1"
RULES_VERSION = "meijian.retake.rules.under-eye.v1"
REGION = "PERIORBITAL"
TARGET = midface_regions.MidfaceTarget("眼下明暗", "under_eye_surface", "眼下可见皮肤",
                                     "shadow", "darker",
                                     "本次正面照片中，一处眼下皮肤较同图邻近皮肤暗。")
FRONT_TARGETS = MappingProxyType(dict(lateral_canthus_region.FRONT_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(lateral_canthus_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
