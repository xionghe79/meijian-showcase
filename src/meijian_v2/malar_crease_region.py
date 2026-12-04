"""Photo-visible oblique malar skin crease for the local experiment."""

from types import MappingProxyType

from . import cheek_hollow_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v20"
DICTIONARY_VERSION = "meijian.region.malar-crease.v1"
PROMPT_VERSION = "meijian.report.paired.malar-crease.prompt.v3"
VALIDATOR_VERSION = "meijian.vision.validator.malar-crease.v1"
RULES_VERSION = "meijian.retake.rules.malar-crease.v1"
MAX_OBSERVATIONS = 32
ALIASES = ("印第安纹",)
REGION = "MALAR_CREASE"
TARGET = MidfaceTarget("颧颊斜向折线", "oblique_malar_crease", "颧颊过渡区", "crease", "visible",
                       "本次正面照片中，一处颧颊区域可辨认出一段斜向皮肤折线。")
FRONT_TARGETS = MappingProxyType(dict(cheek_hollow_region.FRONT_TARGETS) | {REGION: TARGET})
SINGLE_TARGETS = MappingProxyType(dict(cheek_hollow_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(cheek_hollow_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
