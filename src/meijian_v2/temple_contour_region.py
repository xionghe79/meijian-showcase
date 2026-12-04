"""Photo-visible temple skin contour in profile for the local experiment."""

from types import MappingProxyType

from . import preauricular_transition_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v26"
DICTIONARY_VERSION = "meijian.region.temple-contour.v1"
PROMPT_VERSION = "meijian.report.paired.temple-contour.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.temple-contour.v1"
RULES_VERSION = "meijian.retake.rules.temple-contour.v1"
MAX_OBSERVATIONS = 40
RESPONSE_TIMEOUT_SECONDS = 60
VIEWS = ("left_profile", "right_profile")
REGION = "TEMPLE_CONTOUR"
TARGET = MidfaceTarget("太阳穴轮廓", "temple_contour_segment", "颞侧皮肤轮廓段", "contour", "visible",
                       "本次侧面照片中，可辨认出一段太阳穴区域的皮肤轮廓。")
SINGLE_TARGETS = MappingProxyType(dict(preauricular_transition_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(preauricular_transition_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: preauricular_transition_region.FRONT_TARGETS_BY_VERSION[preauricular_transition_region.SCHEMA_VERSION],
})
