"""Photo-visible ear-to-cheek transition in profile for the local experiment."""

from types import MappingProxyType

from . import mandibular_angle_region
from .midface_regions import MidfaceTarget

SCHEMA_VERSION = "meijian.vision.v25"
DICTIONARY_VERSION = "meijian.region.preauricular-transition.v1"
PROMPT_VERSION = "meijian.report.paired.preauricular-transition.prompt.v2"
VALIDATOR_VERSION = "meijian.vision.validator.preauricular-transition.v2"
RULES_VERSION = "meijian.retake.rules.preauricular-transition.v1"
MAX_OBSERVATIONS = 40
ALIASES = ("耳前与侧脸衔接",)
VIEWS = ("left_profile", "right_profile")
REGION = "PREAURICULAR_TRANSITION"
TARGET = MidfaceTarget("耳前侧颊衔接", "preauricular_cheek_transition", "耳前至相邻侧颊过渡段", "transition", "continuous",
                       "本次侧面照片中，耳前至相邻侧颊的一段可见轮廓衔接连续。")
SINGLE_TARGETS = MappingProxyType(dict(mandibular_angle_region.SINGLE_TARGETS) | {REGION: TARGET})
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(mandibular_angle_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: mandibular_angle_region.FRONT_TARGETS_BY_VERSION[mandibular_angle_region.SCHEMA_VERSION],
})
