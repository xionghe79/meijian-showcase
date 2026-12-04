"""Locally visible coarse cheek texture on a single frontal photo."""

from types import MappingProxyType

from . import temple_contour_region

SCHEMA_VERSION = "meijian.vision.v27"
DICTIONARY_VERSION = "meijian.region.skin-texture.v1"
PROMPT_VERSION = "meijian.report.paired.skin-texture.prompt.v2"
VALIDATOR_VERSION = "meijian.vision.validator.skin-texture.v4"
RULES_VERSION = "meijian.retake.rules.skin-texture.v1"
MAX_OBSERVATIONS = 40
REGION = "SKIN_TEXTURE"
TITLE = "面颊粗略纹理"
FEATURE = "texture"
SUBREGIONS = MappingProxyType({
    "image_left_cheek_texture": "画面左侧面颊",
    "image_right_cheek_texture": "画面右侧面颊",
})
VIEWS = ("front",)
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(temple_contour_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: temple_contour_region.FRONT_TARGETS_BY_VERSION[temple_contour_region.SCHEMA_VERSION],
})
