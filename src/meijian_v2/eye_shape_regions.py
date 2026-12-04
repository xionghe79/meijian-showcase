"""Photo-visible eye-shape targets for the eighteen-region experiment."""

from types import MappingProxyType

from . import brow_tail_region, midface_regions

SCHEMA_VERSION = "meijian.vision.v12"
DICTIONARY_VERSION = "meijian.region.eye-shape.v1"
PROMPT_VERSION = "meijian.report.paired.eye-shape.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.eye-shape.v1"
RULES_VERSION = "meijian.retake.rules.eye-shape.v1"

TARGETS = MappingProxyType({
    "EYE_APERTURE": midface_regions.MidfaceTarget(
        "眼裂上缘", "upper_eye_aperture_rim", "眼睛开口上缘", "contour", "rounded",
        "本次正面照片中，一处眼睛开口的上缘可辨认出一段圆缓弧线。"),
    "LOWER_EYELID": midface_regions.MidfaceTarget(
        "下睑邻缘", "lower_lash_adjacent_skin_contour", "下睫毛缘下方皮肤轮廓", "contour", "rounded",
        "本次正面照片中，一处下睫毛缘下方可辨认出一段圆缓的皮肤轮廓。"),
})
FRONT_TARGETS = MappingProxyType(dict(brow_tail_region.FRONT_TARGETS) | TARGETS)
FRONT_TARGETS_BY_VERSION = MappingProxyType(dict(brow_tail_region.FRONT_TARGETS_BY_VERSION) | {
    SCHEMA_VERSION: FRONT_TARGETS,
})
