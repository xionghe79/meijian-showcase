"""Photo-visible lower-face targets for the seven-region experiment."""

from types import MappingProxyType

SCHEMA_VERSION = "meijian.vision.v3"
DICTIONARY_VERSION = "meijian.region.lower-face.v1"
PROMPT_VERSION = "meijian.report.paired.jawline.prompt.v2"
VALIDATOR_VERSION = "meijian.vision.validator.jawline.v2"
RULES_VERSION = "meijian.retake.rules.jawline.v2"
REGION = "JAWLINE"
TITLE = "下颌缘"
VIEWS = ("left_profile", "right_profile")
# subregion -> (label, feature, {appearance: fixed display text})
TARGETS = MappingProxyType({
    "jawline_segment": ("下颌缘可见段", "contour", MappingProxyType({
        "rounded": "可见段轮廓较圆缓", "angular": "可见段轮廓有局部转折",
    })),
    "jawline_chin_transition": ("下颌缘与下巴交接", "transition", MappingProxyType({
        "continuous": "可见下颌缘与下巴外缘衔接连续",
    })),
})
