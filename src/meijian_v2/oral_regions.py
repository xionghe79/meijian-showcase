"""Versioned, front-view-only scope for the first oral-region experiment."""

from types import MappingProxyType

SCHEMA_VERSION = "meijian.vision.v2"
DICTIONARY_VERSION = "meijian.region.oral.v1"
PROMPT_VERSION = "meijian.report.paired.oral.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.oral.v1"
RULES_VERSION = "meijian.retake.rules.oral.v1"

# Region title, followed by (subregion, label, allowed contour appearances).
ORAL_REGIONS = MappingProxyType({
    "PHILTRUM": ("人中", (("philtral_groove", "人中沟", ("concave", "flat")),)),
    "VERMILION": ("唇红", (
        ("upper_vermilion", "上唇红缘", ("rounded", "angular")),
        ("lower_vermilion", "下唇红缘", ("rounded", "angular")),
    )),
})
