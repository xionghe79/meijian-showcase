"""Photo-visible targets for the nine-region experiment."""

from types import MappingProxyType
from typing import NamedTuple

SCHEMA_VERSION = "meijian.vision.v4"
DICTIONARY_VERSION = "meijian.region.midface.v1"
PROMPT_VERSION = "meijian.report.paired.midface.prompt.v1"
VALIDATOR_VERSION = "meijian.vision.validator.midface.v1"
RULES_VERSION = "meijian.retake.rules.midface.v1"
VIEW = "front"

class MidfaceTarget(NamedTuple):
    region_label: str
    subregion: str
    subregion_label: str
    feature: str
    appearance: str
    display_text: str


TARGETS = MappingProxyType({
    "CHEEK": MidfaceTarget("颊部", "upper_cheek", "上颊可见区", "contour", "rounded",
                          "本次正面照片中，上颊局部可见较圆缓的轮廓。"),
    "NASOLABIAL_FOLD": MidfaceTarget("鼻唇沟", "nasolabial_fold_segment", "鼻唇沟可见段", "crease", "visible",
                                   "本次正面照片中，鼻唇沟区域可辨认出一段皮肤表面折线。"),
})
