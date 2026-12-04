"""Trusted geometry rendering definitions and an independent strict response contract."""

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from typing import Annotated, Literal

from PIL import Image, ImageDraw
from pydantic import Field

from .vision_contract import StrictModel, require
from .vision_validation import parse

SYNTHETIC_VERSION = "meijian.probe.shapes.v2"
PROMPT_VERSION = "meijian.geometry.prompt.v1"
VALIDATOR_VERSION = "meijian.geometry.validator.v1"


@dataclass(frozen=True, slots=True)
class Primitive:
    shape: str
    color: str
    bounds: tuple[int, int, int, int]


# Backend-only definition: used for both rendering and ground truth, never in prompts.
# The rectangle has unequal sides so it cannot correctly be classified as a square.
SCENE = (Primitive("rectangle", "red", (32, 32, 136, 96)),
         Primitive("circle", "blue", (200, 88, 280, 168)))
_RGB = {"red": (255, 0, 0), "blue": (0, 0, 255)}


def render_image():
    with Image.new("RGB", (320, 256), "white") as image, BytesIO() as out:
        draw = ImageDraw.Draw(image)
        render = {"rectangle": draw.rectangle, "circle": draw.ellipse}
        for primitive in SCENE:
            render[primitive.shape](primitive.bounds, fill=_RGB[primitive.color])
        image.save(out, format="PNG")
        return out.getvalue()


def expected_objects():
    return Counter((primitive.color, primitive.shape) for primitive in SCENE)


class GeometryObject(StrictModel):
    color: Literal["red", "blue", "green", "yellow", "black", "white", "orange", "purple"]
    shape: Literal["rectangle", "circle", "triangle", "square", "ellipse"]
    count: Annotated[int, Field(ge=1, le=20)]


class GeometryResponse(StrictModel):
    schema_version: Literal["meijian.probe.geometry.v1"]
    objects: Annotated[list[GeometryObject], Field(max_length=40)]

    def _check(self):
        pairs = [(obj.color, obj.shape) for obj in self.objects]
        require(len(pairs) == len(set(pairs)))


@dataclass(frozen=True, slots=True)
class GeometryAssessment:
    status: Literal["visual_mismatch", "visual_passed"]
    remote_api_called: bool


def assess_geometry(data, *, remote_api_called):
    response = parse(GeometryResponse, data)
    actual = {(obj.color, obj.shape): obj.count for obj in response.objects}
    status = "visual_passed" if actual == expected_objects() else "visual_mismatch"
    # Keep only the backend verdict; discard parsed objects and raw model content.
    return GeometryAssessment(status, remote_api_called)


def mock_geometry_response():
    """Explicit Mock self-check, not evidence of model/image understanding."""
    return dict(schema_version="meijian.probe.geometry.v1", objects=[
        dict(color=color, shape=shape, count=count)
        for (color, shape), count in expected_objects().items()])
