"""Bounded, static JPEG/PNG preprocessing in RAM. No file, env or network IO."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass
from io import BytesIO
from threading import RLock
from uuid import uuid4
import warnings
import weakref

from PIL import Image, ImageOps, __version__ as PILLOW_VERSION

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 26 * 1024 * 1024
# Normalized PNG budgets are independent of the original JPEG/PNG input limits.
MAX_NORMALIZED_IMAGE_BYTES = 40 * 1024 * 1024
MAX_NORMALIZED_TOTAL_BYTES = 80 * 1024 * 1024
MAX_PIXELS = 12_000_000
MAX_PHOTOS = 3
WHITE = (255, 255, 255)


class MediaError(ValueError):
    def __init__(self):
        super().__init__("MEDIA_PREPROCESS_FAILED")


class _PngBuffer(BytesIO):
    """Reject an encoder write before it can grow the stream beyond its budget."""

    def __init__(self, limit):
        super().__init__()
        self._limit = limit

    def write(self, data):
        if self.tell() + len(data) > self._limit:
            raise MediaError()
        return super().write(data)


_MAX_EDGE_BY_MODE = {"max_edge_2048": 2048, "max_edge_1280": 1280}


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    mode: str = "preserve"

    def __post_init__(self):
        if type(self.mode) is not str or (self.mode != "preserve" and self.mode not in _MAX_EDGE_BY_MODE):
            raise MediaError()

    @property
    def max_edge(self):
        return _MAX_EDGE_BY_MODE.get(self.mode)

    @property
    def version(self):
        return "meijian.media.v1." + self.mode


@dataclass(frozen=True, slots=True)
class PhotoMetadata:
    photo_id: str
    source_format: str
    original_size: tuple[int, int]
    oriented_size: tuple[int, int]
    output_size: tuple[int, int]
    orientation_applied: bool
    mode: str
    preprocess_version: str
    pillow_version: str
    technical_quality: str
    quality_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True, repr=False)
class PreparedPhoto:
    metadata: PhotoMetadata
    _owner: weakref.ReferenceType
    _index: int

    def read_bytes(self):
        """Explicit caller-owned copy; previously exported copies cannot be revoked."""
        owner = self._owner()
        if owner is None:
            raise MediaError()
        owner._ensure_open()
        return bytes(owner._buffers[self._index])

    def __repr__(self):
        return f"PreparedPhoto(photo_id={self.metadata.photo_id!r})"

    def __reduce_ex__(self, protocol):
        raise TypeError("MEDIA_NOT_SERIALIZABLE")


class MemoryPhotoSet:
    """One loaded set and fixed configuration; close serializes with adapter admission."""

    __slots__ = ("_id", "_config", "_buffers", "_photos", "_open", "_lock", "__weakref__")

    def __init__(self, config):
        self._lock = RLock()
        self._id = uuid4().hex
        self._config = config
        self._buffers = []
        self._photos = ()
        self._open = True

    @property
    def photo_set_id(self):
        return self._id

    @property
    def config(self):
        return self._config

    @property
    def preprocess_version(self):
        return self._config.version

    @property
    def is_open(self):
        return self._open

    @property
    def photos(self):
        self._ensure_open()
        return self._photos

    def _ensure_open(self):
        if not self._open:
            raise MediaError()

    def safe_metadata(self):
        self._ensure_open()
        return {"photo_set_id": self.photo_set_id, "preprocess_version": self.preprocess_version,
                "config": {"mode": self.config.mode, "alpha_background": WHITE,
                           "output_format": "PNG", "resample": "LANCZOS", "png_compress_level": 6},
                "photos": [asdict(p.metadata) for p in self._photos]}

    def close(self):
        with self._lock:
            self._open = False
            for data in self._buffers:
                data.clear()
            self._buffers.clear()
            self._photos = ()

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __del__(self):
        self.close()

    def __repr__(self):
        return f"MemoryPhotoSet(is_open={self.is_open}, count={len(self._photos)})"

    def __reduce_ex__(self, protocol):
        raise TypeError("MEDIA_NOT_SERIALIZABLE")

    def _local_checks(self):
        return [dict(photo_id=p.metadata.photo_id,
                     technical_quality=p.metadata.technical_quality,
                     quality_reasons=list(p.metadata.quality_reasons),
                     orientation_status="unknown") for p in self._photos]

    def matches_context(self, context):
        if not self.is_open:
            return False
        ids = [p.metadata.photo_id for p in self._photos]
        return (context.photo_set_id == self.photo_set_id
                and [p.photo_id for p in context.request.photos] == ids
                and [p.model_dump(mode="python") for p in context.photo_checks] == self._local_checks()
                and context.provenance.preprocess_version == self.preprocess_version)

    def create_context(self, *, request, provenance, provider_config_id):
        """Create a backend context bound by weak reference; grants no authorization."""
        from .vision_contract import BackendContext

        result = None
        try:
            self._ensure_open()
            result = BackendContext(request=request, provenance=provenance,
                provider_config_id=provider_config_id, authorization=None,
                photo_checks=self._local_checks(), origin="model_candidate", remote_api_called=False)
            result._photo_set_id = self.photo_set_id
            if not self.matches_context(result):
                raise MediaError()
            result._media_set_ref = weakref.ref(self)
        except Exception:
            self.close()
            result = None
        finally:
            request = provenance = provider_config_id = None
        if result is None:
            raise MediaError()
        return result


def _prepare(raw, config, photo_id, output_limit):
    """Internal decoder: all exceptions are sanitized by load_photos."""
    with ExitStack() as stack:
        source = stack.enter_context(BytesIO(raw))
        image = stack.enter_context(Image.open(source, formats=["JPEG", "PNG"]))
        source_format = image.format
        original_size = image.size
        if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
            raise MediaError()
        image.verify()
        source.seek(0)
        image = stack.enter_context(Image.open(source, formats=["JPEG", "PNG"]))
        orientation = image.getexif().get(274, 1)
        if type(orientation) is not int or not 1 <= orientation <= 8:
            raise MediaError()
        image.load()
        oriented = stack.enter_context(ImageOps.exif_transpose(image))
        oriented_size = oriented.size
        # A fresh destination avoids inherited EXIF, ICC, PNG text and cached metadata.
        rgb = stack.enter_context(Image.new("RGB", oriented_size, WHITE))
        if oriented.mode in {"RGBA", "LA"} or "transparency" in oriented.info:
            rgba = stack.enter_context(oriented.convert("RGBA"))
            alpha = stack.enter_context(rgba.getchannel("A"))
            rgb.paste(rgba, (0, 0), alpha)
        else:
            converted = stack.enter_context(oriented.convert("RGB"))
            rgb.paste(converted)
        if config.max_edge is not None:
            rgb.thumbnail((config.max_edge, config.max_edge), Image.Resampling.LANCZOS, reducing_gap=None)
        reasons = ("low_resolution",) if min(rgb.size) < 256 else ()
        metadata = PhotoMetadata(photo_id, source_format, original_size, oriented_size,
            rgb.size, orientation != 1, config.mode, config.version, PILLOW_VERSION,
            "limited" if reasons else "accepted", reasons)
        out = stack.enter_context(_PngBuffer(output_limit))
        rgb.save(out, format="PNG", compress_level=6, optimize=False)
        with out.getbuffer() as view:
            return metadata, bytearray(view)


def _load(images, config):
    if type(config) is not PreprocessConfig or type(images) not in {list, tuple}:
        raise MediaError()
    images = tuple(images)
    if not 1 <= len(images) <= MAX_PHOTOS or any(type(raw) is not bytes for raw in images):
        raise MediaError()
    if sum(len(raw) for raw in images) > MAX_TOTAL_BYTES:
        raise MediaError()
    if any(not raw or len(raw) > MAX_IMAGE_BYTES for raw in images):
        raise MediaError()
    batch = MemoryPhotoSet(config)
    success = False
    pending = None
    normalized_total = 0
    try:
        for index, raw in enumerate(images):
            output_limit = min(MAX_NORMALIZED_IMAGE_BYTES,
                               MAX_NORMALIZED_TOTAL_BYTES - normalized_total)
            metadata, pending = _prepare(raw, config, f"P{index + 1:02}", output_limit)
            normalized_total += len(pending)
            batch._buffers.append(pending)
            batch._photos += (PreparedPhoto(metadata, weakref.ref(batch), index),)
        success = True
        return batch
    finally:
        if not success:
            batch.close()
            if pending is not None:
                pending.clear()


def load_photos(images, config=None):
    """Atomic load: bytes only, no filenames/paths/IDs, no partial results on failure."""
    result = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _load(images, PreprocessConfig() if config is None else config)
    except Exception:
        pass
    finally:
        # Do not retain original input bytes in this public exception traceback.
        images = config = None
    if result is None:
        raise MediaError()
    return result
