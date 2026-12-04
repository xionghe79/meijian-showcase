import builtins
import gc
import io
import os
import pickle
import random
import struct
import tempfile
import weakref
import zlib
from dataclasses import FrozenInstanceError, asdict
from datetime import datetime, timezone

import pytest
from PIL import Image, PngImagePlugin

from meijian_v2 import media
from meijian_v2.media import MediaError, PreprocessConfig, load_photos
from meijian_v2.vision_contract import AuthorizationBinding, BackendContext
from meijian_v2.vision_validation import ContractValidationError, validate_authorization


def encoded(format="PNG", size=(320, 256), mode="RGB", color=(80, 120, 160), **kwargs):
    with Image.new(mode, size, color) as image, io.BytesIO() as out:
        image.save(out, format=format, **kwargs)
        return out.getvalue()


def decode(photo):
    return Image.open(io.BytesIO(photo.read_bytes()))


@pytest.mark.parametrize("format", ["JPEG", "PNG"])
@pytest.mark.parametrize("mode", ["preserve", "max_edge_2048"])
def test_legal_images_are_normalized_in_memory(format, mode):
    raw = encoded(format)
    with load_photos([raw], PreprocessConfig(mode)) as batch:
        photo = batch.photos[0]
        assert photo.metadata.source_format == format
        assert photo.metadata.original_size == (320, 256)
        assert photo.metadata.oriented_size == (320, 256)
        assert photo.metadata.output_size == (320, 256)
        assert photo.metadata.technical_quality == "accepted"
        assert not photo.metadata.quality_reasons
        assert photo.metadata.preprocess_version == batch.preprocess_version
        assert photo.metadata.pillow_version == Image.__version__
        with decode(photo) as normalized:
            assert normalized.format == "PNG"
            assert normalized.mode == "RGB"
            assert not normalized.info and not normalized.getexif()


@pytest.mark.parametrize("raw", [b"", b"secret-filename.jpg", b"\x89PNG\r\n\x1a\nnot-a-png",
                               None, bytearray(b"mutable")])
def test_invalid_bytes_and_fake_extensions_rejected(raw):
    with pytest.raises(MediaError):
        load_photos([raw])


def test_actual_format_is_checked_not_a_declared_suffix():
    with pytest.raises(MediaError):
        load_photos([encoded("GIF")])
    with pytest.raises(MediaError):
        load_photos(["real-looking.jpg"])
    with load_photos([encoded("PNG")]) as batch:
        assert batch.photos[0].metadata.source_format == "PNG"


@pytest.mark.parametrize("format", ["JPEG", "PNG"])
def test_truncated_images_rejected(format):
    raw = encoded(format)
    with pytest.raises(MediaError):
        load_photos([raw[:len(raw) // 2]])


@pytest.mark.parametrize("orientation,expected_size", [(2, (2, 3)), (3, (2, 3)), (6, (3, 2)), (8, (3, 2))])
def test_exif_orientation_changes_pixels_and_records_sizes(orientation, expected_size):
    with Image.new("RGB", (2, 3)) as original, io.BytesIO() as out:
        original.putdata([(10, 0, 0), (20, 0, 0), (30, 0, 0),
                          (40, 0, 0), (50, 0, 0), (60, 0, 0)])
        exif = Image.Exif()
        exif[274] = orientation
        exif[270] = "PRIVATE-SYNTHETIC-METADATA"
        original.save(out, format="PNG", exif=exif)
        raw = out.getvalue()
        operations = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                      6: Image.Transpose.ROTATE_270, 8: Image.Transpose.ROTATE_90}
        with original.transpose(operations[orientation]) as expected:
            pixels = expected.tobytes()
    with load_photos([raw]) as batch:
        photo = batch.photos[0]
        assert photo.metadata.original_size == (2, 3)
        assert photo.metadata.oriented_size == expected_size
        assert photo.metadata.output_size == expected_size
        assert photo.metadata.orientation_applied is True
        assert b"PRIVATE-SYNTHETIC-METADATA" not in photo.read_bytes()
        with decode(photo) as result:
            assert result.tobytes() == pixels
            assert not result.getexif()


def test_both_modes_strip_metadata_and_differ_only_in_resize():
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "SYNTHETIC-sensitive-name")
    exif = Image.Exif()
    exif[274] = 6
    raw = encoded(size=(3000, 1000), exif=exif, pnginfo=info)
    with load_photos([raw], PreprocessConfig("preserve")) as keep, \
            load_photos([raw], PreprocessConfig("max_edge_2048")) as small:
        a, b = keep.photos[0], small.photos[0]
        assert a.metadata.original_size == b.metadata.original_size == (3000, 1000)
        assert a.metadata.oriented_size == b.metadata.oriented_size == (1000, 3000)
        assert a.metadata.output_size == (1000, 3000)
        assert b.metadata.output_size == (683, 2048)
        assert a.metadata.mode != b.metadata.mode
        assert a.metadata.preprocess_version != b.metadata.preprocess_version
        for photo in (a, b):
            with decode(photo) as image:
                assert not image.info and not image.getexif()
            assert b"SYNTHETIC-sensitive-name" not in photo.read_bytes()


@pytest.mark.parametrize("mode,color,expected", [
    ("RGBA", (255, 0, 0, 0), (255, 255, 255)),
    ("RGBA", (255, 0, 0, 128), (255, 127, 127)),
    ("LA", (0, 0), (255, 255, 255)),
])
def test_transparency_is_composited_on_white(mode, color, expected):
    with load_photos([encoded(mode=mode, color=color)]) as batch:
        with decode(batch.photos[0]) as image:
            assert image.getpixel((0, 0)) == expected


def test_palette_transparency_is_composited_on_white():
    with Image.new("P", (20, 20), 0) as image, io.BytesIO() as out:
        image.putpalette([255, 0, 0] + [0] * 765)
        image.save(out, format="PNG", transparency=0)
        raw = out.getvalue()
    with load_photos([raw]) as batch:
        with decode(batch.photos[0]) as result:
            assert result.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("size,expected", [((4096, 1024), (2048, 512)),
                                         ((200, 100), (200, 100)),
                                         ((1000, 3000), (683, 2048))])
def test_scaling_never_upscales_and_preserves_aspect_ratio(size, expected):
    with load_photos([encoded(size=size)], PreprocessConfig("max_edge_2048")) as batch:
        assert batch.photos[0].metadata.output_size == expected


def test_small_image_warning_is_only_a_technical_hint():
    with load_photos([encoded(size=(20, 20))]) as batch:
        metadata = asdict(batch.photos[0].metadata)
        assert metadata["technical_quality"] == "limited"
        assert metadata["quality_reasons"] == ("low_resolution",)
        assert not {"face_count", "face_assessability", "region_checks"} & metadata.keys()


def test_byte_limit_inclusive_and_excess_rejected():
    raw = encoded("JPEG")
    padded = raw + bytes(media.MAX_IMAGE_BYTES - len(raw))
    with load_photos([padded]) as batch:
        assert batch.photos[0].metadata.original_size == (320, 256)
    with pytest.raises(MediaError):
        load_photos([padded + b"x"])


def png_header(width, height):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b""))


@pytest.mark.parametrize("size", [(4001, 3000), (200000, 200000)])
def test_pixel_bombs_rejected_before_pixel_decode(monkeypatch, size):
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("pixel decode must not happen")
    monkeypatch.setattr(Image.Image, "load", forbidden)
    with pytest.raises(MediaError):
        load_photos([png_header(*size)])
    assert not calls


def test_pixel_limit_inclusive():
    with load_photos([encoded(size=(4000, 3000))]) as batch:
        assert batch.photos[0].metadata.output_size == (4000, 3000)


@pytest.mark.parametrize("count", [0, 4])
def test_batch_count_limit(count):
    with pytest.raises(MediaError):
        load_photos([encoded()] * count)


def test_three_images_allowed_and_total_raw_limit_rejected_before_processing(monkeypatch):
    with load_photos([encoded()] * 3) as batch:
        assert len(batch.photos) == 3
    calls = []
    def forbidden(*args):
        calls.append(True)
        raise AssertionError("must check resource limits first")
    monkeypatch.setattr(media, "_prepare", forbidden)
    # The aggregate cap is defensive: 3 legal 8MiB images already total at most24MiB.
    with pytest.raises(MediaError):
        load_photos([bytes(9 * 1024 * 1024)] * 3)
    assert not calls
    assert media.MAX_TOTAL_BYTES == 26 * 1024 * 1024


def test_config_and_photo_set_are_not_client_replaceable():
    config = PreprocessConfig("preserve")
    with pytest.raises(FrozenInstanceError):
        config.mode = "max_edge_2048"
    with pytest.raises(MediaError):
        PreprocessConfig("client-controlled")
    with pytest.raises(TypeError):
        load_photos([encoded()], photo_set_id="reuse-old")
    with load_photos([encoded()]) as batch:
        with pytest.raises(AttributeError):
            batch.photo_set_id = "reuse-old"
        with pytest.raises(AttributeError):
            batch.photos = ()
        with pytest.raises(TypeError):
            pickle.dumps(batch)


def test_close_revokes_handles_and_clears_owned_buffers():
    batch = load_photos([encoded()])
    photo = batch.photos[0]
    owned = batch._buffers[0]
    exported = photo.read_bytes()
    assert owned
    batch.close()
    batch.close()
    assert not owned and not batch.is_open
    with pytest.raises(MediaError):
        photo.read_bytes()
    # A previously exported immutable bytes object is caller-owned, not revocable.
    assert exported.startswith(b"\x89PNG")


def test_owner_collection_revokes_handles():
    batch = load_photos([encoded()])
    photo = batch.photos[0]
    owner = weakref.ref(batch)
    del batch
    gc.collect()
    assert owner() is None
    with pytest.raises(MediaError):
        photo.read_bytes()


def test_scope_exception_revokes_handles():
    photo = None
    with pytest.raises(RuntimeError):
        with load_photos([encoded()]) as batch:
            photo = batch.photos[0]
            raise RuntimeError("synthetic interruption")
    with pytest.raises(MediaError):
        photo.read_bytes()


def test_failed_batch_clears_previously_prepared_data(monkeypatch):
    real = media._prepare
    buffers = []
    def capture(*args):
        metadata, data = real(*args)
        buffers.append(data)
        return metadata, data
    monkeypatch.setattr(media, "_prepare", capture)
    with pytest.raises(MediaError) as err:
        load_photos([encoded(), b"invalid-second-image"])
    assert buffers and all(not data for data in buffers)
    assert err.value.__context__ is None and err.value.__cause__ is None


def test_error_and_warning_output_redacted(monkeypatch, caplog, capsys):
    import warnings
    def fail(*args):
        warnings.warn("private-name.jpg / sk-SYNTHETIC")
    monkeypatch.setattr(media, "_prepare", fail)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        with pytest.raises(MediaError) as err:
            load_photos([b"secret-image-bytes"])
    assert str(err.value) == "MEDIA_PREPROCESS_FAILED"
    assert err.value.__context__ is None
    assert not notices and not caplog.text
    assert capsys.readouterr() == ("", "")
    tb = err.value.__traceback__
    while tb:
        if tb.tb_frame.f_code.co_filename.endswith("media.py"):
            assert tb.tb_frame.f_locals.get("images") is None
        tb = tb.tb_next


@pytest.mark.parametrize("source_format", ["JPEG", "PNG"])
def test_processing_has_no_disk_or_temporary_file_writes(monkeypatch, tmp_path, source_format):
    Image.init()
    raw = encoded(source_format)
    before = sorted(p.name for p in tmp_path.iterdir())
    writes = []
    def no_temp(*args, **kwargs):
        writes.append("temp")
        raise AssertionError("no temporary file")
    def guard_open(original):
        def guarded(file, mode="r", *args, **kwargs):
            if any(x in mode for x in "wax+"):
                writes.append("open")
                raise AssertionError("no file write")
            return original(file, mode, *args, **kwargs)
        return guarded
    monkeypatch.setattr(builtins, "open", guard_open(builtins.open))
    monkeypatch.setattr(io, "open", guard_open(io.open))
    real_os_open = os.open
    def guard_os(path, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            writes.append("os.open")
            raise AssertionError("no file write")
        return real_os_open(path, flags, *args, **kwargs)
    monkeypatch.setattr(os, "open", guard_os)
    for name in ["TemporaryFile", "NamedTemporaryFile", "SpooledTemporaryFile", "mkstemp", "mkdtemp"]:
        monkeypatch.setattr(tempfile, name, no_temp)
    for mode in ("preserve", "max_edge_2048"):
        with load_photos([raw], PreprocessConfig(mode)) as batch:
            assert batch.photos[0].read_bytes().startswith(b"\x89PNG")
    with pytest.raises(MediaError):
        load_photos([raw, b"invalid"])
    monkeypatch.setattr(media, "MAX_NORMALIZED_IMAGE_BYTES", 32, raising=False)
    for mode in ("preserve", "max_edge_2048"):
        with pytest.raises(MediaError):
            load_photos([raw], PreprocessConfig(mode))
    assert not writes
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def context_for(batch):
    from conftest import PROVENANCE
    return batch.create_context(request=dict(schema_version="meijian.vision.v1",
        requested_regions=["B08"], photos=[dict(photo_id=p.metadata.photo_id,
            declared_view="unknown", declared_mirror="unknown") for p in batch.photos],
        declarations=dict(processing_consent=True, transfer_consent=True, adult_confirmed=True,
            photo_source="self", same_person_same_session=True)),
        provenance={**PROVENANCE, "preprocess_version": batch.preprocess_version},
        provider_config_id="provider-v1")


def approve(context):
    context.authorization = AuthorizationBinding(request_id=context.request_id,
        photo_set_id=context.photo_set_id, provider_config_id=context.provider_config_id,
        purpose="local_visual_experiment", confirmed_at=datetime(2026, 11, 7, tzinfo=timezone.utc),
        processing_approved=True, transfer_approved=True)


def test_each_load_has_new_identity_and_actual_data_binding():
    raw = encoded()
    with load_photos([raw]) as first, load_photos([raw]) as same, \
            load_photos([encoded(color=(1, 2, 3))]) as replacement:
        assert len({first.photo_set_id, same.photo_set_id, replacement.photo_set_id}) == 3
        a, b = context_for(first), context_for(replacement)
        assert a.photo_set_id == first.photo_set_id
        assert b.photo_set_id == replacement.photo_set_id
        approve(a)
        validate_authorization(a, remote=True)
        b.authorization = a.authorization
        with pytest.raises(ContractValidationError):
            validate_authorization(b, remote=True)
        approve(b)
        validate_authorization(b, remote=True)
        assert "photo_set_id" not in BackendContext.model_json_schema()["properties"]


def test_close_or_collection_invalidates_bound_authorization():
    batch = load_photos([encoded()])
    context = context_for(batch)
    approve(context)
    validate_authorization(context, remote=True)
    batch.close()
    with pytest.raises(ContractValidationError):
        validate_authorization(context, remote=True)
    batch = load_photos([encoded()])
    context = context_for(batch)
    approve(context)
    owner = weakref.ref(batch)
    del batch
    gc.collect()
    assert owner() is None
    with pytest.raises(ContractValidationError):
        validate_authorization(context, remote=True)


def test_bound_context_cannot_forge_quality_or_preprocess_mode():
    with load_photos([encoded(size=(20, 20))]) as batch:
        context = context_for(batch)
        approve(context)
        context.photo_checks[0].technical_quality = "accepted"
        context.photo_checks[0].quality_reasons = []
        with pytest.raises(ContractValidationError):
            validate_authorization(context, remote=True)
    with load_photos([encoded()]) as batch:
        context = context_for(batch)
        approve(context)
        context.provenance.preprocess_version = "other-mode"
        with pytest.raises(ContractValidationError):
            validate_authorization(context, remote=True)


def test_invalid_context_creation_revokes_entire_set():
    batch = load_photos([encoded()])
    handle = batch.photos[0]
    with pytest.raises(MediaError):
        batch.create_context(request={}, provenance={}, provider_config_id="provider-v1")
    assert not batch.is_open
    with pytest.raises(MediaError):
        handle.read_bytes()


def test_input_list_is_snapshotted_before_processing(monkeypatch):
    images = [encoded()]
    real = media._prepare
    seen = []
    def mutate(raw, config, photo_id, output_limit):
        seen.append(photo_id)
        if len(seen) == 1:
            images.extend([encoded(color=(1, 2, 3))] * 3)
        return real(raw, config, photo_id, output_limit)
    monkeypatch.setattr(media, "_prepare", mutate)
    with load_photos(images) as batch:
        assert len(batch.photos) == 1
    assert seen == ["P01"]


def test_invalid_config_is_not_retained_in_error_traceback():
    with pytest.raises(MediaError) as err:
        load_photos([encoded()], config=b"PRIVATE-SYNTHETIC-BYTES")
    tb = err.value.__traceback__
    while tb:
        if tb.tb_frame.f_code.co_filename.endswith("media.py"):
            assert tb.tb_frame.f_locals.get("images") is None
            assert tb.tb_frame.f_locals.get("config") is None
        tb = tb.tb_next


def test_jpeg_exif_rotation_preserves_decoded_pixel_values():
    exif = Image.Exif()
    exif[274] = 6
    raw = encoded("JPEG", size=(60, 100), exif=exif)
    with Image.open(io.BytesIO(raw)) as source:
        corner = source.getpixel((0, 0))
    with load_photos([raw]) as batch:
        assert batch.photos[0].metadata.output_size == (100, 60)
        with decode(batch.photos[0]) as output:
            assert output.getpixel((99, 0)) == corner
            assert not output.getexif()


@pytest.mark.parametrize("format", ["JPEG", "PNG"])
def test_icc_and_dpi_metadata_are_not_forwarded(format):
    raw = encoded(format, icc_profile=b"PRIVATE-SYNTHETIC-PROFILE", dpi=(72, 72))
    with Image.open(io.BytesIO(raw)) as source:
        assert source.info["icc_profile"] == b"PRIVATE-SYNTHETIC-PROFILE"
        assert "dpi" in source.info
    with load_photos([raw]) as batch:
        with decode(batch.photos[0]) as output:
            assert not output.info


def test_animated_png_is_explicitly_rejected():
    with Image.new("RGBA", (20, 20), "red") as a, Image.new("RGBA", (20, 20), "blue") as b, io.BytesIO() as out:
        a.save(out, format="PNG", save_all=True, append_images=[b], duration=100, loop=0)
        raw = out.getvalue()
    with pytest.raises(MediaError):
        load_photos([raw])


@pytest.mark.parametrize("mode", ["preserve", "max_edge_2048"])
def test_same_config_and_input_are_reproducible(mode):
    raw = encoded(size=(2500, 600), mode="RGBA", color=(80, 120, 160, 128))
    with load_photos([raw], PreprocessConfig(mode)) as first, \
            load_photos([raw], PreprocessConfig(mode)) as second:
        assert first.photo_set_id != second.photo_set_id
        assert first.photos[0].metadata == second.photos[0].metadata
        assert first.photos[0].read_bytes() == second.photos[0].read_bytes()


@pytest.fixture(scope="module")
def high_entropy_jpeg():
    # Deterministic synthetic noise, not a photograph; never written to disk.
    pixels = random.Random(20261107).randbytes(4000 * 3000 * 3)
    with Image.frombytes("RGB", (4000, 3000), pixels) as image, io.BytesIO() as out:
        image.save(out, format="JPEG", quality=70)
        raw = out.getvalue()
    assert len(raw) < 8 * 1024 * 1024
    return raw


def watch_png_writes(monkeypatch):
    real_save = Image.Image.save
    records = []
    def save(image, fp, *args, **kwargs):
        if kwargs.get("format") == "PNG":
            record = {"stream": fp, "peak": 0, "rejected": False}
            records.append(record)
            real_write = fp.write
            def write(data):
                try:
                    result = real_write(data)
                except MediaError:
                    record["rejected"] = True
                    raise
                with fp.getbuffer() as view:
                    record["peak"] = max(record["peak"], view.nbytes)
                return result
            fp.write = write
        return real_save(image, fp, *args, **kwargs)
    monkeypatch.setattr(Image.Image, "save", save)
    return records


@pytest.mark.parametrize("mode, size", [("preserve", (4000, 3000)), ("max_edge_2048", (2048, 1536))])
def test_high_entropy_outputs_preserve_existing_quality(high_entropy_jpeg, mode, size):
    with load_photos([high_entropy_jpeg], PreprocessConfig(mode)) as batch:
        photo = batch.photos[0]
        assert photo.metadata.output_size == size
        # Reusing the input's 8 MiB limit would incorrectly reject both modes.
        assert 8 * 1024 * 1024 < len(photo.read_bytes()) <= 40 * 1024 * 1024
        with decode(photo) as output:
            assert output.size == size and output.mode == "RGB" and not output.info


@pytest.mark.parametrize("mode, limit", [("preserve", 16 * 1024 * 1024), ("max_edge_2048", 4 * 1024 * 1024)])
def test_high_entropy_output_stops_before_buffer_exceeds_limit(
        monkeypatch, high_entropy_jpeg, mode, limit, caplog, capsys):
    monkeypatch.setattr(media, "MAX_NORMALIZED_IMAGE_BYTES", limit, raising=False)
    records = watch_png_writes(monkeypatch)
    with pytest.raises(MediaError) as err:
        load_photos([high_entropy_jpeg], PreprocessConfig(mode))
    assert len(records) == 1 and records[0]["rejected"]
    assert 0 < records[0]["peak"] <= limit
    assert records[0]["stream"].closed
    assert str(err.value) == "MEDIA_PREPROCESS_FAILED"
    assert err.value.__context__ is None and err.value.__cause__ is None
    assert not caplog.text and capsys.readouterr() == ("", "")
    tb = err.value.__traceback__
    while tb:
        if tb.tb_frame.f_code.co_filename.endswith("media.py"):
            assert tb.tb_frame.f_locals.get("images") is None
            assert tb.tb_frame.f_locals.get("config") is None
        tb = tb.tb_next


@pytest.mark.parametrize("mode, count, total_limit", [
    ("preserve", 3, 80 * 1024 * 1024),
    ("max_edge_2048", 2, 12 * 1024 * 1024),
])
def test_aggregate_output_budget_clears_all_buffers(
        monkeypatch, high_entropy_jpeg, mode, count, total_limit):
    monkeypatch.setattr(media, "MAX_NORMALIZED_TOTAL_BYTES", total_limit, raising=False)
    records = watch_png_writes(monkeypatch)
    buffers = []
    real_prepare = media._prepare
    def capture(*args):
        metadata, data = real_prepare(*args)
        buffers.append(data)
        return metadata, data
    monkeypatch.setattr(media, "_prepare", capture)
    with pytest.raises(MediaError):
        load_photos([high_entropy_jpeg] * count, PreprocessConfig(mode))
    assert len(buffers) == count - 1 and all(not data for data in buffers)
    assert len(records) == count and records[-1]["rejected"]
    assert sum(record["peak"] for record in records) <= total_limit
    assert all(record["stream"].closed for record in records)


@pytest.mark.parametrize("budget", ["MAX_NORMALIZED_IMAGE_BYTES", "MAX_NORMALIZED_TOTAL_BYTES"])
@pytest.mark.parametrize("shortfall", [0, 1])
def test_normalized_output_budget_inclusive_boundary(monkeypatch, budget, shortfall):
    raw = encoded()
    with load_photos([raw]) as batch:
        size = len(batch.photos[0].read_bytes())
    count = 2 if budget == "MAX_NORMALIZED_TOTAL_BYTES" else 1
    monkeypatch.setattr(media, budget, count * size - shortfall, raising=False)
    if shortfall:
        with pytest.raises(MediaError):
            load_photos([raw] * count)
    else:
        with load_photos([raw] * count) as batch:
            assert sum(len(p.read_bytes()) for p in batch.photos) == count * size
