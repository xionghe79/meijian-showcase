"""Two explicitly selected synthetic files; no personal media or configuration."""

from importlib import import_module
from io import BytesIO
import os
from pathlib import Path
import socket

from PIL import Image
import pytest

from meijian_v2.face_pilot import PilotError
from test_face_pilot import cartoon


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("real network/configuration forbidden")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("meijian_v2.vision_provider.load_local_config", forbidden)


@pytest.fixture
def pictures(tmp_path):
    paths = (tmp_path / "PRIVATE-FRONT.png", tmp_path / "PRIVATE-PROFILE.png")
    paths[0].write_bytes(cartoon(size=(320, 256)))
    paths[1].write_bytes(cartoon(size=(400, 300)))
    return paths


def load(paths):
    api = import_module("meijian_v2.face_pilot")
    assert hasattr(api, "load_selected_photos"), "paired selected-file loader missing"
    return api.load_selected_photos(paths)


def test_two_selected_files_have_one_ordered_set_and_separate_content(pictures):
    with load(pictures) as photos:
        assert [p.metadata.photo_id for p in photos.photos] == ["P01", "P02"]
        assert [p.metadata.output_size for p in photos.photos] == [(320, 256), (400, 300)]
        for photo, size in zip(photos.photos, [(320, 256), (400, 300)]):
            with BytesIO(photo.read_bytes()) as data, Image.open(data) as image:
                assert image.size == size and not image.info
        assert "PRIVATE" not in repr(photos.safe_metadata())
    assert not photos.is_open


@pytest.mark.parametrize("count", [0, 1, 3])
def test_pair_count_rejected_before_file_read(pictures, monkeypatch, count):
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("invalid count read a file"))
    with pytest.raises(PilotError, match="^PHOTO_READ_FAILED$"):
        load((pictures * 2)[:count])


@pytest.mark.parametrize("hardlink", [False, True])
def test_same_selected_file_cannot_fill_both_slots(pictures, hardlink):
    first, second = pictures
    if hardlink:
        duplicate = second.with_name("PRIVATE-LINK.png")
        os.link(first, duplicate)
    else:
        duplicate = first
    with pytest.raises(PilotError, match="^PHOTO_READ_FAILED$"):
        load((first, duplicate))


@pytest.mark.parametrize("failure,code", [("missing", "PHOTO_READ_FAILED"),
    ("invalid", "MEDIA_PREPROCESS_FAILED")])
def test_second_file_failure_is_atomic_and_sanitized(pictures, monkeypatch, failure, code, caplog, capsys):
    first, second = pictures
    if failure == "missing":
        second = second.with_name("PRIVATE-MISSING.png")
    else:
        second.write_bytes(b"PRIVATE-NOT-AN-IMAGE")
    with pytest.raises(PilotError, match=f"^{code}$") as caught:
        load((first, second))
    assert caught.value.__context__ is None
    frame = caught.value.__traceback__
    while frame:
        if frame.tb_frame.f_globals.get("__name__") == "meijian_v2.face_pilot":
            assert "PRIVATE" not in repr(frame.tb_frame.f_locals)
        frame = frame.tb_next
    captured = capsys.readouterr()
    assert "PRIVATE" not in caplog.text + captured.out + captured.err


def test_failed_preprocessing_clears_first_normalized_buffer(pictures, monkeypatch):
    from meijian_v2 import media
    pictures[1].write_bytes(b"invalid")
    prepared = []
    original = media._prepare
    def observe(*args, **kwargs):
        metadata, buffer = original(*args, **kwargs)
        prepared.append(buffer)
        return metadata, buffer
    monkeypatch.setattr(media, "_prepare", observe)
    with pytest.raises(PilotError, match="MEDIA_PREPROCESS_FAILED"):
        load(pictures)
    assert prepared == [bytearray()]
