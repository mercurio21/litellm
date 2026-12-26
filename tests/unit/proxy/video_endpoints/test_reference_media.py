"""Inline clips become short-lived public URLs; everything else in input_references passes through."""

import base64
import os
import time

import pytest
from fastapi import HTTPException

from litellm.proxy.video_endpoints import reference_media as media

CLIP = b"clip-bytes"
DATA_URL = "data:video/mp4;base64," + base64.b64encode(CLIP).decode()
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def _video(url: str) -> dict:
    return {"type": "video_url", "video_url": {"url": url}}


@pytest.fixture(autouse=True)
def _tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(media.tempfile, "gettempdir", lambda: str(tmp_path))


async def test_publishes_the_clip_and_keeps_order_and_images():
    refs, paths = await media.publish_inline_references([_video(DATA_URL), IMAGE], "https://router.test/")
    assert refs == [_video(f"https://router.test{media.ROUTE}/{paths[0].name}"), IMAGE]
    found = media.find_reference(paths[0].name)
    assert found is not None and found.read_bytes() == CLIP


async def test_public_urls_and_images_need_no_public_base_url():
    refs = [_video("https://example.com/a.mp4"), IMAGE]
    assert await media.publish_inline_references(refs, None) == (refs, ())


async def test_inline_clip_without_public_base_url_is_refused():
    with pytest.raises(HTTPException) as e:
        await media.publish_inline_references([_video(DATA_URL)], None)
    assert e.value.status_code == 400


@pytest.mark.parametrize("url", ["data:text/html;base64,AAAA", "data:video/mp4,raw", "data:video/mp4;base64,@@@"])
async def test_a_bad_reference_leaves_no_files(url, tmp_path):
    with pytest.raises(HTTPException) as e:
        await media.publish_inline_references([_video(DATA_URL), _video(url)], "https://router.test")
    assert e.value.status_code == 400
    assert not list((tmp_path / "litellm-video-references").iterdir())


async def test_size_limit(monkeypatch):
    monkeypatch.setattr(media, "MAX_FILE_BYTES", 3)
    with pytest.raises(HTTPException) as e:
        await media.publish_inline_references([_video(DATA_URL)], "https://router.test")
    assert e.value.status_code == 413


async def test_expired_and_foreign_names_are_not_served():
    _, (path,) = await media.publish_inline_references([_video(DATA_URL)], "https://router.test")
    old = time.time() - media.TTL_SECONDS - 1
    os.utime(path, (old, old))
    assert media.find_reference(path.name) is None and not path.exists()
    assert media.find_reference("../../etc/passwd") is None
