"""
Inline (`data:`) video and audio references, published for the provider to download.

OpenRouter takes most video and audio references only as public https URLs, while an agent holds a local file.
The proxy keeps the decoded file for a short time and serves it, without auth, under an unguessable name.
"""

import asyncio
import base64
import binascii
import os
import re
import secrets
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final

from fastapi import HTTPException

ROUTE: Final = "/media/video-references"
TTL_SECONDS: Final = 2 * 3600
MAX_FILE_BYTES: Final = 50 * 1024 * 1024
MAX_STORED_BYTES: Final = 1024 * 1024 * 1024
MEDIA_TYPES: Final = MappingProxyType(
    {
        "mp4": "video/mp4",
        "webm": "video/webm",
        "mov": "video/quicktime",
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
    }
)
_EXTENSIONS: Final = MappingProxyType({media_type: ext for ext, media_type in MEDIA_TYPES.items()})
_NAME: Final = re.compile(rf"[0-9a-f]{{64}}\.({'|'.join(MEDIA_TYPES)})")


def _directory() -> Path:
    path: Final = Path(tempfile.gettempdir()) / "litellm-video-references"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def _live_size(path: Path) -> int:
    """Size of a stored file; an expired one is deleted and counts as 0."""
    try:
        stat: Final = path.stat()
    except FileNotFoundError:
        return 0
    if time.time() - stat.st_mtime < TTL_SECONDS:
        return stat.st_size
    path.unlink(missing_ok=True)
    return 0


def _store(data_url: str) -> Path:
    header, _, encoded = data_url.partition(",")
    media_type: Final = header[len("data:") :].split(";", 1)[0].lower()
    extension: Final = _EXTENSIONS.get(media_type)
    if extension is None or not header.endswith(";base64"):
        raise HTTPException(400, f"Inline references must be base64 {', '.join(_EXTENSIONS)}, not {media_type!r}")
    if len(encoded) > MAX_FILE_BYTES * 4 // 3 + 4:
        raise HTTPException(413, f"An inline reference may be at most {MAX_FILE_BYTES // 1024 // 1024} MB")
    try:
        content: Final = base64.b64decode(encoded, validate=True)
    except binascii.Error as e:
        raise HTTPException(400, "An inline reference is not valid base64") from e
    directory: Final = _directory()
    if sum(map(_live_size, directory.iterdir())) + len(content) > MAX_STORED_BYTES:
        raise HTTPException(503, "Too many inline references are stored right now, retry later")
    path: Final = directory / f"{secrets.token_hex(32)}.{extension}"
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(content)
    return path


def _inline_url(reference: object) -> tuple[str, str] | None:
    """`(type, data URL)` of a video or audio reference sent inline."""
    if not isinstance(reference, Mapping) or reference.get("type") not in ("video_url", "audio_url"):
        return None
    kind: Final = str(reference["type"])
    media: Final = reference.get(kind)
    url: Final = media.get("url") if isinstance(media, Mapping) else None
    return (kind, url) if isinstance(url, str) and url[:5].lower() == "data:" else None


def discard(paths: Sequence[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


async def publish_inline_references(references: object, public_base_url: str | None) -> tuple[object, tuple[Path, ...]]:
    """The references with every inline clip replaced by a public URL, and the files behind those URLs."""
    if not isinstance(references, list) or not any(map(_inline_url, references)):
        return references, ()
    if not public_base_url:
        raise HTTPException(400, "Inline video references need PROXY_BASE_URL on the proxy; pass a public https URL")
    published: Final[list[object]] = []
    paths: Final[list[Path]] = []
    try:
        for reference in references:
            inline = _inline_url(reference)
            if inline is None:
                published.append(reference)
                continue
            path = await asyncio.to_thread(_store, inline[1])
            paths.append(path)
            url = f"{public_base_url.rstrip('/')}{ROUTE}/{path.name}"
            published.append({"type": inline[0], inline[0]: {"url": url}})
    except BaseException:
        discard(paths)
        raise
    asyncio.get_running_loop().call_later(TTL_SECONDS, discard, tuple(paths))
    return published, tuple(paths)


def find_reference(name: str) -> Path | None:
    if not _NAME.fullmatch(name):
        return None
    path: Final = _directory() / name
    return path if _live_size(path) else None
