"""Offline tests for verified acquisition of the external benchmark fields."""

import hashlib
from io import BytesIO
from pathlib import Path

import pytest

from scripts import fetch_benchmark_data as fetch


def test_install_and_offline_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    field = b"verified benchmark"
    digest = hashlib.sha256(field).hexdigest()
    target = tmp_path / "data" / "example.dat"
    urls = []

    def download(url: str, timeout: int) -> BytesIO:
        urls.append(url)
        return BytesIO(field)

    monkeypatch.setattr(fetch, "urlopen", download)
    fetch.acquire(target, len(field), digest, check_only=False)
    fetch.acquire(target, len(field), digest, check_only=True)
    fetch.acquire(target, len(field), digest, check_only=False)
    assert target.read_bytes() == field
    assert urls == [f"{fetch.SOURCE}/{target.name}"]


def test_bad_download_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "example.dat"
    monkeypatch.setattr(fetch, "urlopen", lambda *args, **kwargs: BytesIO(b"bad"))
    with pytest.raises(ValueError, match="expected"):
        fetch.acquire(target, 4, hashlib.sha256(b"good").hexdigest(), check_only=False)
    assert list(tmp_path.iterdir()) == []


def test_existing_mismatch_is_preserved(tmp_path: Path) -> None:
    target = tmp_path / "example.dat"
    target.write_bytes(b"original")
    with pytest.raises(ValueError, match="Move the file aside"):
        fetch.acquire(target, 4, hashlib.sha256(b"good").hexdigest(), check_only=False)
    assert target.read_bytes() == b"original"
