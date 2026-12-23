import zipfile

import pytest

from malgen.config import Settings
from malgen.db import get_session, init_db
from malgen.ingest import (
    InputKind,
    build_aria2c_command,
    classify_input,
    compute_sha256,
    expand_archive,
    ingest_file,
    ingest_path,
)
from malgen.models import Binary


def test_compute_sha256_known_vector(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert compute_sha256(f) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_ingest_dedups_same_content(tmp_path):
    init_db("sqlite://")
    session = get_session("sqlite://")
    f = tmp_path / "sample.bin"
    f.write_bytes(b"hello")
    store = tmp_path / "store"

    b1 = ingest_file(f, session, store)
    b2 = ingest_file(f, session, store)

    assert b1.id == b2.id
    assert session.query(Binary).count() == 1
    assert b1.store_path == str(store / compute_sha256(f))


def test_classify_input(tmp_path):
    assert classify_input(tmp_path / "a.zip") == InputKind.ARCHIVE
    assert classify_input(tmp_path / "b.tar.gz") == InputKind.ARCHIVE
    assert classify_input(tmp_path / "c.exe") == InputKind.SINGLE
    assert classify_input(tmp_path / "d.torrent") == InputKind.TORRENT


def test_expand_archive_zip(tmp_path):
    zp = tmp_path / "a.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("one.txt", "1")
        zf.writestr("two.txt", "2")

    files = expand_archive(zp, tmp_path / "out", max_size_gb=1)
    assert sorted(p.name for p in files) == ["one.txt", "two.txt"]


def test_expand_archive_blocks_zip_slip(tmp_path):
    zp = tmp_path / "slip.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("ok.txt", "fine")
        zf.writestr("../evil.txt", "boom")

    out = tmp_path / "out"
    files = expand_archive(zp, out, max_size_gb=1)

    assert sorted(p.name for p in files) == ["ok.txt"]
    assert not (out / "evil.txt").exists()


def test_expand_archive_blocks_zip_bomb(tmp_path):
    zp = tmp_path / "bomb.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("big.bin", b"x" * 2048)

    with pytest.raises(ValueError):
        expand_archive(zp, tmp_path / "out", max_size_gb=0.000001)


def test_build_aria2c_command(tmp_path):
    assert build_aria2c_command(tmp_path / "x.torrent", tmp_path / "dl") == [
        "aria2c",
        "--seed-time=0",
        f"--dir={tmp_path / 'dl'}",
        str(tmp_path / "x.torrent"),
    ]


def test_ingest_path_dispatches(tmp_path):
    init_db("sqlite://")
    session = get_session("sqlite://")
    f = tmp_path / "prog.exe"
    f.write_bytes(b"PE")

    cfg = Settings(store_dir=str(tmp_path / "store"))
    binaries = ingest_path(f, cfg, session)

    assert len(binaries) == 1
    assert binaries[0].status == "ingested"
    assert binaries[0].store_path == str(tmp_path / "store" / compute_sha256(f))
