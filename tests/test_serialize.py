"""Tests for tulip._serialize, the byte-stable serialisation bedrock.

Every committed leaderboard, provenance file, significance report, split lock,
and registry index is regenerated through these helpers, and the whole
reproducibility story rests on them writing byte-identical output for identical
content. That is worth pinning directly, not only through the higher-level
byte-stability tests: sorted keys at every level, floats rounded before
serialising, literal UTF-8 rather than escaped, and a fixed LF line ending on
every platform including this Windows one.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel

from tulip._serialize import (
    HOLD_DELAYS,
    atomic_write_text,
    format_metric,
    markdown_table,
    retry_while_held,
    round_floats,
    save_report,
    sorted_json_text,
    write_markdown,
    write_sorted_json,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_SETTINGS = settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

# JSON-native payloads: exactly the value space model_dump(mode="json") yields,
# so the properties below exercise the same shapes the real reports produce.
_json = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-1000, max_value=1000)
    | st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6)
    | st.text(max_size=8),
    lambda children: (
        st.lists(children, max_size=4)
        | st.dictionaries(st.text(min_size=1, max_size=6), children, max_size=4)
    ),
    max_leaves=15,
)

# A z-with-dot and an a-with-ogonek: real Polish diacritics, built from code
# points so the source file stays ASCII and the assertion is unambiguous.
_POLISH = chr(0x17C) + chr(0x105)


# ------------------------------------------------------------------ format_metric


def test_format_metric_renders_none_as_na() -> None:
    assert format_metric(None) == "n/a"


def test_format_metric_uses_fixed_decimals_and_rounds() -> None:
    assert format_metric(0.5) == "0.5000"  # default is four places
    assert format_metric(0.5, digits=2) == "0.50"
    assert format_metric(0.123456, digits=3) == "0.123"
    assert format_metric(0.0) == "0.0000"
    assert format_metric(-1.25, digits=1) == "-1.2"  # banker's rounding


# ------------------------------------------------------------------ markdown_table


def test_markdown_table_left_aligns_the_first_column_and_right_aligns_the_rest() -> None:
    table = markdown_table(["Model", "F1", "Acc"], [["lr", "0.90", "0.88"], ["nb", "0.80", "0.79"]])
    assert table.splitlines() == [
        "| Model | F1 | Acc |",
        "| :--- | ---: | ---: |",
        "| lr | 0.90 | 0.88 |",
        "| nb | 0.80 | 0.79 |",
    ]
    assert not table.endswith("\n")  # callers add the newline via write_markdown


def test_markdown_table_with_no_rows_is_header_and_separator_only() -> None:
    table = markdown_table(["A", "B"], [])
    assert table.splitlines() == ["| A | B |", "| :--- | ---: |"]


def test_markdown_table_coerces_non_string_cells() -> None:
    table = markdown_table(["n", "p"], [[3, 0.5]])
    assert table.splitlines()[-1] == "| 3 | 0.5 |"


# ------------------------------------------------------------------ round_floats


def test_round_floats_rounds_nested_floats_only() -> None:
    payload = {"score": 0.123456, "counts": [1, 2, 3], "nested": {"f1": 0.98765}, "name": "lr"}
    assert round_floats(payload, 2) == {
        "score": 0.12,
        "counts": [1, 2, 3],
        "nested": {"f1": 0.99},
        "name": "lr",
    }


def test_round_floats_leaves_bools_ints_strings_and_none_untouched() -> None:
    # A bool is a subclass of int, so the explicit guard is what stops True from
    # being rounded to 1.0; ints, strings, and None are never floats to begin with.
    assert round_floats(True, 4) is True
    assert round_floats(False, 4) is False
    assert round_floats(7, 4) == 7
    assert round_floats("0.123456", 2) == "0.123456"
    assert round_floats(None, 2) is None


@_SETTINGS
@given(payload=_json, digits=st.integers(min_value=0, max_value=6))
def test_round_floats_is_idempotent(payload: object, digits: int) -> None:
    once = round_floats(payload, digits)
    assert round_floats(once, digits) == once


# ------------------------------------------------------------------ sorted_json_text


def test_sorted_json_text_sorts_keys_at_every_level() -> None:
    text = sorted_json_text({"b": 1, "a": {"z": 2, "y": 3}})
    assert text == '{\n  "a": {\n    "y": 3,\n    "z": 2\n  },\n  "b": 1\n}'
    assert not text.endswith("\n")  # no trailing newline; the file writer adds it


def test_sorted_json_text_keeps_unicode_literal_not_escaped() -> None:
    text = sorted_json_text({"dialect": _POLISH})
    assert _POLISH in text
    assert "\\u" not in text  # ensure_ascii=False, so no \uXXXX escapes


def test_sorted_json_text_raises_on_unserialisable_unless_default_given() -> None:
    class _Weird:
        pass

    with pytest.raises(TypeError):
        sorted_json_text({"w": _Weird()})
    text = sorted_json_text({"w": _Weird()}, default=lambda _obj: "weird")
    assert '"weird"' in text


@_SETTINGS
@given(data=st.dictionaries(st.text(min_size=1, max_size=6), st.integers(), max_size=8))
def test_sorted_json_text_is_key_order_independent(data: dict[str, int]) -> None:
    items = list(data.items())
    assert sorted_json_text(dict(items)) == sorted_json_text(dict(reversed(items)))


# ------------------------------------------------------------------ write_sorted_json


def test_write_sorted_json_ends_in_one_newline_and_round_trips(tmp_path: Path) -> None:
    payload = {"b": 2, "a": 1}
    path = tmp_path / "nested" / "out.json"
    write_sorted_json(path, payload)
    assert path.parent.is_dir()  # parents created
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert json.loads(text) == payload


def test_write_sorted_json_uses_lf_line_endings_on_every_platform(tmp_path: Path) -> None:
    # The reproducibility guarantee is byte-for-byte, so a CRLF slipping in on
    # Windows would break it. newline="\n" in the writer is what prevents that.
    path = tmp_path / "out.json"
    write_sorted_json(path, {"a": 1, "b": 2})
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert b"\r" not in raw


@_SETTINGS
@given(payload=_json)
def test_write_sorted_json_is_byte_deterministic(payload: object, tmp_path: Path) -> None:
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    write_sorted_json(first, payload)
    write_sorted_json(second, payload)
    raw = first.read_bytes()
    assert raw == second.read_bytes()  # identical content, identical bytes
    assert b"\r\n" not in raw  # LF only, whatever the payload


# ------------------------------------------------------------------ write_markdown


def test_write_markdown_adds_one_newline_and_creates_parents(tmp_path: Path) -> None:
    path = tmp_path / "reports" / "board.md"
    write_markdown(path, "line1\nline2")
    assert path.parent.is_dir()
    assert path.read_text(encoding="utf-8") == "line1\nline2\n"


def test_write_markdown_uses_lf_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "board.md"
    write_markdown(path, "line1\nline2")
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"line2\n")


# ------------------------------------------------------------------ save_report


class _Report(BaseModel):
    name: str
    score: float
    per_class: dict[str, float]


def test_save_report_rounds_floats_when_digits_given(tmp_path: Path) -> None:
    report = _Report(name="lr", score=0.123456, per_class={"podhale": 0.98765})
    path = tmp_path / "report.json"
    save_report(report, path, digits=2)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == {"name": "lr", "score": 0.12, "per_class": {"podhale": 0.99}}


def test_save_report_leaves_floats_unrounded_when_digits_is_none(tmp_path: Path) -> None:
    report = _Report(name="lr", score=0.123456, per_class={"podhale": 0.98765})
    path = tmp_path / "report.json"
    save_report(report, path, digits=None)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["score"] == 0.123456


def test_save_report_is_byte_stable_across_repeated_saves(tmp_path: Path) -> None:
    report = _Report(name="lr", score=0.123456, per_class={"b": 0.5, "a": 0.5})
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    save_report(report, first, digits=4)
    save_report(report, second, digits=4)
    assert first.read_bytes() == second.read_bytes()


def test_atomic_write_text_replaces_the_file_and_leaves_no_temp_file(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "index.json"
    atomic_write_text(path, "old\n")
    atomic_write_text(path, "new\nline\n")
    assert path.read_bytes() == b"new\nline\n"
    assert sorted(entry.name for entry in path.parent.iterdir()) == ["index.json"]


def test_atomic_write_text_keeps_the_old_file_when_the_rename_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "registry.json"
    path.write_bytes(b'{"entries": ["kept"]}\n')

    def fail(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(type(path), "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(path, "{}\n")
    assert path.read_bytes() == b'{"entries": ["kept"]}\n'
    assert [entry.name for entry in tmp_path.iterdir()] == ["registry.json"]


def test_atomic_write_text_never_writes_the_destination_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A failure after the text is written but before it is on disk must not have
    # touched the destination.
    path = tmp_path / "registry.json"
    path.write_bytes(b"whole\n")

    def fail(descriptor: int) -> None:
        raise OSError("write failed")

    monkeypatch.setattr("tulip._serialize.os.fsync", fail)
    with pytest.raises(OSError, match="write failed"):
        atomic_write_text(path, "partial")
    assert path.read_bytes() == b"whole\n"
    assert [entry.name for entry in tmp_path.iterdir()] == ["registry.json"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_atomic_write_text_gives_a_new_file_the_usual_permissions(tmp_path: Path) -> None:
    # tempfile.mkstemp would make it owner-only (0o600).
    umask = os.umask(0o022)
    try:
        atomic_write_text(tmp_path / "registry.json", "{}\n")
    finally:
        os.umask(umask)
    assert stat.S_IMODE((tmp_path / "registry.json").stat().st_mode) == 0o644


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_atomic_write_text_keeps_an_existing_file_mode(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    path.write_text("{}\n", encoding="utf-8")
    path.chmod(0o640)
    atomic_write_text(path, '{"entries": []}\n')
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_atomic_write_text_refuses_a_read_only_file_and_leaves_nothing(tmp_path: Path) -> None:
    # In place, writing a read-only file fails. Replacing it must fail the same
    # way, not overwrite it (POSIX) or strand a read-only temp file (Windows).
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root may write a read-only file, in place or not")
    path = tmp_path / "registry.json"
    path.write_bytes(b"kept\n")
    path.chmod(0o444)
    try:
        with pytest.raises(PermissionError, match="read-only"):
            atomic_write_text(path, "new\n")
        assert path.read_bytes() == b"kept\n"
        assert [entry.name for entry in tmp_path.iterdir()] == ["registry.json"]
    finally:
        path.chmod(0o644)


def test_atomic_write_text_never_touches_a_temp_name_already_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another writer's temporary file holds the first name drawn.
    taken = tmp_path / ".aaaaaaaa.tmp"
    taken.write_bytes(b"another writer\n")
    names = iter(["aaaaaaaa", "bbbbbbbb"])
    monkeypatch.setattr("tulip._serialize.secrets.token_hex", lambda _size: next(names))
    path = tmp_path / "registry.json"
    atomic_write_text(path, "new\n")
    assert next(names, None) is None  # both names were drawn
    assert path.read_bytes() == b"new\n"
    assert taken.read_bytes() == b"another writer\n"


def test_retry_while_held_waits_every_pause_then_raises_the_last_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[float] = []
    attempts: list[int] = []

    def always_held() -> None:
        attempts.append(len(pauses))
        raise PermissionError(f"attempt {len(attempts)}")

    monkeypatch.setattr("tulip._serialize.time.sleep", pauses.append)
    with pytest.raises(PermissionError, match=f"attempt {len(HOLD_DELAYS)}$"):
        retry_while_held(always_held)
    assert pauses == list(HOLD_DELAYS)
    assert attempts == list(range(1, len(HOLD_DELAYS) + 1))  # one pause before each


def test_retry_while_held_succeeds_on_the_last_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    pauses: list[float] = []

    def held_until_the_end() -> str:
        if len(pauses) < len(HOLD_DELAYS):
            raise PermissionError("still held")
        return "done"

    monkeypatch.setattr("tulip._serialize.time.sleep", pauses.append)
    assert retry_while_held(held_until_the_end) == "done"


def test_atomic_write_text_retries_while_the_file_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows refuses the replace while another program has the file open.
    path = tmp_path / "registry.json"
    path.write_bytes(b"old\n")
    real_replace = type(path).replace
    refused: list[str] = []

    def held_once(self: Path, target: Path) -> Path:
        if not refused:
            refused.append(self.name)
            raise PermissionError("registry.json is open in another program")
        return real_replace(self, target)

    def no_fallback(path: Path, text: str) -> None:
        raise AssertionError("a retried replace must not fall back to an in-place write")

    monkeypatch.setattr(type(path), "replace", held_once)
    monkeypatch.setattr("tulip._serialize.HOLD_DELAYS", (0.0, 0.0))
    monkeypatch.setattr("tulip._serialize._write_in_place", no_fallback)
    atomic_write_text(path, "new\n")
    assert refused
    assert path.read_bytes() == b"new\n"
    assert [entry.name for entry in tmp_path.iterdir()] == ["registry.json"]


def test_atomic_write_text_writes_in_place_when_the_rename_stays_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A shared sticky folder lets the user write the file but not rename over it.
    path = tmp_path / "shared.json"
    path.write_bytes(b"old\n")

    def refused(self: Path, target: Path) -> Path:
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(type(path), "replace", refused)
    monkeypatch.setattr("tulip._serialize.HOLD_DELAYS", (0.0, 0.0))
    atomic_write_text(path, "new\n")
    assert path.read_bytes() == b"new\n"
    assert [entry.name for entry in tmp_path.iterdir()] == ["shared.json"]


def test_atomic_write_text_writes_in_place_when_the_folder_takes_no_new_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "report.json"
    path.write_bytes(b"old\n")

    def no_new_files(folder: Path) -> Path:
        raise PermissionError("the folder is not writable")

    monkeypatch.setattr("tulip._serialize._new_temp_file", no_new_files)
    atomic_write_text(path, "new\n")
    assert path.read_bytes() == b"new\n"


def test_a_full_disk_when_creating_the_temp_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only a refusal falls back to an in-place write. A full disk must raise
    # and keep the old file, not truncate it.
    import errno

    path = tmp_path / "registry.json"
    path.write_bytes(b"old\n")

    def full(folder: Path) -> Path:
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr("tulip._serialize._new_temp_file", full)
    with pytest.raises(OSError, match="no space left"):
        atomic_write_text(path, "new\n")
    assert path.read_bytes() == b"old\n"


def test_a_briefly_held_temp_is_still_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # After a failed replace, a temp held for a moment must still be deleted.
    path = tmp_path / "registry.json"
    path.write_bytes(b"old\n")
    real_unlink = type(path).unlink
    held: list[str] = []

    def disk_full(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    def held_once(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".tmp") and not held:
            held.append(self.name)
            raise PermissionError("a virus scanner holds the file")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(type(path), "replace", disk_full)
    monkeypatch.setattr(type(path), "unlink", held_once)
    monkeypatch.setattr("tulip._serialize.HOLD_DELAYS", (0.0, 0.0))
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(path, "new\n")
    assert held
    assert [entry.name for entry in tmp_path.iterdir()] == ["registry.json"]


def test_atomic_write_text_writes_a_device_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --out /dev/null (NUL on Windows) must keep working, leave no temporary
    # file, and never swap the device for a regular file.
    monkeypatch.chdir(tmp_path)
    device = Path(os.devnull)
    if not device.exists():
        pytest.skip("this platform does not report the null device as existing")
    before = device.stat().st_mode
    atomic_write_text(device, "discarded\n")
    assert device.stat().st_mode == before
    assert list(tmp_path.iterdir()) == []


def test_a_failed_replace_removes_a_read_only_temp_and_keeps_the_real_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The temp copies the destination's mode. If that mode is read-only, Windows
    # refuses to delete the temp, which must not hide the replace error.
    path = tmp_path / "registry.json"
    path.write_bytes(b"old\n")
    path.chmod(0o444)

    def disk_full(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr("tulip._serialize.os.access", lambda *args, **kwargs: True)
    monkeypatch.setattr(type(path), "replace", disk_full)
    try:
        with pytest.raises(OSError, match="disk full"):
            atomic_write_text(path, "new\n")
        assert [entry.name for entry in tmp_path.iterdir()] == ["registry.json"]
    finally:
        path.chmod(0o644)


def test_atomic_write_text_uses_a_short_temporary_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A temporary name longer than the destination can go over a path length
    # limit the destination itself is within.
    names: list[str] = []
    real_replace = type(tmp_path).replace

    def record(self: Path, target: Path) -> Path:
        names.append(self.name)
        return real_replace(self, target)

    monkeypatch.setattr(type(tmp_path), "replace", record)
    atomic_write_text(tmp_path / "leaderboard.md", "x\n")
    assert len(names) == 1 and len(names[0]) <= len(".00000000.tmp")


def test_atomic_write_text_writes_through_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "shared" / "leaderboard.md"
    target.parent.mkdir()
    target.write_bytes(b"old\n")
    link = tmp_path / "leaderboard.md"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this account cannot create symlinks")
    atomic_write_text(link, "new\n")
    assert link.is_symlink()
    assert target.read_bytes() == b"new\n"


@pytest.mark.parametrize(
    "write",
    [
        lambda path: write_sorted_json(path, {"b": 1, "a": [1, 2]}),
        lambda path: write_markdown(path, "# Title"),
    ],
    ids=["json", "markdown"],
)
def test_shared_writers_go_through_the_atomic_writer(
    write: Callable[[Path], None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def record(path: Path, text: str) -> None:
        seen.append(text)

    monkeypatch.setattr("tulip._serialize.atomic_write_text", record)
    write(tmp_path / "out")
    assert len(seen) == 1 and seen[0].endswith("\n")
    assert not (tmp_path / "out").exists()
