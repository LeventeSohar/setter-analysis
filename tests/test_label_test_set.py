"""
Tests for ``tools/label_test_set.py``, the page the held-out set is labelled on.

What is checked is what the module's docstrings claim: which rallies of the
held-out match go on the page (every one the corpus run did not flag as the
analysed team serving, in rally order, other matches ignored), that each plays
the clip's own footage from the rally's first frame, that the page offers the
six labels on keys 1-6 and shows **no pipeline output**, and that ``main``
writes the page or exits 1 naming the unusable input, writing nothing.

The tool reads no config, so there is no ``StubConfig`` here. Every path
``main`` reads or writes is moved under ``tmp_path`` with ``monkeypatch``, so
nothing in ``data/`` is read and no video is opened (NFR-R8). The tool imports
only the standard library, so importing it at the top of this file is safe.
The page's script is parsed by node only through a fixture that skips without
it.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import pytest

from tools import label_test_set as lab

OTHER_MATCH = "usa-bra-vnl2026"

# The reference footage's frame rate, measured by `python -m src.clip
# --count-frames` on rally_0001 (CONTEXT.md section 1: "30 fps"); the page's
# default must match it, since Japan - USA is the same broadcast kind.
MEASURED_FPS = 30.0

# The digits the page's keyboard handler and the docstring's "Keys 1-6" use.
LABEL_KEYS = "123456"

# Values a pipeline run writes, chosen so any of them leaking into the page is
# unmistakable.
PIPELINE_ROW = {
    "proposed": "PROPOSED-LEAK-MARK",
    "proposed_direction": "RIGHT-LEAK-MARK",
    "set_contact": "987654",
    "setter_track": "424242",
    "setter": "SETTER-LEAK-MARK",
}
PIPELINE_FIELDS = ("status", "proposed", "set_contact", "setter")

RUN_COLUMNS = ("clip_id", "status")
CLIPS_COLUMNS = ("clip_id", "file", "first_frame", "last_frame")


# ----------------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------------


def clip_id(rally: int, match: str = lab.MATCH) -> str:
    """A corpus clip id, as ``tools/import_clips.py`` writes them."""
    return f"{match}/rally_{rally:04d}"


def footage(rally: int, match: str = lab.MATCH) -> str:
    """The ``file`` cell of ``clips.csv``: relative to ``data/``."""
    return f"matches/{match}/clips/rally_{rally:04d}.mp4"


def run_row(clip: str, status: str = "ok") -> dict[str, str]:
    """A corpus-run row carrying pipeline output the page must not show."""
    return {"clip_id": clip, "status": status, **PIPELINE_ROW}


def clips_row(clip: str, file: str, first: Any = 15, last: Any = 400) -> dict[str, str]:
    """A ``clips.csv`` row, its frames as the CSV cells they are."""
    return {"clip_id": clip, "file": file, "first_frame": str(first), "last_frame": str(last)}


def near_serve() -> str:
    """A run status flagging the near team serving, as the corpus run writes it."""
    return lab.NEAR_SERVE + " (FR-29)"


def embedded(text: str) -> list[dict[str, Any]]:
    """The items the page's script holds, parsed back from it."""
    found = re.search(r"const ITEMS = (.*);\n", text)
    assert found, "the page holds no ITEMS array"
    return json.loads(found.group(1))


def buttons(text: str) -> list[tuple[str, str]]:
    """Each label button's (key, label), in document order."""
    return re.findall(r'<button data-label="([^"]+)"><kbd>([^<]+)</kbd>', text)


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, str]]) -> None:
    """Write ``rows`` under ``columns``, ignoring any key not in them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """``RUN``, ``CLIPS`` and ``OUT`` moved under ``tmp_path``."""
    moved = {
        "run": tmp_path / "derived" / "corpus_run.csv",
        "clips": tmp_path / "corpus" / "clips.csv",
        "out": tmp_path / "derived" / "test_labelling",
    }
    monkeypatch.setattr(lab, "RUN", moved["run"])
    monkeypatch.setattr(lab, "CLIPS", moved["clips"])
    monkeypatch.setattr(lab, "OUT", moved["out"])
    return moved


@pytest.fixture
def node() -> str:
    """The node executable, or skip: only a parse check needs it."""
    found = shutil.which("node")
    if found is None:
        pytest.skip("node is not installed; the page's script is not parsed")
    return found


# ----------------------------------------------------------------------------
# select_rallies: which rallies
# ----------------------------------------------------------------------------


def test_a_rally_flagged_as_a_near_serve_is_left_off_the_page():
    run = [run_row(clip_id(1), near_serve()), run_row(clip_id(2))]
    clips = {c: clips_row(c, footage(n)) for n, c in ((1, clip_id(1)), (2, clip_id(2)))}
    assert [item["clip_id"] for item in lab.select_rallies(run, clips)] == [clip_id(2)]


def test_the_near_serve_flag_counts_only_at_the_start_of_the_status():
    status = "no serve; not " + lab.NEAR_SERVE
    run = [run_row(clip_id(3), status)]
    clips = {clip_id(3): clips_row(clip_id(3), footage(3))}
    assert [item["clip_id"] for item in lab.select_rallies(run, clips)] == [clip_id(3)]


def test_every_unflagged_status_is_kept_whatever_the_pipeline_made_of_it():
    statuses = ("ok", "error: boom", "no serve (FR-29)", "")
    run = [run_row(clip_id(n), s) for n, s in enumerate(statuses, start=1)]
    clips = {clip_id(n): clips_row(clip_id(n), footage(n)) for n in range(1, len(statuses) + 1)}
    assert len(lab.select_rallies(run, clips)) == len(statuses)


def test_the_rallies_come_back_in_rally_order_whatever_the_run_order():
    rallies = (12, 3, 101, 7)
    run = [run_row(clip_id(n)) for n in rallies]
    clips = {clip_id(n): clips_row(clip_id(n), footage(n)) for n in rallies}
    got = [item["clip_id"] for item in lab.select_rallies(run, clips)]
    assert got == [clip_id(n) for n in sorted(rallies)]


def test_other_matches_are_ignored_even_when_clips_csv_lacks_them():
    run = [run_row(clip_id(1, OTHER_MATCH)), run_row(clip_id(2))]
    clips = {clip_id(2): clips_row(clip_id(2), footage(2))}
    assert [item["clip_id"] for item in lab.select_rallies(run, clips)] == [clip_id(2)]


def test_a_match_whose_name_merely_starts_with_the_held_out_one_is_ignored():
    lookalike = lab.MATCH + "-replay"
    run = [run_row(clip_id(1, lookalike))]
    assert lab.select_rallies(run, {}) == []


def test_the_match_can_be_chosen():
    run = [run_row(clip_id(1, OTHER_MATCH)), run_row(clip_id(2))]
    clips = {clip_id(1, OTHER_MATCH): clips_row(clip_id(1, OTHER_MATCH), footage(1, OTHER_MATCH))}
    got = lab.select_rallies(run, clips, match=OTHER_MATCH)
    assert [item["clip_id"] for item in got] == [clip_id(1, OTHER_MATCH)]


def test_an_empty_run_gives_an_empty_selection():
    assert lab.select_rallies([], {}) == []


# ----------------------------------------------------------------------------
# select_rallies: what each item holds
# ----------------------------------------------------------------------------


def test_the_rally_frames_come_from_clips_csv_as_integers():
    run = [run_row(clip_id(4))]
    clips = {clip_id(4): clips_row(clip_id(4), footage(4), first=16, last=435)}
    (item,) = lab.select_rallies(run, clips)
    assert (item["first_frame"], item["last_frame"]) == (16, 435)
    assert isinstance(item["first_frame"], int) and isinstance(item["last_frame"], int)


@pytest.mark.parametrize("prefix", ["", "data/"], ids=["relative-to-data", "with-data-prefix"])
def test_the_video_path_relative_to_out_is_the_clips_own_file(prefix: str):
    run = [run_row(clip_id(5))]
    clips = {clip_id(5): clips_row(clip_id(5), prefix + footage(5))}
    (item,) = lab.select_rallies(run, clips)
    assert (lab.OUT / item["video"]).resolve() == (lab.ROOT / "data" / footage(5)).resolve()


def test_an_item_carries_nothing_from_the_run():
    run = [run_row(clip_id(6))]
    clips = {clip_id(6): clips_row(clip_id(6), footage(6))}
    (item,) = lab.select_rallies(run, clips)
    assert set(item) == {"clip_id", "video", "first_frame", "last_frame"}


# ----------------------------------------------------------------------------
# select_rallies: refusals
# ----------------------------------------------------------------------------


def test_a_run_clip_missing_from_clips_csv_is_refused_naming_it_and_the_file():
    run = [run_row(clip_id(8))]
    message = rf"^{re.escape(clip_id(8))} is in the run but not in {re.escape(str(lab.CLIPS))}$"
    with pytest.raises(lab.LabellingError, match=message):
        lab.select_rallies(run, {})


def test_a_flagged_clip_missing_from_clips_csv_is_not_refused():
    run = [run_row(clip_id(8), near_serve())]
    assert lab.select_rallies(run, {}) == []


@pytest.mark.parametrize(
    "first, last",
    [("12.5", "400"), ("15", ""), ("fifteen", "400"), ("15", "4e2")],
    ids=["fractional-first", "empty-last", "word-first", "exponent-last"],
)
def test_rally_frames_that_are_not_whole_numbers_are_refused_naming_the_file_and_clip(first, last):
    run = [run_row(clip_id(9))]
    clips = {clip_id(9): clips_row(clip_id(9), footage(9), first=first, last=last)}
    message = rf"^{re.escape(str(lab.CLIPS))}: {re.escape(clip_id(9))} has no whole-number rally frames$"
    with pytest.raises(lab.LabellingError, match=message):
        lab.select_rallies(run, clips)


# ----------------------------------------------------------------------------
# page
# ----------------------------------------------------------------------------


def items_for(rallies: Sequence[int], first: int = 16) -> list[dict[str, Any]]:
    """Items as ``select_rallies`` returns them, each with its own first frame."""
    run = [run_row(clip_id(n)) for n in rallies]
    clips = {clip_id(n): clips_row(clip_id(n), footage(n), first=first + n, last=first + n + 300) for n in rallies}
    return lab.select_rallies(run, clips)


def test_the_page_embeds_every_item_with_its_start_in_seconds():
    fps = 25.0
    items = items_for((1, 2, 3))
    got = embedded(lab.page(items, fps=fps))
    assert [g["clip_id"] for g in got] == [i["clip_id"] for i in items]
    for g, item in zip(got, items):
        assert g["start"] == pytest.approx(item["first_frame"] / fps)
        assert {k: g[k] for k in item} == item


def test_the_default_frame_rate_is_the_measured_one():
    items = items_for((1,))
    (got,) = embedded(lab.page(items))
    assert got["start"] == pytest.approx(items[0]["first_frame"] / MEASURED_FPS)


def test_the_page_offers_one_button_per_label_in_order_on_keys_one_to_six():
    got = buttons(lab.page(items_for((1,))))
    assert got == list(zip(lab.LABELS, LABEL_KEYS))


def test_the_page_has_six_labels_and_the_docstring_names_each():
    assert len(lab.LABELS) == len(LABEL_KEYS)
    for label in lab.LABELS:
        assert f"``{label}``" in lab.__doc__


def test_the_page_states_how_many_rallies_it_holds():
    for n in (0, 1, 7):
        text = lab.page(items_for(range(1, n + 1)))
        assert f"<p class=\"muted\" style=\"margin:0 0 10px\">{n} rallies." in text


def test_no_placeholder_survives_in_the_page():
    assert re.findall(r"@[A-Z]+@", lab.page(items_for((1, 2)))) == []


def test_the_page_shows_no_pipeline_output():
    run = [run_row(clip_id(n), "ok: set 987654 by setter 424242") for n in (1, 2)]
    clips = {clip_id(n): clips_row(clip_id(n), footage(n)) for n in (1, 2)}
    text = lab.page(lab.select_rallies(run, clips))
    for value in PIPELINE_ROW.values():
        assert value not in text
    assert "ok: set" not in text
    for field in PIPELINE_FIELDS:
        assert f'"{field}"' not in text
    assert all(set(g) == {"clip_id", "video", "first_frame", "last_frame", "start"} for g in embedded(text))


def test_the_page_downloads_test_labels_csv_with_the_columns_the_docstring_implies():
    text = lab.page(items_for((1,)))
    assert 'a.download = "test_labels.csv"' in text
    assert '"clip_id,label,note"' in text


def test_the_page_script_parses(node: str, tmp_path: Path):
    text = lab.page(items_for((1, 2, 3)))
    script = re.search(r"<script>\n(.*)</script>", text, re.S)
    assert script, "the page holds no script"
    path = tmp_path / "page.js"
    path.write_text(script.group(1), encoding="utf-8")
    done = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def write_inputs(paths: dict[str, Path], rallies: Sequence[int], flagged: Sequence[int] = ()) -> None:
    """A run and a clips.csv for ``rallies``, those in ``flagged`` near serves."""
    run = [run_row(clip_id(n), near_serve() if n in flagged else "ok") for n in rallies]
    run.append(run_row(clip_id(1, OTHER_MATCH)))
    write_csv(paths["run"], RUN_COLUMNS, run)
    write_csv(paths["clips"], CLIPS_COLUMNS, [clips_row(clip_id(n), footage(n)) for n in rallies])


def test_main_writes_the_page_and_reports_the_count(paths, capsys):
    write_inputs(paths, (1, 2, 3, 4), flagged=(2,))
    assert lab.main([]) == 0
    index = paths["out"] / "index.html"
    got = embedded(index.read_text(encoding="utf-8"))
    assert [g["clip_id"] for g in got] == [clip_id(1), clip_id(3), clip_id(4)]
    out = capsys.readouterr().out
    assert out.strip() == f"wrote {index}: 3 rallies"


def test_main_with_nothing_to_label_still_writes_an_empty_page(paths, capsys):
    write_inputs(paths, (1,), flagged=(1,))
    assert lab.main([]) == 0
    assert embedded((paths["out"] / "index.html").read_text(encoding="utf-8")) == []
    assert capsys.readouterr().out.strip().endswith(": 0 rallies")


@pytest.mark.parametrize("which", ["run", "clips"])
def test_main_exits_1_naming_a_missing_file_and_writes_nothing(paths, capsys, which):
    write_inputs(paths, (1,))
    paths[which].unlink()
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert f"{paths[which]} cannot be read" in err
    assert not paths["out"].exists()


@pytest.mark.parametrize(
    "which, columns, missing",
    [
        ("run", ("clip_id",), "status"),
        ("clips", ("clip_id", "file", "last_frame"), "first_frame"),
        ("clips", ("clip_id", "first_frame", "last_frame"), "file"),
    ],
)
def test_main_exits_1_naming_a_missing_column_and_writes_nothing(paths, capsys, which, columns, missing):
    write_inputs(paths, (1,))
    rows = list(csv.DictReader(paths[which].open(encoding="utf-8")))
    write_csv(paths[which], columns, rows)
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert f"{paths[which]} lacks the column(s) {missing}" in err
    assert not paths["out"].exists()


def test_main_exits_1_on_a_run_clip_missing_from_clips_csv_and_writes_nothing(paths, capsys):
    write_inputs(paths, (1,))
    write_csv(paths["run"], RUN_COLUMNS, [run_row(clip_id(1)), run_row(clip_id(2))])
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert f"{clip_id(2)} is in the run but not in {paths['clips']}" in err
    assert not paths["out"].exists()


def test_main_exits_1_on_fractional_frames_naming_the_patched_file(paths, capsys):
    write_inputs(paths, (1,))
    write_csv(paths["clips"], CLIPS_COLUMNS, [clips_row(clip_id(1), footage(1), first="1.5")])
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert f"error: {paths['clips']}: {clip_id(1)} has no whole-number rally frames" in err
    assert not paths["out"].exists()


# ----------------------------------------------------------------------------
# Short rows, duplicates and where the footage is found from
# ----------------------------------------------------------------------------


def write_raw(path: Path, lines: Sequence[str]) -> None:
    """Write CSV text as given, so a row can be shorter than its header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("dropped", ["clip_id", "status"])
def test_a_run_row_missing_a_cell_is_refused_naming_the_run_file(dropped: str):
    row = run_row(clip_id(1))
    del row[dropped]
    with pytest.raises(lab.LabellingError, match=rf"^{re.escape(str(lab.RUN))} has a short row: "):
        lab.select_rallies([row], {clip_id(1): clips_row(clip_id(1), footage(1))})


def test_a_run_row_whose_status_is_none_is_refused_as_short():
    row = {"clip_id": clip_id(1), "status": None}
    with pytest.raises(lab.LabellingError, match=rf"^{re.escape(str(lab.RUN))} has a short row: "):
        lab.select_rallies([row], {clip_id(1): clips_row(clip_id(1), footage(1))})


def test_a_short_run_row_is_refused_even_for_another_match():
    row = {"clip_id": clip_id(1, OTHER_MATCH), "status": None}
    with pytest.raises(lab.LabellingError, match=r"has a short row: "):
        lab.select_rallies([row], {})


def test_a_clip_listed_twice_in_the_run_is_refused_naming_it_and_the_run_file():
    run = [run_row(clip_id(1)), run_row(clip_id(2)), run_row(clip_id(1))]
    clips = {clip_id(n): clips_row(clip_id(n), footage(n)) for n in (1, 2)}
    message = rf"^{re.escape(str(lab.RUN))} lists {re.escape(clip_id(1))} twice$"
    with pytest.raises(lab.LabellingError, match=message):
        lab.select_rallies(run, clips)


def test_a_clips_row_without_its_file_is_refused_naming_clips_csv_and_the_clip():
    row = clips_row(clip_id(1), footage(1))
    row["file"] = None
    message = rf"^{re.escape(str(lab.CLIPS))} has a short row for {re.escape(clip_id(1))}$"
    with pytest.raises(lab.LabellingError, match=message):
        lab.select_rallies([run_row(clip_id(1))], {clip_id(1): row})


@pytest.mark.parametrize("missing", ["first_frame", "last_frame"])
def test_a_clips_row_without_its_frames_is_refused_naming_clips_csv_and_the_clip(missing: str):
    row = clips_row(clip_id(1), footage(1))
    row[missing] = None
    message = rf"^{re.escape(str(lab.CLIPS))}: {re.escape(clip_id(1))} has no whole-number rally frames$"
    with pytest.raises(lab.LabellingError, match=message):
        lab.select_rallies([run_row(clip_id(1))], {clip_id(1): row})


@pytest.mark.parametrize("prefix", ["", "data/"], ids=["relative-to-data", "with-data-prefix"])
def test_the_video_path_follows_out_wherever_it_is(tmp_path, monkeypatch, prefix: str):
    root = tmp_path / "repo"
    out = tmp_path / "elsewhere" / "deeper" / "pages"
    monkeypatch.setattr(lab, "ROOT", root)
    monkeypatch.setattr(lab, "OUT", out)
    video = root / "data" / footage(1)
    video.parent.mkdir(parents=True)
    video.write_bytes(b"")
    out.mkdir(parents=True)
    (item,) = lab.select_rallies(
        [run_row(clip_id(1))], {clip_id(1): clips_row(clip_id(1), prefix + footage(1))}
    )
    assert not Path(item["video"]).is_absolute()
    assert (out / item["video"]).resolve() == video.resolve()
    assert (out / item["video"]).is_file()


def test_main_writes_video_paths_relative_to_the_patched_out(paths):
    write_inputs(paths, (1,))
    assert lab.main([]) == 0
    (got,) = embedded((paths["out"] / "index.html").read_text(encoding="utf-8"))
    assert (paths["out"] / got["video"]).resolve() == (lab.ROOT / "data" / footage(1)).resolve()


def test_main_exits_1_on_a_short_run_row_and_writes_nothing(paths, capsys):
    write_inputs(paths, (1,))
    write_raw(paths["run"], ["clip_id,status", clip_id(1)])
    assert lab.main([]) == 1
    assert capsys.readouterr().err.startswith(f"error: {paths['run']} has a short row: ")
    assert not paths["out"].exists()


def test_main_exits_1_on_a_clips_row_without_its_file_and_writes_nothing(paths, capsys):
    write_inputs(paths, (1,))
    write_raw(paths["clips"], [",".join(CLIPS_COLUMNS), clip_id(1)])
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.strip() == f"error: {paths['clips']} has a short row for {clip_id(1)}"
    assert not paths["out"].exists()


def test_main_exits_1_on_a_clips_row_without_its_frames_and_writes_nothing(paths, capsys):
    write_inputs(paths, (1,))
    write_raw(paths["clips"], [",".join(CLIPS_COLUMNS), f"{clip_id(1)},{footage(1)}"])
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.strip() == f"error: {paths['clips']}: {clip_id(1)} has no whole-number rally frames"
    assert not paths["out"].exists()


def test_main_exits_1_on_a_clip_listed_twice_and_writes_nothing(paths, capsys):
    write_inputs(paths, (1,))
    write_csv(paths["run"], RUN_COLUMNS, [run_row(clip_id(1)), run_row(clip_id(1))])
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.strip() == f"error: {paths['run']} lists {clip_id(1)} twice"
    assert not paths["out"].exists()


# ----------------------------------------------------------------------------
# page: the keyword arguments another set of rallies uses
# ----------------------------------------------------------------------------


def custom_page(items: Sequence[dict[str, Any]], **overrides: str) -> str:
    """``page`` with every keyword argument set to a marked value, then ``overrides``."""
    values = {
        "title": "TITLE-MARK",
        "heading": "HEADING-MARK",
        "intro": "INTRO-MARK.",
        "storage_key": "KEY-MARK",
        "download": "DOWNLOAD-MARK.csv",
    }
    values.update(overrides)
    return lab.page(items, **values)


def test_the_defaults_give_the_held_out_page():
    text = lab.page(items_for((1,)))
    assert f"<title>{lab.TITLE}</title>" in text
    assert f">{lab.HEADING}</h1>" in text
    assert f"1 rallies. {lab.INTRO} Keys 1-6" in text
    assert f"const KEY = {json.dumps(lab.STORAGE_KEY)};" in text
    assert f"a.download = {json.dumps(lab.DOWNLOAD)};" in text
    assert f"download {lab.DOWNLOAD}</button>" in text


def test_the_held_out_page_names_its_match_and_downloads_test_labels_csv():
    assert "Japan - USA" in lab.HEADING
    assert lab.DOWNLOAD == "test_labels.csv"  # the name the module docstring gives


def test_each_keyword_argument_lands_in_its_own_place():
    text = custom_page(items_for((1, 2)))
    assert "<title>TITLE-MARK</title>" in text
    assert ">HEADING-MARK</h1>" in text
    assert "2 rallies. INTRO-MARK. Keys 1-6" in text
    assert 'const KEY = "KEY-MARK";' in text
    assert 'a.download = "DOWNLOAD-MARK.csv";' in text
    assert "download DOWNLOAD-MARK.csv</button>" in text


def test_no_default_survives_when_every_keyword_argument_is_given():
    text = custom_page(items_for((1,)))
    for default in (lab.TITLE, lab.HEADING, lab.INTRO, lab.STORAGE_KEY, lab.DOWNLOAD):
        assert default not in text
    assert re.findall(r"@[A-Z]+@", text) == []


@pytest.mark.parametrize("field", ["title", "heading", "intro"])
def test_text_shown_on_the_page_is_html_escaped(field: str):
    text = custom_page([], **{field: "<b>A & B</b>"})
    assert "<b>A & B</b>" not in text
    assert "&lt;b&gt;A &amp; B&lt;/b&gt;" in text


def test_the_download_name_is_escaped_on_its_button_and_kept_whole_for_the_browser():
    name = "<b>A & B</b>.csv"
    text = custom_page([], download=name)
    assert "download &lt;b&gt;A &amp; B&lt;/b&gt;.csv</button>" in text
    assert f"a.download = {json.dumps(name)};" in text


def test_the_storage_key_and_download_name_are_javascript_string_literals():
    key, name = 'it\'s "quoted"', 'a "b".csv'
    text = custom_page([], storage_key=key, download=name)
    assert f"const KEY = {json.dumps(key)};" in text
    assert f"a.download = {json.dumps(name)};" in text


def test_the_page_with_keyword_arguments_still_parses(node: str, tmp_path: Path):
    text = custom_page(items_for((1, 2)), storage_key='k"\'', download='d"\'.csv')
    script = re.search(r"<script>\n(.*)</script>", text, re.S)
    assert script, "the page holds no script"
    path = tmp_path / "page.js"
    path.write_text(script.group(1), encoding="utf-8")
    done = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ----------------------------------------------------------------------------
# page: an item's optional start and whole_clip
# ----------------------------------------------------------------------------


def test_an_items_start_overrides_its_first_frame():
    (item,) = items_for((1,))
    (got,) = embedded(lab.page([{**item, "start": 2.5}]))
    assert got["start"] == 2.5
    assert got["first_frame"] == item["first_frame"]


def test_a_start_of_zero_still_overrides_the_first_frame():
    (item,) = items_for((1,))
    assert item["first_frame"] > 0
    (got,) = embedded(lab.page([{**item, "start": 0.0}], fps=MEASURED_FPS))
    assert got["start"] == 0


def test_a_given_start_does_not_depend_on_the_frame_rate():
    (item,) = items_for((1,))
    starts = {embedded(lab.page([{**item, "start": 1.25}], fps=fps))[0]["start"] for fps in (25.0, 30.0, 60.0)}
    assert starts == {1.25}


def test_only_the_item_with_a_start_has_it_overridden():
    first, second = items_for((1, 2))
    got = embedded(lab.page([{**first, "start": 0.0}, second], fps=MEASURED_FPS))
    assert [g["start"] for g in got] == [0, pytest.approx(second["first_frame"] / MEASURED_FPS)]


def test_whole_clip_passes_through_to_the_page_and_is_shown_in_the_title():
    first, second = items_for((1, 2))
    text = lab.page([{**first, "whole_clip": True}, second])
    got = embedded(text)
    assert got[0]["whole_clip"] is True
    assert "whole_clip" not in got[1]
    assert '${it.whole_clip ? " (whole clip)" : ""}' in text


def test_the_page_does_not_change_the_items_it_is_given():
    items = items_for((1, 2))
    before = [dict(item) for item in items]
    lab.page(items, fps=25.0)
    assert items == before
