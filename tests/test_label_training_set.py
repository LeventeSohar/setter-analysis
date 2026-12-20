"""
Tests for ``tools/label_training_set.py``, the page the training matches'
unlabelled set directions are labelled on.

What is checked is what the module's docstrings claim: a rally is on the page
when it is from a training match, its ``set_direction`` is empty, its
``usable`` is not "no" and the run did not flag it as the analysed team
serving; a clip the run has no row for is on the page too, played from its
first frame and marked as the whole clip; the USA matches come first, then
Japan - Oman, each in rally order; a clip listed twice in either file, a short
row and fractional rally frames are refused; the page is the held-out page's
layout with this tool's own title, heading, intro, storage key and download
name, and shows no pipeline output; nothing is written to ``clips.csv``.

The tool reads no config, so there is no ``StubConfig``. Every path the tool
reads or writes is moved under ``tmp_path`` with ``monkeypatch``; all rows are
synthetic and no video is opened (NFR-R8). The tool imports only the standard
library and ``tools.label_test_set``, so importing it at the top is safe.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Sequence

import pytest

from tools import label_test_set as held
from tools import label_training_set as lab

USA_BRA, USA_BUL, JPN_OMA = lab.MATCH_ORDER
UNLISTED_MATCH = "aaa-zzz-test2099"  # sorts before every listed match by name

# Values a pipeline run writes, chosen so any of them leaking into the page is
# unmistakable.
PIPELINE_ROW = {
    "proposed": "PROPOSED-LEAK-MARK",
    "proposed_direction": "RIGHT-LEAK-MARK",
    "set_contact": "987654",
    "setter": "SETTER-LEAK-MARK",
}

RUN_COLUMNS = ("clip_id", "status", *PIPELINE_ROW)
CLIPS_COLUMNS = (
    "clip_id", "file", "first_frame", "last_frame", "usable", "set_direction",
    "notes", "proposed", "proposed_direction",
)


# ----------------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------------


def clip_id(rally: int, match: str = USA_BRA) -> str:
    """A corpus clip id, as ``tools/import_clips.py`` writes them."""
    return f"{match}/rally_{rally:04d}"


def footage(rally: int, match: str = USA_BRA) -> str:
    """The ``file`` cell of ``clips.csv``: relative to ``data/``."""
    return f"matches/{match}/clips/rally_{rally:04d}.mp4"


def run_row(clip: str, status: str = "ok") -> dict[str, str]:
    """A corpus-run row carrying pipeline output the page must not show."""
    return {"clip_id": clip, "status": status, **PIPELINE_ROW}


def clips_row(
    clip: str, *, first: Any = 15, last: Any = 400, usable: str = "", direction: str = ""
) -> dict[str, str]:
    """A ``clips.csv`` row, its footage derived from the id, frames as CSV cells."""
    match, rally = clip.split("/")
    return {
        "clip_id": clip,
        "file": f"matches/{match}/clips/{rally}.mp4",
        "first_frame": str(first),
        "last_frame": str(last),
        "usable": usable,
        "set_direction": direction,
        "notes": "CHECK: NOTE-LEAK-MARK",
        "proposed": PIPELINE_ROW["proposed"],
        "proposed_direction": PIPELINE_ROW["proposed_direction"],
    }


def near_serve() -> str:
    """A run status flagging the near team serving, as the corpus run writes it."""
    return held.NEAR_SERVE + " (FR-29)"


def ids(items: Sequence[dict[str, Any]]) -> list[str]:
    """The clip ids of selected items, in order."""
    return [item["clip_id"] for item in items]


def selected(*clips: dict[str, str], run: Sequence[dict[str, str]] | None = None) -> list[str]:
    """The ids selected from ``clips``, every clip given an ``ok`` run row unless ``run`` is given."""
    if run is None:
        run = [run_row(c["clip_id"]) for c in clips]
    return ids(lab.select_rallies(run, list(clips)))


def embedded(text: str) -> list[dict[str, Any]]:
    """The items the page's script holds, parsed back from it."""
    found = re.search(r"const ITEMS = (.*);\n", text)
    assert found, "the page holds no ITEMS array"
    return json.loads(found.group(1))


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, str]]) -> None:
    """Write ``rows`` under ``columns``, ignoring any key not in them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """This tool's ``RUN``, ``CLIPS`` and ``OUT`` moved under ``tmp_path``.

    The tool binds ``RUN`` and ``CLIPS`` from the held-out module at import,
    so they are patched on this module, where its messages and ``main`` read them.
    """
    moved = {
        "run": tmp_path / "derived" / "corpus_run.csv",
        "clips": tmp_path / "corpus" / "clips.csv",
        "out": tmp_path / "derived" / "training_labelling",
    }
    monkeypatch.setattr(lab, "RUN", moved["run"])
    monkeypatch.setattr(lab, "CLIPS", moved["clips"])
    monkeypatch.setattr(lab, "OUT", moved["out"])
    return moved


# ----------------------------------------------------------------------------
# select_rallies: which rallies
# ----------------------------------------------------------------------------


def test_an_unlabelled_training_rally_the_run_passed_is_on_the_page():
    assert selected(clips_row(clip_id(1))) == [clip_id(1)]


def test_the_held_out_match_is_never_on_the_page():
    rows = [clips_row(clip_id(1, lab.HELD_OUT)), clips_row(clip_id(2))]
    assert selected(*rows) == [clip_id(2)]


def test_the_held_out_match_is_left_off_even_with_no_run_row():
    assert selected(clips_row(clip_id(1, lab.HELD_OUT)), run=[]) == []


def test_the_held_out_match_is_the_one_held_out_by_the_test_page():
    assert lab.HELD_OUT == held.MATCH


def test_the_held_out_match_can_be_chosen():
    rows = [clips_row(clip_id(1, USA_BUL)), clips_row(clip_id(2))]
    assert ids(lab.select_rallies([run_row(r["clip_id"]) for r in rows], rows, held_out=USA_BUL)) == [clip_id(2)]


def test_a_match_whose_name_merely_starts_with_the_held_out_one_is_kept():
    lookalike = lab.HELD_OUT + "-replay"
    assert selected(clips_row(clip_id(1, lookalike))) == [clip_id(1, lookalike)]


@pytest.mark.parametrize("direction", ["LEFT", "MIDDLE", "RIGHT", " RIGHT "])
def test_a_rally_with_an_approved_direction_is_left_off(direction: str):
    rows = [clips_row(clip_id(1), direction=direction), clips_row(clip_id(2))]
    assert selected(*rows) == [clip_id(2)]


def test_a_direction_of_only_whitespace_counts_as_empty():
    assert selected(clips_row(clip_id(1), direction="   ")) == [clip_id(1)]


@pytest.mark.parametrize("usable", ["no", "No", "NO", " no "])
def test_a_rally_marked_unusable_is_left_off_whatever_the_case(usable: str):
    rows = [clips_row(clip_id(1), usable=usable), clips_row(clip_id(2))]
    assert selected(*rows) == [clip_id(2)]


@pytest.mark.parametrize("usable", ["", "yes", "not sure", "nope"])
def test_any_usable_but_no_keeps_the_rally(usable: str):
    assert selected(clips_row(clip_id(1), usable=usable)) == [clip_id(1)]


def test_a_row_with_no_usable_key_at_all_keeps_the_rally():
    row = clips_row(clip_id(1))
    del row["usable"]
    assert selected(row) == [clip_id(1)]


def test_an_unusable_clip_with_no_run_row_is_still_left_off():
    assert selected(clips_row(clip_id(1), usable="no"), run=[]) == []


def test_a_rally_flagged_as_a_near_serve_is_left_off():
    rows = [clips_row(clip_id(1)), clips_row(clip_id(2))]
    run = [run_row(clip_id(1), near_serve()), run_row(clip_id(2))]
    assert selected(*rows, run=run) == [clip_id(2)]


def test_the_near_serve_flag_counts_only_at_the_start_of_the_status():
    run = [run_row(clip_id(1), "no serve; not " + held.NEAR_SERVE)]
    assert selected(clips_row(clip_id(1)), run=run) == [clip_id(1)]


@pytest.mark.parametrize("status", ["ok", "error: boom", "no serve (FR-29)", ""])
def test_every_unflagged_status_is_kept_whatever_the_pipeline_made_of_it(status: str):
    assert selected(clips_row(clip_id(1)), run=[run_row(clip_id(1), status)]) == [clip_id(1)]


def test_a_run_row_for_a_clip_not_in_clips_csv_is_ignored():
    run = [run_row(clip_id(1)), run_row(clip_id(9))]
    assert selected(clips_row(clip_id(1)), run=run) == [clip_id(1)]


def test_empty_inputs_give_an_empty_selection():
    assert lab.select_rallies([], []) == []


# ----------------------------------------------------------------------------
# select_rallies: a clip the run never reached
# ----------------------------------------------------------------------------


def test_a_clip_with_no_run_row_is_on_the_page_played_from_its_first_frame():
    (item,) = lab.select_rallies([], [clips_row(clip_id(1), first=142, last=434)])
    assert item["clip_id"] == clip_id(1)
    assert item["start"] == 0
    assert item["whole_clip"] is True


def test_a_whole_clip_item_still_carries_its_rally_frames():
    (item,) = lab.select_rallies([], [clips_row(clip_id(1), first=142, last=434)])
    assert (item["first_frame"], item["last_frame"]) == (142, 434)


def test_a_clip_the_run_reached_is_not_marked_whole_and_has_no_start_override():
    (item,) = lab.select_rallies([run_row(clip_id(1))], [clips_row(clip_id(1))])
    assert set(item) == {"clip_id", "video", "first_frame", "last_frame"}


def test_a_whole_clip_item_carries_nothing_from_clips_csv_but_its_footage_and_frames():
    (item,) = lab.select_rallies([], [clips_row(clip_id(1))])
    assert set(item) == {"clip_id", "video", "first_frame", "last_frame", "start", "whole_clip"}


# ----------------------------------------------------------------------------
# select_rallies: order
# ----------------------------------------------------------------------------


def test_the_usa_matches_come_first_then_japan_oman_each_in_rally_order():
    order = [
        clip_id(7, JPN_OMA), clip_id(12, USA_BUL), clip_id(3, USA_BRA),
        clip_id(2, JPN_OMA), clip_id(1, USA_BUL), clip_id(101, USA_BRA),
    ]
    rows = [clips_row(c) for c in order]
    assert selected(*rows) == [
        clip_id(3, USA_BRA), clip_id(101, USA_BRA),
        clip_id(1, USA_BUL), clip_id(12, USA_BUL),
        clip_id(2, JPN_OMA), clip_id(7, JPN_OMA),
    ]


def test_the_match_order_puts_both_usa_matches_before_japan_oman():
    assert [m.startswith("usa-") for m in lab.MATCH_ORDER] == [True, True, False]
    assert lab.MATCH_ORDER[-1].startswith("jpn-oma")


def test_an_unlisted_match_comes_after_every_listed_one_though_its_name_sorts_first():
    rows = [clips_row(clip_id(1, UNLISTED_MATCH)), clips_row(clip_id(5, JPN_OMA))]
    assert selected(*rows) == [clip_id(5, JPN_OMA), clip_id(1, UNLISTED_MATCH)]


def test_whole_clip_rallies_take_their_place_in_rally_order():
    rows = [clips_row(clip_id(n)) for n in (3, 1, 2)]
    run = [run_row(clip_id(3)), run_row(clip_id(1))]
    items = lab.select_rallies(run, rows)
    assert ids(items) == [clip_id(1), clip_id(2), clip_id(3)]
    assert [bool(item.get("whole_clip")) for item in items] == [False, True, False]


# ----------------------------------------------------------------------------
# select_rallies: what each item holds
# ----------------------------------------------------------------------------


def test_the_rally_frames_come_from_clips_csv_as_integers():
    (item,) = lab.select_rallies([run_row(clip_id(4))], [clips_row(clip_id(4), first=16, last=435)])
    assert (item["first_frame"], item["last_frame"]) == (16, 435)
    assert isinstance(item["first_frame"], int) and isinstance(item["last_frame"], int)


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
    row = clips_row(clip_id(1))
    row["file"] = prefix + footage(1)
    (item,) = lab.select_rallies([run_row(clip_id(1))], [row])
    assert not Path(item["video"]).is_absolute()
    assert (out / item["video"]).resolve() == video.resolve()
    assert (out / item["video"]).is_file()


def test_the_default_page_lives_apart_from_the_held_out_page():
    assert lab.OUT != held.OUT
    assert lab.OUT.parent == held.OUT.parent


# ----------------------------------------------------------------------------
# select_rallies: refusals
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("dropped", ["clip_id", "status"])
def test_a_run_row_missing_a_cell_is_refused_naming_the_run_file(dropped: str):
    row = run_row(clip_id(1))
    del row[dropped]
    with pytest.raises(held.LabellingError, match=rf"^{re.escape(str(lab.RUN))} has a short row: "):
        lab.select_rallies([row], [clips_row(clip_id(1))])


def test_a_short_run_row_is_refused_even_for_a_clip_not_on_the_page():
    row = {"clip_id": clip_id(1, lab.HELD_OUT), "status": None}
    with pytest.raises(held.LabellingError, match=rf"^{re.escape(str(lab.RUN))} has a short row: "):
        lab.select_rallies([row], [])


def test_a_clip_listed_twice_in_the_run_is_refused_naming_it_and_the_run_file():
    run = [run_row(clip_id(1)), run_row(clip_id(2)), run_row(clip_id(1))]
    message = rf"^{re.escape(str(lab.RUN))} lists {re.escape(clip_id(1))} twice$"
    with pytest.raises(held.LabellingError, match=message):
        lab.select_rallies(run, [clips_row(clip_id(1)), clips_row(clip_id(2))])


def test_a_clip_listed_twice_in_the_run_is_refused_even_when_flagged():
    run = [run_row(clip_id(1), near_serve()), run_row(clip_id(1), near_serve())]
    with pytest.raises(held.LabellingError, match=rf"lists {re.escape(clip_id(1))} twice$"):
        lab.select_rallies(run, [])


def test_a_clip_listed_twice_in_clips_csv_is_refused_naming_it_and_clips_csv():
    rows = [clips_row(clip_id(1)), clips_row(clip_id(2)), clips_row(clip_id(1))]
    message = rf"^{re.escape(str(lab.CLIPS))} lists {re.escape(clip_id(1))} twice$"
    with pytest.raises(held.LabellingError, match=message):
        lab.select_rallies([], rows)


def test_a_labelled_clip_listed_twice_in_clips_csv_is_refused_too():
    rows = [clips_row(clip_id(1), direction="LEFT"), clips_row(clip_id(1), direction="LEFT")]
    with pytest.raises(held.LabellingError, match=rf"^{re.escape(str(lab.CLIPS))} lists "):
        lab.select_rallies([], rows)


@pytest.mark.parametrize("dropped", ["clip_id", "file", "set_direction"])
def test_a_clips_row_missing_a_cell_is_refused_naming_clips_csv(dropped: str):
    row = clips_row(clip_id(1))
    row[dropped] = None
    with pytest.raises(held.LabellingError, match=rf"^{re.escape(str(lab.CLIPS))} has a short row: "):
        lab.select_rallies([run_row(clip_id(1))], [row])


@pytest.mark.parametrize(
    "first, last",
    [("12.5", "400"), ("15", ""), ("fifteen", "400"), ("15", "4e2"), (None, "400"), ("15", None)],
    ids=["fractional-first", "empty-last", "word-first", "exponent-last", "none-first", "none-last"],
)
def test_rally_frames_that_are_not_whole_numbers_are_refused_naming_the_file_and_clip(first, last):
    row = clips_row(clip_id(9))
    row["first_frame"], row["last_frame"] = first, last
    message = rf"^{re.escape(str(lab.CLIPS))}: {re.escape(clip_id(9))} has no whole-number rally frames$"
    with pytest.raises(held.LabellingError, match=message):
        lab.select_rallies([run_row(clip_id(9))], [row])


def test_fractional_frames_are_refused_on_a_clip_the_run_never_reached():
    row = clips_row(clip_id(9), first="1.5")
    with pytest.raises(held.LabellingError, match=r"has no whole-number rally frames$"):
        lab.select_rallies([], [row])


# ----------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------


def training_page(items: Sequence[dict[str, Any]]) -> str:
    """The page as ``main`` builds it."""
    return held.page(
        items, title=lab.TITLE, heading=lab.HEADING, intro=lab.INTRO,
        storage_key=lab.STORAGE_KEY, download=lab.DOWNLOAD,
    )


def test_the_training_page_keeps_its_labels_apart_from_the_held_out_ones():
    assert lab.STORAGE_KEY != held.STORAGE_KEY
    assert lab.DOWNLOAD != held.DOWNLOAD
    assert lab.DOWNLOAD == "training_labels.csv"  # the name the module docstring gives


def test_the_training_page_names_what_it_labels_not_the_held_out_match():
    assert "Japan - USA" not in lab.HEADING and "held-out" not in lab.HEADING
    assert lab.TITLE != held.TITLE


def test_the_intro_names_the_whole_clip_marking_the_page_shows():
    text = training_page(lab.select_rallies([], [clips_row(clip_id(1))]))
    assert "whole clip" in lab.INTRO
    assert '" (whole clip)"' in text


def test_a_whole_clip_rally_starts_at_zero_seconds_on_the_page():
    rows = [clips_row(clip_id(1), first=142), clips_row(clip_id(2), first=30)]
    got = embedded(training_page(lab.select_rallies([run_row(clip_id(2))], rows)))
    assert [(g["clip_id"], g["start"], g.get("whole_clip")) for g in got] == [
        (clip_id(1), 0, True),
        (clip_id(2), pytest.approx(30 / 30.0), None),
    ]


def test_the_training_page_offers_the_held_out_pages_labels():
    text = training_page([])
    assert re.findall(r'<button data-label="([^"]+)">', text) == list(held.LABELS)
    for label in held.LABELS:
        assert f"``{label}``" in lab.__doc__


def test_the_training_page_shows_no_pipeline_output():
    rows = [clips_row(clip_id(n)) for n in (1, 2)]
    run = [run_row(clip_id(1), "ok: set 987654 by setter 424242")]
    text = training_page(lab.select_rallies(run, rows))
    for value in PIPELINE_ROW.values():
        assert value not in text
    assert "NOTE-LEAK-MARK" not in text
    assert "ok: set" not in text


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def write_inputs(paths: dict[str, Path], clips: Sequence[dict[str, str]], run: Sequence[dict[str, str]]) -> None:
    """Write the run and clips.csv under the patched paths."""
    write_csv(paths["run"], RUN_COLUMNS, run)
    write_csv(paths["clips"], CLIPS_COLUMNS, clips)


def ordinary_inputs(paths: dict[str, Path]) -> None:
    """Five rallies: one labelled, one near serve, one never run, one held out, one plain."""
    clips = [
        clips_row(clip_id(1)),
        clips_row(clip_id(2), direction="LEFT"),
        clips_row(clip_id(3)),
        clips_row(clip_id(4, JPN_OMA)),
        clips_row(clip_id(5, lab.HELD_OUT)),
    ]
    run = [run_row(clip_id(1)), run_row(clip_id(2)), run_row(clip_id(3), near_serve()), run_row(clip_id(5, lab.HELD_OUT))]
    write_inputs(paths, clips, run)


def test_main_writes_the_page_and_reports_the_count_and_the_whole_clips(paths, capsys):
    ordinary_inputs(paths)
    assert lab.main([]) == 0
    index = paths["out"] / "index.html"
    text = index.read_text(encoding="utf-8")
    assert ids(embedded(text)) == [clip_id(1), clip_id(4, JPN_OMA)]
    assert capsys.readouterr().out.strip() == f"wrote {index}: 2 rallies (1 played as the whole clip)"


def test_main_writes_the_training_pages_own_title_key_and_download(paths):
    ordinary_inputs(paths)
    assert lab.main([]) == 0
    text = (paths["out"] / "index.html").read_text(encoding="utf-8")
    assert f"<title>{lab.TITLE}</title>" in text
    assert f">{lab.HEADING}</h1>" in text
    assert f"rallies. {lab.INTRO} Keys 1-6" in text
    assert f"const KEY = {json.dumps(lab.STORAGE_KEY)};" in text
    assert f"a.download = {json.dumps(lab.DOWNLOAD)};" in text
    assert held.STORAGE_KEY not in text and held.DOWNLOAD not in text


def test_main_writes_nothing_to_clips_csv_or_the_run(paths):
    ordinary_inputs(paths)
    before = (paths["clips"].read_bytes(), paths["run"].read_bytes())
    assert lab.main([]) == 0
    assert (paths["clips"].read_bytes(), paths["run"].read_bytes()) == before


def test_main_with_nothing_to_label_still_writes_an_empty_page(paths, capsys):
    write_inputs(paths, [clips_row(clip_id(1), direction="RIGHT")], [run_row(clip_id(1))])
    assert lab.main([]) == 0
    assert embedded((paths["out"] / "index.html").read_text(encoding="utf-8")) == []
    assert capsys.readouterr().out.strip().endswith(": 0 rallies (0 played as the whole clip)")


@pytest.mark.parametrize("which", ["run", "clips"])
def test_main_exits_1_naming_a_missing_file_and_writes_nothing(paths, capsys, which):
    ordinary_inputs(paths)
    paths[which].unlink()
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"error: {paths[which]} cannot be read")
    assert not paths["out"].exists()


@pytest.mark.parametrize(
    "which, missing",
    [("run", "status"), ("clips", "set_direction"), ("clips", "usable"), ("clips", "first_frame"), ("clips", "file")],
)
def test_main_exits_1_naming_a_missing_column_and_writes_nothing(paths, capsys, which, missing):
    ordinary_inputs(paths)
    rows = list(csv.DictReader(paths[which].open(encoding="utf-8")))
    columns = RUN_COLUMNS if which == "run" else CLIPS_COLUMNS
    write_csv(paths[which], [c for c in columns if c != missing], rows)
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.strip() == f"error: {paths[which]} lacks the column(s) {missing}"
    assert not paths["out"].exists()


def test_main_exits_1_on_a_clip_listed_twice_in_clips_csv_and_writes_nothing(paths, capsys):
    write_inputs(paths, [clips_row(clip_id(1)), clips_row(clip_id(1))], [])
    assert lab.main([]) == 1
    assert capsys.readouterr().err.strip() == f"error: {paths['clips']} lists {clip_id(1)} twice"
    assert not paths["out"].exists()


def test_main_exits_1_on_fractional_frames_naming_the_patched_file(paths, capsys):
    write_inputs(paths, [clips_row(clip_id(1), first="1.5")], [run_row(clip_id(1))])
    assert lab.main([]) == 1
    err = capsys.readouterr().err
    assert err.strip() == f"error: {paths['clips']}: {clip_id(1)} has no whole-number rally frames"
    assert not paths["out"].exists()


def test_main_exits_1_on_a_short_run_row_and_writes_nothing(paths, capsys):
    write_csv(paths["clips"], CLIPS_COLUMNS, [clips_row(clip_id(1))])
    paths["run"].parent.mkdir(parents=True, exist_ok=True)
    paths["run"].write_text("clip_id,status\n" + clip_id(1) + "\n", encoding="utf-8")
    assert lab.main([]) == 1
    assert capsys.readouterr().err.startswith(f"error: {paths['run']} has a short row: ")
    assert not paths["out"].exists()


def test_main_writes_video_paths_relative_to_the_patched_out(paths):
    write_inputs(paths, [clips_row(clip_id(1))], [run_row(clip_id(1))])
    assert lab.main([]) == 0
    (got,) = embedded((paths["out"] / "index.html").read_text(encoding="utf-8"))
    assert (paths["out"] / got["video"]).resolve() == (lab.ROOT / "data" / footage(1)).resolve()
