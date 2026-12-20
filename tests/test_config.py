"""Tests for the config loader. No video, no other stage (NFR-R8)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config.loader import (
    DEFAULT_CONFIG_PATH,
    Config,
    ConfigError,
    ConfigFileError,
    MissingConfigKeyError,
    UnknownConfigKeyError,
    describe,
    flatten,
    load_config,
    main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SHIPPED_CONFIG = REPO_ROOT / "config" / "default.yaml"

# Every key section 5 of CONTEXT.md declares, with the values it records.
EXPECTED_SET_VALUES = {
    "clip.min_duration": 2.0,
    "court.min_line_length_fraction": 0.15,
    "court.max_cross_angle_degrees": 25.0,
    "court.min_side_angle_degrees": 50.0,
    "court.merge_tolerance_pixels": 10.0,
    "court.max_sample_disagreement_pixels": 5.0,
    "court.min_frame_support": 0.6,
    "court.max_fit_residual_pixels": 2.5,
    "court.min_cross_line_coverage_fraction": 0.8,
    "court.max_cross_line_overhang_fraction": 0.05,
    "court.side_line_band_margin_pixels": 10.0,
    "court.canny_low": 60,
    "court.canny_high": 180,
    "court.hough_threshold": 80,
    "court.hough_min_length_pixels": 90,
    "court.hough_max_gap_pixels": 12,
    "clip.max_duration": 60.0,
    "rotation.reference_window_frames": 30,
    "rotation.min_track_observations": 1,
    "rotation.min_row_margin": 1.0,
    "rotation.min_slot_margin": 0.75,
    "rotation.max_stationary_speed_metres_per_second": 0.5,
    "detector.far_margin_metres": 8.0,
    "serve.min_jump_box_heights": 0.15,
    "serve.standing_window_seconds": 1.0,
    "serve.max_take_off_metres": 2.0,
    "serve.max_jump_gap_seconds": 1.0,
    "serve.frame_edge_tolerance_pixels": 3.0,
    "serve.min_near_server_seconds": 0.33,
    "serve.near_server_window_seconds": 6.0,
    "serve.max_ball_gap_seconds": 0.17,
    "serve.min_ball_drop_pixels": 60.0,
    "serve.ball_server_window_seconds": 1.0,
    "serve.min_ball_above_head_box_heights": 0.25,
    "setter.convergence_window_seconds": 1.5,
    "setter.ambiguity_margin": 0.5,
    "setter.min_seen_fraction": 0.33,
    "calibration.min_confidence": 0.5,
    "calibration.max_check_error_metres": 0.5,
    "detector.confidence": 0.2,
    "detector.min_box_height_pixels": 150,
    "detector.court_margin_metres": 2.0,
    "detector.occluder_row_tolerance_pixels": 5.0,
    "detector.min_occluder_frame_fraction": 0.5,
    "track.max_speed_box_heights_per_second": 8.0,
    "track.min_confirm_observations": 3,
    "track.max_missing_seconds": 0.5,
    "track.max_colour_distance": 20.0,
    "track.torso_top_fraction": 0.2,
    "track.torso_bottom_fraction": 0.5,
    "track.torso_width_fraction": 0.5,
    "teams.min_track_observations": 10,
    "teams.max_colour_distance": 25.0,
    "ball.min_confidence": 0.05,
    "ball.max_speed_pixels_per_second": 1800.0,
    "ball.max_gap_seconds": 0.17,
    "ball.min_track_points": 6,
    "ball.min_track_travel_pixels": 60.0,
    "ball.feet_band_box_heights": 0.1,
    "set.min_reversal_pixels": 40.0,
    "set.reversal_window_seconds": 0.27,
    "set.max_reach_box_widths": 0.75,
    "set.max_above_box_top": 0.5,
    "set.max_below_box_top": 0.35,
    "set.max_frame_offset_seconds": 0.1,
    "set.max_short_of_net_metres": 4.2,
    "set.min_named_seconds_after_serve": 1.5,
    "set.max_named_seconds_after_serve": 3.0,
    "attack.window_seconds": 1.5,
    "attack.max_ball_gap_seconds": 0.17,
    "attack.min_apex_drop_pixels": 30.0,
    "attack.max_fall_pixels": 150.0,
    "attack.max_reach_box_widths": 0.75,
    "attack.max_above_box_top": 0.5,
    "attack.max_below_box_top": 0.35,
    "attack.max_short_of_net_metres": 1.0,
    "sampling.max_frame_width_pixels": 1280,
    "pose.window_seconds": 1.0,
    "pose.min_confidence": 0.1,
    "pose.min_box_overlap": 0.5,
    "features.distance_window_start_seconds": 0.567,
    "features.distance_window_end_seconds": 0.333,
    "features.early_window_start_seconds": 1.0,
    "features.min_distance_frames": 3,
    "features.shoulder_end_seconds": 0.1,
    "features.shoulder_window_seconds": 0.25,
    "features.min_keypoint_confidence": 0.5,
    "features.min_shoulder_span_metres": 0.25,
    "features.min_shoulder_frames": 3,
    "features.min_shoulder_consistency": 0.6,
    "classify.ridge_penalty": 10,
    "classify.logistic_penalty": 1.0,
    "classify.logistic_max_iterations": 50,
    "classify.logistic_tolerance": 1.0e-9,
    "classify.coach_weight": 0.3,
}
EXPECTED_UNSET_KEYS = (
    "detector.crop_margin",
    "sampling.serve_window",
    "sampling.set_window",
    "sampling.stride",
)


def write_yaml(path: Path, text: str) -> Path:
    """Write a YAML file for one test and return its path."""
    path.write_text(text, encoding="utf-8")
    return path


#flatten 


def test_flatten_returns_dotted_keys():
    assert flatten({"a": {"b": 1}}) == {"a.b": 1}


def test_flatten_handles_several_levels():
    assert flatten({"a": {"b": {"c": 2}}}) == {"a.b.c": 2}


def test_flatten_keeps_top_level_scalars():
    assert flatten({"a": 1, "b": {"c": 2}}) == {"a": 1, "b.c": 2}


def test_flatten_preserves_none():
    assert flatten({"a": {"b": None}}) == {"a.b": None}


def test_flatten_treats_a_list_as_a_leaf():
    assert flatten({"a": {"b": [1, 2]}}) == {"a.b": [1, 2]}


def test_flatten_treats_an_empty_mapping_as_a_leaf():
    """An empty section must not vanish, or a typo'd section looks undeclared."""
    assert flatten({"a": {}}) == {"a": {}}


def test_flatten_of_an_empty_mapping_is_empty():
    assert flatten({}) == {}


def test_flatten_accepts_a_prefix():
    assert flatten({"b": 1}, prefix="a.") == {"a.b": 1}


#the shipped default file 


def test_shipped_config_loads():
    assert isinstance(load_config(SHIPPED_CONFIG), Config)


def test_shipped_config_declares_every_key_the_tables_list():
    """The shipped file holds exactly the keys the two tables above name.

    Named after what it checks rather than after a number. It was
    ``test_shipped_config_declares_thirteen_keys`` asserting 26 — a name left
    behind by an earlier bump, which is the same class of drift section 11 is
    about, just inside a test. Deriving the count means the next bump cannot
    leave this one lying either.
    """
    expected = len(EXPECTED_SET_VALUES) + len(EXPECTED_UNSET_KEYS)
    assert len(load_config(SHIPPED_CONFIG)) == expected


@pytest.mark.parametrize("key, value", sorted(EXPECTED_SET_VALUES.items()))
def test_shipped_config_sets_every_value_the_table_records(key: str, value: object):
    """Covers clip, court, rotation and calibration, not just rotation."""
    assert load_config(SHIPPED_CONFIG).get(key) == value


@pytest.mark.parametrize("key", EXPECTED_UNSET_KEYS)
def test_shipped_config_declares_the_unwritten_stage_keys(key: str):
    """Declared but unset: the file is the register of what is still to choose."""
    config = load_config(SHIPPED_CONFIG)
    assert key in config
    assert not config.is_set(key)


@pytest.mark.parametrize("key", EXPECTED_UNSET_KEYS)
def test_reading_an_unset_shipped_key_raises(key: str):
    with pytest.raises(MissingConfigKeyError):
        load_config(SHIPPED_CONFIG).get(key)


def test_shipped_config_unset_keys_are_exactly_the_expected_ones():
    """Both directions: no key left unset that should be chosen, and none
    quietly chosen that the table still lists as outstanding."""
    assert load_config(SHIPPED_CONFIG).unset_keys() == EXPECTED_UNSET_KEYS


def test_default_config_path_points_at_the_shipped_file():
    assert (REPO_ROOT / DEFAULT_CONFIG_PATH).resolve() == SHIPPED_CONFIG.resolve()


def test_shipped_config_declares_no_court_dimensions():
    """Court geometry belongs to CourtModel (NFR-R5), not to config.

    The ``court.*`` namespace is detection tuning, not geometry, so the test
    names the dimensions themselves rather than banning a substring. It once
    banned "court" outright and fired on the FR-4 thresholds, which was a
    false positive, not a violation.
    """
    dimensions = (
        "width",
        "length",
        "net_height",
        "net_y",
        "attack_line_distance",
        "zone_width",
        "zone_count",
        "half_length",
    )
    keys = load_config(SHIPPED_CONFIG).keys()
    offenders = [
        key
        for key in keys
        if any(key.endswith("." + name) or key == name for name in dimensions)
    ]
    assert not offenders, offenders

#get 


def test_get_returns_a_set_value(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: 3\n"))
    assert config.get("a.b") == 3


def test_get_raises_on_an_undeclared_key(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: 3\n"))
    with pytest.raises(UnknownConfigKeyError):
        config.get("a.missing")


def test_get_raises_on_a_null_value(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: null\n"))
    with pytest.raises(MissingConfigKeyError):
        config.get("a.b")


def test_get_takes_no_default_argument(tmp_path: Path):
    """A stage able to fall back to a literal would carry its own threshold."""
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: null\n"))
    with pytest.raises(TypeError):
        config.get("a.b", 0)  # type: ignore[call-arg]


def test_get_returns_zero_rather_than_treating_it_as_unset(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: 0\n"))
    assert config.get("a.b") == 0


def test_get_returns_false_rather_than_treating_it_as_unset(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: false\n"))
    assert config.get("a.b") is False


def test_missing_key_error_names_the_key(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: null\n"))
    with pytest.raises(MissingConfigKeyError) as caught:
        config.get("a.b")
    assert "a.b" in str(caught.value)
    assert caught.value.key == "a.b"


def test_unknown_key_error_names_the_key(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: 1\n"))
    with pytest.raises(UnknownConfigKeyError) as caught:
        config.get("nope")
    assert "nope" in str(caught.value)
    assert caught.value.key == "nope"


def test_the_two_key_errors_do_not_share_a_message(tmp_path: Path):
    """A base class formatting one subclass's message makes the others lie."""
    assert str(MissingConfigKeyError("k")) != str(UnknownConfigKeyError("k"))


def test_both_key_errors_are_config_errors():
    assert issubclass(MissingConfigKeyError, ConfigError)
    assert issubclass(UnknownConfigKeyError, ConfigError)


def test_config_error_base_takes_a_plain_message():
    assert str(ConfigError("plain")) == "plain"


#is_set, keys, container protocol 


def test_is_set_is_true_for_a_value(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: 1\n"))
    assert config.is_set("a.b")


def test_is_set_is_false_for_null(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: null\n"))
    assert not config.is_set("a.b")


def test_is_set_raises_on_an_undeclared_key(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a:\n  b: 1\n"))
    with pytest.raises(UnknownConfigKeyError):
        config.is_set("nope")


def test_keys_are_sorted(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "z: 1\na: 2\n"))
    assert config.keys() == ("a", "z")


def test_contains_is_true_for_an_unset_key(tmp_path: Path):
    """Declared-but-unset is still declared."""
    config = load_config(write_yaml(tmp_path / "c.yaml", "a: null\n"))
    assert "a" in config


def test_contains_is_false_for_an_undeclared_key(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a: 1\n"))
    assert "b" not in config


def test_iterating_yields_sorted_keys(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "z: 1\na: 2\n"))
    assert list(config) == ["a", "z"]


def test_len_counts_declared_keys(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a: 1\nb: null\n"))
    assert len(config) == 2


def test_repr_reports_counts(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a: 1\nb: null\n"))
    assert repr(config) == "Config(2 keys, 1 unset)"


#overlay 


def test_overlay_changes_a_declared_value(tmp_path: Path):
    base = write_yaml(tmp_path / "d.yaml", "a:\n  b: 1\n")
    over = write_yaml(tmp_path / "o.yaml", "a:\n  b: 2\n")
    assert load_config(base, overlay=over).get("a.b") == 2


def test_overlay_can_set_a_null_key(tmp_path: Path):
    base = write_yaml(tmp_path / "d.yaml", "a:\n  b: null\n")
    over = write_yaml(tmp_path / "o.yaml", "a:\n  b: 7\n")
    assert load_config(base, overlay=over).get("a.b") == 7


def test_overlay_leaves_untouched_keys_alone(tmp_path: Path):
    base = write_yaml(tmp_path / "d.yaml", "a: 1\nb: 2\n")
    over = write_yaml(tmp_path / "o.yaml", "a: 9\n")
    config = load_config(base, overlay=over)
    assert (config.get("a"), config.get("b")) == (9, 2)


def test_overlay_rejects_an_undeclared_key(tmp_path: Path):
    """A mistyped override must not leave the stage reading the default."""
    base = write_yaml(tmp_path / "d.yaml", "a:\n  b: 1\n")
    over = write_yaml(tmp_path / "o.yaml", "a:\n  typo: 2\n")
    with pytest.raises(UnknownConfigKeyError):
        load_config(base, overlay=over)


def test_overlay_rejection_names_the_overlay_file(tmp_path: Path):
    base = write_yaml(tmp_path / "d.yaml", "a: 1\n")
    over = write_yaml(tmp_path / "o.yaml", "typo: 2\n")
    with pytest.raises(UnknownConfigKeyError) as caught:
        load_config(base, overlay=over)
    assert "o.yaml" in str(caught.value)
    assert caught.value.source == over


def test_overlay_rejects_before_applying_any_override(tmp_path: Path):
    """All-or-nothing: a bad overlay must not half-apply."""
    base = write_yaml(tmp_path / "d.yaml", "a: 1\nb: 2\n")
    over = write_yaml(tmp_path / "o.yaml", "a: 9\ntypo: 3\n")
    with pytest.raises(UnknownConfigKeyError):
        load_config(base, overlay=over)
    assert load_config(base).get("a") == 1


def test_an_empty_overlay_changes_nothing(tmp_path: Path):
    base = write_yaml(tmp_path / "d.yaml", "a: 1\n")
    over = write_yaml(tmp_path / "o.yaml", "")
    assert load_config(base, overlay=over).get("a") == 1


def test_overlay_can_set_a_value_to_null(tmp_path: Path):
    """Unsetting is legal: it makes the key fail loudly again."""
    base = write_yaml(tmp_path / "d.yaml", "a: 1\n")
    over = write_yaml(tmp_path / "o.yaml", "a: null\n")
    with pytest.raises(MissingConfigKeyError):
        load_config(base, overlay=over).get("a")


#file errors 


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(ConfigFileError):
        load_config(tmp_path / "absent.yaml")


def test_missing_file_error_names_the_path(tmp_path: Path):
    absent = tmp_path / "absent.yaml"
    with pytest.raises(ConfigFileError) as caught:
        load_config(absent)
    assert "absent.yaml" in str(caught.value)
    assert caught.value.path == absent


def test_invalid_yaml_raises(tmp_path: Path):
    with pytest.raises(ConfigFileError):
        load_config(write_yaml(tmp_path / "c.yaml", "a: [1,\n"))


def test_a_non_mapping_file_raises(tmp_path: Path):
    with pytest.raises(ConfigFileError):
        load_config(write_yaml(tmp_path / "c.yaml", "- 1\n- 2\n"))


def test_an_empty_file_declares_no_keys(tmp_path: Path):
    assert len(load_config(write_yaml(tmp_path / "c.yaml", ""))) == 0


def test_a_missing_overlay_raises(tmp_path: Path):
    base = write_yaml(tmp_path / "d.yaml", "a: 1\n")
    with pytest.raises(ConfigFileError):
        load_config(base, overlay=tmp_path / "absent.yaml")


def test_file_error_is_a_config_error():
    assert issubclass(ConfigFileError, ConfigError)


def test_load_config_accepts_a_string_path(tmp_path: Path):
    path = write_yaml(tmp_path / "c.yaml", "a: 1\n")
    assert load_config(str(path)).get("a") == 1


#describe and CLI 


def test_describe_reports_key_count_and_unset(tmp_path: Path):
    config = load_config(write_yaml(tmp_path / "c.yaml", "a: 1\nb: null\n"))
    summary = describe(config)
    assert summary["keyCount"] == 2
    assert summary["unsetKeys"] == ["b"]


def test_describe_uses_camel_case_keys(tmp_path: Path):
    """Summaries follow the dataset file's convention."""
    config = load_config(write_yaml(tmp_path / "c.yaml", "a: 1\n"))
    assert set(describe(config)) == {"keyCount", "unsetKeys", "values"}


def test_cli_exits_zero_on_the_shipped_config(capsys):
    assert main([str(SHIPPED_CONFIG)]) == 0
    declared = len(EXPECTED_SET_VALUES) + len(EXPECTED_UNSET_KEYS)
    expected = f"{declared} keys declared, {len(EXPECTED_UNSET_KEYS)} not set"
    assert expected in capsys.readouterr().out


def test_cli_marks_unset_keys(capsys):
    main([str(SHIPPED_CONFIG)])
    assert "<not set>" in capsys.readouterr().out


def test_cli_exits_one_on_a_missing_file(tmp_path: Path, capsys):
    assert main([str(tmp_path / "absent.yaml")]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_accepts_an_overlay(tmp_path: Path, capsys):
    base = write_yaml(tmp_path / "d.yaml", "a: 1\n")
    over = write_yaml(tmp_path / "o.yaml", "a: 42\n")
    assert main([str(base), "--overlay", str(over)]) == 0
    assert "42" in capsys.readouterr().out