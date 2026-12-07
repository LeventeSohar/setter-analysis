"""
Tests for ``src/court/images.py``, the frame-decoding seam.

In its own file rather than inside ``test_court.py`` because the seam was split
out of ``cli.py`` on its own, and the two sets of tests have different needs:
these want real files on disk and OpenCV, while most of ``test_court.py`` wants
neither. Merge them if that stops being true.

The point of the seam is NFR-R2 and NFR-R8 together: OpenCV lives in exactly one
more module of ``src/court``, and importing ``src.court.cli`` still works on a
machine with no OpenCV at all. The last test here is the only honest way to
check the second claim, so it runs in a fresh interpreter with cv2 blocked.

OpenCV is requested through a fixture, never with a module-level
``importorskip`` — that skips the whole file and would take the tests that need
no OpenCV with it, which is how ``test_clip.py`` silently stopped testing
anything on 2026-11-25.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.court.images import FrameError, load_frames
from src.dataset.schema import Size

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(name="cv2")
def cv2_fixture():
    """Request OpenCV for one test, so the rest of the file still runs without it."""
    return pytest.importorskip("cv2", reason="OpenCV is not installed")


@pytest.fixture(name="numpy")
def numpy_fixture():
    return pytest.importorskip("numpy", reason="numpy is not installed")


@pytest.fixture(name="frame_factory")
def frame_factory_fixture(cv2, numpy, tmp_path):
    """Return a function writing a blank frame of a given size and returning it."""

    def write(name: str, width: int = 1280, height: int = 720) -> Path:
        path = tmp_path / name
        cv2.imwrite(str(path), numpy.zeros((height, width, 3), numpy.uint8))
        return path

    return write


#Reading frames


def test_it_returns_the_images_and_their_size(frame_factory) -> None:
    images, size = load_frames([frame_factory("a.png"), frame_factory("b.png")])
    assert len(images) == 2
    assert size == Size(width=1280, height=720)


def test_the_size_comes_from_the_pixels(frame_factory) -> None:
    """Not from a filename or an argument, which is why the seam returns it."""
    _, size = load_frames([frame_factory("a.png", width=640, height=360)])
    assert size == Size(width=640, height=360)


def test_it_accepts_paths_as_strings(frame_factory) -> None:
    images, _ = load_frames([str(frame_factory("a.png"))])
    assert len(images) == 1


def test_the_images_come_back_in_the_order_given(frame_factory, cv2, numpy) -> None:
    """A later stage pairs frames with timestamps by index, so order is load-bearing."""
    first = frame_factory("first.png")
    second = frame_factory("second.png")
    cv2.imwrite(str(second), numpy.full((720, 1280, 3), 255, numpy.uint8))

    images, _ = load_frames([first, second])
    assert images[0].mean() < images[1].mean()


#Every way the frames can be unusable


def test_a_missing_path_names_itself(tmp_path) -> None:
    absent = tmp_path / "nope.png"
    with pytest.raises(FrameError) as error:
        load_frames([absent])
    assert "nope.png" in str(error.value)
    assert "does not exist" in str(error.value)


def test_a_file_that_is_not_an_image_names_itself(tmp_path) -> None:
    """``cv2.imread`` returns None rather than raising, so this must be checked."""
    text = tmp_path / "notanimage.txt"
    text.write_text("hello")
    with pytest.raises(FrameError) as error:
        load_frames([text])
    assert "notanimage.txt" in str(error.value)
    assert "could not be read as an image" in str(error.value)


def test_frames_of_different_sizes_are_refused(frame_factory) -> None:
    """A static camera cannot produce two sizes, so these are not one clip."""
    with pytest.raises(FrameError) as error:
        load_frames([frame_factory("a.png"), frame_factory("b.png", 640, 360)])
    assert "not all the same size" in str(error.value)
    assert "static camera" in str(error.value)


def test_no_frames_at_all_is_refused() -> None:
    with pytest.raises(FrameError) as error:
        load_frames([])
    assert "no frames were given" in str(error.value)


def test_the_first_bad_frame_stops_the_read(frame_factory, tmp_path) -> None:
    """It reports the one it met, not a summary of everything wrong."""
    absent = tmp_path / "nope.png"
    with pytest.raises(FrameError) as error:
        load_frames([frame_factory("a.png"), absent, tmp_path / "also-absent.png"])
    assert "nope.png" in str(error.value)
    assert "also-absent" not in str(error.value)


#The seam's whole purpose (NFR-R2, NFR-R8)


def import_with_opencv_blocked(module: str) -> subprocess.CompletedProcess[str]:
    """Import ``module`` in a fresh interpreter where cv2 cannot be imported."""
    probe = (
        "import sys\n"
        "class Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] == 'cv2':\n"
        "            raise ImportError('cv2 is blocked for this check')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        f"import {module}\n"
        "print('ok')\n"
    )
    return subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def test_the_cli_imports_without_opencv() -> None:
    """The reason the seam is imported inside ``main`` and not at the top.

    ``src.court.images`` imports cv2 at module level, as a seam should. If
    ``cli.py`` imported it at the top, every test that calls ``main`` with an
    argv list would need OpenCV installed, and NFR-R1's whole point is that
    those tests do not need a subprocess or a machine with the library.
    """
    result = import_with_opencv_blocked("src.court.cli")
    assert result.returncode == 0, result.stderr.strip()[-600:]


def test_the_seam_itself_does_need_opencv() -> None:
    """Stated so the arrangement is not mistaken for cv2 being optional here.

    If this ever passes, cv2 has stopped being imported at module level in the
    seam, and the laziness in ``cli.py`` has become pointless indirection.
    """
    result = import_with_opencv_blocked("src.court.images")
    assert result.returncode != 0
