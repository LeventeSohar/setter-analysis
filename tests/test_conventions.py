"""
Mechanical checks on the repo's own conventions.

Several of the NFRs are properties of the tree, not of any stage's behaviour:
which module may import OpenCV, whether every component has a README, whether an
`__all__` entry resolves. Those can be asserted on every run, which is stronger
than remembering them, and stronger than an agent checking them — it is
deterministic and needs nobody present. CONTEXT.md section 12 calls for this file.

It also exists because the repo has been wrong about itself twice. On 2026-11-24
an audit found this file's predecessor claiming four things that were never
written. On 2026-12-06, writing these checks found three more: `src/config`'s
`__init__.py` empty while documented as exporting the loader's names, four
READMEs absent while listed as present, and twenty-three public definitions with
no docstring while only READMEs were recorded as outstanding.

HOW THE ALLOW-LISTS WORK

Every check below carries a KNOWN_ set naming what currently fails it. Each test
asserts two things:

  - no offender outside the allow-list, so the gap cannot widen
  - every allow-list entry is still an offender, so fixing one FAILS the test
    until the entry is removed

That second half is the point. An allow-list that is not checked for staleness
becomes a list of things that were once wrong, and then a list nobody reads. Here
the list can only shrink, and shrinking it is a visible commit.

An allow-list entry is a recorded debt, not a dispensation. Everything in them is
outstanding NFR-R7 work.

Needs no video, no OpenCV, no config file and no stage (NFR-R8).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
TESTS = REPO_ROOT / "tests"

# Components that are pipeline stages. A stage may not import another stage
# (NFR-R6); the shared ones below are vocabulary every stage is allowed to use.
SHARED_COMPONENTS = frozenset({"config", "courtmodel", "dataset"})

# Which module may import which heavy dependency (NFR-R2). A component confines
# its third-party library to one module behind a Protocol, so the rest of the
# component imports with no heavy dependency present.
HEAVY_DEPENDENCIES = {
    "cv2": frozenset(
        {
            "src/clip/source.py",
            "src/court/hough.py",
            "src/court/images.py",
            "src/detect/images.py",
            "src/track/appearance.py",
        }
    ),
    "yaml": frozenset({"src/config/loader.py"}),
    "numpy": frozenset(
        {
            "src/clip/source.py",
            "src/court/hough.py",
            "src/detect/images.py",
            "src/track/appearance.py",
        }
    ),
}

# --- Recorded debts ---------------------------------------------------------

# Components whose __init__.py is empty. Emptied 2026-12-07: src/config's was
# written, so `from src.config import Config` works and the pinned-break test
# that recorded the failure has been deleted. CONTEXT.md section 2 is now true
# about that module.
KNOWN_EMPTY_INIT: frozenset[str] = frozenset()

# Components with no __all__. Emptied 2026-12-07 with the above.
KNOWN_NO_ALL: frozenset[str] = frozenset()

# Components with no README, or a zero-byte one (NFR-R7). Every one of these is
# outstanding work. src/court is deliberately absent from this list: when FR-4 is
# pushed, this check should demand its README rather than excuse it.
KNOWN_MISSING_README = frozenset({"clip", "config", "courtmodel", "dataset", "rotation"})

# Components that reach the config loader from somewhere other than a cli.py.
# src/rotation keeps its parser inline in __main__.py, which is why its CLI
# cannot be tested without a subprocess. CONTEXT.md section 12 records it.
KNOWN_LOADER_OUTSIDE_CLI = frozenset({"src/rotation/__main__.py"})

# Components with no importable `main` outside __main__.py, so their CLI can only
# be tested through a subprocess (NFR-R1).
KNOWN_NO_IMPORTABLE_MAIN = frozenset({"rotation"})

# Modules that reach a heavy dependency outside their component's seam. Lazy or
# not, this is NFR-R2 debt: knowledge of the library has spread beyond one
# module. Each entry needs a reason, and the alternative is a second seam.
KNOWN_HEAVY_IMPORT_OUTSIDE_SEAM: dict[str, frozenset[str]] = {}

# A ratchet, not an allow-list: the number of public definitions with no
# docstring, per file (NFR-R7). These may only go down. Raising one is the
# wrong fix, and the test says so.
UNDOCUMENTED_CEILING = {
    "src/courtmodel/model.py": 15,
    # src/dataset/schema.py was at 8 and is now at 0, cleared while the file was
    # rewritten for schema 0.2.0 on 2026-12-07. The entry is gone rather than
    # set to zero: a file with no debt does not belong in a debt table.
}


def components() -> list[pathlib.Path]:
    """Return every component directory under src/."""
    return sorted(
        path
        for path in SRC.iterdir()
        if path.is_dir() and not path.name.startswith("__")
    )


def component_names() -> list[str]:
    return [path.name for path in components()]


def python_files(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(root.rglob("*.py"))


def relative(path: pathlib.Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def imported_modules(path: pathlib.Path) -> set[str]:
    """Return every top-level module name a file imports, lazily or not."""
    tree = ast.parse(path.read_text())
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def imported_paths(path: pathlib.Path) -> set[str]:
    """Return every dotted module path a file imports absolutely."""
    tree = ast.parse(path.read_text())
    paths: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            paths |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            paths.add(node.module)
    return paths


def undocumented_public_defs(path: pathlib.Path) -> list[str]:
    """Return every public class or function in a file that has no docstring."""
    tree = ast.parse(path.read_text())
    missing = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_") and not ast.get_docstring(node):
                missing.append(f"{node.name} (line {node.lineno})")
    return sorted(missing)


def assert_allow_list_is_current(offenders: set[str], allowed: frozenset[str], rule: str) -> None:
    """Assert the offenders are exactly the allow-list, and say which way it moved."""
    new = sorted(offenders - allowed)
    assert not new, f"{rule}: newly broken by {new}"

    fixed = sorted(allowed - offenders)
    assert not fixed, (
        f"{rule}: {fixed} no longer breaks this rule — remove it from the "
        f"allow-list in tests/test_conventions.py so the list keeps meaning "
        f"something"
    )


#No empty files, which is how two files once landed


def test_no_python_file_is_empty() -> None:
    """On 2026-11-25 two pasted files landed with no content and tests still ran.

    `src/config/__init__.py` is exempt only because it is recorded in
    KNOWN_EMPTY_INIT; every other empty .py file is a paste that did not arrive.
    """
    # A package root carries no exports of its own, so an empty marker is
    # correct there. A component's __init__.py is its public surface.
    exempt = {"src/__init__.py", "tests/__init__.py", "tests/fixtures/__init__.py"}
    exempt |= {f"src/{name}/__init__.py" for name in KNOWN_EMPTY_INIT}
    empty = {
        relative(path)
        for path in python_files(SRC) + python_files(TESTS)
        if path.stat().st_size == 0
    }
    assert empty <= exempt, f"empty Python files: {sorted(empty - exempt)}"


#Component shape (NFR-R1, NFR-R7)


@pytest.mark.parametrize("name", component_names())
def test_every_component_has_an_init(name: str) -> None:
    assert (SRC / name / "__init__.py").is_file()


def test_component_inits_are_not_empty() -> None:
    """A missing one is not this test's business — see the test above it.

    Guarded with ``is_file`` so a component mid-construction fails that test
    with a message rather than this one with a FileNotFoundError traceback. A
    check that crashes tells you less than a check that reports, which is the
    whole reason these are assertions and not a script.
    """
    offenders = {
        path.name
        for path in components()
        if (path / "__init__.py").is_file()
        and (path / "__init__.py").stat().st_size == 0
    }
    assert_allow_list_is_current(offenders, KNOWN_EMPTY_INIT, "empty __init__.py")


def test_components_declare_an_all() -> None:
    """`__init__.py` states a component's public surface explicitly."""
    offenders = set()
    for path in components():
        init = path / "__init__.py"
        if not init.is_file():
            continue
        tree = ast.parse(init.read_text())
        declared = any(
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "__all__" for t in node.targets)
            for node in ast.walk(tree)
        )
        if not declared:
            offenders.add(path.name)
    assert_allow_list_is_current(offenders, KNOWN_NO_ALL, "no __all__")


@pytest.mark.parametrize("name", component_names())
def test_every_all_entry_resolves(name: str) -> None:
    """`courtmodel` once exported `Back_Row_SLOTS`, which did not exist."""
    init = SRC / name / "__init__.py"
    if not init.is_file():
        pytest.skip(f"src/{name} has no __init__.py; see test_every_component_has_an_init")
    tree = ast.parse(init.read_text())

    bound: set[str] = set()
    declared: list[str] | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            bound |= {alias.asname or alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            bound |= {alias.asname or alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if getattr(target, "id", None) == "__all__":
                    declared = [
                        element.value
                        for element in node.value.elts
                        if isinstance(element, ast.Constant)
                    ]
                elif isinstance(target, ast.Name):
                    bound.add(target.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)

    if declared is None:
        pytest.skip(f"src/{name} declares no __all__; see test_components_declare_an_all")

    unresolved = [entry for entry in declared if entry not in bound]
    assert not unresolved, f"src/{name}/__init__.py exports unbound names: {unresolved}"


def test_every_component_has_a_readme() -> None:
    """NFR-R7. Every entry below is outstanding work, not an exemption."""
    offenders = {
        path.name
        for path in components()
        if not (path / "README.md").is_file() or (path / "README.md").stat().st_size == 0
    }
    assert_allow_list_is_current(offenders, KNOWN_MISSING_README, "missing README")


def test_every_component_has_an_importable_main() -> None:
    """NFR-R1: `main` lives outside `__main__.py` so tests can call it with argv."""
    offenders = set()
    for path in components():
        modules = [p for p in path.glob("*.py") if p.name != "__main__.py"]
        if not any("def main(" in module.read_text() for module in modules):
            offenders.add(path.name)
    assert_allow_list_is_current(
        offenders, KNOWN_NO_IMPORTABLE_MAIN, "no importable main"
    )


#Dependency rules (NFR-R2, NFR-R6)


def imports_at_module_level(path: pathlib.Path) -> set[str]:
    """Return the top-level modules a file imports when it is itself imported.

    Distinguished from `imported_modules`, which walks the whole tree and so
    cannot tell a module-level import from a lazy one inside a function. The
    difference is the entire seam pattern: a lazy import is the sanctioned way to
    reach a heavy dependency, and a module-level one breaks NFR-R8 for every
    module that imports this file.
    """
    tree = ast.parse(path.read_text())

    inside_a_scope: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inside_a_scope.update(
                range(node.lineno, (node.end_lineno or node.lineno) + 1)
            )

    modules: set[str] = set()
    for node in ast.walk(tree):
        # The isinstance check comes first: ast.walk yields the Module node too,
        # and that has no lineno.
        if isinstance(node, ast.Import):
            if node.lineno not in inside_a_scope:
                modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.lineno not in inside_a_scope:
                modules.add(node.module.split(".")[0])
    return modules


@pytest.mark.parametrize("library", sorted(HEAVY_DEPENDENCIES))
def test_heavy_dependencies_are_never_imported_at_module_level(library: str) -> None:
    """NFR-R8: importing a component must not require its heavy dependency.

    No allow-list. A module-level import here means every test that imports the
    module needs the library installed, which is how `test_clip.py` came to
    contribute nothing without OpenCV. A seam module may import its library at
    module level — that is the point of the seam — so the named seams are exempt.
    """
    seams = HEAVY_DEPENDENCIES[library]
    offenders = sorted(
        relative(path)
        for path in python_files(SRC)
        if relative(path) not in seams and library in imports_at_module_level(path)
    )
    assert not offenders, (
        f"{library} is imported at module level by {offenders}, so importing "
        f"those modules now requires {library} to be installed. Import it inside "
        f"a function, or move the work behind the component's seam"
    )


@pytest.mark.parametrize("library", sorted(HEAVY_DEPENDENCIES))
def test_heavy_dependencies_stay_behind_their_seam(library: str) -> None:
    """NFR-R2: a component confines its third-party library to one module.

    Lazily or not. A lazy import keeps the tests runnable, which is NFR-R8's
    concern, but it still spreads knowledge of the library across the component,
    which is NFR-R2's. Both rules are in play and they fail separately.
    """
    allowed = HEAVY_DEPENDENCIES[library] | KNOWN_HEAVY_IMPORT_OUTSIDE_SEAM.get(
        library, frozenset()
    )
    importers = {
        relative(path) for path in python_files(SRC) if library in imported_modules(path)
    }
    assert importers <= allowed, (
        f"{library} is reached outside its seam by {sorted(importers - allowed)}; "
        f"seams: {sorted(HEAVY_DEPENDENCIES[library])}. Either move the work "
        f"behind the seam, or record the module in "
        f"KNOWN_HEAVY_IMPORT_OUTSIDE_SEAM with the reason"
    )


def test_no_stage_imports_another_stage() -> None:
    """NFR-R6. Stages communicate through the dataset file, never by import."""
    stages = [name for name in component_names() if name not in SHARED_COMPONENTS]
    violations = []
    for name in stages:
        for path in python_files(SRC / name):
            for imported in imported_paths(path):
                parts = imported.split(".")
                if len(parts) >= 2 and parts[0] == "src" and parts[1] in stages:
                    if parts[1] != name:
                        violations.append(f"{relative(path)} imports {imported}")
    assert not violations, "; ".join(violations)


def test_the_loader_is_reached_only_from_a_cli() -> None:
    """The CLI module is a component's composition root, and the only one."""
    offenders = set()
    for path in python_files(SRC):
        if path.parent.name == "config":
            continue
        if any(p == "src.config" or p.startswith("src.config.") for p in imported_paths(path)):
            if path.name != "cli.py":
                offenders.add(relative(path))
    assert_allow_list_is_current(
        offenders, KNOWN_LOADER_OUTSIDE_CLI, "loader imported outside cli.py"
    )


def import_with_opencv_blocked(module: str) -> subprocess.CompletedProcess[str]:
    """Import ``module`` in a fresh interpreter where cv2 cannot be imported.

    Static analysis cannot answer this. A component's `cli.py` importing a seam
    module at module level pulls the seam's library transitively, so every file
    looks clean while importing the package still needs OpenCV. The only
    trustworthy check is to block it and try, which is what section 11 did by
    hand on 2026-11-25 when it uninstalled OpenCV to find the truth.
    """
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


@pytest.mark.parametrize("name", component_names())
def test_importing_a_component_does_not_require_opencv(name: str) -> None:
    """NFR-R8, executed rather than inferred.

    CONTEXT.md: "importing the package must stay free of cv2 and of the config
    loader". A component's `__init__.py` exports the stage and its vocabulary,
    never its heavy implementation, so this must hold for every component
    whether or not OpenCV is installed on the machine running the suite.
    """
    result = import_with_opencv_blocked(f"src.{name}")
    assert result.returncode == 0, (
        f"`import src.{name}` fails when cv2 cannot be imported, so the whole "
        f"component is unusable without OpenCV:\n{result.stderr.strip()[-600:]}"
    )


#Documentation (NFR-R7)


def test_public_definitions_are_documented() -> None:
    """A ratchet: these counts may fall and may never rise."""
    counts = {
        relative(path): len(undocumented_public_defs(path))
        for path in python_files(SRC)
        if undocumented_public_defs(path)
    }

    unexpected = {f: n for f, n in counts.items() if f not in UNDOCUMENTED_CEILING}
    assert not unexpected, (
        f"undocumented public definitions in files that had none: {unexpected}. "
        f"Write the docstrings; do not add the file to UNDOCUMENTED_CEILING"
    )

    for path, ceiling in UNDOCUMENTED_CEILING.items():
        actual = counts.get(path, 0)
        assert actual <= ceiling, (
            f"{path} has {actual} undocumented public definitions, up from "
            f"{ceiling}. Write the docstrings; do not raise the ceiling"
        )

    improved = {
        path: (counts.get(path, 0), ceiling)
        for path, ceiling in UNDOCUMENTED_CEILING.items()
        if counts.get(path, 0) < ceiling
    }
    assert not improved, (
        f"docstrings were written, so lower the ceiling to match: "
        f"{ {p: a for p, (a, _) in improved.items()} }"
    )


#Test-suite conventions


def module_level_optional_imports(path: pathlib.Path) -> list[int]:
    """Return the lines where a file requests an optional dependency at import time.

    Parsed rather than grepped. The first version of this check scanned for the
    text and matched the word in its own docstring, which is the same class of
    mistake as a test that passes for the wrong reason — it reported a violation
    that was prose.
    """
    tree = ast.parse(path.read_text())

    inside_a_scope: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inside_a_scope.update(
                range(node.lineno, (node.end_lineno or node.lineno) + 1)
            )

    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        called = (
            function.attr
            if isinstance(function, ast.Attribute)
            else getattr(function, "id", "")
        )
        if called == "importorskip" and node.lineno not in inside_a_scope:
            lines.append(node.lineno)
    return sorted(lines)


def test_optional_dependencies_are_requested_inside_a_fixture() -> None:
    """At module level it skips, or fails to collect, the WHOLE file.

    `test_clip.py` was documented as running its unit tests without OpenCV while
    silently contributing nothing, because one call at the top took the other
    forty-nine tests with it. CONTEXT.md section 11.
    """
    offenders = [
        f"{relative(path)}:{line}"
        for path in python_files(TESTS)
        for line in module_level_optional_imports(path)
    ]
    assert not offenders, (
        f"an optional dependency is requested at module level at {offenders}; "
        f"request it through a fixture instead"
    )


def test_the_whole_suite_collects_without_opencv() -> None:
    """NFR-R8 at the level that keeps breaking: collection, not execution.

    A test module that imports a seam at module level fails to COLLECT without
    OpenCV and takes every test in that file with it, including the ones that
    needed no OpenCV at all. It has now happened twice:

    - 2026-11-25, `test_clip.py`, via a module-level `importorskip`
    - 2026-12-07, `test_court_images.py`, via a plain
      `from src.court.images import ...` — and `src.court.images` is a seam, so
      that one line pulled in cv2

    The second slipped past every static check in this file, because a plain
    import of a project module is exactly what every other test file does. The
    only thing that sees it is running collection with the library blocked,
    which is what the 2026-11-25 entry in CONTEXT.md section 11 did by hand.
    """
    probe = (
        "import sys\n"
        "class Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] == 'cv2':\n"
        "            raise ImportError('cv2 is blocked for this check')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import pytest\n"
        "raise SystemExit(pytest.main("
        "['--collect-only', '-q', '-p', 'no:cacheprovider', 'tests']))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "the suite does not collect without OpenCV, so at least one test file "
        "reaches a heavy dependency at import time and every test in it is "
        f"lost:\n{result.stdout.strip()[-800:]}"
    )


def test_every_source_component_has_tests() -> None:
    """A component with no test file is a component nothing holds to its README."""
    expected = {name for name in component_names()}
    tested = {path.stem.removeprefix("test_") for path in TESTS.glob("test_*.py")}
    missing = sorted(name for name in expected if name not in tested)
    assert not missing, f"components with no tests/test_<name>.py: {missing}"
