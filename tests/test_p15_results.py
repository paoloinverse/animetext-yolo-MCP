"""P15 — a result belongs to its page: recall, autosave, and files nobody loses.

Two reported defects share one root: the window held a single result, so clicking another
page threw the previous analysis away, a batch kept only its last page, and a job that
finished after the operator had moved on painted over the page now on screen. The fix is a
concept, not a patch — `core/results.py` maps page to result, and the window keeps only the
rule that what is displayed belongs to what is displayed.

The disk half is held to the same standard as everything else that writes into somebody's
folder: a result is written as the ordinary result document, recall reads one back only if
it validates and names the same page, and a file this app did not write is not overwritten
without being told.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from animetext_studio.core.config import AppConfig, ResultsConfig
from animetext_studio.core.results import ResultStore
from animetext_studio.core.types import PipelineResult


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _results_go_where_the_test_says(monkeypatch):
    """These tests assert on where a file lands, so the session-wide redirect is theirs to drop.

    `tests/conftest.py` points ANIMETEXT_RESULTS_DIR at a temp folder so no stray window can
    write into the repository; here every store names its own folder, and the assertion is
    about that folder.
    """

    monkeypatch.delenv("ANIMETEXT_RESULTS_DIR", raising=False)


def write_page(folder: Path, name: str, tone: int = 255) -> Path:
    from PIL import Image

    path = folder / name
    Image.new("RGB", (64, 48), (tone, tone, tone)).save(path)
    return path


@pytest.fixture
def pages(tmp_path):
    return {"a": write_page(tmp_path, "page-a.png"),
            "b": write_page(tmp_path, "page-b.png")}


def result_for(path: Path, **_ignored) -> PipelineResult:
    """A real result document for a real file, from the mock engines.

    Not a hand-built one: hashes, file names and schema then mean what they say, which is
    exactly what this module has to be able to read back.
    """

    from animetext_studio.core.imaging import load_image
    from animetext_studio.core.pipeline import Pipeline, engines_from_config

    cfg = AppConfig.default()
    image, info = load_image(path, source="file")
    engines = engines_from_config(cfg, mock=True)
    return Pipeline(engines.detection, engines.ocr, cfg).run(image, info=info)


# ---------------------------------------------------------------------------
# the store: names, folders, collisions
# ---------------------------------------------------------------------------

def test_the_default_keeps_a_folder_of_scans_as_it_found_it(pages):
    """One folder inside the page's folder, not a .json per page next to the scans.

    The shipped default is read from the shipped document: the suite redirects the results
    folder to a temp directory (tests/conftest.py), so the class default is not observable
    from a test - and `examples/config.default.json` is what a person's config starts from.
    """

    import json

    shipped = json.loads((Path(__file__).resolve().parent.parent
                          / "examples" / "config.default.json").read_text())
    assert shipped["results"]["save_dir"] == "subdir"
    store = ResultStore(ResultsConfig(save_dir="subdir"))
    assert store.target_for(pages["a"]) == pages["a"].parent / "animetext" / "page-a.json"


def test_beside_puts_the_document_next_to_the_page_it_describes(pages):
    store = ResultStore(ResultsConfig(save_dir="beside"))
    assert store.target_for(pages["a"]) == pages["a"].parent / "page-a.json"


def test_subdir_collects_a_folder_s_results_inside_it(pages):
    store = ResultStore(ResultsConfig(save_dir="subdir", subdir_name="out"))
    assert store.target_for(pages["a"]) == pages["a"].parent / "out" / "page-a.json"


def test_a_directory_of_your_own_beats_both_schemes(pages, tmp_path):
    somewhere = tmp_path / "elsewhere"
    store = ResultStore(ResultsConfig(save_dir=str(somewhere)))
    assert store.target_for(pages["a"]) == somewhere / "page-a.json"


def test_prefix_and_suffix_and_timestamp_are_just_text_around_the_stem(pages):
    store = ResultStore(ResultsConfig(filename_format="ocr_{stem}_final"))
    assert store.target_for(pages["a"]).name == "ocr_page-a_final.json"
    stampy = ResultStore(ResultsConfig(filename_format="{stem}-{timestamp}"))
    name = stampy.target_for(pages["a"], timestamp=True).name
    assert name.startswith("page-a-") and len(name) == len("page-a-20261202-143015.json")


def test_a_format_that_cannot_be_filled_is_refused_loudly(pages):
    from animetext_studio.core.types import StudioError

    store = ResultStore(ResultsConfig(filename_format="{nonsense}"))
    with pytest.raises(StudioError) as exc:
        store.target_for(pages["a"])
    assert "{stem}" in str(exc.value.message)


def test_a_written_result_is_an_ordinary_document_any_door_can_read(pages, tmp_path):
    store = ResultStore(ResultsConfig())
    result = result_for(pages["a"])
    write = store.write(pages["a"], result=result)
    assert write.action == "saved"
    reloaded = PipelineResult.from_dict(json.loads(Path(write.target).read_text()))
    assert reloaded.schema_version and reloaded.image.file_name == "page-a.png"
    assert store.recall(pages["a"]).saved_to == write.target


def test_our_own_earlier_result_is_replaced_and_nobody_elses_is_not(pages):
    store = ResultStore(ResultsConfig())
    store.write(pages["a"], result=result_for(pages["a"], text="first"))
    mine = store.write(pages["a"], result=result_for(pages["a"], text="second"))
    assert mine.action == "replaced"                    # a re-run of the same page

    foreign = Path(store.target_for(pages["a"]))
    foreign.write_text(json.dumps({"note": "somebody elses file"}), encoding="utf-8")
    kept = store.write(pages["a"], result=result_for(pages["a"], text="third"))
    assert kept.action == "kept both"
    assert json.loads(foreign.read_text())["note"] == "somebody elses file"
    assert kept.target != str(foreign)


def test_the_two_other_policies_do_what_they_say(pages):
    always = ResultStore(ResultsConfig(overwrite="always"))
    foreign = Path(str(always.target_for(pages["a"])))
    foreign.parent.mkdir(parents=True, exist_ok=True)
    foreign.write_text("junk", encoding="utf-8")
    assert always.write(pages["a"], result=result_for(pages["a"])).action == "replaced"

    never = ResultStore(ResultsConfig(overwrite="never"))
    foreign_b = Path(str(never.target_for(pages["b"])))
    foreign_b.parent.mkdir(parents=True, exist_ok=True)
    foreign_b.write_text("junk", encoding="utf-8")
    skipped = never.write(pages["b"], result=result_for(pages["b"]))
    assert skipped.action == "skipped"
    assert Path(skipped.target).read_text() == "junk"


def test_a_result_is_found_again_after_the_naming_changes(pages):
    store = ResultStore(ResultsConfig())
    written = store.write(pages["a"], result=result_for(pages["a"]))
    later = ResultStore(ResultsConfig(filename_format="run_{stem}"))      # operator edits
    found = later.find_on_disk(pages["a"])
    assert found is not None and str(found) == written.target
    assert later.recall(pages["a"]).origin == "disk"


def test_a_document_about_a_different_page_is_not_recalled(pages):
    store = ResultStore(ResultsConfig())
    store.write(pages["a"], result=result_for(pages["a"]))
    other = ResultStore(ResultsConfig(save_dir=str(pages["a"].parent)))
    assert other.find_on_disk(pages["b"]) is None       # page-a.json does not describe b


def test_a_broken_or_unrelated_file_is_ignored_rather_than_half_read(pages):
    (pages["a"].parent / "page-a.json").write_text("{ not json", encoding="utf-8")
    store = ResultStore(ResultsConfig())
    assert store.read(pages["a"].parent / "page-a.json") is None
    assert store.recall(pages["a"]) is None


def test_a_page_changed_since_it_was_analysed_says_so(pages):
    store = ResultStore(ResultsConfig())
    store.write(pages["a"], result=result_for(pages["a"]))
    write_page(pages["a"].parent, "page-a.png", tone=128)   # new pixels, same name
    fresh = ResultStore(ResultsConfig())
    assert fresh.recall(pages["a"]).stale is True


def test_save_all_writes_every_page_and_reports_each_one(pages):
    store = ResultStore(ResultsConfig())
    store.remember(pages["a"], result_for(pages["a"]))
    store.remember(pages["b"], result_for(pages["b"]))
    assert [e.path for e in store.pending()] == [str(pages["a"]), str(pages["b"])]
    writes = store.write_all()
    assert [w.action for w in writes] == ["saved", "saved"]
    assert store.pending() == []
    collected = pages["a"].parent / "animetext"        # the default: one folder, not litter
    assert sorted(p.name for p in collected.glob("*.json")) == ["page-a.json", "page-b.json"]


def test_a_path_spelled_two_ways_is_one_page(pages):
    store = ResultStore(ResultsConfig())
    store.remember(pages["a"], result_for(pages["a"]))
    spelled = pages["a"].parent / "." / pages["a"].name
    assert store.get(spelled) is not None
    assert store.recall(str(spelled)) is not None


# ---------------------------------------------------------------------------
# the window: both reported defects, pinned
# ---------------------------------------------------------------------------

def build_window(config=None):
    from animetext_studio.core.jobs import JobManager
    from animetext_studio.core.pipeline import Pipeline, engines_from_config
    from animetext_studio.gui.main_window import MainWindow

    cfg = config or AppConfig.default()
    engines = engines_from_config(cfg, mock=True)
    return MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, cfg)), cfg,
                      mock=True)


def test_switching_pages_no_longer_forgets_the_analysis(qtbot, pages, tmp_path):
    """The reported bug: analyse a page, click another, click back — the result came back blank."""

    cfg = AppConfig.default()
    cfg.results.save_dir = str(tmp_path / "results")
    cfg.results.autosave = True
    win = build_window(cfg)
    qtbot.addWidget(win)

    win.load_path(pages["a"])
    with qtbot.waitSignal(win.job_bridge.finished, timeout=30000):
        win.run_now()
    assert win._result is not None

    win.load_path(pages["b"])
    assert win._result is None                    # b has never been analysed: show nothing

    win.load_path(pages["a"])
    assert win._result is not None, "the analysis of page a was thrown away"
    assert win._json_pane.editor.toPlainText().startswith("{")
    assert "analysed this session" in win.status_label.text()


def test_the_result_comes_back_from_disk_in_a_window_that_never_saw_it(qtbot, pages, tmp_path):
    """Same page, next session: the file is the memory."""

    cfg = AppConfig.default()
    cfg.results.save_dir = str(tmp_path / "results")
    cfg.results.autosave = True
    first = build_window(cfg)
    qtbot.addWidget(first)
    first.load_path(pages["a"])
    with qtbot.waitSignal(first.job_bridge.finished, timeout=30000):
        first.run_now()
    assert (tmp_path / "results" / "page-a.json").is_file()

    second = build_window(cfg)
    qtbot.addWidget(second)
    second.load_path(pages["a"])
    assert second._result is not None
    assert second._results.get(pages["a"]).origin == "disk"
    assert "read from page-a.json" in second.status_label.text()


def test_a_run_that_finishes_after_you_moved_on_is_filed_not_painted(qtbot, pages, tmp_path):
    """The other half of the report: output from another page appeared over the page shown."""

    cfg = AppConfig.default()
    cfg.results.save_dir = str(tmp_path / "results")
    win = build_window(cfg)
    qtbot.addWidget(win)
    win.load_path(pages["a"])
    win._claims.append(str(pages["a"]))          # a job was started for a...
    win.load_path(pages["b"])                    # ...and the operator is now looking at b
    win._on_finished(result_for(pages["a"]))

    assert win._result is None, "page a's result was painted over page b"
    assert win._results.get(pages["a"]) is not None
    assert "not shown" in win.status_label.text()
    assert (tmp_path / "results" / "page-a.json").is_file()


def test_every_page_of_a_batch_is_still_there_and_all_of_them_save(qtbot, pages, tmp_path):
    """Only the last result used to survive a batch; now the whole batch is recallable."""

    cfg = AppConfig.default()
    cfg.results.save_dir = str(tmp_path / "results")
    cfg.results.autosave = False                 # memory only, until Save results
    win = build_window(cfg)
    qtbot.addWidget(win)
    for key in ("a", "b"):
        win.load_path(pages[key])
        with qtbot.waitSignal(win.job_bridge.finished, timeout=30000):
            win.run_now()

    assert len(win._results.pending()) == 2
    writes = win.save_all_results()
    assert [w.action for w in writes] == ["saved", "saved"]
    assert sorted(p.name for p in (tmp_path / "results").glob("*.json")) == [
        "page-a.json", "page-b.json"]
    assert win._results.pending() == []
    assert "saved 2 result" in win.status_label.text()


def test_the_results_settings_are_panel_fields_and_survive_the_round_trip(qtbot, tmp_path):
    """a–e are only real if the operator can set them and they load next run."""

    win = build_window()
    qtbot.addWidget(win)
    cfg = AppConfig.default()
    cfg.results.save_dir = "subdir"
    cfg.results.filename_format = "ocr_{stem}_final"
    cfg.results.overwrite = "never"
    cfg.results.autosave = False
    cfg.results.recall = False
    win.panel.apply_config(cfg)
    out = win.panel.collect_into(AppConfig.default())
    assert (out.results.save_dir, out.results.filename_format, out.results.overwrite,
            out.results.autosave, out.results.recall) == (
        "subdir", "ocr_{stem}_final", "never", False, False)


def test_the_harness_door_is_left_exactly_as_it_was(qtbot, pages, tmp_path):
    """P15 is the window's behaviour. An MCP load must not inherit yesterday's result.

    `load_image` then `get_result` has always answered NO_IMAGE: a harness branches on that
    code, and quietly handing it a remembered document would be a contract change wearing a
    feature's clothes. The same holds for a run it starts itself: shown, and left unsaved —
    the harness has `save_result` for that, and it is its own decision to make.
    """

    cfg = AppConfig.default()
    cfg.results.save_dir = str(tmp_path / "results")
    cfg.results.autosave = True
    win = build_window(cfg)
    qtbot.addWidget(win)

    win.load_path(pages["a"])                                  # the human door
    with qtbot.waitSignal(win.job_bridge.finished, timeout=30000):
        win.run_now()
    assert (tmp_path / "results" / "page-a.json").is_file()
    assert win._results.get(pages["a"]) is not None

    # ...and the same page, loaded by the harness: no recall, whatever is on disk
    other = build_window(cfg)
    qtbot.addWidget(other)
    other._results.settings = cfg.results
    other.load_path(pages["a"], source="mcp-path")
    assert other._result is None
    assert other._results.get(pages["a"]) is None

    # an MCP-started run is shown in the window (that is P7's contract) but not filed
    other._on_finished(result_for(pages["a"]))
    assert other._result is not None
    assert other._results.get(pages["a"]) is None
    assert sorted((tmp_path / "results").glob("*.json")).__len__() == 1


def test_the_results_folder_can_be_said_once_for_the_machine(pages, monkeypatch):
    """`$ANIMETEXT_RESULTS_DIR` outranks the config, like `$ANIMETEXT_MODELS_DIR`.

    It has to be the environment for the case that matters: a server started as a subprocess,
    or a lab where the results belong on the share no matter what a config document says.
    """

    store = ResultStore(ResultsConfig(save_dir="beside"))
    assert store.directory_for(pages["a"]) == pages["a"].parent
    monkeypatch.setenv("ANIMETEXT_RESULTS_DIR", str(tmp := pages["a"].parent / "share"))
    assert store.directory_for(pages["a"]) == tmp
    monkeypatch.delenv("ANIMETEXT_RESULTS_DIR")
    assert store.directory_for(pages["a"]) == pages["a"].parent


def test_a_settle_delivered_a_tick_late_is_still_filed_to_its_own_page(qtbot, pages, tmp_path):
    """The race a smoke run found: the finished signal is queued, the operator is faster.

    Job A settles after the window has already claimed page B. One mutable "current page"
    slot answers this wrongly — A's result lands on B, which is both a lost file and a result
    on a page it never came from — so claims are a queue, spent in the order they were made.
    """

    cfg = AppConfig.default()
    cfg.results.save_dir = str(tmp_path / "results")
    cfg.results.autosave = True
    win = build_window(cfg)
    qtbot.addWidget(win)

    win.load_path(pages["a"])
    win._claims.append(str(pages["a"]))               # job A submitted...
    win.load_path(pages["b"])                         # ...operator moves on and submits B
    win._claims.append(str(pages["b"]))
    win._on_finished(result_for(pages["a"]))          # A's settle arrives now

    assert (tmp_path / "results" / "page-a.json").is_file(), "A's work was filed under B"
    assert win._result is None                        # and it did not paint over B
    assert win._claims == [str(pages["b"])]           # B's claim is still waiting for B
    win._on_finished(result_for(pages["b"]))
    assert win._result is not None                    # B's own result belongs on screen
    assert (tmp_path / "results" / "page-b.json").is_file()
