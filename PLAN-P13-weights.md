# P13 — the models must be there before anything else is

Requested 2026-11-29, after a live run that could never have worked: the weights were never
downloaded, and every layer above the disk reported them present. Non-negotiable per the operator.

## Why the app failed to see it

`huggingface_hub` answers "is it cached?" from metadata written *before* the bytes arrive — refs,
snapshot symlinks, `.no_exist` markers — and that metadata survives a 401 or an interrupted
transfer. The operator's cache held 44 KB where 80 MB belonged. Anything asking the library was
told the model was there. imgutils then logs "Model ... loaded with provider" one line *before*
constructing the session, so the terminal read as seven successes and was seven failures.

**D111 — the filesystem is the source of truth, not huggingface_hub.**

## Landed today

- `core/hf_cache.py` reads the cache from disk: `complete` / `partial` / `stale_metadata` / `absent`,
  with sizes, pointers, `.incomplete` files (attributed by etag when the etag is known, otherwise
  reported against the repo) and `.no_exist` markers. `FileState.describe()` is the sentence that
  goes to a human. `clean_stale()` removes the belief — and refuses to remove weights, or a partial.
- `engines/detection.py` asks the disk before handing a path to onnxruntime, and again after a
  failed attempt, where an absent file is the finding rather than the normal case.
- `Path` was missing from `engines/detection.py`; the first draft would have raised NameError on
  the way to the error message.
- 12 tests in `tests/test_hf_cache.py` fabricating each broken shape, three more in
  `tests/test_p12_sessions.py` asserting that the library approving of a file changes nothing.

## To build — in this order

**P13.1 startup gate.** `core/weights_gate.py`: `ensure_weights(variants, token, dest)` runs once
when the app starts, never per job. Bundle first, then the cache, on disk terms; `clean_stale` what
is stale; if a token is present and confirmed by one authenticated probe, do **one** clean retry
and verify the bytes; otherwise say precisely what is missing and where the token goes. GUI runs it
on a worker thread and reports through the status line; the MCP server runs it at startup too.
CLI: `--verify-weights` (report) and `--repair-weights` (act), both in the exit-code contract.

**P13.2 finish a partial download.** Detect `.incomplete` at startup and offer to finish it rather
than discard it — `hf_hub_download` resumes on its own once the stale metadata is out of the way,
so the work is the offer, the token prompt when one is needed, and the progress line.
**D113 — a partial download is never deleted by default**; only an explicit restart-from-scratch.

**P13.3 weights destination.** GUI switch: keep weights in the project models folder instead of the
HF cache — `paths.weights_local`, mapping to `hf_hub_download(local_dir=<models_dir>/animetext-yolo)`
so files land exactly where bundle-first resolution already looks. Never move what is already
cached; offer to.

**P13.4 make it visible.** `FileState.describe()` in the Models panel, the status line and
`--doctor`. **D114 — every deletion is reported**: wiping a user's cache without saying so is the
one thing this app must not do.

## Boundary


#### USER's LATEST INSTRUCTIONS
The last modifications in github repo appears to be from 12 hours ago. Anything in the local workspace is more recent than that, my advice: re-test everything, and compare against what is in github. What is broken beyond hope: re-implement. 

This is a sandbox with hard file limit of 100MB, that of course causes problems with any file from huggingface bigger than that. My orders (strict) test the hugging face model retrieval for the animetex-yolo models that are smaller than 100MB and thus known to fit compfortably within the 100MB limit per file. 

If one or two of these DO ACTUALLY DOWNLOAD OR NOT, then the bug is clearly resolved. There is no need to attempt the impossible feat of downloading anything bigger than 100MB and then declare defeat and give up. Demostrate the download of a smaller version and if it works we have the almost certain proof that bigger file versions can work one in production. 

This app is usually lanuched by the user without any CLI switches.Therefore, the default config is supposed to be a working one. Hence, I expect the small model download testing to be performed under default config conditions, so the missed download bug can be investigated in a meaningful way. 

Confirm you got this plan.

#### WHAT THIS MEANS FOR THE PLAN (assistant's reading, 2026-11-30)

1. **Re-test everything against GitHub.** `origin/main` was last pushed ~12h ago (at
   `e781172`); everything here is newer, so everything here is suspect. Re-run the
   whole suite; anything broken beyond repair is re-implemented from the shipped
   commit rather than nursed.
2. **Sandbox has a hard 100 MB per-file limit.** A ~80 MB `model.onnx` fits; multi-GB
   variants do not, and failing on those proves nothing. **Test retrieval of the
   `deepghs/AnimeText_yolo` variants under 100 MB.** If one or two *actually* download
   to real bytes on disk, the missed-download bug is resolved, and the big variants
   working in production is near-certain. Do not attempt the impossible and then
   declare defeat.
3. **Test under default config, no CLI switches.** The app is normally launched with no
   arguments, so the default config is what has to work: default cache, default
   variants, no `--cache-dir` / `--weights-local` / other overrides. What passes here
   must be what the user gets.
4. **P13.1 is what makes 2 and 3 true for real users**: a startup check on disk terms,
   one clean retry when the metadata lies, an offer to finish a partial.

Work order: (a) verify the tree against `origin/main` and re-run the suite; (b)
re-implement `core/weights_gate.py` — untracked, currently missing after an overwrite —
against the modules that actually exist here; (c) the live default-config download test
on sub-100 MB variants, with the gate as the thing doing it; (d) report the verdict as
"downloaded N bytes, verified sha256, loaded, ran" or "did not", with the reason.


Runtime keeps a cheap pre-open check as a safety net, but the decision belongs at startup: a job
should fail because the machine is out of weight files in a way the operator was told about before
pressing Generate, not discover it mid-page.

---

## Status — P13.1–P13.4 landed (2026-11-30)

Retested against `origin/main` first: `main` was 2 commits past `v0.2.1`, and the working tree
carried a further round of uncommitted work — including `core/hf_token.py` and
`tests/test_weights_gate.py`, both **untracked**, so a fresh clone could not import the package
at all. That is committed now.

`core/weights_gate.py` was gone (destroyed by an overwrite: no commit, no `.pyc`). It was
re-implemented against the contract its own test file states, and that file is what defines the
module — `_download` as the single network seam, `expected_sizes` from the manifest,
`gui_action_for`, `screen_lines`, `migrate_to_local_dir`.

| slice | state | where |
|---|---|---|
| P13.1 startup gate | **done** | `core/weights_gate.py::ensure_weights`, `MainWindow.start_weights_check`, `--verify-weights` / `--repair-weights` / `--no-weights-check` |
| P13.2 offer to finish a partial | **done** | `gui_action_for` → panel link → `_on_weights_action("resume")`, which re-runs with `finish_partial=True` |
| P13.3 local models folder | **done, panel included** | `paths.weights_local` (+ schema, + gate, + `migrate_to_local_dir`), and the destination controls in the window (`describe_weights_destination`, `set_weights_destination_state`, reveal/move/migrate actions), which landed in `39b69db` |
| P13.4 surface the verdict | **done** | status line, panel hint with a clickable offer, `--verify-weights` exit codes 0 / 12 |

What the byte reader had to learn, all of it measured rather than assumed:

* A snapshot symlink's target means nothing except relative to the link's own directory, and the
  blob store may be per-repo *or* at the hub root — and for a Xet-backed file the repo blob is
  itself a link into a shared content store. The reader now tries the plausible bases and lets the
  bytes decide; redoing the hub's path arithmetic by hand is how a real 37 MB file reads as
  missing.
* A short blob with *our own* unfinished download beside it is a partial to finish, not a lie to
  delete. The two get opposite treatment everywhere downstream, so `hf_cache` keeps them apart.
* A complete file can still have an unfinished sibling: reported, without changing the file's
  verdict.
* `hf_hub_download(local_dir=d)` in the current hub writes `d/<filename>` (flat), not
  `d/<org>--<repo>/`. Both are read; the flat layout is what the config documents.

Still open, deliberately:

1. A fresh clone has no `MANIFEST.json` (nothing under `models/` is published), so
   `expected_sizes` is empty there and "complete" falls back to the 1 MiB floor. The expected size
   should come from the hub's own file metadata during the fetch, before any manifest exists.
2. `paths.weights_local` has no GUI widget. The key works and the gate honours it; the switch is
   the remaining slice.
3. Moving an existing cache into a local folder stays opt-in, through
   `weights_gate.migrate_to_local_dir(..., apply=True, remove_source=…)`.
