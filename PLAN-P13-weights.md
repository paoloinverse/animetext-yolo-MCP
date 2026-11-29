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

Runtime keeps a cheap pre-open check as a safety net, but the decision belongs at startup: a job
should fail because the machine is out of weight files in a way the operator was told about before
pressing Generate, not discover it mid-page.
