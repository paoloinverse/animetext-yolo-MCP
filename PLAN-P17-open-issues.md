# P17 — the six open issues from the 2026-12-04 review

Status: **plan, approved for implementation.** Written 2026-12-04, immediately after v0.2.6+50d921e
went to `origin/main`. Each item below was re-verified against the tree on the day of writing; where
the review's own wording was wrong, the correction is recorded rather than quietly fixed.

Scope: the six approved items. Deliberately **not** in scope: the sandbox's torch/torchvision split
(real-weight tests fail for that reason alone), any download above ~100 MB (the sandbox refuses the
write), and the Python 3.14 / `imgutils` fork — which stays an external plan and is only to be
*documented* as a known-blocked interpreter.

| # | item | kind | blast radius | order |
|---|---|---|---|---|
| P17.3 | two documents say things that are no longer true | text | none | **done** |
| P17.5 | `--repair-weights` renamed to say what it does | CLI surface | docs, QA rows | **done** |
| P17.1 | a job never sees the token the operator gave | defect | every mid-job hub call | **done** |
| P17.6 | an agent can switch on writing to disk | defect + feature | results policy | **done** |
| P17.2 | the weights gate watches detection only | gap | OCR on a fresh clone | **done** |
| P17.4 | GitHub has never received a tag | release hygiene | nothing in code | 5 (last) |

## Two corrections to the review itself

**`hub_env()` does not set `HF_TOKEN`.** Read it (`core/hf_token.py:226-258`): it saves and restores
`HF_HUB_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY`, `HF_HUB_ENABLE_HF_TRANSFER`. A token argument only
lifts the offline flag. So the fix in P17.1 is not "call it" — it is "make it carry the credential,
then call it". Nothing in the package writes `HF_TOKEN` into the environment today.

**There is no autosave refusal to defer.** `_PRIVILEGED_PATHS` in `mcp/tools.py` lists
`weights.hf_token`, `mcp.auth_token`, `mcp.profile` — and `service.apply_config_patch` merges
whatever else arrives. So `set_config({"results": {"autosave": true}})` is accepted *today*. Its
practical reach is small (a remote run does not file results anyway — only a window-claimed job
does), but it leaves the flag flipped for the operator's next GUI run in that process. P17.6 is
therefore a defect with a feature riding along, not a postponed nicety.

## P17.1 — the job's token must reach the job

**Problem.** The panel's HF field and `HF_token.txt` reach the weights gate and stop there. During a
job, an online OCR load with no local snapshot hands the repo id to `transformers`
(`engines/ocr.py:447-448`), which authenticates from `$HF_TOKEN` or `huggingface-cli login` only. The
OCR repo is public, so nothing breaks *today*; the day it is gated, the failure is a 401 that the
panel's own token could have prevented, and `model_store.py:433` will still be saying "no token
needed".

**Design.**
1. `hub_env` gains `HF_TOKEN` (and `HUGGING_FACE_TOKEN` for older libraries) in its saved/restored set,
   and writes them only when a token is present. Restore on exception is already correct; add the two
   names to the same list and keep the ordering guarantee (`reversed`).
2. One wrap point, because there is one: every job is `JobManager.start*` → `_start` →
   `threading.Thread(target=self._run)` (`core/jobs.py:261`). Wrap the callable inside `_run`, not in
   each `start_*`, so `run`, `run_file`, `run_bytes` and `reocr_blocks` inherit it identically. The
   MCP service has no direct `pipeline.run` call, so it inherits it too — verified, not assumed.
3. Token resolution at job start, in this order: the engine's explicit token (set by the panel's
   `apply_hf_token`), then `hf_token.find_token()` (env, remembered file, local token file, CLI login).
   Never a second prompt, never a network probe — a job must not block on the hub to decide whether it
   may use a credential it already has.
4. Concurrency note in the docstring: `os.environ` is process-global and `JobManager` is single-flight
   (D43), so the window is safe *because* jobs do not overlap; any future queueing must revisit this.

**Tests.** env restored after success and after an exception; no token → no `HF_TOKEN` appears (an
empty variable would look like a credential to `huggingface_hub`); a panel token reaches
`_load_model`'s process environment during a job and is gone after it; MCP-initiated job gets the same
treatment. **Acceptance:** with `HF_TOKEN` unset in the shell and a token in `HF_token.txt`, a job's
environment contains the token while `pipeline.run` executes and not one moment longer.

**Risk.** Low, but this touches every job; land it behind its own commit and run the full non-weight
suite plus a mock-engines job end to end.

## P17.2 — the gate should watch both weight sets

**Problem.** `weights_gate.REPO_ID` is the detection repo and `DEFAULT_VARIANTS` is one variant. The
OCR snapshot is checked by `--doctor` and reported by the panel as "Not on premises; run
scripts/fetch_models.py", but the startup gate neither verifies it nor offers to install it. Online,
`transformers` fetches it silently on first page. Offline, a fresh clone is a dead end whose only exit
is a script name the GUI prints but cannot run.

**Design.** Model the second subject explicitly rather than special-casing: a small `Subject` record
(`repo_id`, `files`, `revision`, `bundle_dir`, `label`) with two instances, detection and OCR. The
reading half of `ensure_weights` already takes a repo id and a file list; the change is to iterate
subjects and merge their verdicts into one `Report`, keeping per-file `where`/`state` as-is so the
panel, `--doctor` and the tests keep their vocabulary. OCR files are checked **at the pinned
revision** (the check `--doctor` already does: a different commit of the same repo is not this model).
Fetching stays operator-initiated — the startup check may *report* OCR missing, never spend gigabytes
of someone's connection because a window opened. The panel gains one action beside the existing
offer: *Fetch OCR weights*, which calls the gate with `fetch=True` for the OCR subject only; the CLI
gets `--verify-weights --ocr` / `--install-weights --ocr` in P17.5's naming.

**Tests.** OCR ready from bundle; ready from cache at the pinned revision; present at the *wrong*
revision reported as not-ready with the reason; missing + offline reported as a dead end naming the
panel action; missing + online + no fetch does not touch the network (assert by a fake hub that raises
if called); `--doctor`'s `ocr run` line and the gate agree for the same fixture.

**Acceptance:** a fresh clone with no network prints one line naming both weight sets and, for each,
the exact action; nothing is downloaded without an operator gesture.

**Risk.** Medium — it widens a startup path. Keep the fetch decision per-subject so detection can be
fetched while OCR is only reported.

## P17.3 — documents that had drifted (done)

* `PLAN-P13-weights.md:114` said P13.3 had "No GUI widget yet"; the destination controls shipped in
  `39b69db`. Row now says so, with the symbols.
* `PLAN.md` advertised itself as v0.2.2 work. It now opens with a **Superseded** banner naming
  `tracking.md` as the living record and `PLAN-P17-open-issues.md` as the current work, and states
  that where the two disagree, `tracking.md` wins. Content left untouched as history.

## P17.4 — tags reach GitHub

**Problem.** `git tag` lists `v0.2.0 … v0.2.6`; `ls-remote refs/tags` is empty. Nothing outside this
machine can pin a release, and a harness cannot cite one.

**Design.** A one-time publication, done carefully because a pushed tag is awkward to retract:
1. For each tag, assert it is an ancestor of `main` (`git merge-base --is-ancestor <tag> main`) and
   that it is annotated (`git cat-file -t <tag>` → `tag`). Anything not on `main` is not published and
   is reported instead of pushed.
2. `git push origin --tags`, then verify with `ls-remote refs/tags` that every expected name arrived
   with the expected peeled commit.
3. Policy for the future, written into `tracking.md`: a release is tagged **and pushed** in the same
   action as its commit, so "released" and "published" cannot drift apart again. GitHub Releases stay
   optional and manual.

**Acceptance:** `ls-remote refs/tags` lists seven tags whose peeled commits match the local ones.
**Risk:** low; the check in step 1 is the guard against publishing a tag pointing at a discarded
commit.

## P17.5 — the flag should say what it does

**Problem.** `--repair-weights` is the only door that fetches (`__main__.py:45`:
`fetch=repair and not offline`, `finish_partial=repair`). Its name describes a repair, so the operator
who has just installed the app reads `--verify-weights`, sees "not ready", and has no flag that sounds
like "install".

**Design.**
* `--install-weights` becomes the documented spelling: fetch what is missing, finish what is partial,
  clean what is a lie — exactly today's `--repair-weights` behaviour.
* `--repair-weights` stays as a **silent alias** (same destination, same behaviour, hidden from
  `--help`) so scripts and the QA matrix keep working; a deprecation note goes in README's flags
  table, not in stderr, because a warning on a working command trains people to ignore warnings.
* `--verify-weights` is unchanged: it reads, and its exit codes (0 / 12) are the CI contract.
* Epilog examples and the `EMPTY_VALUE_OPTIONS` table in `__main__.py` updated; README's flags table
  and troubleshooting rows follow; `test_p8_qa.py`'s flag list is the thing that will notice if the
  README and the parser disagree, so run it deliberately.

**Tests.** Both spellings produce identical reports on the same fixture; `--help` shows the new name
and not the old; the QA/README cross-check passes; exit codes unchanged for ready/missing cases.

**Acceptance:** a fresh reader finds `--install-weights` in `--help` without reading the source.
**Risk:** trivial — an alias, not a removal.

## P17.6 — writing to disk needs a gesture from the operator

**Problem (two halves).** (a) `set_config({"results": {"autosave": true}})` is accepted over the MCP
today; the flag then applies to the operator's next GUI run in that process. (b) An agent that wants a
file has `save_result`, which writes to a path *on this machine* chosen by the agent — the wrong shape
for "save this page's result the way my settings say".

**Design.**
* Add `("results", "autosave")` to `PRIVILEGED_PATHS` with a `_PRIVILEGED_WHERE` entry: the panel's
  Results group or the config file. Refusal message uses the existing machinery, so nested and dotted
  spellings are both caught (there is a test for that pattern already).
* Add an explicit per-call parameter `save: bool = false` to `run_pipeline` and `reocr_blocks`. When
  true, the service files that one result through `ResultStore` using the operator's `results.*`
  policy (folder, name format, overwrite rule) and returns `saved_to` in the result payload and in
  the envelope. `ANIMETEXT_RESULTS_DIR` is honoured, so a lab can point it at a share.
* Autosave for MCP runs stays **off**: a remote call writes when it says `save: true`, once, and the
  response proves it with a path. That is the consent model — the operator's defaults decide *where*
  and *how*, the agent's flag decides *whether*, and neither can flip the other's switch.
* `save_result` keeps working unchanged (path-based, for harnesses that manage their own files).

**Tests.** `save` absent → no file, no `saved_to`; `save: true` → exactly one file at the policy's
path with valid schema and `saved_to` echoed; overwrite policy respected (a foreign file is kept, not
clobbered); `set_config` refusing `results.autosave` in both profiles; a simple-profile session can
still `run_pipeline(save=true)` because the parameter is on a core tool, not an operator one.

**Acceptance:** no MCP call can cause a write that the call itself did not ask for.
**Risk:** medium — the tool schemas change, so `schemas/mcp-tools.json` must be regenerated and the
catalog test will insist on it. That is the guard, not an obstacle.

## Sequencing and release

1. **P17.5** (rename + alias) — smallest, exercises the docs/QA path I will reuse.
2. **P17.1** (token reaches the job) — own commit; full non-weight suite afterwards.
3. **P17.6** (autosave guard + `save: true`) — schema regeneration in the same commit.
4. **P17.2** (OCR subject in the gate) — largest; panel and CLI surface together.
5. **P17.4** (push tags) — last, so the tags carry all of the above; a new tag for the release that
   contains P17, chosen when the work is green (patch bump unless `save: true` reads as a feature).

Every step: `QT_QPA_PLATFORM=offscreen python -m pytest tests -q` (real-weight tests will fail here
for the torchvision reason; that is recorded, not worked around), then commit with a message that
says what was measured, then push.

## Verification quick-reference

```bash
# P17.1 — the token is in the job's environment and nowhere afterwards
python -c "from animetext_studio.core.hf_token import hub_env; import os;\
  os.environ.pop('HF_TOKEN',None);\
  (lambda: [print('inside', bool(os.environ.get('HF_TOKEN'))) for _ in [hub_env('hf_x').__enter__()]])()"

# P17.2 — both weight sets in one verdict
python -m animetext_studio --verify-weights

# P17.4 — the tags arrived
GIT_TERMINAL_PROMPT=0 git ls-remote https://github.com/paoloinverse/animetext-yolo-MCP.git refs/tags

# P17.5 — the name a new operator will find
python -m animetext_studio --help | grep -A1 -- --install-weights
```

## What this plan does not promise

It does not make real-weight tests pass in this sandbox, does not prove a >100 MB download, and does
not touch Python 3.14 beyond keeping the documented hold honest. Those are constraints of the
environment and of your external fork, not tasks hidden in this file.
