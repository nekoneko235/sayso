# sayso verification map

This directory is the maintained source for verifying the user-facing behavior of `sayso`. Read this index before driving the CLI, then use the matching feature file as the recipe.

## Baseline preconditions

- Sync the virtual environment at repository root with `env -u PYTHONPATH uv sync --frozen`.
- Allocate an isolated run root `/tmp/sayso-verify-$RUN_ID/{work,state,home,artifacts}`.
- Set `SAYSO_STATE_DIR=/tmp/sayso-verify-$RUN_ID/state`, `HOME=/tmp/sayso-verify-$RUN_ID/home`, and `--cwd /tmp/sayso-verify-$RUN_ID/work` so concurrent runs do not share state and repo `.env` or `~/.config/sayso/.env` files are not loaded unless intended.
- Unset `PYTHONPATH`, `NO_COLOR`, `FORCE_COLOR`, `CLICOLOR`, and `CLICOLOR_FORCE` when driving through `drive_pty.py` so Rich emits full Minimal Stream ANSI output.
- Run the doctor check in `../SKILL.md` and confirm `sayso 0.1.0` and `STATE_DIR` / `LOCKS_DIR` / `CHECKPOINT_DB` pointing inside `/tmp/sayso-verify-.../state`.

## Driving conventions

- Start every recipe from the baseline state unless its preconditions say otherwise.
- Drive interactive and colored flows through `.cursor/skills/verify-sayso/scripts/drive_pty.py`.
- Wait on exact prompt strings (`Ctrl+S: 完了`, `! 要確認`) instead of fixed sleeps. The two-pane navigator handles interactive quarantine and finishes on `Ctrl+S`, with no second confirmation. `E` edits the full transcript before that (`Enter` applies, `Esc` cancels) and is listed under `?`, not in the five-item legend. `--no-input` still prints `! 要確認`. A TTY run without `AMIVOICE_API_KEY` asks for the key before transcription.
- When running offline without `AMIVOICE_API_KEY`, pass `--stt-fixture <json>` only at the AmiVoice STT boundary; never mock LangGraph quarantine, `SqliteSaver`, `LocalDictionaryStore`, or lock-file I/O.
- Keep proof artifacts under `/tmp/sayso-verify-$RUN_ID/artifacts/` and never delete them during cleanup.

## Proof and skip reporting

- Capture command, exit code, plain transcript, and ANSI transcript for each run.
- Verify persisted side effects (`$STATE_DIR/locks/<thread_id>.sayso.lock.json`, explicit `*.sayso.lock.json`, `dictionary.json`, `checkpoints.sqlite`, plain transcript files from `-o` / `--out`) alongside terminal output.
- Report an unreachable path (such as live AmiVoice API checks when keys are unset) with the attempted command and unmet precondition. Do not report an `--stt-fixture` run as a live-STT verification pass.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior. It then uses exactly four H2 sections in this order:

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with drive_pty.py` starts with `Preconditions:` and pairs each user action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

## Features

- [Status and local dictionary](./status-and-terms.md) covers `sayso status` and `sayso terms <list|add|remove|clear>`.
- [Transcribe](./transcribe.md) covers the primary `sayso transcribe` flow: plain `locked_transcript` output, `-o`/`--out` (`確定テキストを保存しました:`), provenance lock saving in `LOCKS_DIR`, and `--lock` / `--lock-out`.
- [Lock and quarantine](./lock-and-quarantine.md) covers `sayso lock` across auto-pass, the interactive navigator, `--no-input` hold, and error states.
- [Resume quarantine](./resume-quarantine.md) covers `sayso resume` from SQLite checkpoints for both `transcribe` and `lock` origins.
- [Verify](./verify.md) covers `sayso verify` (pass, hash mismatch, `--strict`, `--json`, 3-tier auto-discovery).
