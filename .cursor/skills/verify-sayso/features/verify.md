# Verify

`sayso verify` validates a lock file's audio SHA-256 hash and token resolution status for CI gates. When `lock_file` is omitted, discovery order is `./sayso.lock.json`, then the newest `*.sayso.lock.json` in the current directory, then the newest `*.sayso.lock.json` in `$SAYSO_STATE_DIR/locks/`.

## Sub-features

- `verify-pass` checks matching audio SHA-256 and resolved tokens, exiting `0` with `✓ 検証 OK`.
- `verify-hash-mismatch` detects mutated or missing audio files and exits `1` with `✗ 検証失敗` (`audio_hash_mismatch` / `audio_missing`).
- `verify-strict-ignored` fails exit `1` only when `--strict` is passed and `ignored` tokens remain.
- `verify-json-and-autodiscover` emits clean machine-readable JSON with `--json` and discovers locks in order: `./sayso.lock.json`, newest `*.sayso.lock.json` in `cwd`, then newest `*.sayso.lock.json` in `$SAYSO_STATE_DIR/locks/`.

## How to get to it (user POV)

- Run `sayso verify [lock_file] [--audio <path>] [--strict] [--json]`.

## Driving it with drive_pty.py

Preconditions:

- `$WORK_DIR/memo.wav` and finalized lock files exist (for example from `lock-and-quarantine.md` or `transcribe.md`).

Execute these checks:

- **Auto-discover from `$STATE_DIR/locks/` in empty cwd.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR/empty" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" --plain-transcript "$ARTIFACT_DIR/verify-state.txt" --result-json "$ARTIFACT_DIR/verify-state.json" -- verify --json` with two `*.sayso.lock.json` files in `$STATE_DIR/locks/` (`old` older mtime, `new` newer mtime) and no locks in `$WORK_DIR/empty`. Exit code is `0`; JSON parses with `"ok": true` and `lock_path` pointing to `new.sayso.lock.json`.
- **Cwd lock outranks `$STATE_DIR/locks/`.** Run `drive_pty.py ... --cwd "$WORK_DIR" --plain-transcript "$ARTIFACT_DIR/verify-ok.txt" --result-json "$ARTIFACT_DIR/verify-ok.json" -- verify` when `$WORK_DIR/memo.sayso.lock.json` has an older mtime than `$STATE_DIR/locks/*.sayso.lock.json`. Exit code is `0`; stdout shows `✓ 検証 OK` for `$WORK_DIR/memo.sayso.lock.json` and `音声ハッシュと確定済みトークンを確認しました`.
- **`./sayso.lock.json` outranks a newer cwd glob.** Place an older `$WORK_DIR/sayso.lock.json` next to a newer `$WORK_DIR/memo.sayso.lock.json`, then run `drive_pty.py ... --cwd "$WORK_DIR" -- verify --json`. Exit code is `0`; JSON `lock_path` is `$WORK_DIR/sayso.lock.json`.
- **Verify mutated audio fails.** Overwrite `$WORK_DIR/memo.wav` with different bytes, then run `drive_pty.py ... --plain-transcript "$ARTIFACT_DIR/verify-fail.txt" -- verify "$WORK_DIR/memo.sayso.lock.json"` and `verify "$WORK_DIR/memo.sayso.lock.json" --json`. Both exit `1`; human output shows `✗ 検証失敗` and `audio_hash_mismatch:`, while `--json` parses cleanly via `json.loads` with `"ok": false` and no ANSI escapes.

## Gotchas

- `verify --json` writes directly with `typer.echo`, so it must emit valid JSON with zero ANSI codes even inside a PTY.
- Mutating `$WORK_DIR/memo.wav` invalidates the hash for any later `verify` pass against locks referencing that file; run the passing `verify` checks before testing hash mismatch.
- `./sayso.lock.json` is checked only in `cwd`; inside `$SAYSO_STATE_DIR/locks/`, auto-discovery globs `*.sayso.lock.json` only.
- `cwd` `*.sayso.lock.json` always outranks `$SAYSO_STATE_DIR/locks/` regardless of mtime; use a clean empty `cwd` to verify provenance-lock fallback.
- `./sayso.lock.json` outranks every `*.sayso.lock.json` in `cwd`, including a file with a newer mtime.
