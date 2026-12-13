# Resume quarantine

`sayso resume` reloads an interrupted LangGraph quarantine session from `$SAYSO_STATE_DIR/checkpoints.sqlite`, resolves remaining low-confidence tokens, writes `$SAYSO_STATE_DIR/locks/<thread_id>.sayso.lock.json`, and formats output according to the checkpoint's `origin_command` (`lock` vs `transcribe`).

## Sub-features

- `resume-auto-thread` picks the sole pending thread when `thread_id` is omitted.
- `resume-explicit-thread` resumes a named `thread_id` and rejects unknown or completed threads.
- `resume-origin-dispatch` renders `✓ ロック完了` and writes the adjacent `*.sayso.lock.json` for `lock`-origin checkpoints, or prints the plain `locked_transcript` (plus `ロックファイルを保存しました:` only with `--lock` / `--lock-out`, and `確定テキストを保存しました:` when `-o` / `--out` is set) for `transcribe`-origin checkpoints.
- `resume-multi-thread-prompt` prompts via `questionary` when multiple pending threads exist interactively, or fails with exit code `1` non-interactively.
- `resume-clears-pending` marks the SQLite checkpoint complete so a second `sayso resume` reports no pending quarantine.

## How to get to it (user POV)

- Run `sayso resume` after a `sayso lock ... --no-input` or `sayso transcribe ... --no-input` hold (exit `2`).
- Run `sayso resume <thread_id>` to target a specific pending thread, optionally passing `-o`/`--out`, `--lock`, or `--lock-out`.

## Driving it with drive_pty.py

Preconditions:

- A pending `lock`-origin checkpoint exists in `$STATE_DIR/checkpoints.sqlite` created by `sayso lock "$WORK_DIR/memo.wav" --no-input --thread-id hold-check-1` (from `lock-and-quarantine.md`), and neither `$WORK_DIR/memo.sayso.lock.json` nor `$STATE_DIR/locks/hold-check-1.sayso.lock.json` exists yet.

Execute these checks:

- **Resume auto-discovered single `lock` thread.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" --step 'wait=Ctrl+S: 完了,send=\x13' --transcript "$ARTIFACT_DIR/resume.ansi.txt" --plain-transcript "$ARTIFACT_DIR/resume.plain.txt" --result-json "$ARTIFACT_DIR/resume.result.json" -- resume` (`Ctrl+S` leaves the span pending, which locks as `human_confirmed`). Exit code is `0`; stdout renders `Ctrl+S: 完了` followed by `✓ ロック完了`, and both `$WORK_DIR/memo.sayso.lock.json` and `$STATE_DIR/locks/hold-check-1.sayso.lock.json` have root `thread_id == "hold-check-1"` and targeted `tokens[].status == "human_confirmed"`.
- **Confirm checkpoint drained.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" -- resume`. Exit code is `1` and stdout shows `✗ エラー` with `│ 再開できる確認がありません。`
- **Explicit missing thread.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" -- resume nonexistent-id`. Exit code is `1` and stdout shows `再開できる確認がありません: nonexistent-id`.
- **Resume `transcribe`-origin hold.** Hold via `transcribe "$WORK_DIR/memo.wav" --no-input --thread-id tx-hold-1`, then resume with `drive_pty.py ... --step 'wait=Ctrl+S: 完了,send=\t1\x13' -- resume tx-hold-1`. Exit code is `0`; stdout prints the lock's `locked_transcript` as its own line (not `✓ ロック完了`), `$STATE_DIR/locks/tx-hold-1.sayso.lock.json` is written, and no adjacent lock file is written next to `memo.wav`.

## Gotchas

- `sayso resume` does not invoke AmiVoice (`_transcribe_fn`), so `--stt-fixture` is unnecessary when resuming an existing SQLite checkpoint; only `SAYSO_STATE_DIR` must match the run that held the lock.
- `Ctrl+S` confirms pending spans without a dictionary prompt. A custom spelling (`e`) asks `ローカル辞書に登録しますか？ [Y/n]`. `k` does not ask that question. After `1`, `k`, `i`, or a confirmed custom spelling, the navigator moves to the next pending span.
- Resume opens the same navigator. `E` edits the full transcript before `Ctrl+S`, and Esc cancels that edit. A later span edit clears it.
- When multiple pending threads exist, `resume` without `thread_id` prompts interactively instead of auto-picking the newest thread.
- `sayso resume` does not extract terms or generate readings. Those already happened before the hold.
