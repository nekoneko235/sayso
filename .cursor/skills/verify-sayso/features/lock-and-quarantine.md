# Lock and quarantine

`sayso lock` transcribes an audio file, pauses via LangGraph `interrupt()` when non-punctuation tokens have `confidence is not None` below `CONFIDENCE_THRESHOLD`, and writes both `$SAYSO_STATE_DIR/locks/<thread_id>.sayso.lock.json` and an explicit lock file (`<audio>.sayso.lock.json` or `--out`).

## Sub-features

- `lock-autopass` writes both the explicit lock file and `$STATE_DIR/locks/<thread_id>.sayso.lock.json` immediately when all tokens meet or exceed the confidence threshold.
- `lock-interactive-replace` opens the two-pane navigator on every pending span, lets the user pick a numbered candidate, and writes the lock files with `原文:` / `確定:` diff lines. `Ctrl+S` settles every span that is still pending as `human_confirmed`. There is no second confirmation.
- `lock-custom-keep-ignore` handles custom text entry, keeping the heard token (`human_confirmed`), or ignoring (`ignored`).
- `lock-hold-no-input` prints the quarantine prompt plus `sayso resume <thread_id>`, saves the SQLite checkpoint, and exits with code `2` without writing either lock file.
- `lock-errors` exits with code `1` and `✗ エラー` on missing audio or missing `AMIVOICE_API_KEY`.

## How to get to it (user POV)

- Run `sayso lock <audio>` interactively in a terminal (or `sayso transcribe <audio> --lock` from the primary workflow; see [transcribe.md](./transcribe.md)).
- Run `sayso lock <audio> --no-input` in a non-interactive script or CI gate.
- Pass `--context <file>`, `--term <word>`, `--threshold <float>`, `--out <path>`, or `--thread-id <id>`.

## Driving it with drive_pty.py

Preconditions:

- `$WORK_DIR/memo.wav` exists (`printf 'RIFF-demo-audio' > "$WORK_DIR/memo.wav"`).
- `$WORK_DIR/stt_low.json` provides a low-confidence token (`クーバネテス`, `confidence: 0.41`) and `$WORK_DIR/stt_high.json` provides high-confidence tokens (`>= 0.90`).
- `Kubernetes` (`クバネティス`) is seeded in `$STATE_DIR/dictionary.json` via `sayso terms add Kubernetes --spoken クバネティス` so candidate matching works deterministically offline.

Execute these checks:

- **Missing audio error.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" --env "AMIVOICE_API_KEY=verify-key" --plain-transcript "$ARTIFACT_DIR/lock-missing.txt" --result-json "$ARTIFACT_DIR/lock-missing.json" -- lock "$WORK_DIR/missing.wav"`. Exit code is `1` and stdout renders `✗ エラー` with `│ 音声ファイルが見つかりません:`.
- **Auto-pass high confidence.** Run `drive_pty.py ... --stt-fixture "$WORK_DIR/stt_high.json" -- lock "$WORK_DIR/memo.wav" --thread-id lock-high-1 --out "$WORK_DIR/high.sayso.lock.json"`. Exit code is `0`; stdout shows `✓ ロック完了` and `確定:` (one line, because the raw and locked text match), and both `$WORK_DIR/high.sayso.lock.json` and `$STATE_DIR/locks/lock-high-1.sayso.lock.json` exist with `auto_passed` tokens. No confirmation prompt appears.
- **Interactive quarantine replace.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" --env "AMIVOICE_API_KEY=verify-key" --stt-fixture "$WORK_DIR/stt_low.json" --step 'wait=Ctrl+S: 完了,send=\t1\x13' --transcript "$ARTIFACT_DIR/lock-q.ansi.txt" --plain-transcript "$ARTIFACT_DIR/lock-q.plain.txt" --result-json "$ARTIFACT_DIR/lock-q.result.json" -- lock "$WORK_DIR/memo.wav" --thread-id lock-low-1`. Exit code is `0`; stdout shows `Ctrl+S: 完了`, `クーバネテス`, `信頼度`, then `✓ ロック完了` with `原文:` and `確定: 本番のKubernetesを更新する`. Both `$WORK_DIR/memo.sayso.lock.json` and `$STATE_DIR/locks/lock-low-1.sayso.lock.json` have `status: "human_overridden"`, and `$STATE_DIR/dictionary.json` retains `Kubernetes`.
- **Non-interactive hold (`--no-input`).** Run `drive_pty.py ... --stt-fixture "$WORK_DIR/stt_low.json" -- lock "$WORK_DIR/memo.wav" --no-input --thread-id hold-check-1`. Exit code is `2`; stdout shows `! 要確認 [1/1]` and `sayso resume hold-check-1`, neither `$WORK_DIR/memo.sayso.lock.json` nor `$STATE_DIR/locks/hold-check-1.sayso.lock.json` exists yet, and `$STATE_DIR/checkpoints.sqlite` contains pending thread `hold-check-1`.

## Gotchas

- `.wav`, `.mp3`, `.ogg`, and `.flac` are sent as-is. Other formats, such as `.m4a`, are converted in-process to 16 kHz mono WAV by PyAV, which bundles the FFmpeg libraries.
- Tokens with `confidence is None` or punctuation (`is_punctuation_token`, including `spoken == "_"`) never trigger `interrupt()`.
- When `drive_pty.py` runs without `--stt-fixture`, real AmiVoice calls require a live `AMIVOICE_API_KEY` and may return different confidence scores than the fixture.
- If `NO_COLOR=1` or `FORCE_COLOR=0` is left in the shell environment, Rich suppresses ANSI colors; always drive via `drive_pty.py` so those variables are cleared.
- High-confidence auto-pass does not open the navigator and does not ask for confirmation. `--no-input` still prints `! 要確認` and holds without opening the navigator.
- Interactive quarantine uses the navigator (`Tab` / `1`–`5` / `Ctrl+S`). `[` and `]` grow the active span and stop at punctuation or the next span. After `1`, `k`, `i`, or a custom spelling, the cursor moves to the next span that is still pending. `Ctrl+S` confirms every span still marked pending and ends the command. A TTY run with no `AMIVOICE_API_KEY` prompts for the key before transcription; `--no-input` then exits `1` and names `AMIVOICE_API_KEY` and `~/.config/sayso/.env`.
- `E` edits the whole transcript before `Ctrl+S`. The field opens with the on-screen text. Enter applies a non-empty value and the top pane shows that text. An empty value stays in the field and shows `全文が空のため反映できません`. Esc cancels. A candidate pick, `k`, `i`, `e`, `u`, or a successful `[` / `]` clears the full-text edit. The five-item legend does not list `E`; `?` shows `E: 全文編集`. When every span is settled, the note is `すべて確認済みです。E で全文編集、Ctrl+S で確定できます`. Span decisions are applied first. A non-empty edited transcript then replaces the locked text, and tokens the edit touches become `human_overridden`. Untouched span decisions and dictionary saves stay.
