---
name: verify-sayso
description: Verify the sayso CLI and interactive TUI prompts end to end in an isolated PTY and state directory. Use after changing CLI commands, Minimal Stream rendering, questionary prompts, LangGraph quarantine, lock files, dictionary persistence, or STT wiring in sayso.
---

# Verify sayso

Verify `sayso` by running its real CLI entry point inside an isolated PTY and disposable `SAYSO_STATE_DIR`. Read [the feature map](features/README.md) before driving flows so every entry point and side effect is checked.

## Launch

`sayso` is a short-lived CLI with no background server. Sync the environment once from the repository root, then create an isolated workspace per verification run so tests never touch `~/.local/share/sayso` or load the repo `.env` or `~/.config/sayso/.env` unintentionally:

```bash
REPO_ROOT="$(git rev-parse --show-toplevel)"
env -u PYTHONPATH UV_DEFAULT_INDEX=https://pypi.flatt.tech/simple/ uv sync --frozen

RUN_ID="$(date +%Y%m%d-%H%M%S)"
RUN_ROOT="/tmp/sayso-verify-$RUN_ID"
WORK_DIR="$RUN_ROOT/work"
STATE_DIR="$RUN_ROOT/state"
EMPTY_HOME="$RUN_ROOT/home"
ARTIFACT_DIR="$RUN_ROOT/artifacts"
mkdir -p "$WORK_DIR" "$STATE_DIR" "$EMPTY_HOME" "$ARTIFACT_DIR"
```

Ready criteria: `"$REPO_ROOT/.venv/bin/sayso" --version` exits `0` and prints `sayso 0.1.0`.

Note that `load_dotenv_defaults` in `src/sayso/settings.py` walks upward from `cwd` to `.git`, then checks `~/.config/sayso/.env`, and fills unset keys. Always set `--cwd "$WORK_DIR"` outside the repo and `HOME="$EMPTY_HOME"` when testing unconfigured or deterministic env states.

## Doctor

Run this read-only check before driving features or whenever behavior looks wrong:

```bash
env -u PYTHONPATH -u NO_COLOR -u FORCE_COLOR \
  HOME="$EMPTY_HOME" \
  SAYSO_STATE_DIR="$STATE_DIR" \
  "$REPO_ROOT/.venv/bin/sayso" --version \
&& (cd "$WORK_DIR" && env -u PYTHONPATH -u NO_COLOR -u FORCE_COLOR \
  -u AMIVOICE_API_KEY -u CONFIDENCE_THRESHOLD \
  HOME="$EMPTY_HOME" \
  SAYSO_STATE_DIR="$STATE_DIR" \
  "$REPO_ROOT/.venv/bin/sayso" status)
```

Confirm:

- `.venv/bin/sayso --version` matches the checkout (`sayso 0.1.0`).
- `.wav`, `.mp3`, `.ogg`, and `.flac` are sent as-is. Other formats are converted in-process to 16 kHz mono WAV by PyAV, which bundles the FFmpeg libraries. A system `ffmpeg` binary is not required.
- `STATE_DIR`, `LOCKS_DIR`, and `CHECKPOINT_DB` in `sayso status` point inside `/tmp/sayso-verify-.../state`, not `~/.local/share/sayso`.
- `AMIVOICE_API_KEY` shows `未設定` in isolated runs unless you intentionally exported a live key for a live-API verification pass. `sayso status` prints five rows: `AMIVOICE_API_KEY`, `CONFIDENCE_THRESHOLD`, `STATE_DIR`, `LOCKS_DIR`, and `CHECKPOINT_DB`.

## Drive

Use `.cursor/skills/verify-sayso/scripts/drive_pty.py` to drive every CLI and `questionary` flow inside a real PTY (`TERM=xterm-256color`, `COLORTERM=truecolor`, `PYTHONPATH`/`NO_COLOR`/`FORCE_COLOR` unset).

- Wait on real prompt strings (`Ctrl+S: 完了`, `! 要確認`, `確定テキストを保存しました:`, `✓ ロック完了`, `✓ 検証 OK`, `✗ 検証失敗`, `✗ エラー`) rather than fixed sleeps. Interactive quarantine opens the two-pane navigator and finishes on `Ctrl+S`. There is no second confirmation after that. `--no-input` still prints `! 要確認` and holds. A finished `transcribe` or transcribe-origin `resume` prints `locked_transcript` as plain text.
- `E` in navigation opens full-transcript edit (`全文: `), prefilled with the text on screen. Enter applies a non-empty value and returns to navigation. An empty value stays in the field and shows `全文が空のため反映できません`. Esc cancels. A later span edit (`1`–`5`, `k`, `i`, `e`, `u`, or a successful `[` / `]`) clears that full-text edit. The bottom legend stays five items (`k: そのまま | e: 編集 | Tab: 次 | Ctrl+S: 完了 | ?: 詳細`); `?` lists `E: 全文編集`.
- A TTY `transcribe` or `lock` without `AMIVOICE_API_KEY` asks for the key and can write `~/.config/sayso/.env` (directory mode `0700`, file mode `0600`). Pass the key with `--env`, or pass `--no-input` when you expect the missing-key error (exit `1`, naming `AMIVOICE_API_KEY` and `~/.config/sayso/.env`). Set `HOME` to the empty home so a saved key does not land in the real home directory.
- Interactive `questionary` flows (`transcribe` or `lock` with low-confidence tokens, and `resume`) require a real PTY because `app.py` checks `sys.stdin.isatty()`.
- **Offline vs live STT boundary:** When `AMIVOICE_API_KEY` is unavailable or you need deterministic low-confidence tokens, pass `--stt-fixture <json>` to `drive_pty.py`. That replaces only `sayso.cli.app._transcribe_fn` and skips `.env` auto-loading; LangGraph quarantine (`SqliteSaver`), `LocalDictionaryStore`, `VisualQuarantineAsker`, Rich rendering, provenance lock writes (`$STATE_DIR/locks/`), and `*.sayso.lock.json` atomic writes all execute unmodified. For live AmiVoice verification, omit `--stt-fixture` and pass `AMIVOICE_API_KEY` via `--env`.
- Do not double-drive the same `STATE_DIR` or `WORK_DIR` across concurrent runs; allocate a separate `$RUN_ID` directory per run.

## Evidence

Save proof artifacts under `$ARTIFACT_DIR` (`/tmp/sayso-verify-$RUN_ID/artifacts`), never inside `$WORK_DIR` or `$STATE_DIR`:

- Capture `--transcript` (raw ANSI), `--plain-transcript`, and `--result-json` (command + exit code) for each driven journey.
- Verify side effects directly on disk after the command exits: `$STATE_DIR/locks/<thread_id>.sayso.lock.json` provenance locks, explicit `*.sayso.lock.json` JSON contents (`audio_sha256`, `raw_transcript`, `locked_transcript`, `tokens[].status`), `$STATE_DIR/dictionary.json`, `$STATE_DIR/checkpoints.sqlite` pending interrupt state, and plain transcript files written with `-o` / `--out` (`確定テキストを保存しました:`).
- When verifying UI/UX or color regressions visually, also record an `.mp4` and Dark/Light `.png` screenshots with `vhs` (unsetting `NO_COLOR` and `FORCE_COLOR` before invoking `vhs`).

## Cleanup

Delete `$WORK_DIR`, `$STATE_DIR`, and `$EMPTY_HOME` after verification (and after any failed attempt), leaving `$ARTIFACT_DIR` intact:

```bash
rm -rf "$WORK_DIR" "$STATE_DIR" "$EMPTY_HOME"
ls -la "$ARTIFACT_DIR"
```

Never kill processes by name. `drive_pty.py` reaps its own child process on completion or timeout.

## Helpers

Make sure `.cursor/skills/verify-sayso/scripts/drive_pty.py` is executable (`chmod +x`) and invoke it directly:

```bash
"$REPO_ROOT/.cursor/skills/verify-sayso/scripts/drive_pty.py" \
  --sayso-bin "$REPO_ROOT/.venv/bin/sayso" \
  --cwd "$WORK_DIR" \
  --env "HOME=$EMPTY_HOME" \
  --env "SAYSO_STATE_DIR=$STATE_DIR" \
  --env "AMIVOICE_API_KEY=verify-key" \
  --stt-fixture "$WORK_DIR/stt_low.json" \
  --step 'wait=Ctrl+S: 完了,send=\t1\x13' \
  --transcript "$ARTIFACT_DIR/transcribe.ansi.txt" \
  --plain-transcript "$ARTIFACT_DIR/transcribe.plain.txt" \
  --result-json "$ARTIFACT_DIR/transcribe.result.json" \
  -- transcribe "$WORK_DIR/memo.wav"
```

`--stt-fixture` JSON schema:

```json
{
  "text": "本番のクーバネテスを更新する",
  "tokens": [
    {"written": "本番の", "confidence": 0.94, "spoken": "ホンバンノ", "starttime": 0, "endtime": 500},
    {"written": "クーバネテス", "confidence": 0.41, "spoken": "クウバネテス", "starttime": 1200, "endtime": 2000},
    {"written": "を更新する", "confidence": 0.92, "spoken": "ヲコウシンスル", "starttime": 2000, "endtime": 2800}
  ]
}
```
