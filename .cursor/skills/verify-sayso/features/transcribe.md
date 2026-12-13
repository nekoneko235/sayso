# Transcribe

`sayso transcribe` is the primary user entry point: it transcribes an audio file, pauses only on low-confidence non-punctuation tokens via LangGraph `interrupt()`, writes a provenance lock under `$SAYSO_STATE_DIR/locks/<thread_id>.sayso.lock.json`, and prints or writes the finalized `locked_transcript` without creating an adjacent lock file unless requested.

## Sub-features

- `transcribe-default-transcript` runs quarantine, writes `$STATE_DIR/locks/<thread_id>.sayso.lock.json`, omits any adjacent `*.sayso.lock.json`, and prints `locked_transcript` as plain text on stdout.
- `transcribe-transcript-out` writes that transcript to `-o` / `--out <path>` and prints `確定テキストを保存しました: <path>`.
- `transcribe-explicit-lock` writes an additional lock file next to the audio (with `--lock`) or at `--lock-out <path>` and prints `ロックファイルを保存しました: <path>`.
- `transcribe-no-input-hold` pauses on low-confidence tokens, prints `! 要確認` and `sayso resume <thread_id>`, leaves no lock file in `$STATE_DIR/locks/` or `$WORK_DIR`, and exits with code `2`.

## How to get to it (user POV)

- Run `sayso transcribe <audio>` interactively in a terminal.
- Pass `-o <path>` / `--out <path>`, `--lock`, `--lock-out <lock_path>`, `--no-input`, `--context <file>`, `--term <word>`, `--threshold <float>`, or `--thread-id <id>`.

## Driving it with drive_pty.py

Preconditions:

- `$WORK_DIR/memo.wav` exists (`printf 'RIFF-demo-audio' > "$WORK_DIR/memo.wav"`).
- `$WORK_DIR/stt_high.json` and `$WORK_DIR/stt_low.json` exist in `$WORK_DIR`.
- `Kubernetes` (`クバネティス`) is seeded in `$STATE_DIR/dictionary.json`.

Execute these checks:

- **Default transcribe with interactive quarantine.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" --env "AMIVOICE_API_KEY=verify-key" --stt-fixture "$WORK_DIR/stt_low.json" --step 'wait=Ctrl+S: 完了,send=\t1\x13' --plain-transcript "$ARTIFACT_DIR/transcribe-default.txt" --result-json "$ARTIFACT_DIR/transcribe-default.json" -- transcribe "$WORK_DIR/memo.wav" --thread-id tx-default-1`. Exit code is `0`; stdout shows the navigator legend `Ctrl+S: 完了`, then the plain line `本番のKubernetesを更新する`, `$WORK_DIR/memo.sayso.lock.json` does not exist, and `$STATE_DIR/locks/tx-default-1.sayso.lock.json` exists with `human_overridden` and the same `locked_transcript`.
- **Transcribe with `-o` and `--lock-out`.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" --env "AMIVOICE_API_KEY=verify-key" --stt-fixture "$WORK_DIR/stt_high.json" --plain-transcript "$ARTIFACT_DIR/transcribe-out.txt" --result-json "$ARTIFACT_DIR/transcribe-out.json" -- transcribe "$WORK_DIR/memo.wav" --thread-id tx-out-1 -o "$WORK_DIR/transcript.txt" --lock-out "$WORK_DIR/explicit.sayso.lock.json"`. Exit code is `0`; stdout prints `ロックファイルを保存しました:` and `確定テキストを保存しました:`, and `$WORK_DIR/transcript.txt`, `$WORK_DIR/explicit.sayso.lock.json`, and `$STATE_DIR/locks/tx-out-1.sayso.lock.json` all exist. `$WORK_DIR/transcript.txt` is the lock's `locked_transcript` plus a trailing newline. High confidence does not open a confirmation prompt.
- **Hold on `--no-input`.** Run `drive_pty.py ... --stt-fixture "$WORK_DIR/stt_low.json" -- transcribe "$WORK_DIR/memo.wav" --no-input --thread-id tx-hold-1`. Exit code is `2`; stdout shows `! 要確認 [1/1]` and `sayso resume tx-hold-1`, and `$STATE_DIR/locks/tx-hold-1.sayso.lock.json` does not exist yet.

## Gotchas

- Passing `--lock-out <path>` implies `--lock` automatically; you do not have to pass both flags.
- `--out` / `-o` on `sayso transcribe` writes the plain `locked_transcript`, whereas `--out` on `sayso lock` writes the **voice lock JSON**.
- The text on stdout or in `-o` is `locked_transcript`. `--context` extracts technical terms locally and does not rewrite that transcript.
- `E` in the navigator edits that full transcript before `Ctrl+S`. When the edit is applied, the plain stdout line and the provenance lock both use the edited text.
