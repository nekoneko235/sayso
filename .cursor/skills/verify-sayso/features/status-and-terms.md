# Status and local dictionary

`sayso status` reports local configuration and provider availability without exposing secret values, while `sayso terms` manages the local `dictionary.json` entries used as `profileWords` in future recognition runs.

## Sub-features

- `status-unset` shows `AMIVOICE_API_KEY` as `未設定`, plus `CONFIDENCE_THRESHOLD`, `STATE_DIR`, `LOCKS_DIR`, and `CHECKPOINT_DB`, with the cyan Minimal Stream bar.
- `status-configured` masks secrets and reports `設定済み` when `AMIVOICE_API_KEY` is set.
- `terms-add-list` persists a new term with explicit or rule-generated Katakana reading and lists it in a borderless table.
- `terms-remove-clear` removes one entry case-insensitively or clears `dictionary.json` cleanly.

## How to get to it (user POV)

- Run `sayso status` in a terminal.
- Run `sayso terms list`, `sayso terms add <written> [--spoken <katakana>]`, `sayso terms remove <written>`, or `sayso terms clear` in a terminal.

## Driving it with drive_pty.py

Preconditions:

- `$WORK_DIR`, `$STATE_DIR`, and `$EMPTY_HOME` are empty.
- No `.env` file exists in `$WORK_DIR` or its ancestors up to `.git`, and `$EMPTY_HOME/.config/sayso/.env` does not exist.

Execute these checks:

- **Status unset.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" --unset AMIVOICE_API_KEY --unset CONFIDENCE_THRESHOLD --plain-transcript "$ARTIFACT_DIR/status-unset.txt" --result-json "$ARTIFACT_DIR/status-unset.json" -- status`. Exit code is `0`; stdout starts with `sayso status`, aligns 5 `│` rows (`AMIVOICE_API_KEY`, `CONFIDENCE_THRESHOLD`, `STATE_DIR`, `LOCKS_DIR`, `CHECKPOINT_DB`), shows `未設定`, `0.65`, and paths under `$STATE_DIR`.
- **Status configured without secret leakage.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" --env "AMIVOICE_API_KEY=secret-ami-123" --plain-transcript "$ARTIFACT_DIR/status-set.txt" -- status`. Exit code is `0`; stdout prints `設定済み` and never contains `secret-ami-123`.
- **Add and list terms.** Run `drive_pty.py --sayso-bin "$REPO_ROOT/.venv/bin/sayso" --cwd "$WORK_DIR" --env "HOME=$EMPTY_HOME" --env "SAYSO_STATE_DIR=$STATE_DIR" -- terms add Kubernetes --spoken クバネティス` followed by `-- terms list`. Exit codes are `0`; `terms list` prints `Kubernetes` and `クバネティス`, and `$STATE_DIR/dictionary.json` contains `Kubernetes`.
- **Remove missing and existing terms.** Run `terms remove UnknownTerm` (expect exit `1` and `✗ エラー` / `辞書にありません: UnknownTerm`), then `terms remove Kubernetes` (exit `0`, stdout contains `削除しました:`), then `terms clear` (exit `0`, stdout contains `辞書を空にしました`) and `terms list` (prints `辞書は空です`).

## Gotchas

- `load_dotenv_defaults` stops walking upward at `.git` (not `/`) and then checks `~/.config/sayso/.env`. Always pass `--cwd "$WORK_DIR"` outside the repo and `--env "HOME=$EMPTY_HOME"` when testing clean unset state.
- `LocalDictionaryStore` matches case-insensitively (`casefold()`) for both `save_term` deduplication and `remove_term`.
- `terms add` without `--spoken` uses `rule_word` -> `rule_spoken`, which transliterates ASCII or falls back to `"ヨミ"` when neither Katakana nor Latin characters yield a reading.
