# sayso

`sayso` は、AmiVoice API の認識結果から信頼度が閾値未満の区間だけを人が確認・確定する CLI です。確定結果と音声 SHA-256 を含むロックファイル（`*.sayso.lock.json`）を生成し、修正した語句は次回の `profileWords` 用にローカル辞書へ保存します。

## インストール

Python 3.13 以上と [uv](https://docs.astral.sh/uv/) が必要です（`ffmpeg` は PyAV 同梱のため不要）。

```bash
uv tool install git+https://github.com/nekoneko235/sayso
```

手元のクローンから入れる場合は `uv tool install .` を実行します。

## 使い方

`AMIVOICE_API_KEY` を環境変数または `.env`（作業ディレクトリ〜リポジトリルート、または `~/.config/sayso/.env`）に設定します。対話端末で未設定の場合は入力を求め、希望すれば `~/.config/sayso/.env` に保存します。

```bash
export AMIVOICE_API_KEY="..."

sayso transcribe sample.m4a --context README.md
sayso transcribe sample.m4a -o sample.txt
sayso lock sample.m4a
sayso resume
sayso status
```

- **入力形式**: `.wav`・`.mp3`・`.ogg`・`.flac` はそのまま送信し、`.m4a` などそれ以外の形式は 16 kHz モノラル WAV に変換します。
- **通信切替**: 16 MiB 以下は同期 HTTP、16 MiB 超（最大 2 GiB）は Async HTTP v2 を使います。
- **事前用語**: `--context`（UTF-8 ファイルから抽出）と `--term` にローカル辞書を合わせ、認識前の `profileWords` を組み立てます。

## 確認画面の操作

閾値未満の区間があると上下 2 ペイン（上: 全文、下: 信頼度・読み・候補）の確認画面が開きます。

| キー | 操作 | 補足 |
| :--- | :--- | :--- |
| `k` | そのまま確定 | 認識結果の表記で確定して次へ進む |
| `e` | 区間を編集 | 対象区間を書き換える（辞書登録の選択可） |
| `1`–`5` | 候補を選択 | ローカル辞書・事前用語の近似候補から選ぶ |
| `Tab` | 次の区間 | 未確認・確認済み区間を順に移動する |
| `E` | 全文を編集 | 確定前に全文を修正する（`?` の詳細一覧に記載） |
| `Ctrl+S` | 完了 | 確認内容を確定して終了する |
| `?` | 詳細ヘルプ | その他の操作を表示する（`?` または `Esc` で閉じる） |

## コマンド

| コマンド | 概要 | 主なオプション・挙動 |
| :--- | :--- | :--- |
| `sayso transcribe <audio>` | 文字起こしと確認を行い、確定テキストを出力 | `-o` でファイル出力、`--lock` / `--lock-out` で明示保存、`--no-input` で終了コード `2` 中断 |
| `sayso lock <audio>` | 文字起こしと確認を行い、ロックファイルを生成 | `--out` 省略時は音声の隣へ保存（`SAYSO_STATE_DIR/locks/` にも記録） |
| `sayso resume [thread_id]` | SQLite に保存した中断セッションを再開 | `thread_id` 省略時は中断が 1 件のみなら自動選択。`-o` / `--lock` / `--lock-out` 対応 |
| `sayso verify [lock]` | 音声 SHA-256 と未解決トークンを検証 | 省略時は `sayso.lock.json` → 最新ロックを探索。`--strict`（保留を失敗扱い）・`--json` 対応 |
| `sayso terms <subcmd>` | ローカル辞書（`list\|add\|remove\|clear`）を管理 | `add` は `--spoken` 省略時に規則で読みを生成 |
| `sayso status` | API キー有無・閾値・保存先の 5 行を表示 | キーの値自体は出力しない |

各コマンドの詳細オプション（`--mode`、`--engine`、`--threshold`、`--thread-id` 等）は `sayso <command> --help` で確認できます。

## 環境変数

| 変数 | 必須 | 既定値と役割 |
| :--- | :--- | :--- |
| `AMIVOICE_API_KEY` | はい | AmiVoice API の認証キー |
| `CONFIDENCE_THRESHOLD` | いいえ | 確認対象にする信頼度のしきい値（既定: `0.65`） |
| `SAYSO_STATE_DIR` | いいえ | `checkpoints.sqlite`、`dictionary.json`、`locks/` の保存先（既定: `$XDG_DATA_HOME/sayso` または `~/.local/share/sayso`） |

## 開発

```bash
uv sync --frozen
uv run ruff check
uv run ruff format --check
uv run ty check
uv run pytest
```

```text
src/sayso/
├── cli/         # 対話 CLI と 2 ペイン確認画面
├── stt/         # AmiVoice API クライアントと音声変換・トークン解析
├── agent/       # LangGraph 確認グラフと用語照合
├── lock/        # ロックファイル生成と SHA-256 検証
├── store/       # SQLite チェックポイントとローカル辞書
└── settings.py  # 設定と .env 読み込み
```
