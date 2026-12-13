# sayso

`sayso` は、AmiVoice で起こした文字を、人が確認してから確定する CLI である。信頼度が閾値未満の区間だけを確認画面に出し、確定したテキストを表示する。確定したテキストと、音声のハッシュ、トークンの来歴は、voice lock という JSON に保存する。採用した用語はローカル辞書に残る。

## インストール

Python 3.13 以上と [uv](https://docs.astral.sh/uv/) が要る。`.wav`、`.mp3`、`.ogg`、`.flac` はそのまま AmiVoice に送る。`.m4a` などそれ以外は、同梱の PyAV が 16 kHz のモノラル WAV に変換する。ffmpeg を別途入れる必要はない。

```bash
uv tool install git+https://github.com/nekoneko235/sayso
```

手元のクローンから入れるときは `uv tool install .` を使う。

## 使い方

`AMIVOICE_API_KEY` を環境変数か `.env` に置く。`sayso` は、カレントディレクトリからリポジトリのルートまで `.env` を読み、未設定のキーだけを補う。続いて `~/.config/sayso/.env` も同じように読む。端末で `transcribe` か `lock` を実行したときにキーが空なら、その場で入力を求め、保存してよいかを尋ねる。了承すれば `~/.config/sayso/.env` に書く。標準入力が端末でないとき、または `--no-input` のときは尋ねずに終了する。

`--context` に UTF-8 のテキストを渡すと、認識の前に技術用語をそのファイルからローカルで抽出する。同じファイルなら、抽出される用語は同じである。抽出した用語と `--term` は、ローカル辞書に読みがあればそれを使い、無ければ規則でカタカナにする。

```bash
export AMIVOICE_API_KEY="..."

sayso transcribe sample.m4a --context README.md
sayso transcribe sample.m4a -o sample.txt
sayso lock sample.m4a
sayso resume
sayso status
```

16 MiB を超えるファイルは、AmiVoice の Async HTTP v2 で認識する。上限は 2 GiB である。

## 確認画面

確認が必要な区間があると、上下 2 ペインの画面が開く。上は全文で、いま見ている区間を示す。下はその区間の信頼度、読み、候補である。

画面下には、次の 5 つだけが出る。

`k: そのまま | e: 編集 | Tab: 次 | Ctrl+S: 完了 | ?: 詳細`

`k` は認識どおり確定する。`e` はその区間だけ書き換える。候補があるときは `1` から `5` で選ぶ。`Tab` は次の区間へ移る。`Ctrl+S` で確定する。`?` は残りの操作を出し、`?` か `Esc` で閉じる。

`E` は、確定前に全文を直す操作である。`?` の一覧から使う。押すと、いま画面に出ている全文が入った入力欄が開く。`Enter` で上のペインへ反映し、`Esc` で取り消す。空の全文は反映せず、入力欄に留まる。反映したあとで区間を個別に変えると、全文の編集は消える。区間を見終わったあとも、`E` で全文を直してから `Ctrl+S` で確定できる。

## コマンド

`sayso transcribe <audio>` は文字起こし、閾値未満の区間があれば確認に入る。確定したテキストを表示し、voice lock を `SAYSO_STATE_DIR/locks/` に保存する。`-o` / `--out` はそのテキストをファイルに書く。`--lock` は音声の隣にもロックファイルを書く。`--lock-out` はロックファイルのパスを指定する。確認が必要なのに `--no-input` のときは、再開用のスレッド ID を出して終了コード 2 で戻る。

`sayso lock <audio>` は同じ確認を行い、ロックファイルを音声の隣か `--out` と、`SAYSO_STATE_DIR/locks/` の両方に書く。

`sayso resume [thread_id]` は中断した確認を再開する。`thread_id` を省いたとき、中断が 1 件ならそれを再開する。`transcribe` から中断したときは確定テキストを表示し、`lock` から中断したときはロックファイルを書いて要約する。

`sayso verify [lock]` は、音声の SHA-256 と未解決の低信頼トークンを調べる。`--strict` と `--json` がある。パスを省くと、カレントディレクトリの `sayso.lock.json`、次にそこにある最新の `*.sayso.lock.json`、次に `SAYSO_STATE_DIR/locks/` の最新ファイルを使う。

`sayso terms <list|add|remove|clear>` は、次回の認識に渡すローカル辞書を管理する。

`sayso status` は、API キーの有無、閾値、保存先を 5 行で示す。行は `AMIVOICE_API_KEY`、`CONFIDENCE_THRESHOLD`、`STATE_DIR`、`LOCKS_DIR`、`CHECKPOINT_DB` である。キーの値そのものは出さない。

`transcribe` と `lock` のヘルプでは、`--out`、`--context`、`--term`、`--threshold` を手前に置く。`--mode`、`--engine`、`--thread-id`、`--no-input` と、`transcribe` だけの `--lock`、`--lock-out` は「詳細オプション」にまとめる。

## 環境変数

| 変数 | 必須 | 既定と役割 |
| --- | --- | --- |
| `AMIVOICE_API_KEY` | はい | AmiVoice API の認証キー |
| `CONFIDENCE_THRESHOLD` | いいえ | この値未満の区間を確認画面に出す。既定は `0.65` |
| `SAYSO_STATE_DIR` | いいえ | チェックポイント、辞書、ロックの保存先。未設定なら `$XDG_DATA_HOME/sayso`、それも無ければ `~/.local/share/sayso` |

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
├── cli/         # 対話 CLI と確認画面
├── stt/         # AmiVoice への送信とトークン解析
├── agent/       # 確認の状態遷移と用語の照合
├── lock/        # ロックファイルと音声ハッシュの検証
├── store/       # チェックポイントとローカル辞書
└── settings.py  # 設定と .env の読み込み
```
