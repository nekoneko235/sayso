"""sayso CLI entrypoint."""

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, NoReturn, cast

import questionary
import typer
import typer.rich_utils
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table
from typer._click.core import Command, Context
from typer._click.formatting import HelpFormatter
from typer.core import TyperCommand, TyperGroup, TyperOption

from sayso import __version__
from sayso.agent.quarantine import build_quarantine_graph, quarantine_origin
from sayso.cli.env import require_api_key
from sayso.cli.session import (
    _MAX_PROFILE_WORDS,
    _dictionary_word,
    _emit_transcript,
    _explicit_lock_path,
    _finish_quarantine,
    _open_dictionary,
    _pick_pending_thread,
    _resolve_lock_file,
    _run_quarantine,
    _save_confirmed,
    _save_explicit_lock,
    _save_state_lock,
    _write_lock,
)
from sayso.cli.ui import (
    QuarantineAsker,
    StatusView,
    VisualQuarantineAsker,
    render_error,
    render_status,
    render_verify_result,
)
from sayso.lock.models import load_voice_lock, verify_voice_lock
from sayso.progress import ProgressCallback, accepts_progress
from sayso.settings import Settings, load_dotenv_defaults
from sayso.store.checkpointer import open_checkpointer
from sayso.stt.file_client import transcribe_audio_file
from sayso.stt.models import EngineMode, FinalEvent, ProfileWord

typer.rich_utils.ARGUMENTS_PANEL_TITLE = "引数"
typer.rich_utils.COMMANDS_PANEL_TITLE = "コマンド"
typer.rich_utils.OPTIONS_PANEL_TITLE = "オプション"
typer.rich_utils.ERRORS_PANEL_TITLE = "エラー"
typer.rich_utils.DEFAULT_STRING = "[既定: {}]"
typer.rich_utils.REQUIRED_LONG_STRING = "[必須]"
typer.rich_utils.ABORTED_TEXT = "中断しました。"
typer.rich_utils.RICH_HELP = "ヘルプは [blue]'{command_path} {help_option}'[/] で確認できます。"
_usage_highlights = cast(list[str], typer.rich_utils.highlighter.highlights)
for _index, _pattern in enumerate(_usage_highlights):
    if "Usage: " in _pattern:
        _usage_highlights[_index] = _pattern.replace("Usage: ", "使い方: ")


class _JapaneseHelpMixin:
    def format_usage(self, ctx: Context, formatter: HelpFormatter) -> None:
        pieces = cast(Command, self).collect_usage_pieces(ctx)
        formatter.write_usage(ctx.command_path, " ".join(pieces), prefix="使い方: ")

    def get_help_option(self, ctx: Context) -> TyperOption | None:
        opt = Command.get_help_option(cast(Command, self), ctx)
        if opt is not None:
            opt.help = "ヘルプを表示して終了する"
        return opt


class JapaneseCommand(_JapaneseHelpMixin, TyperCommand):
    pass


class JapaneseGroup(_JapaneseHelpMixin, TyperGroup):
    command_class = JapaneseCommand


app = typer.Typer(
    name="sayso",
    help="AmiVoice で文字起こしし、信頼度の低い区間を確認して確定する。",
    no_args_is_help=True,
    add_completion=False,
    cls=JapaneseGroup,
)
terms_app = typer.Typer(
    help="ローカル辞書を管理する。",
    no_args_is_help=True,
    add_completion=False,
    cls=JapaneseGroup,
)
_DETAIL_PANEL = "詳細オプション"
app.add_typer(terms_app, name="terms")


def _default_transcribe(
    audio_path: Path,
    *,
    api_key: str,
    engine_name: str,
    mode: EngineMode,
    profile_words: list[ProfileWord] | None = None,
    max_words: int = _MAX_PROFILE_WORDS,
    logging_opt_out: bool = True,
    on_progress: ProgressCallback | None = None,
) -> FinalEvent:
    return transcribe_audio_file(
        audio_path,
        api_key=api_key,
        engine_name=engine_name,
        mode=mode,
        profile_words=profile_words,
        max_words=max_words,
        logging_opt_out=logging_opt_out,
        on_progress=on_progress,
    )


def _invoke_transcribe(
    audio_path: Path,
    on_progress: ProgressCallback,
    *,
    api_key: str,
    engine_name: str,
    mode: EngineMode,
    profile_words: list[ProfileWord] | None,
    max_words: int,
    logging_opt_out: bool,
) -> FinalEvent:
    if accepts_progress(_transcribe_fn):
        return _transcribe_fn(
            audio_path,
            api_key=api_key,
            engine_name=engine_name,
            mode=mode,
            profile_words=profile_words,
            max_words=max_words,
            logging_opt_out=logging_opt_out,
            on_progress=on_progress,
        )
    return _transcribe_fn(
        audio_path,
        api_key=api_key,
        engine_name=engine_name,
        mode=mode,
        profile_words=profile_words,
        max_words=max_words,
        logging_opt_out=logging_opt_out,
    )


def _default_asker_factory(console: Console) -> QuarantineAsker:
    return VisualQuarantineAsker()


_transcribe_fn = _default_transcribe
_asker_factory: Callable[[Console], QuarantineAsker] = _default_asker_factory
_load_env_fn: Callable[[], object] = load_dotenv_defaults


def _stdin_is_interactive() -> bool:
    return sys.stdin.isatty()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"sayso {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="バージョンを表示して終了する",
    ),
) -> None:
    """AmiVoice で文字起こしし、信頼度の低い区間を確認して確定する。"""
    _load_env_fn()


def _console() -> Console:
    return Console()


def _fail(console: Console, message: str) -> NoReturn:
    render_error(console, message)
    raise typer.Exit(code=1)


def _settings(*, create: bool = False) -> Settings:
    settings = Settings.from_env()
    if create:
        settings.state_dir.mkdir(parents=True, exist_ok=True)
    return settings


def _require_audio(console: Console, audio: Path) -> Path:
    path = audio.expanduser().resolve()
    if not path.is_file():
        _fail(console, f"音声ファイルが見つかりません: {audio}")
    return path


def _require_api_key(console: Console, *, no_input: bool = False) -> str:
    def fail(message: str) -> NoReturn:
        _fail(console, message)

    try:
        return require_api_key(
            no_input=no_input,
            is_interactive=_stdin_is_interactive,
            prompt_password=questionary.password,
            prompt_confirm=questionary.confirm,
            fail=fail,
        )
    except KeyboardInterrupt:
        raise typer.Abort() from None


@app.command(cls=JapaneseCommand)
def status() -> None:
    """API キー、閾値、保存先を表示する。"""

    settings = Settings.from_env()
    render_status(
        _console(),
        StatusView(
            amivoice_configured=bool(os.environ.get("AMIVOICE_API_KEY", "").strip()),
            confidence_threshold=settings.confidence_threshold,
            state_dir=settings.state_dir,
            locks_dir=settings.locks_dir,
            checkpoint_db=settings.checkpoint_db,
        ),
    )


@app.command(cls=JapaneseCommand)
def transcribe(
    audio: Annotated[Path, typer.Argument(help="文字起こしする音声ファイル")],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="確定テキストの出力先（省略時は標準出力）"),
    ] = None,
    mode: Annotated[
        EngineMode,
        typer.Option(
            "--mode",
            help="AmiVoice のエンジンモード",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = EngineMode.HYBRID,
    engine: Annotated[
        str | None,
        typer.Option(
            "--engine",
            help="エンジン名（省略時はモードの既定）",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = None,
    context: Annotated[
        Path | None,
        typer.Option("--context", help="用語抽出に使う UTF-8 のテキストファイル"),
    ] = None,
    term: Annotated[
        list[str] | None,
        typer.Option("--term", help="この音声で優先する表記（繰り返し指定できる）"),
    ] = None,
    threshold: Annotated[
        float | None,
        typer.Option("--threshold", help="この値未満のトークンを確認対象にする"),
    ] = None,
    thread_id: Annotated[
        str | None,
        typer.Option(
            "--thread-id",
            help="確認セッションの ID",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = None,
    lock: Annotated[
        bool,
        typer.Option(
            "--lock",
            help="音声の隣に *.sayso.lock.json も書く",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = False,
    lock_out: Annotated[
        Path | None,
        typer.Option(
            "--lock-out",
            help="ロックファイルの出力先",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = None,
    no_input: Annotated[
        bool,
        typer.Option(
            "--no-input",
            help="質問せず終了コード 2 で中断する",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = False,
) -> None:
    """音声を文字起こしし、信頼度の低い区間を確認して、確定したテキストを出力する。"""

    console = _console()
    audio_path = _require_audio(console, audio)
    api_key = _require_api_key(console, no_input=no_input)
    settings = _settings(create=True)
    voice_lock = _run_quarantine(
        console,
        audio_path=audio_path,
        api_key=api_key,
        settings=settings,
        mode=mode,
        engine=engine,
        context=context,
        term=term,
        threshold=threshold,
        thread_id=thread_id,
        no_input=no_input,
        origin_command="transcribe",
        transcribe_fn=_invoke_transcribe,
        asker_factory=_asker_factory,
        is_interactive=_stdin_is_interactive,
    )
    _save_state_lock(settings, voice_lock)
    explicit = _explicit_lock_path(audio_path, lock=lock, lock_out=lock_out)
    if explicit is not None:
        _save_explicit_lock(console, explicit, voice_lock)
    _emit_transcript(console, voice_lock.locked_transcript, out)


@app.command(cls=JapaneseCommand)
def lock(
    audio: Annotated[Path, typer.Argument(help="文字起こしする音声ファイル")],
    mode: Annotated[
        EngineMode,
        typer.Option(
            "--mode",
            help="AmiVoice のエンジンモード",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = EngineMode.HYBRID,
    engine: Annotated[
        str | None,
        typer.Option(
            "--engine",
            help="エンジン名（省略時はモードの既定）",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = None,
    context: Annotated[
        Path | None,
        typer.Option("--context", help="用語抽出に使う UTF-8 のテキストファイル"),
    ] = None,
    term: Annotated[
        list[str] | None,
        typer.Option("--term", help="この音声で優先する表記（繰り返し指定できる）"),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="ロックファイルの出力先"),
    ] = None,
    threshold: Annotated[
        float | None,
        typer.Option("--threshold", help="この値未満のトークンを確認対象にする"),
    ] = None,
    thread_id: Annotated[
        str | None,
        typer.Option(
            "--thread-id",
            help="確認セッションの ID",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = None,
    no_input: Annotated[
        bool,
        typer.Option(
            "--no-input",
            help="質問せず終了コード 2 で中断する",
            rich_help_panel=_DETAIL_PANEL,
        ),
    ] = False,
) -> None:
    """音声を文字起こしし、信頼度の低い区間を確認して、ロックファイルを書き出す。"""

    console = _console()
    audio_path = _require_audio(console, audio)
    api_key = _require_api_key(console, no_input=no_input)
    settings = _settings(create=True)
    voice_lock = _run_quarantine(
        console,
        audio_path=audio_path,
        api_key=api_key,
        settings=settings,
        mode=mode,
        engine=engine,
        context=context,
        term=term,
        threshold=threshold,
        thread_id=thread_id,
        no_input=no_input,
        origin_command="lock",
        transcribe_fn=_invoke_transcribe,
        asker_factory=_asker_factory,
        is_interactive=_stdin_is_interactive,
    )
    _save_state_lock(settings, voice_lock)
    destination = out if out is not None else audio_path.with_suffix(".sayso.lock.json")
    _write_lock(console, destination, voice_lock)


@app.command(cls=JapaneseCommand)
def resume(
    thread_id: Annotated[
        str | None,
        typer.Argument(help="中断中の確認セッション ID（省略時は最新の 1 件）"),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="transcribe では確定テキスト、lock ではロックファイルの出力先",
        ),
    ] = None,
    lock: Annotated[
        bool,
        typer.Option(
            "--lock",
            help="transcribe の再開時、音声の隣に *.sayso.lock.json も書く",
        ),
    ] = False,
    lock_out: Annotated[
        Path | None,
        typer.Option("--lock-out", help="ロックファイルの出力先"),
    ] = None,
) -> None:
    """中断した確認を、保存済みの状態から再開する。"""

    console = _console()
    settings = _settings(create=True)
    store = _open_dictionary(settings)
    with open_checkpointer(settings.checkpoint_db) as checkpointer:
        graph = build_quarantine_graph(
            checkpointer=checkpointer,
            on_confirm_term=lambda word: _save_confirmed(store, word),
        )
        chosen_thread = _pick_pending_thread(
            console,
            graph,
            settings.checkpoint_db,
            thread_id,
            is_interactive=_stdin_is_interactive,
        )
        origin = quarantine_origin(graph, chosen_thread)
        voice_lock = _finish_quarantine(
            graph,
            thread_id=chosen_thread,
            turn=None,
            console=console,
            store=store,
            no_input=False,
            asker_factory=_asker_factory,
            is_interactive=_stdin_is_interactive,
        )
    _save_state_lock(settings, voice_lock)
    if origin == "lock":
        destination = out if out is not None else lock_out
        if destination is None:
            destination = Path(voice_lock.audio_path).with_suffix(".sayso.lock.json")
        _write_lock(console, destination, voice_lock)
        return
    explicit = _explicit_lock_path(
        Path(voice_lock.audio_path),
        lock=lock,
        lock_out=lock_out,
    )
    if explicit is not None:
        _save_explicit_lock(console, explicit, voice_lock)
    _emit_transcript(console, voice_lock.locked_transcript, out)


@app.command(cls=JapaneseCommand)
def verify(
    lock_file: Annotated[
        Path | None,
        typer.Argument(
            help=(
                "検証するロックファイル（カレントディレクトリ、"
                "次に SAYSO_STATE_DIR/locks の新しいファイル）"
            ),
        ),
    ] = None,
    audio: Annotated[
        Path | None,
        typer.Option("--audio", help="照合する音声ファイル（省略時はロックファイル内のパス）"),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="保留したトークンを検証失敗にする"),
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="結果を JSON で出力する")] = False,
) -> None:
    """ロックファイルの音声ハッシュと、未解決トークンがないことを確認する。"""

    console = _console()
    settings = _settings()
    target = _resolve_lock_file(console, lock_file, settings)
    try:
        voice_lock = load_voice_lock(target)
    except (OSError, ValidationError, UnicodeError) as exc:
        _fail(console, f"ロックファイルを読めませんでした: {type(exc).__name__}")
    result = verify_voice_lock(
        voice_lock,
        lock_path=target,
        audio_path=audio,
        strict_ignored=strict,
    )
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        render_verify_result(console, result)
    if not result.ok:
        raise typer.Exit(code=1)


@terms_app.command("list", cls=JapaneseCommand)
def terms_list() -> None:
    """ローカル辞書の用語を一覧する。"""

    console = _console()
    words = _open_dictionary(_settings(create=True)).load()
    if not words:
        console.print("辞書は空です", markup=False)
        return
    table = Table(box=None, padding=(0, 2))
    table.add_column("表記", style="bold")
    table.add_column("読み")
    for word in words:
        table.add_row(word.written, word.spoken or "")
    console.print(table)


@terms_app.command("add", cls=JapaneseCommand)
def terms_add(
    written: Annotated[str, typer.Argument(help="辞書に追加する表記")],
    spoken: Annotated[
        str | None,
        typer.Option("--spoken", help="カタカナの読み（省略時は自動生成）"),
    ] = None,
) -> None:
    """ローカル辞書に用語を追加する。"""

    console = _console()
    if not written.strip():
        _fail(console, "表記が空です。")
    word = _dictionary_word(written, spoken)
    _open_dictionary(_settings(create=True)).save_term(word)
    console.print(f"登録しました: {word.written} ({word.spoken})", markup=False)


@terms_app.command("remove", cls=JapaneseCommand)
def terms_remove(
    written: Annotated[str, typer.Argument(help="辞書から削除する表記")],
) -> None:
    """ローカル辞書から用語を削除する。"""

    console = _console()
    removed = _open_dictionary(_settings(create=True)).remove_term(written)
    if not removed:
        _fail(console, f"辞書にありません: {written}")
    console.print(f"削除しました: {written}", markup=False)


@terms_app.command("clear", cls=JapaneseCommand)
def terms_clear() -> None:
    """ローカル辞書を空にする。"""

    console = _console()
    _open_dictionary(_settings(create=True)).clear()
    console.print("辞書を空にしました", markup=False)
