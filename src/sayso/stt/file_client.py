"""Recognize audio files with the official AmiVoice SDK.

Files up to 16 MiB use synchronous HTTP. Larger files, up to 2 GiB, use Async HTTP v2.
`.wav`, `.mp3`, `.ogg`, and `.flac` are sent as-is. Other formats are converted to
16 kHz mono WAV.
"""

import tempfile
import time
import wave
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import av
from amivoice import (
    AmiVoiceAsyncClient,
    AmiVoiceClient,
    AsyncHttpApiError,
    AsyncJobSnapshot,
    ConnectionFailedError,
    RecognitionSettings,
)
from amivoice import ProfileWord as SdkProfileWord
from amivoice._async_http_transport import AsyncHttpTransport
from amivoice._http_recognition import HttpRecognitionTransport

from sayso.progress import ProgressCallback, ProgressUpdate, emit_progress
from sayso.stt.auth import redact_secrets
from sayso.stt.errors import AmiVoiceAuthError, AmiVoiceError, AmiVoiceProtocolError
from sayso.stt.models import EngineMode, FinalEvent, ProfileWord
from sayso.stt.parse import final_event_from_sdk_result
from sayso.stt.profile_words import select_sdk_profile_words

_SYNC_MAX_BYTES = 16_777_215
_ASYNC_MAX_BYTES = 2_147_483_647
_DIRECT_SUFFIXES = frozenset({".wav", ".mp3", ".ogg", ".flac"})
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_TRANSIENT_RETRIES = 3
_RETRY_BACKOFF_SECONDS = 1.0


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def transcribe_audio_file(
    audio_path: Path,
    *,
    api_key: str,
    engine_name: str,
    mode: EngineMode,
    profile_words: list[ProfileWord] | None = None,
    max_words: int = 50,
    logging_opt_out: bool = True,
    http_transport: HttpRecognitionTransport | None = None,
    async_transport: AsyncHttpTransport | None = None,
    poll_interval: float = 5.0,
    async_timeout: float | None = None,
    on_progress: ProgressCallback | None = None,
) -> FinalEvent:
    """Recognize an audio file and return the final event."""

    if not audio_path.is_file():
        raise AmiVoiceError(f"音声ファイルが見つかりません: {audio_path}")
    if not api_key.strip():
        raise AmiVoiceAuthError("AMIVOICE_API_KEY が空です")

    with _audio_source(audio_path, on_progress) as source:
        size = source.stat().st_size
        if not 1 <= size <= _ASYNC_MAX_BYTES:
            raise AmiVoiceError(
                f"音声ファイルのサイズは 1〜{_ASYNC_MAX_BYTES} バイトである必要があります: {size}"
            )
        sdk_words, _kept = select_sdk_profile_words(
            profile_words or [],
            mode,
            max_words=max_words,
        )
        try:
            if size <= _SYNC_MAX_BYTES:
                return _transcribe_sync(
                    source,
                    api_key=api_key,
                    engine_name=engine_name,
                    sdk_words=sdk_words,
                    logging_opt_out=logging_opt_out,
                    http_transport=http_transport,
                    on_progress=on_progress,
                )
            return _transcribe_async(
                source,
                api_key=api_key,
                engine_name=engine_name,
                sdk_words=sdk_words,
                logging_opt_out=logging_opt_out,
                async_transport=async_transport,
                poll_interval=poll_interval,
                async_timeout=async_timeout,
                on_progress=on_progress,
            )
        except Exception as exc:
            raise AmiVoiceProtocolError(redact_secrets(str(exc), [api_key])) from exc


def _transcribe_sync(
    source: Path,
    *,
    api_key: str,
    engine_name: str,
    sdk_words: list[SdkProfileWord],
    logging_opt_out: bool,
    http_transport: HttpRecognitionTransport | None,
    on_progress: ProgressCallback | None,
) -> FinalEvent:
    emit_progress(
        on_progress,
        ProgressUpdate(stage="transcribe", label="AmiVoice で文字起こし中..."),
    )
    client = AmiVoiceClient(
        api_key=api_key,
        settings=RecognitionSettings(
            grammar_file_names=engine_name,
            profile_words=sdk_words or None,
            logging_opt_out=logging_opt_out,
        ),
        hrp_transport=http_transport,
    )
    return final_event_from_sdk_result(client.transcribe(source))


def _transcribe_async(
    source: Path,
    *,
    api_key: str,
    engine_name: str,
    sdk_words: list[SdkProfileWord],
    logging_opt_out: bool,
    async_transport: AsyncHttpTransport | None,
    poll_interval: float,
    async_timeout: float | None,
    on_progress: ProgressCallback | None,
) -> FinalEvent:
    emit_progress(
        on_progress,
        ProgressUpdate(stage="transcribe", label="AmiVoice で文字起こし中..."),
    )
    client = AmiVoiceAsyncClient(
        api_key=api_key,
        settings=RecognitionSettings(
            grammar_file_names=engine_name,
            profile_words=sdk_words or None,
            logging_opt_out=logging_opt_out,
            compatible_with_sync=True,
        ),
        transport=async_transport,
    )
    submission = client.submit(source)
    deadline = None if async_timeout is None else time.monotonic() + async_timeout
    while True:
        snapshot = _get_job(client, submission.session_id, deadline)
        emit_progress(
            on_progress,
            ProgressUpdate(
                stage="transcribe",
                label=f"AmiVoice 非同期ジョブ ({snapshot.status})...",
            ),
        )
        recognition = snapshot.recognition
        if snapshot.status == "completed" and recognition is not None:
            if snapshot.is_error or recognition.is_error:
                raise AmiVoiceError(_job_failure_message(snapshot))
            return final_event_from_sdk_result(recognition)
        if snapshot.is_terminal:
            raise AmiVoiceError(snapshot.error_message or "AmiVoice の非同期認識に失敗しました")
        _pause(poll_interval, deadline)


def _get_job(
    client: AmiVoiceAsyncClient,
    session_id: str,
    deadline: float | None,
) -> AsyncJobSnapshot:
    delay = _RETRY_BACKOFF_SECONDS
    last_error: Exception | None = None
    for attempt in range(_MAX_TRANSIENT_RETRIES + 1):
        _raise_if_timed_out(deadline)
        try:
            return client.get_job(session_id)
        except ConnectionFailedError as exc:
            last_error = exc
        except AsyncHttpApiError as exc:
            if exc.status_code not in _TRANSIENT_STATUSES:
                raise
            last_error = exc
        if attempt == _MAX_TRANSIENT_RETRIES:
            if last_error is None:
                raise AmiVoiceError("AmiVoice の非同期ジョブ状態の取得に失敗しました")
            raise last_error
        _pause(delay, deadline)
        delay = min(delay * 2, 30.0)
    raise AmiVoiceError("AmiVoice の非同期ジョブ状態の取得に失敗しました")


def _job_failure_message(snapshot: AsyncJobSnapshot) -> str:
    if snapshot.error_message:
        return snapshot.error_message
    recognition = snapshot.recognition
    if recognition is None:
        return "AmiVoice の非同期認識に失敗しました"
    message = recognition.data.get("message")
    if isinstance(message, str) and message:
        return message
    code = recognition.data.get("code")
    if isinstance(code, str) and code:
        return code
    return "AmiVoice の非同期認識に失敗しました"


def _raise_if_timed_out(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise AmiVoiceError("AmiVoice の非同期認識がタイムアウトしました")


def _pause(seconds: float, deadline: float | None) -> None:
    if deadline is None:
        _sleep(seconds)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AmiVoiceError("AmiVoice の非同期認識がタイムアウトしました")
    _sleep(min(seconds, remaining))
    _raise_if_timed_out(deadline)


def _convert_to_wav(audio_path: Path, destination: Path) -> None:
    try:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        with av.open(str(audio_path), mode="r") as container:
            if not container.streams.audio:
                raise AmiVoiceError("音声ストリームが含まれていません")
            with wave.open(str(destination), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                # Plane buffers include FFmpeg alignment padding past the real samples.
                for frame in container.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        wav_file.writeframesraw(
                            memoryview(resampled.planes[0])[: resampled.samples * 2]
                        )
                for resampled in resampler.resample(None):
                    wav_file.writeframesraw(
                        memoryview(resampled.planes[0])[: resampled.samples * 2]
                    )
    except AmiVoiceError:
        raise
    except Exception as exc:
        raise AmiVoiceError(f"WAV への変換に失敗しました: {exc}") from exc


@contextmanager
def _audio_source(
    audio_path: Path,
    on_progress: ProgressCallback | None,
) -> Generator[Path]:
    if audio_path.suffix.casefold() in _DIRECT_SUFFIXES:
        yield audio_path
        return

    emit_progress(
        on_progress,
        ProgressUpdate(stage="convert", label="音声を WAV に変換中..."),
    )
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / "audio.wav"
        _convert_to_wav(audio_path, destination)
        yield destination
