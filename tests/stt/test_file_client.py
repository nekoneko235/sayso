import array
import io
import json
import math
import os
import urllib.parse
import wave
from pathlib import Path

import av
import pytest
from amivoice import AmiVoiceError as SdkAmiVoiceError

from sayso.progress import ProgressUpdate
from sayso.stt import (
    AmiVoiceAuthError,
    AmiVoiceError,
    AmiVoiceProtocolError,
    EngineMode,
    ProfileWord,
    transcribe_audio_file,
)
from sayso.stt import file_client as file_client_module

_API_KEY = "secret-key"
_RESULT = json.dumps(
    {
        "results": [
            {
                "tokens": [
                    {
                        "written": "LangGraph",
                        "confidence": 0.81,
                        "spoken": "らんぐぐらふ",
                    },
                    {"written": "..."},
                    {"written": "。", "confidence": 1.0},
                ],
                "text": "LangGraph。",
            }
        ],
        "text": "LangGraph。",
        "code": "",
        "message": "",
    },
    ensure_ascii=False,
).encode()


class RecordingTransport:
    def __init__(self, response: bytes = _RESULT) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, str], bytes]] = []

    def request(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        params: object,
    ) -> tuple[int, bytes]:
        self.calls.append((url, headers, body))
        return 200, self.response


class RecordingAsyncTransport:
    def __init__(self, responses: list[tuple[int, bytes]]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []
        self.posted = b""

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: object,
        params: object,
        *,
        deadline: float | None = None,
    ) -> tuple[int, bytes]:
        self.calls.append((method, url))
        if body is not None:
            chunks = getattr(body, "chunks", None)
            if callable(chunks):
                self.posted = b"".join(chunks())
        if not self.responses:
            raise RuntimeError(f"unexpected {method} {url}")
        return self.responses.pop(0)


class RaisingTransport:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def request(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        params: object,
    ) -> tuple[int, bytes]:
        raise self.exc


def test_wav_submission_sends_profile_words_and_parses_tokens(tmp_path: Path) -> None:
    audio = tmp_path / "sample.WAV"
    payload = b"RIFFpayload"
    audio.write_bytes(payload)
    transport = RecordingTransport()

    event = transcribe_audio_file(
        audio,
        api_key=_API_KEY,
        engine_name="-a2-ja-general",
        mode=EngineMode.E2E,
        profile_words=[
            ProfileWord(written="Lang Graph", alternative_written="ランググラフ", biasing=0.8)
        ],
        http_transport=transport,
    )

    assert len(transport.calls) == 1
    url, headers, body = transport.calls[0]
    assert "nolog/recognize" in url
    assert headers["Authorization"] == f"Bearer {_API_KEY}"
    decoded = urllib.parse.unquote(body.decode("utf-8"))
    assert "grammarFileNames=-a2-ja-general" in decoded
    assert "profileWords=Lang_Graph ランググラフ 0.8" in decoded
    assert payload in body
    assert event.text == "LangGraph。"
    assert event.accepted
    assert len(event.tokens) == 2
    assert event.tokens[0].written == "LangGraph"
    assert event.tokens[0].confidence == pytest.approx(0.81)
    assert event.tokens[0].spoken == "らんぐぐらふ"
    assert event.tokens[1].written == "。"
    assert event.tokens[1].spoken is None


@pytest.mark.parametrize(
    "exc",
    [SdkAmiVoiceError(f"leaked {_API_KEY}"), RuntimeError(f"leaked {_API_KEY}")],
)
def test_recognition_errors_redact_the_api_key(tmp_path: Path, exc: Exception) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    with pytest.raises(AmiVoiceProtocolError) as raised:
        transcribe_audio_file(
            audio,
            api_key=_API_KEY,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            http_transport=RaisingTransport(exc),
        )

    message = str(raised.value)
    assert _API_KEY not in message
    assert "<redacted>" in message
    assert "leaked" in message


def test_missing_file_raises_before_http(tmp_path: Path) -> None:
    transport = RecordingTransport()

    with pytest.raises(AmiVoiceError) as raised:
        transcribe_audio_file(
            tmp_path / "missing.wav",
            api_key=_API_KEY,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            http_transport=transport,
        )

    assert type(raised.value) is AmiVoiceError
    assert transport.calls == []


def test_blank_api_key_is_an_auth_error(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    with pytest.raises(AmiVoiceAuthError):
        transcribe_audio_file(
            audio,
            api_key="  ",
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
        )


@pytest.mark.parametrize("size", [0, 2_147_483_648])
def test_rejects_audio_outside_byte_limits(tmp_path: Path, size: int) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"")
    if size:
        os.truncate(audio, size)
    transport = RecordingTransport()

    with pytest.raises(AmiVoiceError) as raised:
        transcribe_audio_file(
            audio,
            api_key=_API_KEY,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            http_transport=transport,
            async_transport=RecordingAsyncTransport([]),
        )

    assert type(raised.value) is AmiVoiceError
    assert transport.calls == []


def _write_stereo_m4a(path: Path) -> None:
    rate = 48000
    frame_samples = 1024
    total = frame_samples * 4
    pcm = array.array("h")
    for index in range(total):
        left = int(12000 * math.sin(2 * math.pi * 440 * index / rate))
        right = int(4000 * math.sin(2 * math.pi * 880 * index / rate))
        pcm.append(left)
        pcm.append(right)
    raw = pcm.tobytes()
    bytes_per_frame = frame_samples * 4
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("aac", rate=rate)
        stream.cctx.layout = "stereo"
        for offset in range(0, len(raw), bytes_per_frame):
            frame = av.AudioFrame(format="s16", layout="stereo", samples=frame_samples)
            frame.sample_rate = rate
            frame.planes[0].update(raw[offset : offset + bytes_per_frame])
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def _write_video_only(path: Path) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=1)
        stream.cctx.width = 16
        stream.cctx.height = 16
        stream.cctx.pix_fmt = "yuv420p"
        frame = av.VideoFrame(16, 16, "yuv420p")
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def _embedded_wav(body: bytes) -> bytes:
    start = body.find(b"RIFF")
    assert start >= 0
    size = int.from_bytes(body[start + 4 : start + 8], "little")
    return body[start : start + 8 + size]


def test_m4a_is_converted_to_16k_mono_wav_before_submit(tmp_path: Path) -> None:
    audio = tmp_path / "clip.m4a"
    _write_stereo_m4a(audio)
    original = audio.read_bytes()
    transport = RecordingTransport()
    updates: list[ProgressUpdate] = []

    event = transcribe_audio_file(
        audio,
        api_key=_API_KEY,
        engine_name="-a2-ja-general",
        mode=EngineMode.E2E,
        http_transport=transport,
        on_progress=updates.append,
    )

    assert event.text == "LangGraph。"
    assert updates == [
        ProgressUpdate(stage="convert", label="音声を WAV に変換中..."),
        ProgressUpdate(stage="transcribe", label="AmiVoice で文字起こし中..."),
    ]
    body = transport.calls[0][2]
    assert original not in body
    with wave.open(io.BytesIO(_embedded_wav(body)), "rb") as wav_file:
        frames = wav_file.readframes(wav_file.getnframes())
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 16000
        assert wav_file.getnframes() > 0
    assert any(frames)


def test_invalid_audio_raises(tmp_path: Path) -> None:
    audio = tmp_path / "clip.m4a"
    audio.write_bytes(b"not a real audio file")
    transport = RecordingTransport()
    updates: list[ProgressUpdate] = []

    with pytest.raises(AmiVoiceError) as raised:
        transcribe_audio_file(
            audio,
            api_key=_API_KEY,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            http_transport=transport,
            on_progress=updates.append,
        )

    assert type(raised.value) is AmiVoiceError
    assert str(raised.value).startswith("WAV への変換に失敗しました:")
    assert transport.calls == []
    assert updates == [ProgressUpdate(stage="convert", label="音声を WAV に変換中...")]


def test_container_without_audio_stream_raises(tmp_path: Path) -> None:
    audio = tmp_path / "clip.m4a"
    _write_video_only(audio)
    transport = RecordingTransport()

    with pytest.raises(AmiVoiceError) as raised:
        transcribe_audio_file(
            audio,
            api_key=_API_KEY,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            http_transport=transport,
        )

    assert type(raised.value) is AmiVoiceError
    assert str(raised.value) == "音声ストリームが含まれていません"
    assert transport.calls == []


def _submission() -> bytes:
    return json.dumps({"sessionid": "job-1"}).encode()


def _job(status: str, **extra: object) -> bytes:
    payload = {"session_id": "job-1", "status": status, **extra}
    return json.dumps(payload, ensure_ascii=False).encode()


def _completed_body() -> bytes:
    return _job(
        "completed",
        text="今日は晴れです",
        code="",
        message="",
        results=[
            {
                "text": "今日は",
                "tokens": [{"written": "今日は", "confidence": 0.9, "spoken": "キョウハ"}],
            },
            {
                "text": "晴れ",
                "tokens": [
                    {"written": "..."},
                    {"written": "晴れ", "confidence": 0.8, "spoken": "ハレ"},
                ],
            },
        ],
    )


def _large_wav(tmp_path: Path) -> Path:
    audio = tmp_path / "long.wav"
    audio.write_bytes(b"")
    os.truncate(audio, 16_777_216)
    return audio


def _instant_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        if len(slept) > 8:
            raise RuntimeError("polled too many times")

    monkeypatch.setattr(file_client_module, "_sleep", sleep)
    return slept


@pytest.mark.parametrize("suffix", [".mp3", ".ogg", ".flac", ".MP3"])
def test_direct_formats_are_submitted_unchanged(tmp_path: Path, suffix: str) -> None:
    audio = tmp_path / f"clip{suffix}"
    payload = b"DIRECT-AUDIO"
    audio.write_bytes(payload)
    transport = RecordingTransport()
    updates: list[ProgressUpdate] = []

    event = transcribe_audio_file(
        audio,
        api_key=_API_KEY,
        engine_name="-a2-ja-general",
        mode=EngineMode.E2E,
        http_transport=transport,
        on_progress=updates.append,
    )

    assert event.text == "LangGraph。"
    assert transport.calls[0][2].count(payload) == 1
    assert updates == [ProgressUpdate(stage="transcribe", label="AmiVoice で文字起こし中...")]


def test_large_audio_uses_async_job_and_keeps_every_utterance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _large_wav(tmp_path)
    sync = RecordingTransport()
    async_transport = RecordingAsyncTransport(
        [
            (200, _submission()),
            (429, b"slow down"),
            (200, _job("queued")),
            (200, _job("processing")),
            (200, _completed_body()),
        ]
    )
    updates: list[ProgressUpdate] = []
    slept = _instant_sleep(monkeypatch)

    event = transcribe_audio_file(
        audio,
        api_key=_API_KEY,
        engine_name="-a2-ja-general",
        mode=EngineMode.E2E,
        profile_words=[
            ProfileWord(written="LangGraph", alternative_written="ランググラフ", biasing=0.8)
        ],
        http_transport=sync,
        async_transport=async_transport,
        poll_interval=5.0,
        on_progress=updates.append,
    )

    assert sync.calls == []
    methods = [method for method, _url in async_transport.calls]
    assert methods == ["POST", "GET", "GET", "GET", "GET"]
    assert b"compatibleWithSync=True" in async_transport.posted
    assert b"grammarFileNames=-a2-ja-general" in async_transport.posted
    assert event.text == "今日は晴れです"
    assert [token.written for token in event.tokens] == ["今日は", "晴れ"]
    assert [item.label for item in updates] == [
        "AmiVoice で文字起こし中...",
        "AmiVoice 非同期ジョブ (queued)...",
        "AmiVoice 非同期ジョブ (processing)...",
        "AmiVoice 非同期ジョブ (completed)...",
    ]
    assert slept
    assert _API_KEY not in event.text


def test_async_recognition_errors_redact_the_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _large_wav(tmp_path)
    async_transport = RecordingAsyncTransport(
        [
            (200, _submission()),
            (
                200,
                _job(
                    "completed",
                    text="",
                    code="o",
                    message=f"rejected {_API_KEY}",
                    results=[],
                ),
            ),
        ]
    )
    _instant_sleep(monkeypatch)

    with pytest.raises(AmiVoiceProtocolError) as raised:
        transcribe_audio_file(
            audio,
            api_key=_API_KEY,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            async_transport=async_transport,
        )

    message = str(raised.value)
    assert _API_KEY not in message
    assert "<redacted>" in message
    assert "rejected" in message


def test_async_poll_stops_at_the_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = _large_wav(tmp_path)
    clock = {"now": 0.0}

    def monotonic() -> float:
        return clock["now"]

    def sleep(seconds: float) -> None:
        clock["now"] += seconds
        if clock["now"] > 30:
            raise RuntimeError("polled too many times")

    monkeypatch.setattr(file_client_module.time, "monotonic", monotonic)
    monkeypatch.setattr(file_client_module, "_sleep", sleep)
    async_transport = RecordingAsyncTransport([(200, _submission()), (200, _job("queued"))])

    with pytest.raises(AmiVoiceProtocolError) as raised:
        transcribe_audio_file(
            audio,
            api_key=_API_KEY,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            async_transport=async_transport,
            poll_interval=5.0,
            async_timeout=1.0,
        )

    assert "AmiVoice の非同期認識がタイムアウトしました" in str(raised.value)
    assert [method for method, _url in async_transport.calls] == ["POST", "GET"]
    assert clock["now"] == pytest.approx(1.0)
