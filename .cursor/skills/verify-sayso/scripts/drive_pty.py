#!/usr/bin/env python3
"""Drive the sayso CLI inside an isolated PTY and capture transcripts and exit codes."""

from __future__ import annotations

import argparse
import codecs
import importlib
import json
import os
import pty
import re
import select
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
_DEFAULT_UNSET = ("PYTHONPATH", "NO_COLOR", "FORCE_COLOR", "CLICOLOR", "CLICOLOR_FORCE")


@dataclass(frozen=True)
class Step:
    wait_for: str
    send: str


def _decode_escapes(raw: str) -> str:
    return codecs.decode(raw, "unicode_escape")


def _parse_step(spec: str) -> Step:
    wait_for = ""
    send = ""
    parts = spec.split(",", 1)
    for part in parts:
        if part.startswith("wait="):
            wait_for = part[5:]
        elif part.startswith("send="):
            send = _decode_escapes(part[5:])
        else:
            raise ValueError(f"Invalid --step segment {part!r}; expected wait=...[,send=...]")
    if not wait_for:
        raise ValueError(f"Step missing wait=...: {spec!r}")
    return Step(wait_for=wait_for, send=send)


def _strip_ansi(text: str) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    return cleaned.replace("\r\n", "\n")


def _build_env(
    extra_env: list[str],
    unset_keys: list[str],
    *,
    stt_fixture: Path | None,
    keep_dotenv: bool,
) -> dict[str, str]:
    env = os.environ.copy()
    for key in (*_DEFAULT_UNSET, *unset_keys):
        env.pop(key, None)
    if env.get("TERM") in (None, "", "dumb"):
        env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    for item in extra_env:
        if "=" not in item:
            raise ValueError(f"Invalid --env {item!r}; expected KEY=VALUE")
        key, value = item.split("=", 1)
        env[key] = value
    if stt_fixture is not None:
        env["SAYSO_VERIFY_FIXTURE"] = str(stt_fixture.resolve())
        if not keep_dotenv:
            env["SAYSO_VERIFY_SKIP_DOTENV"] = "1"
    return env


def _build_command(
    sayso_bin: Path,
    args: list[str],
    *,
    stt_fixture: Path | None,
) -> list[str]:
    if stt_fixture is None:
        return [str(sayso_bin), *args]
    python_bin = sayso_bin.parent / "python"
    return [str(python_bin), str(Path(__file__).resolve()), "--_inner-runner", *args]


def _run_inner_runner(args: list[str]) -> int:
    fixture_path = Path(os.environ["SAYSO_VERIFY_FIXTURE"])
    payload = cast(dict[str, object], json.loads(fixture_path.read_text(encoding="utf-8")))
    cli_app = importlib.import_module("sayso.cli.app")
    models = importlib.import_module("sayso.stt.models")

    if os.environ.get("SAYSO_VERIFY_SKIP_DOTENV") == "1":
        cli_app._load_env_fn = lambda: []

    raw_tokens = cast(list[dict[str, object]], payload.get("tokens") or [])
    tokens = [models.TranscriptToken.model_validate(item) for item in raw_tokens]
    text = str(payload.get("text") or "".join(token.written for token in tokens))
    event = models.FinalEvent(text=text, tokens=tokens)

    def _stub_transcribe(audio_path: Path, **kwargs: object) -> object:
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        return event

    cli_app._transcribe_fn = _stub_transcribe
    sys.argv = ["sayso", *args]
    try:
        cli_app.app()
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 0
    return 0


def _drive(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    steps: list[Step],
    timeout_s: float,
) -> tuple[int, str]:
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        close_fds=True,
    )
    os.close(slave_fd)

    raw = bytearray()
    step_idx = 0
    scan_from = 0
    deadline = time.monotonic() + timeout_s
    timed_out = False

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([master_fd], [], [], min(0.2, remaining))
            if ready:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                raw.extend(chunk)

                while step_idx < len(steps):
                    plain = _strip_ansi(raw.decode("utf-8", errors="replace"))
                    found_at = plain.find(steps[step_idx].wait_for, scan_from)
                    if found_at < 0:
                        break
                    scan_from = found_at + len(steps[step_idx].wait_for)
                    if steps[step_idx].send:
                        time.sleep(0.05)
                        os.write(master_fd, steps[step_idx].send.encode("utf-8"))
                    step_idx += 1
            elif proc.poll() is not None:
                break
    finally:
        if timed_out and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        exit_code = proc.wait()
        os.close(master_fd)

    text = raw.decode("utf-8", errors="replace")
    if timed_out:
        raise TimeoutError(
            f"Timed out after {timeout_s}s waiting at step {step_idx}/{len(steps)} "
            f"(last output:\n{_strip_ansi(text)[-600:]})"
        )
    if step_idx < len(steps):
        raise AssertionError(
            f"Process exited ({exit_code}) before step {step_idx} "
            f"({steps[step_idx].wait_for!r}) appeared.\n{_strip_ansi(text)}"
        )
    return exit_code, text


def main() -> int:
    if "--_inner-runner" in sys.argv:
        idx = sys.argv.index("--_inner-runner")
        return _run_inner_runner(sys.argv[idx + 1 :])

    parser = argparse.ArgumentParser(description="Drive sayso CLI in a PTY.")
    parser.add_argument("--sayso-bin", required=True, type=Path, help="Path to .venv/bin/sayso")
    parser.add_argument("--cwd", type=Path, default=Path.cwd(), help="Working directory")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env var")
    parser.add_argument("--unset", action="append", default=[], help="Env var name to unset")
    parser.add_argument(
        "--step",
        action="append",
        default=[],
        help="Deterministic interaction step: wait=<substring>,send=<escaped-keys>",
    )
    parser.add_argument("--stt-fixture", type=Path, default=None, help="Offline STT JSON fixture")
    parser.add_argument(
        "--keep-dotenv",
        action="store_true",
        help="Allow .env loading even when --stt-fixture is used",
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout in seconds")
    parser.add_argument("--transcript", type=Path, default=None, help="Save raw ANSI transcript")
    parser.add_argument(
        "--plain-transcript", type=Path, default=None, help="Save plain text transcript"
    )
    parser.add_argument("--result-json", type=Path, default=None, help="Save structured run JSON")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments after -- for sayso")
    parsed = parser.parse_args()

    cli_args = list(parsed.args)
    if cli_args and cli_args[0] == "--":
        cli_args = cli_args[1:]

    steps = [_parse_step(item) for item in parsed.step]
    env = _build_env(
        parsed.env,
        parsed.unset,
        stt_fixture=parsed.stt_fixture,
        keep_dotenv=parsed.keep_dotenv,
    )
    cmd = _build_command(parsed.sayso_bin.resolve(), cli_args, stt_fixture=parsed.stt_fixture)
    exit_code, raw_text = _drive(
        cmd,
        cwd=parsed.cwd.resolve(),
        env=env,
        steps=steps,
        timeout_s=parsed.timeout,
    )
    plain_text = _strip_ansi(raw_text)

    if parsed.transcript is not None:
        parsed.transcript.parent.mkdir(parents=True, exist_ok=True)
        parsed.transcript.write_text(raw_text, encoding="utf-8")
    if parsed.plain_transcript is not None:
        parsed.plain_transcript.parent.mkdir(parents=True, exist_ok=True)
        parsed.plain_transcript.write_text(plain_text, encoding="utf-8")
    if parsed.result_json is not None:
        parsed.result_json.parent.mkdir(parents=True, exist_ok=True)
        parsed.result_json.write_text(
            json.dumps(
                {
                    "command": ["sayso", *cli_args],
                    "exit_code": exit_code,
                    "cwd": str(parsed.cwd.resolve()),
                    "stt_fixture": str(parsed.stt_fixture) if parsed.stt_fixture else None,
                    "transcript": str(parsed.transcript) if parsed.transcript else None,
                    "plain_transcript": (
                        str(parsed.plain_transcript) if parsed.plain_transcript else None
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    sys.stdout.write(plain_text)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
