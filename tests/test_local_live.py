"""Local hands-free Live backend (`local-live:*`): VAD + local STT + delegated planner."""

from __future__ import annotations

import asyncio
import math
import struct
from types import SimpleNamespace

import pytest

from freefall.audio import local_speech
from freefall.audio.utterance import is_stop
from freefall.config import Config
from freefall.live import make_backend
from freefall.live.local import LocalCascadeBackend, is_phantom_utterance, pick_stt_spec
from freefall.providers.base import ProviderError
from freefall.safety import egress


def _tone(seconds: float, rate: int = 24_000, amp: int = 12_000) -> bytes:
    n = int(seconds * rate)
    return struct.pack(f"<{n}h", *(int(amp * math.sin(2 * math.pi * 440 * i / rate)) for i in range(n)))


def _silence(seconds: float, rate: int = 24_000) -> bytes:
    return b"\x00\x00" * int(seconds * rate)


def test_pick_stt_spec_english_primary_and_vietnamese_uses_whisper(monkeypatch):
    installed = {"parakeet:v3", "whisper:turbo"}
    monkeypatch.setattr(local_speech, "problem", lambda s: None if s in installed else f"{s} missing")

    # English / auto prefers fast Parakeet v3 first.
    assert pick_stt_spec("auto", Config(stt="openai:gpt-4o-mini-transcribe", stt_language="")) == "parakeet:v3"
    assert pick_stt_spec("auto", Config(stt="openai:gpt-4o-mini-transcribe", stt_language="en")) == "parakeet:v3"

    # Vietnamese prefers Whisper Turbo (Parakeet does not support Vietnamese).
    assert pick_stt_spec("auto", Config(stt="openai:gpt-4o-mini-transcribe", stt_language="vi")) == "whisper:turbo"

    # User's explicit local STT choice is honored.
    assert pick_stt_spec("auto", Config(stt="whisper:turbo", stt_language="")) == "whisper:turbo"
    assert pick_stt_spec("whisper:turbo", Config(stt="parakeet:v3")) == "whisper:turbo"

    # Vietnamese without Whisper fails with a clear hint instead of picking Parakeet.
    installed.remove("whisper:turbo")
    with pytest.raises(ProviderError, match="Whisper Turbo"):
        pick_stt_spec("auto", Config(stt="openai:gpt-4o-mini-transcribe", stt_language="vi"))


def test_vietnamese_stop_words():
    assert is_stop("dừng")
    assert is_stop("Dừng lại!")
    assert is_stop("hủy bỏ")
    assert not is_stop("dừng hẹn giờ trên safari")


def test_local_live_egress_and_factory():
    cfg = Config(provider="chatgpt:")
    assert egress.is_local("live provider", "local-live:auto", cfg)
    backend = make_backend("local-live:auto", cfg)
    assert isinstance(backend, LocalCascadeBackend)


def test_phantom_whisper_hallucinations_dropped_but_real_commands_kept():
    for phantom in ("you", "You.", "Thank you.", "Thanks for watching!", "Oh, uh...", ""):
        assert is_phantom_utterance(phantom), phantom
    for real in ("stop", "dừng", "click", "scroll down", "open Gmail", "could you check my email"):
        assert not is_phantom_utterance(real), real


def test_local_cascade_backend_vad_transcribe_delegate_and_stop():
    responses = iter(["open Safari", "you", "[BLANK_AUDIO]", "dừng lại"])

    class FakeSTT:
        async def transcribe(self, pcm: bytes, rate: int) -> str:
            assert rate == 16_000 and len(pcm) > 0
            return next(responses)

    async def go():
        backend = LocalCascadeBackend("auto", config=Config(), silence_ms=600, min_speech_ms=0, stt=FakeSTT())
        await backend.connect("SYS", [])
        got = []

        async def reader():
            async for ev in backend.events():
                got.append(ev)

        task = asyncio.create_task(reader())
        chunk_s = 0.04
        for _ in range(4):
            # Feed speech (0.32 s) then silence (0.72 s) in 40 ms chunks.
            for _ in range(8):
                await backend.send_audio(_tone(chunk_s), 24_000)
            for _ in range(18):
                await backend.send_audio(_silence(chunk_s), 24_000)
            await asyncio.sleep(0.05)

        await backend.close()
        await task
        return got

    events = asyncio.run(go())
    transcripts = [e.text for e in events if e.kind == "transcript_in" and e.final]
    calls = [(e.name, e.args) for e in events if e.kind == "tool_call"]
    assert transcripts == ["open Safari", "dừng lại"]
    assert calls == [
        ("task", {"op": "delegate", "text": "open Safari"}),
        ("task", {"op": "stop"}),
    ]


def test_local_cascade_warms_stt_and_reuses_early_transcript():
    warmed = []
    transcribe_calls = []

    class EarlyFakeSTT:
        async def warm(self) -> None:
            warmed.append(True)

        async def transcribe(self, pcm: bytes, rate: int) -> str:
            transcribe_calls.append(len(pcm))
            return "open YouTube"

    async def go():
        backend = LocalCascadeBackend(
            "auto", config=Config(), silence_ms=650, min_speech_ms=0, early=True, stt=EarlyFakeSTT()
        )
        await backend.connect("SYS", [])
        got = []

        async def reader():
            async for ev in backend.events():
                got.append(ev)

        task = asyncio.create_task(reader())
        chunk_s = 0.04
        for _ in range(10):
            await backend.send_audio(_tone(chunk_s), 24_000)
        for _ in range(20):
            await backend.send_audio(_silence(chunk_s), 24_000)
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)
        await backend.close()
        await task
        return got

    events = asyncio.run(go())
    assert warmed == [True]
    assert len(transcribe_calls) == 1
    assert [e.text for e in events if e.kind == "transcript_in" and e.final] == ["open YouTube"]
