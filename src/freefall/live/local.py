"""Local hands-free Live backend: EnergyVAD + on-device STT + your chosen planner.

Unlike Gemini Live or OpenAI Realtime, audio never leaves this Mac:
  mic PCM (24 kHz) -> resample 16 kHz -> EnergyVAD -> local STT (Parakeet / Whisper)
  -> `task(op="delegate")` (runs instant commands or the user's configured planner)
  -> or `task(op="stop")` on a spoken stop word.

English is primary (Parakeet v3 is preferred when auto-selecting for English/auto
because it is fast on CPU); Vietnamese is supported via Whisper Turbo / Small
(chosen automatically when `stt_language` is `vi`, or whenever the user picks a
Whisper model explicitly in Settings > Voice).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

from ..audio import local_speech
from ..audio.early import EarlyTranscriber
from ..audio.stt import make_stt
from ..audio.utterance import clean_transcript, heard_speech, is_stop
from ..audio.vad import EnergyVAD, rms_dbfs
from ..providers.base import ProviderError
from ..types import Frame, ToolSpec
from .base import LiveEvent, resample_pcm16

_EN_ORDER = ("parakeet:v3", "whisper:turbo", "whisper:small", "canary:180m-flash")
_VI_ORDER = ("whisper:turbo", "whisper:small")
_INSTALL_HINT = (
    "Local hands-free Live needs an on-device speech model. "
    "Download Parakeet v3 (fast English) or Whisper Turbo (Vietnamese & English) in Settings > Voice."
)
# Classic Whisper phantom outputs on short background noise / silence bursts.
# Dropped only when they are the *entire* utterance (never real commands).
_PHANTOM_UTTERANCES = frozenset(
    {
        "you",
        "thank you",
        "thank you very much",
        "thanks for watching",
        "thank you for watching",
        "please subscribe",
        "bye",
        "bye bye",
        "uh",
        "um",
        "hmm",
        "hm",
        "oh",
        "oh uh",
        "ah",
        "mm",
        "mhm",
    }
)


def is_phantom_utterance(text: str) -> bool:
    """True when `text` is a known Whisper silence/noise hallucination or filler."""
    norm = " ".join(
        "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in (text or "").lower()).split()
    )
    if not norm or len(norm) <= 1:
        return True
    return norm in _PHANTOM_UTTERANCES


def pick_stt_spec(requested: str, config: Any) -> str:
    """Choose the on-device STT spec for `local-live:<requested>`.

    Priority:
    1. Explicit local model in `requested` (e.g. `local-live:whisper:turbo`).
    2. User's configured local STT (`config.stt`) when ready (`parakeet:v3`,
       `whisper:turbo`, `whisper-local`, ...).
    3. Installed on-device model: Vietnamese (`vi`) prefers Whisper (Parakeet
       covers European languages only); English/auto prefers Parakeet v3 first.
    """
    req = (requested or "").strip()
    if req and req != "auto":
        if req == "whisper-local":
            return req
        if local_speech.is_local(req):
            issue = local_speech.problem(req)
            if issue:
                raise ProviderError(issue)
            return req
        raise ProviderError(f"unknown local live speech model {req!r}; use 'auto' or a local speech model")

    configured = (getattr(config, "stt", "") or "").strip()
    if configured == "whisper-local":
        return configured
    if local_speech.is_local(configured) and local_speech.problem(configured) is None:
        return configured

    lang = (getattr(config, "stt_language", "") or "").strip().lower()
    order = _VI_ORDER if lang == "vi" or lang.startswith("vi-") else _EN_ORDER
    for candidate in order:
        if local_speech.problem(candidate) is None:
            return candidate
    if lang == "vi" or lang.startswith("vi-"):
        raise ProviderError(
            "Vietnamese in Local Live needs Whisper Turbo or Whisper Small "
            "(Parakeet v3 does not support Vietnamese). Download Whisper Turbo in Settings > Voice."
        )
    raise ProviderError(_INSTALL_HINT)


class LocalCascadeBackend:
    """Hands-free Live backend using local VAD + local STT + delegated planner."""

    max_fps = 0.2
    audio_rate = 16_000
    prefers_crops = False
    full_duplex = False

    def __init__(
        self,
        model: str = "auto",
        *,
        config: Any,
        silence_ms: int = 700,
        min_speech_ms: int = 320,
        early: bool = True,
        stt: Any = None,
    ):
        self._requested = model or "auto"
        self._cfg = config
        self.silence_ms = max(550, int(silence_ms))
        self.min_speech_ms = max(0, int(min_speech_ms))
        self.early = bool(early)
        self._stt = stt
        self.model = self._requested
        self.name = f"local-live:{self.model}"
        # Hands-free room mic needs a stricter open threshold than push-to-talk
        # so keyboard clicks do not trigger Whisper ("you"), while EarlyTranscriber
        # runs STT inside the silence hangover so replies start immediately.
        self._vad = EnergyVAD(
            rate=self.audio_rate,
            min_db=-38.0,
            start_ms=180,
            hangover_ms=self.silence_ms,
        )
        self._early: EarlyTranscriber | None = None
        self._events: asyncio.Queue[LiveEvent | None] = asyncio.Queue()
        self._utterances: asyncio.Queue[tuple[bytes, EarlyTranscriber | None] | None] = asyncio.Queue(maxsize=2)
        self._worker: asyncio.Task | None = None
        self._warm_task: asyncio.Task | None = None
        self._call_seq = 0
        self._closed = False

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        if self._stt is None:
            spec = pick_stt_spec(self._requested, self._cfg)
            self.model = spec
            self.name = f"local-live:{spec}"
            self._stt = make_stt(spec, self._cfg)
        warm = getattr(self._stt, "warm", None)
        if callable(warm):
            self._warm_task = asyncio.create_task(self._warm_stt(warm))
        self._worker = asyncio.create_task(self._transcribe_loop())

    async def _warm_stt(self, warm: Any) -> None:
        try:
            await warm()
        except asyncio.CancelledError:
            raise
        except Exception:
            # First real transcribe will surface any persistent load failure.
            pass

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if self._closed or not pcm:
            return
        chunk = resample_pcm16(pcm, rate, self.audio_rate) if rate != self.audio_rate else pcm
        fed_early = False
        for ev in self._vad.feed(chunk, emit_speech=False):
            if ev.kind == "start":
                await self._events.put(LiveEvent("activity", active=True))
                if self.early and self._stt is not None:
                    if self._early is not None:
                        self._early.cancel()
                    self._early = EarlyTranscriber(
                        self._stt,
                        self.audio_rate,
                        pause_ms=250,
                        min_db=-38.0,
                        noise_db=self._vad.noise_db,
                    )
                    self._early.feed(chunk, self._vad.utterance)
                    fed_early = True
            elif ev.kind == "end":
                await self._events.put(LiveEvent("activity", active=False))
                early, self._early = self._early, None
                if early is not None and not fed_early and ev.pcm:
                    early.feed(chunk, ev.pcm)
                    fed_early = True
                if ev.pcm:
                    self._enqueue_utterance(ev.pcm, early)
                elif early is not None:
                    early.cancel()
        if self._early is not None and not fed_early:
            self._early.feed(chunk, self._vad.utterance)

    def _enqueue_utterance(self, pcm: bytes, early: EarlyTranscriber | None = None) -> None:
        if self._utterances.full():
            try:
                dropped = self._utterances.get_nowait()
                if dropped is not None and dropped[1] is not None:
                    dropped[1].cancel()
            except asyncio.QueueEmpty:
                pass
        try:
            self._utterances.put_nowait((pcm, early))
        except asyncio.QueueFull:
            if early is not None:
                early.cancel()

    async def _transcribe_loop(self) -> None:
        while not self._closed:
            item = await self._utterances.get()
            if item is None or self._closed:
                return
            pcm, early = item
            # Trim trailing hangover silence before checking minimum duration.
            voiced_ms = (len(pcm) / 2 / self.audio_rate) * 1000 - self.silence_ms
            if self.min_speech_ms and voiced_ms < self.min_speech_ms and rms_dbfs(pcm) < -30.0:
                if early is not None:
                    early.cancel()
                continue
            if not heard_speech(pcm, self.audio_rate):
                if early is not None:
                    early.cancel()
                continue
            try:
                raw = await early.take() if early is not None else None
                if raw is None:
                    raw = await self._stt.transcribe(pcm, self.audio_rate)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._events.put(LiveEvent("error", text=f"Local speech failed: {exc}"[:200]))
                continue
            text = clean_transcript(raw)
            if not text or is_phantom_utterance(text):
                continue
            await self._events.put(LiveEvent("transcript_in", text=text, final=True))
            self._call_seq += 1
            cid = f"local_{self._call_seq}"
            if is_stop(text):
                await self._events.put(LiveEvent("tool_call", call_id=cid, name="task", args={"op": "stop"}))
            else:
                await self._events.put(
                    LiveEvent("tool_call", call_id=cid, name="task", args={"op": "delegate", "text": text})
                )

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        # Delegated planner tasks read the freshest frame from Session.ring directly.
        return False

    async def send_text(self, text: str) -> None:
        if not text or text.startswith("[Freefall note]"):
            await self._events.put(LiveEvent("turn_complete"))
            return
        self._call_seq += 1
        await self._events.put(
            LiveEvent("tool_call", call_id=f"local_{self._call_seq}", name="task", args={"op": "delegate", "text": text})
        )

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        if isinstance(result, dict) and not result.get("ok"):
            err = str(result.get("error") or "").strip()
            if err:
                msg = "Still finishing the previous task. Say stop to cancel." if "busy" in err.lower() else err[:200]
                await self._events.put(LiveEvent("transcript_out", text=msg))
        await self._events.put(LiveEvent("turn_complete"))

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            ev = await self._events.get()
            if ev is None:
                return
            yield ev

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._early is not None:
            self._early.cancel()
            self._early = None
        for task in (self._warm_task, self._worker):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._warm_task = None
        self._worker = None
        await self._events.put(None)


def create(model: str, config: Any, **kw) -> LocalCascadeBackend:
    # 700 ms hangover balances natural pauses with fast hands-free response;
    # EarlyTranscriber overlaps STT with the trailing silence.
    requested = int(kw.get("silence_ms") or 0)
    return LocalCascadeBackend(
        model or "auto",
        config=config,
        silence_ms=max(700, requested),
    )
