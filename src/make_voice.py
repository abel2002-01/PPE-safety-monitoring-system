"""Generate spoken-voice alert clips for the PPE Safety Monitor.

Writes WAVs into assets/audio/. These are committed to the repo so the deployed
Hugging Face Space (Linux, no TTS engine) can play them without any runtime TTS.

Engine preference:
    1. pyttsx3  -> fully offline (Windows SAPI5 / macOS NSSpeech / espeak on Linux)
    2. gTTS     -> online fallback (Google TTS), saved as WAV via no extra deps if
                   available; otherwise saved as .mp3 (Gradio plays mp3 too).

Usage:
    python src/make_voice.py
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "audio"

CLIPS = {
    "no_hardhat": "Warning. Hardhat missing.",
    "no_vest": "Warning. Safety vest missing.",
    "no_mask": "Warning. Mask missing.",
    "hazard": "Hazard detected. Please wear protective equipment.",
}


def _siren_tone(rate: int, dur: float = 0.8) -> np.ndarray:
    """Synthesize an alternating two-tone siren (int16 mono) as an attention grabber."""
    t = np.linspace(0, dur, int(rate * dur), endpoint=False)
    freq = np.where((t * 4 % 1) < 0.5, 900.0, 650.0)   # alternate ~4x/sec
    sig = 0.55 * np.sin(2 * np.pi * np.cumsum(freq) / rate)
    env = np.clip(np.minimum(t * 25, (dur - t) * 25), 0, 1)  # fade in/out
    return (sig * env * 32767).astype("<i2")


def _prepend_siren(path: Path) -> None:
    """Read a speech WAV and rewrite it with a siren + short gap prepended."""
    try:
        with wave.open(str(path)) as w:
            rate, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.readframes(w.getnframes())
        if ch != 1 or sw != 2:
            return  # only handle mono 16-bit (pyttsx3 default); skip otherwise
        speech = np.frombuffer(frames, dtype="<i2")
        gap = np.zeros(int(rate * 0.15), dtype="<i2")
        combined = np.concatenate([_siren_tone(rate), gap, speech]).astype("<i2")
        with wave.open(str(path), "w") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(combined.tobytes())
    except Exception as e:
        print(f"siren prepend skipped for {path.name} ({type(e).__name__}: {e}).")


def _with_pyttsx3() -> bool:
    try:
        import pyttsx3
    except Exception as e:
        print(f"pyttsx3 unavailable ({type(e).__name__}: {e}).")
        return False
    engine = pyttsx3.init()
    engine.setProperty("rate", 165)
    engine.setProperty("volume", 1.0)
    for key, text in CLIPS.items():
        path = OUT / f"{key}.wav"
        engine.save_to_file(text, str(path))
    engine.runAndWait()
    ok = all((OUT / f"{k}.wav").exists() for k in CLIPS)
    if ok:
        for key in CLIPS:  # prepend the attention siren to each spoken clip
            _prepend_siren(OUT / f"{key}.wav")
    print("pyttsx3:", "OK (siren + voice)" if ok else "some files missing")
    return ok


def _with_gtts() -> bool:
    try:
        from gtts import gTTS
    except Exception as e:
        print(f"gTTS unavailable ({type(e).__name__}: {e}).")
        return False
    for key, text in CLIPS.items():
        gTTS(text=text, lang="en").save(str(OUT / f"{key}.mp3"))
    print("gTTS: wrote .mp3 clips (Gradio plays mp3).")
    return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if _with_pyttsx3():
        pass
    elif _with_gtts():
        pass
    else:
        print("No TTS engine available. Install pyttsx3 (offline) or gTTS (online).")
        return
    print(f"Voice clips in: {OUT}")
    for f in sorted(OUT.glob("*")):
        print("  ", f.name)


if __name__ == "__main__":
    main()
