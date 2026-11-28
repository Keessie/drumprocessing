#!/usr/bin/env python3
"""ADTOF-PyTorch MVP: drum audio -> ADTOF MIDI -> JSON events."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

try:
    import pretty_midi
except ImportError as exc:
    raise SystemExit("Missing pretty_midi. Install ADTOF-PyTorch first; see install_adtof.sh") from exc

# ADTOF's five-class General MIDI mapping.
GM_TO_NAME = {
    35: "kick",
    38: "snare",
    47: "toms",
    42: "hihat",
    49: "cymbals",
}
DEFAULT_THRESHOLDS = "0.22,0.24,0.32,0.22,0.30"


def midi_to_events(midi_path: Path):
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    events = []
    for inst in midi.instruments:
        if not inst.is_drum:
            continue
        for note in inst.notes:
            events.append({
                "time_seconds": round(float(note.start), 4),
                "instrument": GM_TO_NAME.get(int(note.pitch), f"midi_{note.pitch}"),
                "midi_note": int(note.pitch),
                "velocity": int(note.velocity),
            })
    events.sort(key=lambda x: (x["time_seconds"], x["midi_note"]))
    return events


def run_adtof(audio: Path, midi_out: Path, thresholds: str, fps: int, device: str):
    cmd = [
        "adtof",
        "--audio", str(audio),
        "--out", str(midi_out),
        "--thresholds", thresholds,
        "--fps", str(fps),
        "--device", device,
    ]
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "The 'adtof' command was not found. Run ./install_adtof.sh in the same Python environment first."
        ) from exc
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "unknown ADTOF error").strip()
        raise RuntimeError(f"ADTOF failed (exit {proc.returncode}):\n{msg}")
    if not midi_out.is_file():
        raise RuntimeError(f"ADTOF exited successfully but did not create {midi_out}")


def main():
    ap = argparse.ArgumentParser(description="Transcribe a drum stem with ADTOF-PyTorch and emit JSON")
    ap.add_argument("audio", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="JSON output path")
    ap.add_argument("--midi", type=Path, help="Keep/write MIDI at this path")
    ap.add_argument("--thresholds", default=DEFAULT_THRESHOLDS,
                    help="kick,snare,toms,hihat,cymbals thresholds")
    ap.add_argument("--fps", type=int, default=100)
    ap.add_argument("--device", default="cpu", help="cpu, cuda, or mps if supported by your installed ADTOF/PyTorch")
    args = ap.parse_args()

    if not args.audio.is_file():
        ap.error(f"audio file not found: {args.audio}")
    vals = args.thresholds.split(",")
    if len(vals) != 5:
        ap.error("--thresholds requires exactly five comma-separated values")
    try:
        [float(v) for v in vals]
    except ValueError:
        ap.error("--thresholds values must be numeric")

    json_out = args.output or args.audio.with_suffix(".adtof.json")
    midi_out = args.midi or json_out.with_suffix(".mid")

    try:
        run_adtof(args.audio, midi_out, args.thresholds, args.fps, args.device)
        events = midi_to_events(midi_out)
        counts = {name: 0 for name in GM_TO_NAME.values()}
        for event in events:
            counts.setdefault(event["instrument"], 0)
            counts[event["instrument"]] += 1
        result = {
            "source": args.audio.name,
            "model": "ADTOF-PyTorch",
            "fps": args.fps,
            "thresholds": {
                name: float(v) for name, v in zip(GM_TO_NAME.values(), vals)
            },
            "event_count": len(events),
            "class_counts": counts,
            "events": events,
        }
        json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"error [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 1

    print(f"Detected {len(events)} hits: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"JSON: {json_out}")
    print(f"MIDI: {midi_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
