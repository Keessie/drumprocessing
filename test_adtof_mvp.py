import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pretty_midi
import adtof_mvp

class TestADTOFMVP(unittest.TestCase):
    def test_midi_to_json_events_polyphonic(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.mid"
            midi = pretty_midi.PrettyMIDI()
            drums = pretty_midi.Instrument(program=0, is_drum=True)
            drums.notes += [
                pretty_midi.Note(velocity=110, pitch=35, start=.5, end=.55),
                pretty_midi.Note(velocity=90, pitch=42, start=.5, end=.55),
                pretty_midi.Note(velocity=100, pitch=38, start=1.0, end=1.05),
            ]
            midi.instruments.append(drums); midi.write(str(p))
            e = adtof_mvp.midi_to_events(p)
            self.assertEqual([x["instrument"] for x in e], ["kick", "hihat", "snare"])
            self.assertEqual(e[0]["time_seconds"], .5)
    def test_missing_cli_is_clear(self):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "install_adtof"):
                adtof_mvp.run_adtof(Path("a.wav"), Path("a.mid"), adtof_mvp.DEFAULT_THRESHOLDS, 100, "cpu")

if __name__ == "__main__": unittest.main(verbosity=2)
