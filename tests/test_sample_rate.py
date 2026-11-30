# Copyright 2024-2026 Samuele Cornell and FastMSS contributors
# SPDX-License-Identifier: Apache-2.0

"""Reject speech-rate mismatches without changing valid audio or alignments."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from lhotse import CutSet, Recording, SupervisionSegment
from lhotse.supervision import AlignmentItem
from omegaconf import OmegaConf

from fastmss.recipes.sim import _build_spk2cuts
from fastmss.simulator import ConversationalMeetingSimulator


def make_cut(tmp_path, sample_rate):
    path = tmp_path / f"speech-{sample_rate}.wav"
    time = np.arange(sample_rate) / sample_rate
    sf.write(path, 0.1 * np.sin(2 * np.pi * 440 * time), sample_rate)
    cut = Recording.from_file(
        path, recording_id=f"{tmp_path.name}-{sample_rate}"
    ).to_cut()
    cut.supervisions = [
        SupervisionSegment(
            id=cut.id,
            recording_id=cut.recording.id,
            start=0,
            duration=cut.duration,
            channel=0,
            text="hello world",
            speaker="speaker0",
            alignment={
                "word": [
                    AlignmentItem("hello", 0, 0.4),
                    AlignmentItem("world", 0.5, 0.4),
                ]
            },
        )
    ]
    return cut


def config():
    cfg = OmegaConf.load(
        Path(__file__).resolve().parents[1] / "fastmss/recipes/default.yaml"
    )
    cfg.update(
        samplerate=16000,
        duration=1.5,
        min_max_spk=[1, 1],
        min_spk_utt=1,
        use_markov=False,
        add_noise=False,
        reverberate=False,
        use_fir=False,
        speed_perturb=False,
        split_fa_factor=0,
    )
    cfg.hmm_params.p_ind = [1, 0, 0, 0]
    return cfg


@pytest.mark.parametrize("sample_rate", [8000, 24000])
def test_recipe_rejects_mismatch_before_starting_workers(tmp_path, sample_rate):
    cut = make_cut(tmp_path, sample_rate)
    with pytest.raises(
        ValueError, match=rf"{cut.id}.*{sample_rate}.*16000.*[Rr]esample"
    ):
        _build_spk2cuts(config(), CutSet.from_cuts([cut]))


@pytest.mark.parametrize("sample_rate", [8000, 24000])
def test_recipe_checks_every_cut_in_a_mixed_rate_manifest(tmp_path, sample_rate):
    good, bad = make_cut(tmp_path, 16000), make_cut(tmp_path, sample_rate)
    with pytest.raises(ValueError, match=rf"{bad.id}.*{sample_rate}.*16000"):
        _build_spk2cuts(config(), CutSet.from_cuts([good, bad]))


@pytest.mark.parametrize("sample_rate", [8000, 24000])
def test_direct_simulator_rejects_mismatch_without_writing_audio(tmp_path, sample_rate):
    cut = make_cut(tmp_path, sample_rate)
    output_dir = tmp_path / "generated"
    simulator = ConversationalMeetingSimulator(
        config(), output_dir, {"speaker0": [cut]}
    )
    with pytest.raises(
        ValueError, match=rf"{cut.id}.*{sample_rate}.*16000.*[Rr]esample"
    ):
        simulator.gen_audio("meeting")
    assert not output_dir.exists()


@pytest.mark.parametrize("sample_rate", [8000, 24000])
def test_matching_nondefault_rate_generates_audio(tmp_path, sample_rate):
    cut = make_cut(tmp_path, sample_rate)
    cfg = config()
    cfg.samplerate = sample_rate
    speakers = _build_spk2cuts(cfg, CutSet.from_cuts([cut]))
    recording, _ = ConversationalMeetingSimulator(
        cfg, tmp_path / "generated", speakers
    ).gen_audio("meeting")
    assert sf.info(recording.sources[0].source).samplerate == sample_rate


@pytest.mark.parametrize("sample_rate", [8000, 16000, 24000])
def test_valid_and_explicitly_resampled_audio_preserves_pitch_and_alignment(
    tmp_path, sample_rate
):
    original = make_cut(tmp_path, sample_rate)
    source_path = Path(original.recording.sources[0].source)
    source_bytes = source_path.read_bytes()
    cut = original.resample(16000)
    assert cut.sampling_rate == 16000
    assert cut.duration == original.duration
    assert cut.supervisions[0].alignment == original.supervisions[0].alignment
    cfg = config()
    speakers = _build_spk2cuts(cfg, CutSet.from_cuts([cut]))
    recording, supervisions = ConversationalMeetingSimulator(
        cfg, tmp_path / "generated", speakers
    ).gen_audio("meeting")
    waveform, rate = sf.read(recording.sources[0].source)
    frequencies = np.fft.rfftfreq(len(waveform), 1 / rate)
    peak_hz = frequencies[np.argmax(np.abs(np.fft.rfft(waveform))[1:]) + 1]
    assert rate == 16000
    assert peak_hz == pytest.approx(440, abs=2)
    assert {supervision.text for supervision in supervisions} == {"hello world"}
    for supervision in supervisions:
        assert supervision.duration == pytest.approx(cut.duration)
        words = supervision.alignment["word"]
        assert [word.symbol for word in words] == ["hello", "world"]
        assert words[1].start - words[0].start == pytest.approx(0.5)
    assert source_path.read_bytes() == source_bytes


@pytest.mark.parametrize("sample_rate", [8000, 16000, 24000])
@pytest.mark.parametrize("resume", [False, True])
def test_cli_validates_speech_rate_in_fresh_and_resumed_runs(
    tmp_path, sample_rate, resume
):
    manifest_dir = tmp_path / "corpus"
    manifest_dir.mkdir()
    cuts = CutSet.from_cuts([make_cut(tmp_path, sample_rate)])
    cuts.to_file(manifest_dir / "speech_train.jsonl.gz")
    output_dir = tmp_path / "output"
    command = [
        sys.executable,
        "-m",
        "fastmss.recipes.sim",
        f"manifest_dir={manifest_dir}",
        "manifest_prefix=speech",
        "dset_splits=[train]",
        f"output_dir={output_dir}",
        "n_meetings=1",
        "duration=1.5",
        "n_jobs=2",
        "min_max_spk=[1,1]",
        "min_spk_utt=1",
        "hmm_params.p_ind=[1,0,0,0]",
        "split_fa_factor=0",
        "add_noise=false",
        "reverberate=false",
        "samplerate=16000",
        "hydra.run.dir=.",
        "hydra.output_subdir=null",
        "hydra/job_logging=disabled",
    ]
    if resume:
        cached = output_dir / "manifests"
        cached.mkdir(parents=True)
        cuts.to_file(cached / "all_cuts.jsonl.gz")
        command.append("stage=4")
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env={**os.environ, "HYDRA_FULL_ERROR": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    if sample_rate == 16000:
        assert result.returncode == 0, result.stdout + result.stderr
        audio_paths = list(output_dir.rglob("*.wav"))
        assert len(audio_paths) == 1
        assert sf.info(audio_paths[0]).samplerate == 16000
        return
    assert result.returncode != 0, result.stdout + result.stderr
    assert f"{sample_rate} Hz" in result.stderr
    assert "16000 Hz" in result.stderr
    assert "Resample" in result.stderr
    assert not list(output_dir.rglob("*.wav"))
