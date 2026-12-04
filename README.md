# ASR robustness under weak evidence: Whisper vs Conformer+CTC

Self-proposed independent study (ISO), MSc Computing (AI and ML), Imperial College London, 2026.
Supervised by Dr Matthew Wicker.

When the audio stops carrying much information (silence, noise, a fading voice, a change of speaker), speech
recognisers do not just get worse: they fail in different ways. This study compares an autoregressive
encoder-decoder (OpenAI Whisper `small.en`) with an encoder-only CTC model (NVIDIA NeMo
`stt_en_conformer_ctc_large`) under tightly controlled conditions, so that differences come from the training
objective and the decoder rather than from features or data.

## Main findings (LibriSpeech test-clean)

- **Clean and noisy speech:** Conformer+CTC with beam search and a 5-gram KenLM language model had the lowest WER
  (2.17% vs 4.42% for Whisper on the clean baseline; 15.77% vs 21.68% at 0 dB SNR).
- **Silence:** with deterministic decoding, Whisper produced text in **100%** of appended silent tails and silent
  gaps between utterances. Greedy CTC produced text in **0%**. CTC beam search, with or without the LM, produced text
  on almost all noise-only tails and gaps instead (92–100%), and with the LM also on every 10 s silent tail.
- **Fading audio:** Whisper was far more robust than CTC when the voice faded towards the end (10.84% vs 27.42% WER
  at a 1/1000 end gain; all three CTC decoders were at 27.0–27.4%), but its insertion rate rose at the most extreme
  fade (3.47% when the voice fades to nothing, against 0.77% on clean speech).
- **Speaker-change proxy:** an encoder-only LoRA adapter on Whisper cut WER on the boundary-mismatch conditions from
  **43.10% to 11.33%** (clean→augmented) and **31.82% to 11.11%** (augmented→clean), while the clean control
  improved slightly (5.29% to 4.05%). The cost: a small rise in insertions (to about 1.2–1.3% on those two
  conditions, from 0.3–0.4%), which the written report measures explicitly.

Sources: `results/iso_final_2026-02-03_004743/summary_test-clean_*_wide.csv` (Whisper means deterministic decoding
unless stated) and the `test` block of `results/lora_spkproxy_run1/eval_report.json`.

## What is new here

- **NonEmptyRate:** the share of constructed non-speech segments (where the correct transcript is empty by
  construction) that produce any text. Each appended tail and each gap is also transcribed on its own, so the
  measure needs no alignments. It captures hallucination-like output and catches behaviour that utterance-level WER
  and insertion rate hide.
- **Matched-content speaker-change proxy:** pairs of same-speaker utterances where one or both halves are pitch- and
  tempo-shifted, so a boundary discontinuity can be studied without changes in linguistic content.

## Set-up

- **Data:** LibriSpeech dev-clean (inspection) and test-clean (final report), utterances of 10 s or less (2,136 and
  2,007 utterances); train-clean-100 for the LoRA study.
- **Front end:** both systems use their standard front ends, which match: 16 kHz, 80-bin log-mel, 25 ms window,
  10 ms hop. Every stress condition is applied to the waveform, before feature extraction.
- **Whisper decoding:** `openai-whisper`'s `transcribe()`, English, fp16, no conditioning on previous text and one
  fixed temperature (no temperature fallback); other `transcribe()` defaults unchanged. Deterministic: beam 5,
  temperature 0. Sampling: temperature 0.8.
- **Conformer decoding:** greedy (NeMo `greedy_batch`); beam search through NeMo's pyctcdecode strategy with beam 64
  and token pruning to the top 80 (the code defaults are 32 and 20; the reported runs pass 64 and 80, see
  `master.log`); and the same beam search with shallow fusion of a word-level 5-gram KenLM model (trained on the
  LibriSpeech LM corpus), alpha 0.2, beta 0.
- **Stress grid** (seeded, reproducible per utterance):
  - additive white Gaussian noise at 20, 5 and 0 dB SNR relative to the utterance;
  - gradual noise, ramping linearly from none to the 5 dB or 0 dB level by the end of the utterance;
  - gradual volume, fading along the utterance (in dB) to an end gain of 1/100, 1/1000 or zero;
  - tails: 3 s or 10 s of digital silence, or 10 s of white noise at 10 dB SNR, appended after the speech;
  - concatenations (1,000 pairs each) with a 5 s gap: silence between same-speaker or different-speaker pairs, or
    noise at 10 dB SNR between different-speaker pairs;
  - the A–D speaker-change proxy (1,000 same-speaker pairs, no gap): A clean + clean, B clean + augmented,
    C augmented + clean, D augmented + augmented. Augmentation is a pitch shift of up to ±3 semitones and a tempo
    change of 0.9–1.1, with the same parameters for both halves of a pair. In this grid each augmented half is
    trimmed or zero-padded back to its original length after the tempo change.

  `eval_runner.py` defines a few more conditions (for example −5 dB noise and 0 s gaps) that are not part of the
  reported grid.
- **Scoring:** WER, CER and insertion rate pooled over each condition (total edits over total reference words).
  Text is lower-cased and punctuation other than apostrophes is removed; numbers and spellings are not normalised
  (this is not Whisper's English normaliser). `scoring.py` would use a shared `asr_mvp.text.normalize_text` if it
  could import one; that module is not in this repository. A hypothesis counts as non-empty if anything is left
  after normalisation.
- **LoRA:** Whisper `small.en`, encoder only: r=16, alpha=32, no dropout, on all encoder linear layers (attention
  query, key, value and output, and both MLP layers, in all 12 encoder blocks; about 2.65 M trainable parameters).
  AdamW, LR 3e-5, batch 2, fp16, gradient clipping at 1.0, up to 1,500 steps with early stopping on dev (dev WER
  every 200 steps, patience 4, best adapter kept); 2,000 train (train-clean-100), 400 dev (dev-clean) and 400 test
  (test-clean) pairs. Training and dev use conditions B, C and D. Pairs for this study are sampled separately from
  the main grid, with a pitch shift of up to ±2 semitones and no length trimming. In the reported run the best dev
  WER came at step 800 and training ran to the 1,500-step cap (about 2 hours).
- **LoRA evaluation:** `whisper.decode()` on a single 30 s window (beam 5, temperature 0, no timestamps, fp32), for
  the base model and the adapted model on the same pairs. Because the pairs and the decoding call differ, these
  numbers are not directly comparable with the spkproxy rows of the main grid.
- Seed 70072 throughout; every run logs its config, decoding settings, manifest and per-utterance outputs (the
  per-utterance outputs and derived audio are not included in this repository).
- Hardware: one NVIDIA RTX 5080 laptop GPU (16 GB), about 18 GPU-hours in total.

### LoRA results (test-clean, 400 pairs per condition)

| Condition | WER base → LoRA | Insertion rate base → LoRA |
| --- | --- | --- |
| A clean + clean (control) | 5.29% → 4.05% | 0.21% → 0.32% |
| B clean + augmented | 43.10% → 11.33% | 0.30% → 1.24% |
| C augmented + clean | 31.82% → 11.11% | 0.44% → 1.29% |
| D augmented + augmented | 22.19% → 16.27% | 2.26% → 1.76% |

## Repository

| File | What it does |
| --- | --- |
| `run.py` | command-line entry point for the main evaluation grid: picks the split, systems, decoders and conditions, then calls `eval_runner.py` |
| `eval_runner.py` | builds the derived audio for each condition, runs each selected system and decoder over it, and writes predictions, metrics and a run manifest |
| `audio_transforms.py` | WAV input/output and resampling, plus the deterministic stressors: noise at a target SNR, noise and volume ramps, tails, gaps, and the pitch/tempo augmentation for the speaker proxy |
| `seq_multispeaker.py` | two-utterance concatenations (same or different speaker, silence or noise gap) and the A–D speaker-change proxy sets for the main grid |
| `whisper_asr.py` | thin wrapper around `openai-whisper`'s `transcribe()`; imported as `asr_mvp.models.whisper_asr` (see "Running the code") |
| `conformer_ctc_runner.py` | loads the NeMo Conformer-CTC model and configures greedy, beam (pyctcdecode) or beam + KenLM decoding |
| `scoring.py` | text normalisation, WER, CER and insertion rate (own Levenshtein alignment), and NonEmptyRate |
| `librispeech_cache.py` | downloads a LibriSpeech split with Hugging Face `datasets` and writes 16 kHz WAVs plus a `refs.jsonl` manifest |
| `jsonl_dataset.py` | reads and writes the `refs.jsonl` manifest format used throughout |
| `adapt_whisper_lora.py` | entry point for the LoRA study: builds A–D pairs for train, dev and test, trains the adapter, evaluates the base and adapted models and writes `eval_report.json` |
| `whisper_lora.py` | self-contained LoRA for `openai-whisper` (no PEFT): LoRA layers, training loop with early stopping on dev, adapter saving and loading, decoding helper |
| `ctc_prefix_beam.py`, `ngram_lm.py` | stand-alone reference CTC prefix beam search and a small add-k word n-gram LM; not used by the reported runs (beam search and KenLM fusion go through NeMo and pyctcdecode) |
| `__init__.py` | package marker |
| `results/` | logs, summary CSVs and the trained LoRA adapter (below) |

| Results folder | Contents |
| --- | --- |
| `results/iso_final_2026-02-02_110428/` | dev-clean grid: `master.log` (exact commands and timings; its last entry starts a test-clean job that has no DONE line and was rerun in the next folder) and summary CSVs: all metrics in long form, plus wide WER, insertion-rate and NonEmptyRate tables |
| `results/iso_final_2026-02-03_004743/` | test-clean grid (the numbers above), same files |
| `results/lora_spkproxy_run1/` | LoRA study: `proxy_adapt_manifest.json` (settings), `eval_report.json` (base vs adapted on dev and test, A–D), `lora/best_lora.pt` (the adapter, about 10 MB), `lora/manifest.json`, `lora/best_metrics.json`, `lora/eval_log.jsonl` (dev metrics every 200 steps) and sample hypotheses in `lora/debug/` |

## Running the code

The commands below assume a Linux or WSL shell and an NVIDIA GPU (`--device cpu` exists but is very slow).

### Install

Python 3.10 or newer. The package versions used for the reported runs were not recorded (code comments mention NeMo
2.2.1).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                       # choose the build for your CUDA version at pytorch.org
pip install numpy soundfile librosa datasets openai-whisper
pip install "nemo_toolkit[asr]" pyctcdecode kenlm
```

`openai-whisper` also needs `ffmpeg` on the `PATH` to read audio.

| Package | Needed for |
| --- | --- |
| `numpy`, `soundfile` | everything (audio input/output and the stress conditions) |
| `librosa` | the speaker-proxy pitch/tempo augmentation (without it the main grid falls back to a cruder approximation and the LoRA study stops with an error) |
| `datasets` | downloading LibriSpeech |
| `torch`, `openai-whisper` | Whisper evaluation and the LoRA study (LoRA is implemented here; no PEFT or `transformers`) |
| `nemo_toolkit[asr]` | Conformer+CTC |
| `pyctcdecode` | CTC beam search, with or without the LM |
| `kenlm` | CTC beam search with the LM only |

### Package layout

The modules use relative imports and were run as the `experiments` sub-package of a larger project package,
`asr_mvp`, that is not published here (`python -m asr_mvp.experiments.run`). `whisper_asr.py` is imported as
`asr_mvp.models.whisper_asr` and imports two small helpers from that project. The stand-ins below are enough to run
it:

```bash
mkdir -p asr-iso-work/src/asr_mvp/models asr-iso-work/src/asr_mvp/utils && cd asr-iso-work
git clone https://github.com/amin-abualhassan/asr-iso src/asr_mvp/experiments
cp src/asr_mvp/experiments/whisper_asr.py src/asr_mvp/models/
touch src/asr_mvp/__init__.py src/asr_mvp/models/__init__.py src/asr_mvp/utils/__init__.py

cat > src/asr_mvp/models/base.py <<'EOF'
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class AudioTextExample:
    audio_path: Path
    text: str = ""
EOF

cat > src/asr_mvp/utils/device.py <<'EOF'
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class DeviceSpec:
    device: str
    is_cuda: bool

def pick_device(name: str) -> DeviceSpec:
    cuda = str(name).startswith("cuda") and torch.cuda.is_available()
    return DeviceSpec(device=str(name) if cuda else "cpu", is_cuda=cuda)
EOF

export PYTHONPATH=src
python -m asr_mvp.experiments.run --help
```

`run.py` also tries to read paths from `asr_mvp.utils.paths` and `conf/config.yaml`; without them it uses `./cache`
and `./results` in the working directory, which is what the commands below assume.

### Data and models

- **LibriSpeech** is downloaded on first use through Hugging Face `datasets` (`librispeech_asr`) and written as
  16 kHz WAVs plus `refs.jsonl` to `cache/librispeech/<split>/`. This needs network access and plenty of disk.
- **Whisper** weights are downloaded by `openai-whisper`: into `cache/whisper/` for the main grid (set
  `WHISPER_OFFLINE=1` to forbid downloads once cached), and into its default cache for the LoRA study.
- **Conformer+CTC** is fetched with `EncDecCTCModelBPE.from_pretrained("stt_en_conformer_ctc_large")` into NeMo's
  own cache.
- **KenLM model:** not included, and this repository has no script to build it. The reported runs used
  `cache/lm_text/word_lm/conformer_word_5gram.trie.bin` with a unigram list
  `cache/lm_text/word_lm/conformer_word_5gram.unigrams.txt` (one word per line). To rebuild it, train a word-level
  5-gram on the LibriSpeech LM corpus (OpenSLR SLR11), lower-cased like the Conformer's output, with KenLM
  (`lmplz -o 5`, then `build_binary trie`), and write its vocabulary as the unigram file. The exact build settings
  of the original are not recorded here.

### Main evaluation grid

These are the commands from `results/iso_final_2026-02-03_004743/master.log` (use `SPLIT=dev-clean` for the
inspection run):

```bash
SPLIT=test-clean
OUT=results/iso_final/$SPLIT
CONDS="baseline noise_snr20 noise_snr5 noise_snr0 gradual_noise_snr5 gradual_noise_snr0
  gradual_volume_end0.01 gradual_volume_end0.001 gradual_volume_end0 tail_silence_3s tail_silence_10s
  tail_noise10db_10s concat__same__silence__5s concat__diff__silence__5s concat__diff__noise__5s
  spkproxy__A__clean_clean spkproxy__B__clean_aug spkproxy__C__aug_clean spkproxy__D__aug_aug"
ONLY=$(for c in $CONDS; do printf -- '--only-condition %s ' "$c"; done)
COMMON="--split $SPLIT --limit-core 0 --batch-size 16 $ONLY"
LM=cache/lm_text/word_lm/conformer_word_5gram

python -m asr_mvp.experiments.run $COMMON --out $OUT/whisper_det \
  --systems whisper --whisper-model small.en --whisper-decode deterministic
python -m asr_mvp.experiments.run $COMMON --out $OUT/whisper_t0p8 \
  --systems whisper --whisper-model small.en --whisper-decode sampling_t0p8
python -m asr_mvp.experiments.run $COMMON --out $OUT/conformer_greedy \
  --systems conformer --conformer-decode greedy
python -m asr_mvp.experiments.run $COMMON --out $OUT/conformer_beam \
  --systems conformer --conformer-decode beam --conformer-beam-size 64 --conformer-token-prune-topk 80
python -m asr_mvp.experiments.run $COMMON --out $OUT/conformer_beam_lm \
  --systems conformer --conformer-decode beam_lm \
  --conformer-lm-path $LM.trie.bin --conformer-lm-unigrams-path $LM.unigrams.txt \
  --conformer-beam-alpha 0.2 --conformer-beam-beta 0.0 \
  --conformer-beam-size 64 --conformer-token-prune-topk 80
```

Each job writes `<out>/run_manifest.json`, the derived audio under `<out>/derived_datasets/<split>/<condition>/`,
and `preds.jsonl`, `metrics.json` (and `nonspeech_preds.jsonl` where there is a tail or gap) under
`<out>/results/<split>/<condition>/<system>__<model>__<decode>/`. Every job rebuilds its own copy of the derived
audio, so budget disk space accordingly. The summary CSVs in `results/` collect the `metrics.json` files; the
script that built them is not included. On the GPU above the test-clean grid took about 10 hours (Whisper
deterministic 5.5 h, Whisper sampling 3.3 h, each Conformer job 0.4–0.6 h, including building the derived audio)
and the dev-clean grid about 13 hours. `--limit-core N` runs a quick check on the first N utterances.

### LoRA study

```bash
python -m asr_mvp.experiments.adapt_whisper_lora --out results/lora_spkproxy_run1 --lr 3e-5 --fp16
```

All other settings are the script's defaults, which match `results/lora_spkproxy_run1/proxy_adapt_manifest.json`
(note that the default LR is 1e-4 and fp16 is off unless `--fp16` is given). The script downloads train-clean-100,
dev-clean and test-clean if they are not cached, and writes the pair datasets under `<out>/proxy_datasets/`, the
adapter and training logs under `<out>/lora/`, and `<out>/eval_report.json`. `--dry-run` only builds the datasets;
`--lora-scope encdec` adds adapters to the decoder, and `--lora-target attn` restricts them to the attention layers.

### Using the released adapter

`best_lora.pt` holds only the LoRA weights; it needs the original `small.en` checkpoint. With the layout above:

```python
from pathlib import Path
import torch, whisper
from whisper.tokenizer import get_tokenizer
from asr_mvp.experiments.whisper_lora import LoRAConfig, apply_lora, load_lora_adapter, decode_openai_whisper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = whisper.load_model("small.en", device=str(device))
apply_lora(model, LoRAConfig(r=16, alpha=32.0, dropout=0.0,
                             scope_substrings=("encoder.blocks",), target_substrings=()))
load_lora_adapter(model, Path("src/asr_mvp/experiments/results/lora_spkproxy_run1/lora/best_lora.pt"), device)
model.eval()
tokenizer = get_tokenizer(multilingual=False, language="en", task="transcribe")
print(decode_openai_whisper(model, tokenizer, [Path("example.wav")], device=device))  # clips up to 30 s
```

## Data and models

LibriSpeech and the pretrained models are not redistributed; get them from OpenSLR, OpenAI and NVIDIA under their
own licences (the code fetches LibriSpeech through the Hugging Face copy of OpenSLR SLR12).
