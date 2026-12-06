<div align="center">

<img src="banner.svg" alt="Speech Recognition" width="100%"/>

[![tests](https://github.com/Aranya2801/Speech-Recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/Speech-Recognition/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-5EEAD4.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-CTC-ee4c2c.svg)](speechrec/models.py)

</div>

# Connected-digit speech recognition with CTC

This repo is a small speech recognizer I wrote from scratch, plus a set of experiments on where it breaks. It listens to a string of spoken digits ("four two seven nine") and writes them out. The acoustic models are trained with CTC on the Free Spoken Digit Dataset, and the whole thing, training included, runs on a laptop CPU.

Digits are a narrow task, but they are a good test bench. The vocabulary is fixed, so every error is an acoustic one, and the classic noisy-digit benchmarks (TIDIGITS, Aurora 2) were built the same way. The questions I wanted answers to:

1. How does a small Conformer compare with a BiGRU of the same size, and what do you lose with a streaming (unidirectional) model?
2. How much does multi-condition training help against noise, and does it carry over to noise types the model never heard?
3. What happens with a competing talker (babble) and with room reverberation?
4. How well does a model trained on five speakers handle the sixth?

Short answers are in [Findings](#findings). Every number in this README comes from `results/eval/*.json`, which `scripts/make_report.py` writes, and `scripts/run_experiments.sh` regenerates all of them.

## Contents

- [Data](#data)
- [Models and training](#models-and-training)
- [Evaluation protocol](#evaluation-protocol)
- [Results](#results)
- [Findings](#findings)
- [Limitations](#limitations)
- [Running it](#running-it)
- [Repository layout](#repository-layout)
- [References](#references)

## Data

[FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) has 3,000 recordings of isolated English digits: 6 speakers, 10 digits, 50 takes each, 8 kHz mono. There are no digit strings in it, so I build them. Each take is trimmed with an energy VAD, then 1 to 7 takes from the same speaker are joined with 50-250 ms pauses, a random gain of ±3 dB per digit, 100-300 ms of lead-in and tail, and a -80 dB noise floor so the pauses are not digital zeros (`speechrec/data.py`). A training epoch is 4,000 freshly generated utterances. Validation and test sets are fixed by seed, so every model is scored on the same audio.

Two splits:

| split | train | val | test |
|---|---|---|---|
| `standard` | takes 10-49, all speakers | takes 5-9 | takes 0-4 (the split FSDD recommends) |
| `speaker:NAME` | takes 5-49 of the other 5 speakers | takes 0-4 of the other 5 | all 500 takes of NAME |

The standard test set is 600 utterances, 2,452 digits and 25 minutes of audio. The same take never appears in two splits, but in the standard split the test speakers are also training speakers. The `speaker:` split is there to measure the gap that creates.

## Models and training

All three models read 40 log-mel features (25 ms window, 10 ms hop, 20-3900 Hz, per-utterance mean and variance normalisation) and start with the same front end: two stride-2 3x3 convolutions, which bring the frame rate down to 25 per second and add 20 ms of lookahead. The output layer has 11 classes, the 10 digits plus the CTC blank.

| model | what follows the front end | params | can stream |
|---|---|---|---|
| BiGRU | 3-layer bidirectional GRU, 192 units per direction | 1.93M | no |
| GRU | 3-layer unidirectional GRU, 256 units | 1.37M | yes, 20 ms lookahead |
| Conformer | 4 blocks, d=144, 4 heads, conv kernel 15 | 2.06M | no |

The Conformer follows Gulati et al. (2020) except for two things: LayerNorm in place of BatchNorm in the convolution module (padding would leak into batch statistics), and plain sinusoidal positions instead of relative positional encoding. Padded frames are zeroed before the depthwise convolution. Without that, outputs changed when the same utterance was padded differently; `tests/test_data_models.py::test_conformer_ignores_padding` checks for it.

Training: AdamW, batch 32, peak learning rate 1.5e-3 (1e-3 for the Conformer), linear warmup then cosine decay, gradient clipping at 5, 15 epochs of 4,000 utterances. The checkpoint with the best validation error is kept. Augmentation options (`speechrec/augment.py`):

- speed perturbation at 0.9 / 1.0 / 1.1, as in Ko et al. (2015)
- SpecAugment (Park et al., 2019) without time warping: two frequency masks up to 8 bands, two time masks up to 5% of the utterance
- additive white or pink noise on 60% of utterances, SNR drawn from 0-25 dB

Configs, one per run:

| config | model | augmentation |
|---|---|---|
| `bigru_clean` | BiGRU | none |
| `bigru_sa` | BiGRU | speed + SpecAugment |
| `bigru_mct` | BiGRU | speed + SpecAugment + white/pink noise |
| `conformer_mct` | Conformer | same as `bigru_mct` |
| `gru_mct` | GRU | same as `bigru_mct` |
| `gru_mct_long` | GRU | same, 30 epochs instead of 15 |
| `bigru_matched` | BiGRU | `bigru_mct` plus babble and synthetic reverb in training |
| `loso` | BiGRU | `bigru_mct` recipe, 10 epochs of 3,000 utterances, one run per held-out speaker |

## Evaluation protocol

`speechrec/evaluate.py` scores each checkpoint on the clean test set and 15 corrupted copies of it:

- white and pink noise at 20, 10, 5 and 0 dB SNR
- babble at the same SNRs: six overlapping streams of FSDD digits from speakers other than the target, taken from clips that were never in training. Training noise is only white and pink, so babble is an unseen noise type for every model except `bigru_matched`.
- reverberation with RT60 of 0.3, 0.6 and 0.9 s, from a synthetic exponentially decaying impulse response

SNR is measured against the power of speech-active frames, so the silent pauses do not inflate it. Each condition has its own fixed noise seed. The metric is digit error rate, (substitutions + deletions + insertions) / reference digits, which is WER with digits as words. String error rate (any mistake in the utterance) is reported next to it. The 95% intervals come from a bootstrap over utterances (1,000 resamples).

Speed is not part of the comparison. Every model here decodes 140-250 times faster than real time on one CPU thread (batch 1, whole utterances), and at this size the differences between them were within measurement noise.

## Results

### Main comparison

Digit error rate in %, standard split, greedy decoding. 95% bootstrap interval for clean in brackets.

| model | params | clean | white 10 | white 0 | pink 10 | pink 0 | babble 10 | babble 0 | reverb 0.6 s |
|---|---|---|---|---|---|---|---|---|---|
| BiGRU, no aug | 1.93M | 0.53 (0.28-0.84) | 11.54 | 44.13 | 6.77 | 28.79 | 34.09 | 76.84 | 18.39 |
| BiGRU + speed/SpecAug | 1.93M | 0.73 (0.40-1.11) | 13.46 | 44.25 | 8.48 | 28.02 | 36.87 | 86.26 | 15.50 |
| BiGRU + speed/SpecAug + noise | 1.93M | 0.69 (0.37-1.07) | 3.83 | 17.70 | 2.81 | 11.70 | 24.39 | 79.20 | 16.23 |
| BiGRU, babble + reverb also in training | 1.93M | 0.98 (0.60-1.41) | 3.63 | 18.23 | 2.57 | 12.11 | 12.03 | 55.95 | 5.38 |
| Conformer + speed/SpecAug + noise | 2.06M | 0.77 (0.44-1.11) | 2.53 | 14.40 | 1.79 | 8.85 | 20.31 | 77.12 | 9.83 |
| GRU (streaming) + speed/SpecAug + noise | 1.37M | 10.28 (8.95-11.67) | 14.36 | 34.67 | 13.42 | 28.02 | 47.76 | 87.15 | 31.28 |
| same GRU, 2x training | 1.37M | 2.24 (1.62-2.86) | 5.26 | 21.41 | 3.92 | 13.78 | 34.58 | 82.26 | 20.43 |

The full grid with string error rates, the beam search numbers and per-condition substitution / deletion / insertion counts are in [`results/tables.md`](results/tables.md) and `results/eval/`.

![digit error rate vs SNR](results/figures/wer_vs_snr.png)

### Training curves

![validation error per epoch](results/figures/training_curves.png)

The unidirectional GRU learns much more slowly than the other two. After the 15 epochs that were enough for the BiGRU and Conformer it was still at 10.2% validation error, so I trained it again for 30 epochs (`gru_mct_long`).

### Error types and confusions

![error types under babble](results/figures/error_types.png)

![confusions](results/figures/confusions.png)

### Where the CTC spikes land

The utterances are synthetic, so the exact start and end of every digit is known. `scripts/spike_timing.py` takes the clean test utterances each model decodes without error and checks when the spike for each digit fires.

| model | spikes inside their digit | median spike time from digit onset | median spike time from digit end |
|---|---|---|---|
| BiGRU + speed/SpecAug + noise | 0.0% | -208 ms | -606 ms |
| Conformer + speed/SpecAug + noise | 100.0% | +109 ms | -280 ms |
| GRU (streaming), 2x training | 86.9% | +354 ms | -29 ms |

### Unseen speakers

Each row is a BiGRU trained on five speakers and tested on all 500 takes of the sixth (digit error rate %). These runs use a shorter recipe (10 epochs of 3,000 utterances) to keep six folds affordable, so the control row is the same recipe on the standard split, where every test speaker was also heard in training.

| held-out speaker | clean | white@10 | babble@10 | reverb@0.6 |
|---|---|---|---|---|
| george | 21.86 | 20.98 | 45.32 | 29.28 |
| jackson | 15.93 | 22.48 | 34.81 | 27.46 |
| lucas | 20.30 | 7.08 | 37.37 | 29.04 |
| nicolas | 18.88 | 20.68 | 43.78 | 33.78 |
| theo | 6.41 | 18.38 | 44.19 | 24.15 |
| yweweler | 8.80 | 13.60 | 34.36 | 28.04 |
| mean | 15.36 | 17.20 | 39.97 | 28.62 |
| (control: all speakers seen) | 2.41 | 5.38 | 28.75 | 18.60 |

![leave-one-speaker-out](results/figures/loso.png)

### Beam search

Digit error rate with greedy decoding and with prefix beam search (beam 8, no language model), on clean speech and on babble at 5 dB.

| model | greedy clean | beam clean | greedy babble 5 | beam babble 5 |
|---|---|---|---|---|
| BiGRU, no aug | 0.53 | 0.53 | 58.36 | 58.24 |
| BiGRU + speed/SpecAug | 0.73 | 0.69 | 63.09 | 63.13 |
| BiGRU + speed/SpecAug + noise | 0.69 | 0.69 | 51.84 | 51.59 |
| BiGRU, babble + reverb also in training | 0.98 | 0.98 | 27.94 | 27.85 |
| Conformer + speed/SpecAug + noise | 0.77 | 0.77 | 43.35 | 43.39 |
| GRU (streaming) + speed/SpecAug + noise | 10.28 | 10.28 | 71.57 | 71.53 |
| same GRU, 2x training | 2.24 | 2.20 | 63.70 | 63.62 |

The two never differ by more than 0.25 points. CTC output from these models is very peaky (almost every frame is either a confident blank or a confident digit), so the best path and the best label sequence are nearly always the same. A language model would not help either, because the test digit strings are uniformly random. Greedy decoding is used everywhere else.

## Findings

1. On clean speech the three non-streaming models are indistinguishable. All of them land between 0.53% and 0.98% digit error, and the bootstrap intervals overlap, so clean audio cannot rank them. Augmentation does not help on clean speech either.

2. Only training with noise helps against noise. Adding white and pink noise takes the BiGRU from 44.1% to 17.7% at 0 dB white noise and from 28.8% to 11.7% at 0 dB pink noise. Speed perturbation and SpecAugment on their own did nothing for noise (44.3% at 0 dB white), and at 20 dB the BiGRU with them was a bit worse than the plain one (6.0% vs 3.7%). That last gap is from a single seed, so I would not lean on it.

3. Training on white and pink noise only partly carries over to babble. At 10 dB babble the error drops from 34.1% to 24.4%; at 0 dB there is no gain at all (76.8% vs 79.2%). Under babble the errors are mostly substitutions and insertions (deletions are rare), because the model writes down what the background talkers say, and they say the same ten words. When babble from the other training speakers and synthetic reverb go into training (`bigru_matched`), babble error halves at 5 and 10 dB (51.8% to 27.9%, 24.4% to 12.0%) and reverb error at RT60 0.9 s falls from 28.6% to 9.7%. White and pink noise results stay where they were, and clean error moves from 0.69% to 0.98%, inside the intervals. So most of the gap on babble and reverb came from never having heard them. At 0 dB babble the matched model is still wrong on 56% of digits.

4. With the same recipe, the Conformer beats the BiGRU in all 15 corrupted conditions. The biggest margin is under reverberation, which neither model saw in training: 9.8% vs 16.2% at RT60 0.6 s and 19.1% vs 28.6% at 0.9 s. It also converged fastest (training curves above).

5. The streaming GRU needs much more training and still trails. After 15 epochs it was at 10.3% on clean speech. With 30 epochs it reached 2.2%, about three times the bidirectional models, and it is worse in every noisy condition. Its spikes fire a median 29 ms before the end of the digit, so each digit is available almost as soon as it has been spoken, which is what you want from a streaming model.

6. BiGRU timestamps are useless. The BiGRU gets the digits right, but its spikes fire a median 208 ms before the digit even starts, in the pause before it. Conformer spikes fall inside the digit every time. I did not expect a gap this clean. If you need digit times (for highlighting, or to cut the audio), use the Conformer or the streaming GRU.

7. New speakers are the hardest condition in this repo. Averaged over the six held-out speakers, clean error is 15.4% against 2.4% for the control run that had heard every speaker, and it ranges from 6.4% (theo) to 21.9% (george). With five training voices, the model learns those voices about as much as it learns the digits. One result I cannot explain yet: for lucas, error at 10 dB white noise is 7.1%, far lower than his 20.3% on clean audio. My guess is that the noise hides something particular to his recordings, such as the channel or background, but I have not checked.

8. The most common confusion under noise is nine heard as five (9% of all spoken nines across the corrupted conditions, Conformer), then three as two (6%) and eight as six (5%). Nine and five share the same vowel; what separates them is the n versus the f and v, quiet consonants that noise covers first.

## Limitations

- The utterances are synthetic. Real connected speech has coarticulation between digits; here each digit was recorded on its own and pasted next to the others. Error rates on real digit strings would be higher.
- Only six speakers. That is far too few to say anything general about speaker variability, and the leave-one-speaker-out numbers swing a lot from one speaker to the next for that reason.
- The reverberation is a synthetic exponential decay, not a measured or image-method room response, and the babble is made of digits only, which is the hardest possible babble for this task.
- One training seed per configuration. The bootstrap intervals cover test-set sampling but not run-to-run training variance, so differences of a few tenths of a percent on clean speech should not be read as real.
- I did not implement chunked streaming inference. Every model, the GRU included, is decoded on whole utterances, and the only latency evidence is the spike timing table.

Things I would try next: a lightweight speech enhancement front end before the recognizer, training with real recorded noise (MUSAN) and real impulse responses, and a target-speaker approach for the babble case, since that is where every model fails.

## Running it

```bash
git clone https://github.com/Aranya2801/Speech-Recognition.git
cd Speech-Recognition
pip install -e ".[dev,serve]"
bash scripts/fetch_fsdd.sh            # ~10 MB, into data/fsdd
pytest -q                             # offline, uses synthetic tones
```

Recognise a recording with one of the included checkpoints (any sample rate, it is resampled to 8 kHz):

```bash
python -m speechrec.infer checkpoints/bigru_mct.pt my_digits.wav
python -m speechrec.infer checkpoints/conformer_mct.pt my_digits.wav --json
```

`--json` also prints the approximate time of each digit, taken from the CTC spikes.

Browser demo: record from the microphone and get the digits back.

```bash
python -m speechrec.serve --checkpoint checkpoints/conformer_mct.pt
# open http://127.0.0.1:8000
```

![demo](results/figures/demo.png)

The page captures raw PCM with the Web Audio API and builds the WAV in the browser, so the server needs no ffmpeg. The same endpoint works from the command line: `curl --data-binary @my_digits.wav http://127.0.0.1:8000/api/transcribe`. There is also a Dockerfile (`docker compose up`).

Train and evaluate one configuration:

```bash
python -m speechrec.train configs/conformer_mct.yaml
python -m speechrec.evaluate runs/conformer_mct/best.pt
python -m speechrec.train configs/bigru_mct.yaml --set train.epochs=5 model.d_model=128   # override anything
```

Rerun everything and rebuild the tables and figures (about 5 hours on 2 CPU cores):

```bash
bash scripts/run_experiments.sh
```

## Repository layout

```
speechrec/
  data.py        FSDD scan, splits, connected-digit synthesis
  features.py    log-mel filterbank in numpy
  augment.py     white/pink/babble noise, SNR mixing, synthetic RIR, speed, SpecAugment
  vad.py         energy VAD, used for trimming, SNR measurement and splitting long audio
  models.py      conv front end, BiGRU/GRU CTC, Conformer CTC
  decode.py      greedy and prefix beam search
  metrics.py     alignment, S/D/I counts, confusion matrix, bootstrap intervals
  train.py       training loop (YAML config + command-line overrides)
  evaluate.py    the 16-condition test grid
  infer.py       command line recognizer
  serve.py       FastAPI demo
configs/         one YAML per experiment
checkpoints/     bigru_mct.pt and conformer_mct.pt
results/         eval JSON per run, tables.md, figures/
scripts/         dataset download, full experiment run, report
web/index.html   microphone demo page
tests/           pytest suite, runs offline on generated audio
```

## References

- A. Graves, S. Fernández, F. Gomez, J. Schmidhuber. Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks. ICML 2006.
- A. Gulati et al. Conformer: convolution-augmented Transformer for speech recognition. Interspeech 2020.
- D. S. Park et al. SpecAugment: a simple data augmentation method for automatic speech recognition. Interspeech 2019.
- T. Ko, V. Peddinti, D. Povey, S. Khudanpur. Audio augmentation for speech recognition. Interspeech 2015.
- R. G. Leonard. A database for speaker-independent digit recognition. ICASSP 1984.
- H. G. Hirsch, D. Pearce. The Aurora experimental framework for the performance evaluation of speech recognition systems under noisy conditions. ISCA ITRW ASR2000.
- A. Hannun. Sequence modeling with CTC. Distill, 2017. https://distill.pub/2017/ctc
- Z. Jackson et al. Free Spoken Digit Dataset. https://github.com/Jakobovski/free-spoken-digit-dataset

## License

[MIT](LICENSE) © 2026 Aranya Ghosh
