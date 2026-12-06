# Changelog

## 2.0.0 - 2026-12-06

Rewrote the repository around a recognizer that actually runs. Before this, the repo held only a README, compose files and a mockup screenshot for a much larger platform that was never implemented; those are gone.

Added
- `speechrec` package: connected-digit synthesis from FSDD, log-mel features, white/pink/babble noise, synthetic reverberation, speed perturbation, SpecAugment, BiGRU / GRU / Conformer CTC models, greedy and prefix beam decoding, S/D/I scoring.
- Experiment configs, a script that reruns every experiment, and the evaluation outputs in `results/`.
- Leave-one-speaker-out evaluation over all six FSDD speakers.
- `speechrec.infer` command line tool and a small FastAPI + browser microphone demo.
- Test suite (runs offline on synthetic audio), Dockerfile.

## 1.0.0 - 2026-01-15

- First commit: README and configuration only.
