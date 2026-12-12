# local-log-analyzer

[![CI](https://github.com/Javid-Pasebani/local-log-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Javid-Pasebani/local-log-analyzer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Find unusual entries in your logs and get a plain-language explanation, without sending a single
line to the cloud.** Everything runs on a normal CPU: anomaly detection, retrieval of
troubleshooting notes (RAG) and a quantised Llama 3.1 model.

## Why

Logs contain host names, user names, IP addresses and sometimes customer data. Sending them to a
cloud AI service is often not allowed (GDPR, company policy). This tool keeps every step on your
own machine: no API keys, no network calls after the one-time model download.

## How it works

```mermaid
flowchart LR
    A[Log file<br>.log / .txt / .csv] --> B[Parser<br>time + message]
    B --> C[Detector<br>Isolation Forest, LSTM<br>or Transformer]
    C --> D[Most unusual<br>entries]
    Q[Your question] --> R[Retriever<br>MiniLM embeddings]
    D --> R
    K[Troubleshooting notes<br>knowledge/*.md] --> R
    R --> P[Prompt]
    D --> P
    P --> L[Llama 3.1 8B<br>GGUF, CPU]
    L --> O[Cause, severity,<br>next steps]
```

| Step | Module | What it does |
|---|---|---|
| Parse | `parsing.py` | Reads plain text, CSV and BGL logs; joins stack traces to their entry; handles mixed time formats |
| Detect | `detection.py`, `sequence.py` | Scores each entry: higher = more unusual. All detectors share `fit()` and `score()` |
| Retrieve | `retrieval.py` | Embeds the question and the notes, returns the closest notes by cosine similarity |
| Explain | `assistant.py` | Builds one prompt from notes, log lines and question; runs the local LLM through llama.cpp |
| Measure | `evaluation.py` | Time-ordered train / validation / test split on labelled BGL data |

## Quickstart

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Javid-Pasebani/local-log-analyzer.git
cd local-log-analyzer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[llm]"            # without [llm] if you only need detection

python scripts/download_embedder.py                   # 90 MB, for `ask`
python scripts/download_model.py --accept-license     # 4.9 GB, for answers from the LLM
```

`--accept-license` confirms that you accept the
[Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE).
Large files go to `~/.cache/loganalyzer`. Change this in `config.yaml` or with the environment
variables in `.env.example`.

On Linux, `pip install torch --index-url https://download.pytorch.org/whl/cpu` before the install
above saves about 2 GB, because the default PyTorch build includes GPU libraries.

## Usage

Find unusual entries (works without any download):

```text
$ loganalyzer detect tests/fixtures/sample_bgl.log --limit 5
10 of 500 entries look unusual (isolation-forest)
  0.745  2024-01-01 00:19:04  KERNEL FATAL memory error at address 0x00000521
  0.745  2024-01-01 00:58:51  KERNEL FATAL memory error at address 0x00001101
  0.745  2024-01-01 01:59:29  KERNEL FATAL memory error at address 0x00002181
  0.717  2024-01-01 00:52:37  KERNEL FATAL memory error at address 0x00000dda
  0.713  2024-01-01 00:24:48  KERNEL FATAL network link failed after 686 retries
```

Options: `--detector lstm|transformer`, `--contamination 0.05` (share of entries to flag),
`--output found.csv`.

Ask a question. `--no-llm` shows only the notes that retrieval found:

```text
$ loganalyzer ask "Why did the network link fail?" --no-llm
Notes used:
  0.63  Network link failures (network.md)
  0.30  Timeouts and refused connections (network.md)
  0.25  Service crashes and restarts (software.md)
...
```

Without `--no-llm`, the notes and question go to the local Llama model. Add
`--log your.log` to include that log's most unusual entries in the prompt.

To use your own troubleshooting knowledge, add Markdown files to `knowledge/`. Each `## ` heading
becomes one note.

## Evaluation

Dataset: [BGL](https://github.com/logpai/loghub) (BlueGene/L supercomputer), 4,747,963 lines,
7.34% labelled as alerts. Run it yourself with `python scripts/download_data.py` and
`loganalyzer evaluate`.

Method: the log is split **by time**, not randomly: the first 60% for training, the next 20% to
choose each detector's threshold, and the last 20% (949,593 lines) for the test. The unsupervised
detectors train on normal lines only. Each detector ran with 3 seeds; the table shows the mean.

| Detector | Learns from | Precision | Recall | F1 | AUROC | Train (s) | Test (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Random Forest | labels (reference) | 0.55 | 0.72 | **0.62** | 0.95 | 1.6 | 5.8 |
| Isolation Forest | normal lines | 0.11 | 0.81 | 0.19 | 0.76 | 1.7 | 10.7 |
| LSTM | normal lines | 0.06 | 1.00 | 0.11 | 0.60 | 17.3 | 5.9 |
| Transformer | normal lines | 0.06 | 1.00 | 0.11 | 0.60 | 83.1 | 11.3 |

CPU: AMD Ryzen 9 7940HX, 32 GB RAM. Training uses at most 200,000 lines or windows.

**What this shows:**

- Random Forest is a reference, not a fair competitor: it is the only model that sees alert
  labels during training. In real systems such labels are rare.
- Isolation Forest finds 81% of the alerts but raises many false alarms.
- LSTM and Transformer barely work on this split: flagging every test line would already give
  F1 0.09. The reason is **drift**: 57% of the normal lines in the validation period and 81% in
  the test period are message types that never appeared in the training period, so they look as
  unusual as real alerts.

## Limitations and next steps

- The LSTM and Transformer need periodic retraining to cope with drift.
- The features for Isolation Forest are simple (length, digits, upper case, error words).
- Syslog lines (`Aug 12 15:01:22`) have no year, so they keep an empty timestamp.
- Next: Docker image, periodic retraining, a log template parser such as Drain.

## Development

```bash
pip install -e ".[dev]"
pytest              # 57 tests, a few seconds; the LLM and embedder are replaced by fakes
ruff check .        # lint
ruff format .       # format
```

GitHub Actions runs `ruff` and `pytest` on Python 3.10 and 3.12 for every push. Please add a test
for every bug fix and new feature.

## Licences of third-party files

This repository contains neither the dataset nor the models.

- **BGL dataset**, from [Loghub](https://github.com/logpai/loghub). Its
  [licence notice](https://github.com/logpai/loghub/blob/master/LICENSE) makes it available for
  research or academic work and asks users to cite Loghub. The
  [Zenodo record](https://zenodo.org/records/8196385) lists CC BY 4.0. Check both before any
  commercial use.
  - Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. *Loghub: A Large Collection of
    System Log Datasets for AI-driven Log Analytics.* ISSRE, 2023.
  - Adam J. Oliner, Jon Stearley. *What Supercomputers Say: A Study of Five System Logs.* DSN, 2007.
- **Llama 3.1 8B Instruct**, under the
  [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE).
  Built with Llama.
- **all-MiniLM-L6-v2** embedding model, Apache 2.0.
- `tests/fixtures/sample_bgl.log` is synthetic. It copies the BGL line format, not its data.

## Licence

MIT, see [LICENSE](LICENSE).
