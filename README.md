# market-dynamic

Liquidity and order flow in CME futures around FOMC announcements.

This project studies how the order book of CME futures behaves around FOMC statements (14:00 ET), using tick-level data from Databento (GLBX.MDP3: MBP-10, MBO, trades). It asks two questions:

- **RQ1:** Do liquidity providers withdraw from the book before the announcement?
- **RQ2:** Does pre-announcement order flow predict the direction of the policy surprise?

Instruments include Fed Funds (ZQ), SOFR (SR3), Treasury (ZT, ZF, ZN, ZB) and equity index (ES, NQ) futures. FOMC days are compared with matched control days.

## Repository layout

| Path | Contents |
|---|---|
| `src/p116/` | Data pipeline: event table, contract selection, control days, download, feature extraction, QA |
| `analysis/p116a/` | Analysis: panel construction, abnormal measures, surprises, RQ1, RQ2, robustness checks |
| `tests/` | Tests (pytest) |
| `slides/` | Presentation deck |
| `config.yaml` | Pipeline configuration |
| `analysis.yaml` | Analysis configuration |

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
```

## Usage

Run the analysis and the tests:

```bash
make analysis
make test
```

Data files are not included in this repository. The analysis expects the feature tables in `data/features/` and the event and calendar files in `data/meta/` and `data/input/`. Rebuilding the data with the pipeline requires a Databento API key in the `DATABENTO_API_KEY` environment variable.
