# Assets Wealth Investor Agentic System

This repository uses a team-oriented structure for building the Assets Wealth
Investor Agentic System. Each agent has a clear owner and workspace, while shared
components remain separate and easy to review.

## File structure

```text
Assets-Wealth-Investor-Agentic-System/
|-- .env.example
|-- .gitignore
|-- README.md
|-- configs/
|-- data/
|   |-- external/
|   |-- interim/
|   |-- live/
|   |-- processed/
|   `-- raw/
|-- docs/
|-- models/
|-- notebooks/
|-- scripts/
|-- src/
|   `-- wealth_investor/
|       |-- agents/
|       |   |-- data_agent/
|       |   |-- analysis_agent/
|       |   |-- decision_agent/
|       |   `-- safety_guard/
|       |-- app/
|       |-- pipeline/
|       |-- portfolio/
|       |-- reporting/
|       `-- shared/
`-- tests/
    |-- fixtures/
    |-- integration/
    `-- unit/
        |-- data_agent/
        |-- analysis_agent/
        |-- decision_agent/
        |-- safety_guard/
        `-- portfolio/
```

## Folder explanation

### `configs/`

Contains project configuration, including live asset subscriptions, aggregation
intervals, model options, and default user safety rules. `configs/data_live.json`
is the active Data Agent configuration. API keys belong only in environment
variables or a local `.env` file; never place them in a committed configuration.

### `data/`

Stores datasets according to their processing stage:

- `raw/`: original data exactly as collected from its source.
- `live/`: the ignored SQLite database produced from incoming live events.
- `interim/`: partially cleaned or transformed data.
- `processed/`: final datasets ready for analysis or model training.
- `external/`: externally maintained reference data, such as published bank
  interest rates.

### `docs/`

Contains project documentation, architecture decisions, data definitions, diagrams,
meeting notes, and report material.

### `models/`

Contains trained machine-learning models and related model artifacts.

### `notebooks/`

Contains Jupyter notebooks used for exploration, experiments, charts, and model
comparison. Reusable project work should later be moved into the appropriate
folder under `src/wealth_investor/`.

### `scripts/`

Contains command-line entry points for repeatable tasks. Scripts only call code
from `src/` and contain no project logic.

### `src/wealth_investor/`

Contains the main project implementation.

#### `agents/`

All code belonging to an agent, including its helpers, lives inside that agent's
folder.

| Folder | Owner | Responsibility |
| --- | --- | --- |
| `data_agent/` | Person 1 | Data providers, cleaning, and sentiment analysis |
| `analysis_agent/` | Person 2 | Features, ML training and prediction, and risk analysis |
| `decision_agent/` | Person 3 | LLM goal parsing, prompts, allocation, and explanations |
| `safety_guard/` | Person 4 | Rule checks and approve-or-block decisions |

#### Supporting folders

- `app/`: Streamlit UI only, with no project logic.
- `pipeline/`: connects the agents, controls the block-to-revise loop, and halts
  processing when the stop-loss is triggered.
- `portfolio/`: Person 4's portfolio state, simulator, backtester, and baselines.
- `reporting/`: ROI, drawdown, volatility, RMSE/MAE, and charts.
- `shared/`: Pydantic schemas exchanged between agents, settings, and constants.

### `tests/`

- `unit/`: tests each agent and the portfolio simulator independently.
- `integration/`: includes a full pipeline run that checks no user rule is ever
  broken.
- `fixtures/`: contains sample data and an example user profile for tests.

## Team rules

1. Add implementation files only inside the appropriate `src/wealth_investor/` folder.
2. Keep each agent's work inside its assigned agent folder. Do not create separate top-level folders for code that belongs to one agent.
3. If code is needed by more than one agent, put it in `shared/` instead of copying it between agents.
4. Agents exchange data only through the schemas defined in `shared/`.
5. Keep original, cleaned, and processed datasets in their matching data folders.
6. Add tests under the matching folder in `tests/`.
7. Do not commit API keys, passwords, large datasets, or personal environment files.
8. Discuss changes to `shared/`, `pipeline/`, or the folder structure before merging them into `main`.

Empty folders contain `.gitkeep` placeholder files so Git can track the structure
before implementation begins.

## Data Agent

The Data Agent collects three types of USD investment data:

- Live market trades from Finnhub WebSocket.
- Company news from Finnhub REST API with VADER headline sentiment.
- Banque Misr USD savings rates from the bank's official rate-sheet PDF.

SQLite is an output and audit store. Saved prices are never used as the source of
live market data.

### Data flow

```text
Finnhub WebSocket -> validation -> deduplication -> 60-second bars -> SQLite
Finnhub company news -> deduplication -> sentiment classification -> SQLite
Banque Misr official PDF -> rate extraction -> validation -> SQLite
```

### Configured assets

- SPDR S&P 500 ETF Trust (`SPY`)
- Invesco QQQ Trust (`QQQ`)
- Vanguard Real Estate ETF (`VNQ`)
- SPDR Gold Shares (`GLD`)
- Apple Inc. (`AAPL`)

All configured market assets are US-listed. During weekends and US market
closures, the Data Agent continues running but normally produces no new market
trades or bars. Downstream agents must treat this state as `MARKET_CLOSED` or
`NO_ACTION`, not as a zero price.

### Update frequencies

| Data | Update method | Frequency |
| --- | --- | --- |
| Market trades | Finnhub WebSocket | Continuous |
| OHLCV market bars | In-memory aggregation | Every active 60-second window |
| Company news | Finnhub REST API | Every 15 minutes |
| News sentiment | VADER | When a new article arrives |
| USD savings rates | Banque Misr official PDF | Daily |

The entire project uses USD. The Data Agent does not perform USD/EGP conversion.

### Setup

Create `.env` in the repository root:

```text
FINNHUB_API_KEY=your-key-here
```

Run these commands from the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r src\wealth_investor\agents\data_agent\requirements.txt
python src\wealth_investor\agents\data_agent\collect_market_data.py
```

The process runs continuously until `Ctrl+C` is pressed. Run only one Data Agent
instance per Finnhub API key.

### SQLite output

The database is created at `data/live/market_data.sqlite3`.

| Table | Purpose |
| --- | --- |
| `assets` | Asset names, types, and currencies |
| `live_trades` | Validated WebSocket trade events |
| `market_bars` | Completed 60-second OHLCV bars |
| `financial_news` | Deduplicated articles and sentiment scores |
| `bank_savings_rates` | Verified USD savings products and balance tiers |

The Analysis Agent should use `market_bars`, `financial_news`, and
`bank_savings_rates`. It should not use `live_trades` as its normal input.

#### Market-bar contract

| Column | Meaning |
| --- | --- |
| `symbol` | Finnhub asset symbol |
| `interval_seconds` | Bar duration, currently 60 seconds |
| `window_start`, `window_end` | UTC aggregation-window boundaries |
| `open`, `high`, `low`, `close` | Prices calculated from live trades |
| `volume` | Total received trade volume |
| `trade_count` | Number of accepted trades |
| `source` | Market-data provider |

The live schema does not contain `adjusted_close` or `daily_return`. The Analysis
Agent should calculate interval returns from consecutive `close` values.

### Financial-news sentiment

The agent retrieves recent news for `SPY`, `QQQ`, `VNQ`, `GLD`, and `AAPL`.
Each headline receives:

- A `positive`, `neutral`, or `negative` label.
- A sentiment score from `-1` to `1`.
- Its asset symbol, publication timestamp, source, and URL.

### USD savings rates

The agent downloads Banque Misr's official interest-rate PDF daily and extracts
the Al Mongez USD savings tiers. The committed
`configs/bank_savings_rates.json` file is a verified fallback if the bank website
is temporarily unavailable.

The current official tiers are effective November 19, 2026:

| Eligible USD balance | Annual rate | Payment frequency |
| --- | ---: | --- |
| 100 to below 5,000 | 1.66073% | Monthly |
| 5,000 to below 10,000 | 1.76073% | Monthly |
| 10,000 to 20,000 | 1.76073% | Monthly |

### Tests

The tests do not require a Finnhub key or an internet connection:

```powershell
python -m pytest tests\unit\data_agent -q
```

Expected result:

```text
14 passed
```

The tests cover configuration, API-key loading, live-trade validation,
deduplication, OHLCV aggregation, SQLite persistence, news sentiment, savings-rate
validation, and official PDF parsing.

### Analysis Agent handoff

The next agent should:

1. Read recent completed rows from `market_bars`.
2. Calculate returns from consecutive closing prices.
3. Read recent sentiment from `financial_news`.
4. Read the applicable balance tier from `bank_savings_rates`.
5. Wait for enough bars before calculating forecasts or risk metrics.
6. Treat missing or stale market data as `NO_ACTION`, never as a zero price.

## Full workflow (debate, decision, safety)

```text
Technical (existing live Data Agent) ─┐
Fundamental (yfinance, daily) ────────┼─▶ SQLite ─▶ Analysis Agent ─▶ AnalysisResult adapter
Social sentiment (SentiSense/StockTwits)┘
   ─▶ Bull vs Bear debate per asset ─▶ judge rating ─▶ debate-aware Decision Agent
   ─▶ Safety Guard (block → revise loop) ─▶ recommendation + explanation
```

| New module | Role |
|---|---|
| `src/wealth_investor/common/` | shared schemas, settings (`config.py`), free LLM client (Groq + Gemini) |
| `src/wealth_investor/data_agents/` | fundamental agent, social sentiment, runner (runs all three in parallel) |
| `agents/analysis_agent/result_adapter.py` | packages Analysis output + SQLite data as `AnalysisResult` |
| `src/wealth_investor/research/` | Bull/Bear negotiation (rule engine; optional LLM wording) |
| `agents/decision_agent_ext/` | judge, debate-aware wrapper, Safety Guard loop, recommendation, LLM explain/chat |
| `src/wealth_investor/orchestrator.py` | runs everything end to end |

Existing agent code is not modified; new modules only call it.

```powershell
copy .env.example .env    # then fill in the free keys
$env:PYTHONPATH="src"
python -m wealth_investor.data_agents.runner --once        # fundamentals + social once
python -m wealth_investor.data_agents.runner               # all three data agents, until Ctrl+C
python orchestrator.py --profile moderate --no-llm         # end to end, template text
python orchestrator.py --goal "I want growth but can't lose more than 10%" --chat
python orchestrator.py --profile moderate --no-llm --offline   # no network: cached history
```

### Credits

The Bull/Bear researcher debate and the five-level judge scale are re-implemented
from the design of [TradingAgents](https://github.com/TauricResearch/TradingAgents)
(TauricResearch, Apache-2.0), with explicit argument weights so outcomes are computed,
not generated.
