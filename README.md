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
| `src/wealth_investor/orchestrator.py` | runs the agent workflow through LangGraph |
| `src/wealth_investor/pipeline/workflow_graph.py` | defines the agent handoffs and Safety Guard revision routes |

Open **Agent workflow** on the Streamlit results page to see the graph that
runs the orchestrator, including the route from a blocked plan through revision
and back to the Safety Guard.

```powershell
python -m pip install -r src\wealth_investor\common\requirements.txt
copy .env.example .env    # then fill in the free keys
$env:PYTHONPATH="src"
python -m wealth_investor.data_agents.runner --once        # fundamentals + social once
python -m wealth_investor.data_agents.runner               # all three data agents, until Ctrl+C
python orchestrator.py --profile moderate --no-llm         # end to end, template text
python orchestrator.py --goal "I want growth but can't lose more than 10%" --chat
python orchestrator.py --profile moderate --no-llm --offline   # no network: cached history
```

## Run the project with the UI

The Streamlit app runs the whole chain (data, analysis, Bull/Bear debate,
decision, Safety Guard, recommendation, explanation) from the browser.
Nothing is bought or sold. Run every command from the repository root in
PowerShell.

### 1. Install (first time only)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install `
  -r src\wealth_investor\common\requirements.txt `
  -r src\wealth_investor\agents\data_agent\requirements.txt `
  -r src\wealth_investor\agents\analysis_agent\requirements.txt `
  -r src\wealth_investor\agents\decision_agent\requirements.txt `
  -r src\wealth_investor\app\requirements.txt
```

### 2. Add the keys

```powershell
copy .env.example .env
```

Fill in the free keys in `.env`. All of them are optional:

| Key | Used for | Without it |
|---|---|---|
| `GROQ_API_KEY` (or `GEMINI_API_KEY`) | reading the goal sentence, debate wording, plan explanation, chat | rule-based parsing and template text |
| `FINNHUB_API_KEY` | live prices and news | no live quotes or news sentiment |
| `SENTISENSE_API_KEY` | social sentiment | StockTwits, or no social score |

### 3. Collect data (optional, recommended)

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH="src"
python -m wealth_investor.data_agents.runner --once     # fundamentals + social once
```

For live market data keep the data agents running in a second terminal:

```powershell
python -m wealth_investor.data_agents.runner            # until Ctrl+C
```

Without this step the app still runs; it shows "no heartbeat" notices.

### 4. Start the app

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src\wealth_investor\app\streamlit_app.py
```

It opens at <http://localhost:8501>.

### 5. Use it

| Tab | What it does |
|---|---|
| **Run the agents** | Write a goal (or click an example) and press **Run the agents** |
| **My portfolio** | Presets, risk level, allowed asset types, money limits, stop-loss |
| **Market data** | Live quotes, price history, news and data-feed status |
| **Tests** | Runs pytest from the browser, by agent or all at once |

After a run, the results show:

- the Safety Guard verdict, approved steps, cash left and safety rounds;
- the plan in words (language model or template);
- tabs: **Debates**, **Decision**, **Safety rounds**, **Analysis**;
- **Ask about this plan**: a chat that answers from this run's numbers only.

Toggles on the **Run the agents** page:

- **Use the language model**: needs a key in `.env`.
- **Use cached prices only**: no download; uses the history saved in SQLite
  by an earlier online run.

### 6. Scenarios to try

| Scenario | How | Expected |
|---|---|---|
| Normal run | My portfolio → **Fresh start**, risk **moderate**, Run | Approved plan with debates and safety rounds |
| Too concentrated | Preset **Too concentrated**, Run | Part of SPY is sold to respect the one-asset limit |
| Stop-loss | Preset **Drawdown drill**, Run | Trading is halted; no trades and no recommendations |
| Offline | Turn on **Use cached prices only** | Runs from saved history |

### Filling data gaps (when the PC was off)

The live Data Agent saves only what arrives while it runs. The gap sync
(`src/wealth_investor/data_agents/sync.py`) fetches what was missed and stores it
in the same tables, so the history has no holes. A bookmark per dataset and
stock (table `sync_state`) records how far the data is complete; each run starts
from there.

| Data | Source | How far back a gap can be filled |
|---|---|---|
| News + headline sentiment | Finnhub (`FINNHUB_API_KEY`) | up to 365 days |
| 1-minute price bars | Yahoo Finance | about 29 days; minutes the live agent already saved are kept |
| Daily closes | Yahoo Finance | no limit; only new days are added |
| Savings rates | the live agent's latest rate | every rate seen is kept in `bank_savings_rate_history` |
| Exchange rates (EGP) | Central Bank of Egypt historical-data page | from 25 Nov 2014; buy and sell for 9 currencies in `cbe_exchange_rates` |

It runs automatically when the data agents start (then every 6 hours) and when
the app starts. The profile page shows how far each dataset is complete and has
an **Update market data now** button. To run it by hand:

```powershell
$env:PYTHONPATH="src"
python -m wealth_investor.data_agents.sync
```

Fundamentals, social sentiment and individual live trades are snapshots of the
moment and cannot be fetched for past days.

### The Decision Agent's reasoning and chat

After a run, the result page shows **Why the Decision Agent chose this**: a
plain-language explanation, each decision with its reason, what was not
bought and why, the Bull vs Bear debate behind each rating, and the Safety
Guard rounds. Below it, **Ask the Decision Agent** answers questions about the
plan; asking for a change ("less risk", "add gold") re-runs the plan only
after you press **Yes**.

The explanation and the chat use a language model when an API key is in `.env`:

```text
GROQ_API_KEY=your-key     # free key from console.groq.com (used first)
GEMINI_API_KEY=your-key   # optional backup, from aistudio.google.com
```

Restart the app after editing `.env`. The review page then shows **Explain
with the language model** switched on. The model only rewords facts the agents
computed: a reply containing a number the agents did not produce is discarded
and template text is shown instead. Without a key everything still works with
template text.

### User accounts and the user database

The app asks you to sign in or create an account first. User data is kept in
its own SQLite file, apart from the agents' market data:

| File | Holds |
|---|---|
| `data/live/market_data.sqlite3` | market data only: prices, news, fundamentals, sentiment |
| `data/users/wealthguard_users.sqlite3` | accounts, saved goals, plan history, each user's practice portfolio |

| Table | Contents |
|---|---|
| `users` | username (unique, case-insensitive), salted scrypt password hash, created / last sign-in time |
| `user_goals` | every goal a user submitted and the settings read from it; the latest one fills the goal box |
| `plan_runs` | every plan the agents produced: settings, Safety Guard verdict, trades, explanation, when it was applied |
| `paper_accounts`, `paper_trades`, `paper_values` | one practice portfolio per user: starting cash, trades, value history |

- Passwords are never stored, only their hashes. Each user sees only their own data.
- The first account created takes over the practice portfolio that older
  versions kept in `market_data.sqlite3`; the market database is only read.
- `data/users/` is git-ignored, so accounts never reach GitHub.
- Code: `src/wealth_investor/users/` (database and accounts) and
  `src/wealth_investor/portfolio/paper.py` (per-user practice portfolio).

### Run the tests from the terminal

```powershell
$env:PYTHONPATH="src"
python -m pytest -q
```

### Credits

The Bull/Bear researcher debate and the five-level judge scale are re-implemented
from the design of [TradingAgents](https://github.com/TauricResearch/TradingAgents)
(TauricResearch, Apache-2.0), with explicit argument weights so outcomes are computed,
not generated.
