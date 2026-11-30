# WealthGuard AI — The Whole Project, Explained From Scratch

Branch `Mekawy_updated`, 29 Nov 2026. Course: Designing Intelligent Agents.

This guide assumes you know nothing about the project. **Part A** explains what the system does, each asset it
can invest in, and each agent, using real numbers from this week's data. **Part B** lists what was built on
this branch, how to run it, and what is still open.

---

# Part A — Understanding the system

## A1. The idea in one paragraph

A person says something like *"I have $100,000, I want growth but I don't want big risks."* WealthGuard
decides how much to put into each of five US investments and how much to leave in a bank savings account.
It doesn't rely on one big program. It uses a **team of small agents**, each with one job:
- some agents **collect data**;
- one **learns** from past prices to forecast;
- two **argue** for and against each investment;
- one **decides** the split;
- one **checks the rules** and can veto.

Finally, the plan is explained to the person in plain language, and they can ask follow-up questions.

```
 (1) DATA AGENTS (run in parallel, all write into one SQLite database)
     Technical: live prices │ Fundamental: P/E, dividends, savings rate │ Sentiment: news + social mood
                                         │
                                         ▼
 (2) ANALYSIS AGENT  ── learns from past prices, forecasts the next day, measures risk
                                         │
                                         ▼
 (3) BULL  ◀──── debate per asset ────▶  BEAR        ──▶ JUDGE gives a rating (Buy … Sell)
                                         │
                                         ▼
 (4) DECISION AGENT  ── picks the split that gives the best return for the risk the user accepts
                                         │  ▲
                                         ▼  │ "revise" (shrink or drop the action that broke a rule)
 (5) SAFETY GUARD    ── checks hard rules: approves, blocks, or halts everything
                                         │
                                         ▼
 OUTPUT: approved plan + plain-language explanation + one optional "what if you relaxed a rule" suggestion
```

---

## A2. What the system can invest in

There are six choices: five investments traded in the US, plus cash in the bank.

| Symbol | What it is, simply | How you make money | Risk | What makes it special for our agents |
|---|---|---|---|---|
| **SPY** | One share holds a tiny piece of the 500 biggest US companies | Price goes up + small dividends | Medium (very spread out) | The "average market". Has a P/E and a dividend |
| **QQQ** | The 100 biggest Nasdaq companies, mostly tech | Mostly price growth | Higher (swings more than SPY) | Tiny dividend, so the Bear often says "the dividend is below savings" |
| **VNQ** | Companies that own buildings (offices, flats, warehouses) and pay out rent | Rent paid as dividends + price | Medium-high (hurt when interest rates rise) | Its **dividend yield** is the main fundamental |
| **GLD** | A claim on real gold stored in vaults | Only if the gold price rises | Medium (often a safe haven) | **No earnings, no dividend**, so the Bull has few arguments |
| **AAPL** | One single company: Apple | Price + small dividend | Higher (one company) | Full fundamentals (P/E, earnings, dividend) |
| **Savings** | Banque Misr USD savings account | Fixed interest | Lowest | **The benchmark**: an investment must beat this to be worth the risk |

**Real values this week** (savings rate = **1.76%** a year):

| | Forecast (yearly) | Volatility | Worst past fall | News mood (articles) | Dividend | Earnings yield |
|---|---|---|---|---|---|---|
| AAPL | +39.5% | 26% | −33% | +0.17 (73) | 0.3% | 2.5% |
| SPY | −47.2% | 15% | −19% | +0.12 (58) | 1.0% | 4.3% |
| QQQ | −7.8% | 21% | −23% | +0.10 (53) | 0.45% | 3.7% |
| VNQ | +0.6% | 17% | −22% | −0.08 (3) | 3.6% | 3.3% |
| GLD | −19.8% | 21% | −35% | +0.32 (6) | — | — |

The yearly forecast is the next-day forecast × 252 trading days, which is why some numbers look extreme.
All forecasts had low confidence this week (0.00 to 0.15), and the debate takes that into account.

---

## A3. The agents, one by one

Each section covers what the agent is in course terms, what goes in, what comes out, and an example.

### Step 1 — The three data agents ("reactive agents")
A reactive agent senses its environment and responds; it doesn't plan. These three run **at the same time**
(in parallel threads, started by `data_agents/runner.py`) and all write into one SQLite database,
`data/live/market_data.sqlite3`. If one fails (for example a website is down), the others continue. Each
writes a **heartbeat** row so the system can warn when data is old.

| Agent | What it senses | Source (free) | How often | Database tables |
|---|---|---|---|---|
| **Technical** | Every live trade of the 5 symbols, cleaned, de-duplicated and grouped into 1-minute price bars | Finnhub WebSocket | Live (only while the US market is open) | `live_trades`, `market_bars` |
| **Fundamental** | P/E ratio and dividend yield of each asset; the bank's savings rate | yfinance; Banque Misr PDF | Daily | `fundamentals`, `bank_savings_rates` |
| **Sentiment** | News headlines scored by VADER from −1 (negative) to +1 (positive); social-media mood | Finnhub news; SentiSense, then StockTwits as fallback | News every 15 min; social daily | `financial_news`, `social_sentiment`, `social_posts` |

*Example:* the news "Apple beats earnings expectations" scores about +0.6. AAPL's average over 73 articles
this week is +0.17, which counts as positive (the threshold is +0.05).

### Step 2 — The Analysis Agent ("learning agent")
A learning agent improves its predictions from data. This one:
1. Downloads daily prices since 2023.
2. Trains **two models**, Linear Regression and Random Forest, on the last 5 days' returns to predict the
   next day's return.
3. Tests both models on the most recent 20% of the data and keeps whichever has the smaller error (RMSE).
4. Measures risk: **volatility** (how much the price swings in a year) and **max drawdown** (the worst fall
   from a peak).

A new **adapter** (`result_adapter.py`) then joins this with the database data into one record per asset,
`AnalysisResult`:
- `expected_return` = next-day forecast × 252 (a yearly figure)
- `confidence` = |forecast| / (|forecast| + typical error). This is near 0 when the model's error is bigger
  than its forecast.
- `earnings_yield` = 1 / P/E. A P/E of 40 gives 2.5%: what the company earns per $ of share price.

### Step 3 — Bull and Bear researchers ("negotiating agents")
These are two agents with **opposite goals**. The **Bull** wants the asset rated *Buy* and the **Bear**
wants it rated *Sell*. They debate each asset on a shared board, and each argument has a **weight** (how
strong it is):

| Bull arguments (case for buying) | Wt | Bear arguments (case against) | Wt |
|---|---|---|---|
| Forecast is positive | 2 | Volatility above 25% | 2 |
| Forecast beats savings | 1 | Fell more than 20% from a past peak | 2 |
| News mood positive | 1 | Forecast unreliable (error bigger than forecast) | 1 |
| Social mood positive | 1 | Mood contradicts the forecast | 1 |
| Income yield beats savings | 1 | Confidence below 0.3 | 1 |
| Volatility below 15% | 1 | Savings beats the forecast | 1 |
| Confidence at least 0.6 | 1 | Dividend below savings | 1 |

An argument only exists if the data supports it. GLD has no dividend, so no "yield" argument exists for it.

**On each turn a side does one of these:**
- **Attack**: answer one opposing argument it has a counter for. The answered argument loses half its weight.
  Example: Bear says "volatile" (2) and Bull answers "but its yield pays you while you wait", so "volatile"
  drops to 1.
- **Propose**: add up to 2 new arguments (the strongest first).
- **Pass**: nothing left to add or answer. This is an *implicit concession*.

**Rules of the debate:**
- Bull speaks first and turns alternate.
- 2 rounds, so 4 turns.
- After that the **Bull gets one closing turn**, in which it may only answer and may not add new points.
  The closing turn exists because otherwise the Bear always has the last word.
- If both sides pass one after the other, the debate stops early.
- An argument can be answered only once.
- An argument that was answered can't be used to attack.

**What if a side runs out of things to say?** It passes. Its existing points stay on the board, the other
side carries on, and the final score decides. There is no "agree" move. Losing simply means having fewer
points left.

**Real example: AAPL this week**

| Turn | Who | What happened | Bull vs Bear |
|---|---|---|---|
| 1 | Bull | Proposes "forecast +39.5%" (2) and "beats 1.76% savings" (1) | 3 vs 0 |
| 2 | Bear | **Answers** "forecast" with "it fell 33% before" (2 → 1). Proposes "volatile 26%" (2) and "fell 33%" (2) | 2 vs 4 |
| 3 | Bull | **Answers** "volatile" with "earnings yield 2.5% beats savings" (2 → 1). Proposes news + social mood | 4 vs 3 |
| 4 | Bear | **Answers** "beats savings" with "dividend 0.3% is below savings" (1 → 0.5). Proposes "forecast unreliable" + "low confidence" | 3.5 vs 5 |
| Closing | Bull | **Answers** "forecast unreliable" with "the news mood is positive" (1 → 0.5) | **3.5 vs 4.5** |

**Real example: GLD, where the Bull runs out.** The Bull has only one argument, positive news. The Bear
answers it with "mood contradicts the negative forecast" (1 → 0.5). The Bull has nothing else, so it passes
twice, and the Bear keeps adding points: **0.5 vs 5 → Sell**.

The text of each turn can optionally be written by an LLM (the Bull and Bear use different models), but the
**moves and scores always come from the rules**. If the LLM writes a number that isn't in the data, its text
is thrown away and a template is used instead.

### The Judge (part of the Decision Agent)
The judge turns the final scores into a rating with `net = (Bull − Bear) / (Bull + Bear)`:

| net | Rating | Effect on the Decision Agent |
|---|---|---|
| ≥ 0.5 | Buy | expected return × 1.2 |
| ≥ 0.2 | Overweight | × 1.1 |
| between −0.2 and 0.2 | Hold | × 1.0 (unchanged) |
| > −0.5 | Underweight | × 0.8 |
| ≤ −0.5 | Sell | removed from the choices |

AAPL: (3.5 − 4.5) / 8 = −0.125 → **Hold**. GLD: (0.5 − 5) / 5.5 = −0.82 → **Sell**.

**This week's ratings:**
- AAPL: Hold (3.5 vs 4.5)
- SPY: Underweight (2 vs 3)
- QQQ: Underweight (2 vs 4)
- VNQ: Underweight (2 vs 4.5)
- GLD: Sell (0.5 vs 5)

### Step 4 — The Decision Agent ("utility-based agent")
A utility-based agent picks the option with the highest **utility** (its score of how good an outcome is):

```
utility = expected yearly return − λ × volatility²
λ = 4 (conservative), 2 (moderate), 1 (aggressive)   ← how much the user dislikes risk
```
*Example (moderate, λ = 2):*
- An asset with a 10% return and 20% volatility: utility = 0.10 − 2 × 0.04 = **0.02**.
- Savings: 1.76% with 0 volatility, so utility = **0.0176**.

The asset wins, narrowly. If the same user were conservative (λ = 4), the asset would score −0.06 and
savings would win.

The agent then:
1. Ranks the assets by utility. Assets the user excluded and assets rated Sell are removed.
2. Fills the best ones first, within the user's limits.

The default limits come from the user's risk level:

| | Conservative | Moderate | Aggressive |
|---|---|---|---|
| Max share in one asset | 30% | 40% | 50% |
| Stop-loss (halt after a fall of) | 5% | 10% | 20% |
| Max size of one trade | 20% of balance | 20% | 20% |

Whatever isn't invested goes to savings.

The **LLM** (Groq, free) helps the Decision Agent in three ways:
- **Understand**: it turns the user's sentence into a profile (risk level, exclusions). If the LLM fails,
  keyword rules are used.
- **Explain**: it writes the explanation from a fact sheet. If the text contains any number that isn't in
  the fact sheet, it's rejected and a template is used.
- **Converse**: it answers follow-up questions such as "why not gold?" and understands requests such as
  "exclude gold" or "accept the recommendation". These are confirmed with the user before re-running.

### Step 5 — The Safety Guard ("rule-based agent")
This agent follows fixed rules and never "thinks". It checks every proposed action in this order:

| Rule | Meaning | Result |
|---|---|---|
| `STOP_LOSS_HALT` | The portfolio has fallen more than the stop-loss | **HALTED**: everything stops |
| `ASSET_NOT_ALLOWED` | The user excluded this kind of asset | BLOCKED |
| `TRANSACTION_LIMIT` | A single trade is too big | BLOCKED |
| `ASSET_SHARE_LIMIT` | Too much would sit in one asset | BLOCKED |
| `INSUFFICIENT_BALANCE` | Not enough money for the trade | BLOCKED |

**Decision ↔ Safety negotiation:**
- The Decision Agent **proposes**, and the Guard **objects** with a rule code.
- The Decision Agent **concedes** by shrinking or dropping that action, then proposes again.
- This repeats up to 5 rounds, until the plan is APPROVED or HALTED.

*Example:* buy $30,000 of AAPL with a $20,000 trade limit → BLOCKED (`TRANSACTION_LIMIT`) → revised to
$20,000 → APPROVED.

### The outside-constraint recommendation (user ↔ Decision Agent)
After the approved plan, the agent tries relaxing **one** of the user's own preferences at a time:
- one risk level higher;
- allow one excluded asset;
- allow 10 more points in one asset.

It builds each plan and runs a Safety Guard check on it. It suggests the best one **only if it gains at
least 1 percentage point a year**, and shows the extra risk that comes with it. It is never applied
automatically. The user must accept it, and then the whole pipeline re-runs. The Guard's hard rules are
never relaxed.

---

## A4. One full run, start to finish

`python orchestrator.py --profile moderate` (balance $100,000):
1. **Check the data**: it reads the database and warns if a data agent hasn't reported recently.
2. **Analysis**: it trains the models and builds an `AnalysisResult` for each of the 5 assets.
3. **Debates**: 5 Bull/Bear debates (shown above), then 5 ratings.
4. **Decision**: GLD is removed (Sell), and the returns of SPY, QQQ and VNQ are multiplied by 0.8
   (Underweight). It ranks by utility and builds the split.
5. **Safety Guard**: approve, or block → revise → re-check.
6. **Recommendation**: "If you accepted aggressive risk, you could earn X more for Y more volatility", or
   "none worthwhile".

   **Real result this week (offline run, 29 Nov):**
   - **Buy $20,000 of AAPL.** Its utility is 0.395 − 2 × 0.257² ≈ 0.263, which ranks #1. The amount is
     capped by the $20,000 per-trade limit.
   - **Move $40,000 to savings** (capped by the 40% one-asset limit).
   - **Keep $40,000 as cash.**
   - SPY, QQQ and VNQ are skipped because they don't beat savings after risk. GLD is skipped because it was
     rated Sell, and commodities aren't in the default allowed types.
   - The Safety Guard approved in round 1. The recommendation step said no single relaxed setting would add
     at least 1% a year.
7. **Explanation**: written by the LLM and number-checked. The run is logged in the `runs` table.
8. With `--chat`, the user can ask "why so much savings?" or say "exclude QQQ", which re-runs after
   confirmation.

---

## A5. Glossary

| Term | Meaning |
|---|---|
| ETF | A fund traded like a share that holds many assets (SPY, QQQ, VNQ, GLD) |
| P/E | Share price ÷ yearly earnings per share. Lower means cheaper |
| Earnings yield | 1 ÷ P/E: earnings per $1 invested |
| Dividend yield | Yearly cash paid out ÷ price |
| Volatility | How much the price swings in a year (standard deviation of returns × √252) |
| Max drawdown | The worst fall from a past high to a later low |
| RMSE | The model's typical prediction error |
| Confidence | How big the forecast is compared with the model's error (0 to 1) |
| VADER | A simple tool that scores the mood of a sentence from −1 to +1 |
| Utility | A single score combining return and risk, used to rank choices |
| λ (lambda) | How strongly risk is penalised; it depends on the user's risk level |
| Rebuttal | Answering an opponent's argument, which halves its weight |
| Pass | No move left; an implicit concession |
| Closing turn | The first speaker's final answer-only turn, so the last speaker's points can be answered |

---

# Part B — What this branch built

## B1. Status

| Item | Status |
|---|---|
| Teammates' code (Data, Analysis, Decision, Safety Guard, `pipeline.py`) | **Not edited**. New code only calls it |
| Tests | **142 pass**: the existing tests unedited, plus new offline tests (HTTP and the LLM are mocked) |
| `python -m wealth_investor.data_agents.runner` | Runs the 3 data agents in parallel on the real database |
| `python orchestrator.py --profile moderate` | End to end with the LLM on real data |
| `python orchestrator.py --profile moderate --no-llm --offline` | Works with the network off |
| `python orchestrator.py --chat` | Follow-up questions |

The real database (29 Nov) has about 196 news articles, savings rates, fundamentals and social scores. Live
trades start when the US market opens.

## B2. File map (all new)

| Area | Files | What they do |
|---|---|---|
| Shared | `common/config.py`, `common/schemas.py`, `common/llm_client.py` | Settings; data contracts; one LLM client (Groq, with Gemini as fallback) that falls back to a template on failure |
| Data agents | `data_agents/store.py`, `fundamental_agent.py`, `social_sentiment.py`, `runner.py` | New tables; fundamentals; social mood; parallel runner with heartbeats |
| Analysis | `agents/analysis_agent/result_adapter.py` | Builds `AnalysisResult` from the existing analysis plus the database |
| Debate | `research/arguments.py`, `debate.py`, `prompts.py` | Arguments and counters; protocol (including the closing turn); optional LLM wording |
| Decision extensions | `agents/decision_agent_ext/judge.py`, `debate_aware.py`, `guard_loop.py`, `recommendation.py`, `portfolio_metrics.py`, `llm.py` | Rating; applies ratings to the inputs; revise loop; one-constraint suggestion; plan metrics; LLM understand/explain/chat |
| Orchestrator | `src/wealth_investor/orchestrator.py`, root `orchestrator.py` | Full pipeline, CLI and chat |
| Other | `.env.example`, `docs/CONCEPT_MAP.md`, `README.md` section, 4 test files | Key names only (the real `.env` is git-ignored); course concept map; run guide with TradingAgents credit |

## B3. Debate fairness changes and their effect

The brief's tables gave the Bull 2 counters and the Bear 6, and the Bear always spoke last. On real data the
Bull never answered anything. Three changes fixed this:
1. Extra Bull counters. For example, yield answers volatility and positive news answers "forecast unreliable".
2. A side may attack any argument it can answer, not only the single strongest one. An argument that was
   answered can't be used to attack.
3. The Bull's answer-only closing turn.

The brief's exact rules are kept as settings (`attack_target="strongest"`, `closing_turn=False`), and its
worked example still reproduces exactly in the tests.

| Same real data | Brief's rules | + counters & any target | + closing turn (now) |
|---|---|---|---|
| Bull / Bear rebuttals | 0 / 3 | 3 / 4 | 7 / 4 |
| AAPL | Underweight 4 vs 6 | Hold 3.5 vs 5 | Hold 3.5 vs 4.5 |
| SPY | Underweight 2 vs 4 | Underweight 2 vs 3.5 | Underweight 2 vs 3 |
| QQQ | Underweight 2 vs 5 | Underweight 2 vs 4.5 | Underweight 2 vs 4 |
| VNQ | Underweight 2 vs 5 | Underweight 2 vs 5 | Underweight 2 vs 4.5 |
| GLD | Sell | Sell 0.5 vs 5 | Sell 0.5 vs 5 |

The Bull now rebuts more than the Bear, because it gets the extra closing turn and one argument (for example
positive news) can answer several different points. The ratings changed by at most one level, and the
order test (Bull first vs Bear first) still passes.

## B4. Deviations from `CLAUDE.md` (team to review)

1. `Mekawy_updated` was missing the agents, so the `abdullah` branch (with Veronia's work) was merged first.
2. The Data Agent was **not split**. It runs as is for live trades and news, and the new fundamental and
   social agents sit next to it.
3. LLM models: the brief's `llama-3.x` IDs are retired, and Gemini's free tier was refused for this account.
   The roles are now Decision `openai/gpt-oss-120b`, Bull `openai/gpt-oss-20b` and Bear `qwen/qwen3.8-27b`,
   all on Groq. Gemini is the last fallback.
4. Debate rules: the defaults are `attack_target="any"`, the extended counters and `closing_turn=True`
   (section B3).

## B5. Not done / optional

- `docs/workflow.png` (to be added by the team).
- Optional: SEC EDGAR EPS for AAPL, Alpha Vantage news score, LangGraph diagram.
- The yearly figure (daily × 252) can look extreme. A smoother yearly estimate would need the Analysis
  owner's approval.

## B6. How to run

```powershell
# 1. Keys: copy .env.example to .env and fill FINNHUB_API_KEY, GROQ_API_KEY, SENTISENSE_API_KEY
# 2. Fill the database (leave running; Ctrl+C to stop)
$env:PYTHONPATH="src"; python -m wealth_investor.data_agents.runner
# 3. Run the pipeline
python orchestrator.py --profile moderate
python orchestrator.py --profile moderate --no-llm --offline
python orchestrator.py --chat
# 4. Tests
$env:PYTHONPATH="src"; python -m pytest -q
```
