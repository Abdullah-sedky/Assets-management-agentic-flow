# Concept map: course concepts → code

Fill in the lecture names/slide numbers when the slides are added.

| Lecture concept | Where in code | Notes |
|---|---|---|
| Reactive agents / perception | `agents/data_agent/` (technical: live prices, news), `data_agents/fundamental_agent.py`, `data_agents/social_sentiment.py` | Sense the environment and store percepts in SQLite |
| Parallel / distributed agents | `data_agents/runner.py` | Three agents in separate threads, shared SQLite blackboard, heartbeats |
| Learning agent | `agents/analysis_agent/` (Linear Regression vs Random Forest, best by RMSE) | Packaged by `result_adapter.py` |
| Negotiation protocol (rounds, turn-taking, concession) | `research/debate.py`, settings in `common/config.py` `DEBATE` | Alternating turns, attack/propose/pass, rebuttal halves weight, early stop |
| Argumentation / counter-arguments | `research/arguments.py` (`COUNTERS`) | Weighted arguments and rebuttal table |
| Proposal / counter-proposal | `agents/decision_agent_ext/guard_loop.py` | Decision proposes, Safety Guard objects with a rule code, Decision concedes (`revise_action`) |
| Utility-based agent | `agents/decision_agent/allocation.py` | utility = expected return − λ × variance |
| Judge / mediator | `agents/decision_agent_ext/judge.py` | Five-level rating from final debate scores |
| Rule-based agent | `agents/safety_guard/` | Five hard rules, checked in order |
| Agent ↔ human interaction / NLP | `agents/decision_agent/goal_parser.py`, `agents/decision_agent_ext/llm.py` | Understand goals, explain, answer, confirm profile changes |
| Bounded rationality / offer outside constraints | `agents/decision_agent_ext/recommendation.py` | One relaxed soft constraint, safety-checked, needs confirmation |
