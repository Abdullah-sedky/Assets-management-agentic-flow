"""Agent-level routing and visualization for the investment workflow."""

from collections.abc import Callable
from json import dumps
from pathlib import Path
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from wealth_investor.agents.decision_agent import DecisionPlan, PortfolioState, UserProfile
from wealth_investor.agents.decision_agent_ext.guard_loop import Negotiation, can_revise
from wealth_investor.common.schemas import AnalysisResult, DebateResult, DecisionOutput


class WorkflowState(TypedDict, total=False):
    profile: UserProfile
    portfolio: PortfolioState
    asset_types: dict[str, str]
    savings_rate: float
    peak: float
    prices: pd.DataFrame | None
    db_path: Path
    offline: bool
    warnings: list[str]
    llm: Callable[[str], str] | None
    wording: Callable | None
    debate_settings: dict | None
    report: Callable[[str, str], None]
    log: bool
    history: pd.DataFrame | None
    analysis: pd.DataFrame | None
    results: list[AnalysisResult]
    debates: list[DebateResult]
    ratings: dict[str, str]
    plan: DecisionPlan
    outcome: Negotiation
    revision_changed: bool
    output: DecisionOutput


def _after_guard(state: WorkflowState) -> str:
    return "Blocked and can revise" if can_revise(state["outcome"]) else "Final guard outcome"


def compile_workflow(
    *,
    load_data: Callable[[WorkflowState], dict],
    analysis_agent: Callable[[WorkflowState], dict],
    debate_and_judge: Callable[[WorkflowState], dict],
    decision_agent: Callable[[WorkflowState], dict],
    safety_guard: Callable[[WorkflowState], dict],
    build_output: Callable[[WorkflowState], dict],
) -> CompiledStateGraph:
    graph = StateGraph(WorkflowState)
    graph.add_node("Load data", load_data)
    graph.add_node("Analysis Agent", analysis_agent)
    graph.add_node("Bull / Bear Debate and Judge", debate_and_judge)
    graph.add_node("Decision Agent", decision_agent)
    graph.add_node("Safety Guard", safety_guard)
    graph.add_node("Return outcome", build_output)

    graph.add_edge(START, "Load data")
    graph.add_edge("Load data", "Analysis Agent")
    graph.add_edge("Analysis Agent", "Bull / Bear Debate and Judge")
    graph.add_edge("Bull / Bear Debate and Judge", "Decision Agent")
    graph.add_edge("Decision Agent", "Safety Guard")
    graph.add_conditional_edges("Safety Guard", _after_guard, {
        "Blocked and can revise": "Decision Agent",
        "Final guard outcome": "Return outcome",
    })
    graph.add_edge("Return outcome", END)
    return graph.compile(name="WealthGuard Orchestrator")


def workflow_dot(workflow: CompiledStateGraph) -> str:
    """Render the compiled topology as DOT for Streamlit's browser renderer."""
    graph = workflow.get_graph()
    lines = ["digraph {", "  node [shape=box, style=rounded]"]
    for node_id, node in graph.nodes.items():
        label = {START: "Investor request", END: "End"}.get(node_id, node.name)
        lines.append(f"  {dumps(node_id)} [label={dumps(label)}]")
    for edge in graph.edges:
        label = f" [label={dumps(edge.data)}]" if edge.data else ""
        lines.append(f"  {dumps(edge.source)} -> {dumps(edge.target)}{label}")
    return "\n".join([*lines, "}"])
