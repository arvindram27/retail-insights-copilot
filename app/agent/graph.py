"""Build and run the agent graph."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph
from langgraph.types import Command
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent import nodes
from app.agent.state import AgentRun, AgentState
from app.agent.tools import PROJECT_ROOT
from app.llm.budget import BudgetedProvider, BudgetExceeded
from app.rag.store import VectorStore

ROUTES = {
    "data": "plan_sql",
    "docs": "retrieve_docs",
    "trend": "trend_lookup",
    "out_of_scope": "refuse_out",
}


@dataclass
class GraphDeps:
    provider: BudgetedProvider
    session: AsyncSession | None = None
    store: VectorStore | None = None
    reports_path: str = "reports"
    reports_root: Path = PROJECT_ROOT
    top_k: int = 5
    min_score: float = -1.0


def build_graph(deps: GraphDeps, checkpointer: Any) -> Any:
    builder = StateGraph(AgentState)
    builder.add_node("classify", partial(nodes.classify_node, deps=deps))
    builder.add_node("refuse_out", partial(nodes.refuse_out_node, deps=deps))
    builder.add_node("plan_sql", partial(nodes.plan_sql_node, deps=deps))
    builder.add_node("validate_sql", partial(nodes.validate_sql_node, deps=deps))
    builder.add_node("run_sql", partial(nodes.run_sql_node, deps=deps))
    builder.add_node("retrieve_docs", partial(nodes.retrieve_docs_node, deps=deps))
    builder.add_node("trend_lookup", partial(nodes.trend_lookup_node, deps=deps))
    builder.add_node("compose", partial(nodes.compose_node, deps=deps))
    builder.add_node("approval_gate", partial(nodes.approval_gate_node, deps=deps))
    builder.add_node("action", partial(nodes.action_node, deps=deps))

    builder.set_entry_point("classify")
    builder.add_conditional_edges("classify", nodes.route_path, ROUTES)
    builder.add_edge("plan_sql", "validate_sql")
    builder.add_conditional_edges(
        "validate_sql",
        nodes.route_validate,
        {"run_sql": "run_sql", "compose": "compose"},
    )
    builder.add_conditional_edges(
        "run_sql",
        nodes.route_sql_result,
        {"plan_sql": "plan_sql", "compose": "compose"},
    )
    builder.add_edge("retrieve_docs", "compose")
    builder.add_edge("trend_lookup", "compose")
    builder.add_edge("refuse_out", END)
    builder.add_conditional_edges(
        "compose",
        nodes.route_after_compose,
        {"approval_gate": "approval_gate", "end": END},
    )
    builder.add_conditional_edges(
        "approval_gate",
        nodes.route_approval,
        {"action": "action", "end": END},
    )
    builder.add_edge("action", END)
    return builder.compile(checkpointer=checkpointer)


def _final_state(result: dict[str, Any], fallback: AgentState) -> AgentState:
    values = {key: value for key, value in result.items() if key in AgentState.model_fields}
    return AgentState(**{**fallback.model_dump(), **values})


async def run_agent(deps: GraphDeps, checkpointer: Any, state: AgentState) -> AgentRun:
    graph = build_graph(deps, checkpointer)
    config = {"configurable": {"thread_id": state.run_id}}
    try:
        result = await graph.ainvoke(state, config)
    except BudgetExceeded as error:
        refused = state.model_copy(
            update={
                "status": "refused",
                "refusal": str(error),
                "answer": f"Budget refused: {error}",
            }
        )
        return AgentRun(state=refused)
    return AgentRun(state=_final_state(result, state), interrupted="__interrupt__" in result)


async def resume_agent(
    deps: GraphDeps,
    checkpointer: Any,
    run_id: str,
    approved: bool,
) -> AgentRun:
    graph = build_graph(deps, checkpointer)
    config = {"configurable": {"thread_id": run_id}}
    result = await graph.ainvoke(Command(resume={"approved": approved}), config)
    fallback = AgentState(run_id=run_id, question="")
    return AgentRun(state=_final_state(result, fallback), interrupted="__interrupt__" in result)
