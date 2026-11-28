"""Graph nodes. Each node returns a partial state update."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from app.agent import grounding, tools
from app.agent.classifier import classify
from app.agent.prompts import compose_messages, plan_sql_messages, trend_messages
from app.agent.state import AgentState, ComposedAnswer, Evidence, SqlPlan, TrendPlan
from app.rag.context import build_context
from app.rag.retrieval import retrieve
from app.rag.schemas import RetrievedChunk
from app.sqlsafe.executor import QueryError, run_readonly
from app.sqlsafe.validator import Refusal, validate_sql

SCHEMA_SUMMARY = (
    "products(product_id, name, aisle, department); "
    "orders(order_id, user_id, order_number, dow, hour, days_since_prior, eval_set); "
    "order_items(order_id, product_id, add_to_cart_order, reordered); "
    "off_products(barcode, name, brands, categories, nutriscore, ingredients_text, fetched_at); "
    "census_sales(series_code, period, seasonally_adj, category, value_usd_millions, "
    "error_data, loaded_at)"
)


async def classify_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    path = await classify(deps.provider, state.question)
    return {"path": path}


async def refuse_out_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    return {
        "status": "refused",
        "refusal": "the question is outside the supported paths",
        "answer": "I cannot answer that from the available data or documents.",
    }


async def plan_sql_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    messages = plan_sql_messages(state.question, SCHEMA_SUMMARY, state.sql_error)
    completion = await deps.provider.complete(messages, SqlPlan)
    return {"sql": completion.parsed.sql, "sql_error": None}


async def validate_sql_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    result = validate_sql(state.sql or "")
    if isinstance(result, Refusal):
        return {
            "status": "refused",
            "refusal": f"{result.code}: {result.reason}",
            "answer": f"The query was refused: {result.reason}",
        }
    return {"sql": result.sql}


async def run_sql_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    try:
        result = await run_readonly(deps.session, state.sql or "")
    except QueryError as error:
        attempts = state.attempts + 1
        if attempts >= 2:
            return {
                "attempts": attempts,
                "status": "refused",
                "refusal": "the query failed twice",
                "answer": f"The query failed: {error}",
            }
        return {"attempts": attempts, "sql_error": str(error)}
    if isinstance(result, Refusal):
        return {
            "status": "refused",
            "refusal": result.reason,
            "answer": f"The query was refused: {result.reason}",
        }
    rows = [[str(value) for value in row] for row in result.rows]
    return {"rows": rows, "row_count": result.row_count, "attempts": state.attempts + 1}


async def retrieve_docs_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    if deps.store is None:
        return {
            "status": "refused",
            "refusal": "documents store is not configured",
            "answer": "The documents store is not available in this environment.",
        }
    result = await retrieve(
        state.question,
        deps.provider,
        deps.store,
        top_k=deps.top_k,
        min_score=deps.min_score,
    )
    if result.refused:
        return {
            "status": "refused",
            "refusal": result.reason or "no document chunk passed the threshold",
            "answer": "I could not find that in the documents.",
        }
    chunks = [
        {
            "chunk_id": chunk.chunk_id,
            "document": chunk.document,
            "heading": chunk.heading,
            "text": chunk.text,
        }
        for chunk in result.chunks
    ]
    return {"chunks": chunks}


async def trend_lookup_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    completion = await deps.provider.complete(trend_messages(state.question), TrendPlan)
    plan = completion.parsed
    points = await tools.trend_lookup(deps.session, plan.category, plan.months)
    if not points:
        return {
            "status": "refused",
            "refusal": f"no Census series for {plan.category}",
            "answer": f"No Census series is loaded for {plan.category}.",
        }
    return {"series": points, "summary": tools.trend_summary(points)}


async def compose_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    """Ask the model for the answer, then ground it and check the citations."""
    if state.status == "refused":
        return {"status": "refused"}

    if state.path == "data":
        evidence, text = data_evidence(state)
    elif state.path == "docs":
        evidence, text = docs_evidence(state)
    elif state.path == "trend":
        evidence, text = trend_evidence(state)
    else:
        return {
            "status": "refused",
            "refusal": "no path was selected",
            "answer": "I cannot answer that from the available data or documents.",
        }

    completion = await deps.provider.complete(
        compose_messages(state.question, text),
        ComposedAnswer,
    )
    composed = completion.parsed

    if state.path == "docs":
        allowed = {chunk["chunk_id"] for chunk in state.chunks}
        unknown = [key for key in composed.citations if key not in allowed]
        if unknown:
            return {
                "status": "refused",
                "refusal": f"CITATION_ERROR: {', '.join(unknown)}",
                "answer": "The answer cited a document that was not retrieved.",
            }
        evidence = [Evidence(kind="chunk", ref=key) for key in composed.citations]

    missing = grounding.ungrounded(composed.answer, text)
    if missing:
        return {
            "status": "refused",
            "refusal": f"GROUNDING_ERROR: {', '.join(missing)}",
            "answer": "The answer could not be grounded in the evidence.",
        }
    return {
        "status": "answered",
        "answer": composed.answer,
        "evidence": evidence,
        "citations": list(composed.citations) if state.path == "docs" else [],
    }


def data_evidence(state: AgentState) -> tuple[list[Evidence], str]:
    sql = state.sql or ""
    text = " ".join([sql, str(state.row_count), *[" ".join(row) for row in state.rows]])
    return [Evidence(kind="sql", ref=sql)], text


def docs_evidence(state: AgentState) -> tuple[list[Evidence], str]:
    chunks = [
        RetrievedChunk(
            chunk_id=chunk["chunk_id"],
            document=chunk["document"],
            heading=chunk["heading"],
            text=chunk["text"],
            score=0.0,
            citation_key=chunk["chunk_id"],
        )
        for chunk in state.chunks
    ]
    text = build_context(chunks)
    return [Evidence(kind="chunk", ref=chunk.chunk_id) for chunk in chunks], text


def trend_evidence(state: AgentState) -> tuple[list[Evidence], str]:
    evidence = [Evidence(kind="series", ref=point.series_code) for point in state.series]
    summary = state.summary
    values = [str(point.value_usd_millions) for point in state.series]
    if summary is None or summary.first is None or summary.last is None:
        return evidence, " ".join([str(len(state.series)), *values])
    text = " ".join(
        [
            str(summary.first),
            str(summary.last),
            str(summary.absolute_change),
            str(summary.percent_change),
            str(summary.points),
            *values,
        ]
    )
    return evidence, text


async def approval_gate_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    decision = interrupt({"action": state.action, "run_id": state.run_id})
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else False
    return {"approval_decision": "approved" if approved else "rejected"}


async def action_node(state: AgentState, *, deps: Any) -> dict[str, Any]:
    if state.approval_decision != "approved":
        return {}
    payload: dict[str, object] = {
        "run_id": state.run_id,
        "question": state.question,
        "answer": state.answer,
        "evidence": [item.model_dump() for item in state.evidence],
    }
    path = tools.save_report(deps.reports_path, state.run_id, payload, root=deps.reports_root)
    return {"report_path": path}


def route_path(state: AgentState) -> str:
    return state.path or "out_of_scope"


def route_validate(state: AgentState) -> str:
    return "compose" if state.status == "refused" else "run_sql"


def route_sql_result(state: AgentState) -> str:
    if state.status == "refused":
        return "compose"
    return "plan_sql" if state.sql_error else "compose"


def route_after_compose(state: AgentState) -> str:
    if state.action != "none" and state.status == "answered":
        return "approval_gate"
    return "end"


def route_approval(state: AgentState) -> str:
    return "action" if state.approval_decision == "approved" else "end"
