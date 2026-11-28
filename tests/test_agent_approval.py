"""Approval tests: routing, report writing and approval records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.agent import approvals, nodes, tools
from app.agent.state import AgentState
from app.db.models import Run
from sqlalchemy.ext.asyncio import AsyncSession


def test_no_action_ends_after_compose() -> None:
    state = AgentState(run_id="r", question="q", status="answered", action="none")

    assert nodes.route_after_compose(state) == "end"


def test_action_routes_to_approval() -> None:
    state = AgentState(run_id="r", question="q", status="answered", action="save_report")

    assert nodes.route_after_compose(state) == "approval_gate"


def test_rejected_approval_ends() -> None:
    state = AgentState(run_id="r", question="q", approval_decision="rejected")

    assert nodes.route_approval(state) == "end"


def test_approved_approval_runs_action() -> None:
    state = AgentState(run_id="r", question="q", approval_decision="approved")

    assert nodes.route_approval(state) == "action"


async def test_action_writes_report(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    state = AgentState(
        run_id="run1",
        question="q",
        approval_decision="approved",
        answer="answer",
    )
    deps = type("Deps", (), {"reports_path": "reports", "reports_root": root})()

    update = await nodes.action_node(state, deps=deps)

    written = json.loads((root / "reports" / "run1.json").read_text(encoding="utf-8"))
    assert written["answer"] == "answer"
    assert update["report_path"] == str(root / "reports" / "run1.json")


async def test_rejected_action_writes_nothing(tmp_path: Path) -> None:
    state = AgentState(run_id="run1", question="q", approval_decision="rejected")
    deps = type("Deps", (), {"reports_path": str(tmp_path), "reports_root": tmp_path})()

    update = await nodes.action_node(state, deps=deps)

    assert update == {}
    assert list(tmp_path.iterdir()) == []


def test_report_is_exclusive(tmp_path: Path) -> None:
    tools.save_report("reports", "run1", {"a": 1}, root=tmp_path)

    with pytest.raises(FileExistsError):
        tools.save_report("reports", "run1", {"a": 2}, root=tmp_path)


def test_report_path_must_be_relative(tmp_path: Path) -> None:
    with pytest.raises(tools.ReportPathError):
        tools.save_report(str(tmp_path.resolve()), "run1", {}, root=tmp_path)


def test_report_path_rejects_parent_traversal(tmp_path: Path) -> None:
    with pytest.raises(tools.ReportPathError):
        tools.save_report("../outside", "run1", {}, root=tmp_path)


def test_report_root_is_used_from_another_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    elsewhere = tmp_path / "elsewhere"
    root.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    path = tools.save_report("reports", "run1", {"a": 1}, root=root)

    assert Path(path) == root / "reports" / "run1.json"
    assert (root / "reports" / "run1.json").is_file()
    assert not (elsewhere / "reports").exists()


def test_report_root_still_rejects_absolute_and_parent(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()

    with pytest.raises(tools.ReportPathError):
        tools.save_report(str(tmp_path.resolve()), "run1", {}, root=root)
    with pytest.raises(tools.ReportPathError):
        tools.save_report("../outside", "run1", {}, root=root)

    assert list(root.iterdir()) == []


async def test_pending_then_decided(session: AsyncSession) -> None:
    session.add(Run(run_id="run1", question="q"))
    await session.commit()

    created = await approvals.create_pending(session, "run1", "save_report")

    row = await approvals.get(session, created.approval_id)
    assert row is not None and row.status == "pending"

    decided = await approvals.decide(session, row, approved=False)

    assert decided.status == "rejected"
