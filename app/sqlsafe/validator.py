"""Read-only SQL guard: validator-level safety only.

No database role, no statement timeout and no read-only transaction exist
until P9 (register SA-008, SA-009). This module proves that only a single,
plain SELECT over allowlisted tables can leave the guard; it cannot prove
that the database would refuse a write if the guard were bypassed.
"""

from __future__ import annotations

import sqlglot
from pydantic import BaseModel
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, build_scope

from app.sqlsafe.schema_summary import (
    ALLOWED_FUNCTIONS,
    ALLOWED_SCHEMAS,
    BLOCKED_TABLES,
    DENIED_FUNCTIONS,
    READABLE_TABLES,
)

DIALECT = "postgres"
DEFAULT_MAX_ROWS = 1000

CROSS_JOIN_REASON = "comma joins and CROSS joins are not allowed; use an explicit JOIN ... ON"
LIMIT_REASON = "LIMIT must be a positive whole number"
UNKNOWN_CONSTRUCT = "the guard does not understand this query"

_SET_OPERATION = getattr(exp, "SetOperation", exp.Union)


class Refusal(BaseModel):
    """A validation failure with a stable code and a plain reason."""

    code: str
    reason: str


class ValidatedQuery(BaseModel):
    """A query that passed every check, already normalised and limited."""

    sql: str
    tables: list[str]
    limit: int


class _Refuse(Exception):
    def __init__(self, refusal: Refusal) -> None:
        self.refusal = refusal
        super().__init__(refusal.reason)


def validate_sql(sql: str, *, max_rows: int = DEFAULT_MAX_ROWS) -> ValidatedQuery | Refusal:
    """Return an accepted query or a refusal. Never raises."""
    if not sql or not sql.strip():
        return Refusal(code="R001", reason="the query is empty")
    try:
        statements = [item for item in sqlglot.parse(sql, read=DIALECT) if item is not None]
    except Exception:
        return Refusal(code="R002", reason="the query could not be parsed")
    if len(statements) != 1:
        return Refusal(code="R003", reason="exactly one statement is allowed")
    try:
        return _validate(statements[0], max_rows)
    except _Refuse as refusal:
        return refusal.refusal
    except Exception:
        return Refusal(code="R013", reason=UNKNOWN_CONSTRUCT)


def _validate(
    statement: exp.Expression,
    max_rows: int,
    *,
    recheck: bool = True,
) -> ValidatedQuery:
    if isinstance(statement, exp.Subquery):
        statement = statement.this
    if not _is_read_only(statement):
        raise _Refuse(Refusal(code="R004", reason="only SELECT queries are allowed"))
    if statement.args.get("into") is not None:
        raise _Refuse(Refusal(code="R005", reason="SELECT INTO is not allowed"))
    if statement.args.get("locks"):
        raise _Refuse(Refusal(code="R006", reason="locking clauses are not allowed"))
    for with_clause in statement.find_all(exp.With):
        if with_clause.args.get("recursive"):
            raise _Refuse(Refusal(code="R014", reason="recursive queries are not allowed"))

    for cte in statement.find_all(exp.CTE):
        body = cte.this
        if isinstance(body, exp.Subquery):
            body = body.this
        if not _is_read_only(body):
            raise _Refuse(Refusal(code="R007", reason="data-modifying CTEs are not allowed"))

    scope = build_scope(statement)
    if scope is None:
        raise _Refuse(Refusal(code="R013", reason=UNKNOWN_CONSTRUCT))
    tables = _check_tables(scope)
    _check_joins(statement)
    _check_functions(statement)
    _check_columns(statement, scope, _alias_map(statement))
    limit = _apply_limit(statement, max_rows)
    rendered = statement.sql(dialect=DIALECT)
    if recheck:
        _revalidate(rendered, max_rows)
    return ValidatedQuery(sql=rendered, tables=tables, limit=limit)


def _revalidate(sql: str, max_rows: int) -> None:
    """Re-parse the emitted SQL so the guard never returns unseen text."""
    parsed = [item for item in sqlglot.parse(sql, read=DIALECT) if item is not None]
    if len(parsed) != 1:
        raise _Refuse(Refusal(code="R013", reason=UNKNOWN_CONSTRUCT))
    _validate(parsed[0], max_rows, recheck=False)


def _is_read_only(node: exp.Expression) -> bool:
    if isinstance(node, exp.Select):
        return True
    if isinstance(node, exp.Subquery):
        return _is_read_only(node.this)
    if isinstance(node, _SET_OPERATION):
        left = node.args.get("this")
        right = node.args.get("expression")
        if left is None or right is None:
            return False
        return _is_read_only(left) and _is_read_only(right)
    return False


def _check_tables(scope: Scope) -> list[str]:
    tables: list[str] = []
    for item in scope.traverse():
        for source in item.sources.values():
            if not isinstance(source, exp.Table):
                continue
            name = source.name.lower()
            schema = (source.db or "").lower()
            if schema not in ALLOWED_SCHEMAS:
                raise _Refuse(Refusal(code="R008", reason=f"schema {schema} is not allowed"))
            if name in BLOCKED_TABLES:
                raise _Refuse(Refusal(code="R008", reason=f"table {name} is not readable"))
            if name not in READABLE_TABLES:
                raise _Refuse(Refusal(code="R008", reason=f"table {name} is not on the allowlist"))
            if name not in tables:
                tables.append(name)
    return tables


def _alias_map(statement: exp.Expression) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for table in statement.find_all(exp.Table):
        alias = table.alias
        if alias:
            aliases[alias.lower()] = table.name.lower()
    return aliases


def _check_joins(statement: exp.Expression) -> None:
    for join in statement.find_all(exp.Join):
        if join.args.get("on") is None and join.args.get("using") is None:
            raise _Refuse(Refusal(code="R011", reason=CROSS_JOIN_REASON))


def _check_functions(statement: exp.Expression) -> None:
    for func in statement.find_all(exp.Func):
        # exp.And and exp.Or are Func subclasses in this sqlglot version, but they
        # are syntax, not function calls. exp.If is the body of a CASE. Their
        # children are still visited below.
        if isinstance(func, (exp.And, exp.Or, exp.If)):
            continue
        name = _function_name(func)
        if name in DENIED_FUNCTIONS:
            raise _Refuse(Refusal(code="R009", reason=f"function {name} is not allowed"))
        if name not in ALLOWED_FUNCTIONS:
            raise _Refuse(Refusal(code="R009", reason=f"function {name} is not on the allowlist"))


def _function_name(func: exp.Func) -> str:
    if isinstance(func, exp.Anonymous):
        return str(func.this).lower()
    if isinstance(func, exp.TimeToStr):
        # sqlglot parses PostgreSQL to_char(...) as TimeToStr before it is rewritten.
        return "to_char"
    return func.sql_name().lower()


def _check_columns(
    statement: exp.Expression,
    scope: Scope,
    aliases: dict[str, str],
) -> None:
    assigned: dict[int, tuple[int, exp.Column, Scope]] = {}
    for item in scope.traverse():
        depth = _scope_depth(item)
        for column in item.columns:
            known = assigned.get(id(column))
            if known is None or depth > known[0]:
                assigned[id(column)] = (depth, column, item)
    for _, column, item in assigned.values():
        _check_column(column, item, aliases)
    for column in statement.find_all(exp.Column):
        if id(column) not in assigned:
            _check_column(column, scope, aliases)


def _scope_depth(scope: Scope) -> int:
    depth = 0
    parent = scope.parent
    while parent is not None:
        depth += 1
        parent = parent.parent
    return depth


def _check_column(column: exp.Column, scope: Scope, aliases: dict[str, str]) -> None:
    name = column.name.lower()
    qualifier = column.table.lower()
    if isinstance(column.this, exp.Star):
        if not qualifier or qualifier in aliases:
            return
        found, _ = _derived_columns(scope, qualifier)
        if found:
            return
        raise _Refuse(Refusal(code="R010", reason=f"unknown table alias {qualifier}"))
    if not qualifier:
        if _column_visible(scope, name):
            return
        if _is_order_alias(column, scope, name):
            return
        raise _Refuse(Refusal(code="R010", reason=f"unknown column {name}"))
    found, outputs = _derived_columns(scope, qualifier)
    if found:
        if outputs is not None and name not in outputs:
            raise _Refuse(Refusal(code="R010", reason=f"unknown column {name} on {qualifier}"))
        return
    table = aliases.get(qualifier, qualifier)
    if table not in READABLE_TABLES:
        raise _Refuse(Refusal(code="R010", reason=f"unknown table alias {qualifier}"))
    if name not in READABLE_TABLES[table]:
        raise _Refuse(Refusal(code="R010", reason=f"unknown column {name} on {table}"))


def _column_visible(scope: Scope, name: str) -> bool:
    """A name is readable in this scope or any enclosing scope."""
    current: Scope | None = scope
    while current is not None:
        if _name_in_scope(current, name):
            return True
        current = current.parent
    return False


def _is_order_alias(column: exp.Column, scope: Scope, name: str) -> bool:
    """A select alias is readable only in the same scope's top-level ORDER BY."""
    if not isinstance(scope.expression, exp.Select):
        return False
    order = scope.expression.args.get("order")
    if order is None or column.find_ancestor(exp.Order) is not order:
        return False
    aliases = {
        projection.alias.lower()
        for projection in scope.expression.selects
        if isinstance(projection, exp.Alias)
    }
    return name in aliases


def _name_in_scope(scope: Scope, name: str) -> bool:
    for source in scope.sources.values():
        if isinstance(source, exp.Table):
            if name in READABLE_TABLES.get(source.name.lower(), ()):
                return True
            continue
        outputs = _derived_outputs(source)
        if outputs is None or name in outputs:
            return True
    return False


def _derived_columns(scope: Scope, qualifier: str) -> tuple[bool, set[str] | None]:
    """Resolve a qualifier to a derived output set, walking enclosing scopes."""
    current: Scope | None = scope
    while current is not None:
        for key, source in current.sources.items():
            if key.lower() != qualifier:
                continue
            if isinstance(source, Scope):
                return True, _derived_outputs(source)
            return False, None
        current = current.parent
    return False, None


def _derived_outputs(scope: Scope) -> set[str] | None:
    """Output names of a derived table, or None when they cannot be known."""
    names: set[str] = set()
    for projection in scope.expression.selects:
        if isinstance(projection, exp.Alias):
            names.add(projection.alias.lower())
        elif isinstance(projection, exp.Column) and not isinstance(projection.this, exp.Star):
            names.add(projection.name.lower())
        else:
            return None
    return names


def _apply_limit(statement: exp.Expression, max_rows: int) -> int:
    limit = statement.args.get("limit")
    if limit is None:
        statement.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
        return max_rows
    expression = limit.args.get("expression")
    if not isinstance(expression, exp.Literal) or not expression.is_int:
        raise _Refuse(Refusal(code="R012", reason=LIMIT_REASON))
    value = int(expression.this)
    if value <= 0:
        raise _Refuse(Refusal(code="R012", reason=LIMIT_REASON))
    if value > max_rows:
        replacement = exp.Limit(expression=exp.Literal.number(max_rows))
        offset = limit.args.get("offset")
        if offset is not None:
            replacement.set("offset", offset)
        statement.set("limit", replacement)
        return max_rows
    return value
