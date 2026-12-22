from __future__ import annotations

import ast
import operator
import re
from typing import Any

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
}

NUMBER_TOKEN = re.compile(
    r"\(?-?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?|\(?-?\$?\d+(?:\.\d+)?%?\)?"
)


class CalcError(ValueError):
    pass


def calculate(expression: str) -> dict[str, Any]:
    raw = expression.strip()
    rewritten = re.sub(
        r"margin\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)",
        r"((\1)/(\2)*100)",
        raw,
        flags=re.I,
    )
    rewritten = re.sub(
        r"percent_change\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)",
        r"(((\2)-(\1))/(\1)*100)",
        rewritten,
        flags=re.I,
    )
    cleaned = (
        rewritten.replace(",", "")
        .replace("$", "")
        .replace("%", "")
        .replace("×", "*")
        .replace("÷", "/")
        .strip()
    )
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval(tree.body)
    except Exception as exc:  # noqa: BLE001
        raise CalcError(f"Could not calculate '{expression}': {exc}") from exc
    return {"expression": expression, "result": round(float(value), 4)}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left), _eval(node.right))
    raise CalcError("Only basic arithmetic is allowed")


def pct_change(old: float, new: float) -> dict[str, Any]:
    if old == 0:
        raise CalcError("Cannot compute percent change from zero")
    result = calculate(f"(({new}) - ({old})) / ({old}) * 100")
    result["label"] = "percent_change"
    return result


def margin(numerator: float, denominator: float) -> dict[str, Any]:
    if denominator == 0:
        raise CalcError("Cannot compute a margin with a zero denominator")
    result = calculate(f"({numerator}) / ({denominator}) * 100")
    result["label"] = "margin"
    return result


def parse_number(token: str) -> float | None:
    raw = token.strip()
    negative = raw.startswith("(") and raw.endswith(")")
    raw = raw.replace("(", "").replace(")", "").replace("$", "").replace(",", "").replace("%", "")
    try:
        value = float(raw)
    except ValueError:
        return None
    return -value if negative else value


def extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for match in NUMBER_TOKEN.findall(text):
        parsed = parse_number(match)
        if parsed is not None:
            values.append(parsed)
    return values


def parse_markdown_table(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells and all(set(cell) <= {"-"} for cell in cells):
            continue
        rows.append(cells)
    return rows


def find_row_values(table_text: str, labels: list[str]) -> dict[str, Any] | None:
    rows = parse_markdown_table(table_text)
    if not rows:
        return None
    years: list[str] = []
    for row in rows[:8]:
        found_years = []
        for cell in row:
            match = re.fullmatch(r"(20\d{2})\*?", cell.strip())
            if match:
                found_years.append(match.group(1))
        if len(found_years) >= 2:
            years = found_years
            break
    lowered_labels = [label.lower() for label in labels]
    best = None
    for row in rows:
        row_label = next((cell for cell in row if cell and parse_number(cell) is None and cell != "%"), "")
        if not row_label:
            continue
        label_l = row_label.lower().strip(" :")
        if label_l in {"change", "year", "years"}:
            continue
        if not any(label in label_l for label in lowered_labels):
            continue
        if ("percent of" in label_l or label_l.endswith(" growth") or label_l.startswith("net change")) and not any(label == label_l for label in lowered_labels):
            continue
        numeric_cells = [
            cell for cell in row
            if parse_number(cell) is not None and not re.fullmatch(r"20\d{2}", cell.strip())
        ]
        numbers = [parse_number(cell) for cell in numeric_cells]
        if not numbers:
            continue
        mapping = {}
        if years:
            usable = numbers[: len(years)] if len(numbers) >= len(years) else numbers
            if len(usable) == len(years):
                mapping = {year: value for year, value in zip(years, usable)}
        score = 0
        for label in lowered_labels:
            if label_l == label:
                score += 8
            elif label_l.startswith(label) or label_l.endswith(label):
                score += 4
            elif label in label_l:
                score += 1
        if label_l.startswith("total "):
            score += 3
        if "net" in label_l:
            score += 2
        candidate = {
            "label": row_label,
            "values": numbers,
            "by_year": mapping,
            "row": row,
            "score": score,
        }
        if best is None or candidate["score"] > best.get("score", 0):
            best = candidate
    return best


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_filings",
            "description": "Search indexed SEC 10-K and 10-Q filings for passages and tables relevant to a question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "ticker": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_table",
            "description": "Extract a financial table row and its yearly values from retrieved filing evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Row labels to look for, such as Services or Purchases of property, plant and equipment.",
                    }
                },
                "required": ["labels"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression. Use this for every computed number.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "percent_change",
            "description": "Compute percent change from an old value to a new value.",
            "parameters": {
                "type": "object",
                "properties": {
                    "old": {"type": "number"},
                    "new": {"type": "number"},
                },
                "required": ["old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "margin",
            "description": "Compute a margin percentage from a numerator and denominator.",
            "parameters": {
                "type": "object",
                "properties": {
                    "numerator": {"type": "number"},
                    "denominator": {"type": "number"},
                },
                "required": ["numerator", "denominator"],
            },
        },
    },
]
