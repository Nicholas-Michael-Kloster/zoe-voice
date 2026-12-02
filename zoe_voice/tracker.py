"""MS-DOS-style tracker printout of a performance."""
from __future__ import annotations

from .mood import DEFAULT_BASELINE
from .score import CONTROLS, SHORT


def bar(v: float, n: int = 6) -> str:
    k = int(round(max(0, min(127, v)) / 127 * n))
    return "#" * k + "." * (n - k)


def render(timeline: list[dict], title: str = "", policy: str = "", reason: str = "") -> str:
    w = 96
    head = " " + "  ".join(f"{SHORT[c]}{' ' * 4}" for c in CONTROLS)
    lines = ["+" + "=" * (w - 2) + "+",
             "|" + f" ZOE-VOICE TRACKER v1.0   {title}"[: w - 2].ljust(w - 2) + "|",
             "+" + "-" * (w - 2) + "+",
             "| TIME   EVT   |" + head.ljust(w - 17)[: w - 17] + "|",
             "+" + "-" * (w - 2) + "+"]
    rows = []
    for e in timeline:
        k = e["kind"]
        if k == "gap" or e.get("init"):
            continue
        st = e.get("state") or DEFAULT_BASELINE
        meters = " ".join(f"{bar(st[c])}{int(st[c]):>3}" for c in CONTROLS)
        data = {"cc": lambda: f"{SHORT[e['name']]}={e['value']}",
                "say": lambda: f"\"{e['text']}\"",
                "sing": lambda: f"\"{e.get('text', '')}\" (note={e.get('note', 64)})",
                "vocal": lambda: f"<{e['name']} {e['intensity']}>",
                "rest": lambda: f"... {e['ms']}ms {e.get('reason', '')}"}[k]()
        rows.append(f"| {e['t0']:6.2f} {k.upper():5} | {meters} | {data}")
    if not rows:
        rows.append("| (no events)")
    first = next((e["state"] for e in timeline if e.get("state")), None)
    if first:
        lines.append("| START        | " + " ".join(f"{bar(first[c])}{int(first[c]):>3}" for c in CONTROLS) + " |")
    lines += [r if len(r) <= w + 40 else r[: w + 37] + "..." for r in rows]
    if policy and policy != "speak":
        lines.append("+" + "-" * (w - 2) + "+")
        lines.append(f"| POLICY: {policy.upper()} - {reason}")
    lines.append("+" + "=" * (w - 2) + "+")
    return "\n".join(lines)
