"""Short spoken prompts and a screen text for recording rounds with several parts on the table."""

from collections.abc import Mapping, Sequence

PART = {"good": "good", "missing_hole": "hole missing", "missing_tab": "tab missing"}
BIN = {"ok": "yellow box", "nok_hole": "brown box", "nok_tab": "foam box", "review": "METAL BOWL"}

Row = Mapping[str, str]


def pause(rows: Sequence[Row], episode: int, repeat: bool = False) -> str:
    """Spoken after an episode; empty if the next part of the round follows without a pause."""
    if repeat:
        return "Repeat. Put the part back, then press right."
    done = rows[episode]["round"]
    if episode + 1 >= len(rows):
        return f"Round {done} is finished. All rounds are finished."
    following = rows[episode + 1]["round"]
    if following == done:
        return ""
    return f"Round {done} is finished. Now place round {following}, then press right."


def screen(rows: Sequence[Row], episode: int) -> str:
    """The round of an episode as a small table; an arrow marks the episode."""
    row = rows[episode]
    lines = [f"ROUND {row['round']}    tabs to the {row['tab_direction']}"]
    for index, part in enumerate(rows):
        if part["round"] == row["round"]:
            mark = "->" if index == episode else "  "
            name = PART[part["variant"]]
            lines.append(f" {mark} {part['position']}   {name:<13} {BIN[part['bin']]}")
    line = "=" * 44
    return "\n".join(["", line, *lines, line, ""])
