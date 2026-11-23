"""Tier names and MM:SS parsing shared by the fusion scripts."""

# tier by number of human annotators of a sample
TIER_OF_GROUP = {"3_annotators": "A", "2_annotators": "B",
                 "1_annotator": "C", "0_annotators": "D"}


def mmss(sec):
    sec = max(0, int(round(sec)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def parse(s):
    """'MM:SS' or 'MM:SS-MM:SS' (first time) -> seconds, or None."""
    s = str(s).strip().strip("<>")
    if "-" in s:
        s = s.split("-")[0].strip()
    if ":" not in s:
        return None
    try:
        m, x = s.split(":")
        return int(m) * 60 + int(x)
    except ValueError:
        return None
