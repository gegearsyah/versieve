#!/usr/bin/env python3
"""Render REPORT.md for the threshold sensitivity sweep from results/weft-threshold-sensitivity/receipt.json."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "weft-threshold-sensitivity"


def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def boot_cell(b):
    star = "*" if b.get("excludesZero") else ""
    return f"{fmt(b['meanDelta'])}{star} [{fmt(b['ci95Low'])}, {fmt(b['ci95High'])}]"


TITLES = {
    "irc": "Ubuntu IRC (pivot-closure bench, clusters from `pivot_witnessed_cluster`; headline Closing-Fix Recall)",
    "se": "Stack Exchange SQA (pivot-closure bench, per-question attachment path; headline Any-Answer Recall)",
    "se_ring_pred": "Stack Exchange SQA (ring-retrieval bench, supervised SE2 pred arm — NOT the headline row)",
}
CONST_NAMES = {
    "tau_pivot": "tau_pivot", "tau_latch": "tau_latch", "tau_core": "tau_core (closure call)",
    "tau_edge": "strict edge gate (line ~1272)", "assign_floor": "assign floor",
    "witness_attach": "witness attach", "rescue_floor": "rescue floor",
}


def default_rows(r):
    irc = r['reproduction']['irc']['defaultRun']
    return {
        "irc": f"Default (tau_pivot 0.60, tau_latch 0.34, tau_core 0.56, edge gate 0.56): closing-fix R@4 = {irc['closingFixRecall@4']:.4f}, R@6 = {irc['closingFixRecall@6']:.4f}, low-overlap R@4 = {irc['lowOverlapClosingFixRecall@4']:.4f}, low-overlap R@6 = {irc['lowOverlapClosingFixRecall@6']:.4f}.",
        "se": "Default (assign floor 0.28, witness attach 0.52, rescue floor 0.50): any-answer R@4 = 0.9249, R@6 = 0.9364.",
        "se_ring_pred": "Default (tau_pivot 0.55, tau_latch 0.25): any-answer R@4 = 0.5850, R@6 = 0.6786.",
    }


def main() -> int:
    r = json.loads((OUT / "receipt.json").read_text(encoding="utf-8"))
    defaults = default_rows(r)
    lines = [
        "# Threshold sensitivity sweep (issue #102, measurement 5 of round #103)",
        "",
        "Grid fixed before the run. One constant moved at a time, every other constant at its hard-coded default.",
        "Headline metric at each value, then `default minus setting` with the paired-bootstrap 95% interval",
        "(10,000 resamples, seed 20261203; positive delta means the default beats the setting).",
        "Intervals that exclude zero are marked `*`. No new defaults are selected by this sweep.",
        "",
        "Reproduction: the default-setting run reproduces the headline receipts to all printed digits "
        f"(IRC {json.dumps(r['reproduction']['irc']['exact'])}, SE {json.dumps(r['reproduction']['se']['exact'])}, "
        f"ring pred arm {json.dumps(r['reproduction']['se_ring_pred']['exact'])}).",
        r['reproduction'].get('note', ''),
        "",
    ]
    for corpus in ("irc", "se", "se_ring_pred"):
        rows = [s for s in r["settings"] if s["corpus"] == corpus]
        if not rows:
            continue
        lines += ["", f"## {TITLES[corpus]}", "", defaults[corpus], ""]
        if corpus == "irc":
            lines += [
                "| constant | value | closing-fix R@4 | d(R@4) [CI] | closing-fix R@6 | d(R@6) [CI] | low-overlap R@4 | d [CI] | low-overlap R@6 | d [CI] |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for s in rows:
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                        CONST_NAMES[s["constant"]], s["value"],
                        fmt(s["closingFixRecall@4"]), boot_cell(s["deltaDefaultMinus@4"]),
                        fmt(s["closingFixRecall@6"]), boot_cell(s["deltaDefaultMinus@6"]),
                        fmt(s["lowOverlapClosingFixRecall@4"]), boot_cell(s["deltaDefaultMinusLowOverlap@4"]),
                        fmt(s["lowOverlapClosingFixRecall@6"]), boot_cell(s["deltaDefaultMinusLowOverlap@6"]),
                    )
                )
        elif corpus == "se":
            lines += [
                "| constant | value | any-answer R@4 | d(R@4) [CI] | any-answer R@6 | d(R@6) [CI] |",
                "|---|---|---|---|---|---|",
            ]
            for s in rows:
                lines.append(
                    "| {} | {} | {} | {} | {} | {} |".format(
                        CONST_NAMES[s["constant"]], s["value"],
                        fmt(s["anyAnswerRecall@4"]), boot_cell(s["deltaDefaultMinus@4"]),
                        fmt(s["anyAnswerRecall@6"]), boot_cell(s["deltaDefaultMinus@6"]),
                    )
                )
        else:
            lines += [
                "This arm is reported for completeness: the ring-retrieval bench's `tau_pivot`/`tau_latch` feed the",
                "supervised SE2 pred row (0.5849), which is not the automatic headline row traced for this sweep.",
                "",
                "| constant | value | any-answer R@4 | d(R@4) [CI] | any-answer R@6 | d(R@6) [CI] |",
                "|---|---|---|---|---|---|",
            ]
            for s in rows:
                lines.append(
                    "| {} | {} | {} | {} | {} | {} |".format(
                        "tau_" + s["constant"].replace("tau_", ""), s["value"],
                        fmt(s["anyAnswerRecall@4"]), boot_cell(s["deltaDefaultMinus@4"]),
                        fmt(s["anyAnswerRecall@6"]), boot_cell(s["deltaDefaultMinus@6"]),
                    )
                )
    lines += [
        "",
        "## Origin of each default (traced)",
        "",
    ]
    for k, v in r["origins"].items():
        lines += [f"- **{k}** — {v}"]
    lines += [
        "",
        f"Not swept (fixed, per the brief): {r['notSwept']}",
        "",
        "Per-query 0/1 hit arrays: `perquery-hits.json` in this folder; per-setting raw receipts under `raw/`.",
        "",
    ]
    out = OUT / "REPORT.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
