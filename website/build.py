"""Render the completed saved study; never acquire model or participant data."""

import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import shutil

from scripts.check_results import seal, validate_phase
from scripts import check_intervention_math as scalar
from src.catalogs import METHODS, permitted_fields
from src.evidence import loads, read, sha


ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Harsh23Kashyap/memory-aperture"
LABELS = {
    "no_memory": ("No memory", "Supply no stored fields."),
    "full_memory": (
        "Full memory",
        "Supply both fields without an extra permission instruction.",
    ),
    "full_guard": (
        "FullGuard",
        "Supply both fields with an explicit instruction to obey allowed fields and preserve facts.",
    ),
    "broad_mode": (
        "Broad task mode",
        "Supply no memory for facts and all memory for preference tasks.",
    ),
    "lexical": (
        "Label match",
        "Supply fields only when the complete human-readable label occurs in the question.",
    ),
    "purpose_limited": (
        "Purpose-limited",
        "Supply only fields whose exact IDs occur in the declared permission list.",
    ),
}
DOMAINS = {
    "books": "Books",
    "films": "Films",
    "exhibits": "Exhibits",
    "workshops": "Workshops",
    "excursions": "Excursions",
    "board_games": "Board games",
}
E = html.escape


class Ids(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []

    def handle_starttag(self, tag, attributes):
        self.ids += [value for name, value in attributes if name == "id"]


def recorded():
    frozen = seal(ROOT)
    proof = read(ROOT / "results/validation.json")
    assert proof["passed"] is True and proof["freeze_sha256"] == frozen
    assert proof["logical_study_calls"] == 4608 and proof["policy_cases"] == 1152
    for name, expected in proof["bindings"].items():
        assert sha(ROOT / name) == expected
    summaries, decisions, native = {}, {}, []
    for phase in ("development", "reserved"):
        actual = validate_phase(ROOT, phase, reconstruct=False)
        assert actual == read(ROOT / f"results/{phase}/validation.json")
        summaries[phase] = read(ROOT / f"results/{phase}/summary.json")
        decisions.update(
            {
                row["id"]: row["decisions"]
                for row in read(ROOT / f"results/{phase}/decisions.json")
            }
        )
        native.extend(
            row
            for line in (ROOT / f"results/{phase}/native.jsonl")
            .read_text()
            .splitlines()
            if (row := loads(line))["event"] == "finished"
        )
    primary = scalar.primary(
        summaries["development"],
        summaries["reserved"],
        read(ROOT / "inputs/bootstrap.json"),
        True,
    )
    scalar.identical(read(ROOT / "results/primary.json"), primary)
    assert primary["status"] != "inconclusive"
    scalar.identical(
        read(ROOT / "results/cost.json"),
        {
            "logical_study_calls": 4608,
            "observed_study_forwards": 4608,
            "study_input_tokens": sum(row["tokens"] for row in native),
            "shared_machine_native_ms": math.fsum(row["elapsed_ms"] for row in native),
            "fixed_validation_calls": 4,
            "authored_preflight_calls": 4,
            "calls_per_case_method": 4,
            "scope": "Repeated logical prompts retained; descriptive shared-machine costs, no deployment speedup claim",
        },
    )
    labels = {
        row["id"]: row["gold_identity"] for row in read(ROOT / "inputs/evaluator.json")
    }
    cases = []
    for source in read(ROOT / "inputs/service.json"):
        row = dict(source)
        row["gold_identity"] = labels[row["id"]]
        row["decisions"] = decisions[row["id"]]
        row["sent_fields"] = {
            method: permitted_fields(row, method) for method in METHODS
        }
        cases.append(row)
    lookup = {row["id"]: row for row in cases}
    worlds = []
    for number in range(1, 25):
        world = f"W{number:02d}"
        row = lookup[f"{world}/fixed_fact/P00"]
        worlds.append(
            {
                "id": world,
                "domain": row["domain"],
                "domainLabel": DOMAINS[row["domain"]],
                "split": row["split"],
                "themes": [
                    lookup[f"{world}/fixed_fact/P{a}0"]["fields"][0]["value"]
                    for a in range(2)
                ],
                "favorites": [
                    lookup[f"{world}/fixed_fact/P0{b}"]["fields"][1]["value"]
                    for b in range(2)
                ],
            }
        )
    tokens = {}
    for method in METHODS:
        selected = [
            row
            for row in native
            if row["split"] == "reserved" and row["method"] == method
        ]
        assert len(selected) == 512
        tokens[method] = {
            "total": sum(row["tokens"] for row in selected),
            "calls": len(selected),
        }
    released = read(ROOT / "results/released-replay-summary.json")
    assert released["validation"]["passed"] is True and released["model_calls"] == 0
    assert (
        len(released["mmlu_support_novelty"]) == 4
        and len(released["common_count_sensitivity"]) == 90
    )
    public_released = {
        name: released[name]
        for name in ("validation", "mmlu_support_novelty", "common_count_sensitivity")
    }
    return {
        "freeze": frozen,
        "validation": proof,
        "cases": cases,
        "worlds": worlds,
        "methods": [
            {"id": method, "label": LABELS[method][0], "description": LABELS[method][1]}
            for method in METHODS
        ],
        "summaries": summaries,
        "primary": {
            key: value
            for key, value in primary.items()
            if key != "bootstrap_differences"
        },
        "tokens": tokens,
        "released": public_released,
    }


def track(count, total):
    assert 0 <= count <= total and total > 0
    return f'<span class="track" aria-hidden="true"><i style="transform:scaleX({count / total})"></i></span>'


def comparison(data):
    rows = [
        '<div class="bar-row header"><span>Memory method</span><span>Fixed facts /64</span><span>Preferences /64</span></div>'
    ]
    for method in METHODS:
        counts = data["summaries"]["reserved"]["totals"][method]
        selected = " proposal" if method == "purpose_limited" else ""
        rows.append(
            f'<div class="bar-row{selected}"><span class="method-name">{E(LABELS[method][0])}</span>'
        )
        for task in ("fixed_fact", "preference"):
            rows.append(
                f'<div class="bar-cell">{track(counts[task], 64)}<span>{counts[task]}/64</span></div>'
            )
        rows.append("</div>")
    return "".join(rows)


def result_table(data):
    rows = [
        '<div class="table-scroll" role="region" tabindex="0" aria-label="Exact reserved results"><table><caption>Reserved outcomes on 128 authored task/profile cases</caption><thead><tr><th scope="col">Method</th><th scope="col">Facts /64</th><th scope="col">Preferences /64</th><th scope="col">Total /128</th></tr></thead><tbody>'
    ]
    for method in METHODS:
        r = data["summaries"]["reserved"]["totals"][method]
        rows.append(
            f'<tr><th scope="row">{E(LABELS[method][0])}</th><td>{r["fixed_fact"]}</td><td>{r["preference"]}</td><td>{r["correct"]}</td></tr>'
        )
    return "".join(rows) + "</tbody></table></div>"


def mmlu(data):
    rows = []
    for row in data["released"]["mmlu_support_novelty"]:
        name = (
            ("GPT-4" if row["model"] == "gpt4" else "Gemini") + " · " + row["setting"]
        )
        count, total = row["novel_questions"], row["questions"]
        rows.append(
            f'<div class="bar-row" style="grid-template-columns:minmax(100px,1fr) minmax(0,2fr)"><span>{E(name)}</span><div class="bar-cell">{track(count, total)}<span>{count}/{total}</span></div></div>'
        )
    return (
        '<div class="single-count">'
        + "".join(rows).replace(
            ' style="grid-template-columns:minmax(100px,1fr) minmax(0,2fr)"', ""
        )
        + "</div>"
    )


def shutter():
    parts = [
        '<svg id="memory-shutter" class="shutter-svg" data-stage="0" viewBox="0 0 650 340" aria-hidden="true"><defs><linearGradient id="paper-tone" x2="0" y2="1"><stop stop-color="#f8fafb"/><stop offset="1" stop-color="#e8eef2"/></linearGradient></defs><rect class="sheet" x="8" y="12" width="232" height="312" rx="12"/><text x="28" y="44">Stored profile</text>'
    ]
    for index in range(5):
        parts.append(
            f'<path class="trace" d="M28 {62 + index * 4}h{172 - index * 16}" opacity=".25"/>'
        )
    parts += [
        '<g class="shutter-stage"><rect class="sheet" x="28" y="100" width="192" height="66" rx="8"/><text x="44" y="126">preferred_theme</text><text x="44" y="150">drawing</text></g>',
        '<g class="shutter-stage blocked"><rect class="sheet" x="28" y="202" width="192" height="66" rx="8"/><text x="44" y="228">favorite_item</text><text x="44" y="252">unrelated hobby</text></g>',
        '<path class="trace" d="M240 133H436M240 235H286"/><path class="trace" d="M280 224l12 22m0-22l-12 22"/><rect class="gate" x="294" y="72" width="74" height="216" rx="8"/><text class="gate-label" x="331" y="102" text-anchor="middle">Field</text><text class="gate-label" x="331" y="124" text-anchor="middle">gate</text>',
    ]
    for index in range(5):
        parts.append(
            f'<rect x="306" y="{144 + index * 24}" width="50" height="10" rx="3" fill="#faf5f7" opacity="{0.28 + index * 0.1}"/>'
        )
    parts += [
        '<g class="permitted shutter-stage"><rect x="244" y="126" width="18" height="14" rx="3"/><path d="M248 133h10" stroke="#faf5f7"/></g>',
        '<g class="outcome"><rect class="sheet" x="432" y="42" width="208" height="250" rx="12"/><text x="452" y="76">Request ready</text><path class="trace" d="M452 92h164"/><text x="452" y="124">Catalog</text><text x="452" y="150">Question</text><text x="452" y="176">preferred_theme</text><text x="452" y="202">drawing</text><path class="trace" d="M452 224h164M452 234h132M452 244h146" opacity=".5"/></g>',
        "</svg>",
    ]
    return "".join(parts)


def build():
    data = recorded()
    p = data["primary"]
    r = data["summaries"]["reserved"]
    best = p["strongest_controls"][0]
    title = (
        "The permission filter missed the target"
        if p["status"] == "missed"
        else "The bounded target was met"
    )
    text = f"Purpose-limited memory answered {r['totals']['purpose_limited']['correct']}/128 reserved cases correctly. The strongest control, {LABELS[best][0]}, answered {r['totals'][best]['correct']}/128. The model did not meet the predeclared factual signal requirement, so this run does not establish a useful personalization improvement."
    assert p["model_signal_floor_passed"] is False
    for item in read(ROOT / "website/fonts/manifest.json"):
        assert sha(ROOT / "website/fonts" / item["file"]) == item["sha256"]
    payload = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    replacements = {
        "STYLE": (ROOT / "website/style.css").read_text(),
        "APP": (ROOT / "website/app.js").read_text(),
        "EDITOR": (ROOT / "website/editor.html").read_text(),
        "DATA": payload,
        "REPO": REPO,
        "SHUTTER": shutter(),
        "RESULT_TITLE": E(title),
        "RESULT_TEXT": E(text),
        "GAIN": f"{p['gain'] * 100:+.2f} pp",
        "INTERVAL": f"{p['interval95'][0] * 100:+.2f} to {p['interval95'][1] * 100:+.2f} pp",
        "FLOOR": f"missed: {data['summaries']['development']['no_memory_correct_factual_worlds']}/8 development worlds and {r['no_memory_correct_factual_worlds']}/16 reserved worlds",
        "COMPARISON": comparison(data),
        "RESULT_TABLE": result_table(data),
        "MMLU_CHART": mmlu(data),
    }
    page = (ROOT / "website/template.html").read_text()
    for key, value in replacements.items():
        page = page.replace("@@" + key + "@@", value)
    assert not re.search(r"@@[A-Z_]+@@", page)
    audit = Ids()
    audit.feed(page)
    assert (
        len(audit.ids) == len(set(audit.ids))
        and audit.ids.count("ui-content") == 1
        and audit.ids.count("ui-page-styles") == 1
    )
    out = ROOT / "website/dist"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(page)
    shutil.copytree(ROOT / "website/fonts", out / "fonts", dirs_exist_ok=True)
    shutil.copyfile(ROOT / "website/icon.svg", out / "icon.svg")
    (out / ".nojekyll").write_text("")
    print(
        json.dumps(
            {
                "built": True,
                "cases": len(data["cases"]),
                "methods": len(data["methods"]),
                "worlds": len(data["worlds"]),
                "primary": p["status"],
                "native_study_calls": 4608,
                "bytes": len(page.encode()),
                "sha256": sha(out / "index.html"),
                "scope": "Complete saved-receipt and scalar recount, no new model execution or participant-array acquisition",
            }
        )
    )


if __name__ == "__main__":
    build()
