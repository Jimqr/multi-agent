"""Run the Requirements Analyst against every configured provider and compare.

Run from the project root:
    python scripts/compare_analyst.py

Writes one JSON artifact per provider to ./out/ and prints a comparison.
Providers without an API key are skipped. The same RequirementsAnalyst runs
for every provider; only the injected provider and model differ.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from app.agents import AgentInput
from app.agents.requirements import RequirementsAnalyst
from app.providers.base import ProviderError
from app.providers.registry import DEFAULT_SPECS, load_registry

REQUEST = (
    "Build an Android file manager app. Users can browse files, delete files, "
    "and move files between folders. The app must work offline."
)

# Lexical warnings, NOT semantic validation. A term in an acceptance criterion
# is flagged when the term never appears in the request. This cannot detect an
# unsupported behavior described with words the request does use (e.g. a new
# folder-selection step when the request already mentions folders).
LEXICAL_TERMS = [
    "confirm", "folder", "permission", "storage", "location",
    "button", "dialog", "notification", "second", "threshold",
]

OUT_DIR = Path("out")


def lexical_warnings(output) -> list[str]:
    if output.artifact is None:
        return []
    warnings = []
    request_lower = REQUEST.lower()
    for ac in output.artifact.acceptance_criteria:
        text = ac.criterion.lower()
        for term in LEXICAL_TERMS:
            if term in text and term not in request_lower:
                warnings.append(f"{ac.requirement_id}: '{term}' in criterion, not in request")
    return warnings


async def run_provider(registry, spec):
    provider = registry.get(spec.name)
    agent = RequirementsAnalyst(provider, model=registry.model_for(spec.name))
    try:
        output = await agent.run(AgentInput(task=REQUEST))
    except ProviderError as exc:
        return spec.name, None, f"provider error: {type(exc).__name__}: {exc}"
    return spec.name, output, None


def print_summary(results):
    print("\n=== Summary ===")
    header = (f"{'provider':<12}{'status':<8}{'FR':>4}{'NFR':>5}{'con':>5}"
              f"{'asm':>5}{'amb':>5}{'ac':>5}{'warn':>6}")
    print(header)
    print("-" * len(header))
    for name, output, note in results:
        if output is None:
            print(f"{name:<12}{note}")
            continue
        if output.artifact is None:
            print(f"{name:<12}{'FAIL':<8}errors: {output.validation_errors}")
            continue
        a = output.artifact
        status = "OK" if output.success else "FAIL"
        print(
            f"{name:<12}{status:<8}{len(a.functional_requirements):>4}"
            f"{len(a.non_functional_requirements):>5}{len(a.constraints):>5}"
            f"{len(a.assumptions):>5}{len(a.ambiguities):>5}"
            f"{len(a.acceptance_criteria):>5}{len(lexical_warnings(output)):>6}"
        )


def print_detail(results):
    for name, output, note in results:
        print(f"\n=== {name} ===")
        if output is None:
            print(note)
            continue
        if output.artifact is None:
            print("validation errors:")
            for e in output.validation_errors:
                print(f"  - {e}")
            continue
        a = output.artifact
        print(f"summary: {a.summary}")
        print("functional:")
        for r in a.functional_requirements:
            print(f"  {r.id}: {r.statement}")
        print("non-functional:")
        for r in a.non_functional_requirements:
            print(f"  {r.id}: {r.statement}")
        print("constraints:")
        for c in a.constraints:
            print(f"  - {c.statement}")
        print("assumptions:")
        for x in a.assumptions:
            print(f"  {x.id}: {x.statement}")
        print("ambiguities:")
        for q in a.ambiguities:
            print(f"  - {q.question}")
        print("acceptance criteria:")
        for ac in a.acceptance_criteria:
            print(f"  {ac.requirement_id}: {ac.criterion}")
        warnings = lexical_warnings(output)
        print("lexical warnings:")
        if not warnings:
            print("  (none)")
        for w in warnings:
            print(f"  {w}")


async def main() -> int:
    registry = load_registry(".env")
    available = set(registry.available())
    if not available:
        print("No API keys found in .env. Nothing to run.")
        return 1

    OUT_DIR.mkdir(exist_ok=True)
    results = []
    for spec in DEFAULT_SPECS:
        if spec.name not in available:
            results.append((spec.name, None, "skipped: no API key"))
            continue
        name, output, note = await run_provider(registry, spec)
        if output is not None:
            (OUT_DIR / f"{name}.json").write_text(output.model_dump_json(indent=2))
        results.append((name, output, note))

    print_summary(results)
    print_detail(results)
    print(f"\nArtifacts written to {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
