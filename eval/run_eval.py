import json
import logging
import re
from collections import Counter
from pathlib import Path
from uuid import uuid4

from memory_mcp.config import Settings
from memory_mcp.core.extractor import FactExtractor
from memory_mcp.core.resolver import MemoryResolver
from memory_mcp.observability.logging import configure_logging
from memory_mcp.schemas import ResolutionAction
from memory_mcp.storage.llm import LLMClient

logger = logging.getLogger(__name__)


def normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def score(predicted: list[str], expected: list[str]) -> dict[str, float]:
    predicted_counts = Counter(normalize(item) for item in predicted)
    expected_counts = Counter(normalize(item) for item in expected)
    true_positive = sum((predicted_counts & expected_counts).values())
    precision = true_positive / sum(predicted_counts.values()) if predicted_counts else 0.0
    recall = true_positive / sum(expected_counts.values()) if expected_counts else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    configure_logging()
    llm = LLMClient(Settings())
    extractor = FactExtractor(llm)
    resolver = MemoryResolver(llm)
    path = Path(__file__).with_name("dataset.jsonl")
    totals: dict[str, list[float]] = {"naive": [], "resolver": []}

    for line in path.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        naive: list[str] = []
        resolved: list[dict[str, str]] = []
        for turn in case["turns"]:
            facts = extractor.extract(turn).facts
            naive.extend(facts)
            for fact in facts:
                decision = resolver.resolve(fact, resolved)
                if decision.action == ResolutionAction.ADD:
                    assert decision.content is not None
                    resolved.append({"id": str(uuid4()), "content": decision.content})
                elif decision.action == ResolutionAction.UPDATE:
                    assert decision.content is not None and decision.memory_id is not None
                    resolved = [
                        item for item in resolved if item["id"] != str(decision.memory_id)
                    ]
                    resolved.append({"id": str(uuid4()), "content": decision.content})
                elif decision.action == ResolutionAction.DELETE and decision.memory_id is not None:
                    resolved = [
                        item for item in resolved if item["id"] != str(decision.memory_id)
                    ]

        expected = case["expected_active"]
        baseline = score(naive, expected)
        resolver_score = score([item["content"] for item in resolved], expected)
        totals["naive"].append(baseline["f1"])
        totals["resolver"].append(resolver_score["f1"])
        logger.info(
            "Evaluation case",
            extra={"case_id": case["id"], "naive": baseline, "resolver": resolver_score},
        )

    logger.info(
        "Evaluation summary",
        extra={name: sum(values) / len(values) if values else 0.0 for name, values in totals.items()},
    )


if __name__ == "__main__":
    main()
