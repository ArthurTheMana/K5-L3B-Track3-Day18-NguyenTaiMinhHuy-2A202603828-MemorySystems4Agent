
from __future__ import annotations

import json
import tempfile
import unicodedata

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """TODO CP4: read JSON conversations from disk."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def recall_points(answer: str, expected: list[str]) -> float:
    """TODO CP4: return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0

    normalized_answer = unicodedata.normalize(
        "NFC", answer
    ).casefold()

    matches = sum(
        unicodedata.normalize("NFC", fact).casefold()
        in normalized_answer
        for fact in expected
    )

    if matches == len(expected):
        return 1.0

    if matches > 0:
        return 0.5

    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """TODO CP4: add a lightweight quality score for offline mode."""

    if not answer.strip():
        return 0.0

    recall = recall_points(answer, expected)

    # Quality is recall-based, with an extra point
    # for producing a non-empty response.
    return 1.0 + 4.0 * recall


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config,
) -> BenchmarkRow:
    """TODO CP4: evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    thread_ids: set[str] = set()

    recall_scores: list[float] = []
    quality_scores: list[float] = []

    user_ids = {
        conversation["user_id"]
        for conversation in conversations
    }

    memory_before = sum(
        agent.memory_file_size(user_id)
        for user_id in user_ids
    )

    for index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        conversation_id = conversation["id"]

        training_thread = (
            f"train:{index}:{user_id}:{conversation_id}"
        )

        thread_ids.add(training_thread)

        # Feed training messages in their original order.
        for message in conversation["turns"]:
            agent.reply(
                user_id,
                training_thread,
                message,
            )

        # Evaluate recall immediately after each conversation.
        for question_index, item in enumerate(
            conversation["recall_questions"]
        ):
            recall_thread = (
                f"recall:{index}:{user_id}:"
                f"{conversation_id}:{question_index}"
            )

            thread_ids.add(recall_thread)

            # Expected answers must never enter the agent.
            result = agent.reply(
                user_id,
                recall_thread,
                item["question"],
            )

            answer = result["response"]
            expected = item["expected_contains"]

            recall_scores.append(
                recall_points(answer, expected)
            )

            quality_scores.append(
                heuristic_quality(answer, expected)
            )

    # Include both training and recall threads.
    total_agent_tokens = sum(
        agent.token_usage(thread_id)
        for thread_id in thread_ids
    )

    total_prompt_tokens = sum(
        agent.prompt_token_usage(thread_id)
        for thread_id in thread_ids
    )

    total_compactions = sum(
        agent.compaction_count(thread_id)
        for thread_id in thread_ids
    )

    memory_after = sum(
        agent.memory_file_size(user_id)
        for user_id in user_ids
    )

    average_recall = (
        sum(recall_scores) / len(recall_scores)
        if recall_scores else 0.0
    )

    average_quality = (
        sum(quality_scores) / len(quality_scores)
        if quality_scores else 0.0
    )

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=average_recall,
        response_quality=average_quality,
        memory_growth_bytes=memory_after - memory_before,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """TODO CP4: print a markdown table or tabulated output."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]

    data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.4f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]

    return tabulate(
        data,
        headers=headers,
        tablefmt="github",
        disable_numparse=True,
    )


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(
        Path(__file__).resolve().parents[2]
    )

    # TODO CP4:
    # - load both datasets from root/lab/raw-data
    # - use tempfile.TemporaryDirectory and dataclasses.replace for isolated suite state
    # - initialize baseline and advanced agents with force_offline=True
    # - run benchmarks
    # - print comparison tables

    suites = [
        (
            "Standard benchmark",
            "conversations.json",
        ),
        (
            "Long-context stress benchmark",
            "advanced_long_context.json",
        ),
    ]

    for title, filename in suites:
        conversations = load_conversations(
            config.data_dir / filename
        )

        rows: list[BenchmarkRow] = []

        # Every agent receives a clean temporary state.
        for agent_name, agent_class in (
            ("Baseline", BaselineAgent),
            ("Advanced", AdvancedAgent),
        ):
            with tempfile.TemporaryDirectory() as temp_dir:
                isolated_config = replace(
                    config,
                    state_dir=Path(temp_dir),
                    live_mode=False,
                )

                agent = agent_class(
                    isolated_config,
                    force_offline=True,
                )

                row = run_agent_benchmark(
                    agent_name,
                    agent,
                    conversations,
                    isolated_config,
                )

                rows.append(row)

        print(f"\n## {title}\n")
        print(format_rows(rows))


if __name__ == "__main__":
    main()
