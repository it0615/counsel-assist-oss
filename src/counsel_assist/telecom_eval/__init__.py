"""Replay the bundled synthetic telecom conversations through the RAG engine."""

import argparse
import asyncio
import hashlib
import json
from importlib.resources import files
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

from counsel_assist.knowledge.sample import TENANT, VERSION, seed_sample_knowledge
from counsel_assist.models import ConversationState, ConversationTurn
from counsel_assist.rag.llm import DeterministicGenerator, VLLMGenerator
from counsel_assist.rag.pipeline import CustomGraphRAG
from counsel_assist.rag.state import ConversationStateBuilder
from counsel_assist.rag.store import InMemoryKnowledgeStore
from counsel_assist.rag.telco_reading import TelcoTurnReading
from counsel_assist.rag.trace import TraceRegistry


# The annotation vocabulary groups finer-grained actions with the underlying task.
GOAL_GROUPS = {
    "billing.difference": "billing.compare_account",
    "billing.access": "billing.account",
    "outage.recap": "outage.next",
    "cancel.proceed": "cancel.lookup",
    "cancel.schedule": "cancel.lookup",
}


def _label(reading: TelcoTurnReading | None) -> str | None:
    if reading is None:
        return None
    name = f"{reading.topic}.{reading.goal}"
    return GOAL_GROUPS.get(name, name)


def _summary(records: dict[str, list[dict]], *, live: bool) -> dict:
    rows = [row for session in records.values() for row in session]
    agreed = [row for row in rows if row["labels"][0] == row["labels"][1]]
    result = {
        "sessions": len(records),
        "turns": len(rows),
        "agreed_goal_turns": len(agreed),
        "raw_topic_correct": sum(
            bool(row["raw"]) and row["raw"].split(".")[0] == row["labels"][0].split(".")[0]
            for row in rows
        ),
        "applied_topic_correct": sum(
            row["topic"] == row["labels"][0].split(".")[0] for row in rows
        ),
        "raw_goal_correct": sum(row["raw"] == row["labels"][0] for row in agreed),
        "applied_goal_correct": sum(row["applied"] == row["labels"][0] for row in agreed),
        "missing_readings": sum(row["raw"] is None for row in rows),
        "review_turns": sum(row["status"] == "needs_review" for row in rows),
    }
    if live:
        latencies = sorted(row["seconds"] for row in rows)
        result.update(
            retries=sum(row["reading_metrics"].get("generation_attempts", 0) > 1 for row in rows),
            terminal_json_errors=sum("json_contract_error" in row["reading_metrics"] for row in rows),
            median_seconds=round(median(latencies), 4),
            p95_seconds=round(latencies[(len(latencies) * 95 - 1) // 100], 4),
        )
    return result


async def evaluate(generator: VLLMGenerator | None = None) -> dict:
    """Use fresh model calls or replay the recorded readings without a model."""
    package = files(__package__)
    data = package.joinpath("sessions.json").read_bytes()
    cases = json.loads(data)
    digest = hashlib.sha256(data).hexdigest()
    recorded = None
    if generator is None:
        reference = json.loads(package.joinpath("recorded.json").read_bytes())
        if reference["input_sha256"] != digest or set(reference["readings"]) != set(cases):
            raise ValueError("The recorded readings do not match the bundled conversations.")
        recorded = reference["readings"]
        if any(len(recorded[key]) != len(turns) for key, turns in cases.items()):
            raise ValueError("The recorded readings have a different number of turns.")
    store = InMemoryKnowledgeStore()
    await seed_sample_knowledge(store)
    engine = CustomGraphRAG(
        store, generator or DeterministicGenerator(), TraceRegistry(),
        generation_mode="llm", policy_support_mode="off", policy_simulation_mode="off",
    )
    limiter = asyncio.Semaphore(3)

    async def replay(case_id: str) -> list[dict]:
        state = ConversationState(session_id=uuid4().hex, tenant_id=TENANT)
        builder = ConversationStateBuilder()
        rows = []
        for index, turn in enumerate(cases[case_id]):
            text = turn["text"]
            async with limiter:
                started = perf_counter()
                if recorded is None:
                    reading = await engine.interpret_customer_turn(state, text)
                else:
                    reading = TelcoTurnReading.model_validate(recorded[case_id][index]).checked(text)
                builder.append(state, ConversationTurn(channel="customer", text=text), reading=reading)
                await engine.route_query_state(state, VERSION)
                response = await engine.recommend(state, VERSION)
                row = {
                    "turn": index + 1, "text": text, "labels": turn["labels"],
                    "raw": _label(reading), "applied": _label(state.telco_reading),
                    "topic": state.intent, "say": response.say, "actions": response.next_actions,
                    "status": response.status, "policies": [c.node_id for c in response.citations],
                }
                if recorded is None:
                    row["reading_metrics"] = state.reading_metrics.copy()
                    row["seconds"] = round(perf_counter() - started, 5)
                rows.append(row)
        return rows

    records = dict(zip(cases, await asyncio.gather(*(replay(key) for key in cases)), strict=True))
    return {
        "mode": "live" if generator else "recorded",
        "model": generator.model if generator else reference["model"],
        "model_revision": None if generator else reference["revision"],
        "input_sha256": digest,
        "summary": _summary(records, live=generator is not None),
        "results": records,
    }


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recorded", action="store_true", help="Replay saved labels, without model calls.")
    mode.add_argument("--model", help="Model identifier from the local Chat Completions server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    generator = None
    if args.model:
        url = urlsplit(args.base_url)
        if (
            url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}
            or url.username or url.password or url.query or url.fragment
        ):
            parser.error("Use a local HTTP model server.")
        generator = VLLMGenerator(args.base_url, args.model, timeout_seconds=55, max_tokens=160)
        if asyncio.run(generator.health()).get("status") != "ok":
            parser.error("The model is unavailable at this address.")
    report = asyncio.run(evaluate(generator))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps({"mode": report["mode"], **report["summary"]}, ensure_ascii=False))
    if report["summary"]["missing_readings"]:
        raise SystemExit(2)
