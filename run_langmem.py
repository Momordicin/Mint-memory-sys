import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.store.memory import InMemoryStore
from langmem import create_memory_store_manager


LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.8-27b")
LLM_API_BASE = os.getenv("LLM_API_BASE", "http://127.0.0.1:8000/v1")

EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
EMBED_API_BASE = os.getenv("EMBED_API_BASE", "http://127.0.0.1:8001/v1")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))

API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")


def parse_date(value):
    formats = [
        "%Y/%m/%d (%a) %H:%M",
        "%Y/%m/%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def session_to_messages(session_date, session):
    messages = []

    for i, turn in enumerate(session):
        content = turn["content"]

        if i == 0:
            content = f"[Conversation date: {session_date}]\n{content}"

        messages.append({
            "role": turn["role"],
            "content": content,
        })

    return messages


def create_llm():
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_API_BASE,
        api_key=API_KEY,
        temperature=0,
        use_responses_api=False,
    )


def create_embeddings():
    return OpenAIEmbeddings(
        model=EMBED_MODEL,
        base_url=EMBED_API_BASE,
        api_key=API_KEY,
        check_embedding_ctx_length=False,
    )


def serialize_value(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    return value


def serialize_search_item(item, rank=None):
    result = {
        "namespace": list(item.namespace),
        "key": item.key,
        "value": serialize_value(item.value),
        "score": item.score,
        "created_at": item.created_at.isoformat() if item.created_at else None,
        "updated_at": item.updated_at.isoformat() if item.updated_at else None,
    }

    if rank is not None:
        result["rank"] = rank

    return result


async def run_item(item, top_k):
    store = InMemoryStore(
        index={
            "dims": EMBED_DIM,
            "embed": create_embeddings(),
        }
    )

    manager = create_memory_store_manager(
        create_llm(),
        namespace=("memories",),
        store=store,
        query_limit=top_k,
    )

    sessions = sorted(
        zip(
            item["haystack_session_ids"],
            item["haystack_dates"],
            item["haystack_sessions"],
        ),
        key=lambda x: parse_date(x[1]),
    )

    ingestion_log = []

    for session_id, session_date, session in sessions:
        output = await manager.ainvoke({
            "messages": session_to_messages(session_date, session)
        })

        ingestion_log.append({
            "session_id": session_id,
            "session_date": session_date,
            "memory_changes": output,
        })

    retrieved = await manager.asearch(
        query=item["question"],
        limit=top_k,
    )

    all_memories = await manager.asearch(
        query=None,
        limit=10000,
    )

    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "question": item["question"],
        "answer": item["answer"],
        "question_date": item["question_date"],
        "answer_session_ids": item["answer_session_ids"],
        "framework": "langmem",
        "llm_model": LLM_MODEL,
        "embedding_model": EMBED_MODEL,
        "top_k": top_k,
        "retrieved": [
            serialize_search_item(memory, rank=i)
            for i, memory in enumerate(retrieved, 1)
        ],
        "all_memories": [
            serialize_search_item(memory)
            for memory in all_memories
        ],
        "ingestion_log": ingestion_log,
    }


def item_path(output, qid):
    return output.parent / "items" / f"{qid}.json"


def item_completed(output, qid):
    path = item_path(output, qid)

    if not path.exists():
        return False

    try:
        with path.open(encoding="utf-8") as f:
            result = json.load(f)
        return "error" not in result
    except Exception:
        return False


def save_item(output, result):
    path = item_path(output, result["question_id"])
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".tmp")

    with tmp.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    tmp.replace(path)


def build_jsonl(output, samples):
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as fout:
        for item in samples:
            path = item_path(output, item["question_id"])

            if not path.exists():
                continue

            with path.open(encoding="utf-8") as f:
                result = json.load(f)

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")


async def main(args):
    with open(args.input, encoding="utf-8") as f:
        samples = json.load(f)

    if args.limit is not None:
        samples = samples[:args.limit]

    output = Path(args.output)

    try:
        for i, item in enumerate(samples, 1):
            qid = item["question_id"]

            if args.resume and item_completed(output, qid):
                print(f"[{i}/{len(samples)}] skip {qid}")
                continue

            print(f"[{i}/{len(samples)}] {qid}")

            try:
                result = await run_item(item, args.top_k)
            except Exception as e:
                result = {
                    "question_id": qid,
                    "question_type": item.get("question_type"),
                    "question": item.get("question"),
                    "framework": "langmem",
                    "error": repr(e),
                }

            save_item(output, result)

    finally:
        build_jsonl(output, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="samples/sample.json")
    parser.add_argument("--output", default="results/langmem/results.jsonl")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")

    asyncio.run(main(parser.parse_args()))