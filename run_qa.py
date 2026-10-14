import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from openai import AsyncOpenAI


LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3.8-27B")
LLM_API_BASE = os.getenv("LLM_API_BASE", "http://127.0.0.1:8000/v1")

# 评测用的 judge 可以和生成模型分开部署，默认与生成模型相同
JUDGE_MODEL = os.getenv("JUDGE_MODEL", LLM_MODEL)
JUDGE_API_BASE = os.getenv("JUDGE_API_BASE", LLM_API_BASE)

API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
DISABLE_THINKING = os.getenv("DISABLE_THINKING", "1") == "1"


# 生成与判分 prompt 改编自 LongMemEval (src/evaluation/evaluate_qa.py)
ANSWER_PROMPT = """I will give you several memories retrieved from past conversations between you and a user. Please answer the question based on the relevant memories. If the memories do not contain the information needed, say that you don't know.

Memories:

{context}

Current Date: {question_date}
Question: {question}
Answer:"""

JUDGE_DEFAULT = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

JUDGE_TEMPORAL = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

JUDGE_KNOWLEDGE_UPDATE = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

JUDGE_ABSTENTION = """I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.

Question: {question}

Explanation: {answer}

Model Response: {response}

Does the model correctly identify the question as unanswerable? Answer yes or no only."""


def judge_prompt(item, response):
    if item["question_id"].endswith("_abs"):
        template = JUDGE_ABSTENTION
    elif item["question_type"] == "temporal-reasoning":
        template = JUDGE_TEMPORAL
    elif item["question_type"] == "knowledge-update":
        template = JUDGE_KNOWLEDGE_UPDATE
    else:
        template = JUDGE_DEFAULT

    return template.format(
        question=item["question"],
        answer=item["answer"],
        response=response,
    )


def langmem_context(result, top_k):
    # LangMem 的 created_at/updated_at 是入库时的墙钟时间，没有意义；
    # 对话日期已经由 LLM 写在 memory 内容里 (as of ...)
    lines = []

    for memory in result["retrieved"][:top_k]:
        value = memory["value"]
        content = value.get("content", value)

        if isinstance(content, dict):
            content = content.get("content", json.dumps(content, ensure_ascii=False))

        lines.append(f"- {content}")

    return "\n".join(lines)


def graphiti_edges_context(result, top_k):
    lines = []

    for edge in result["retrieval"]["final_topk_edges"][:top_k]:
        valid = edge["valid_at"] or "unknown"
        invalid = edge["invalid_at"] or "present"
        lines.append(f"- {edge['fact']} (valid: {valid} ~ {invalid})")

    return "\n".join(lines)


def graphiti_nodes_context(result, top_k):
    edges = graphiti_edges_context(result, top_k)

    nodes = "\n".join(
        f"- {node['name']}: {node['raw'].get('summary', '')}"
        for node in result["retrieval"]["final_topk_nodes"][:top_k]
    )

    return f"Facts:\n{edges}\n\nEntities:\n{nodes}"


# (framework, mode) -> context builder
CONTEXT_BUILDERS = {
    ("langmem", "memories"): langmem_context,
    ("graphiti", "edges"): graphiti_edges_context,
    ("graphiti", "edges_nodes"): graphiti_nodes_context,
}


def truncate(text, max_chars):
    if max_chars is None or len(text) <= max_chars:
        return text

    return text[:max_chars]


def strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


async def chat(client, model, prompt, max_tokens):
    extra_body = None

    if DISABLE_THINKING:
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )

    return strip_thinking(response.choices[0].message.content)


async def run_item(gen_client, judge_client, result, args):
    builder = CONTEXT_BUILDERS[(args.framework, args.mode)]
    context = truncate(builder(result, args.top_k), args.max_context_chars)

    hypothesis = await chat(
        gen_client,
        LLM_MODEL,
        ANSWER_PROMPT.format(
            context=context,
            question_date=result["question_date"],
            question=result["question"],
        ),
        args.max_answer_tokens,
    )

    record = {
        "question_id": result["question_id"],
        "question_type": result["question_type"],
        "is_abs": result["question_id"].endswith("_abs"),
        "framework": args.framework,
        "mode": args.mode,
        "top_k": args.top_k,
        "max_context_chars": args.max_context_chars,
        "llm_model": LLM_MODEL,
        "question": result["question"],
        "answer": result["answer"],
        "context_chars": len(context),
        "context": context,
        "hypothesis": hypothesis,
        # 粗略提示，仅用于人工复核时排序，不作为正确率
        "answer_in_hypothesis": str(result["answer"]).lower() in hypothesis.lower(),
        "correct": None,
    }

    if judge_client is not None:
        verdict = await chat(
            judge_client,
            JUDGE_MODEL,
            judge_prompt(result, hypothesis),
            10,
        )

        record["judge_model"] = JUDGE_MODEL
        record["judge_raw"] = verdict
        record["correct"] = verdict.lower().startswith("yes")

    return record


def load_results(path):
    with open(path, encoding="utf-8") as f:
        return [
            r for r in (json.loads(line) for line in f if line.strip())
            if "error" not in r
        ]


def load_done(output):
    if not output.exists():
        return set()

    with output.open(encoding="utf-8") as f:
        return {
            r["question_id"]
            for r in (json.loads(line) for line in f if line.strip())
            if "error" not in r
        }


async def main(args):
    results = load_results(args.input or f"results/{args.framework}/results.jsonl")

    if args.limit is not None:
        results = results[:args.limit]

    output = Path(args.output or f"results/qa/{args.framework}_{args.mode}_k{args.top_k}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)

    done = load_done(output) if args.resume else set()

    if not args.resume and output.exists():
        output.unlink()

    gen_client = AsyncOpenAI(base_url=LLM_API_BASE, api_key=API_KEY)
    judge_client = AsyncOpenAI(base_url=JUDGE_API_BASE, api_key=API_KEY) if args.judge else None

    semaphore = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()

    async def worker(i, result):
        qid = result["question_id"]

        if qid in done:
            print(f"[{i}/{len(results)}] skip {qid}")
            return

        async with semaphore:
            try:
                record = await run_item(gen_client, judge_client, result, args)
            except Exception as e:
                record = {
                    "question_id": qid,
                    "framework": args.framework,
                    "mode": args.mode,
                    "error": repr(e),
                }

        async with lock:
            with output.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[{i}/{len(results)}] {qid} hint={record.get('answer_in_hypothesis')} correct={record.get('correct')}")

    await asyncio.gather(*(worker(i, r) for i, r in enumerate(results, 1)))

    with output.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    ok = [r for r in records if "error" not in r]
    print(f"\n{output}: {len(ok)} answered, {len(records) - len(ok)} errors")

    scored = [r for r in ok if r.get("correct") is not None]

    if scored:
        acc = sum(r["correct"] for r in scored) / len(scored)
        print(f"judge accuracy {acc:.3f} ({len(scored)} judged)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--framework", choices=["langmem", "graphiti"], required=True)
    parser.add_argument("--mode", default=None, help="langmem: memories; graphiti: edges | edges_nodes")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-context-chars", type=int, help="按字符截断上下文，用于等预算对比")
    parser.add_argument("--max-answer-tokens", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--judge", action="store_true", help="启用 LLM judge；默认只生成答案，留给人工标注")

    args = parser.parse_args()

    if args.mode is None:
        args.mode = "memories" if args.framework == "langmem" else "edges"

    if (args.framework, args.mode) not in CONTEXT_BUILDERS:
        parser.error(f"unsupported mode {args.mode!r} for {args.framework}")

    asyncio.run(main(args))
