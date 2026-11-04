import argparse
import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.search.search_config import (
    SearchConfig,
    EdgeSearchConfig,
    EdgeSearchMethod,
    EdgeReranker,
    NodeSearchConfig,
    NodeSearchMethod,
    NodeReranker,
    EpisodeSearchConfig,
    EpisodeSearchMethod,
    EpisodeReranker,
)
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import (
    edge_fulltext_search,
    edge_similarity_search,
    edge_bfs_search,
    node_fulltext_search,
    node_similarity_search,
    node_bfs_search,
    episode_fulltext_search,
)
from graphiti_core.utils.maintenance.graph_data_operations import clear_data


LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.8-27b")
LLM_API_BASE = os.getenv("LLM_API_BASE", "http://127.0.0.1:8000/v1")

EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
EMBED_API_BASE = os.getenv("EMBED_API_BASE", "http://127.0.0.1:8001/v1")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))

API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
MAX_COROUTINES = int(os.getenv("GRAPHITI_MAX_COROUTINES", "2"))

# --user-facts-only 时传给 add_episode 的 custom_extraction_instructions（旧版 graphiti-core 可能没有该参数）
USER_FACTS_ONLY = (
    "Only extract facts about the user: their experiences, possessions, people they know, "
    "events, dates, quantities and preferences. Do not extract the assistant's advice, "
    "suggestions or general knowledge."
)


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


def session_to_text(session):
    return "\n".join(
        f'{turn["role"]}: {turn["content"]}'
        for turn in session
    )


def create_graphiti():
    llm_config = LLMConfig(
        api_key=API_KEY,
        model=LLM_MODEL,
        small_model=LLM_MODEL,
        base_url=LLM_API_BASE,
    )

    llm_client = OpenAIGenericClient(
        config=llm_config,
        structured_output_mode="json_schema",
    )

    embedder = OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key=API_KEY,
            embedding_model=EMBED_MODEL,
            embedding_dim=EMBED_DIM,
            base_url=EMBED_API_BASE,
        )
    )

    cross_encoder = OpenAIRerankerClient(
        client=llm_client,
        config=llm_config,
    )

    return Graphiti(
        os.environ["NEO4J_URI"],
        os.environ["NEO4J_USER"],
        os.environ["NEO4J_PASSWORD"],
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=cross_encoder,
        max_coroutines=MAX_COROUTINES,
    )


def create_search_config(top_k, bfs_depth, use_bfs, reranker):
    edge_methods = [EdgeSearchMethod.bm25, EdgeSearchMethod.cosine_similarity]
    node_methods = [NodeSearchMethod.bm25, NodeSearchMethod.cosine_similarity]

    if use_bfs:
        edge_methods.append(EdgeSearchMethod.bfs)
        node_methods.append(NodeSearchMethod.bfs)

    return SearchConfig(
        edge_config=EdgeSearchConfig(
            search_methods=edge_methods,
            reranker=EdgeReranker(reranker),
            bfs_max_depth=bfs_depth,
        ),
        node_config=NodeSearchConfig(
            search_methods=node_methods,
            reranker=NodeReranker(reranker),
            bfs_max_depth=bfs_depth,
        ),
        episode_config=EpisodeSearchConfig(
            search_methods=[EpisodeSearchMethod.bm25],
            reranker=EpisodeReranker(reranker),
        ),
        limit=top_k,
    )


def serialize_edge(edge, episode_to_session, rank=None, score=None):
    episode_uuids = getattr(edge, "episodes", []) or []

    result = {
        "uuid": edge.uuid,
        "fact": edge.fact,
        "source_node_uuid": edge.source_node_uuid,
        "target_node_uuid": edge.target_node_uuid,
        "valid_at": edge.valid_at.isoformat() if edge.valid_at else None,
        "invalid_at": edge.invalid_at.isoformat() if edge.invalid_at else None,
        "episode_uuids": episode_uuids,
        "source_session_ids": [
            episode_to_session[eid]
            for eid in episode_uuids
            if eid in episode_to_session
        ],
        "raw": edge.model_dump(mode="json", exclude={"fact_embedding"}),
    }

    if rank is not None:
        result["rank"] = rank

    if score is not None:
        result["reranker_score"] = score

    return result


def serialize_node(node, rank=None, score=None):
    result = {
        "uuid": node.uuid,
        "name": node.name,
        "raw": node.model_dump(mode="json", exclude={"name_embedding"}),
    }

    if rank is not None:
        result["rank"] = rank

    if score is not None:
        result["reranker_score"] = score

    return result


def serialize_episode(episode, episode_to_session, rank=None, score=None):
    result = {
        "uuid": episode.uuid,
        "session_id": episode_to_session.get(episode.uuid),
        "name": episode.name,
        "content": episode.content,
        "valid_at": episode.valid_at.isoformat() if episode.valid_at else None,
        "raw": episode.model_dump(mode="json"),
    }

    if rank is not None:
        result["rank"] = rank

    if score is not None:
        result["reranker_score"] = score

    return result


async def collect_candidates(graphiti, query, top_k, bfs_depth, episode_to_session, use_bfs):
    search_filter = SearchFilters()
    candidate_limit = top_k * 2

    query_vector = await graphiti.embedder.create(
        input_data=[query.replace("\n", " ")]
    )

    edge_bm25, edge_cosine, node_bm25, node_cosine, episode_bm25 = await asyncio.gather(
        edge_fulltext_search(
            graphiti.driver,
            query,
            search_filter,
            None,
            candidate_limit,
        ),
        edge_similarity_search(
            graphiti.driver,
            query_vector,
            None,
            None,
            search_filter,
            None,
            candidate_limit,
            0,
        ),
        node_fulltext_search(
            graphiti.driver,
            query,
            search_filter,
            None,
            candidate_limit,
        ),
        node_similarity_search(
            graphiti.driver,
            query_vector,
            search_filter,
            None,
            candidate_limit,
            0,
        ),
        episode_fulltext_search(
            graphiti.driver,
            query,
            search_filter,
            None,
            candidate_limit,
        ),
    )

    edge_origins = list(dict.fromkeys(
        edge.source_node_uuid
        for edge in [*edge_bm25, *edge_cosine]
    ))

    node_origins = list(dict.fromkeys(
        node.uuid
        for node in [*node_bm25, *node_cosine]
    ))

    edge_bfs, node_bfs = [], []

    if use_bfs:
        edge_bfs, node_bfs = await asyncio.gather(
            edge_bfs_search(
                graphiti.driver,
                edge_origins,
                bfs_depth,
                search_filter,
                None,
                candidate_limit,
            ),
            node_bfs_search(
                graphiti.driver,
                node_origins,
                search_filter,
                bfs_depth,
                None,
                candidate_limit,
            ),
        )

    trace = {
        "edges": {
            "bm25": [
                serialize_edge(edge, episode_to_session, rank=i)
                for i, edge in enumerate(edge_bm25, 1)
            ],
            "cosine": [
                serialize_edge(edge, episode_to_session, rank=i)
                for i, edge in enumerate(edge_cosine, 1)
            ],
            "bfs_origins": edge_origins,
            "bfs": [
                serialize_edge(edge, episode_to_session, rank=i)
                for i, edge in enumerate(edge_bfs, 1)
            ],
        },
        "nodes": {
            "bm25": [
                serialize_node(node, rank=i)
                for i, node in enumerate(node_bm25, 1)
            ],
            "cosine": [
                serialize_node(node, rank=i)
                for i, node in enumerate(node_cosine, 1)
            ],
            "bfs_origins": node_origins,
            "bfs": [
                serialize_node(node, rank=i)
                for i, node in enumerate(node_bfs, 1)
            ],
        },
        "episodes": {
            "bm25": [
                serialize_episode(ep, episode_to_session, rank=i)
                for i, ep in enumerate(episode_bm25, 1)
            ]
        },
    }

    return trace, edge_bfs, node_bfs


async def reconstruct_paths(
    graphiti,
    origins,
    bfs_edges,
    bfs_nodes,
    final_edges,
    final_nodes,
    bfs_depth,
    path_limit,
):
    origins = list(dict.fromkeys(origins))

    targets = set()

    for edge in [*bfs_edges, *final_edges]:
        targets.add(edge.source_node_uuid)
        targets.add(edge.target_node_uuid)

    for node in [*bfs_nodes, *final_nodes]:
        targets.add(node.uuid)

    if not origins or not targets:
        return []

    # 这是按 Graphiti BFS 结果重建的图路径，不是内部隐藏 traversal log。
    query = f"""
    UNWIND $origins AS origin_uuid

    MATCH p =
        (origin {{uuid: origin_uuid}})
        -[:RELATES_TO|MENTIONS*1..{int(bfs_depth)}]->
        (target:Entity)

    WHERE target.uuid IN $targets

    RETURN
        origin_uuid,
        target.uuid AS target_uuid,
        length(p) AS depth,

        [n IN nodes(p) | {{
            uuid: n.uuid,
            name: n.name,
            labels: labels(n)
        }}] AS nodes,

        [r IN relationships(p) | {{
            type: type(r),
            uuid: r.uuid,
            fact: r.fact,
            valid_at: toString(r.valid_at),
            invalid_at: toString(r.invalid_at)
        }}] AS relationships

    ORDER BY depth
    LIMIT $path_limit
    """

    records, _, _ = await graphiti.driver.execute_query(
        query,
        origins=origins,
        targets=list(targets),
        path_limit=path_limit,
        routing_="r",
    )

    return [
        {
            "origin_uuid": row["origin_uuid"],
            "target_uuid": row["target_uuid"],
            "depth": row["depth"],
            "nodes": row["nodes"],
            "relationships": row["relationships"],
        }
        for row in records
    ]


def sorted_sessions(item):
    return sorted(
        zip(
            item["haystack_session_ids"],
            item["haystack_dates"],
            item["haystack_sessions"],
        ),
        key=lambda x: parse_date(x[1]),
    )


async def ingest_turns(graphiti, item, assistant_chars, ctx_turns, user_facts_only):
    episode_to_session = {}
    extra = {"custom_extraction_instructions": USER_FACTS_ONLY} if user_facts_only else {}

    for session_id, session_date, session in sorted_sessions(item):
        base_time = parse_date(session_date)
        previous = []
        turn = 0

        for i, message in enumerate(session):
            if message["role"] != "user":
                continue

            body = f'user: {message["content"]}'
            reply = session[i + 1] if i + 1 < len(session) else None

            if reply is not None and reply["role"] == "assistant" and assistant_chars > 0:
                body += f'\nassistant: {reply["content"][:assistant_chars]}'

            result = await graphiti.add_episode(
                name=f"{session_id}#{turn}",
                episode_body=body,
                source=EpisodeType.message,
                source_description="LongMemEval conversation turn",
                reference_time=base_time + timedelta(seconds=turn),
                previous_episode_uuids=previous[-ctx_turns:] if ctx_turns > 0 else [],
                **extra,
            )

            episode_to_session[result.episode.uuid] = session_id
            previous.append(result.episode.uuid)
            turn += 1

    return episode_to_session


async def ingest_item(graphiti, item):
    episode_to_session = {}

    for session_id, session_date, session in sorted_sessions(item):
        result = await graphiti.add_episode(
            name=session_id,
            episode_body=session_to_text(session),
            source=EpisodeType.message,
            source_description="LongMemEval conversation session",
            reference_time=parse_date(session_date),
        )

        episode_to_session[result.episode.uuid] = session_id

    return episode_to_session


async def run_item(graphiti, item, args):
    top_k, bfs_depth, path_limit = args.top_k, args.bfs_depth, args.path_limit
    use_bfs = not args.no_bfs

    await clear_data(graphiti.driver)

    if args.ingest == "turn":
        episode_to_session = await ingest_turns(
            graphiti,
            item,
            args.assistant_chars,
            args.ctx_turns,
            args.user_facts_only,
        )
    else:
        episode_to_session = await ingest_item(graphiti, item)

    trace, bfs_edges, bfs_nodes = await collect_candidates(
        graphiti,
        item["question"],
        top_k,
        bfs_depth,
        episode_to_session,
        use_bfs,
    )

    results = await graphiti.search_(
        query=item["question"],
        config=create_search_config(top_k, bfs_depth, use_bfs, args.reranker),
    )

    final_edges = [
        serialize_edge(
            edge,
            episode_to_session,
            rank=i,
            score=results.edge_reranker_scores[i - 1]
            if i - 1 < len(results.edge_reranker_scores)
            else None,
        )
        for i, edge in enumerate(results.edges, 1)
    ]

    final_nodes = [
        serialize_node(
            node,
            rank=i,
            score=results.node_reranker_scores[i - 1]
            if i - 1 < len(results.node_reranker_scores)
            else None,
        )
        for i, node in enumerate(results.nodes, 1)
    ]

    final_episodes = [
        serialize_episode(
            episode,
            episode_to_session,
            rank=i,
            score=results.episode_reranker_scores[i - 1]
            if i - 1 < len(results.episode_reranker_scores)
            else None,
        )
        for i, episode in enumerate(results.episodes, 1)
    ]

    origins = [
        *trace["edges"]["bfs_origins"],
        *trace["nodes"]["bfs_origins"],
    ]

    paths = await reconstruct_paths(
        graphiti,
        origins,
        bfs_edges,
        bfs_nodes,
        results.edges,
        results.nodes,
        bfs_depth,
        path_limit,
    )

    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "question": item["question"],
        "answer": item["answer"],
        "question_date": item["question_date"],
        "answer_session_ids": item["answer_session_ids"],
        "framework": "graphiti",
        "llm_model": LLM_MODEL,
        "embedding_model": EMBED_MODEL,
        "top_k": top_k,
        "bfs_depth": bfs_depth,
        "run_config": {
            "ingest": args.ingest,
            "assistant_chars": args.assistant_chars if args.ingest == "turn" else None,
            "ctx_turns": args.ctx_turns if args.ingest == "turn" else None,
            "user_facts_only": args.user_facts_only if args.ingest == "turn" else None,
            "bfs": use_bfs,
            "reranker": args.reranker,
            "n_episodes": len(episode_to_session),
        },
        "retrieval": {
            "final_topk_edges": final_edges,
            "final_topk_nodes": final_nodes,
            "final_topk_episodes": final_episodes,
            "candidate_trace": trace,
            "reconstructed_bfs_paths": paths,
        },
        "retrieved": final_edges,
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
    graphiti = create_graphiti()

    try:
        await graphiti.build_indices_and_constraints()

        for i, item in enumerate(samples, 1):
            qid = item["question_id"]

            if args.resume and item_completed(output, qid):
                print(f"[{i}/{len(samples)}] skip {qid}")
                continue

            print(f"[{i}/{len(samples)}] {qid}")

            try:
                result = await run_item(graphiti, item, args)
            except Exception as e:
                result = {
                    "question_id": qid,
                    "question_type": item.get("question_type"),
                    "question": item.get("question"),
                    "framework": "graphiti",
                    "error": repr(e),
                }

            save_item(output, result)

    finally:
        await graphiti.close()
        build_jsonl(output, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="samples/sample.json")
    parser.add_argument("--output", default="results/graphiti/results.jsonl")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--bfs-depth", type=int, default=2)
    parser.add_argument("--path-limit", type=int, default=50)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ingest", choices=["session", "turn"], default="session",
                        help="session: 整段会话一次写入（原做法）；turn: 每轮用户发言单独写入")
    parser.add_argument("--assistant-chars", type=int, default=300,
                        help="turn 模式下附带的助手回复截断长度，0 表示不附带")
    parser.add_argument("--ctx-turns", type=int, default=4,
                        help="turn 模式下作为上文的同会话前几轮，0 表示不带上文")
    parser.add_argument("--user-facts-only", action="store_true",
                        help="turn 模式下传 custom_extraction_instructions，只抽取用户事实")
    parser.add_argument("--no-bfs", action="store_true",
                        help="检索时去掉 BFS")
    parser.add_argument("--reranker", choices=["reciprocal_rank_fusion", "cross_encoder"],
                        default="reciprocal_rank_fusion")

    asyncio.run(main(parser.parse_args()))