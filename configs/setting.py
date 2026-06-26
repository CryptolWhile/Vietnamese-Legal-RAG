from __future__ import annotations

import os
import yaml
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv

CONFIG_PATH = Path(__file__).parent / "config.yaml"

@dataclass
class DatasetConfig:
    name: str
    sample_size: int | None
    config_metadata: str
    config_content: str
    config_relationships: str

@dataclass
class PathsConfig:
    data_raw: str
    data_processed: str
    data_eval: str
    bm25_index: str
    graph_index: str
    results: str

@dataclass
class ChunkingConfig:
    chunk_size: int
    chunk_overlap: int
    clean_workers: int
    separators: list[str]

@dataclass
class EmbeddingsConfig:
    model: str
    base_url: str
    api_key: str
    batch_size: int
    embed_workers: int
    max_length: int


@dataclass
class ChromaConfig:
    collection_name: str
    distance_metric: str
    host: str
    port: int
    upsert_bs: int

@dataclass
class RetrievalConfig:
    k: int
    bm25_k: int
    dense_k: int
    rrf_k: int
    reranker_model: str
    graph_max_hops: int
    graph_edge_types: list[str]



@dataclass
class GenerationConfig:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    openai_api_key: str | None
    openai_base_url: str | None
    openrouter_api_key: str | None
    vllm_base_url: str | None
    vllm_api_key: str
    google_api_key: str | None

@dataclass
class EvaluationConfig:
    gold_set_path: str
    recall_k: int
    ndcg_k: int
    query_types: list[str]

@dataclass
class Config:
    dataset: DatasetConfig
    paths: PathsConfig
    chunking: ChunkingConfig
    embeddings: EmbeddingsConfig
    chroma: ChromaConfig
    retrieval: RetrievalConfig
    evaluation: EvaluationConfig
    generation: GenerationConfig
    hf_token: str | None = None

    @classmethod
    def load(cls) -> Config:
        load_dotenv()
        with open(CONFIG_PATH, "r") as f:
            data = yaml.safe_load(f)
            
        dataset_data = data.get("dataset", {})
        configs_data = dataset_data.get("configs", {})
        
        dataset_cfg = DatasetConfig(
            name=dataset_data.get("name", ""),
            sample_size=dataset_data.get("sample_size"),
            config_metadata=configs_data.get("metadata", ""),
            config_content=configs_data.get("content", ""),
            config_relationships=configs_data.get("relationships", "")
        )
        
        paths_data = data.get("paths", {})
        paths_cfg = PathsConfig(
            data_raw=paths_data.get("data_raw", ""),
            data_processed=paths_data.get("data_processed", ""),
            data_eval=paths_data.get("data_eval", ""),
            bm25_index=paths_data.get("bm25_index", ""),
            graph_index=paths_data.get("graph_index", ""),
            results=paths_data.get("results", "")
        )
        
        chunking_data = data.get("chunking", {})
        chunking_cfg = ChunkingConfig(
            chunk_size=chunking_data.get("chunk_size", 1000),
            chunk_overlap=chunking_data.get("chunk_overlap", 200),
            clean_workers=chunking_data.get("clean_workers", 1),
            separators=chunking_data.get("separators", ["\n\n", "\n", " "])
        )
        
        embeddings_data = data.get("embeddings", {})
        embeddings_cfg = EmbeddingsConfig(
            model=embeddings_data.get("model", ""),
            base_url=os.environ.get("EMBEDDING_BASE_URL") or embeddings_data.get("base_url", ""),
            api_key=embeddings_data.get("api_key", ""),
            batch_size=embeddings_data.get("batch_size", 512),
            embed_workers=embeddings_data.get("embed_workers", 4),
            max_length=embeddings_data.get("max_length", 2048)
        )
        
        chroma_data = data.get("chroma", {})
        chroma_cfg = ChromaConfig(
            collection_name=chroma_data.get("collection_name", "vn_legal_docs"),
            distance_metric=chroma_data.get("distance_metric", "cosine"),
            host=os.environ.get("CHROMA_HOST") or chroma_data.get("host", "localhost"),
            port=int(os.environ.get("CHROMA_PORT") or chroma_data.get("port", 8000)),
            upsert_bs=chroma_data.get("upsert_bs", 512)
        )
        
        retrieval_data = data.get("retrieval", {})
        retrieval_cfg = RetrievalConfig(
            k=retrieval_data.get("k", 5),
            bm25_k=retrieval_data.get("bm25_k", 10),
            dense_k=retrieval_data.get("dense_k", 10),
            rrf_k=retrieval_data.get("rrf_k", 60),
            reranker_model=retrieval_data.get("reranker_model", "BAAI/bge-reranker-v2-m3"),
            graph_max_hops=retrieval_data.get("graph_max_hops", 2),
            graph_edge_types=retrieval_data.get("graph_edge_types", [])
        )

        eval_data = data.get("evaluation", {})
        eval_cfg = EvaluationConfig(
            gold_set_path=eval_data.get("gold_set_path", "./data/eval/gold_set.json"),
            recall_k=eval_data.get("recall_k", 5),
            ndcg_k=eval_data.get("ndcg_k", 5),
            query_types=eval_data.get("query_types", ["factual", "multi_hop", "temporal", "reasoning"]),
        )

        gen_data = data.get("generation", {})
        gen_cfg = GenerationConfig(
            provider=gen_data.get("provider", "openai"),
            model=gen_data.get("model", "gpt-4"),
            temperature=gen_data.get("temperature", 0.0),
            max_tokens=gen_data.get("max_tokens", 2048),
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
            openai_base_url=os.environ.get("OPENAI_BASE_URL"),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY"),
            vllm_base_url=os.environ.get("VLLM_BASE_URL"),
            vllm_api_key=os.environ.get("VLLM_API_KEY", "empty"),
            google_api_key=os.environ.get("GOOGLE_API_KEY")
        )
        
        return cls(
            dataset=dataset_cfg,
            paths=paths_cfg,
            chunking=chunking_cfg,
            embeddings=embeddings_cfg,
            chroma=chroma_cfg,
            retrieval=retrieval_cfg,
            evaluation=eval_cfg,
            generation=gen_cfg,
            hf_token=os.environ.get("HF_TOKEN")
        )

# Instantiate a global config object to be imported by other modules
config = Config.load()