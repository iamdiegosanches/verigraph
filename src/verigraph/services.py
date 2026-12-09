from functools import lru_cache

from neo4j import GraphDatabase

from .chunking import SemanticChunker
from .config import Settings, get_settings
from .embeddings import HashingEmbedder, OpenAIEmbedder
from .graph import Neo4jGraphRepository, SQLiteGraphRepository
from .ingestion import IngestionService
from .llm import LocalResponseGenerator, OpenAIChatClient, OpenAIResponseGenerator
from .retrieval import CohereReranker, HybridRetriever, LocalReranker
from .store import Store
from .telemetry import Telemetry


class Services:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        self.telemetry = Telemetry(self.store)
        if settings.embedding_provider == "openai":
            self.embedder = OpenAIEmbedder(
                settings.llm_api_key,
                settings.llm_base_url,
                settings.embedding_model,
                settings.llm_timeout_seconds,
            )
        else:
            self.embedder = HashingEmbedder(settings.embedding_dimensions)

        self.driver = None
        if settings.graph_backend == "neo4j":
            self.driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_username, settings.neo4j_password.get_secret_value()),
            )
            self.graph = Neo4jGraphRepository(self.driver)
        else:
            self.graph = SQLiteGraphRepository(self.store)

        client = None
        if settings.llm_provider == "openai":
            client = OpenAIChatClient(
                settings.llm_api_key,
                settings.llm_base_url,
                settings.llm_model,
                settings.llm_timeout_seconds,
            )
            self.generator = OpenAIResponseGenerator(client)
        else:
            self.generator = LocalResponseGenerator()

        if settings.reranker_provider == "cohere":
            reranker = CohereReranker(
                settings.cohere_api_key, settings.cohere_rerank_model, settings.retrieval_top_k
            )
        else:
            reranker = LocalReranker()
        self.retriever = HybridRetriever(
            self.store,
            self.embedder,
            reranker,
            candidates=settings.retrieval_candidates,
            top_k=settings.retrieval_top_k,
            dense_weight=settings.dense_weight,
        )
        self.chunker = SemanticChunker(
            self.embedder,
            settings.chunk_min_chars,
            settings.chunk_max_chars,
            settings.chunk_similarity_percentile,
        )
        from .graph import GraphExtractor

        self.graph_extractor = GraphExtractor(self.graph, client)
        self.ingestion = IngestionService(self.store, self.chunker, self.graph_extractor)

        from .pipeline import VeriGraphPipeline
        from .verification import FidelityVerifier

        self.verifier = FidelityVerifier(settings.verification_threshold)
        self.pipeline = VeriGraphPipeline(
            self.retriever,
            self.graph,
            self.generator,
            self.verifier,
            self.telemetry,
            settings.max_revision_loops,
        )

    def close(self) -> None:
        if self.driver:
            self.driver.close()


@lru_cache
def get_services() -> Services:
    return Services(get_settings())
