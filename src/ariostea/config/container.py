from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ariostea.adapters.chat.openai_compat import OpenAICompatChat
from ariostea.adapters.chunk.heading_aware import HeadingAwareChunker
from ariostea.adapters.contextualize.llm import LLMContextualizer
from ariostea.adapters.contextualize.llm_chunk import LLMChunkContextualizer
from ariostea.adapters.contextualize.noop import NoopContextualizer
from ariostea.adapters.embedding.fastembed_local import FastEmbedEmbeddings
from ariostea.adapters.fuse.rrf import RRFFuser
from ariostea.adapters.lock.file import FileRunLock
from ariostea.adapters.parse.obsidian import ObsidianMarkdownParser
from ariostea.adapters.rerank.fastembed_rerank import FastEmbedReranker
from ariostea.adapters.rerank.noop import NoopReranker
from ariostea.adapters.store.sqlite_store import SqliteStore
from ariostea.adapters.vault.filesystem import FilesystemVault
from ariostea.config.schema import ChunkingCfg, Config, ContextualCfg, EmbeddingCfg, RerankCfg
from ariostea.indexing.index_runs import IndexRuns
from ariostea.indexing.index_vault import IndexVault
from ariostea.indexing.watch_vault import WatchVault
from ariostea.ports.chat import ChatProvider
from ariostea.ports.embedding import EmbeddingProvider
from ariostea.ports.pipeline import Chunker, Contextualizer
from ariostea.ports.rerank import Reranker
from ariostea.ports.store import IndexAdmin
from ariostea.search.get_note import GetNote
from ariostea.search.search_knowledge import SearchKnowledge
from ariostea.search.search_sources import SearchSources

logger = logging.getLogger(__name__)


@dataclass
class Container:
    """Assembled application: config, the use cases consumers call, and the
    admin port for status. Concrete adapters (embeddings, store) are wiring
    internals of build_container and are deliberately not exposed here."""

    config: Config
    runs: IndexRuns
    watcher: WatchVault
    searcher: SearchKnowledge
    admin: IndexAdmin
    sources: SearchSources
    notes: GetNote


class LazyContainer:
    """Stands in for a Container and builds it on first use.

    Building a Container loads the embedding and reranking models (about
    2 GB). An MCP server is started by every agent session, and most sessions
    never call it, so `serve` hands out this stand-in and the models load at
    the first tool call instead of at startup."""

    def __init__(self, build: Callable[[], Container]) -> None:
        self._build = build
        self._built: Container | None = None
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> object:
        with self._lock:
            if self._built is None:
                self._built = self._build()
        return getattr(self._built, name)


def _expand(p: str) -> str:
    return os.path.expanduser(p)


def _build_reranker(cfg: RerankCfg) -> Reranker:
    """Build the configured reranker, degrading to NoopReranker (fused order)
    with a warning if the model cannot be loaded — a degraded ranking, never a
    failed search."""
    if not cfg.enabled:
        return NoopReranker()
    try:
        return FastEmbedReranker(model_name=cfg.model, use_context=cfg.use_context)
    except Exception as exc:  # model missing/offline/unsupported
        logger.warning("reranker unavailable (%s); falling back to fused order", exc)
        return NoopReranker()


def _build_contextualizer(
    cfg: ContextualCfg, wrap_chat: Callable[[ChatProvider], ChatProvider] | None = None
) -> Contextualizer:
    """Build the configured contextualizer. When disabled, returns a
    NoopContextualizer (plain chunks) silently. When enabled, builds the chat
    provider (optionally wrapped, e.g. with a caching layer for the eval), then
    picks the note-level or per-chunk adapter by `cfg.granularity`; the
    try/except is defensive — today's constructors do no I/O and won't raise,
    but a future eager-connecting client would degrade to NoopContextualizer
    with a warning rather than break startup."""
    if not cfg.enabled:
        return NoopContextualizer()
    try:
        chat: ChatProvider = OpenAICompatChat(
            base_url=cfg.base_url,
            model=cfg.model,
            api_key=cfg.api_key,
            timeout=cfg.timeout,
            max_tokens=cfg.max_tokens,
        )
        if wrap_chat is not None:
            chat = wrap_chat(chat)
        if cfg.granularity == "chunk":
            return LLMChunkContextualizer(chat, model_name=cfg.model)
        return LLMContextualizer(chat, model_name=cfg.model)
    except Exception as exc:  # misconfiguration
        logger.warning("contextualizer unavailable (%s); indexing plain chunks", exc)
        return NoopContextualizer()


# Start and end markers the embedding model adds to every input. Sizing in
# model tokens reserves them, so max_tokens = 128 fits a 128-token window.
_SPECIAL_TOKENS = 2


def build_chunker(cfg: ChunkingCfg, embeddings: object) -> Chunker:
    """Build the chunker `cfg` describes.

    Counting in model tokens asks the embeddings adapter's own tokenizer, so
    the cap means what the model will actually read in every language. An
    adapter without one cannot support that unit, and saying so beats quietly
    falling back to words -- the whole reason to ask for model tokens is that
    words overrun the model's input window.
    """
    if cfg.unit == "words":
        return HeadingAwareChunker(max_tokens=cfg.max_tokens, overlap=cfg.overlap)
    count = getattr(embeddings, "count_tokens", None)
    if count is None:
        raise ValueError(
            'chunking.unit = "model_tokens" needs a local embedding model with a tokenizer; '
            'use unit = "words" with this provider'
        )
    return HeadingAwareChunker(
        max_tokens=max(1, cfg.max_tokens - _SPECIAL_TOKENS),
        overlap=cfg.overlap,
        count=count,
        unit="model_tokens",
    )


def _build_embeddings(cfg: EmbeddingCfg) -> EmbeddingProvider:
    """The local fastembed embedder the embedding section describes."""
    return FastEmbedEmbeddings(model_name=cfg.local_model, normalize=cfg.normalize)


def build_container(
    config: Config, *, wrap_chat: Callable[[ChatProvider], ChatProvider] | None = None
) -> Container:
    # Embedding provider — local fastembed for the walking skeleton.
    embeddings = _build_embeddings(config.embedding)

    store_path = _expand(config.store.path)
    Path(store_path).parent.mkdir(parents=True, exist_ok=True)
    # Two connections on one index: the run holding the run lock writes
    # through `writer`, from whichever thread runs it; everything else reads
    # through `reader`, which the write-ahead log never makes wait.
    writer = SqliteStore(path=store_path, dim=embeddings.dimension, any_thread=True)
    reader = SqliteStore(path=store_path, dim=embeddings.dimension)

    parser = ObsidianMarkdownParser()
    chunker = build_chunker(config.chunking, embeddings)

    # The store is injected into each use case as its narrow role
    # (DocumentWriter for indexing, ChunkRetriever for search); only its
    # IndexAdmin face is re-exposed on the Container for status.
    vault = FilesystemVault(config.vault.path, ignore=config.vault.ignore)
    indexer = IndexVault(
        parser=parser,
        chunker=chunker,
        embeddings=embeddings,
        store=writer,
        contextualizer=_build_contextualizer(config.contextual, wrap_chat=wrap_chat),
        vault=vault,
    )
    runs = IndexRuns(
        indexer,
        FileRunLock(store_path + ".lock"),
        writer=writer,
        reader=reader,
        now=lambda: datetime.now(timezone.utc),
    )
    searcher = SearchKnowledge(
        embeddings=embeddings,
        retriever=reader,
        fuser=RRFFuser(),
        reranker=_build_reranker(config.rerank),
        k_dense=config.search.k_dense,
        k_sparse=config.search.k_sparse,
        pool=config.rerank.pool,
    )
    sources = SearchSources(searcher=searcher, reader=reader)

    return Container(
        config=config,
        runs=runs,
        watcher=WatchVault(runs, vault),
        searcher=searcher,
        admin=reader,
        sources=sources,
        notes=GetNote(reader=reader, vault=vault),
    )
