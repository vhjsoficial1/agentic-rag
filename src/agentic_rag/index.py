"""Indexação: transforma os trechos em vetores e grava nos bancos vetoriais.

- **Qdrant** (V1', V2 e V3): cada ponto guarda o vetor denso ("densa", 1.024 dimensões,
  cosseno), os pesos esparsos aprendidos do BGE-M3 ("esparsa") e os metadados do trecho.
  Uma coleção por estratégia de chunking: `<QDRANT_COLLECTION>_A` e `<QDRANT_COLLECTION>_B`.
- **Chroma** (V1): só o vetor denso dos trechos da estratégia B, para o baseline.

O codificador é trocável (interface `Codificador`): no Colab usamos o BGE-M3 de verdade;
nos testes automáticos, um codificador falso, para não precisar baixar o modelo.

Uso:  python -m agentic_rag.index --estrategia todas --chroma
"""

from __future__ import annotations

import argparse
import time
import uuid
from typing import Protocol

from qdrant_client import QdrantClient, models

from .config import settings
from .ingest import Chunk, carregar_acervo, gerar_chunks

VETOR_DENSO = "densa"
VETOR_ESPARSO = "esparsa"


class Codificador(Protocol):
    dimensao: int

    def codificar(self, textos: list[str]) -> tuple[list[list[float]], list[dict[int, float]]]:
        """Devolve (vetores densos, pesos esparsos {id_do_token: peso}) na mesma ordem dos textos."""


class CodificadorBGEM3:
    """BGE-M3 via FlagEmbedding: denso e esparso na mesma passada do modelo."""

    dimensao = 1024

    def __init__(self, modelo: str | None = None, device: str | None = None, lote: int = 16):
        from FlagEmbedding import BGEM3FlagModel  # import tardio: só carrega torch quando for usar

        device = device or settings.device
        self.lote = lote
        self.modelo = BGEM3FlagModel(modelo or settings.embedding_model, use_fp16=device == "cuda", devices=device)

    def codificar(self, textos):
        saida = self.modelo.encode(textos, batch_size=self.lote, max_length=1024,
                                   return_dense=True, return_sparse=True, return_colbert_vecs=False)
        densos = [v.tolist() for v in saida["dense_vecs"]]
        esparsos = [{int(k): float(v) for k, v in pesos.items()} for pesos in saida["lexical_weights"]]
        return densos, esparsos


def cliente_qdrant(modo: str | None = None) -> QdrantClient:
    """Modo 'local' grava em disco (Colab, sem Docker); modo 'server' conecta no Qdrant do docker-compose."""
    modo = modo or settings.qdrant_mode
    if modo == "local":
        return QdrantClient(path=settings.qdrant_local_path)
    return QdrantClient(url=settings.qdrant_url)


def nome_colecao(estrategia: str) -> str:
    return f"{settings.qdrant_collection}_{estrategia}"


def id_ponto(chunk_id: str) -> str:
    """O Qdrant exige UUID ou inteiro; derivamos um UUID fixo do chunk_id para reindexar sem duplicar."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _eh_local(client: QdrantClient) -> bool:
    from qdrant_client.local.qdrant_local import QdrantLocal

    return isinstance(getattr(client, "_client", None), QdrantLocal)


def criar_colecao(client: QdrantClient, nome: str, dimensao: int) -> None:
    if client.collection_exists(nome):
        client.delete_collection(nome)
    client.create_collection(
        nome,
        vectors_config={VETOR_DENSO: models.VectorParams(size=dimensao, distance=models.Distance.COSINE)},
        sparse_vectors_config={VETOR_ESPARSO: models.SparseVectorParams()},
    )
    # Índices de payload para os filtros usados na busca (vigência e documento).
    # No modo local eles não têm efeito (o Qdrant avisa); só criamos no modo servidor.
    if not _eh_local(client):
        for campo in ("status", "doc_id"):
            client.create_payload_index(nome, campo, models.PayloadSchemaType.KEYWORD)


def indexar_qdrant(chunks: list[Chunk], codificador: Codificador, client: QdrantClient,
                   nome: str, lote: int = 32) -> list[list[float]]:
    """Codifica e grava os trechos. Devolve os vetores densos (reaproveitados no Chroma)."""
    criar_colecao(client, nome, codificador.dimensao)
    todos_densos = []
    for i in range(0, len(chunks), lote):
        parte = chunks[i:i + lote]
        densos, esparsos = codificador.codificar([c.texto for c in parte])
        todos_densos += densos
        client.upsert(nome, [
            models.PointStruct(
                id=id_ponto(c.chunk_id),
                vector={VETOR_DENSO: d, VETOR_ESPARSO: models.SparseVector(indices=list(e), values=list(e.values()))},
                payload=c.payload(),
            )
            for c, d, e in zip(parte, densos, esparsos)
        ])
    return todos_densos


def indexar_chroma(chunks: list[Chunk], densos: list[list[float]], caminho: str | None = None,
                   nome: str = "normas_v1"):
    """Baseline V1: Chroma só com vetor denso. O Chroma não aceita None nos metadados, então são omitidos."""
    import chromadb

    client = chromadb.PersistentClient(path=caminho or settings.chroma_path)
    if nome in [c.name for c in client.list_collections()]:
        client.delete_collection(nome)
    colecao = client.create_collection(nome, metadata={"hnsw:space": "cosine"})
    colecao.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=densos,
        documents=[c.texto for c in chunks],
        metadatas=[{k: v for k, v in c.payload().items() if v is not None and k != "texto"} for c in chunks],
    )
    return colecao


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexa o acervo no Qdrant (e no Chroma, para a V1).")
    parser.add_argument("--estrategia", choices=["A", "B", "todas"], default="todas")
    parser.add_argument("--chroma", action="store_true", help="também indexa a estratégia B no Chroma (V1)")
    args = parser.parse_args()

    documentos = carregar_acervo()
    print(f"{len(documentos)} documentos lidos")
    t0 = time.perf_counter()
    codificador = CodificadorBGEM3()
    print(f"BGE-M3 carregado em {time.perf_counter() - t0:.1f} s (device={settings.device})")
    client = cliente_qdrant()

    for estrategia in (["A", "B"] if args.estrategia == "todas" else [args.estrategia]):
        chunks = gerar_chunks(documentos, estrategia)
        t0 = time.perf_counter()
        densos = indexar_qdrant(chunks, codificador, client, nome_colecao(estrategia))
        print(f"Estratégia {estrategia}: {len(chunks)} trechos indexados em {time.perf_counter() - t0:.1f} s "
              f"-> coleção {nome_colecao(estrategia)}")
        if args.chroma and estrategia == "B":
            indexar_chroma(chunks, densos)
            print(f"Chroma (V1): {len(chunks)} trechos -> {settings.chroma_path}")


if __name__ == "__main__":
    main()
