"""Recuperação: busca densa, busca híbrida (densa + esparsa com fusão RRF) e reranking.

Modos usados pelas variantes:

| Variante | Função                                                   |
|----------|----------------------------------------------------------|
| V1       | `busca_chroma`            (densa, Chroma)                |
| V1'      | `Recuperador.buscar(modo="densa", rerank=False)`         |
| V2 e V3  | `Recuperador.buscar(modo="hibrida", rerank=True)`        |

Por padrão a busca só considera documentos com `status = vigente`: é assim que a versão
revogada da política de trabalho remoto fica de fora.

O score do reranker é um logit (número sem limite). Aplicamos a sigmoide para levá-lo
ao intervalo 0–1 antes de comparar com o limiar de abstenção (LIMIAR_RERANKER).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Protocol

from qdrant_client import QdrantClient, models

from .config import settings
from .index import VETOR_DENSO, VETOR_ESPARSO, Codificador, nome_colecao


@dataclass
class Evidencia:
    chunk_id: str
    doc_id: str
    titulo: str
    versao: str
    secao: str
    pagina: int | None
    arquivo: str
    texto: str
    score_busca: float                 # cosseno (densa) ou RRF (híbrida, k = 60: máximo 2/60 ≈ 0,033)
    score_rerank: float | None = None  # sigmoide do logit do cross-encoder, de 0 a 1

    @property
    def citacao(self) -> str:
        pagina = f", p. {self.pagina}" if self.pagina else ""
        versao = f" v{self.versao}" if self.versao[:1].isdigit() else ""
        return f"[{self.doc_id}{versao}, {self.secao}{pagina}]"

    @property
    def score(self) -> float:
        return self.score_rerank if self.score_rerank is not None else self.score_busca


@dataclass
class ResultadoBusca:
    consulta: str
    modo: str
    evidencias: list[Evidencia]
    tempos_ms: dict[str, float] = field(default_factory=dict)

    def para_log(self) -> dict:
        return {
            "consulta": self.consulta, "modo": self.modo, "tempos_ms": self.tempos_ms,
            "evidencias": [{"chunk_id": e.chunk_id, "citacao": e.citacao,
                            "score_busca": round(e.score_busca, 4),
                            "score_rerank": None if e.score_rerank is None else round(e.score_rerank, 4)}
                           for e in self.evidencias],
        }


class Reranqueador(Protocol):
    def logits(self, consulta: str, textos: list[str]) -> list[float]:
        """Devolve um logit por texto: quanto maior, mais relevante para a consulta."""


class ReranqueadorBGE:
    """bge-reranker-v2-m3 (cross-encoder): lê consulta e trecho juntos."""

    def __init__(self, modelo: str | None = None, device: str | None = None):
        from FlagEmbedding import FlagReranker  # import tardio

        device = device or settings.device
        self.modelo = FlagReranker(modelo or settings.reranker_model, use_fp16=device == "cuda", devices=device)

    def logits(self, consulta, textos):
        if not textos:
            return []
        scores = self.modelo.compute_score([[consulta, t] for t in textos], normalize=False)
        return [float(s) for s in (scores if isinstance(scores, list) else [scores])]


def sigmoide(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _filtro_vigente(somente_vigentes: bool) -> models.Filter | None:
    if not somente_vigentes:
        return None
    return models.Filter(must=[models.FieldCondition(key="status", match=models.MatchValue(value="vigente"))])


def _evidencia(payload: dict, score: float) -> Evidencia:
    return Evidencia(
        chunk_id=payload["chunk_id"], doc_id=payload["doc_id"], titulo=payload["titulo"],
        versao=payload["versao"], secao=payload["secao"], pagina=payload.get("pagina"),
        arquivo=payload["arquivo"], texto=payload["texto"], score_busca=float(score),
    )


class Recuperador:
    def __init__(self, client: QdrantClient, codificador: Codificador,
                 reranqueador: Reranqueador | None = None, estrategia: str = "B"):
        self.client = client
        self.codificador = codificador
        self.reranqueador = reranqueador
        self.colecao = nome_colecao(estrategia)

    def buscar(self, consulta: str, modo: str = "hibrida", rerank: bool = True,
               k_candidatos: int | None = None, k_final: int | None = None,
               somente_vigentes: bool = True) -> ResultadoBusca:
        k_candidatos = k_candidatos or settings.top_k_candidatos
        k_final = k_final or settings.top_k_final
        tempos: dict[str, float] = {}

        t0 = time.perf_counter()
        densos, esparsos = self.codificador.codificar([consulta])
        tempos["codificar"] = (time.perf_counter() - t0) * 1000

        filtro = _filtro_vigente(somente_vigentes)
        limite = k_candidatos if rerank else k_final
        t0 = time.perf_counter()
        if modo == "densa":
            pontos = self.client.query_points(self.colecao, query=densos[0], using=VETOR_DENSO,
                                              query_filter=filtro, limit=limite, with_payload=True).points
        elif modo == "hibrida":
            esparso = models.SparseVector(indices=list(esparsos[0]), values=list(esparsos[0].values()))
            pontos = self.client.query_points(
                self.colecao,
                prefetch=[
                    models.Prefetch(query=densos[0], using=VETOR_DENSO, filter=filtro, limit=k_candidatos),
                    models.Prefetch(query=esparso, using=VETOR_ESPARSO, filter=filtro, limit=k_candidatos),
                ],
                # k = 60, como no artigo original do RRF. O padrão do Qdrant é k = 2, que dá
                # peso muito maior ao 1º lugar de cada lista.
                query=models.RrfQuery(rrf=models.Rrf(k=settings.rrf_k)),
                limit=limite, with_payload=True,
            ).points
        else:
            raise ValueError(f"modo desconhecido: {modo}")
        tempos["buscar"] = (time.perf_counter() - t0) * 1000
        evidencias = [_evidencia(p.payload, p.score) for p in pontos]

        if rerank:
            if self.reranqueador is None:
                raise ValueError("rerank=True exige um reranqueador")
            t0 = time.perf_counter()
            logits = self.reranqueador.logits(consulta, [e.texto for e in evidencias])
            for e, logit in zip(evidencias, logits):
                e.score_rerank = sigmoide(logit)
            evidencias.sort(key=lambda e: e.score_rerank, reverse=True)
            evidencias = evidencias[:k_final]
            tempos["rerank"] = (time.perf_counter() - t0) * 1000

        return ResultadoBusca(consulta, f"{modo}{'+rerank' if rerank else ''}", evidencias,
                              {k: round(v, 1) for k, v in tempos.items()})


def aquecer(recuperador: Recuperador) -> float:
    """Faz uma busca descartável para carregar os modelos na GPU. Rodar antes da demo.
    Devolve o tempo gasto, em ms."""
    t0 = time.perf_counter()
    recuperador.buscar("aquecimento", modo="hibrida", rerank=recuperador.reranqueador is not None)
    return (time.perf_counter() - t0) * 1000


def busca_chroma(consulta: str, codificador: Codificador, k_final: int | None = None,
                 caminho: str | None = None, nome: str = "normas_v1",
                 somente_vigentes: bool = True) -> ResultadoBusca:
    """V1: busca densa no Chroma. O Chroma devolve distância de cosseno; convertemos para similaridade (1 - d)."""
    import chromadb

    k_final = k_final or settings.top_k_final
    colecao = chromadb.PersistentClient(path=caminho or settings.chroma_path).get_collection(nome)
    t0 = time.perf_counter()
    densos, _ = codificador.codificar([consulta])
    r = colecao.query(query_embeddings=densos, n_results=k_final,
                      where={"status": "vigente"} if somente_vigentes else None)
    evidencias = []
    for meta, texto, dist in zip(r["metadatas"][0], r["documents"][0], r["distances"][0]):
        evidencias.append(_evidencia({**meta, "texto": texto}, 1 - dist))
    return ResultadoBusca(consulta, "densa-chroma", evidencias,
                          {"total": round((time.perf_counter() - t0) * 1000, 1)})
