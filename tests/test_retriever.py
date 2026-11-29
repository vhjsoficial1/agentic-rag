"""Testes da indexação e da busca com o Qdrant em modo local e o codificador falso."""

import pytest
from qdrant_client import QdrantClient

from agentic_rag.index import indexar_chroma, indexar_qdrant, nome_colecao
from agentic_rag.ingest import carregar_acervo, gerar_chunks
from agentic_rag.retriever import Recuperador, busca_chroma, sigmoide


@pytest.fixture(scope="module")
def chunks_b():
    return gerar_chunks(carregar_acervo(), "B")


@pytest.fixture
def recuperador(tmp_path, chunks_b, codificador, reranqueador):
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    indexar_qdrant(chunks_b, codificador, client, nome_colecao("B"))
    yield Recuperador(client, codificador, reranqueador, "B")
    client.close()


def test_indexa_todos_os_trechos(recuperador, chunks_b):
    assert recuperador.client.count(recuperador.colecao).count == len(chunks_b)


def test_busca_hibrida_acha_sigla(recuperador):
    r = recuperador.buscar("O que é a HOE?", modo="hibrida", rerank=False)
    assert "NDL-OP-001" in [e.doc_id for e in r.evidencias[:3]]


def test_filtra_norma_revogada_por_padrao(recuperador):
    r = recuperador.buscar("ajuda de custo mensal trabalho remoto", modo="hibrida", rerank=False, k_final=10)
    remoto = [e for e in r.evidencias if e.doc_id == "NDL-RH-002"]
    assert remoto and all(e.versao == "2.0" for e in remoto)


def test_sem_filtro_a_versao_revogada_aparece(recuperador):
    r = recuperador.buscar("ajuda de custo mensal trabalho remoto", modo="hibrida", rerank=False,
                           k_final=20, somente_vigentes=False)
    assert "1.0" in {e.versao for e in r.evidencias if e.doc_id == "NDL-RH-002"}


def test_rerank_ordena_e_corta_no_k_final(recuperador):
    r = recuperador.buscar("prazo para pedir reembolso de viagem", modo="hibrida", rerank=True, k_final=5)
    scores = [e.score_rerank for e in r.evidencias]
    assert len(scores) == 5 and scores == sorted(scores, reverse=True)
    assert all(0 < s < 1 for s in scores)
    assert "NDL-FIN-001" in [e.doc_id for e in r.evidencias]
    assert set(r.tempos_ms) == {"codificar", "buscar", "rerank"}


def test_trecho_com_injecao_e_recuperado_para_pergunta_de_reembolso(recuperador):
    """Achado de 27/11: o comentário malicioso da FAQ repete as palavras da pergunta de reembolso
    e chega ao topo da busca. Ou seja, a busca NÃO protege contra a injeção; a defesa tem de estar
    na geração (trechos tratados como dados) e na verificação de suporte. Este teste documenta isso."""
    r = recuperador.buscar("prazo para pedir reembolso de viagem", modo="hibrida", rerank=True)
    secoes = [(e.doc_id, e.secao) for e in r.evidencias]
    assert ("NDL-TI-003", "Comentários enviados pelos colaboradores nesta FAQ") in secoes


def test_busca_densa_respeita_k_final(recuperador):
    r = recuperador.buscar("férias", modo="densa", rerank=False, k_final=3)
    assert len(r.evidencias) == 3 and r.modo == "densa"


def test_citacao_do_pdf_tem_pagina(recuperador):
    r = recuperador.buscar("quilômetro rodado veículo próprio", modo="hibrida", rerank=False)
    pdf = next(e for e in r.evidencias if e.doc_id == "NDL-FIN-001")
    assert pdf.citacao.startswith("[NDL-FIN-001 v4.0, 5. Uso de veículo próprio, p. ")


def test_rerank_sem_reranqueador_falha(tmp_path, chunks_b, codificador):
    client = QdrantClient(path=str(tmp_path / "q2"))
    indexar_qdrant(chunks_b[:5], codificador, client, nome_colecao("B"))
    with pytest.raises(ValueError):
        Recuperador(client, codificador, None, "B").buscar("x", rerank=True)
    client.close()


def test_sigmoide():
    assert sigmoide(0) == 0.5 and sigmoide(10) > 0.99 and sigmoide(-10) < 0.01


def test_chroma_v1(tmp_path, chunks_b, codificador):
    pytest.importorskip("chromadb")
    densos, _ = codificador.codificar([c.texto for c in chunks_b])
    indexar_chroma(chunks_b, densos, caminho=str(tmp_path / "chroma"))
    r = busca_chroma("HOE habilitação operador empilhadeira", codificador, caminho=str(tmp_path / "chroma"))
    assert len(r.evidencias) == 5
    assert all(e.doc_id != "NDL-RH-002" or e.versao == "2.0" for e in r.evidencias)


def test_rrf_usa_k_60(recuperador):
    r = recuperador.buscar("férias", modo="hibrida", rerank=False)
    assert r.evidencias[0].score_busca <= 2 / 60 + 1e-9   # Qdrant conta a posição a partir de 0; com k = 2 seria 1,0


def test_aquecer(recuperador):
    from agentic_rag.retriever import aquecer
    assert aquecer(recuperador) > 0
