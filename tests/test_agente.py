"""Testes das variantes (V1, V1', V2) e do grafo da V3 com LLM falso: conferem cada caminho do grafo."""

import json

import pytest

from agentic_rag.agent import AgenteRAG
from agentic_rag.pipelines import Pipelines
from conftest import LLMFalso


def _nos(resultado):
    return [p["no"] for p in resultado.passos]


def test_v3_pergunta_simples_percorre_o_caminho_feliz(recuperador_falso):
    llm = LLMFalso()
    r = AgenteRAG(recuperador_falso, llm, limiar=0.1).responder("Qual o prazo para pedir reembolso de viagem?")
    assert _nos(r) == ["classificar", "recuperar", "avaliar", "gerar", "verificar"]
    assert not r.abstencao and r.citados and len(r.chamadas) == 4


def test_v3_citacao_invalida_e_descartada(recuperador_falso):
    r = AgenteRAG(recuperador_falso, LLMFalso(), limiar=0.1).responder("Qual o prazo para pedir reembolso de viagem?")
    assert len(r.citados) == 1   # o falso cita [1, 99]; o 99 não existe


def test_v3_composta_decompoe_e_busca_duas_vezes(recuperador_falso):
    r = AgenteRAG(recuperador_falso, LLMFalso(), limiar=0.1).responder(
        "Posso vender férias e trabalhar em home office no mesmo mês?")
    assert "decompor" in _nos(r)
    busca = next(p for p in r.passos if p["no"] == "recuperar")
    assert len(busca["buscas"]) == 2
    assert {"NDL-RH-001", "NDL-RH-002"} <= {e.doc_id for e in r.evidencias}


def test_v3_fora_de_escopo_nem_busca(recuperador_falso):
    llm = LLMFalso()
    r = AgenteRAG(recuperador_falso, llm, limiar=0.1).responder("Quem ganhou a Copa do Mundo de 2022?")
    assert _nos(r) == ["classificar", "abster"] and r.abstencao
    assert llm.chamadas_por_no == {"CLASSIFICAR": 1}


def test_v3_sem_resposta_reformula_duas_vezes_e_se_abstem(recuperador_falso):
    llm = LLMFalso()
    r = AgenteRAG(recuperador_falso, llm, limiar=0.1, max_reformulacoes=2).responder(
        "Qual é o plano odontológico da empresa?")
    assert r.abstencao and _nos(r).count("reformular") == 2 and _nos(r)[-1] == "abster"
    assert "2 reformulação" in r.motivo_abstencao
    assert "GERAR" not in llm.chamadas_por_no


def test_v3_limiar_alto_abstem_sem_chamar_avaliador(recuperador_falso):
    llm = LLMFalso()
    r = AgenteRAG(recuperador_falso, llm, limiar=0.9999, max_reformulacoes=0).responder("Qual o valor do vale-refeição?")
    assert r.abstencao and "AVALIAR" not in llm.chamadas_por_no
    avaliar = next(p for p in r.passos if p["no"] == "avaliar")
    assert avaliar["llm"] is False


def test_v3_verificacao_barra_resposta_sem_suporte(recuperador_falso):
    llm = LLMFalso(gerar_resposta=lambda u: "O prazo é de 90 dias e não precisa de nota.")
    r = AgenteRAG(recuperador_falso, llm, limiar=0.1).responder("Qual o prazo para pedir reembolso de viagem?")
    assert r.abstencao and _nos(r)[-2:] == ["verificar", "abster"]
    assert "90 dias" not in r.resposta


def test_v3_json_invalido_na_geracao_vira_abstencao(recuperador_falso):
    r = AgenteRAG(recuperador_falso, LLMFalso(invalido_em="GERAR"), limiar=0.1).responder(
        "Qual o valor do vale-refeição?")
    assert r.abstencao


def test_v2_abaixo_do_limiar_nao_chama_llm(recuperador_falso):
    llm = LLMFalso()
    r = Pipelines(recuperador_falso, llm, limiar=0.9999).rodar("V2", "Qual o valor do vale-refeição?", "D03")
    assert r.abstencao and "abaixo do limiar" in r.motivo_abstencao and llm.chamadas_por_no == {}
    assert r.id_pergunta == "D03"


def test_v2_e_v1p_respondem_com_uma_chamada(recuperador_falso):
    for variante in ("V2", "V1p"):
        llm = LLMFalso()
        r = Pipelines(recuperador_falso, llm, limiar=0.1).rodar(variante, "Qual o valor do vale-refeição?")
        assert not r.abstencao and llm.chamadas_por_no == {"GERAR": 1}


def test_v1_usa_o_chroma(recuperador_falso, tmp_path):
    pytest.importorskip("chromadb")
    from agentic_rag.index import indexar_chroma
    from agentic_rag.ingest import carregar_acervo, gerar_chunks

    chunks = gerar_chunks(carregar_acervo(), "B")
    densos, _ = recuperador_falso.codificador.codificar([c.texto for c in chunks])
    indexar_chroma(chunks, densos, caminho=str(tmp_path / "chroma"))
    r = Pipelines(recuperador_falso, LLMFalso(), caminho_chroma=str(tmp_path / "chroma")).rodar(
        "V1", "Qual o valor do vale-refeição?")
    assert r.variante == "V1" and len(r.evidencias) == 5 and r.passos[0]["modo"] == "densa-chroma"


def test_log_e_serializavel(recuperador_falso):
    r = Pipelines(recuperador_falso, LLMFalso(), limiar=0.1).rodar("V3", "Qual o valor do vale-refeição?", "D03")
    log = json.loads(json.dumps(r.para_log(), ensure_ascii=False))
    assert log["id"] == "D03" and log["n_chamadas_llm"] == 4 and log["tokens_entrada"] == 400


def test_diagrama_mermaid_tem_os_nos(recuperador_falso):
    texto = AgenteRAG(recuperador_falso, LLMFalso()).desenho_mermaid()
    for no in ("classificar", "decompor", "recuperar", "avaliar", "reformular", "gerar", "verificar", "abster"):
        assert no in texto
