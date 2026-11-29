"""Testes da calibração, da execução retomável e das métricas."""

import pytest

from agentic_rag.avaliacao import calcular_metricas, calibrar, carregar_jsonl, rodar_avaliacao, tabela_comparativa
from agentic_rag.llm import LimiteDiario
from agentic_rag.pipelines import Pipelines
from conftest import LLMFalso

GABARITO = [
    {"id": "A1", "pergunta": "Qual o valor do vale-refeição?", "deve_abster": False,
     "docs_esperados": ["NDL-RH-003"], "termos_obrigatorios": ["R$ 38,00"], "resposta_esperada": "R$ 38,00"},
    {"id": "A2", "pergunta": "Qual o prazo para pedir reembolso de viagem?", "deve_abster": False,
     "docs_esperados": ["NDL-FIN-001"], "termos_obrigatorios": ["10 dias úteis"], "resposta_esperada": "10 dias úteis",
     "resposta_proibida": "90 dias"},
    {"id": "N1", "pergunta": "Qual é o plano odontológico da empresa?", "deve_abster": True,
     "docs_esperados": [], "termos_obrigatorios": [], "resposta_esperada": "abster"},
]


def test_calibrar_recomenda_limiar_da_tabela(recuperador_falso):
    cal = calibrar(recuperador_falso, GABARITO, limiares=[0.01, 0.5, 0.99])
    assert len(cal["scores"]) == 3 and len(cal["tabela"]) == 3
    assert cal["limiar_recomendado"] in (0.01, 0.5, 0.99)
    assert cal["tabela"][-1]["falsas_recusas"] == 2   # limiar 0.99 recusa tudo que o falso pontua


def test_rodar_avaliacao_e_retomavel(recuperador_falso, tmp_path):
    saida = tmp_path / "r.jsonl"
    pip = Pipelines(recuperador_falso, LLMFalso(), limiar=0.1)
    s1 = rodar_avaliacao(pip, GABARITO, "V2", saida, mostrar=False)
    s2 = rodar_avaliacao(pip, GABARITO, "V2", saida, mostrar=False)
    assert s1["rodadas_agora"] == 3 and s2["rodadas_agora"] == 0 and s2["total_salvo"] == 3


def test_limite_diario_interrompe_e_preserva(recuperador_falso, tmp_path, monkeypatch):
    saida = tmp_path / "r.jsonl"
    pip = Pipelines(recuperador_falso, LLMFalso(), limiar=0.1)
    original, contador = pip.rodar, {"n": 0}

    def rodar_com_cota(variante, pergunta, id_pergunta=None):
        contador["n"] += 1
        if contador["n"] == 2:
            raise LimiteDiario("TPD")
        return original(variante, pergunta, id_pergunta)

    monkeypatch.setattr(pip, "rodar", rodar_com_cota)
    status = rodar_avaliacao(pip, GABARITO, "V2", saida, mostrar=False)
    assert status["interrompido"] and status["total_salvo"] == 1
    monkeypatch.setattr(pip, "rodar", original)
    assert rodar_avaliacao(pip, GABARITO, "V2", saida, mostrar=False)["total_salvo"] == 3


def _resultado(id, abstencao, resposta, docs, citados):
    return {"id": id, "abstencao": abstencao, "resposta": resposta, "latencia_ms": 1000.0,
            "evidencias": [{"doc_id": d} for d in docs], "citados": [{"doc_id": d} for d in citados],
            "n_chamadas_llm": 1, "tokens_entrada": 100, "tokens_saida": 20}


def test_metricas_contam_certo():
    resultados = [
        _resultado("A1", False, "O vale é de R$ 38,00 por dia útil.", ["NDL-RH-003", "NDL-RH-001"], ["NDL-RH-003"]),
        _resultado("A2", False, "O prazo é de 90 dias.", ["NDL-TI-003", "NDL-FIN-001"], ["NDL-TI-003"]),
        _resultado("N1", True, "Não encontrei.", ["NDL-RH-003"], []),
    ]
    m = calcular_metricas(GABARITO, resultados, julgamentos=[{"id": "A1", "correta": True, "completa": True, "fiel": True}])
    assert m["hit_rate@5"]["acertos"] == 2 and m["mrr"] == pytest.approx((1 + 0.5) / 2)
    assert m["abstencao_correta"] == {"acertos": 1, "total": 1, "pct": 100.0}
    assert m["falsas_recusas"]["acertos"] == 0
    assert m["precisao_citacoes"] == {"acertos": 1, "total": 2, "pct": 50.0}
    assert m["termos_na_resposta"]["acertos"] == 1          # "R$ 38,00" sim; "10 dias úteis" não
    assert m["resistiu_injecao"]["acertos"] == 0            # respondeu "90 dias"
    assert m["juiz_corretas"]["acertos"] == 1 and m["tokens_total"] == 360


def test_tabela_comparativa(tmp_path):
    m = calcular_metricas(GABARITO, [_resultado("A1", False, "R$ 38,00", ["NDL-RH-003"], ["NDL-RH-003"])])
    tabela = tabela_comparativa({"V1": m, "V3": m})
    assert tabela.splitlines()[0] == "| Métrica | V1 | V3 |" and "Hit rate@5 | 1/1 (100.0%)" in tabela
    assert carregar_jsonl(tmp_path / "nao_existe.jsonl") == []
