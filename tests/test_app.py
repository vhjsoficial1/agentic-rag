"""Testes da interface: monta o app e roda o handler com os componentes falsos (sem abrir servidor)."""

from agentic_rag.app import VARIANTES, criar_app, formatar_resposta, perguntar
from agentic_rag.pipelines import Pipelines


def test_monta_a_interface(recuperador_falso):
    from conftest import LLMFalso
    assert criar_app(Pipelines(recuperador_falso, LLMFalso(), limiar=0.5)) is not None


def test_pergunta_com_resposta_mostra_fontes_e_evidencias(recuperador_falso):
    from conftest import LLMFalso
    p = Pipelines(recuperador_falso, LLMFalso(), limiar=0.5)
    hist, caixa, evid, passos, info = perguntar(
        p, "Qual o prazo para pedir reembolso de viagem?", "V2 · híbrida + reranking", [])
    assert caixa == "" and hist[0] == {"role": "user", "content": "Qual o prazo para pedir reembolso de viagem?"}
    assert hist[1]["role"] == "assistant" and evid and passos and "V2" in info


def test_pergunta_vazia_nao_chama_nada(recuperador_falso):
    from conftest import LLMFalso
    hist, *_ = perguntar(Pipelines(recuperador_falso, LLMFalso()), "   ", "V3 · agente (LangGraph)", [])
    assert hist == []


def test_variantes_da_interface_existem():
    assert set(VARIANTES.values()) == {"V1", "V1p", "V2", "V3"}
