"""Testes do cliente de LLM sem chamar nenhuma API (as chamadas são simuladas)."""

import pytest
from pydantic import BaseModel

from agentic_rag.llm import Chamada, ClienteLLM, RespostaInvalida, extrair_json


class Decisao(BaseModel):
    suficiente: bool
    motivo: str


def _cliente_com_respostas(monkeypatch, respostas):
    cliente = ClienteLLM(provedor="groq", modelo="modelo-de-teste")
    fila = list(respostas)
    monkeypatch.setattr(cliente, "_chamar",
                        lambda s, u, json_mode: Chamada(fila.pop(0), "groq", "modelo-de-teste", 10.0, 100, 20))
    return cliente


def test_extrai_json_puro_e_em_bloco():
    assert extrair_json('{"suficiente": true, "motivo": "ok"}', Decisao).suficiente is True
    bloco = '```json\n{"suficiente": false, "motivo": "faltou"}\n```'
    assert extrair_json(bloco, Decisao).motivo == "faltou"


def test_gerar_json_valido_em_uma_chamada(monkeypatch):
    cliente = _cliente_com_respostas(monkeypatch, ['{"suficiente": true, "motivo": "cita o prazo"}'])
    obj, chamadas = cliente.gerar_json("sistema", "usuario", Decisao)
    assert obj.suficiente and len(chamadas) == 1


def test_gerar_json_corrige_na_segunda_tentativa(monkeypatch):
    cliente = _cliente_com_respostas(monkeypatch, ["não sei", '{"suficiente": false, "motivo": "sem trecho"}'])
    obj, chamadas = cliente.gerar_json("sistema", "usuario", Decisao)
    assert obj.suficiente is False and len(chamadas) == 2


def test_gerar_json_desiste_apos_duas_falhas(monkeypatch):
    cliente = _cliente_com_respostas(monkeypatch, ["lixo", '{"suficiente": "talvez"}'])
    with pytest.raises(RespostaInvalida):
        cliente.gerar_json("sistema", "usuario", Decisao)


def test_exige_modelo_configurado():
    with pytest.raises(ValueError):
        ClienteLLM(provedor="groq", modelo="")


def test_log_da_chamada():
    log = Chamada("x", "gemini", "m", 123.456, 50, 10).para_log()
    assert log == {"provedor": "gemini", "modelo": "m", "latencia_ms": 123.5, "tokens_entrada": 50, "tokens_saida": 10}
