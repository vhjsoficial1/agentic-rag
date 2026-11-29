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


def _cliente_com_erros(monkeypatch, erros_antes, resposta='{"suficiente": true, "motivo": "ok"}'):
    cliente = ClienteLLM(provedor="groq", modelo="modelo-de-teste")
    fila = list(erros_antes)

    def falso(sistema, usuario, json_mode):
        if fila:
            raise fila.pop(0)
        return resposta, 10, 5

    monkeypatch.setattr(cliente, "_groq", falso)
    esperas = []
    monkeypatch.setattr(cliente, "_dormir", lambda s: esperas.append(s))
    return cliente, esperas


def test_espera_e_tenta_de_novo_no_limite_por_minuto(monkeypatch):
    erro = RuntimeError("Error code: 429 - Rate limit reached ... tokens per minute (TPM). Please try again in 7.5s")
    cliente, esperas = _cliente_com_erros(monkeypatch, [erro, erro])
    obj, _ = cliente.gerar_json("s", "u", Decisao)
    assert obj.suficiente and esperas == [8.5, 8.5]


def test_limite_diario_para_na_hora(monkeypatch):
    from agentic_rag.llm import LimiteDiario
    erro = RuntimeError("Error code: 429 - Rate limit reached on tokens per day (TPD): Limit 200000")
    cliente, esperas = _cliente_com_erros(monkeypatch, [erro])
    with pytest.raises(LimiteDiario):
        cliente.gerar_texto("s", "u")
    assert esperas == []


def test_erro_que_nao_e_limite_sobe_direto(monkeypatch):
    cliente, _ = _cliente_com_erros(monkeypatch, [ValueError("chave inválida")])
    with pytest.raises(ValueError):
        cliente.gerar_texto("s", "u")
