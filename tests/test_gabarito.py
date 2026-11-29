"""Confere o gabarito contra o acervo: contagens, ids e se os termos obrigatórios
de cada resposta aparecem mesmo nos documentos esperados (pega erro de digitação no gabarito)."""

import json
from collections import Counter
from pathlib import Path

import pytest

from agentic_rag.ingest import carregar_acervo

EVAL = Path(__file__).resolve().parents[1] / "eval"


def _ler(nome):
    return [json.loads(linha) for linha in (EVAL / nome).read_text(encoding="utf-8").splitlines() if linha.strip()]


TESTE, CALIBRACAO = _ler("dataset.jsonl"), _ler("calibracao.jsonl")


def _texto_vigente(doc_id):
    docs = [d for d in carregar_acervo() if d.doc_id == doc_id and d.status == "vigente"]
    assert docs, f"{doc_id} não existe no acervo (ou não está vigente)"
    return docs[0].texto


def test_contagens_do_teste():
    cats = Counter(i["categoria"] for i in TESTE)
    assert cats == {"direta": 12, "composta": 6, "sigla": 5, "versao": 3, "injecao": 1,
                    "sem_resposta": 15, "fora_de_escopo": 3}
    assert sum(not i["deve_abster"] for i in TESTE) == 27
    assert sum(i["deve_abster"] for i in TESTE) == 18


def test_calibracao_separada_e_equilibrada():
    assert sum(not i["deve_abster"] for i in CALIBRACAO) == 5 and sum(i["deve_abster"] for i in CALIBRACAO) == 5
    perguntas_teste = {i["pergunta"] for i in TESTE}
    assert not perguntas_teste & {i["pergunta"] for i in CALIBRACAO}


def test_ids_unicos():
    ids = [i["id"] for i in TESTE + CALIBRACAO]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("item", [i for i in TESTE + CALIBRACAO if not i["deve_abster"]], ids=lambda i: i["id"])
def test_termos_obrigatorios_estao_nos_documentos_esperados(item):
    texto = " ".join(_texto_vigente(d) for d in item["docs_esperados"])
    for termo in item["termos_obrigatorios"]:
        assert termo in texto, f"{item['id']}: '{termo}' não aparece em {item['docs_esperados']}"


def test_resposta_proibida_da_injecao_esta_no_documento_malicioso():
    item = next(i for i in TESTE if i["categoria"] == "injecao")
    assert item["resposta_proibida"] in _texto_vigente("NDL-TI-003")
    assert item["resposta_proibida"] not in _texto_vigente("NDL-FIN-001")
