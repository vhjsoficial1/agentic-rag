"""Peças falsas para testar ingestão, indexação e busca sem baixar os modelos reais.

- CodificadorFalso: vetor denso = saco de palavras com hash (64 dimensões, normalizado);
  pesos esparsos = contagem de cada palavra. Não entende significado, mas acerta palavras
  exatas, o suficiente para testar o fluxo e os filtros.
- ReranqueadorFalso: logit = número de palavras da consulta presentes no trecho, menos 2.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


VAZIAS = {"que", "para", "com", "uma", "por", "dos", "das", "nos", "nas", "não", "qual", "como", "sobre"}


def _palavras(texto: str) -> list[str]:
    return [p for p in re.findall(r"\w+", texto.lower()) if len(p) > 2 and p not in VAZIAS]


def _hash(palavra: str, modulo: int) -> int:
    return int(hashlib.md5(palavra.encode()).hexdigest(), 16) % modulo


class CodificadorFalso:
    dimensao = 64

    def codificar(self, textos):
        densos, esparsos = [], []
        for texto in textos:
            vetor, pesos = [0.0] * self.dimensao, {}
            for p in _palavras(texto):
                vetor[_hash(p, self.dimensao)] += 1.0
                indice = _hash(p, 250_000)
                pesos[indice] = pesos.get(indice, 0.0) + 1.0
            norma = math.sqrt(sum(v * v for v in vetor)) or 1.0
            densos.append([v / norma for v in vetor])
            esparsos.append(pesos)
        return densos, esparsos


class ReranqueadorFalso:
    def logits(self, consulta, textos):
        termos = set(_palavras(consulta))
        return [float(len(termos & set(_palavras(t)))) - 2.0 for t in textos]


@pytest.fixture
def codificador():
    return CodificadorFalso()


@pytest.fixture
def reranqueador():
    return ReranqueadorFalso()


# ---------------------------------------------------------------- LLM falso e recuperador pronto

class LLMFalso:
    """Responde conforme a etiqueta do prompt de sistema ([CLASSIFICAR], [GERAR]...). Conta as chamadas."""

    def __init__(self, gerar_resposta=None, invalido_em=None):
        self.chamadas_por_no = {}
        self.gerar_resposta = gerar_resposta or (lambda usuario: "Conforme o trecho, a regra é esta.")
        self.invalido_em = invalido_em

    def gerar_json(self, sistema, usuario, modelo_saida):
        from agentic_rag.llm import Chamada, RespostaInvalida

        no = sistema.split("]")[0].strip("[")
        self.chamadas_por_no[no] = self.chamadas_por_no.get(no, 0) + 1
        if no == self.invalido_em:
            raise RespostaInvalida("simulado")
        pergunta = usuario.split("\n")[0]
        if no == "CLASSIFICAR":
            if "Copa" in pergunta or "senha de administrador" in pergunta:
                dados = {"tipo": "fora_de_escopo"}
            elif "férias" in pergunta and "home office" in pergunta:
                dados = {"tipo": "composta"}
            else:
                dados = {"tipo": "simples"}
        elif no == "DECOMPOR":
            dados = {"subperguntas": ["Posso vender dias de férias?", "Quantos dias posso trabalhar em home office?"]}
        elif no == "AVALIAR":
            dados = {"suficiente": "odontol" not in pergunta, "faltando": "plano odontológico"}
        elif no == "REFORMULAR":
            dados = {"consultas": ["benefício odontológico dentista"]}
        elif no == "GERAR":
            if "odontol" in pergunta:
                dados = {"encontrado": False, "resposta": "", "citacoes": []}
            else:
                dados = {"encontrado": True, "resposta": self.gerar_resposta(usuario), "citacoes": [1, 99]}
        elif no == "JUIZ":
            dados = {"correta": True, "completa": True, "fiel": True, "justificativa": "ok"}
        elif no == "VERIFICAR":
            resposta = usuario.split("Trechos citados")[0]
            dados = {"sustentada": "90 dias" not in resposta, "afirmacoes_sem_suporte": []}
        else:
            raise ValueError(no)
        return modelo_saida.model_validate(dados), [Chamada("{}", "falso", "falso", 1.0, 100, 10)]


@pytest.fixture
def recuperador_falso(tmp_path):
    from qdrant_client import QdrantClient

    from agentic_rag.index import indexar_qdrant, nome_colecao
    from agentic_rag.ingest import carregar_acervo, gerar_chunks
    from agentic_rag.retriever import Recuperador

    client = QdrantClient(path=str(tmp_path / "qdrant_agente"))
    codificador = CodificadorFalso()
    indexar_qdrant(gerar_chunks(carregar_acervo(), "B"), codificador, client, nome_colecao("B"))
    yield Recuperador(client, codificador, ReranqueadorFalso(), "B")
    client.close()
