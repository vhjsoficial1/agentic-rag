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
