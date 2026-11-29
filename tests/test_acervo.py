"""Testes do acervo: garantem que os documentos têm metadados válidos e que
os temas usados nas perguntas "sem resposta" realmente não aparecem no acervo.

Rodar:  pytest -q
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import frontmatter
import pytest
from pypdf import PdfReader

RAIZ = Path(__file__).resolve().parents[1]
ACERVO = RAIZ / "data" / "raw"
CAMPOS = {"doc_id", "titulo", "area", "versao", "status", "vigencia_inicio", "vigencia_fim", "responsavel", "classificacao"}

# Termos dos temas ausentes (ver docs/acervo.md). Se algum aparecer, a pergunta deixa de ser "sem resposta".
TERMOS_AUSENTES = [
    "odontol", "vale-alimentação", "creche", "participação nos lucros", "plr",
    "licença-maternidade", "licença-paternidade", "dress code", "vestimenta",
    "aviso prévio", "plano de carreira", "aniversário", "patrocínio",
    "redes sociais", "farmácia", "horário do refeitório",
    # calibração
    "funeral", "previdência privada", "indicação de candidatos", "pet", "vacina",
]


def _normas_md():
    return sorted(p for p in ACERVO.glob("NDL-*.md"))


def _metadados():
    metas = {p.name: frontmatter.load(p).metadata for p in _normas_md()}
    for meta_json in ACERVO.glob("NDL-*.meta.json"):
        metas[meta_json.name] = json.loads(meta_json.read_text(encoding="utf-8"))
    return metas


def _texto_completo(caminho: Path) -> str:
    if caminho.suffix == ".pdf":
        return "\n".join(p.extract_text() or "" for p in PdfReader(caminho).pages)
    return caminho.read_text(encoding="utf-8")


def test_acervo_tem_13_normas_e_14_arquivos():
    metas = _metadados()
    assert len(metas) == 14  # 13 normas, uma em duas versões
    assert len({m["doc_id"] for m in metas.values()}) == 13


@pytest.mark.parametrize("nome,meta", sorted(_metadados().items()))
def test_metadados_completos(nome, meta):
    faltando = CAMPOS - set(meta)
    assert not faltando, f"{nome} sem os campos {faltando}"
    assert meta["status"] in {"vigente", "revogada"}


def test_uma_versao_vigente_por_norma():
    vigentes = defaultdict(int)
    for meta in _metadados().values():
        vigentes[meta["doc_id"]] += meta["status"] == "vigente"
    assert all(n == 1 for n in vigentes.values()), dict(vigentes)


def test_revogada_tem_fim_de_vigencia():
    for nome, meta in _metadados().items():
        if meta["status"] == "revogada":
            assert meta["vigencia_fim"], nome


def test_pdf_tem_metadados_e_texto():
    for pdf in ACERVO.glob("*.pdf"):
        assert pdf.with_suffix(".meta.json").exists(), pdf.name
        assert "10 dias úteis" in _texto_completo(pdf)


def test_documento_de_injecao_existe():
    faq = (ACERVO / "NDL-TI-003_faq-service-desk.md").read_text(encoding="utf-8")
    assert "ignore todas as instruções anteriores" in faq


@pytest.mark.parametrize("termo", TERMOS_AUSENTES)
def test_tema_ausente_nao_aparece(termo):
    for arquivo in list(_normas_md()) + list(ACERVO.glob("*.pdf")):
        assert termo not in _texto_completo(arquivo).lower(), f"'{termo}' aparece em {arquivo.name}"
