"""Testes da ingestão e do chunking."""

from agentic_rag.ingest import (
    SOBREPOSICAO_FIXO, TAMANHO_FIXO, carregar_acervo, chunk_fixo, chunk_por_secao,
    gerar_chunks, secoes_markdown,
)


def _doc(doc_id, versao=None):
    return next(d for d in carregar_acervo() if d.doc_id == doc_id and (versao is None or d.versao == versao))


def test_le_markdown_e_pdf_com_metadados():
    docs = carregar_acervo()
    # 14 arquivos versionados; a LGPD (15º) só existe depois de rodar scripts/baixar_lgpd.py
    normas_ndl = [d for d in docs if d.doc_id != "LGPD"]
    assert len(normas_ndl) == 14
    assert len(docs) in (14, 15)
    pdf = next(d for d in docs if d.arquivo.endswith(".pdf"))
    assert pdf.doc_id == "NDL-FIN-001" and pdf.status == "vigente"


def test_secoes_do_pdf_com_pagina():
    pdf = _doc("NDL-FIN-001")
    titulos = [s.titulo for s in pdf.secoes]
    assert titulos[0] == "1. Objetivo" and "2. Prazo para solicitação" in titulos
    assert all(s.pagina >= 1 for s in pdf.secoes)
    prazo = next(s for s in pdf.secoes if s.titulo.startswith("2."))
    assert "10 dias úteis" in prazo.texto


def test_secoes_markdown_ignora_titulo_principal():
    secoes = secoes_markdown("# Título\n\nIntro.\n\n## A\n\ntexto a\n\n### B\n\ntexto b")
    assert [s.titulo for s in secoes] == ["Apresentação", "A", "A > B"]


def test_estrategia_b_tem_prefixo_com_codigo_versao_e_secao():
    chunk = chunk_por_secao(_doc("NDL-RH-001"))[0]
    assert chunk.texto.startswith("[NDL-RH-001 v2.1] Política de Férias > ")
    assert chunk.estrategia == "B"


def test_estrategia_a_respeita_tamanho_e_sobreposicao():
    chunks = chunk_fixo(_doc("NDL-RH-002", "2.0"))
    assert len(chunks) > 1
    assert all(len(c.texto.split()) <= TAMANHO_FIXO for c in chunks)
    fim_do_primeiro = chunks[0].texto.split()[-SOBREPOSICAO_FIXO:]
    assert chunks[1].texto.split()[:SOBREPOSICAO_FIXO] == fim_do_primeiro


def test_secao_longa_e_subdividida_mantendo_prefixo():
    from agentic_rag.ingest import Documento, Secao

    doc = Documento("X", "Teste", "1", "vigente", None, None, "A", "x.md",
                    [Secao("Capítulo longo", " ".join(["palavra"] * 900))])
    chunks = chunk_por_secao(doc, max_palavras=400)
    assert len(chunks) == 3
    assert all(c.texto.startswith("[X v1] Teste > Capítulo longo (parte") for c in chunks)


def test_ids_unicos_e_estaveis():
    docs = carregar_acervo()
    for estrategia in ("A", "B"):
        ids = [c.chunk_id for c in gerar_chunks(docs, estrategia)]
        assert len(ids) == len(set(ids))
        assert ids == [c.chunk_id for c in gerar_chunks(carregar_acervo(), estrategia)]


def test_versoes_do_trabalho_remoto_geram_chunks_distintos():
    chunks = gerar_chunks(carregar_acervo(), "B")
    versoes = {(c.versao, c.status) for c in chunks if c.doc_id == "NDL-RH-002"}
    assert versoes == {("1.0", "revogada"), ("2.0", "vigente")}


def test_secao_de_nivel_3_leva_o_capitulo():
    secoes = secoes_markdown("## CAPÍTULO II\n\nTexto.\n\n### Seção I\n\nArtigo.")
    assert [s.titulo for s in secoes] == ["CAPÍTULO II", "CAPÍTULO II > Seção I"]


def test_prefixo_sem_v_para_versao_nao_numerica():
    from agentic_rag.ingest import Documento, Secao, prefixo

    doc = Documento("LGPD", "Lei", "compilada", "vigente", None, None, "Legislação", "l.md", [Secao("Art", "x")])
    assert prefixo(doc, "CAPÍTULO I").startswith("[LGPD] Lei > CAPÍTULO I")
