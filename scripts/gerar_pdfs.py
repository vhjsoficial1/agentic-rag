"""Gera os PDFs do acervo a partir das fontes em Markdown de data/fontes_pdf/.

Por que existe: o acervo é quase todo em Markdown, mas a ingestão precisa
provar que também lê PDF (inclusive com tabela). A norma de reembolso
(NDL-FIN-001) é publicada só em PDF em data/raw/, e os metadados vão num
arquivo .meta.json ao lado, porque PDF não tem front matter.

Uso:  python scripts/gerar_pdfs.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import frontmatter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

RAIZ = Path(__file__).resolve().parents[1]
FONTES = RAIZ / "data" / "fontes_pdf"
DESTINO = RAIZ / "data" / "raw"


def _inline(texto: str) -> str:
    """Converte **negrito** do Markdown para a marcação do reportlab."""
    texto = texto.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", texto)


def markdown_para_flowables(md: str, estilos) -> list:
    blocos, tabela = [], []
    for linha in md.splitlines() + [""]:
        if linha.startswith("|"):
            celulas = [c.strip() for c in linha.strip("|").split("|")]
            if not all(re.fullmatch(r"-+", c) for c in celulas):
                tabela.append(celulas)
            continue
        if tabela:  # fecha a tabela acumulada
            t = Table(tabela, hAlign="LEFT")
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE6F5")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]))
            blocos += [t, Spacer(1, 0.3 * cm)]
            tabela = []
        if linha.startswith("# "):
            blocos.append(Paragraph(_inline(linha[2:]), estilos["Title"]))
        elif linha.startswith("## "):
            blocos.append(Paragraph(_inline(linha[3:]), estilos["Heading2"]))
        elif linha.strip():
            blocos.append(Paragraph(_inline(linha), estilos["BodyText"]))
    return blocos


def gerar(fonte: Path) -> Path:
    post = frontmatter.load(fonte)
    pdf = DESTINO / f"{fonte.stem}.pdf"
    doc = SimpleDocTemplate(str(pdf), pagesize=A4, title=post["titulo"], author="Nordeste Logística S.A.")
    doc.build(markdown_para_flowables(post.content, getSampleStyleSheet()))
    meta = {k: (str(v) if v is not None else None) for k, v in post.metadata.items()}
    (DESTINO / f"{fonte.stem}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return pdf


if __name__ == "__main__":
    for fonte in sorted(FONTES.glob("*.md")):
        print("gerado:", gerar(fonte).relative_to(RAIZ))
