"""Baixa o texto compilado da LGPD (Lei 13.709/2018) do Planalto e salva como Markdown.

Por que existe: a LGPD é o documento real do acervo e já foi alterada várias
vezes, então registramos a data de acesso no metadado (caso real de vigência).
O texto compilado mostra dispositivos revogados riscados; eles são removidos
aqui para o agente não citar texto que não vale mais.

Uso:  python scripts/baixar_lgpd.py      (precisa de internet; rodar no Colab ou no notebook)
"""

from __future__ import annotations

import re
import urllib.request
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

URL = "https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/L13709compilado.htm"
DESTINO = Path(__file__).resolve().parents[1] / "data" / "raw" / "LGPD_lei-13709-2018_compilada.md"


class ExtratorPlanalto(HTMLParser):
    """Extrai o texto dos parágrafos, ignorando trechos riscados (<strike>/<s>) e scripts."""

    IGNORAR = {"strike", "s", "del", "script", "style"}

    def __init__(self) -> None:
        super().__init__()
        self.paragrafos: list[str] = []
        self._atual: list[str] = []
        self._ignorando = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.IGNORAR:
            self._ignorando += 1
        elif tag in {"p", "br", "div"}:
            self._fechar()

    def handle_endtag(self, tag):
        if tag in self.IGNORAR:
            self._ignorando = max(0, self._ignorando - 1)
        elif tag in {"p", "div"}:
            self._fechar()

    def handle_data(self, data):
        if not self._ignorando:
            self._atual.append(data)

    def _fechar(self):
        texto = re.sub(r"\s+", " ", "".join(self._atual)).strip()
        if texto:
            self.paragrafos.append(texto)
        self._atual = []


def para_markdown(paragrafos: list[str]) -> str:
    """Transforma CAPÍTULOs e Seções em títulos e mantém artigos como parágrafos."""
    linhas = []
    for p in paragrafos:
        if re.match(r"^CAP[ÍI]TULO\s", p):
            linhas.append(f"## {p}")
        elif re.match(r"^Se[çc][ãa]o\s", p):
            linhas.append(f"### {p}")
        else:
            linhas.append(p)
    return "\n\n".join(linhas)


def main() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        html = resp.read().decode("windows-1252", errors="replace")
    extrator = ExtratorPlanalto()
    extrator.feed(html)
    corpo = para_markdown(extrator.paragrafos)
    cabecalho = (
        "---\n"
        "doc_id: LGPD\n"
        "titulo: Lei Geral de Proteção de Dados Pessoais (Lei 13.709/2018) — texto compilado\n"
        "area: Legislação\n"
        'versao: "compilada"\n'
        "status: vigente\n"
        "vigencia_inicio: 2018-08-14\n"
        "vigencia_fim: null\n"
        "responsavel: Presidência da República (Planalto)\n"
        "classificacao: Pública\n"
        f"fonte: {URL}\n"
        f"data_acesso: {date.today().isoformat()}\n"
        "---\n\n"
    )
    DESTINO.write_text(cabecalho + corpo + "\n", encoding="utf-8")
    print(f"LGPD salva em {DESTINO} ({len(extrator.paragrafos)} parágrafos)")


if __name__ == "__main__":
    main()
