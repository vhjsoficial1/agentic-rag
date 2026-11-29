"""Ingestão: lê o acervo, extrai metadados e divide os documentos em trechos (chunks).

Duas estratégias de chunking, comparadas na avaliação:

- **A (fixo):** janelas de 120 palavras com 20 de sobreposição, sem respeitar a estrutura.
  O tamanho foi escolhido para ficar próximo do tamanho típico de uma seção (estratégia B):
  assim a comparação A × B mede estrutura versus corte cego, e não trecho grande versus pequeno.
  Com 500 palavras, cada norma inteira viraria um trecho só, porque as normas são curtas.
- **B (por seção):** cada seção da norma vira um trecho, com o código, a versão, o título
  do documento e o título da seção no início ("contexto estrutural barato"). Seções
  longas (como os capítulos da LGPD) são subdivididas mantendo esse prefixo.

Aproximação declarada: medimos o tamanho em palavras separadas por espaço, não em tokens do
modelo. O tokenizador do BGE-M3 gera um pouco mais de tokens que palavras em português, mas
os trechos ficam muito abaixo do limite do modelo (8.192 tokens).

Uso:  python -m agentic_rag.ingest     (mostra quantos trechos cada estratégia gera)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import frontmatter
from pypdf import PdfReader

from .config import settings

TAMANHO_FIXO = 120        # palavras por trecho na estratégia A
SOBREPOSICAO_FIXO = 20    # palavras repetidas entre trechos vizinhos na estratégia A
MAX_SECAO = 400           # acima disso, a seção é subdividida na estratégia B


@dataclass
class Secao:
    titulo: str
    texto: str
    pagina: int | None = None   # só para PDF: página onde a seção começa


@dataclass
class Documento:
    doc_id: str
    titulo: str
    versao: str
    status: str
    vigencia_inicio: str | None
    vigencia_fim: str | None
    area: str
    arquivo: str
    secoes: list[Secao] = field(default_factory=list)

    @property
    def texto(self) -> str:
        return "\n\n".join(s.texto for s in self.secoes)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    titulo: str
    versao: str
    status: str
    vigencia_inicio: str | None
    vigencia_fim: str | None
    area: str
    arquivo: str
    secao: str
    pagina: int | None
    estrategia: str
    texto: str

    def payload(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- leitura dos arquivos

def _str(valor) -> str | None:
    return None if valor in (None, "", "null") else str(valor)


def _documento(meta: dict, arquivo: Path, secoes: list[Secao]) -> Documento:
    return Documento(
        doc_id=str(meta["doc_id"]),
        titulo=str(meta["titulo"]),
        versao=str(meta.get("versao", "")),
        status=str(meta.get("status", "vigente")),
        vigencia_inicio=_str(meta.get("vigencia_inicio")),
        vigencia_fim=_str(meta.get("vigencia_fim")),
        area=str(meta.get("area", "")),
        arquivo=arquivo.name,
        secoes=secoes,
    )


_TITULO_MD = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def secoes_markdown(texto: str) -> list[Secao]:
    """Divide o Markdown nos títulos de nível 2 e 3; o título de nível 1 não entra (já está nos metadados).
    Seções de nível 3 recebem o título de nível 2 na frente: "CAPÍTULO II > Seção I"."""
    secoes: list[Secao] = []
    titulo, linhas, nivel2 = "Apresentação", [], None
    for linha in texto.splitlines():
        m = _TITULO_MD.match(linha)
        if m and len(m.group(1)) >= 2:
            if "".join(linhas).strip():
                secoes.append(Secao(titulo, "\n".join(linhas).strip()))
            if len(m.group(1)) == 2:
                nivel2 = titulo = m.group(2)
            else:  # nível 3 leva o nível 2 junto, para a citação ter contexto
                titulo = f"{nivel2} > {m.group(2)}" if nivel2 else m.group(2)
            linhas = []
        elif m:  # título do documento (#): não entra no texto, já está nos metadados
            continue
        else:
            linhas.append(linha)
    if "".join(linhas).strip():
        secoes.append(Secao(titulo, "\n".join(linhas).strip()))
    return secoes


# Títulos de seção no PDF: "4. Limites diários..." (número, ponto, texto), mas não "4.1. ..."
_TITULO_PDF = re.compile(r"^(\d{1,2})\.\s+(?!\d)([A-ZÁÉÍÓÚÂÊÔÃÕÇ].{2,70})$")


def secoes_pdf(caminho: Path) -> list[Secao]:
    """Extrai o texto página a página e divide nos títulos numerados, guardando a página inicial."""
    secoes: list[Secao] = []
    titulo, linhas, pagina_inicio = "Apresentação", [], 1
    for n_pagina, pagina in enumerate(PdfReader(caminho).pages, start=1):
        for linha in (pagina.extract_text() or "").splitlines():
            linha = linha.strip()
            m = _TITULO_PDF.match(linha)
            if m and not linha.endswith("."):
                if "".join(linhas).strip():
                    secoes.append(Secao(titulo, "\n".join(linhas).strip(), pagina_inicio))
                titulo, linhas, pagina_inicio = linha, [], n_pagina
            elif linha:
                linhas.append(linha)
    if "".join(linhas).strip():
        secoes.append(Secao(titulo, "\n".join(linhas).strip(), pagina_inicio))
    # A primeira "seção" do PDF é o título do documento quebrado em linhas: descarta se não tiver conteúdo real
    return [s for s in secoes if not (s.titulo == "Apresentação" and len(s.texto.split()) < 15)]


def carregar_acervo(pasta: Path | None = None) -> list[Documento]:
    """Lê todos os Markdown (com front matter) e PDFs (com .meta.json ao lado) da pasta do acervo."""
    pasta = pasta or settings.dir_acervo
    documentos = []
    for caminho in sorted(pasta.iterdir()):
        if caminho.suffix == ".md":
            post = frontmatter.load(caminho)
            documentos.append(_documento(post.metadata, caminho, secoes_markdown(post.content)))
        elif caminho.suffix == ".pdf":
            meta_path = caminho.with_suffix(".meta.json")
            if not meta_path.exists():
                raise FileNotFoundError(f"{caminho.name} não tem o arquivo de metadados {meta_path.name}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            documentos.append(_documento(meta, caminho, secoes_pdf(caminho)))
    return documentos


# ---------------------------------------------------------------- chunking

def _janelas(palavras: list[str], tamanho: int, sobreposicao: int) -> list[list[str]]:
    if len(palavras) <= tamanho:
        return [palavras]
    passo = tamanho - sobreposicao
    janelas = []
    for inicio in range(0, len(palavras), passo):
        janelas.append(palavras[inicio:inicio + tamanho])
        if inicio + tamanho >= len(palavras):
            break
    return janelas


def _chunk(doc: Documento, estrategia: str, n: int, secao: str, pagina: int | None, texto: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc.doc_id}-v{doc.versao}-{estrategia}-{n:03d}",
        doc_id=doc.doc_id, titulo=doc.titulo, versao=doc.versao, status=doc.status,
        vigencia_inicio=doc.vigencia_inicio, vigencia_fim=doc.vigencia_fim, area=doc.area,
        arquivo=doc.arquivo, secao=secao, pagina=pagina, estrategia=estrategia, texto=texto,
    )


def chunk_fixo(doc: Documento, tamanho: int = TAMANHO_FIXO, sobreposicao: int = SOBREPOSICAO_FIXO) -> list[Chunk]:
    """Estratégia A: janelas fixas sobre o texto corrido. A seção registrada é a do início da janela."""
    palavras, secao_da_palavra, pagina_da_palavra = [], [], []
    for s in doc.secoes:
        ps = s.texto.split()
        palavras += ps
        secao_da_palavra += [s.titulo] * len(ps)
        pagina_da_palavra += [s.pagina] * len(ps)
    chunks, inicio = [], 0
    for n, janela in enumerate(_janelas(palavras, tamanho, sobreposicao)):
        chunks.append(_chunk(doc, "A", n, secao_da_palavra[inicio], pagina_da_palavra[inicio], " ".join(janela)))
        inicio += tamanho - sobreposicao
    return chunks


def prefixo(doc: Documento, secao: str) -> str:
    versao = f" v{doc.versao}" if doc.versao[:1].isdigit() else ""
    return f"[{doc.doc_id}{versao}] {doc.titulo} > {secao}\n\n"


def chunk_por_secao(doc: Documento, max_palavras: int = MAX_SECAO) -> list[Chunk]:
    """Estratégia B: uma seção por trecho, com prefixo; seções longas viram várias janelas com o mesmo prefixo."""
    chunks = []
    for s in doc.secoes:
        janelas = _janelas(s.texto.split(), max_palavras, SOBREPOSICAO_FIXO)
        for i, janela in enumerate(janelas):
            nome = s.titulo if len(janelas) == 1 else f"{s.titulo} (parte {i + 1}/{len(janelas)})"
            chunks.append(_chunk(doc, "B", len(chunks), nome, s.pagina, prefixo(doc, nome) + " ".join(janela)))
    return chunks


def gerar_chunks(documentos: list[Documento], estrategia: str = "B") -> list[Chunk]:
    funcao = {"A": chunk_fixo, "B": chunk_por_secao}[estrategia]
    return [c for doc in documentos for c in funcao(doc)]


if __name__ == "__main__":
    docs = carregar_acervo()
    print(f"{len(docs)} documentos lidos de {settings.dir_acervo}")
    for estrategia in ("A", "B"):
        chunks = gerar_chunks(docs, estrategia)
        tamanhos = sorted(len(c.texto.split()) for c in chunks)
        print(f"Estratégia {estrategia}: {len(chunks)} trechos | palavras por trecho: "
              f"mín {tamanhos[0]}, mediana {tamanhos[len(tamanhos) // 2]}, máx {tamanhos[-1]}")
