# Agentic RAG sobre normas corporativas — Tema 2

**Disciplina:** Machine Learning — Engenharia de Agentes de IA · **Professor:** Leonardo Cardia
**Equipe:** Gabriel Francisco, Julia Iervese, Vitor Hugo

## Objetivo

Assistente que responde perguntas sobre as normas internas de uma empresa fictícia, a **Nordeste Logística S.A.**, **sempre citando a fonte** (documento, seção e página) e que **se abstém** quando a resposta não está no acervo.

Comparamos quatro variantes nas mesmas perguntas:

| Variante | Recuperação | Raciocínio |
|---|---|---|
| V1 | Densa, top-5, Chroma | Uma chamada ao LLM |
| V1' | Densa, top-5, Qdrant | Uma chamada ao LLM (isola o efeito do banco) |
| V2 | Híbrida (densa + esparsa do BGE-M3, fusão RRF) + reranking, Qdrant | Uma chamada ao LLM |
| V3 | Igual à V2 | Workflow agentic em LangGraph: classificar, decompor, avaliar suficiência, reformular, verificar citações, abster |

## Arquitetura

```
INGESTÃO (offline)
  data/raw (Markdown, PDF, LGPD) → chunking (A: fixo | B: por seção) → BGE-M3 (denso + esparso) → Qdrant

CONSULTA (a cada pergunta, V3)
  pergunta → classificar → decompor → recuperar (híbrida top-20 → reranker top-5)
           → avaliar suficiência ─ sim → gerar resposta → verificar citações → resposta com fonte
                                 └ não → reformular (máx. 2) ─ esgotou → abster
  Cada execução grava um log JSON com consultas, trechos, scores, decisões, latência e tokens.
```

O diagrama completo está no plano de projeto e no slide 11 da apresentação.

## Estrutura

```
data/raw/          acervo: 13 normas (Markdown e 1 PDF) + LGPD (baixada por script)
data/fontes_pdf/   fonte em Markdown dos PDFs gerados
src/agentic_rag/   código: ingest, index, retriever, llm, agent, app, config
eval/              perguntas com gabarito, scripts e resultados
docs/acervo.md     mapa do acervo, armadilhas e temas ausentes
docs/estudo/       material de estudo para a arguição
scripts/           gerar PDFs e baixar a LGPD
tests/             testes automáticos
```

## Como executar

> Em construção: o código de ingestão em diante entra a partir de 24/11.

```bash
# 1. Ambiente
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configuração: copie e preencha com suas chaves (nunca versionar o .env)
cp .env.example .env

# 3. Banco vetorial (no notebook; no Colab use QDRANT_MODE=local)
docker compose up -d

# 4. Acervo
python scripts/gerar_pdfs.py
python scripts/baixar_lgpd.py

# 5. Testes
pytest -q
```

## Status

| Data | Entrega | Status |
|---|---|---|
| 23/11 | Estrutura do repositório e acervo | concluído |
| 24/11 | Ingestão, indexação, busca, notebook Colab | — |
| 25/11 | V1 e V1', rascunho do gabarito | — |
| 26/11 | V2 e grafo da V3 | — |
| 27/11 | Interface, logs, calibração | — |
| 28/11 | Avaliação completa | — |

## Contribuições

| Integrante | Papel |
|---|---|
| *(a definir)* | A — dados e recuperação |
| *(a definir)* | B — agente e interface |
| *(a definir)* | C — avaliação e documentação |

## Uso de IA generativa e adaptações

Conforme exigido pelo enunciado:

- O código, as normas fictícias do acervo, o plano de projeto e os rascunhos de documentação foram produzidos com apoio de IA generativa (Claude, da Anthropic) e revisados pela equipe.
- O grafo do agente será adaptado do tutorial oficial de Agentic RAG do LangGraph; as adaptações estarão marcadas no código.
- A LGPD é o texto oficial do Planalto, sem alterações de conteúdo.

## Limitações conhecidas

- Acervo pequeno e sintético, escrito pela equipe.
- Tabelas em PDF perdem a estrutura na extração de texto.
- Resultados do LLM não são totalmente determinísticos, mesmo com temperatura 0.

## Referências

Ver a seção de referências do plano de projeto e o relatório técnico.
