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

O diagrama completo está no plano de projeto e no slide 11 da apresentação. O próprio LangGraph também desenha o grafo da V3: `AgenteRAG(...).desenho_mermaid()`.

## Tecnologias

O sistema tem quatro camadas. Não há banco relacional nem servidor web próprio: o "banco" é o índice vetorial gerado a partir do acervo.

### Frontend

| Tecnologia | Papel | Por que essa |
|---|---|---|
| **Gradio 6** | Chat da demo, com painel de evidências (trechos, scores, documento) e os passos do grafo | Roda dentro do Google Colab e gera um link público com uma linha de código. O Streamlit, plano original, precisaria de um túnel externo, mais um ponto de falha na apresentação |

### Backend (Python 3.11+)

| Tecnologia | Papel | Por que essa |
|---|---|---|
| **LangGraph** | Orquestra o workflow agentic (V3): nós, arestas condicionais e estado compartilhado | Cada decisão fica explícita no grafo, o que facilita depurar e explicar. Alternativa avaliada: LlamaIndex, mais forte em ingestão |
| **LangChain Core** | Interfaces comuns de mensagens e prompts usadas pelo LangGraph | Dependência do LangGraph |
| **FlagEmbedding** | Executa o BGE-M3 (embeddings) e o bge-reranker-v2-m3 (reranking) | Biblioteca oficial dos modelos BGE; gera vetor denso e pesos esparsos na mesma chamada |
| **SDKs Groq e Google GenAI** | Chamam o LLM gerador e o LLM-juiz | Planos gratuitos; dois provedores para o juiz ser diferente do gerador |
| **pypdf + python-frontmatter** | Ingestão: texto dos PDFs e metadados dos Markdown | Leves e sem dependências nativas |
| **pydantic** | Valida o JSON devolvido pelos nós de decisão | Se o LLM devolver um formato inválido, o erro aparece no nó certo |

### Dados

| Componente | O que é | Onde fica |
|---|---|---|
| **Acervo** | Os documentos originais: 13 normas fictícias (Markdown e 1 PDF) e a LGPD | `data/raw/` |
| **Qdrant** (banco vetorial) | Guarda cada trecho do acervo com seu vetor denso, seus pesos esparsos e os metadados (código, seção, versão, vigência). É nele que a busca acontece | Modo local (arquivo no disco do Colab, recriado a cada sessão em ~15 s) ou servidor via Docker |
| **Chroma** | Banco vetorial simples, usado só no baseline V1 | Arquivo local |
| **Gabarito** | Perguntas de teste e de calibração com resposta esperada | `eval/*.jsonl` |
| **Logs** | Um JSON por execução: consultas, trechos, scores, decisões, latência e tokens | `logs/` e `eval/results/` |

O acervo é a **fonte**; o Qdrant é um **derivado** dele. Se uma norma mudar, editamos o arquivo em `data/raw/` e reindexamos.

### Modelos de Machine Learning

| Modelo | Tarefa | Onde roda |
|---|---|---|
| `BAAI/bge-m3` | Embeddings densos (1.024 dimensões) e esparsos, multilíngue | GPU do Colab (ou CPU) |
| `BAAI/bge-reranker-v2-m3` | Reranking com cross-encoder | GPU do Colab (ou CPU) |
| LLM via Groq ou Gemini | Classificar, decompor, avaliar suficiência, reformular, gerar e verificar | API externa |
| LLM local pequeno via Ollama | Plano B sem internet | Máquina da equipe |

Nenhum modelo é treinado: usamos modelos pré-treinados e o trabalho de ML está em combiná-los, calibrar o limiar de abstenção e avaliar. Detalhes em `docs/estudo/`.

### Infraestrutura

| Item | Uso |
|---|---|
| **Google Colab (GPU T4)** | Indexação, avaliação e demo. Os resultados da avaliação ficam no Google Drive, porque a sessão gratuita pode cair |
| **Docker** (opcional) | Qdrant em modo servidor (`docker-compose.yml`), para quem rodar fora do Colab |
| **GitHub** | Versionamento do código e das evidências |

## Estrutura

```
data/raw/          acervo: 13 normas (Markdown e 1 PDF) + LGPD (baixada por script)
data/fontes_pdf/   fonte em Markdown dos PDFs gerados
src/agentic_rag/   código: ingest, index, retriever, llm, agent, app, config
notebooks/         notebooks do Google Colab (gerados por scripts/montar_notebook_*.py)
eval/              gabarito (45 de teste + 10 de calibração), montar_gabarito.py, run_eval.py
docs/acervo.md     mapa do acervo, armadilhas e temas ausentes
docs/estudo/       material de estudo para a arguição
scripts/           gerar PDFs e baixar a LGPD
tests/             testes automáticos
```

## Como executar

### No Google Colab (recomendado)

Funciona pelo navegador ou pela extensão do Colab no VS Code (as chaves vêm dos Secrets ou de uma caixa de digitação; nunca ficam no arquivo). Ative a GPU T4.

| Notebook | O que faz |
|---|---|
| `01_indexacao_e_busca.ipynb` | Indexa e compara busca densa × híbrida × híbrida + reranking |
| `02_variantes_e_avaliacao.ipynb` | Reindexa, calibra o limiar, mostra a V3 passo a passo, avalia as 4 variantes, roda o juiz e gera a tabela de métricas |

Os resultados ficam no Google Drive; os índices são recriados no disco do Colab a cada sessão (o Qdrant local trava a pasta, e no Drive outro kernel aberto podia segurá-la). A avaliação é retomável. A cota gratuita do Groq (200 mil tokens/dia por conta) não cabe numa rodada completa, então cada parte usou a chave de um integrante: V3 e V2 na 1ª, V1' e V1 na 2ª, V3.1 na 3ª. O juiz é um Gemini Flash-Lite (o Flash gratuito permite só ~20 chamadas/dia).

A célula 15 abre a demo: o assistente dentro do **PDC — Portal do Colaborador** (intranet fictícia da empresa), com o painel de evidências e os passos do agente.

### Localmente

```bash
# 1. Ambiente
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configuração: copie e preencha com suas chaves (nunca versionar o .env)
cp .env.example .env

# 3. Banco vetorial: no Colab, deixe QDRANT_MODE=local no .env (sem Docker).
#    Fora do Colab, opcionalmente, suba o servidor:
docker compose up -d

# 4. Acervo
python scripts/gerar_pdfs.py
python scripts/baixar_lgpd.py

# 5. Testes (usam codificador e reranker falsos; não baixam modelos)
pytest -q

# 6. Indexar com os modelos reais (baixa ~4 GB na primeira vez)
PYTHONPATH=src python -m agentic_rag.index --estrategia todas --chroma

# 7. Calibrar, avaliar e calcular métricas (retomável)
PYTHONPATH=src python eval/run_eval.py calibrar
PYTHONPATH=src python eval/run_eval.py rodar --variantes V3 V2 --limiar 0.02
PYTHONPATH=src python eval/run_eval.py metricas
```

## Status

| Data | Entrega | Status |
|---|---|---|
| 23/11 | Estrutura do repositório e acervo | concluído |
| 24/11 | Ingestão, indexação, busca, cliente de LLM, notebook 01 | código em 27/11; rodado no Colab em 28/11 |
| 25/11 | V1 e V1', gabarito (45 perguntas + 10 de calibração) | concluído em 28/11 |
| 26/11 | V2 e grafo da V3 (LangGraph) | concluído em 28/11 |
| 27/11 | Logs, calibração do limiar, interface | calibração rodada em 29/11 (limiar 0,02); interface PDC em 29/11 |
| 28/11 | Avaliação | V3 e V2 em 29/11; V1', V1, V3.1 e LLM-juiz em 29/11 |
| 29/11 | Resultados nos slides, relatório técnico, README final | entrega até 23:59 |
| 02/12 | Apresentação (25 min, com demo) | — |

### Primeira rodada (29/11, sem o juiz)

| | V2 | V3 |
|---|---|---|
| Respondeu quando devia (27 perguntas) | 27 | 24 |
| Absteve quando devia (18 perguntas) | 18 | 18 |
| Tokens | 29.350 | 107.735 |
| Latência média | 3,7 s | 14,1 s |

As 3 falsas recusas da V3: duas perguntas com siglas internas (HOE, CSI) que o classificador mandou para "fora do escopo", e uma composta sobre hora extra. O ajuste do classificador gerou a **V3.1**; a V3 original continua nos resultados para a análise de erros. A tabela final, com o juiz, está em `results/tabela.md` (Drive) e no relatório.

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
