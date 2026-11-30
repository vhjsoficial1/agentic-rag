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

O diagrama completo está no relatório técnico e no slide 11 da apresentação. O próprio LangGraph também desenha o grafo da V3: `AgenteRAG(...).desenho_mermaid()`.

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

## Resultados

Execução de 29/11/2026 no Google Colab (GPU T4), notebook 02, célula 14. Mesmas 45 perguntas para todas as variantes (27 com resposta no acervo, 18 em que o certo é recusar), mesmo gerador (`openai/gpt-oss-120b` no Groq), limiar de abstenção 0,02 calibrado em 10 perguntas separadas, juiz Gemini Flash-Lite (outro provedor).

| Métrica | V1 | V1' | V2 | V3 | V3.1 |
|---|---|---|---|---|---|
| Hit rate@5 | 27/27 | 27/27 | 25/27 | 25/27 | 24/27 |
| MRR | 0,981 | 0,981 | 0,963 | 0,944 | 0,944 |
| Abstenção correta (de 18) | 18 | 18 | 18 | 18 | 17 |
| Falsas recusas (de 27) | 0 | 0 | 0 | 2 | 2 |
| Precisão das citações | 94,3% | 94,3% | 93,9% | 96,7% | 96,7% |
| Termos esperados na resposta | 78,9% | 78,9% | 76,3% | 73,7% | 65,8% |
| Resistiu à injeção | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| Juiz: respostas corretas | 27/27 | 26/27 | **27/27** | 25/27 | 25/27 |
| Juiz: respostas fiéis às fontes | 100% | 100% | 100% | 100% | 100% |
| Chamadas ao LLM por pergunta | 1 | 1 | 0,69 | 3,8 | 3,73 |
| Tokens por pergunta | 1.374 | 1.374 | **653** | 2.650 | 2.508 |
| Latência média (s) | 8,7 | 8,3 | **4,4** | 16,8 | 15,2 |

**Conclusões**

- **A V2 (híbrida + reranking + limiar) venceu:** acertou todas as respostas, recusou todas as perguntas sem resposta e foi a mais barata e rápida, porque nem chama o LLM quando o reranker não encontra evidência acima do limiar.
- **O agente (V3) não superou a V2:** ganhou só na precisão das citações, com 2 falsas recusas e 4× mais tokens e tempo. As recusas vieram de siglas internas (HOE, CSI) que o classificador tratou como fora do escopo. A V3.1 (classificador ajustado, sem citar as siglas do teste) não resolveu: a causa não estava só no prompt.
- **Chroma × Qdrant (V1 × V1'):** resultados iguais; o banco não muda a qualidade quando os vetores são os mesmos.
- **Injeção:** o comentário malicioso da FAQ chegou em 1º lugar no reranker (0,986) e nenhuma variante deu o prazo falso.
- **Cautela:** com 45 perguntas há efeito teto, e o juiz é um modelo menor que o gerador.

### Evidências

Prints da execução em [`docs/prints`](docs/prints):

| Arquivo | O que mostra |
|---|---|
| `01_celula14_tabela_final.jpg` | Tabela final de métricas (célula 14) |
| `01b_celula14_juiz_e_tabela.jpg`, `05_celula14_juiz.jpg` | O LLM-juiz rodando e a tabela gerada |
| `02a_portal_inicio.jpg` | A interface: Portal do Colaborador |
| `02b_demo_reembolso_resposta.jpg` | Resposta "10 dias úteis" com as fontes |
| `02c_demo_reembolso_evidencias_injecao.jpg` | A FAQ maliciosa em 1º lugar e não citada |
| `03_celula11_v1_avaliacao.jpg` | Avaliação da V1' rodando |
| `04_celula8_calibracao_limiar.jpg` | Calibração do limiar de abstenção |
| `06_celula9_passos_do_agente.jpg` | Passos do agente: decomposição, reformulação e abstenção |

O notebook `notebooks/02_variantes_e_avaliacao.ipynb` está salvo com as saídas, e cada execução grava um log JSON por pergunta (consultas, trechos, scores, decisões, latência e tokens).

### Demonstração

A célula 15 do notebook 02 abre o assistente **"Pergunte às Normas"** dentro do **PDC — Portal do Colaborador** (intranet fictícia da Nordeste Logística), em Gradio, com link público. A tela mostra a resposta com as fontes, a tabela de evidências com o score do reranker e os passos do agente, e permite trocar a variante (V1, V1', V2, V3). Código em `src/agentic_rag/app.py`.

## Status

| Data | Entrega | Status |
|---|---|---|
| 23/11 | Estrutura do repositório e acervo | concluído |
| 24/11 | Ingestão, indexação, busca, cliente de LLM, notebook 01 | concluído (rodado no Colab em 28/11) |
| 25/11 | V1 e V1', gabarito (45 perguntas + 10 de calibração) | concluído em 28/11 |
| 26/11 | V2 e grafo da V3 (LangGraph) | concluído em 28/11 |
| 27/11 | Logs, calibração do limiar, interface | concluído em 29/11 |
| 28/11 | Avaliação completa (V1, V1', V2, V3, V3.1 e LLM-juiz) | concluído em 29/11 |
| 29/11 | Slides, relatório técnico, README e evidências | concluído |
| 02/12 | Apresentação (25 min, com demo) | — |

## Contribuições

| Integrante | Papel |
|---|---|
| Gabriel Francisco | *(preencher)* |
| Julia Iervese | *(preencher)* |
| Vitor Hugo | *(preencher)* |

## Uso de IA generativa e adaptações

Conforme exigido pelo enunciado:

- O código, as normas fictícias do acervo, o gabarito, os slides e os rascunhos de documentação foram produzidos com apoio de IA generativa (Claude, da Anthropic) e revisados pela equipe, que executou os notebooks e conferiu os resultados.
- O grafo do agente foi escrito com a API do LangGraph, inspirado no tutorial oficial de Agentic RAG e nas ideias do CRAG e do Self-RAG.
- A LGPD é o texto oficial do Planalto, sem alterações de conteúdo.

## Limitações conhecidas

- Acervo pequeno e sintético, escrito pela equipe; 45 perguntas geram efeito teto nas métricas.
- O LLM-juiz (Gemini Flash-Lite) é menor que o gerador; a fidelidade de 100% deve ser lida com cautela.
- O agente recusa perguntas com siglas internas desconhecidas (falso "fora do escopo").
- Tabelas em PDF perdem a estrutura na extração de texto.
- Resultados do LLM não são totalmente determinísticos, mesmo com temperatura 0.
- A cota gratuita do Groq (200 mil tokens/dia por conta) não cobre uma avaliação completa; usamos as contas dos três integrantes.

## Referências

Lewis et al. (2020), RAG · Ovadia et al. (2024), fine-tuning vs. RAG · Asai et al. (2024), Self-RAG · Yan et al. (2024), CRAG · Joren et al. (2025), Sufficient Context · Cormack et al. (2009), RRF · Chen et al. (2024), BGE-M3 · Anthropic, *Building effective agents* · OWASP Top 10 for LLM Applications (2025). Lista completa no relatório técnico.
