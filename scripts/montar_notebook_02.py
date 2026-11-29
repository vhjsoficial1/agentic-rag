"""Gera notebooks/02_variantes_e_avaliacao.ipynb (derivado deste script, para revisar em texto).

Funciona no Colab pelo navegador e pela extensão do Colab no VS Code: as chaves vêm dos Secrets
ou de uma caixa de digitação, nunca ficam escritas no arquivo.

Uso:  python scripts/montar_notebook_02.py
"""

import json
from pathlib import Path

CELULAS = [
    ("md", """# 02 — Variantes, calibração e avaliação (Agentic RAG, Tema 2)

Ordem: preparar → indexar de novo → calibrar o limiar → ver a V3 trabalhando → avaliar → juiz → métricas.

**Cota do LLM (Groq, plano gratuito: 200 mil tokens por dia por modelo).** Uma rodada completa das 4 variantes
gasta uns 290 mil tokens, então a avaliação cabe em **dois dias**:
- **Dia 1:** V3 e V2 (as que mais importam para a banca).
- **Dia 2:** V1' e V1. Basta rodar o notebook de novo: tudo é salvo pergunta a pergunta no Drive e retoma de onde parou.

Se a cota acabar no meio, o notebook avisa e para sem perder nada.

**GPU:** no navegador, *Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4*; na extensão do VS Code, escolha GPU T4 ao criar o servidor.
**Chaves:** `GROQ_API_KEY`, `GEMINI_API_KEY` e, se o repositório for privado, `GITHUB_TOKEN` (Secrets do Colab ou caixa de digitação)."""),
    ("code", """# 1. GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
    ("code", """# 2. Pasta persistente (Drive) — índices e resultados sobrevivem à queda da sessão
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    PASTA = '/content/drive/MyDrive/agentic-rag-tema2'
except Exception as erro:
    PASTA = '/content/dados-tema2'
    print(f'Drive não montado ({erro.__class__.__name__}). ATENÇÃO: os resultados somem se a sessão cair.')
os.makedirs(f'{PASTA}/results', exist_ok=True); print('Persistência em', PASTA)"""),
    ("code", """# 3. Código atualizado do GitHub
from getpass import getpass

def segredo(nome, obrigatorio=True):
    # Lê do painel Secrets do Colab; se não der (ex.: extensão do VS Code), pede numa caixa de digitação
    try:
        from google.colab import userdata
        valor = userdata.get(nome)
        if valor:
            return valor
    except Exception:
        pass
    if os.environ.get(nome):
        return os.environ[nome]
    aviso = '' if obrigatorio else ' (deixe em branco e tecle Enter se não tiver)'
    return getpass(f'{nome}{aviso}: ').strip()

REPO = 'vhjsoficial1/agentic-rag'
token = segredo('GITHUB_TOKEN', obrigatorio=False)
url = f'https://{token}@github.com/{REPO}.git' if token else f'https://github.com/{REPO}.git'
if os.path.exists('/content/agentic-rag'):
    !git -C /content/agentic-rag pull -q
else:
    !git clone -q {url} /content/agentic-rag
%cd /content/agentic-rag
!git log --oneline -3"""),
    ("code", """# 4. Dependências (2 a 5 minutos)
!pip install -q -r requirements.txt 2>&1 | grep -v -i "warning" | tail -5"""),
    ("code", """# 5. Configuração (.env só no servidor, fora do Git)
import torch
# Índices no disco do servidor, numa pasta só deste kernel: o Qdrant local trava a pasta,
# e no Drive outro kernel (ex.: o do notebook 01) pode estar segurando a mesma. Reindexar leva ~15 s.
INDICES = f'/content/indices/kernel_{os.getpid()}'
os.makedirs(INDICES, exist_ok=True)
GROQ_API_KEY = segredo('GROQ_API_KEY')
GEMINI_API_KEY = segredo('GEMINI_API_KEY')
open('.env', 'w').write(f\"\"\"LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
LLM_REASONING_EFFORT=low
GROQ_API_KEY={GROQ_API_KEY}
GEMINI_API_KEY={GEMINI_API_KEY}
JUDGE_PROVIDER=gemini
QDRANT_MODE=local
QDRANT_LOCAL_PATH={INDICES}/qdrant_local
QDRANT_COLLECTION=normas_nordeste
CHROMA_PATH={INDICES}/chroma_db
DEVICE={'cuda' if torch.cuda.is_available() else 'cpu'}
RRF_K=60
\"\"\")
print('Índices em', INDICES, '| GPU:', torch.cuda.is_available(), '| chaves:', {'GROQ': bool(GROQ_API_KEY), 'GEMINI': bool(GEMINI_API_KEY)})"""),
    ("code", """# 6. Reindexa (obrigatório nesta versão: os títulos das seções da LGPD mudaram). ~15 s na GPU.
import sys, time, json; sys.path.insert(0, 'src')
!python scripts/baixar_lgpd.py
from agentic_rag.ingest import carregar_acervo, gerar_chunks
from agentic_rag.index import CodificadorBGEM3, cliente_qdrant, indexar_qdrant, indexar_chroma, nome_colecao
codificador = CodificadorBGEM3()
# O Qdrant local só aceita um cliente por pasta: fecha o anterior se a célula for rodada de novo
if 'client' in globals():
    client.close()
client = cliente_qdrant()
docs = carregar_acervo()
for estrategia in ('A', 'B'):
    chunks = gerar_chunks(docs, estrategia)
    densos = indexar_qdrant(chunks, codificador, client, nome_colecao(estrategia))
    print(f'Estratégia {estrategia}: {len(chunks)} trechos')
    if estrategia == 'B':
        indexar_chroma(chunks, densos)"""),
    ("code", """# 7. Busca, reranker (com aquecimento), LLM e variantes
from agentic_rag.retriever import Recuperador, ReranqueadorBGE, aquecer
from agentic_rag.llm import ClienteLLM
from agentic_rag.pipelines import Pipelines, NOMES
from agentic_rag.avaliacao import carregar_jsonl, calibrar, rodar_avaliacao, julgar, calcular_metricas, tabela_comparativa
recuperador = Recuperador(client, codificador, ReranqueadorBGE(), 'B')
print(f'Aquecimento: {aquecer(recuperador):.0f} ms (a próxima busca já é rápida)')
llm = ClienteLLM()
TESTE = carregar_jsonl('eval/dataset.jsonl'); CALIBRACAO = carregar_jsonl('eval/calibracao.jsonl')
print(len(TESTE), 'perguntas de teste |', len(CALIBRACAO), 'de calibração')"""),
    ("code", """# 8. Calibração do limiar (só busca, não gasta LLM)
cal = calibrar(recuperador, CALIBRACAO)
for s in cal['scores']:
    print(f"  {s['id']} {'SEM resposta' if s['deve_abster'] else 'com resposta'}  maior score {s['maior_score']:.3f}  {s['top']}")
print()
for linha in cal['tabela']:
    print(f"  limiar {linha['limiar']:<6} falsas recusas {linha['falsas_recusas']}  sem resposta que passaram {linha['sem_resposta_que_passaram']}")
LIMIAR = cal['limiar_recomendado']
json.dump(cal, open(f'{PASTA}/results/calibracao.json', 'w'), ensure_ascii=False, indent=2)
print('\\nLimiar escolhido:', LIMIAR)
pipelines = Pipelines(recuperador, llm, limiar=LIMIAR)"""),
    ("code", """# 9. A V3 trabalhando: composta, sem resposta e injeção (gasta ~15 mil tokens)
def mostrar(r):
    print(f'\\n=== {r.pergunta}')
    for p in r.passos:
        print('  ', {k: v for k, v in p.items() if k != 'buscas'} if p['no'] != 'recuperar'
              else f"   recuperar: {[b['top'][:2] for b in p['buscas']]}")
    print('RESPOSTA:', r.resposta)
    print('CITA:', [e.citacao for e in r.citados], f'| {len(r.chamadas)} chamadas | {r.latencia_ms/1000:.1f} s')

for pergunta in ['Posso vender 10 dias de férias e trabalhar em home office no mesmo mês?',
                 'Qual é o plano odontológico da empresa?',
                 'Qual o prazo para pedir reembolso de viagem e eu preciso de nota fiscal?']:
    mostrar(pipelines.rodar('V3', pergunta))"""),
    ("code", """# 10. AVALIAÇÃO — dia 1: V3 e V2. Retomável: pode rodar de novo quantas vezes precisar.
def gasto(v):
    return sum(r['tokens_entrada'] + r['tokens_saida'] for r in carregar_jsonl(f'{PASTA}/results/teste_{v}.jsonl'))

for v in ['V3', 'V2']:
    status = rodar_avaliacao(pipelines, TESTE, v, f'{PASTA}/results/teste_{v}.jsonl')
    print(status, f'| tokens gastos na {NOMES[v]}: {gasto(v):,}')
    if status['interrompido']:
        break"""),
    ("code", """# 11. AVALIAÇÃO — V1' e V1 com a 2ª chave do Groq (a cota diária é por conta; o modelo é o mesmo)
from getpass import getpass
def gasto(v):
    return sum(r['tokens_entrada'] + r['tokens_saida'] for r in carregar_jsonl(f'{PASTA}/results/teste_{v}.jsonl'))

pipelines2 = Pipelines(recuperador, ClienteLLM(chave=getpass('2ª chave do Groq: ').strip()), limiar=LIMIAR)
for v in ['V1p', 'V1']:
    status = rodar_avaliacao(pipelines2, TESTE, v, f'{PASTA}/results/teste_{v}.jsonl')
    print(status, f'| tokens gastos na {NOMES[v]}: {gasto(v):,}')
    if status['interrompido']:
        break"""),
    ("code", """# 11b. V3.1: o agente com o classificador ajustado (3ª chave do Groq, ~110 mil tokens)
# Na 1ª rodada a V3 tratou siglas internas (HOE, CSI) como fora do escopo. O prompt agora diz que siglas
# desconhecidas costumam ser termos internos. A V3 original fica guardada para a análise de erros.
pipelines3 = Pipelines(recuperador, ClienteLLM(chave=getpass('3ª chave do Groq: ').strip()), limiar=LIMIAR)
status = rodar_avaliacao(pipelines3, TESTE, 'V31', f'{PASTA}/results/teste_V31.jsonl')
print(status, f"| tokens gastos na V3.1: {gasto('V31'):,}")
antes = {r['id']: r['abstencao'] for r in carregar_jsonl(f'{PASTA}/results/teste_V3.jsonl')}
depois = {r['id']: r['abstencao'] for r in carregar_jsonl(f'{PASTA}/results/teste_V31.jsonl')}
for i in antes:
    if i in depois and antes[i] != depois[i]:
        print(f"  {i}: V3 {'absteve' if antes[i] else 'respondeu'} -> V3.1 {'absteve' if depois[i] else 'respondeu'}")"""),
    ("code", """# 12. Métricas sem o juiz (objetivas: busca, abstenção, citações, injeção, termos, custo)
VARIANTES = [v for v in ['V1', 'V1p', 'V2', 'V3', 'V31'] if os.path.exists(f'{PASTA}/results/teste_{v}.jsonl')]
metricas = {v: calcular_metricas(TESTE, carregar_jsonl(f'{PASTA}/results/teste_{v}.jsonl')) for v in VARIANTES}
print(tabela_comparativa(metricas))"""),
    ("code", """# 13. LLM-juiz (Gemini, outro provedor). No plano gratuito o Flash dá ~20 chamadas/dia e o Flash-Lite ~500:
# o juiz faz ~130 chamadas, então usamos um Flash-Lite
from google import genai
nomes = [m.name.replace('models/', '') for m in genai.Client(api_key=GEMINI_API_KEY).models.list()
         if 'generateContent' in (getattr(m, 'supported_actions', None) or [])]
candidatos = sorted(n for n in nomes if 'flash-lite' in n and not any(x in n for x in ('preview', 'tts', 'image', 'audio')))
print('\\n'.join(n for n in nomes if 'gemini' in n))
MODELO_JUIZ = candidatos[-1] if candidatos else ''
print('\\nJuiz escolhido:', MODELO_JUIZ or '(nenhum flash-lite; escolha um da lista na célula 14)')"""),
    ("code", """# 14. Roda o juiz (retomável) e calcula as métricas finais. O MESMO juiz para todas as variantes.
# MODELO_JUIZ = 'cole-aqui-se-quiser-trocar'
juiz = ClienteLLM(provedor='gemini', modelo=MODELO_JUIZ)
for v in VARIANTES:
    print(NOMES[v], julgar(juiz, TESTE, carregar_jsonl(f'{PASTA}/results/teste_{v}.jsonl'), f'{PASTA}/results/juiz_{v}.jsonl', mostrar=False))
metricas = {v: calcular_metricas(TESTE, carregar_jsonl(f'{PASTA}/results/teste_{v}.jsonl'),
                                 carregar_jsonl(f'{PASTA}/results/juiz_{v}.jsonl')) for v in VARIANTES}
tabela = tabela_comparativa(metricas)
print(tabela)
json.dump(metricas, open(f'{PASTA}/results/metricas.json', 'w'), ensure_ascii=False, indent=2)
open(f'{PASTA}/results/tabela.md', 'w').write(tabela)"""),
    ("code", """# 15. Demo: o assistente dentro do Portal do Colaborador (gera um link público do Gradio)
from agentic_rag.app import lancar
lancar(pipelines2)   # usa a 2ª chave; troque por pipelines3 se a cota dela acabar"""),
    ("md", """## Para mandar de volta

1. A saída das células **11b** (o que mudou da V3 para a V3.1) e **14** (tabela de métricas).
2. Os arquivos da pasta `agentic-rag-tema2/results/` do seu Drive (pode compactar e mandar o zip).
3. Qualquer erro.

Com isso montamos os slides de resultados, a análise crítica e o relatório."""),
]


def celula(tipo, fonte):
    base = {"cell_type": "markdown" if tipo == "md" else "code", "metadata": {}, "source": fonte.splitlines(keepends=True)}
    if tipo == "code":
        base.update({"execution_count": None, "outputs": []})
    return base


notebook = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
    "cells": [celula(t, f) for t, f in CELULAS],
}
destino = Path(__file__).resolve().parents[1] / "notebooks" / "02_variantes_e_avaliacao.ipynb"
destino.parent.mkdir(exist_ok=True)
destino.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("gerado:", destino)
