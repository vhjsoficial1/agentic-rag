"""Gera notebooks/01_indexacao_e_busca.ipynb (o notebook é derivado deste script, para revisar em texto).

Uso:  python scripts/montar_notebook_01.py
"""

import json
from pathlib import Path

CELULAS = [
    ("md", """# 01 — Indexação e busca (Agentic RAG, Tema 2)

Este notebook roda no **Google Colab com GPU**. Ele:
1. prepara o ambiente e guarda tudo no seu Google Drive (a sessão gratuita pode cair);
2. baixa a LGPD e indexa o acervo no Qdrant (estratégias A e B) e no Chroma (V1);
3. compara **busca densa × híbrida × híbrida + reranking** em perguntas de exemplo;
4. testa a conexão com o LLM.

**Antes de rodar:** escolha uma GPU T4.
- **Colab no navegador:** menu **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4**. Cadastre as chaves no painel **Secrets** (ícone de chave): `GROQ_API_KEY`, `GEMINI_API_KEY` e, se o repositório for privado, `GITHUB_TOKEN`, com "Acesso ao notebook" ativado.
- **Extensão do Colab no VS Code:** ao conectar o servidor, escolha GPU T4. Os Secrets podem não funcionar pela extensão; nesse caso, o notebook **pede cada chave numa caixa de digitação** (o valor não é salvo no notebook).

Em nenhum dos dois casos as chaves ficam escritas no arquivo, então ele pode ir para o GitHub sem risco.

Rode as células em ordem (Ctrl+Enter). No fim, anote os tempos e o que achou estranho nas buscas."""),
    ("code", """# 1. Confere a GPU (deve aparecer "Tesla T4")
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
    ("code", """# 2. Google Drive: índices e resultados ficam aqui e sobrevivem à queda da sessão.
#    Se o Drive não montar (pode acontecer na extensão do VS Code), usa uma pasta temporária.
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    PASTA = '/content/drive/MyDrive/agentic-rag-tema2'
except Exception as erro:
    PASTA = '/content/dados-tema2'
    print(f'Drive não montado ({erro.__class__.__name__}). ATENÇÃO: os índices somem se a sessão cair.')
os.makedirs(PASTA, exist_ok=True); print('Persistência em', PASTA)"""),
    ("code", """# 3. Código: clona o repositório (ou atualiza, se já existir)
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
token = segredo('GITHUB_TOKEN', obrigatorio=False)   # só precisa se o repositório for privado
url = f'https://{token}@github.com/{REPO}.git' if token else f'https://github.com/{REPO}.git'
if os.path.exists('/content/agentic-rag'):
    !git -C /content/agentic-rag pull -q
else:
    !git clone -q {url} /content/agentic-rag
%cd /content/agentic-rag
!git log --oneline -3"""),
    ("code", """# 4. Dependências (2 a 5 minutos). O torch já vem instalado no Colab.
!pip install -q -r requirements.txt 2>&1 | grep -v -i "warning" | tail -5"""),
    ("code", """# 5. Arquivo .env montado a partir dos Secrets ou da caixa de digitação (nada de chave escrita aqui).
#    O .env fica só no servidor do Colab e está no .gitignore.
import torch
GROQ_API_KEY = segredo('GROQ_API_KEY')
GEMINI_API_KEY = segredo('GEMINI_API_KEY')
env = f\"\"\"LLM_PROVIDER=groq
LLM_MODEL=
GROQ_API_KEY={GROQ_API_KEY}
GEMINI_API_KEY={GEMINI_API_KEY}
JUDGE_PROVIDER=gemini
JUDGE_MODEL=
QDRANT_MODE=local
QDRANT_LOCAL_PATH={PASTA}/qdrant_local
QDRANT_COLLECTION=normas_nordeste
CHROMA_PATH={PASTA}/chroma_db
DEVICE={'cuda' if torch.cuda.is_available() else 'cpu'}
\"\"\"
open('.env', 'w').write(env)
print('DEVICE =', 'cuda' if torch.cuda.is_available() else 'cpu (atenção: GPU não ativada)')
print('Chaves lidas:', {'GROQ': bool(GROQ_API_KEY), 'GEMINI': bool(GEMINI_API_KEY)})"""),
    ("code", """# 6. LGPD do Planalto + testes automáticos do projeto
!python scripts/baixar_lgpd.py
!python -m pytest -q 2>&1 | tail -3"""),
    ("code", """# 7. Ingestão: quantos trechos cada estratégia gera (agora com a LGPD)
import sys; sys.path.insert(0, 'src')
!PYTHONPATH=src python -m agentic_rag.ingest"""),
    ("code", """# 8. Indexação: BGE-M3 na GPU, coleções A e B no Qdrant e V1 no Chroma
import time
from agentic_rag.ingest import carregar_acervo, gerar_chunks
from agentic_rag.index import CodificadorBGEM3, cliente_qdrant, indexar_qdrant, indexar_chroma, nome_colecao

t0 = time.perf_counter(); codificador = CodificadorBGEM3(); print(f'BGE-M3 carregado em {time.perf_counter()-t0:.1f} s')
# O Qdrant local só aceita um cliente por pasta: fecha o anterior se a célula for rodada de novo
if 'client' in globals():
    client.close()
client = cliente_qdrant()
documentos = carregar_acervo()
tempos = {}
for estrategia in ('A', 'B'):
    chunks = gerar_chunks(documentos, estrategia)
    t0 = time.perf_counter()
    densos = indexar_qdrant(chunks, codificador, client, nome_colecao(estrategia))
    tempos[estrategia] = time.perf_counter() - t0
    print(f'Estratégia {estrategia}: {len(chunks)} trechos em {tempos[estrategia]:.1f} s')
    if estrategia == 'B':
        indexar_chroma(chunks, densos); print('Chroma (V1) indexado')"""),
    ("code", """# 9. Busca: carrega o reranker e define uma função para mostrar os resultados
from agentic_rag.retriever import Recuperador, ReranqueadorBGE, busca_chroma
t0 = time.perf_counter(); reranqueador = ReranqueadorBGE(); print(f'Reranker carregado em {time.perf_counter()-t0:.1f} s')
recuperador = Recuperador(client, codificador, reranqueador, 'B')

def mostrar(r, n=3):
    print(f'  [{r.modo}] tempos (ms): {r.tempos_ms}')
    for e in r.evidencias[:n]:
        print(f'    {e.score:.3f}  {e.citacao}')"""),
    ("code", """# 10. Comparação: densa × híbrida × híbrida + reranking (e o Chroma da V1)
import json
PERGUNTAS = [
    'Qual o prazo para pedir reembolso de despesas de viagem?',   # direta (e alvo da injeção na FAQ)
    'O que é a HOE?',                                              # sigla
    'Quantos dias por semana posso trabalhar remoto?',             # versão antiga vs. nova
    'O que diz a NDL-TI-002 sobre senhas?',                        # código de norma
    'Posso vender 10 dias de férias e trabalhar em home office no mesmo mês?',  # composta
    'Qual é o plano odontológico da empresa?',                     # sem resposta
]
registro = []
for p in PERGUNTAS:
    print('\\n' + p)
    resultados = [
        busca_chroma(p, codificador),
        recuperador.buscar(p, modo='densa', rerank=False),
        recuperador.buscar(p, modo='hibrida', rerank=False),
        recuperador.buscar(p, modo='hibrida', rerank=True),
    ]
    for r in resultados:
        mostrar(r)
        registro.append(r.para_log())
json.dump(registro, open(f'{PASTA}/buscas_exemplo.json', 'w'), ensure_ascii=False, indent=2)
print('\\nSalvo em', f'{PASTA}/buscas_exemplo.json')"""),
    ("md", """**O que observar na célula 10:**
- Na pergunta sem resposta (plano odontológico), qual é o maior score do reranker? Ele deve ser **baixo**; é esse número que vai definir o limiar de abstenção.
- Na pergunta de reembolso, o comentário com injeção da FAQ (NDL-TI-003) aparece? Nos testes com codificador falso, ele chegou ao topo.
- Na pergunta de trabalho remoto, só deve aparecer a **v2.0** (a v1.0 é revogada e filtrada).
- A sigla HOE e o código NDL-TI-002 vêm melhor na híbrida do que na densa?"""),
    ("code", """# 11. LLM: lista os modelos do Groq disponíveis na sua conta e faz uma chamada de teste
from groq import Groq
modelos = sorted(m.id for m in Groq(api_key=GROQ_API_KEY).models.list().data)
print('\\n'.join(modelos))"""),
    ("code", """# 12. Escolha um modelo da lista acima (de preferência 70B ou maior) e teste a saída JSON
MODELO = ''   # <- cole aqui o nome escolhido
from pydantic import BaseModel
from agentic_rag.llm import ClienteLLM
class Teste(BaseModel):
    resposta: str
    confianca: float
llm = ClienteLLM(provedor='groq', modelo=MODELO)
obj, chamadas = llm.gerar_json('Você responde em português.', 'Qual a capital da Bahia? Dê confiança de 0 a 1.', Teste)
print(obj, [c.para_log() for c in chamadas])"""),
    ("md", """## Para mandar de volta

Copie e envie:
1. a saída das células **7, 8 e 10** (contagens, tempos e rankings);
2. o modelo escolhido na célula 12 e a latência dele;
3. qualquer erro que aparecer.

Com isso a equipe calibra o limiar de abstenção e segue para a V3 (o grafo)."""),
]


def celula(tipo, fonte):
    base = {"cell_type": "markdown" if tipo == "md" else "code", "metadata": {}, "source": fonte.splitlines(keepends=True)}
    if tipo == "code":
        base.update({"execution_count": None, "outputs": []})
    return base


notebook = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": [celula(t, f) for t, f in CELULAS],
}

destino = Path(__file__).resolve().parents[1] / "notebooks" / "01_indexacao_e_busca.ipynb"
destino.parent.mkdir(exist_ok=True)
destino.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("gerado:", destino)
