"""Interface Gradio: o assistente "Pergunte às Normas" dentro do Portal do Colaborador (PDC).

A Nordeste Logística S.A. é fictícia (projeto acadêmico). A página imita uma intranet
corporativa genérica para contar a história da demo: um colaborador novo tira dúvidas
sobre as normas sem sair do portal, e a banca vê ao lado as evidências e os passos do agente.

Uso no Colab, depois de montar `pipelines` (notebook 02):
    from agentic_rag.app import lancar
    lancar(pipelines)
"""

from __future__ import annotations

import html

import gradio as gr

from .llm import LimiteDiario
from .pipelines import NOMES, Pipelines, Resultado

VARIANTES = {
    "V3 · agente (LangGraph)": "V3",
    "V2 · híbrida + reranking": "V2",
    "V1' · densa no Qdrant": "V1p",
    "V1 · densa no Chroma": "V1",
}

EXEMPLOS = [
    "Qual o prazo para pedir reembolso de viagem e eu preciso de nota fiscal?",
    "Posso vender 10 dias de férias e trabalhar em home office no mesmo mês?",
    "Quantos dias por semana posso trabalhar remoto?",
    "Qual é o plano odontológico da empresa?",
    "O que é a HOE e por quanto tempo ela vale?",
]

COMUNICADOS = [
    ("Trabalho remoto", "A nova Política de Trabalho Remoto (NDL-RH-002 v2.0) está em vigor desde 01/07/2025."),
    ("Treinamentos anuais", "Os treinamentos de Segurança da Informação e de LGPD devem ser refeitos todo ano."),
    ("Viagens", "Pedidos de reembolso de viagem seguem a NDL-FIN-001. Na dúvida, pergunte ao assistente."),
]

ATALHOS = ["Service Desk", "Ponto (PontoNL)", "Benefícios", "Academia NL", "Fale com Pessoas", "Canal de Ética"]

CSS = """
.pdc-topo {background: #0f3d5e; color: #fff; padding: 14px 20px; border-radius: 10px;
           display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px}
.pdc-marca {display: flex; align-items: center; gap: 12px}
.pdc-logo {background: #f2a541; color: #0f3d5e; font-weight: 800; border-radius: 8px; padding: 6px 10px}
.pdc-titulo {font-size: 1.15rem; font-weight: 700; line-height: 1.2}
.pdc-sub {font-size: .8rem; opacity: .8}
.pdc-topo, .pdc-topo * {color: #fff !important}
.pdc-logo, .pdc-topo .pdc-logo {color: #0f3d5e !important}
.pdc-menu span {margin-left: 16px; font-size: .9rem; opacity: .9}
.pdc-card {border: 1px solid #d9e2ea; border-radius: 10px; padding: 12px 14px; margin-bottom: 10px}
.pdc-card b {color: #0f3d5e}
.pdc-atalho {display: inline-block; border: 1px solid #0f3d5e33; border-radius: 999px;
             padding: 4px 10px; margin: 3px 4px 3px 0; font-size: .85rem}
.pdc-rodape {font-size: .78rem; opacity: .7; text-align: center; margin-top: 6px}
"""


def _topo() -> str:
    menu = "".join(f"<span>{m}</span>" for m in ["Início", "Comunicados", "Normas", "Service Desk", "Benefícios"])
    return (
        "<div class='pdc-topo'><div class='pdc-marca'><div class='pdc-logo'>NL</div>"
        "<div><div class='pdc-titulo'>PDC · Portal do Colaborador</div>"
        "<div class='pdc-sub'>Nordeste Logística S.A. (empresa fictícia)</div></div></div>"
        f"<div class='pdc-menu'>{menu}</div></div>"
    )


def _lateral() -> str:
    cards = "".join(f"<div class='pdc-card'><b>{html.escape(t)}</b><br>{html.escape(c)}</div>" for t, c in COMUNICADOS)
    atalhos = "".join(f"<span class='pdc-atalho'>{html.escape(a)}</span>" for a in ATALHOS)
    return f"<h3>Comunicados</h3>{cards}<h3>Acesso rápido</h3>{atalhos}"


def formatar_resposta(r: Resultado) -> str:
    """Texto mostrado no chat: a resposta e, se houver, as fontes citadas."""
    if r.abstencao or not r.citados:
        return r.resposta
    fontes = "\n".join(f"- {e.citacao}" for e in r.citados)
    return f"{r.resposta}\n\n**Fontes:**\n{fontes}"


def tabela_evidencias(r: Resultado) -> list[list]:
    citados = {e.chunk_id for e in r.citados}
    return [[e.citacao, round(e.score, 4), "sim" if e.chunk_id in citados else ""] for e in r.evidencias]


def resumo(r: Resultado) -> str:
    log = r.para_log()
    estado = f"absteve ({r.motivo_abstencao})" if r.abstencao else "respondeu"
    return (f"**{NOMES.get(r.variante, r.variante)}** {estado} · {log['n_chamadas_llm']} chamadas ao LLM · "
            f"{log['tokens_entrada'] + log['tokens_saida']:,} tokens · {r.latencia_ms / 1000:.1f} s")


def perguntar(pipelines: Pipelines, pergunta: str, rotulo: str, historico: list | None):
    """Roda a variante escolhida e devolve (histórico, caixa de texto vazia, evidências, passos, resumo)."""
    historico = list(historico or [])
    pergunta = (pergunta or "").strip()
    if not pergunta:
        return historico, "", [], [], ""
    historico.append({"role": "user", "content": pergunta})
    try:
        r = pipelines.rodar(VARIANTES.get(rotulo, "V3"), pergunta)
    except LimiteDiario as erro:
        historico.append({"role": "assistant", "content": f"A cota diária do LLM acabou ({erro}). Troque a chave."})
        return historico, "", [], [], ""
    historico.append({"role": "assistant", "content": formatar_resposta(r)})
    return historico, "", tabela_evidencias(r), r.passos, resumo(r)


def criar_app(pipelines: Pipelines, variante_padrao: str = "V3 · agente (LangGraph)") -> gr.Blocks:
    with gr.Blocks(title="PDC · Portal do Colaborador") as app:
        gr.HTML(_topo())
        with gr.Row():
            with gr.Column(scale=1, min_width=240):
                gr.HTML(_lateral())
            with gr.Column(scale=3):
                gr.Markdown("### Pergunte às Normas\nRespostas só com base nas normas internas vigentes, sempre "
                            "com a fonte. Se a informação não estiver nas normas, o assistente avisa.")
                chat = gr.Chatbot(label="Assistente de normas", height=420)
                with gr.Row():
                    caixa = gr.Textbox(placeholder="Ex.: Qual o prazo para pedir reembolso de viagem?",
                                       show_label=False, scale=5)
                    enviar = gr.Button("Perguntar", variant="primary", scale=1)
                gr.Examples(EXEMPLOS, inputs=caixa, label="Perguntas de exemplo")
                variante = gr.Radio(list(VARIANTES), value=variante_padrao, label="Variante (para a banca)")
                info = gr.Markdown()
        with gr.Accordion("Evidências recuperadas (trechos, score do reranker, citado na resposta)", open=True):
            evidencias = gr.Dataframe(headers=["Fonte", "Score", "Citado"], interactive=False, wrap=True)
        with gr.Accordion("Passos do agente (log da execução)", open=False):
            passos = gr.JSON()
        gr.HTML("<div class='pdc-rodape'>Projeto acadêmico · SENAI CIMATEC · Machine Learning · Tema 2. "
                "Empresa, normas e pessoas são fictícias; a LGPD é o texto oficial.</div>")

        def _rodar(pergunta, rotulo, historico):
            return perguntar(pipelines, pergunta, rotulo, historico)

        saidas = [chat, caixa, evidencias, passos, info]
        enviar.click(_rodar, [caixa, variante, chat], saidas)
        caixa.submit(_rodar, [caixa, variante, chat], saidas)
    return app


def lancar(pipelines: Pipelines, share: bool = True, **kwargs):
    """Abre a interface. No Gradio 6 o CSS vai no launch(); share=True gera o link público (vale 1 semana)."""
    return criar_app(pipelines).launch(share=share, css=CSS, **kwargs)
