"""Roda a avaliação pela linha de comando (fora do notebook). Carrega os modelos reais.

Exemplos:
  PYTHONPATH=src python eval/run_eval.py calibrar
  PYTHONPATH=src python eval/run_eval.py rodar --variantes V3 V2 --saida eval/results
  PYTHONPATH=src python eval/run_eval.py metricas --saida eval/results
  PYTHONPATH=src python eval/run_eval.py julgar --variantes V3 V2 --saida eval/results

Tudo é retomável: rodar de novo continua de onde parou.
"""

import argparse
import json
from pathlib import Path

from agentic_rag.avaliacao import calcular_metricas, calibrar, carregar_jsonl, julgar, rodar_avaliacao, tabela_comparativa
from agentic_rag.config import settings

EVAL = Path(__file__).resolve().parent


def _dependencias(limiar=None):
    from agentic_rag.index import CodificadorBGEM3, cliente_qdrant
    from agentic_rag.llm import ClienteLLM
    from agentic_rag.pipelines import Pipelines
    from agentic_rag.retriever import Recuperador, ReranqueadorBGE

    recuperador = Recuperador(cliente_qdrant(), CodificadorBGEM3(), ReranqueadorBGE(), "B")
    return Pipelines(recuperador, ClienteLLM(), limiar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("acao", choices=["calibrar", "rodar", "julgar", "metricas"])
    ap.add_argument("--variantes", nargs="+", default=["V3", "V2", "V1p", "V1"])
    ap.add_argument("--saida", default=str(EVAL / "results"))
    ap.add_argument("--limiar", type=float, default=None)
    args = ap.parse_args()
    saida = Path(args.saida)
    teste = carregar_jsonl(EVAL / "dataset.jsonl")

    if args.acao == "calibrar":
        pip = _dependencias()
        cal = calibrar(pip.recuperador, carregar_jsonl(EVAL / "calibracao.jsonl"))
        for linha in cal["tabela"]:
            print(linha)
        print("limiar recomendado:", cal["limiar_recomendado"])
        saida.mkdir(parents=True, exist_ok=True)
        (saida / "calibracao.json").write_text(json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.acao == "rodar":
        pip = _dependencias(args.limiar)
        for v in args.variantes:
            print(rodar_avaliacao(pip, teste, v, saida / f"teste_{v}.jsonl"))
    elif args.acao == "julgar":
        from agentic_rag.llm import ClienteLLM

        juiz = ClienteLLM(provedor=settings.judge_provider, modelo=settings.judge_model)
        for v in args.variantes:
            print(v, julgar(juiz, teste, carregar_jsonl(saida / f"teste_{v}.jsonl"), saida / f"juiz_{v}.jsonl"))
    else:
        metricas = {v: calcular_metricas(teste, carregar_jsonl(saida / f"teste_{v}.jsonl"),
                                         carregar_jsonl(saida / f"juiz_{v}.jsonl"))
                    for v in args.variantes if (saida / f"teste_{v}.jsonl").exists()}
        print(tabela_comparativa(metricas))
        (saida / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
