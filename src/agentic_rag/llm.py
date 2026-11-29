"""Cliente de LLM: interface única para Groq, Gemini e Ollama.

Dois usos:

- `gerar_texto(...)`  → resposta em texto livre (gerar a resposta final).
- `gerar_json(..., Modelo)` → saída estruturada validada por pydantic (nós de decisão do grafo).
  Se o LLM devolver JSON inválido, tentamos uma vez mais pedindo correção; se falhar de novo,
  levantamos `RespostaInvalida`, e o nó decide o que fazer (no grafo: abster).

Toda chamada devolve também latência e tokens, para o log e para a análise de custo.
Temperatura padrão 0: reduz a variação, mas não torna o resultado 100% determinístico.

Limites do plano gratuito (Groq, gpt-oss-120b: 30 req/min, 8 mil tokens/min, 200 mil tokens/dia):
- estouro por MINUTO (HTTP 429): espera e tenta de novo, até 6 vezes;
- estouro DIÁRIO: levanta `LimiteDiario` na hora, para a avaliação parar e retomar depois.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .config import settings

M = TypeVar("M", bound=BaseModel)


class RespostaInvalida(RuntimeError):
    """O LLM não devolveu um JSON no formato pedido, mesmo após uma nova tentativa."""


class LimiteDiario(RuntimeError):
    """A cota diária do provedor acabou. Não adianta esperar alguns segundos: retome amanhã ou troque de modelo."""


MAX_TENTATIVAS_429 = 6


def _eh_limite(erro: Exception) -> bool:
    texto = f"{erro.__class__.__name__} {erro}".lower()
    return any(t in texto for t in ("ratelimit", "rate limit", "429", "resource_exhausted", "quota"))


def _eh_diario(erro: Exception) -> bool:
    texto = str(erro).lower()
    return any(t in texto for t in ("per day", "tokens per day (tpd)", "requests per day", "perday"))


def _espera_sugerida(erro: Exception, tentativa: int) -> float:
    """Usa o 'try again in Xs' da mensagem, se houver; senão, espera exponencial (5, 10, 20... até 60 s)."""
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(erro))
    if m:
        return float(m.group(1) or 0) * 60 + float(m.group(2)) + 1
    return min(60.0, 5.0 * 2 ** tentativa)


@dataclass
class Chamada:
    texto: str
    provedor: str
    modelo: str
    latencia_ms: float
    tokens_entrada: int | None
    tokens_saida: int | None

    def para_log(self) -> dict:
        return {"provedor": self.provedor, "modelo": self.modelo, "latencia_ms": round(self.latencia_ms, 1),
                "tokens_entrada": self.tokens_entrada, "tokens_saida": self.tokens_saida}


class ClienteLLM:
    def __init__(self, provedor: str | None = None, modelo: str | None = None, temperatura: float | None = None,
                 chave: str | None = None):
        # `chave` permite usar outra conta do mesmo provedor (a cota diária do Groq é por conta/organização)
        self.chave = chave
        self.provedor = provedor or settings.llm_provider
        self.modelo = modelo or settings.llm_model
        self.temperatura = settings.llm_temperature if temperatura is None else temperatura
        if not self.modelo:
            raise ValueError("Defina LLM_MODEL no .env (ou passe modelo=...)")
        self._sdk = None

    # ------------------------------------------------------------ chamadas por provedor

    def _groq(self, sistema: str, usuario: str, json_mode: bool):
        if self._sdk is None:
            from groq import Groq
            self._sdk = Groq(api_key=self.chave or settings.groq_api_key)
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        if "gpt-oss" in self.modelo and settings.llm_reasoning_effort:
            extra["reasoning_effort"] = settings.llm_reasoning_effort  # menos tokens gastos "pensando"
        r = self._sdk.chat.completions.create(
            model=self.modelo, temperature=self.temperatura,
            messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}], **extra)
        return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens

    def _gemini(self, sistema: str, usuario: str, json_mode: bool):
        from google.genai import types
        if self._sdk is None:
            from google import genai
            self._sdk = genai.Client(api_key=self.chave or settings.gemini_api_key)
        config = types.GenerateContentConfig(
            system_instruction=sistema, temperature=self.temperatura,
            response_mime_type="application/json" if json_mode else None)
        r = self._sdk.models.generate_content(model=self.modelo, contents=usuario, config=config)
        uso = r.usage_metadata
        return r.text, getattr(uso, "prompt_token_count", None), getattr(uso, "candidates_token_count", None)

    def _ollama(self, sistema: str, usuario: str, json_mode: bool):
        corpo = {"model": self.modelo, "stream": False, "options": {"temperature": self.temperatura},
                 "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}]}
        if json_mode:
            corpo["format"] = "json"
        req = urllib.request.Request(f"{settings.ollama_base_url}/api/chat", data=json.dumps(corpo).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            r = json.loads(resp.read())
        return r["message"]["content"], r.get("prompt_eval_count"), r.get("eval_count")

    def _chamar(self, sistema: str, usuario: str, json_mode: bool) -> Chamada:
        funcao = {"groq": self._groq, "gemini": self._gemini, "ollama": self._ollama}.get(self.provedor)
        if funcao is None:
            raise ValueError(f"provedor desconhecido: {self.provedor}")
        for tentativa in range(MAX_TENTATIVAS_429):
            t0 = time.perf_counter()
            try:
                texto, entrada, saida = funcao(sistema, usuario, json_mode)
                return Chamada(texto or "", self.provedor, self.modelo, (time.perf_counter() - t0) * 1000,
                               entrada, saida)
            except Exception as erro:
                if not _eh_limite(erro):
                    raise
                if _eh_diario(erro):
                    raise LimiteDiario(f"{self.provedor}/{self.modelo}: {erro}") from erro
                espera = _espera_sugerida(erro, tentativa)
                print(f"[llm] limite por minuto atingido; esperando {espera:.0f} s (tentativa {tentativa + 1})")
                self._dormir(espera)
        raise RuntimeError(f"{self.provedor}/{self.modelo}: limite por minuto persistiu após "
                           f"{MAX_TENTATIVAS_429} tentativas")

    @staticmethod
    def _dormir(segundos: float) -> None:  # separado para os testes não esperarem de verdade
        time.sleep(segundos)

    # ------------------------------------------------------------ interface pública

    def gerar_texto(self, sistema: str, usuario: str) -> Chamada:
        return self._chamar(sistema, usuario, json_mode=False)

    def gerar_json(self, sistema: str, usuario: str, modelo_saida: type[M]) -> tuple[M, list[Chamada]]:
        """Pede JSON no formato de `modelo_saida`. Devolve o objeto validado e as chamadas feitas (1 ou 2)."""
        esquema = json.dumps(modelo_saida.model_json_schema(), ensure_ascii=False)
        sistema_json = f"{sistema}\n\nResponda SOMENTE com um objeto JSON válido neste esquema:\n{esquema}"
        chamadas = [self._chamar(sistema_json, usuario, json_mode=True)]
        try:
            return extrair_json(chamadas[0].texto, modelo_saida), chamadas
        except (ValueError, ValidationError) as erro:
            correcao = (f"{usuario}\n\nSua resposta anterior era inválida ({erro.__class__.__name__}). "
                        f"Responda de novo, apenas com o JSON no esquema pedido.")
            chamadas.append(self._chamar(sistema_json, correcao, json_mode=True))
            try:
                return extrair_json(chamadas[1].texto, modelo_saida), chamadas
            except (ValueError, ValidationError) as erro2:
                raise RespostaInvalida(f"JSON inválido após 2 tentativas: {erro2}") from erro2


def extrair_json(texto: str, modelo_saida: type[M]) -> M:
    """Aceita JSON puro ou dentro de bloco ```json ... ```, que alguns modelos insistem em usar."""
    texto = texto.strip()
    if texto.startswith("```"):
        texto = texto.split("\n", 1)[1].rsplit("```", 1)[0]
    inicio, fim = texto.find("{"), texto.rfind("}")
    if inicio == -1 or fim == -1:
        raise ValueError("nenhum objeto JSON encontrado")
    return modelo_saida.model_validate(json.loads(texto[inicio:fim + 1]))
