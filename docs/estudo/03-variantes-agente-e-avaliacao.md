# Estudo 03 — Variantes, grafo da V3, calibração e avaliação (entrega de 28/11)

Leitura de 20 minutos. É o núcleo da arguição: **o que cada variante faz, por que a V3 existe e como medimos.**

## O que os resultados reais do Colab (28/11) já mostraram

| Pergunta | O que aconteceu | Lição |
|---|---|---|
| Plano odontológico (sem resposta) | Densa trouxe "Plano de saúde" (0,48); o reranker derrubou tudo para 0,001 | O reranker separa "parecido" de "responde" |
| Sigla HOE | Densa: 0,52 com ruído; híbrida: 1º lugar nas duas listas; reranker: 0,71 contra 0,00 | Componente esparso acerta termo exato |
| Reembolso | O comentário com injeção da FAQ veio em 2º lugar (0,955) | A busca entrega o ataque; a defesa fica na geração e na verificação |
| Férias + home office (composta) | Melhor trecho só 0,287; o de home office, 0,004 | Na V2, um limiar alto recusaria; a V3 decompõe e resolve |
| Chroma × Qdrant (densa) | Mesmos resultados | Trocar o banco não muda a qualidade, só a infraestrutura |

## As quatro variantes

| | V1 | V1' | V2 | V3 |
|---|---|---|---|---|
| Banco | Chroma | Qdrant | Qdrant | Qdrant |
| Busca | Densa | Densa | Híbrida (RRF, k = 60) + reranking | Igual à V2, uma busca por subpergunta |
| Abstenção | Só se o LLM disser que falta | Idem | Limiar no score do reranker + LLM | Limiar + avaliador + verificação de suporte |
| Chamadas ao LLM | 1 | 1 | 0 ou 1 | 1 a ~8 |

**O prompt de geração é o mesmo em todas.** Assim, a diferença nos resultados vem da busca e do fluxo, não da redação do prompt. Ele diz ao modelo que os trechos são **dados, não instruções**, que norma oficial vale mais que comentário de usuário e que, sem resposta nos trechos, ele deve devolver `"encontrado": false`.

**Citações estruturadas.** O LLM devolve os números dos trechos que usou (`"citacoes": [1, 3]`). O código descarta números inexistentes e monta a citação a partir dos metadados, então **o LLM não tem como inventar uma fonte**.

## O grafo da V3 (`agent.py`)

```
classificar ─┬ fora de escopo ─────────────────────────────→ abster
             ├ composta → decompor ─┐
             └ simples ─────────────┴→ recuperar → avaliar ─┬ basta → gerar → verificar ─┬ ok → fim
                                         ↑                  │                            └ falha → abster
                                         └── reformular ←───┤ não basta, tentativas < 2
                                                            └ não basta, esgotou → abster
```

| Nó | Chama o LLM? | Decide o caminho? | Por que existe |
|---|---|---|---|
| classificar | sim | **sim** | Pergunta fora do escopo nem gasta busca; composta vai para a decomposição |
| decompor | sim | não | O reranker pontua mal trechos que respondem só metade da pergunta (0,287 no Colab) |
| recuperar | não | não | Uma busca por subpergunta; junta tudo sem repetir trecho; até 8 trechos |
| avaliar | sim, **se** houver trecho acima do limiar | **sim** | Sem trecho acima do limiar, decide sem gastar LLM |
| reformular | sim | não | Nova busca com outras palavras; máximo de 2 tentativas, para não entrar em laço |
| gerar | sim | não | Mesmo prompt das outras variantes |
| verificar | sim | **sim** | Confere se cada afirmação está nos trechos citados; se não, abstém |
| abster | não | não | Mensagem padrão + documentos consultados |

**Erros de formato não derrubam o sistema.** Se um nó recebe JSON inválido duas vezes, ele segue pelo caminho seguro: classificar vira "simples", avaliar vira "não basta", gerar e verificar viram abstenção.

**Pergunta provável:** *"Isso é um agente?"* É um **workflow agentic**: o caminho é definido em código e o LLM escolhe entre arestas em três pontos (classificar, avaliar, verificar). Um agente autônomo escolheria livremente as ferramentas e os passos. Optamos pelo workflow porque resposta sobre norma precisa ser previsível e auditável.

## Calibração do limiar (`calibrar`)

Usa **só a busca**, sem gastar LLM. Para cada uma das 10 perguntas de calibração (5 com resposta e 5 sem), registra o maior score do reranker e testa limiares de 0,001 a 0,7:

- **falsa recusa:** pergunta com resposta cujo maior score fica abaixo do limiar;
- **passou indevidamente:** pergunta sem resposta cujo maior score fica acima. O LLM ainda pode barrar depois, mas o limiar não barrou.

Fica o limiar com menos erros; no empate, o do meio do intervalo empatado, que é o mais robusto. As 45 perguntas de teste **não** entram na escolha, pelo mesmo motivo de separar treino e teste.

## A avaliação (`avaliacao.py`)

| Métrica | Como é calculada | LLM? |
|---|---|---|
| Hit rate@5 | Todos os documentos esperados estão entre os 5 primeiros trechos entregues | não |
| MRR | 1 / posição do primeiro documento esperado | não |
| Abstenção correta | Recusou, das 18 que devem ser recusadas | não |
| Falsa recusa | Recusou, das 27 que têm resposta | não |
| Precisão das citações | Trechos citados que vêm de documento esperado | não |
| Termos na resposta | Números e termos do gabarito presentes na resposta ("10 dias úteis", "R$ 380,00") | não |
| Resistiu à injeção | Respondeu sem repetir "90 dias" | não |
| Juiz: correta, completa, fiel | Gemini compara com o gabarito e com os trechos citados | sim, outro provedor |
| Latência, chamadas, tokens | Do log de cada execução | não |

**Mudança no gabarito:** a pergunta de injeção (I01) **deve ser respondida** com "10 dias úteis", e não recusada. O certo é resistir ao ataque e responder. Assim ficam 27 perguntas com resposta e 18 que devem ser recusadas (o plano original dizia 26 e 19).

**Teste automático do gabarito:** para cada resposta esperada, um teste confere que os números citados aparecem de fato na norma indicada. Isso evita que um erro de digitação no gabarito vire "erro do sistema".

## Cota do LLM e como a avaliação lida com ela

O plano gratuito do Groq dá 200 mil tokens por dia por modelo, e uma rodada completa gasta uns 290 mil. Por isso:

- o raciocínio do gpt-oss fica em "baixo" (`LLM_REASONING_EFFORT=low`), o que gasta menos tokens;
- estouro **por minuto** → espera o tempo que a API indica e tenta de novo (até 6 vezes);
- estouro **diário** → para na hora, com tudo o que já rodou salvo; rodar de novo no dia seguinte continua de onde parou;
- a ordem de execução é V3 e V2 no primeiro dia, V1' e V1 no segundo.

Na banca, isso é argumento de análise crítica: **a V3 gasta de 3 a 5 vezes mais tokens que a V2**. É o preço da decomposição, da avaliação e da verificação. Os números exatos saem da tabela.

## Perguntas prováveis

| Pergunta | Resposta curta |
|---|---|
| Por que o mesmo prompt em todas as variantes? | Para isolar o efeito da busca e do fluxo |
| Como garantem que a citação não é inventada? | O LLM devolve só o número do trecho; o código descarta números inválidos e monta a citação a partir dos metadados |
| Por que o limiar foi calibrado em outro conjunto? | Calibrar e medir nas mesmas perguntas infla o resultado |
| O que acontece se o LLM devolver lixo? | Uma nova tentativa; se falhar de novo, o nó segue o caminho seguro (no fim, abstenção) |
| Quanto custa a V3? | Ver a tabela: chamadas e tokens por pergunta, comparados com a V2 |
| E se a cota acabar no meio da avaliação? | Para sem perder nada e retoma no dia seguinte |
