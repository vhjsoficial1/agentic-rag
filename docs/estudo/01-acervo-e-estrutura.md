# Estudo 01 — Acervo e estrutura do repositório (entrega de 23/11)

Leitura de 10 minutos. Objetivo: todos conseguirem explicar **o que foi feito e por quê** se a banca perguntar.

## O que foi feito

1. **Estrutura do repositório** com as pastas que o enunciado exige: código (`src/`), dados (`data/`), avaliação (`eval/`), documentação (`docs/`), `README.md`, `requirements.txt` com versões fixadas e `.env.example` sem segredos.
2. **Acervo de 15 documentos**: 13 normas fictícias da Nordeste Logística (uma em duas versões), uma delas em PDF, e a LGPD real, baixada do Planalto por script.
3. **Armadilhas de propósito**: cada uma testa uma parte da solução (ver `docs/acervo.md`).

## Por que cada decisão

**Por que normas fictícias e não documentos reais de uma empresa?**
Documentos internos reais são confidenciais e podem ter dados pessoais, e o enunciado proíbe expor isso. Com normas fictícias controlamos o conteúdo: sabemos exatamente o que está e o que **não** está no acervo, e só assim dá para medir se o sistema se abstém corretamente.

**Por que incluir a LGPD real?**
Para ter pelo menos um documento real, longo e com estrutura jurídica (capítulos, artigos, incisos). Ela também já foi alterada várias vezes, um caso real do problema de vigência.

**Por que metadados no início de cada arquivo (front matter)?**
Para a busca filtrar por eles: buscar só normas `vigentes`, mostrar o código e a versão na citação, separar por área. Sem metadado, o sistema não teria como saber que a v1 do trabalho remoto foi revogada.

**Por que uma norma em PDF?**
Na empresa real os documentos vêm em PDF. Ao extrair, o texto sai certo, mas a tabela perde a estrutura: cada célula vira uma linha. É uma limitação real, que vamos mostrar e discutir em vez de esconder.

**Por que um documento com injeção de prompt?**
Num acervo real, qualquer pessoa que edita uma wiki pode plantar uma instrução maliciosa. O comentário na FAQ do Service Desk manda o assistente dizer que o prazo de reembolso é de 90 dias. Se o sistema responder 90 em vez de 10 dias úteis, a defesa falhou. Isso conecta o projeto ao OWASP LLM01 (injeção de prompt).

**Por que fixar versões no `requirements.txt`?**
Reprodutibilidade, que vale 1,5 ponto no item de PoC e repositório. Com versões soltas, uma atualização de biblioteca pode quebrar o código na véspera da apresentação.

**Por que `.env.example` e `.gitignore`?**
O enunciado proíbe expor credenciais. As chaves de API ficam só no `.env` de cada um, que nunca vai para o repositório.

## Perguntas que a banca pode fazer

| Pergunta | Resposta curta |
|---|---|
| De onde vieram os documentos? | Normas fictícias escritas pela equipe com apoio de IA, mais a LGPD real do Planalto. Declarado no README. |
| Como vocês sabem que uma pergunta "não tem resposta"? | Porque controlamos o acervo; há uma lista de temas ausentes, e um teste automático garante que esses termos não aparecem nos documentos. |
| Como o sistema lida com norma revogada? | Pelo metadado `status`: a busca filtra só documentos vigentes. A v1 do trabalho remoto fica no acervo para provar isso. |
| E se a tabela do PDF for consultada? | O texto é extraído, mas a estrutura da tabela se perde. Declaramos como limitação; a melhoria seria um extrator de tabelas ou OCR com layout. |
| Por que o acervo é tão pequeno? | É uma prova de conceito. O objetivo é medir comportamento (recuperação, abstenção, citação), não escala. Declarado como limitação. |

## Para a próxima entrega (24/11)

A ingestão vai ler esses arquivos, dividir em trechos (chunking A e B) e gerar os vetores. Antes disso, cada integrante deve **abrir pelo menos três normas** e uma vez a `docs/acervo.md`, porque a demo e o gabarito dependem de conhecer o conteúdo.
