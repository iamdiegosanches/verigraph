# Fidelidade não é relevância: o bug que aprovou a resposta errada

## O sintoma

Ao perguntar **“Quais fornecedores temos?”**, a primeira versão do VeriGraph respondeu:

> A autenticação multifator passa a ser obrigatória para todo acesso remoto, inclusive para fornecedores e administradores de sistemas. [C1]

A frase estava na política citada, recebeu 100% no verificador lexical e mesmo assim não respondia à pergunta. O esperado era listar **Atlas Facilities** e **Horizonte Sistemas**.

Esse é um erro particularmente útil para um projeto de RAG: ele mostra que uma resposta pode ser ao mesmo tempo **fiel a uma fonte e inadequada ao usuário**.

## A causa

O modo local usa um gerador extrativo. Ele calcula a sobreposição entre pergunta e frases recuperadas e seleciona a melhor candidata. A palavra “fornecedores” fez uma frase sobre autenticação multifator parecer relevante.

O verificador de fidelidade fez exatamente o trabalho para o qual foi construído:

1. verificou se o ID `C1` existia;
2. comparou a afirmação com o trecho citado;
3. encontrou uma cópia quase literal e aprovou a afirmação.

O que não existia era uma etapa perguntando: **“essa afirmação responde ao que foi solicitado e cobre todos os itens esperados?”**

## Três propriedades diferentes

| Propriedade | Pergunta de controle | Implementação local |
|---|---|---|
| Fidelidade | A afirmação é apoiada pela fonte citada? | IDs válidos, cobertura lexical e conferência de números |
| Relevância | A afirmação se relaciona ao pedido? | Proxy lexical, foco mínimo e termos da consulta ausentes nas fontes |
| Completude | Todos os itens necessários aparecem? | Cobertura dos fatos produzidos por um plano explícito do grafo |

Esses controles não são intercambiáveis. Uma lista completa pode citar a fonte errada; uma frase bem citada pode ser irrelevante; uma resposta relevante pode listar apenas metade dos fornecedores.

## A correção

### 1. Planejamento explícito para catálogos

`query.py` reconhece intenções de listagem e contagem de `Supplier`, `Contract` e `Policy`. O grafo executa planos específicos em vez de esperar que a busca vetorial recupere todos os itens por acaso.

Exemplos:

- “Quais fornecedores temos?”
- “Quantos fornecedores estão cadastrados?”
- “Quais contratos estão cadastrados?”
- “Quais políticas estão cadastradas?”

As duas implementações do repositório, SQLite e Neo4j, possuem os mesmos planos. As fontes das relações são adicionadas ao contexto para que cada item agregado continue citável.

### 2. Um segundo gate no LangGraph

O fluxo passou a incluir `relevance` depois de `verification`:

```text
retrieve → generate → verify → assess → answered
                            ↑          |
                            └ revise ←─┤
                                       → abstain
```

Se a fidelidade falhar, o gerador recebe o feedback anterior. Se a resposta for fiel, mas irrelevante ou incompleta, o novo gate também solicita revisão. Persistindo a falha, o sistema se abstém.

### 3. Regressões que viram testes

O dataset cresceu de 6 para 13 casos. Além dos cenários originais, ele cobre:

| Caso | O que demonstra |
|---|---|
| Catálogo de fornecedores | A falha original não retorna; os dois fornecedores são obrigatórios |
| Contagem de fornecedores | Agregação derivada do grafo com fontes |
| Catálogo de contratos | Todos os contratos são necessários, não apenas o primeiro ranqueado |
| Detalhe contratual inexistente | Compartilhar “contrato” e o ID não basta para inventar um desconto |
| Pergunta fora do domínio | Uma base de contratos não deve responder a capital da França |
| Pergunta ambígua | “Quais são as condições?” não possui foco suficiente |
| Listagem parcial | Um teste unitário rejeita uma resposta que omite um fato do plano |

Há ainda um teste que separa explicitamente os dois gates: uma afirmação sobre MFA passa no verificador de fidelidade e falha no avaliador de adequação para “Quais fornecedores temos?”.

## O que continua sem garantia

A correção não transforma heurísticas em compreensão semântica.

- **Cobertura do grafo não é cobertura do mundo.** A completude local significa que a resposta cobre os fatos retornados pelo plano. Se a ingestão não extraiu um fornecedor, o grafo pode estar incompleto sem saber disso. Os fatos obrigatórios do dataset ajudam a detectar isso nos exemplos versionados.
- **Contagens derivadas dependem da ingestão.** “Há três contratos” significa “há três contratos extraídos nesta base”, não necessariamente três contratos na organização.
- **O proxy de relevância pode errar.** Paráfrases podem ser rejeitadas e respostas com muitas palavras da pergunta podem passar. NLI ou avaliação por LLM podem complementar o gate, mas também precisam ser avaliados.
- **Respostas pontuais não recebem completude comprovada.** O campo permanece `null` quando não existe um catálogo ou plano que permita verificar cobertura. Isso é intencional: o sistema não deve exibir uma garantia que não possui.
- **Conflitos de versão continuam difíceis.** Vigência, aditivos e documentos contraditórios exigem modelagem temporal e políticas de precedência, não apenas reranking.

## Por que este caso fortalece o portfólio

O resultado não é apenas “o chat ficou mais inteligente”. O trabalho produziu evidências de engenharia:

1. uma falha reproduzida com uma pergunta simples;
2. separação entre causa de retrieval, geração e verificação;
3. uma decisão arquitetural para consultas agregadas;
4. um novo gate com estado observável no trace;
5. testes de unidade e avaliação versionada contra regressão;
6. documentação explícita do que a métrica ainda não prova.

Para reproduzir:

```bash
docker compose up --build
docker compose run --rm app verigraph eval
```

O modo local continua sem chamadas pagas. A intenção é tornar o comportamento e as falhas reproduzíveis; provedores semânticos podem ser avaliados separadamente, sem esconder os limites do baseline.
