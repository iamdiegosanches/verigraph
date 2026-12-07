# VeriGraph RAG

**RAG verificável com busca híbrida, grafo de conhecimento e avaliação contínua.** O sistema não entrega uma resposta factual enquanto todas as suas frases não tiverem citações válidas e sobreposição mínima com as fontes recuperadas.

O projeto usa um domínio sintético, porém deliberadamente incômodo: contratos com vigências, SLAs, tabelas e uma política de segurança que muda ao longo do tempo. A pergunta principal exige uma relação multi-hop que busca vetorial isolada não resolve de forma confiável:

> Quais contratos do fornecedor Atlas Facilities foram assinados depois que a Política de Segurança PS-02 mudou?

## Demonstração

### Com Docker — sem chaves de API

```bash
docker compose up --build
```

Abra **http://localhost:8000**. Na primeira execução, os cinco documentos de exemplo são ingeridos automaticamente. A interface mostra:

- resposta e citações por afirmação;
- score e motivo da decisão do verificador;
- fatos temporais resolvidos pelo grafo;
- trace de retrieval, graph, generation/revision e verification;
- comportamento de abstenção para perguntas fora da base.

```bash
# Executa o dataset versionado e falha se algum gate regredir
docker compose run --rm app verigraph eval
```

### Com Python 3.11+

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
verigraph ingest
verigraph eval
verigraph serve
```

## Arquitetura

```mermaid
flowchart LR
    D[Markdown, TXT e PDF com texto] --> C[Chunking por mudança de tópico]
    C --> V[Embeddings]
    C --> G[Extração de entidades e relações]
    G --> N[(SQLite ou Neo4j)]
    V --> S[(SQLite)]
    Q[Pergunta] --> R[Dense + BM25 + RRF]
    R --> RR[Reranker local ou Cohere]
    Q --> N
    RR --> LG[LangGraph]
    N --> LG
    LG --> F[Verificador de fidelidade]
    F -->|todas as frases suportadas| A[Resposta com citações]
    F -->|falha e há tentativa restante| LG
    F -->|falha persistente| X[Não sei]
    LG --> T[Traces SQLite + OpenTelemetry]
```

### Decisões principais

| Componente | Implementação |
|---|---|
| Chunking | Unidades textuais agrupadas por similaridade de embeddings, mudança de seção e limites de tamanho |
| Retrieval | Dense + BM25, fusão por Reciprocal Rank Fusion e reranker substituível |
| GraphRAG | Nós `Contract`, `Supplier` e `Policy`; arestas `SIGNED_BY` e `GOVERNED_BY`; filtro temporal multi-hop |
| Orquestração | LangGraph com estados `retrieve → generate → verify → revise/abstain` |
| Fidelidade | Cada frase declara IDs de citação; IDs inválidos ou cobertura lexical abaixo do limiar bloqueiam a resposta |
| Observabilidade | Eventos persistidos por requisição e spans OTLP compatíveis com Langfuse |
| Eval | Dataset JSONL versionado, gates no GitHub Actions e RAGAS opcional |

## Modos de execução

O **modo local existe para tornar o pipeline reproduzível**, não para competir com modelos semânticos reais:

- embeddings por hashing lexical, determinísticos;
- reranker baseado em sobreposição e ranking;
- gerador extrativo, que seleciona frases presentes nas fontes;
- extração estruturada do grafo para os documentos de exemplo;
- nenhuma chamada externa e nenhuma chave necessária.

Para respostas abstrativas, extração genérica de entidades e embeddings semânticos, copie `.env.example` para `.env` e configure:

```dotenv
VERIGRAPH_LLM_PROVIDER=openai
VERIGRAPH_LLM_API_KEY=sua-chave
VERIGRAPH_LLM_MODEL=gpt-4.1-mini
VERIGRAPH_EMBEDDING_PROVIDER=openai
VERIGRAPH_EMBEDDING_MODEL=text-embedding-3-small
VERIGRAPH_RERANKER_PROVIDER=cohere
VERIGRAPH_COHERE_API_KEY=sua-chave
```

`VERIGRAPH_LLM_BASE_URL` permite outro endpoint compatível com OpenAI. As credenciais nunca são gravadas nos traces.

### Neo4j

```bash
docker compose --profile neo4j up --build
```

No `.env`:

```dotenv
VERIGRAPH_GRAPH_BACKEND=neo4j
VERIGRAPH_NEO4J_PASSWORD=verigraph-dev
```

O grafo do Browser fica em http://localhost:7474 (`neo4j` / `verigraph-dev`). Sem esse perfil, o backend padrão usa as mesmas entidades e relações em SQLite.

### Langfuse / OpenTelemetry

Configure `OTEL_EXPORTER_OTLP_ENDPOINT` e `OTEL_EXPORTER_OTLP_HEADERS` conforme `.env.example`. Os spans são enviados por OTLP/HTTP; a demo continua exibindo os traces locais mesmo sem Langfuse.

## Avaliação contínua

O dataset está em [`evals/dataset.jsonl`](evals/dataset.jsonl) e contém perguntas multi-hop, fatos pontuais, fontes obrigatórias, fatos proibidos e um caso de abstenção.

```bash
verigraph eval
```

O relatório é salvo em `data/eval/latest.json`. Métricas:

- **faithfulness**: proporção de afirmações aprovadas pelo verificador;
- **citation_validity**: afirmações com citações existentes e presentes na resposta;
- **source_recall**: fontes obrigatórias efetivamente citadas;
- **correctness**: fatos obrigatórios presentes e fatos proibidos ausentes;
- **abstention_accuracy**: capacidade de não responder sem suporte;
- **answer_relevancy_lexical_proxy**: proxy determinístico, identificado explicitamente como proxy e não como métrica RAGAS.

O workflow [`.github/workflows/eval.yml`](.github/workflows/eval.yml) executa lint, testes, ingestão e avaliação em pushes e pull requests. O build falha se fidelidade ou validade de citações saírem de 100%, se a abstenção regredir ou se recall/correção caírem abaixo dos limites.

### RAGAS

Com um LLM configurado:

```bash
pip install -e ".[ragas]"
verigraph eval
verigraph ragas
```

A execução opcional usa `Faithfulness` e `AnswerRelevancy` do RAGAS 0.4 e grava `data/eval/ragas.json`. Ela é separada do gate local para não transformar chamadas pagas e não determinísticas em pré-requisito de todo commit.

## API

| Método | Rota | Finalidade |
|---|---|---|
| `POST` | `/api/query` | Executa o pipeline e retorna afirmações, fontes e verificação |
| `POST` | `/api/ingest` | Reconstrói a base a partir de `VERIGRAPH_DOCUMENTS_DIR` |
| `GET` | `/api/documents` | Lista documentos e hashes de conteúdo |
| `GET` | `/api/graph` | Exporta os nós e arestas para inspeção |
| `GET` | `/api/traces/{id}` | Detalha todas as decisões de uma consulta |
| `GET` | `/api/evaluation/latest` | Expõe o último relatório de avaliação |
| `GET` | `/api/health` | Mostra provedores e contagens da base |

A especificação interativa está em `/docs`.

## Limites conhecidos

- Sobreposição lexical é uma **barreira de engenharia**, não uma prova lógica de verdade. Paráfrases legítimas podem ser rejeitadas e uma afirmação incorreta com muitas palavras da fonte pode passar. A evolução natural é combinar NLI/decomposição de afirmações e RAGAS, mantendo o gate determinístico.
- PDFs escaneados sem camada de texto são identificados e ignorados com aviso; OCR não é executado silenciosamente. Para uma base real, adicione OCR e avaliação específica de extração de tabelas.
- O planejamento multi-hop local cobre o padrão fornecedor–contrato–política. Consultas genéricas em linguagem natural exigem o extrator por LLM e novos planejadores de grafo avaliados.
- A ingestão reconstrói a base de forma síncrona, escolha adequada à demo; produção exigiria fila, versionamento incremental e controle de acesso.
- Os documentos são sintéticos e servem apenas para demonstração. Não constituem contratos ou políticas reais.

Leia também [Por que chunking por tópico, e não apenas por tokens](docs/chunking-semantico.md).
