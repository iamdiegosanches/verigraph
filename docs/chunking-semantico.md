# Por que chunking por tópico, e não apenas por tokens

Dividir um contrato a cada 500 tokens é fácil de implementar e produz um número previsível de chunks. O problema é que o corte não conhece a estrutura do documento: uma cláusula de renovação pode ficar separada do prazo que a qualifica, enquanto uma tabela de SLA pode ser misturada com obrigações de segurança.

Neste projeto, o chunker primeiro preserva unidades do documento — parágrafos, tabelas e seções — e calcula embeddings dessas unidades. Uma queda de similaridade entre unidades consecutivas indica possível mudança de assunto. O limiar é relativo ao próprio documento (percentil configurável), evitando um valor de cosseno universal para textos com vocabulários diferentes.

O algoritmo também impõe limites mínimo e máximo de caracteres. Similaridade sozinha geraria fragmentos pequenos demais em textos com muitas transições; tamanho sozinho reproduziria o problema do corte arbitrário. A decisão final combina três sinais:

1. mudança de seção;
2. queda de similaridade em relação ao documento;
3. orçamento de tamanho do chunk.

## O que isso melhora

A unidade recuperada tende a conter a regra e suas condições, em vez de apenas uma frase isolada. Isso ajuda tanto a resposta quanto a verificação: a citação precisa oferecer contexto suficiente para sustentar a afirmação. Preservar seções também torna a fonte exibida ao usuário mais útil.

## O que não se deve concluir

“Semântico” não significa “sempre melhor”. O agrupamento pode unir cláusulas distintas ou separar um título de sua tabela. Embeddings lexicais do modo local detectam principalmente continuidade de vocabulário; embeddings treinados são necessários para capturar sinonímia. Além disso, chunks maiores elevam custo e podem diluir o ranking.

Por isso a decisão não é tratada como uma verdade universal. `chunk_min_chars`, `chunk_max_chars` e `chunk_similarity_percentile` são parâmetros do sistema, e qualquer alteração deve rodar o mesmo dataset de avaliação. O valor do harness não é apenas apresentar uma métrica final: é impedir que uma mudança aparentemente inofensiva no chunking derrube recall de fontes ou aumente respostas sem suporte sem que ninguém perceba.

## Próximo experimento

Uma comparação honesta deve versionar três configurações — tamanho fixo, divisão por seção e o método híbrido deste projeto — mantendo constantes embedding, retriever, reranker, gerador e dataset. Além de fidelidade e recall, devem ser medidos tamanho dos chunks, latência e custo. A melhor configuração é a que passa nos gates com o menor custo, não a que possui o nome mais sofisticado.
