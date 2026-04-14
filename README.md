# IA to SQL — Consulta em Linguagem Natural

## Descrição
Este projeto aplica técnicas de RAG (Retrieval-Augmented Generation) para permitir que qualquer pessoa consulte um banco de dados SQLite utilizando linguagem natural, sem precisar escrever SQL. O pipeline combina busca semântica com um modelo de linguagem para gerar, executar e retornar os resultados das consultas automaticamente.

## Objetivo
O objetivo desse projeto é demonstrar na prática como integrar um vetor de embeddings (ChromaDB), um modelo de linguagem (LLM via Groq) e uma interface web (Streamlit) para transformar perguntas em linguagem natural em queries SQL precisas sobre um banco de dados real de e-commerce brasileiro (Olist).

## Planejamento da solução

### Produto final
Uma aplicação web pública onde o usuário digita uma pergunta em português, recebe o SQL gerado, os dados retornados e a opção de exportar os resultados em CSV.

### Arquitetura do pipeline

**RAG (Retrieval-Augmented Generation):**
O sistema armazena DDLs das tabelas, documentação de relacionamentos e exemplos de SQL no ChromaDB. A cada pergunta, busca os documentos mais relevantes semanticamente e os inclui no prompt enviado ao LLM, guiando a geração do SQL correto.

**Componentes:**
- **ChromaDB** — Banco vetorial para armazenar e buscar contexto (DDLs, docs, exemplos SQL)
- **Sentence Transformers** — Modelo de embeddings local (`all-MiniLM-L6-v2`) para vetorização semântica
- **Groq API** — Inferência do LLM (`llama-3.3-70b-versatile`) para geração do SQL
- **SQLite** — Banco de dados do e-commerce Olist com 9 tabelas e mais de 100k registros
- **Streamlit** — Interface web para interação do usuário

### Ferramentas utilizadas
Python 3.10, Vanna, ChromaDB, Sentence Transformers, Groq API, SQLite, Streamlit e OpenAI SDK

## Desenvolvimento

### Estratégia da solução
Para transformar linguagem natural em SQL, o pipeline segue 4 etapas a cada consulta:

1. A pergunta do usuário é convertida em embedding pelo Sentence Transformer
2. O ChromaDB busca os DDLs, documentações e exemplos mais semanticamente próximos
3. O contexto recuperado é montado em um prompt estruturado e enviado ao LLM via Groq
4. O SQL retornado é extraído, validado e executado no banco SQLite

### O passo a passo

**Passo 1:** Conexão com o banco SQLite e extração automática dos DDLs de todas as tabelas via `sqlite_master`.

**Passo 2:** Treinamento do ChromaDB com os DDLs extraídos, documentações de relacionamentos entre tabelas e exemplos de perguntas e SQLs em 3 níveis de complexidade (básico, intermediário e avançado).

**Passo 3:** A cada pergunta, busca semântica no ChromaDB recupera até 8 DDLs + 3 exemplos SQL + 2 documentações relevantes.

**Passo 4:** Montagem do prompt com as instruções do sistema, o contexto recuperado e a pergunta do usuário.

**Passo 5:** Envio do prompt ao LLM (Groq) e extração do SQL da resposta via regex.

**Passo 6:** Execução do SQL no SQLite e retorno do DataFrame ao usuário na interface Streamlit.

**Passo 7:** Disponibilização do resultado com opção de download em CSV.

## Os top 3 Insights

### Insight Top 1
A qualidade dos exemplos de treinamento impacta mais do que a quantidade. SQLs bem formatados e com aliases corretos nos exemplos fazem o modelo replicar o mesmo padrão nas respostas, reduzindo drasticamente os erros de colunas e tabelas inexistentes.

### Insight Top 2
O nome das tabelas no banco de dados é crítico para o pipeline. A tabela `customer` (sem 's') gerava erros frequentes porque o LLM assumia o padrão `customers`. Reforçar essa regra tanto no preamble do prompt quanto nos documentos de treinamento foi essencial para eliminar o problema.

### Insight Top 3
O ChromaDB com `@st.cache_resource` elimina a necessidade de persistência em disco no Streamlit Cloud. O treinamento ocorre automaticamente no startup da aplicação e fica em memória durante toda a sessão, tornando a arquitetura mais limpa e sem dependência de arquivos binários versionados.

## Resultados

### Exemplos de consultas suportadas

**Nível Básico**
- GMV (soma do price) e número de pedidos por mês de compra
- Top 5 categorias com mais itens vendidos
- Valor médio de pagamento por tipo de pagamento

**Nível Intermediário**
- Tempo médio de entrega em dias por estado do cliente
- Taxa de cancelamento de pedidos por mês
- GMV total e número de pedidos únicos por seller

**Nível Avançado**
- Top 3 sellers por GMV em cada mês usando window function
- GMV mensal e acumulado móvel de 3 meses
- Percentual de pedidos entregues com atraso por estado (top 10)
- Participação de GMV por categoria dentro de cada mês (share %)

## Conclusão
Nesse projeto, consegui construir e colocar em produção um pipeline completo de Text-to-SQL utilizando RAG, integrando embeddings semânticos, banco vetorial e LLM de forma totalmente customizada, sem depender de frameworks prontos de alto nível.

A principal aprendizagem foi entender que o desempenho do sistema depende muito mais da qualidade do contexto injetado no prompt do que do tamanho do modelo utilizado. Um ChromaDB bem treinado com DDLs corretos, documentações precisas e exemplos representativos supera em confiabilidade um modelo maior com contexto genérico.

## Próximos passos
Como próximos passos desse projeto, pretendo adicionar visualização automática dos resultados em gráficos, suporte a perguntas de múltiplos turnos com histórico de conversa, e permitir que o usuário faça upload do próprio banco de dados para consultas personalizadas.

## Acesse o projeto
[🔗 Acessar aplicação no Streamlit Cloud](https://olist-database-ia-to-sql.streamlit.app)
