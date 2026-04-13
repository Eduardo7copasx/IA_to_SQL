#===========================================================================================
#IMPORTS
#===========================================================================================
from __future__ import annotations

import os
import re
import sqlite3
import uuid
import logging
from typing import Optional

# ── PATCH: VannaBase faz assert de OPEN_API_KEY mesmo com LLM local ──────────
os.environ.setdefault("OPEN_API_KEY", "lm-studio-local")

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

try:
    from vanna.base.base import VannaBase
except ModuleNotFoundError:
    from vanna.base import VannaBase


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

#LM_STUDIO_URL   = "http://127.0.0.1:1234/v1"(caso queira baixar e testar de maneira local via llm studio) 
#LM_STUDIO_MODEL = "qwen2.5-coder-14b-instruct-uncensored" (caso queira baixar e testar de maneira local via llm studio) 

GROQ_URL   = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"

#===========================================================================================
#COMPONENTS DEFINITION
#===========================================================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  MyVanna — definida no escopo do módulo (acessível por get_vn e por imports)
# ══════════════════════════════════════════════════════════════════════════════
class MyVanna(VannaBase):

    DEFAULT_PREAMBLE = """\
You are an expert SQLite SQL analyst.

STRICT RULES — follow all of them without exception:
- Output ONLY the raw SQL query. No explanations, no markdown, no comments.
- Dialect: SQLite only.
* Dates: always use STRFTIME('%Y-%m', col) for year-month grouping.
* NEVER use '%y-%m', '%y-%m-%d' or any lowercase year format.
* NEVER use DATE_TRUNC, EXTRACT, or any non-SQLite date function.
* For date difference in days, use julianday(date1) - julianday(date2).
* Window functions (ROW_NUMBER, SUM OVER, etc.) are supported in SQLite.
- Every column MUST be qualified with a table alias (e.g. o.order_id, oi.price).
- Always put the reference (left) table first in JOINs.
- Never invent columns or tables not present in the schema.
- Only use INNER JOIN, LEFT JOIN, or plain JOIN.
- Prefer CTEs (WITH clauses) over nested subqueries for readability.
- Use COUNT(DISTINCT col) when counting unique entities (orders, customers, sellers).
- Round all monetary values with ROUND(value, 2).
- Use LIMIT 100 only if the question does not specify a quantity.
- Always alias year-month columns as year_month.
- CRITICAL: the customers table is named `customer` (NO 's'). NEVER write `customers`.
- Format SQL with proper indentation: each clause (SELECT, FROM, JOIN, WHERE, GROUP BY, ORDER BY) on its own line, columns indented by 4 spaces.
- Format the SQL query with proper indentation: each clause (SELECT, FROM, JOIN, WHERE, GROUP BY, ORDER BY) on its own line, with columns indented by 4 spaces.
- Use the same formatting style as the examples provided."""

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config=config or {})
        cfg = config or {}

        self.database_path: str = cfg.get("sqlite", {}).get("database_path", "db_olist.sqlite")

        self._llm = OpenAI(
            base_url=GROQ_URL,
            api_key=os.environ.get("GROQ_API_KEY"),
        )
        self.model: str = cfg.get("model", GROQ_MODEL)

        _ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        _chroma = chromadb.PersistentClient(
            path=cfg.get("chromadb", {}).get("persist_directory", "./chroma_memory")
        )
        self._collection = _chroma.get_or_create_collection(
            name="vanna_training",
            embedding_function=_ef,
        )
        log.info("Coleção carregada com %d documentos.", self._collection.count())

    # ── Métodos abstratos obrigatórios ──────────────────────────────────────────
    def system_message(self, message: str) -> dict:
        return {"role": "system", "content": message}

    def user_message(self, message: str) -> dict:
        return {"role": "user", "content": message}

    def assistant_message(self, message: str) -> dict:
        return {"role": "assistant", "content": message}

    def generate_embedding(self, data: str, **kwargs) -> list[float]:
        result = self._collection._embedding_function([data])
        return result[0]

    # ── Geração de SQL ────────────────────────────────────────────────────────
    def submit_prompt(self, prompt: str, **kwargs) -> str:
        resp = self._llm.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1200,
            stop=["#", "---"],
            stream=False,
        )
        return resp.choices[0].message.content.strip()

    def generate_sql(self, question: str, **kwargs) -> str:
        context = self._search_context(question)
        prompt  = self._build_prompt(question, context)
        raw     = self.submit_prompt(prompt)
        sql     = self._extract_sql(raw)
        log.info("SQL gerado:\n%s", sql)
        return sql

    # ── Vector store — adicionar ──────────────────────────────────────────────
    def add_ddl(self, ddl: str, **kwargs) -> str:
        doc_id = f"ddl_{uuid.uuid4().hex}"
        self._collection.add(documents=[f"[DDL]\n{ddl}"], ids=[doc_id], metadatas=[{"type": "ddl"}])
        log.info("DDL armazenado: %s", doc_id)
        return doc_id

    def add_documentation(self, doc: str, **kwargs) -> str:
        doc_id = f"doc_{uuid.uuid4().hex}"
        self._collection.add(documents=[f"[DOCUMENTATION]\n{doc}"], ids=[doc_id], metadatas=[{"type": "documentation"}])
        log.info("Documentação armazenada: %s", doc_id)
        return doc_id

    def add_question_sql(self, question: str, sql: str, **kwargs) -> str:
        doc_id = f"sql_{uuid.uuid4().hex}"
        self._collection.add(
            documents=[f"[SQL_EXAMPLE]\nPergunta: {question}\nSQL: {sql}"],
            ids=[doc_id],
            metadatas=[{"type": "sql_example"}],
        )
        log.info("Exemplo Q&A armazenado: %s", doc_id)
        return doc_id

    # ── Vector store — buscar ─────────────────────────────────────────────────
    def get_related_ddl(self, question: str, **kwargs) -> list[str]:
        return self._query_collection(question, doc_type="ddl")

    def get_related_documentation(self, question: str, **kwargs) -> list[str]:
        return self._query_collection(question, doc_type="documentation")

    def get_similar_question_sql(self, question: str, **kwargs) -> list[str]:
        return self._query_collection(question, doc_type="sql_example")

    # ── Execução SQL ──────────────────────────────────────────────────────────
    def run_sql(self, sql: str, **kwargs) -> pd.DataFrame:
        conn = sqlite3.connect(self.database_path)
        try:
            return pd.read_sql_query(sql, conn)
        except Exception as exc:
            log.error("Erro ao executar SQL: %s\nSQL: %s", exc, sql)
            raise
        finally:
            conn.close()

    # ── Training data ─────────────────────────────────────────────────────────
    def get_training_data(self, **kwargs) -> pd.DataFrame:
        results = self._collection.get(include=["documents", "metadatas"])
        return pd.DataFrame({
            "id":       results.get("ids", []),
            "type":     [m.get("type") for m in results.get("metadatas", [])],
            "document": results.get("documents", []),
        })

    def remove_training_data(self, id: str, **kwargs) -> bool:
        try:
            self._collection.delete(ids=[id])
            log.info("Documento removido: %s", id)
            return True
        except Exception as exc:
            log.error("Falha ao remover %s: %s", id, exc)
            return False

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _query_collection(self, question: str, doc_type: Optional[str] = None, n: int = 5) -> list[str]:
        total = self._collection.count()
        if total == 0:
            return []
        kwargs: dict = dict(query_texts=[question], n_results=min(n, total), include=["documents"])
        if doc_type:
            kwargs["where"] = {"type": doc_type}
        try:
            results = self._collection.query(**kwargs)
            return results.get("documents", [[]])[0]
        except Exception as exc:
            log.warning("Busca no ChromaDB falhou: %s", exc)
            return []

    def _search_context(self, question: str, n: int = 6) -> str:
        parts = (
            self._query_collection(question, "ddl",             n=8)
            + self._query_collection(question, "sql_example",   n=3)
            + self._query_collection(question, "documentation",  n=2)
        )
        seen, unique = set(), []
        for p in parts:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        return "\n\n".join(unique) if unique else "Nenhum schema disponível."

    def _build_prompt(self, question: str, context: str) -> str:
        preamble = self.config.get("sql_prompt_preamble", self.DEFAULT_PREAMBLE)
        return f"""### Instructions
{preamble}

### Task
Generate a SQL query to answer the following question:
`{question}`

### Database Schema
The following DDL statements, documentation and examples define the available tables.
Use ONLY these tables and columns:

{context}

### Answer
```sql"""

    @staticmethod
    def _extract_sql(raw: str) -> str:
        match = re.search(r"```(?:sql)?\s*(.*?)(?:```|$)", raw, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        for line in raw.splitlines():
            stripped = line.strip()
            if re.match(r"^(SELECT|WITH|INSERT|UPDATE|DELETE)\b", stripped, re.IGNORECASE):
                return stripped
        return raw.strip()

    def ask_and_run(self, question: str) -> Optional[pd.DataFrame]:
        try:
            sql = self.generate_sql(question)
            return self.run_sql(sql)
        except Exception as exc:
            log.error("ask_and_run falhou: %s", exc)
            return None


#===========================================================================================
#  get_vn — inicializa e treina (apenas se a coleção estiver vazia)
#===========================================================================================

def get_vn() -> MyVanna:
    vn = MyVanna(config={
        "sqlite":   {"database_path": os.path.join(BASE_DIR, "db_olist.sqlite")},
        "chromadb": {"persist_directory": os.path.join(BASE_DIR, "chroma_memory")},
        "model":    GROQ_MODEL,
    })

    # ── Treina apenas se a coleção estiver vazia (evita duplicatas) ────────────
    if vn._collection.count() > 0:
        log.info("Coleção já possui dados — pulando treinamento.")
        return vn

    # ── DDL ────────────────────────────────────────────────────────────────────
    ddl_df = vn.run_sql("""
        SELECT name, sql
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
    """)

    IGNORE = {"order_review_backup", "order_review_shorts"}
    training_cnt = 0
    for _, row in ddl_df.iterrows():
        tbl, ddl = row["name"], row["sql"]
        if tbl in IGNORE:
            print(f"[SKIP] ignorado: {tbl}")
            continue
        if isinstance(ddl, str) and ddl.strip():
            vn.add_ddl(ddl)
            training_cnt += 1
            print(f"[DDL] registrado: {tbl}")

    print(f"\n[ok] Total de DDLs treinados: {training_cnt}")

    # ── Documentação ───────────────────────────────────────────────────────────
    vn.add_documentation("Tabela `orders` contém pedidos, status, timestamps de compra e entrega.")
    vn.add_documentation("CRITICO: a tabela de clientes se chama `customer` (SEM o 's'). NUNCA escreva `customers`. Use sempre: FROM customer c ou JOIN customer c.")
    vn.add_documentation("Tabela `customer` contém informações dos clientes e CEP. ATENÇÃO: o nome é `customer`, não `customers`.")
    vn.add_documentation("Tabela `order_items` contém os itens de cada pedido, com preço e frete.")
    vn.add_documentation("Tabela `products` contém categorias e informações de produtos.")
    vn.add_documentation("Tabela `sellers` contém vendedores, localização e identificação.")
    vn.add_documentation("Tabela `order_payments` contém pagamentos de cada pedido.")
    vn.add_documentation("Tabela `order_reviews` contém avaliações de clientes sobre pedidos.")
    vn.add_documentation("A tabela `orders` se conecta à tabela `customer` (SEM 's') pela coluna `customer_id` usando INNER JOIN.")
    vn.add_documentation("A tabela `orders` se conecta à tabela `order_items` pela coluna `order_id` usando LEFT JOIN (um pedido pode ter mais de um item).")
    vn.add_documentation("A tabela `orders` se conecta à tabela `order_payments` pela coluna `order_id` usando LEFT JOIN (nem todo pedido tem pagamento completo registrado).")
    vn.add_documentation("A tabela `orders` se conecta à tabela `order_reviews` pela coluna `order_id` usando LEFT JOIN (nem todo pedido possui review).")
    vn.add_documentation("A tabela `order_items` se conecta à tabela `products` pela coluna `product_id` usando LEFT JOIN (pois alguns produtos podem não estar catalogados).")
    vn.add_documentation("A tabela `order_items` se conecta à tabela `sellers` pela coluna `seller_id` usando INNER JOIN.")
    vn.add_documentation("A tabela `sellers` se conecta à tabela `geolocation` pela coluna `zip_code_prefix` usando INNER JOIN.")
    vn.add_documentation("A tabela `customer` (SEM 's') se conecta à tabela `geolocation` pela coluna `zip_code_prefix` usando INNER JOIN.")
    vn.add_documentation("Sempre utilize a função strftime no formato '%Y-%m' para gerar ano e mês no SQLite.")
    vn.add_documentation("Nunca utilize '%y-%m' ou outros formatos de strftime, apenas '%Y-%m'.")
    vn.add_documentation("Sempre usar DISTINCT para contar pedidos únicos.")
    vn.add_documentation("Sempre coloque um alias após o nome da tabela e use ele para referenciar as colunas. Por exemplo: orders o, order_items oi.")
    vn.add_documentation("Sempre coloque o alias nas condições de JOIN. Por exemplo: o.order_id = oi.order_id.")
    print("[ok] Documentação treinada.")

    # ── Exemplos SQL ───────────────────────────────────────────────────────────
    vn.add_question_sql(
        question="Calcule o GMV (soma do price) e o número de pedidos por mês de compra.",
        sql="""
            SELECT
                STRFTIME('%Y-%m', o.order_purchase_timestamp) AS year_month,
                COUNT(DISTINCT o.order_id)                    AS orders_cnt,
                SUM(i.price)                                  AS gmv
            FROM orders o
            LEFT JOIN order_items i ON i.order_id = o.order_id
            GROUP BY year_month
            ORDER BY year_month
        """,
    )

    vn.add_question_sql(
        question="Liste as 5 categorias com mais itens vendidos (quantidade de linhas em order_items).",
        sql="""
            SELECT
                p.product_category_name,
                COUNT(*) AS itens_vendidos
            FROM order_items i
            LEFT JOIN products p ON p.product_id = i.product_id
            GROUP BY p.product_category_name
            ORDER BY itens_vendidos DESC
            LIMIT 5
        """,
    )

    vn.add_question_sql(
        question="Calcule o valor médio de pagamento por tipo de pagamento.",
        sql="""
            SELECT
                op.payment_type,
                AVG(op.payment_value) AS avg_payment_value
            FROM order_payments op
            GROUP BY payment_type
            ORDER BY avg_payment_value DESC
        """,
    )

    vn.add_question_sql(
        question="Tempo médio de entrega em dias por estado do cliente.",
        sql="""
            SELECT
                c.customer_state,
                AVG(
                    julianday(o.order_delivered_customer_date) -
                    julianday(o.order_purchase_timestamp)
                ) AS avg_delivery_days
            FROM orders o
            INNER JOIN customer c ON c.customer_id = o.customer_id
            WHERE o.order_delivered_customer_date IS NOT NULL
            GROUP BY c.customer_state
            ORDER BY avg_delivery_days
        """,
    )

    vn.add_question_sql(
        question="Taxa de cancelamento por mês.",
        sql="""
            SELECT
                STRFTIME('%Y-%m', o.order_purchase_timestamp) AS year_month,
                COUNT(*)                                       AS orders_cnt,
                CAST(
                    SUM(CASE WHEN o.order_status = 'canceled' THEN 1 ELSE 0 END)
                    AS REAL
                ) / COUNT(*) AS cancel_rate
            FROM orders o
            GROUP BY year_month
        """,
    )

    vn.add_question_sql(
        question="Para cada seller, calcule o GMV total e o número de pedidos únicos.",
        sql="""
            SELECT
                oi.seller_id,
                COUNT(DISTINCT o.order_id) AS orders_cnt,
                ROUND(SUM(oi.price), 2)    AS gmv
            FROM orders o
            LEFT JOIN order_items oi ON oi.order_id = o.order_id
            GROUP BY oi.seller_id
            ORDER BY gmv DESC, orders_cnt DESC
        """,
    )

    vn.add_question_sql(
        question="Top 3 sellers por GMV em cada mês usando window function.",
        sql="""
            WITH seller_month AS (
                SELECT
                    STRFTIME('%Y-%m', o.order_purchase_timestamp) AS year_month,
                    oi.seller_id,
                    SUM(oi.price) AS gmv
                FROM orders o
                LEFT JOIN order_items oi ON oi.order_id = o.order_id
                GROUP BY year_month, oi.seller_id
            ),
            ranked AS (
                SELECT
                    year_month,
                    seller_id,
                    gmv,
                    ROW_NUMBER() OVER (
                        PARTITION BY year_month ORDER BY gmv DESC
                    ) AS rn
                FROM seller_month
            )
            SELECT year_month, seller_id, gmv, rn
            FROM ranked
            WHERE rn <= 3
            ORDER BY year_month, rn, gmv DESC
        """,
    )

    vn.add_question_sql(
        question="GMV mensal e GMV acumulado móvel de 3 meses.",
        sql="""
            WITH monthly AS (
                SELECT
                    STRFTIME('%Y-%m', o.order_purchase_timestamp) AS year_month,
                    SUM(i.price)                                   AS gmv_mth
                FROM orders o
                JOIN order_items i ON i.order_id = o.order_id
                GROUP BY year_month
            )
            SELECT
                year_month,
                gmv_mth,
                SUM(gmv_mth) OVER (
                    ORDER BY year_month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS gmv_3m_rolling
            FROM monthly
            ORDER BY year_month
        """,
    )

    vn.add_question_sql(
        question="Percentual de pedidos entregues com atraso por estado do cliente (top 10 por volume).",
        sql="""
            WITH late_table AS (
                SELECT
                    g.geolocation_state AS customer_state,
                    COUNT(o.order_id)   AS orders_cnt,
                    SUM(
                        CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date
                        THEN 1 ELSE 0 END
                    ) AS late_delivery
                FROM orders o
                INNER JOIN customer c ON c.customer_id = o.customer_id
                INNER JOIN geolocation g ON g.geolocation_zip_code_prefix = c.customer_zip_code_prefix
                GROUP BY g.geolocation_state
            )
            SELECT
                customer_state,
                orders_cnt,
                late_delivery,
                CAST(late_delivery AS REAL) / orders_cnt AS late_delivery_rate
            FROM late_table
            ORDER BY orders_cnt DESC
            LIMIT 10
        """,
    )

    vn.add_question_sql(
        question="Participação de GMV por categoria dentro de cada mês (share % por mês).",
        sql="""
            WITH item_month_cat AS (
                SELECT
                    STRFTIME('%Y-%m', o.order_purchase_timestamp) AS year_month,
                    p.product_category_name,
                    SUM(oi.price) AS gmv
                FROM orders o
                LEFT JOIN order_items oi ON oi.order_id = o.order_id
                INNER JOIN products p ON p.product_id = oi.product_id
                GROUP BY year_month, p.product_category_name
            ),
            with_share AS (
                SELECT
                    year_month,
                    product_category_name,
                    gmv,
                    SUM(gmv) OVER (PARTITION BY year_month) AS gmv_month_total
                FROM item_month_cat
            )
            SELECT
                year_month,
                product_category_name,
                gmv,
                CASE
                    WHEN gmv_month_total = 0 THEN 0.0
                    ELSE gmv * 1.0 / gmv_month_total
                END AS gmv_share
            FROM with_share
            ORDER BY year_month, gmv DESC
        """,
    )

    print(f"[ok] {10} exemplos SQL treinados com sucesso.")
    return vn