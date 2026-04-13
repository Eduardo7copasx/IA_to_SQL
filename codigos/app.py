import streamlit as st
import pandas as pd
from vn_client import get_vn

# ── Configurações de Página ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Vanna Training",
    layout="wide",
    page_icon=":robot_face:",
)
st.title("Consulta SQL via Linguagem Natural")
st.markdown("Digita sua pergunta em linguagem natural e receba a resposta em SQL.")

# ── Cliente do Vanna (cached para não reinicializar a cada interação) ─────────
@st.cache_resource
def load_vn():
    return get_vn()

vn = load_vn()

# ── Entrada do usuário ────────────────────────────────────────────────────────
question = st.text_input("Digite sua pergunta:")

if st.button("Executar consulta"):
    if not question.strip():
        st.warning("Por favor, digite uma pergunta.")
    else:
        try:
            sql = vn.generate_sql(question=question)
            st.code(sql, language="sql")

            df = vn.run_sql(sql)
            st.success(f"{len(df)} linhas retornadas.")
            st.dataframe(df, use_container_width=True)

            # ── Exportar CSV ──────────────────────────────────────────────────
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="data.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"Erro ao executar consulta: {e}")