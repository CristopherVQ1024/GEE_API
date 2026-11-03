"""Fotointerpretación de los conjuntos mddfoto y mddfoto23 (Madre de Dios).

    .venv-gpu/bin/streamlit run label_foto.py

Modo test: parches de los bloques de test, a ciegas, sin sugerencias. Es la verdad de terreno.
Modo revisar: parches de entrenamiento que Claude marcó sí o dudoso, más una muestra de sus no y otro.
Las respuestas van a data/<conjunto>/labels_usuario.csv; se puede cerrar y retomar.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"
CONJUNTOS = {"Concesiones 2023→2024": "mddfoto23", "Todos los paisajes 2024→2025": "mddfoto"}
OPCIONES = {"Sí, tala selectiva": "si", "No, sin cambio": "no", "Otro cambio": "otro", "Dudoso": "dudoso"}
GUIA = """
**Sí**: claros pequeños y dispersos dentro del bosque, caminos de extracción delgados o patios de acopio
que aparecen entre el primer y el segundo año del montaje. El bosque alrededor sigue en pie.

**Otro**: cambio que no es tala selectiva, como chacra, roza o pasto nuevo, minería, río que cambió de
cauce, carretera ancha o nube.

**No**: no se ve cambio entre los dos años.

**Dudoso**: no se puede decidir con estas imágenes. Úsalo sin miedo, esos parches no se usan.

Esri trae alta resolución pero la fecha es de publicación, no de captura: si las dos Esri son iguales,
la zona no se actualizó. El enlace a Google Earth tiene el historial de imágenes con fecha.
"""


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["patch_id", "label", "nota"])


def save(pid: str, val: str, nota: str) -> None:
    df = load(USER)
    df = df[df.patch_id != pid]
    pd.concat([df, pd.DataFrame([{"patch_id": pid, "label": val, "nota": nota}])]).to_csv(USER, index=False)


def cola(meta: pd.DataFrame, modo: str) -> pd.DataFrame:
    if modo.startswith("Test"):
        return meta[meta.split == "test"].sample(frac=1, random_state=3)
    cl = load(CLAUDE).set_index("patch_id")["label"]
    tr = meta[(meta.split == "train") & meta.patch_id.isin(cl.index)].copy()
    tr["sug"] = tr.patch_id.map(cl)
    rev = tr[tr.sug.isin(["si", "dudoso"])]
    resto = tr[~tr.sug.isin(["si", "dudoso"])]
    return pd.concat([rev, resto.sample(min(len(resto), 15), random_state=3)])


st.set_page_config(layout="wide", page_title="Fotointerpretación MDD")
ROOT = DATA / CONJUNTOS[st.sidebar.radio("Conjunto", list(CONJUNTOS))]
META, USER, CLAUDE = ROOT / "metadata.csv", ROOT / "labels_usuario.csv", ROOT / "labels_claude.csv"
if not META.exists():
    st.error(f"Falta {META.relative_to(DATA.parent)}: corre `python -m src.mdd_foto build`.")
    st.stop()
meta = pd.read_csv(META)
modo = st.sidebar.radio("Modo", ["Test (a ciegas)", "Revisar sugerencias de Claude (train)"])
with st.sidebar.expander("Qué marcar", expanded=True):
    st.markdown(GUIA)
q = cola(meta, modo)
if q.empty:
    st.info("Todavía no hay sugerencias de Claude para revisar.")
    st.stop()
done = load(USER)
hechos = q.patch_id.isin(done.patch_id)
st.progress(float(hechos.mean()) if len(q) else 1.0, text=f"{hechos.sum()}/{len(q)} etiquetados")
if st.sidebar.button("Deshacer el último") and len(done):
    done.iloc[:-1].to_csv(USER, index=False)
    st.rerun()
pend = q[~hechos]
if pend.empty:
    st.success("Listo, todos etiquetados en este modo.")
    st.stop()

row = pend.iloc[0]
pid = row.patch_id
st.subheader(pid)
if "sug" in row and isinstance(row.sug, str):
    st.info(f"Sugerencia de Claude: **{row.sug}**. Confírmala o corrígela.")
png = ROOT / "chips" / f"{pid}.png"
if png.exists():
    st.image(str(png), width="stretch")
else:
    st.warning("Este parche aún no tiene montaje.")
st.markdown(f"[Abrir en Google Earth](https://earth.google.com/web/@{row.lat_center},{row.lon_center},300a,3000d,35y,0h,0t,0r)"
            f" · [Google Maps satélite](https://www.google.com/maps/@{row.lat_center},{row.lon_center},2600m/data=!3m1!1e3)")
nota = st.text_input("Nota opcional", key=f"n{pid}")
cols = st.columns(len(OPCIONES))
for c, (txt, val) in zip(cols, OPCIONES.items()):
    if c.button(txt, width="stretch", key=f"{pid}{val}"):
        save(pid, val, nota)
        st.rerun()
