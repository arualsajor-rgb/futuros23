"""Exploración y preparación interactiva de exportaciones CIF23 de Qualtrics."""

import csv
import io
import json

import pandas as pd
import plotly.express as px
import streamlit as st

ITEMS = [f"Q7_{i}" for i in range(1, 21)]
DATES = ["StartDate", "EndDate", "RecordedDate"]
NUMBERS = ["Progress", "Duration (in seconds)", *ITEMS]
PRIVATE = [
    "IPAddress", "ResponseId", "RecipientLastName", "RecipientFirstName",
    "RecipientEmail", "ExternalReference", "LocationLatitude", "LocationLongitude",
    "Q13",
]
REQUIRED = {"RecordedDate", "ResponseId", "Finished", "Progress",
            "Duration (in seconds)", "Q10_edad", "Q10_nivel_educativo", *ITEMS}


def parse_csv(raw):
    """Preserva los códigos originales y separa las dos columnas llamadas Q10."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            source = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("No se pudo leer la codificación del CSV.")
    delimiter = max((",", ";", "\t"), key=lambda sep: source.splitlines()[0].count(sep)) if source.strip() else ","
    rows = [row for row in csv.reader(io.StringIO(source), delimiter=delimiter, strict=True) if row]
    if not rows:
        raise ValueError("El archivo está vacío.")
    header = [value.strip() for value in rows[0]]
    rows = rows[1:]
    if any(len(row) != len(header) for row in rows):
        raise ValueError("Hay filas con un número de campos distinto al encabezado.")

    labels = header.copy()
    metadata = [{} for _ in header]
    if len(rows) >= 2 and any('"ImportId"' in value for value in rows[1]):
        labels = rows.pop(0)
    if rows and any('"ImportId"' in value for value in rows[0]):
        metadata = [json.loads(value) if value.strip() else {} for value in rows.pop(0)]

    names = []
    seen = {}
    for index, name in enumerate(header):
        seen[name] = seen.get(name, 0) + 1
        unique = name or f"Columna_{index + 1}"
        if name == "Q10":
            import_id = metadata[index].get("ImportId")
            if import_id == "QID10" or (not import_id and seen[name] == 1):
                unique = "Q10_edad"
            elif import_id == "QID11" or (not import_id and seen[name] == 2):
                unique = "Q10_nivel_educativo"
        if unique in names:
            base, suffix = unique, 2
            while unique in names:
                unique = f"{base}_{suffix}"
                suffix += 1
        names.append(unique)
    missing = sorted(REQUIRED.difference(names))
    if missing:
        raise ValueError("Faltan columnas de CIF23: " + ", ".join(missing))
    data = pd.DataFrame(rows, columns=names, dtype="string")
    return data, dict(zip(names, labels))


def normalize(data, missing_tokens, additional_numbers):
    clean = data.copy()
    for column in clean:
        values = clean[column].str.strip()
        clean[column] = values.mask(values.str.casefold().isin(missing_tokens))
    invalid = {}
    for column in dict.fromkeys([*NUMBERS, *additional_numbers]):
        if column in clean:
            values = clean[column]
            parsed = pd.to_numeric(values.str.replace(",", ".", regex=False), errors="coerce")
            parsed = parsed.mask(parsed.isin([float("inf"), float("-inf")]))
            invalid[column] = int((values.notna() & parsed.isna()).sum())
            clean[column] = parsed.astype("Float64")
    for column in DATES:
        if column in clean:
            values = clean[column]
            parsed = pd.to_datetime(values, errors="coerce", format="mixed")
            invalid[column] = int((values.notna() & parsed.isna()).sum())
            clean[column] = parsed
    return clean, invalid


def adjust(series, method, action, factor=1.5, lower=None, upper=None):
    values = series.dropna()
    if method == "IQR":
        if len(values) < 4:
            return series, 0, None, None
        q1, q3 = values.quantile([0.25, 0.75])
        if q1 == q3:
            return series, 0, None, None
        lower, upper = q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)
    if lower > upper:
        raise ValueError("El límite inferior debe ser menor o igual al superior.")
    flags = ((series < lower) | (series > upper)).fillna(False)
    if action == "Recortar a los límites":
        series = series.clip(lower, upper)
    elif action == "Convertir en faltante":
        series = series.mask(flags)
    return series, int(flags.sum()), lower, upper


def impute(series, method, constant=None):
    if method == "Valor fijo":
        value = constant
    elif series.dropna().empty:
        return series, 0
    elif method == "Moda":
        value = series.mode().iloc[0]
    elif method == "Mediana":
        value = series.median()
    else:
        value = series.mean()
    filled = series.fillna(value)
    return filled, int(filled.notna().sum() - series.notna().sum())


def explore(reference, result, labels):
    source = st.radio("Base para explorar", ["Procesada", "Original tipificada"],
                      horizontal=True)
    data = result if source == "Procesada" else reference
    if data.empty:
        st.info("Esta base no tiene filas o columnas para explorar.")
        return
    numeric = list(data.select_dtypes(include="number").columns)
    dates = list(data.select_dtypes(include="datetime").columns)
    categories = [name for name in data if name not in numeric + dates]
    charts = ["Faltantes"]
    if categories or numeric:
        charts.append("Frecuencias")
    if numeric:
        charts.extend(["Histograma", "Caja"])
    if len(numeric) >= 2:
        charts.extend(["Dispersión", "Correlación"])
    if dates:
        charts.append("Tendencia temporal")
    chart = st.selectbox("Visualización", charts)
    label = lambda name: f"{name} · {labels[name]}" if labels.get(name, name) != name else name
    if chart == "Faltantes":
        profile = data.isna().mean().mul(100).sort_values().rename("Porcentaje").rename_axis("Columna").reset_index()
        fig = px.bar(profile, x="Porcentaje", y="Columna", orientation="h", height=max(400, 21 * len(profile)))
    elif chart == "Frecuencias":
        name = st.selectbox("Variable", categories + numeric, format_func=label)
        limit = st.selectbox("Categorías visibles", [10, 20, 50])
        counts = data[name].astype("string").fillna("(Sin dato)").value_counts().head(limit)
        counts = counts.rename("Respuestas").rename_axis("Valor").reset_index()
        fig = px.bar(counts, x="Valor", y="Respuestas")
        fig.update_xaxes(type="category")
    elif chart in ("Histograma", "Caja", "Dispersión"):
        name = st.selectbox("Variable", numeric, format_func=label)
        group = st.selectbox("Agrupar por", [None, *categories], format_func=lambda x: label(x) if x else "Sin agrupación")
        values = data.dropna(subset=[name]).copy()
        if group:
            values[group] = values[group].fillna("(Sin dato)")
        if chart == "Histograma":
            bins = st.selectbox("Intervalos", [5, 10, 20, 30, 50], index=1)
            fig = px.histogram(values, x=name, color=group, nbins=bins)
        elif chart == "Caja":
            points = st.selectbox("Puntos visibles", ["atípicos", "todos", "ninguno"])
            fig = px.box(values, y=name, x=group, points={"atípicos": "outliers", "todos": "all", "ninguno": False}[points])
        else:
            other = st.selectbox("Variable del eje Y", [col for col in numeric if col != name], format_func=label)
            fig = px.scatter(values, x=name, y=other, color=group, opacity=0.65)
    elif chart == "Correlación":
        columns = st.multiselect("Variables", numeric, default=numeric[:8], format_func=label)
        method = st.selectbox("Coeficiente", ["spearman", "pearson"])
        if len(columns) < 2:
            st.info("Selecciona al menos dos variables.")
            return
        matrix = data[columns].corr(method=method, min_periods=3)
        fig = px.imshow(matrix, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f")
    else:
        date = st.selectbox("Fecha", dates, format_func=label)
        period = st.selectbox("Frecuencia", ["Día", "Semana", "Mes"])
        metric = st.selectbox("Indicador", [None, *numeric],
                              format_func=lambda x: f"Promedio de {label(x)}" if x else "Número de respuestas")
        series = data.dropna(subset=[date]).set_index(date)
        frequency = {"Día": "D", "Semana": "W", "Mes": "MS"}[period]
        if metric:
            trend = series[metric].resample(frequency).mean().rename("Promedio")
        else:
            trend = series.resample(frequency).size().rename("Respuestas")
        fig = px.line(trend.reset_index(), x=date, y=trend.name, markers=True)
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Estadísticos descriptivos"):
        if numeric:
            st.dataframe(data[numeric].describe().T)
        st.caption("Edad y nivel educativo se conservan como códigos. Usa frecuencias para explorar sus categorías.")


def main():
    st.set_page_config(page_title="Explorador CIF23", layout="wide")
    st.title("Explorador CIF23")
    st.caption("Prepara y explora las respuestas de la encuesta de conciencia de futuros.")
    uploaded = st.file_uploader("Selecciona o arrastra un CSV de Qualtrics", type=["csv"])
    if uploaded is None:
        return
    try:
        raw, labels = parse_csv(uploaded.getvalue())
    except (ValueError, csv.Error) as error:
        st.error(str(error))
        return

    with st.sidebar:
        st.header("Preparación")
        complete = st.checkbox("Solo respuestas finalizadas")
        progress = st.slider("Progreso mínimo (%)", 0, 100, 0)
        deduplicate = st.selectbox("Duplicados", ["Conservar", "Por ResponseId", "Filas idénticas"])
        tokens = st.text_input("Códigos adicionales de faltantes (separados por |)")
        extra_numbers = st.multiselect("Convertir otras columnas a número",
                                       [col for col in raw if col not in NUMBERS + DATES + PRIVATE])
        privacy = st.checkbox("Excluir identificadores y ubicación", value=True)
    missing_tokens = {"", *(token.strip().casefold() for token in tokens.split("|"))}
    reference, invalid = normalize(raw, missing_tokens, extra_numbers)
    result = reference.copy()
    audit = []
    def record(operation, count, column="", detail=""):
        audit.append(dict(Operación=operation, Columna=column, Cantidad=count, Detalle=detail))

    for column, count in invalid.items():
        if count:
            record("Conversión inválida a faltante", count, column)
    if complete:
        before = len(result)
        finished = result["Finished"].str.casefold().isin(["1", "true", "sí", "si", "yes"])
        result = result.loc[finished].copy()
        record("Filas excluidas por estado", before - len(result))
    if progress:
        before = len(result)
        result = result.loc[result["Progress"].ge(progress).fillna(False)].copy()
        record("Filas excluidas por progreso", before - len(result))
    if deduplicate != "Conservar":
        before = len(result)
        if deduplicate == "Por ResponseId":
            repeated = result["ResponseId"].notna() & result["ResponseId"].duplicated()
            result = result.loc[~repeated].copy()
        else:
            result = result.drop_duplicates().copy()
        record("Filas duplicadas excluidas", before - len(result))

    hidden = [column for column in PRIVATE if column in result] if privacy else []
    reference = reference.drop(columns=hidden)
    result = result.drop(columns=hidden)
    clean_tab, eda_tab, export_tab = st.tabs(["Reglas de limpieza", "Exploración", "Comparación y descarga"])
    with clean_tab:
        st.subheader("Columnas y valores")
        excluded = st.multiselect("Columnas que quieres excluir del resultado", result.columns)
        result = result.drop(columns=excluded)
        rename = {}
        for column in st.multiselect("Columnas que quieres renombrar", result.columns):
            rename[column] = st.text_input(f"Nuevo nombre para {column}", column, key=f"rename:{column}").strip()
        recode = st.multiselect("Columnas en las que quieres reemplazar un valor", result.columns)
        for column in recode:
            with st.expander(f"Reemplazar en {column}", expanded=True):
                left, right = st.columns(2)
                old = left.text_input("Valor actual", key=f"old:{column}").strip()
                new = right.text_input("Valor nuevo", key=f"new:{column}").strip()
                if old:
                    try:
                        if column in DATES:
                            old = pd.Timestamp(old)
                            new = pd.Timestamp(new) if new else pd.NaT
                        elif pd.api.types.is_numeric_dtype(result[column]):
                            old = float(old.replace(",", "."))
                            new = float(new.replace(",", ".")) if new else pd.NA
                        else:
                            new = new or pd.NA
                        matches = result[column].eq(old).fillna(False)
                        result.loc[matches, column] = new
                        record("Valores reemplazados", int(matches.sum()), column)
                    except (ValueError, TypeError, OverflowError):
                        st.warning(f"{column}: el reemplazo debe respetar el tipo de la columna.")

        st.subheader("Atípicos")
        st.caption("Selecciona las variables que quieres revisar. Para ítems de escala, puedes comprobar el rango de 1 a 5.")
        numeric = list(result.select_dtypes(include="number").columns)
        for column in st.multiselect("Variables para revisar atípicos", numeric):
            with st.expander(column, expanded=True):
                method = st.selectbox("Método", ["Límites manuales", "IQR"], key=f"method:{column}")
                action = st.selectbox("Acción", ["Solo contar", "Recortar a los límites", "Convertir en faltante"], key=f"action:{column}")
                params = {}
                if method == "IQR":
                    params["factor"] = st.number_input("Multiplicador del IQR", 0.1, 20.0, 1.5, step=0.1, key=f"factor:{column}")
                else:
                    observed = result[column].dropna()
                    lo, hi = (1.0, 5.0) if column in ITEMS else (
                        (float(observed.min()), float(observed.max())) if not observed.empty else (0.0, 1.0)
                    )
                    left, right = st.columns(2)
                    params["lower"] = left.number_input("Límite inferior", value=lo, key=f"lower:{column}")
                    params["upper"] = right.number_input("Límite superior", value=hi, key=f"upper:{column}")
                try:
                    result[column], count, lower, upper = adjust(result[column], method, action, **params)
                    if lower is None:
                        st.info("IQR no calculable con menos de cuatro datos válidos o con rango intercuartílico cero.")
                    else:
                        st.caption(f"{count} fuera del intervalo [{lower:g}, {upper:g}].")
                        record("Atípicos detectados", count, column, f"{method} · {action} · [{lower:g}, {upper:g}]")
                except ValueError as error:
                    st.warning(str(error))

        st.subheader("Imputación")
        st.caption("Se aplica después del ajuste de atípicos. La moda conserva categorías y niveles observados.")
        candidates = [col for col in result if col not in DATES + PRIVATE and result[col].isna().any()]
        for column in st.multiselect("Columnas con faltantes que quieres imputar", candidates):
            with st.expander(column, expanded=True):
                choices = ["Moda", "Valor fijo"]
                if column in numeric:
                    choices += ["Mediana", "Media"]
                method = st.selectbox("Método de imputación", choices, key=f"impute:{column}")
                value = None
                if method == "Valor fijo":
                    if column in numeric:
                        value = st.number_input("Valor de imputación", value=1.0 if column in ITEMS else 0.0, key=f"fixed:{column}")
                    else:
                        value = st.text_input("Valor de imputación", key=f"fixed:{column}").strip()
                        if not value:
                            st.caption("Ingresa un valor para aplicar la imputación.")
                            continue
                result[column], count = impute(result[column], method, value)
                if not count:
                    st.caption("La columna no tiene valores observados para calcular este método.")
                record("Faltantes imputados", count, column, method)
        proposed = [rename.get(col, col) for col in result]
        if all(proposed) and len(set(proposed)) == len(proposed):
            result = result.rename(columns=rename)
        else:
            st.warning("Usa nombres únicos y no vacíos para aplicar los cambios de encabezado.")
            rename = {}

    with eda_tab:
        explore(reference, result, {**labels, **{new: labels[old] for old, new in rename.items()}})
    with export_tab:
        left, middle, right = st.columns(3)
        left.metric("Respuestas cargadas", len(raw))
        middle.metric("Respuestas procesadas", len(result), delta=len(result) - len(raw))
        right.metric("Columnas del resultado", len(result.columns))
        st.subheader("Calidad por columna")
        report = pd.DataFrame([
            {"Columna original": col, "Columna final": rename.get(col, col),
             "Faltantes originales": int(reference[col].isna().sum()),
             "Faltantes finales": int(result[rename.get(col, col)].isna().sum())}
            for col in reference if col not in excluded
        ])
        st.caption("Los faltantes originales se cuentan tras la tipificación y antes de filtrar filas.")
        st.dataframe(report, hide_index=True)
        if audit:
            st.subheader("Registro de cambios")
            st.dataframe(pd.DataFrame(audit), hide_index=True)
        st.subheader("Vista previa")
        st.dataframe(result.head(100), hide_index=True)
        if len(result.columns):
            st.download_button("Descargar CSV procesado", result.to_csv(index=False).encode("utf-8-sig"),
                               file_name="cif23_procesado.csv", mime="text/csv")
        if audit:
            st.download_button("Descargar registro de cambios", pd.DataFrame(audit).to_csv(index=False).encode("utf-8-sig"),
                               file_name="cif23_cambios.csv", mime="text/csv")
    with st.expander("Diccionario de variables"):
        st.dataframe(pd.DataFrame({"Variable": list(reference),
                                  "Etiqueta del cuestionario": [labels[col] for col in reference]}), hide_index=True)


if __name__ == "__main__":
    main()
