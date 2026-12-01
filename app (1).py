"""Exploración y preparación interactiva de exportaciones CIF23 de Qualtrics."""

import csv
import io
import json
import math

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
    encodings = ("utf-16",) if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            source = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("No se pudo leer la codificación del CSV.")
    if not source.strip():
        raise ValueError("El archivo está vacío.")
    source = source.lstrip("\r\n")
    # Donde lo permita el encabezado, identifica el separador por sus campos.
    for delimiter in (",", ";", "\t"):
        reader = csv.reader(io.StringIO(source), delimiter=delimiter, strict=True)
        try:
            header = [value.strip() for value in next(reader)]
        except csv.Error:
            continue
        if {"ResponseId", "Progress", "Q7_1"}.issubset(header):
            break
    else:
        raise ValueError("No se encontró el encabezado CIF23. Carga la exportación CSV de Qualtrics.")
    rows = []
    for row in reader:
        if not any(value.strip() for value in row):
            continue
        if len(row) != len(header):
            raise ValueError(
                f"El registro que termina en la línea {reader.line_num} "
                f"tiene {len(row)} campos. Se esperaban {len(header)}."
            )
        rows.append(row)

    labels = header.copy()
    metadata = [{} for _ in header]
    def is_metadata(row):
        return any(value.lstrip().startswith("{") and '"ImportId"' in value for value in row[:9])

    has_labels = len(rows) >= 2 and is_metadata(rows[1])
    if has_labels:
        labels = rows.pop(0)
    if rows and is_metadata(rows[0]):
        for index, value in enumerate(rows.pop(0)):
            if value.lstrip().startswith("{"):
                decoded = json.loads(value)
                if isinstance(decoded, dict):
                    metadata[index] = decoded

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
