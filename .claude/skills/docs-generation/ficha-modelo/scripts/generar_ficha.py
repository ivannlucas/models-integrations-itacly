#!/usr/bin/env python3
"""
Genera una ficha técnica o funcional de modelo DatagIA a partir de un JSON
de datos y la plantilla docxtpl correspondiente.

Uso:
    python3 generar_ficha.py --tipo tecnica   --datos datos_a35.json \
        --out a35_ficha_tecnica_v2.docx
    python3 generar_ficha.py --tipo funcional --datos datos_a35.json \
        --out a35_ficha_funcional_v2.docx

El JSON de datos debe seguir el esquema descrito en reference/esquema_datos.md.
Un mismo fichero de datos puede alimentar ambas plantillas: cada plantilla
solo usa las claves que necesita e ignora el resto.
"""

import argparse
import json
import re
import sys
import zipfile
import shutil
from pathlib import Path

from docxtpl import DocxTemplate

SKILL_DIR = Path(__file__).resolve().parent.parent
TEMPLATES = {
    "tecnica": SKILL_DIR / "assets" / "ficha_tecnica_template.docx",
    "funcional": SKILL_DIR / "assets" / "ficha_funcional_template.docx",
}


def fix_ns_prefix(path):
    """docxtpl necesita que document.xml use el prefijo 'w:' para el
    namespace de wordprocessingml. Si el motor de renderizado deja algún
    prefijo genérico (ns0, ns1...) para ese namespace, lo normalizamos."""
    tmp = str(path) + ".tmp"
    with zipfile.ZipFile(path, "r") as zin:
        names = zin.namelist()
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            for name in names:
                data = zin.read(name)
                if name == "word/document.xml":
                    text = data.decode("utf-8")
                    if "xmlns:w=" not in text:
                        m = re.search(
                            r'xmlns:(ns\d+)="http://schemas\.openxmlformats\.org/'
                            r'wordprocessingml/2006/main"',
                            text,
                        )
                        if m:
                            prefix = m.group(1)
                            text = text.replace(f"xmlns:{prefix}=", "xmlns:w=")
                            text = text.replace(f"{prefix}:", "w:")
                    data = text.encode("utf-8")
                zout.writestr(name, data)
    shutil.move(tmp, path)


_TEXT_RE = re.compile(r"<w:t(?:\s[^>]*)?>[^<]*[^\s<]")


def _top_level_elements(body):
    """(inicio, fin) de cada w:p / w:tbl / w:sectPr de primer nivel de ``body``."""
    spans, depth, start = [], 0, None
    for m in re.finditer(r"<(/?)w:(?:p|tbl|sectPr)\b[^>]*?(/?)>", body):
        closing, self_closing = m.group(1), m.group(2)
        if self_closing:
            if depth == 0:
                spans.append((m.start(), m.end()))
        elif not closing:
            if depth == 0:
                start = m.start()
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                spans.append((start, m.end()))
    return spans


def quitar_paginas_en_blanco(path):
    """Las plantillas dejan, tras la portada, párrafos vacíos con 3 saltos de página
    más antes de "1. ...", que producen 3 páginas en blanco. Se eliminan los párrafos
    de primer nivel sin texto ni dibujo entre el párrafo de portada (salto de página +
    dibujo) y el primer elemento con contenido."""
    tmp = str(path) + ".tmp"
    with zipfile.ZipFile(path, "r") as zin:
        xml = zin.read("word/document.xml").decode("utf-8")
        b0 = xml.find("<w:body>") + len("<w:body>")
        body = xml[b0:]
        spans = _top_level_elements(body)
        cover = next(
            (i for i, (s, e) in enumerate(spans)
             if 'w:type="page"' in body[s:e] and "<w:drawing" in body[s:e]),
            None,
        )
        if cover is None:
            return
        drop = []
        for s, e in spans[cover + 1:]:
            el = body[s:e]
            if not el.startswith("<w:p") or _TEXT_RE.search(el) or "<w:drawing" in el:
                break
            drop.append((s, e))
        if not drop:
            return
        body = body[:drop[0][0]] + body[drop[-1][1]:]
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "word/document.xml":
                    data = (xml[:b0] + body).encode("utf-8")
                zout.writestr(item, data)
    shutil.move(tmp, path)


def main():
    """Renderiza la plantilla elegida con los datos JSON y guarda el .docx de salida."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tipo", required=True, choices=["tecnica", "funcional"])
    ap.add_argument("--datos", required=True, help="Fichero JSON con los datos del modelo")
    ap.add_argument("--out", required=True, help="Ruta del .docx de salida")
    ap.add_argument("--template", help="Ruta alternativa a la plantilla (por defecto usa assets/)")
    args = ap.parse_args()

    template_path = Path(args.template) if args.template else TEMPLATES[args.tipo]
    if not template_path.exists():
        sys.exit(f"No se encuentra la plantilla: {template_path}")

    with open(args.datos, encoding="utf-8") as f:
        ctx = json.load(f)

    tpl = DocxTemplate(str(template_path))
    tpl.render(ctx, autoescape=True)
    tpl.save(args.out)
    fix_ns_prefix(args.out)
    quitar_paginas_en_blanco(args.out)
    print(f"OK: generado {args.out}")


if __name__ == "__main__":
    main()
