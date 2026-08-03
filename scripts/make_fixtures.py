"""Generate the synthetic invoice fixtures that ship in `inbox/`.

Committed so fixtures are reproducible rather than opaque binaries: anyone can
regenerate them and see exactly what text the OCR path is expected to recover.

Covers two gaps in the original corpus:

  * **DOCX** — `graph_utils/read_docx.py` had no fixture at all, so that branch
    of `readcontent.read_invoice()` had never been executed.
  * **Scans** — only one PNG existed, so any OCR measurement rested on a single
    sample. Adds three more across different languages and layouts.

Run:
    .venv/bin/python scripts/make_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
INBOX = REPO / "inbox"

# macOS ships these; fall back to PIL's bitmap default if absent.
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _font(size: int):
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _meta(stem: str, sender: str, subject: str, ts: str, lang: str,
          attachment: str) -> None:
    """Write the email sidecar.

    `stem` must be the source filename minus its extension, including any
    `_scan` suffix — `mailbox_utils.poll()` derives the sidecar name that way,
    so `INV_X_scan.png` needs `INV_X_scan.meta.json`, not `INV_X.meta.json`.
    """
    (INBOX / f"{stem}.meta.json").write_text(json.dumps({
        "sender": sender,
        "subject": subject,
        "received_timestamp": ts,
        "language": lang,
        "attachments": [attachment],
    }, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

def make_docx() -> Path:
    """A German itemised invoice as a real .docx, with a table.

    Exercises both branches of read_docx.py: paragraph walking and table
    cell extraction.
    """
    from docx import Document

    doc = Document()
    doc.add_paragraph("HafenLogistik GmbH")
    doc.add_paragraph("Speicherstadt 14, 20457 Hamburg, Deutschland")
    doc.add_paragraph("")
    doc.add_paragraph("RECHNUNG")
    doc.add_paragraph("Rechnungsnummer: INV-2007")
    doc.add_paragraph("Rechnungsdatum: 2025-04-18")
    doc.add_paragraph("Bestellreferenz: PO-2007")
    doc.add_paragraph("Währung: EUR")
    doc.add_paragraph("")

    table = doc.add_table(rows=1, cols=5)
    hdr = table.rows[0].cells
    for i, h in enumerate(["Artikelnr.", "Beschreibung", "Menge",
                           "Einzelpreis", "Gesamt"]):
        hdr[i].text = h

    rows = [
        ("ART-101", "Containertransport Hamburg-Bremen", "2", "450.00", "900.00"),
        ("ART-102", "Zollabfertigung", "1", "180.00", "180.00"),
        ("ART-103", "Lagerung 14 Tage", "14", "12.50", "175.00"),
    ]
    for r in rows:
        cells = table.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = v

    doc.add_paragraph("")
    doc.add_paragraph("Gesamtbetrag: 1255.00 EUR")
    doc.add_paragraph("Zahlbar innerhalb von 30 Tagen.")

    out = INBOX / "INV_DE_007.docx"
    doc.save(out)
    _meta("INV_DE_007", "buchhaltung@hafenlogistik.de",
          "Rechnung INV-2007 für PO-2007", "2025-04-18T10:15:00Z", "de",
          "INV_DE_007.docx")
    return out


# ---------------------------------------------------------------------------
# Scans (PNG) — rendered text, mild layout variation per fixture
# ---------------------------------------------------------------------------

def _render(path: Path, lines: list[tuple[str, int]], *, width: int = 900,
            bg: int = 255, margin: int = 48, line_gap: int = 12) -> None:
    """Render (text, size) lines to a grayscale PNG.

    Kept clean rather than artificially degraded: the goal is to exercise the
    Tesseract code path across more samples and layouts, not to benchmark OCR
    accuracy on noisy input.
    """
    heights = [size + line_gap for _, size in lines]
    height = margin * 2 + sum(heights)
    img = Image.new("L", (width, height), color=bg)
    d = ImageDraw.Draw(img)
    y = margin
    for text, size in lines:
        d.text((margin, y), text, fill=30, font=_font(size))
        y += size + line_gap
    img.save(path, format="PNG")


def make_scans() -> list[Path]:
    out: list[Path] = []

    # French — right-aligned-ish column layout
    p = INBOX / "INV_FR_008_scan.png"
    _render(p, [
        ("TransEuro Fret SARL", 30),
        ("12 Rue du Commerce, 69002 Lyon, France", 18),
        ("", 10),
        ("FACTURE", 26),
        ("Numero de facture: INV-3008", 20),
        ("Date: 2025-05-06", 20),
        ("Reference commande: PO-3008", 20),
        ("Devise: EUR", 20),
        ("", 10),
        ("Description                Qte   PU        Total", 18),
        ("Transport routier Lyon-Paris  3   320.00    960.00", 18),
        ("Assurance cargaison           1    95.50     95.50", 18),
        ("", 10),
        ("Montant total: 1055.50 EUR", 22),
    ])
    _meta("INV_FR_008_scan", "facturation@transeuro-fret.fr",
          "Facture INV-3008 pour PO-3008", "2025-05-06T08:40:00Z", "fr",
          "INV_FR_008_scan.png")
    out.append(p)

    # Spanish — single-total receipt, no line items
    p = INBOX / "INV_ES_009_scan.png"
    _render(p, [
        ("Almacenes del Sur S.L.", 30),
        ("Avenida Andalucia 88, 41013 Sevilla", 18),
        ("", 10),
        ("RECIBO", 26),
        ("Numero: INV-4009", 20),
        ("Fecha: 2025-05-22", 20),
        ("Moneda: EUR", 20),
        ("", 10),
        ("Servicio de almacenaje mensual", 20),
        ("", 10),
        ("TOTAL: 742.30 EUR", 24),
        ("Gracias por su confianza.", 18),
    ], width=760)
    _meta("INV_ES_009_scan", "cobros@almacenesdelsur.es",
          "Recibo INV-4009", "2025-05-22T14:05:00Z", "es",
          "INV_ES_009_scan.png")
    out.append(p)

    # English — denser table, more rows, smaller type
    p = INBOX / "INV_EN_010_scan.png"
    _render(p, [
        ("Northgate Freight Ltd.", 28),
        ("Unit 7, Dockside Park, Liverpool L3 4BB, UK", 16),
        ("", 8),
        ("INVOICE", 24),
        ("Invoice No: INV-5010    Date: 2025-06-02    PO: PO-5010", 16),
        ("Currency: GBP", 16),
        ("", 8),
        ("Code     Description                  Qty  Unit     Total", 15),
        ("FRT-01   Container haulage             4   210.00   840.00", 15),
        ("FRT-02   Port handling charge          4    45.00   180.00", 15),
        ("FRT-03   Documentation fee             1    30.00    30.00", 15),
        ("FRT-04   Overnight storage             2    18.75    37.50", 15),
        ("", 8),
        ("Total Due: 1087.50 GBP", 20),
    ], width=880)
    _meta("INV_EN_010_scan", "accounts@northgatefreight.co.uk",
          "Invoice INV-5010 for PO-5010", "2025-06-02T09:20:00Z", "en",
          "INV_EN_010_scan.png")
    out.append(p)

    return out


def main() -> None:
    INBOX.mkdir(exist_ok=True)
    d = make_docx()
    print(f"docx : {d.name} ({d.stat().st_size} bytes)")
    for p in make_scans():
        print(f"scan : {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
