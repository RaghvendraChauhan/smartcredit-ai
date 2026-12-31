"""One-page PDF for a saved check."""
import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

INK, MUTE, BLUE, RED, LINE = map(HexColor, ("#0B0D12", "#5A616C", "#2430FF", "#E5381B", "#D3D7DD"))


def num(v: float) -> str:
    """Indian digit grouping: 1234567 becomes 12,34,567."""
    s = str(int(round(v)))
    head, tail = s[:-3], s[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(parts + [tail])


def _years(n) -> str:
    return f"{n:g} year" + ("" if n == 1 else "s")


def build(d: dict, created: float, checked_by: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle("SmartCredit AI report")
    W, H = A4
    x, right = 50, W - 50
    ok, i = d["decision"] == "Approve", d["inputs"]
    tone = BLUE if ok else RED

    def text(px, py, s, size=10, color=INK, bold=False, end=False):
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (c.drawRightString if end else c.drawString)(px, py, s)

    def para(px, top, s, width, size=10, color=MUTE):
        p = Paragraph(s, ParagraphStyle("p", fontName="Helvetica", fontSize=size, leading=size * 1.4, textColor=color))
        _, h = p.wrap(width, 400)
        p.drawOn(c, px, top - h)
        return top - h

    text(x, H - 58, "SmartCredit AI", 15, bold=True)
    text(right, H - 58, datetime.fromtimestamp(created).strftime("%d %B %Y, %H:%M"), 10, MUTE, end=True)
    para(x, H - 84, f'<font size="20" color="#0B0D12"><b>{escape(d["applicant"])}</b></font>', right - x, 20)

    c.setFillColor(tone)
    c.rect(x, H - 226, right - x, 92, stroke=0, fill=1)
    white = HexColor("#FFFFFF")
    text(x + 20, H - 188, "Approve" if ok else "Decline", 34, white, True)
    text(x + 20, H - 211, f"Cut-off {d['cutoff']:.0%}. {d['model']}", 10, white)
    text(right - 20, H - 188, f"{d['risk']:.1%}", 34, white, True, True)
    text(right - 20, H - 211, "chance of default", 10, white, end=True)

    y = H - 258
    text(x, y, "Application", 12, bold=True)
    homes = {"rent": "Rents", "mortgage": "Has a home loan", "own": "Owns outright"}
    uses = {"debt": "Pay off other debt", "credit_card": "Pay off credit cards", "home": "Home", "business": "Business",
            "car": "Car", "education": "Education", "purchase": "Large purchase", "other": "Other"}
    rows = [("Loan amount", num(i["amount"])), ("Monthly income", num(i["monthly_income"])),
            ("Monthly instalment", num(d["emi"])), ("All debt payments", f"{d['emi_share']:.0%} of income"),
            ("Credit score", str(i["credit_score"])), ("Card limit used", f"{i['card_use']:.0f}%"),
            ("Recent enquiries", str(i["inquiries"])), ("Late payments", str(i["late_payments"])),
            ("Credit history", _years(i["credit_years"])), ("Current job", _years(i["job_years"])),
            ("Home", homes[i["home"]]), ("Loan purpose", uses[i["purpose"]])]
    col = (right - x - 30) / 2
    for n, (k, v) in enumerate(rows):
        px, py = x + (n % 2) * (col + 30), y - 24 - (n // 2) * 20
        text(px, py, k, 10, MUTE)
        text(px + col, py, v, 10, INK, True, True)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.5)
        c.line(px, py - 6, px + col, py - 6)

    y -= 172
    text(x, y, "What moved the risk", 12, bold=True)
    y = para(x, y - 8, f"Points of default risk added or removed, compared with a typical past borrower ({d['average_risk']:.0%}).", right - x, 9) - 18
    top = d["reasons"][:6]
    span = max(abs(r["points"]) for r in top) or 1
    mid, half = x + 300, 120
    for r in top:
        text(x, y, r["label"], 10)
        w = max(1, abs(r["points"]) / span * half)
        c.setFillColor(RED if r["points"] > 0 else BLUE)
        c.rect(mid if r["points"] > 0 else mid - w, y - 2, w, 11, stroke=0, fill=1)
        text(right, y, f"{r['points']:+.1f}", 10, INK, True, True)
        y -= 20
    s = d["similar"]
    y = para(x, y - 6, f"Of the {s['count']} most similar past loans, {s['defaulted']} were not repaid ({s['defaulted'] / s['count']:.0%}).", right - x, 10, INK) - 8
    for w in d["warnings"][:3]:
        y = para(x, y, escape(w), right - x, 9) - 4
    if not ok:
        best = d.get("largest_loan")
        y = para(x, y, f"With the same details, a loan of about {num(best)} would pass the cut-off." if best else
                 "Lowering the loan amount alone would not bring the risk under the cut-off.", right - x, 10, INK)

    para(x, 78, f"Checked by {escape(checked_by)}. Trained on 9,545 LendingClub loans made in the United States from 2007 to 2010. "
                "This is a student project for learning. It must not be used to decide a real loan.", right - x, 8)
    c.save()
    return buf.getvalue()
