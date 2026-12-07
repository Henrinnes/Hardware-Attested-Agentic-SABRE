"""Build the printable speaker notes PDF from the notes embedded in a .pptx deck.

The deck is the source of truth: each slide's notes start with a timing line
"[spend · finish by T]" (optionally "· CHECKPOINT n"), then the script, then
"Key point:", "If behind:" and "If asked ..." lines.

Usage (needs reportlab):
    python3 scripts/make_speaker_notes_pdf.py
"""
import html
import re
import sys
import zipfile
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "docs/AI_Cyber_SIG_London_Dec2026.pptx"
OUT = ROOT / "docs/Speaker_Notes_AI_Cyber_SIG_London_Dec2026.pdf"

TITLE = "Speaker notes: Using AI to Strengthen Ransomware Protection"
SUBTITLE = ("Secure and Trustworthy AI Symposium · AI-Cyber SIG · "
            "London, Friday 11 December 2026")
FOOTER = "Speaker notes · AI-Cyber SIG, London · 11 Dec 2026"
SLOT = 15 * 60
# Short slide names for the headings and the timing table, in deck order.
SLIDE_TITLES = [
    "Title",
    "Two questions before ransomware gets the keys",
    "The AI may revoke trust, never grant it",
    "How it works: three steps",
    "A reboot does not undo the lockout",
    "What we found",
    "The hardware check held in every trial",
    "Before trusting the AI, we had to fix its data",
    "On unseen ransomware, the AI missed most attacks",
    "Small, deliberate changes fool it",
    "Smarter alert rules cannot fix a weak detector",
    "What this means in practice",
    "AI helps, but the keys should depend on evidence that holds up",
]
DELIVERY_TIPS = (
    "The room mixes academics and practitioners, so lead with what each "
    "result means for someone running cloud machines, and keep the method "
    "light. Don't read the slides aloud; the script says what the slide "
    "doesn't. On slides 9 to 11, say the one number in the script and move "
    "on; the tables are there for anyone who wants to read them. If someone "
    "interrupts with a question mid-talk, answer in one sentence and offer "
    "to come back to it at the end.")

INK, TEAL, GREY, AMBER, RULE = (HexColor(c) for c in
                                ("#1F2328", "#1D6B62", "#6B7280", "#B45309", "#D1D5DB"))
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
for name, file in [("Sans", "LiberationSans-Regular.ttf"),
                   ("Sans-Bold", "LiberationSans-Bold.ttf"),
                   ("Sans-Italic", "LiberationSans-Italic.ttf"),
                   ("Sans-BoldItalic", "LiberationSans-BoldItalic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold",
                              italic="Sans-Italic", boldItalic="Sans-BoldItalic")


def style(name, **kw):
    base = dict(fontName="Sans", fontSize=10, leading=15, textColor=INK)
    base.update(kw)
    return ParagraphStyle(name, **base)


S_TITLE = style("title", fontName="Sans-Bold", fontSize=18, leading=22)
S_SUB = style("sub", fontSize=9.5, textColor=GREY, spaceBefore=3, spaceAfter=10)
S_INTRO = style("intro", fontSize=10, leading=15)
S_CELL = style("cell", fontSize=8.5, leading=11)
S_CELL_B = style("cellb", fontName="Sans-Bold", fontSize=8.5, leading=11)
S_TIPS = style("tips", fontSize=8.5, leading=12.5)
S_HEAD = style("head", fontName="Sans-Bold", fontSize=12, leading=15)
S_TIME = style("time", fontName="Sans-Bold", fontSize=8, leading=11,
               textColor=TEAL, alignment=TA_RIGHT)
S_BODY = style("body", leftIndent=10)
S_KEY = style("key", fontName="Sans-Bold", fontSize=9, leading=13,
              textColor=TEAL, leftIndent=10, spaceBefore=4)
S_BEHIND = style("behind", fontName="Sans-Italic", fontSize=9, leading=13,
                 textColor=AMBER, leftIndent=10, spaceBefore=2)
S_ASKED = style("asked", fontName="Sans-Italic", fontSize=8, leading=11.5,
                textColor=GREY, leftIndent=10, spaceBefore=2)


def clock(seconds):
    return f"{seconds // 60}:{seconds % 60:02d}"


def seconds(text):
    m, s = text.split(":")
    return int(m) * 60 + int(s)


def read_notes(deck):
    """Return one dict per slide, in presentation order."""
    with zipfile.ZipFile(deck) as z:
        pres = z.read("ppt/presentation.xml").decode()
        rels = z.read("ppt/_rels/presentation.xml.rels").decode()
        targets = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))
        slides = []
        for rid in re.findall(r'<p:sldId [^>]*r:id="(rId\d+)"', pres):
            slide = targets[rid].split("/")[-1]
            srels = z.read(f"ppt/slides/_rels/{slide}.rels").decode()
            notes = re.search(r'Target="\.\./notesSlides/([^"]+)"', srels).group(1)
            xml = z.read(f"ppt/notesSlides/{notes}").decode()
            body = next(sp for sp in xml.split("<p:sp>") if 'type="body"' in sp)
            paras = [html.unescape("".join(re.findall(r"<a:t>([^<]*)</a:t>", p))).strip()
                     for p in body.split("</a:p>")]
            slides.append(parse(p for p in paras if p))
    return slides


def parse(paras):
    paras = list(paras)
    m = re.fullmatch(r"\[(\d+:\d\d)\s+·\s+finish by (\d+:\d\d)(?:\s+·\s+CHECKPOINT (\d+))?\]",
                     paras[0])
    if not m:
        sys.exit(f"Notes do not start with a timing line: {paras[0]!r}")
    note = dict(spend=m[1], finish=m[2], checkpoint=m[3], script=[],
                key=None, behind=None, asked=None)
    for p in paras[1:]:
        if p.startswith("Key point:"):
            note["key"] = p
        elif p.startswith("If behind:"):
            note["behind"] = p
        elif p.startswith("If asked"):
            note["asked"] = p
        else:
            note["script"].append(p)
    return note


def check_timings(notes):
    total = 0
    for i, n in enumerate(notes, 1):
        total += seconds(n["spend"])
        if total != seconds(n["finish"]):
            sys.exit(f"Slide {i}: spend times add up to {clock(total)}, "
                     f"but the notes say finish by {n['finish']}")
    return total


def esc(text):
    return html.escape(text, quote=False)


def labelled(text, label):
    rest = text[len(label):]
    return f"<b>{esc(label)}</b>{esc(rest)}"


def build(notes, out):
    total = check_timings(notes)
    spare = SLOT - total
    teal = TEAL.hexval()[2:]
    amber = AMBER.hexval()[2:]
    story = [
        Paragraph(esc(TITLE), S_TITLE),
        Paragraph(f"{esc(SUBTITLE)} · {len(notes)} slides", S_SUB),
        Paragraph(
            f"The script below runs about {clock(total)} at a relaxed pace "
            f"(about 130 words a minute), leaving {clock(spare)} spare in a "
            "15-minute slot. Each slide shows how long to spend and the clock "
            "time to have reached when you finish it. Glance at the clock at "
            "the three checkpoints; if you are behind, use the amber "
            f'<font color="#{amber}"><i>If behind</i></font> line on the next slides.',
            S_INTRO),
        Spacer(1, 10),
    ]

    rows = [[Paragraph(h, S_CELL_B) for h in ("#", "Slide", "Spend", "Finish by")]]
    for i, (n, title) in enumerate(zip(notes, SLIDE_TITLES), 1):
        label = esc(title)
        if n["checkpoint"]:
            label += f' <font color="#{teal}"><b>Checkpoint {n["checkpoint"]}</b></font>'
        rows.append([Paragraph(str(i), S_CELL), Paragraph(label, S_CELL),
                     Paragraph(n["spend"], S_CELL), Paragraph(n["finish"], S_CELL)])
    rows.append([Paragraph("", S_CELL),
                 Paragraph(f"Buffer before the {clock(SLOT)} limit", S_CELL),
                 Paragraph(clock(spare), S_CELL), Paragraph(clock(SLOT), S_CELL)])
    table = Table(rows, colWidths=[0.9 * cm, 12.6 * cm, 1.6 * cm, 1.9 * cm])
    table.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, TEAL),
        ("LINEBELOW", (0, 1), (-1, -3), 0.4, RULE),
        ("LINEABOVE", (0, -1), (-1, -1), 0.8, INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story += [table, Spacer(1, 12),
              Paragraph(f"<b>Delivery tips.</b> {esc(DELIVERY_TIPS)}", S_TIPS),
              Spacer(1, 16)]

    for i, (n, title) in enumerate(zip(notes, SLIDE_TITLES), 1):
        timing = f"{n['spend']} → finish by {n['finish']}"
        if n["checkpoint"]:
            timing += f"<br/>Checkpoint {n['checkpoint']}"
        head = Table([[Paragraph(f"Slide {i} · {esc(title)}", S_HEAD),
                       Paragraph(timing, S_TIME)]],
                     colWidths=[12.2 * cm, 4.8 * cm])
        head.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, TEAL),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        block = [head, Spacer(1, 6)]
        block += [Paragraph(esc(p), S_BODY) for p in n["script"]]
        if n["key"]:
            block.append(Paragraph(labelled(n["key"], "Key point:"), S_KEY))
        if n["behind"]:
            block.append(Paragraph(labelled(n["behind"], "If behind:"), S_BEHIND))
        if n["asked"]:
            block.append(Paragraph(esc(n["asked"]), S_ASKED))
        story += [KeepTogether(block), Spacer(1, 16)]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Sans", 7)
        canvas.setFillColor(GREY)
        canvas.drawString(2 * cm, 1.2 * cm, FOOTER)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm,
                            rightMargin=2 * cm, topMargin=2 * cm,
                            bottomMargin=2 * cm, title=TITLE,
                            author="Henry Kabuye")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    notes = read_notes(DECK)
    if len(notes) != len(SLIDE_TITLES):
        sys.exit(f"Deck has {len(notes)} slides but SLIDE_TITLES has {len(SLIDE_TITLES)}")
    build(notes, OUT)
    print(f"Wrote {OUT.relative_to(ROOT)}")
