"""
roznamcha_parser.py
Digitise a scanned Roznamcha / Khata (daily cash book) PDF into audited, bank-ready statements.

INSTALL:
    pip install pymupdf groq pydantic pandas

RUN:
    set GROQ_API_KEY=your_key        (Windows)   |   export GROQ_API_KEY=your_key   (Mac/Linux)
    python roznamcha_parser.py Roznamcha_2026.pdf --pages 1-10 --out output

Optional environment variables:
    GROQ_VISION_MODEL   Vision model name. Default: meta-llama/llama-4-scout-17b-16e-instruct
                        (llama-3.2-90b-vision-preview has been retired by Groq; check console.groq.com/docs/models)
Privacy: page images are sent to Groq. Black out CNIC, phone numbers and customer names first.

Pipeline: PDF page -> PNG (PyMuPDF) -> Groq vision JSON (Pydantic-validated, retried) -> category rules
-> daily Mizaan audit -> Income statement and Direct-method cash flow -> CSV files.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Literal, Optional

try:
    import pymupdf as fitz  # PyMuPDF (new name)
except ImportError:
    import fitz  # older PyMuPDF
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator

MODEL = os.environ.get("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
TOLERANCE = 1.0  # PKR difference allowed in the Mizaan audit (rounding)

# ───────────────────────── 1. SCHEMA ─────────────────────────
Category = Literal[
    "Opening_Balance", "Closing_Balance", "Daily_Total", "Cash_Sales", "Khata_Collection",
    "Inventory_Purchase", "Operating_Expense", "Owner_Drawings", "Committee_ROSCA",
    "Bank_Transfer", "Charity", "Uncategorised",
]
BALANCE_ROWS = {"Opening_Balance", "Closing_Balance", "Daily_Total"}

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")  # Urdu and Arabic-Indic digits


def to_number(value) -> float:
    """'1,250', '۱۲۵۰', 'Rs 4,50,000', '(300)' -> float. Blank or '-' -> 0."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).translate(_DIGITS)
    text = re.sub(r"(?i)rs\.?|pkr|/-|[,\s٬]", "", text)
    neg = text.startswith("(") and text.endswith(")")
    text = text.strip("()")
    if text in ("", "-", "—", "nil", "Nil"):
        return 0.0
    try:
        number = float(text)
    except ValueError:
        return 0.0
    return -number if neg else number


class Row(BaseModel):
    date: Optional[str] = Field(None, description="ISO date YYYY-MM-DD of the ledger day, null if not visible")
    particulars_raw: str = Field("", description="Text of the Tafseel column exactly as written (Urdu / Roman Urdu / English)")
    particulars_english: str = Field("", description="Short English translation of the particulars")
    category: Category = "Uncategorised"
    jama_in: float = Field(0, description="Amount in the Jama (cash inflow) column")
    naam_out: float = Field(0, description="Amount in the Naam (cash outflow) column")

    @field_validator("jama_in", "naam_out", mode="before")
    @classmethod
    def _num(cls, v):
        return to_number(v)

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        v = str(v or "").strip().replace(" ", "_")
        return v if v in Category.__args__ else "Uncategorised"


class PageExtraction(BaseModel):
    rows: List[Row]


# ───────────────────────── 2. PDF TO IMAGES ─────────────────────────
def parse_pages(spec: str, total: int) -> List[int]:
    """'1-3,5' -> [0,1,2,4] (zero-based). Empty -> all pages."""
    if not spec:
        return list(range(total))
    pages = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        lo, hi = int(a), int(b or a)
        pages.update(range(lo - 1, min(hi, total)))
    return sorted(p for p in pages if 0 <= p < total)


def pdf_to_images(path: str, pages: str = "", zoom: float = 2.0) -> List[tuple]:
    """Return [(page_number, base64_png)] using PyMuPDF only (no Poppler)."""
    doc = fitz.open(path)
    out = []
    for i in parse_pages(pages, len(doc)):
        pix = doc[i].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        out.append((i + 1, base64.b64encode(pix.tobytes("png")).decode()))
    doc.close()
    return out


# ───────────────────────── 3. VISION EXTRACTION ─────────────────────────
SYSTEM = (
    "You digitise scanned Pakistani daily cash books (Roznamcha / Khata). Each page has a table with columns: "
    "Tafseel (particulars: Urdu script, Roman Urdu or English), Jama (cash inflow) and Naam (cash outflow). "
    "Urdu is written right to left; read each row as one line and keep the amount in the column it is printed in. "
    "Each day starts with 'Sabiqa baqaya' / opening balance b/f, may continue across pages ('jari' / continued), "
    "and ends with 'Baqaya badast' / closing balance c/f and the day total 'Mizaan'. "
    "Return ONLY JSON: {\"rows\":[{date, particulars_raw, particulars_english, category, jama_in, naam_out}]} "
    "with date as YYYY-MM-DD. If a row has no date, repeat the date of the day it belongs to (a page that starts "
    "with 'jari' continues the previous date given below). Amounts are plain numbers, 0 when empty. "
    "category must be one of: " + ", ".join(Category.__args__) + ". "
    "Opening balance rows are Opening_Balance, closing c/f rows are Closing_Balance, the Mizaan total row is Daily_Total. "
    "Ghar ka kharcha (home expenses) is Owner_Drawings. Committee ki qist is Committee_ROSCA. Sadqa is Charity. "
    "Money collected from customers' old udhaar/khata is Khata_Collection, not a sale. "
    "Never invent rows or amounts; if a figure is illegible use 0 and put '[illegible]' in particulars_raw."
)


def call_vision(client, image_b64: str, last_date: Optional[str], feedback: str = "") -> str:
    prompt = f"Last date seen on the previous page: {last_date or 'unknown'}. Extract every row on this page. {feedback}"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]},
    ]
    schema = {"name": "roznamcha_page", "schema": PageExtraction.model_json_schema()}
    try:  # strict schema where the model supports it ...
        reply = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0, max_completion_tokens=6000,
            response_format={"type": "json_schema", "json_schema": schema})
    except Exception:  # ... otherwise plain JSON mode, still validated below
        reply = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0, max_completion_tokens=6000,
            response_format={"type": "json_object"})
    return reply.choices[0].message.content or ""


def extract_page(client, image_b64: str, last_date: Optional[str], retries: int = 3) -> List[Row]:
    feedback = ""
    for attempt in range(retries):
        try:
            raw = call_vision(client, image_b64, last_date, feedback)
            data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
            return PageExtraction.model_validate(data).rows
        except (ValueError, ValidationError) as e:
            feedback = f"Your last answer was invalid ({str(e)[:200]}). Return valid JSON only."
        except Exception as e:  # network, rate limit
            print(f"   API problem ({type(e).__name__}); retrying...", file=sys.stderr)
            time.sleep(4 * (attempt + 1))
    return []


def clean_date(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    text = str(text).translate(_DIGITS).strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%y", "%d/%m/%y"):
        try:
            return dt.datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    return None


# ───────────────────────── 4. CATEGORISATION RULES ─────────────────────────
# Used when the model leaves a row Uncategorised, and to fix balance rows. Order matters.
RULES = [
    ("Daily_Total", r"mizaan|میزان|\bdaily total\b|\bgrand total\b"),
    ("Opening_Balance", r"sabiqa|سابقہ|opening|b/f|brought forward"),
    ("Closing_Balance", r"baqaya\s*badast|بقایا بدست|closing|c/f|carried forward"),
    ("Committee_ROSCA", r"committee|کمیٹی|\bbc\b|qist.*committee"),
    ("Charity", r"sadqa|صدقہ|zakat|زکوٰۃ|charity|khairat|donation"),
    ("Owner_Drawings", r"ghar|گھر|personal|drawing|zaati|ذاتی|bachon|school fee"),
    ("Bank_Transfer", r"bank|بینک|deposit|jama\s*bank|withdraw|cheque|chq|easypaisa|jazzcash|transfer"),
    ("Khata_Collection", r"khata|کھاتہ|wasooli|وصولی|recovery|udhaar\s*(wapsi|received)|baqaya\s*wasool"),
    ("Inventory_Purchase", r"maal|مال|khareed|خرید|purchase|stock|supplier|wholesale|karyana"),
    ("Cash_Sales", r"naqad|نقد|bikri|بکری|sale|sales|cash sale|rozana"),
    ("Operating_Expense", r"kiraya|کرایہ|rent|bijli|بجلی|bill|tankhwah|تنخواہ|salary|wages|mazdoor|transport|"
                          r"bhara|packing|chai|repair|maintenance|gas|internet|petrol|expense|kharcha|خرچہ"),
]


def rule_category(text: str) -> str:
    low = (text or "").lower()
    for category, pattern in RULES:
        if re.search(pattern, low):
            return category
    return "Uncategorised"


def finalise_rows(rows: List[Row], state: dict) -> List[dict]:
    """Carry dates forward and settle categories. state['date'] survives page breaks."""
    out = []
    for r in rows:
        day = clean_date(r.date) or state.get("date")
        if day:
            state["date"] = day
        text = f"{r.particulars_raw} {r.particulars_english}"
        cat = r.category
        rule = rule_category(text)
        if cat == "Uncategorised" or (rule in BALANCE_ROWS and cat not in BALANCE_ROWS):
            cat = rule
        out.append({"date": day, "particulars_raw": r.particulars_raw, "particulars_english": r.particulars_english,
                    "category": cat, "jama_in": r.jama_in, "naam_out": r.naam_out})
    return out


# ───────────────────────── 5. MIZAAN AUDIT ─────────────────────────
def mizaan_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Opening + inflows - outflows must equal closing, each day. Also checks day-to-day carry forward."""
    rows = []
    prev_close, prev_day = None, None
    for day, g in df[df["date"].notna()].groupby("date", sort=True):
        def amount(cat):  # a balance may be printed in either column
            part = g[g["category"] == cat]
            return float(part["jama_in"].sum() + part["naam_out"].sum())
        opening, closing = amount("Opening_Balance"), amount("Closing_Balance")
        tx = g[~g["category"].isin(BALANCE_ROWS)]
        inflow, outflow = float(tx["jama_in"].sum()), float(tx["naam_out"].sum())
        computed = opening + inflow - outflow
        total_row = g[g["category"] == "Daily_Total"]
        stated_total = float(total_row["jama_in"].max()) if len(total_row) else None
        notes = []
        if not len(g[g["category"] == "Closing_Balance"]):
            notes.append("closing balance row missing")
        if not len(g[g["category"] == "Opening_Balance"]):
            notes.append("opening balance row missing")
        diff = computed - closing
        if abs(diff) > TOLERANCE:
            notes.append(f"closing differs by {diff:,.0f}")
        if stated_total is not None and abs(stated_total - (opening + inflow)) > TOLERANCE:
            notes.append(f"Mizaan {stated_total:,.0f} vs jama side {opening + inflow:,.0f}")
        if prev_close is not None and abs(prev_close - opening) > TOLERANCE:
            notes.append(f"opening differs from {prev_day} closing ({prev_close:,.0f})")
        rows.append({"date": day, "opening": opening, "inflows": inflow, "outflows": outflow,
                     "closing_stated": closing, "closing_computed": computed, "difference": diff,
                     "status": "OK" if not notes else "CHECK", "notes": "; ".join(notes)})
        prev_close, prev_day = closing, day
    return pd.DataFrame(rows, columns=["date", "opening", "inflows", "outflows", "closing_stated",
                                       "closing_computed", "difference", "status", "notes"])


# ───────────────────────── 6. FINANCIAL STATEMENTS ─────────────────────────
def _sum(df, cat, col):
    return float(df.loc[df["category"] == cat, col].sum())


def income_statement(df: pd.DataFrame) -> pd.DataFrame:
    """Cash-basis P&L. Owner drawings, ROSCA, bank transfers, charity and khata recoveries are NOT income or expense."""
    sales = _sum(df, "Cash_Sales", "jama_in") - _sum(df, "Cash_Sales", "naam_out")
    purchases = _sum(df, "Inventory_Purchase", "naam_out") - _sum(df, "Inventory_Purchase", "jama_in")
    opex = df[df["category"] == "Operating_Expense"]
    detail = opex.groupby(opex["particulars_english"].replace("", "Other expenses").fillna("Other expenses"))["naam_out"].sum()
    total_opex = float(opex["naam_out"].sum() - opex["jama_in"].sum())
    gross = sales - purchases
    rows = [("Amount in Rs", None), ("Revenue: cash sales", sales), ("Less: inventory purchases (cash basis)", -purchases),
            ("Gross profit", gross)]
    rows += [(f"  {name[:48]}", -float(v)) for name, v in detail.sort_values(ascending=False).head(12).items()]
    rows += [("Total operating expenses", -total_opex), ("Net profit (cash basis)", gross - total_opex),
             ("", None), ("Not part of profit (shown for information):", None),
             ("Khata recoveries (collection of earlier credit sales, not new revenue)", _sum(df, "Khata_Collection", "jama_in")),
             ("Owner drawings (ghar ka kharcha)", _sum(df, "Owner_Drawings", "naam_out")),
             ("Committee / ROSCA instalments paid", _sum(df, "Committee_ROSCA", "naam_out")),
             ("Charity (sadqa)", _sum(df, "Charity", "naam_out"))]
    return pd.DataFrame(rows, columns=["Line", "Amount"])


def cash_flow_statement(df: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    """Direct method. Opening and closing cash come from the first and last audited day."""
    g = lambda cat, col: _sum(df, cat, col)
    receipts_sales, receipts_khata = g("Cash_Sales", "jama_in"), g("Khata_Collection", "jama_in")
    pay_inventory, pay_opex = g("Inventory_Purchase", "naam_out"), g("Operating_Expense", "naam_out")
    operating = receipts_sales + receipts_khata - pay_inventory - pay_opex
    committee = g("Committee_ROSCA", "jama_in") - g("Committee_ROSCA", "naam_out")
    drawings = -g("Owner_Drawings", "naam_out") + g("Owner_Drawings", "jama_in")
    charity = -g("Charity", "naam_out")
    bank = g("Bank_Transfer", "jama_in") - g("Bank_Transfer", "naam_out")  # + = cash received from bank
    other = (g("Uncategorised", "jama_in") - g("Uncategorised", "naam_out"))
    net = operating + committee + drawings + charity + bank + other
    opening = float(audit["opening"].iloc[0]) if len(audit) else 0.0
    closing = float(audit["closing_stated"].iloc[-1]) if len(audit) else 0.0
    rows = [("Amount in Rs", None), ("Operating activities", None),
            ("Cash received from sales", receipts_sales), ("Cash received from khata customers", receipts_khata),
            ("Paid for inventory", -pay_inventory), ("Paid for operating expenses", -pay_opex),
            ("Net cash from operations", operating), ("Owner and other movements", None),
            ("Owner drawings", drawings), ("Committee / ROSCA (net)", committee), ("Charity", charity),
            ("Net bank movement (+ withdrawn / - deposited)", bank), ("Uncategorised rows (review)", other),
            ("Net change in cash", net), ("Opening cash", opening), ("Closing cash (computed)", opening + net),
            ("Closing cash (as written in the book)", closing),
            ("Difference (should be 0)", opening + net - closing)]
    return pd.DataFrame(rows, columns=["Line", "Amount"])


# ───────────────────────── 7. DRIVER ─────────────────────────
def run(pdf: str, pages: str, out_dir: str, client=None) -> dict:
    if client is None:
        from groq import Groq
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            sys.exit("Set the GROQ_API_KEY environment variable first.")
        client = Groq(api_key=key)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state, records = {"date": None}, []
    for number, image in pdf_to_images(pdf, pages):
        print(f"Reading page {number} ...")
        rows = extract_page(client, image, state["date"])
        recs = finalise_rows(rows, state)
        for r in recs:
            r["page"] = number
        records += recs
        print(f"   {len(recs)} rows")
    df = pd.DataFrame(records, columns=["page", "date", "particulars_raw", "particulars_english", "category",
                                        "jama_in", "naam_out"])
    audit = mizaan_audit(df)
    pl, cf = income_statement(df), cash_flow_statement(df, audit)
    df.to_csv(out / "transactions.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(out / "mizaan_audit.csv", index=False, encoding="utf-8-sig")
    pl.to_csv(out / "income_statement.csv", index=False, encoding="utf-8-sig")
    cf.to_csv(out / "cash_flow.csv", index=False, encoding="utf-8-sig")
    bad = audit[audit["status"] != "OK"]
    print(f"\nDays read: {len(audit)}   Days needing a check: {len(bad)}")
    if len(bad):
        print(bad[["date", "difference", "notes"]].to_string(index=False))
    print("\nINCOME STATEMENT\n" + pl.fillna("").to_string(index=False))
    print("\nCASH FLOW\n" + cf.fillna("").to_string(index=False))
    print(f"\nFiles saved in {out.resolve()}. Statements are unaudited; check every flagged day against the book.")
    return {"transactions": df, "audit": audit, "income_statement": pl, "cash_flow": cf}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Roznamcha PDF to audited statements")
    ap.add_argument("pdf")
    ap.add_argument("--pages", default="", help="e.g. 1-5 or 1,3,7-9 (default: all)")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()
    run(args.pdf, args.pages, args.out)
