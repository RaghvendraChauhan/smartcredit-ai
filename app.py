"""
SmartCredit AI: web server.

Start it with run.py. The page, the API and the models all run on this computer.
Accounts and saved checks live in private/smartcredit.db, which Git ignores.
"""
import csv
import hashlib
import io
import secrets
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model import DEFAULT_CUTOFF, FIELDS, CreditModel

HERE = Path(__file__).resolve().parent
DB = HERE / "private" / "smartcredit.db"
DB.parent.mkdir(exist_ok=True)
COOKIE, SESSION_SECONDS = "smartcredit_session", 8 * 3600
MONTHS = 36  # every loan in the training data ran for three years

app = FastAPI(title="SmartCredit AI", docs_url=None, redoc_url=None, openapi_url=None)


# ---------------------------------------------------------------- database
@contextmanager
def db():
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        with con:
            yield con
    finally:
        con.close()


with db() as _c:
    _c.executescript("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY, username TEXT UNIQUE COLLATE NOCASE NOT NULL,
        salt BLOB NOT NULL, password BLOB NOT NULL, created REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS sessions(
        token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        expires REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS checks(
        id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created REAL NOT NULL, applicant TEXT NOT NULL, amount REAL NOT NULL, income REAL NOT NULL,
        score INTEGER NOT NULL, model TEXT NOT NULL, cutoff REAL NOT NULL,
        risk REAL NOT NULL, decision TEXT NOT NULL, detail TEXT NOT NULL);
    """)


# ---------------------------------------------------------------- model, trained in the background at start
_state: dict = {"model": None, "error": None}


def _example(m: CreditModel) -> dict:
    """A real loan the model never trained on, with what it said and what happened."""
    from sklearn.model_selection import train_test_split
    _, te = train_test_split(range(len(m.df)), test_size=0.2, random_state=42, stratify=m.df["defaulted"])
    test = m.df.iloc[te]
    pick = test[(test["defaulted"] == 1) & test["credit_score"].between(660, 690) & (test["purpose"] == "business")].iloc[0]
    row = {f: (pick[f] if isinstance(pick[f], str) else float(pick[f])) for f in FIELDS}
    return {"year": int(pick["year"]), "score": int(pick["credit_score"]), "loan_share": round(row["loan_to_income"], 3),
            "risk": round(float(m.predict(pd.DataFrame([row]))[0]), 3), "reasons": m.explain(row)[:4]}


def _load():
    try:
        m = CreditModel()
        _state["story"] = {"importance": m.importance()[:5], "matrix": m.performance()["matrix"], "example": _example(m)}
        _state["model"] = m
    except Exception as e:  # shown on the page instead of loading for ever
        _state["error"] = str(e)


threading.Thread(target=_load, daemon=True).start()


def engine() -> CreditModel:
    if _state["error"]:
        raise HTTPException(500, "The models could not be trained: " + _state["error"])
    if _state["model"] is None:
        raise HTTPException(503, "The models are still training. Try again in a few seconds")
    return _state["model"]


# ---------------------------------------------------------------- accounts
class Account(BaseModel):
    username: str = Field(min_length=3, max_length=30, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)


_fails: dict = {}


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


def _sign_in(user_id: int, username: str) -> JSONResponse:
    token = secrets.token_urlsafe(32)
    with db() as c:
        c.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
        c.execute("INSERT INTO sessions VALUES (?,?,?)",
                  (hashlib.sha256(token.encode()).hexdigest(), user_id, time.time() + SESSION_SECONDS))
    r = JSONResponse({"username": username})
    # secure=False because this runs on http://127.0.0.1. Set it to True behind HTTPS.
    r.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict", secure=False)
    return r


def user(request: Request) -> sqlite3.Row:
    token = request.cookies.get(COOKIE, "")
    with db() as c:
        row = c.execute("SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
                        "WHERE s.token = ? AND s.expires > ?",
                        (hashlib.sha256(token.encode()).hexdigest(), time.time())).fetchone()
    if not row:
        raise HTTPException(401, "Please sign in")
    return row


@app.post("/api/register")
def register(a: Account):
    salt = secrets.token_bytes(16)
    try:
        with db() as c:
            uid = c.execute("INSERT INTO users(username, salt, password, created) VALUES (?,?,?,?)",
                            (a.username, salt, _hash(a.password, salt), time.time())).lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That username is taken")
    return _sign_in(uid, a.username)


@app.post("/api/login")
def login(a: Account):
    key, now = a.username.lower(), time.time()
    recent = [t for t in _fails.get(key, []) if now - t < 300]
    if len(recent) >= 5:
        raise HTTPException(429, "Too many wrong passwords. Wait five minutes and try again")
    with db() as c:
        row = c.execute("SELECT * FROM users WHERE username = ?", (a.username,)).fetchone()
    given = _hash(a.password, row["salt"] if row else b"0" * 16)
    if not row or not secrets.compare_digest(given, row["password"]):
        _fails[key] = recent + [now]
        raise HTTPException(401, "Wrong username or password")
    _fails.pop(key, None)
    return _sign_in(row["id"], row["username"])


@app.post("/api/logout")
def logout(request: Request):
    with db() as c:
        c.execute("DELETE FROM sessions WHERE token = ?",
                  (hashlib.sha256(request.cookies.get(COOKIE, "").encode()).hexdigest(),))
    r = JSONResponse({"ok": True})
    r.delete_cookie(COOKIE)
    return r


@app.get("/api/me")
def me(u=Depends(user)):
    return {"username": u["username"]}


# ---------------------------------------------------------------- public facts for the opening story
_loans = pd.read_csv(HERE / "data" / "loans.csv")


def _story() -> dict:
    d = _loans
    edges, names = [0, 660, 680, 700, 720, 740, 760, 900], ["under 660", "660s", "680s", "700s", "720s", "740s", "760 up"]
    band = pd.cut(d["credit_score"], edges, right=False, labels=False)
    bands = [{"name": n, "loans": int((band == i).sum()), "rate": round(float(d["defaulted"][band == i].mean()), 4)}
             for i, n in enumerate(names)]
    pick = d.sample(420, random_state=12)
    return {"loans": len(d), "defaulted": int(d["defaulted"].sum()), "rate": round(float(d["defaulted"].mean()), 4),
            "bands": bands, "blocks": pick["defaulted"].astype(int).tolist()}


STORY = _story()


@app.get("/api/story")
def story():
    m = _state["model"]
    best = next((r for r in m.report if r["key"] == m.best), None) if m else None
    return {**STORY, "ready": m is not None, "error": _state["error"], "best": best, **(_state.get("story") or {})}


# ---------------------------------------------------------------- checking an applicant
class Applicant(BaseModel):
    applicant: str = Field(default="", max_length=60)
    amount: float = Field(gt=0, le=1e10)
    monthly_income: float = Field(gt=0, le=1e9)
    monthly_debt: float = Field(default=0, ge=0, le=1e9)
    credit_score: int = Field(ge=300, le=900)
    card_use: float = Field(ge=0, le=150)
    inquiries: int = Field(ge=0, le=30)
    late_payments: int = Field(ge=0, le=20)
    public_records: int = Field(ge=0, le=10)
    credit_years: float = Field(ge=0, le=60)
    job_years: float = Field(ge=0, le=50)
    home: Literal["rent", "mortgage", "own"]
    purpose: Literal["debt", "credit_card", "home", "business", "car", "education", "purchase", "other"]
    interest: float = Field(default=12, ge=0, le=60)
    model: Literal["best", "logistic", "forest", "boosting"] = "best"
    cutoff: float = Field(default=DEFAULT_CUTOFF, ge=0.05, le=0.6)
    save: bool = True


def emi(amount: float, yearly_rate: float) -> float:
    r = yearly_rate / 1200
    return amount / MONTHS if r == 0 else amount * r / (1 - (1 + r) ** -MONTHS)


@app.post("/api/assess")
def assess(a: Applicant, u=Depends(user)):
    import json
    m = engine()
    row = {"loan_to_income": a.amount / (a.monthly_income * 12), "debt_ratio": a.monthly_debt / a.monthly_income * 100,
           "credit_score": a.credit_score, "card_use": a.card_use, "inquiries": a.inquiries,
           "late_payments": a.late_payments, "public_records": a.public_records, "credit_years": a.credit_years,
           # the source data records ten or more years as ten
           "job_years": min(a.job_years, 10), "home": a.home, "purpose": a.purpose}
    key = m.pick(a.model)
    risk = float(m.predict(pd.DataFrame([row]), key)[0])
    out = {"id": None, "applicant": a.applicant.strip() or "Unnamed applicant", "risk": round(risk, 4),
           "decision": "Approve" if risk < a.cutoff else "Decline", "cutoff": a.cutoff,
           "model": next(r["name"] for r in m.report if r["key"] == key), "average_risk": round(m.base_rate, 4),
           "all_models": [{"name": r["name"], "risk": round(float(m.predict(pd.DataFrame([row]), r["key"])[0]), 4)} for r in m.report],
           "warnings": m.warnings(row)}
    instalment = emi(a.amount, a.interest)
    out["emi"] = round(instalment, 2)
    out["emi_share"] = round((instalment + a.monthly_debt) / a.monthly_income, 4)
    if not a.save:
        return out
    out["reasons"] = m.explain(row, key)
    out["similar"] = m.neighbours(row)
    if out["decision"] == "Decline":
        share = m.largest_loan(row, a.cutoff, key)
        out["largest_loan"] = round(share * a.monthly_income * 12, 2) if share else None
    out["inputs"] = a.model_dump(exclude={"save"})
    with db() as c:
        out["id"] = c.execute(
            "INSERT INTO checks(user_id, created, applicant, amount, income, score, model, cutoff, risk, decision, detail) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (u["id"], time.time(), out["applicant"], a.amount, a.monthly_income, a.credit_score, out["model"],
             a.cutoff, risk, out["decision"], json.dumps(out))).lastrowid
    return out


# ---------------------------------------------------------------- history and reports
@app.get("/api/history")
def history(u=Depends(user)):
    with db() as c:
        rows = c.execute("SELECT id, created, applicant, amount, income, score, model, cutoff, risk, decision "
                         "FROM checks WHERE user_id = ? ORDER BY id DESC LIMIT 500", (u["id"],)).fetchall()
    return {"checks": [dict(r) for r in rows]}


@app.delete("/api/history/{check_id}")
def forget(check_id: int, u=Depends(user)):
    with db() as c:
        n = c.execute("DELETE FROM checks WHERE id = ? AND user_id = ?", (check_id, u["id"])).rowcount
    if not n:
        raise HTTPException(404, "That check no longer exists")
    return {"ok": True}


@app.get("/api/history.csv")
def history_csv(u=Depends(user)):
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(["Date", "Applicant", "Loan", "Monthly income", "Credit score", "Model", "Cut-off", "Default risk", "Decision"])
    for r in history(u)["checks"]:
        name = r["applicant"]
        # stops a spreadsheet from running a name as a formula
        name = "'" + name if name[:1] in "=+-@\t\r" else name
        w.writerow([datetime.fromtimestamp(r["created"]).strftime("%Y-%m-%d %H:%M"), name, r["amount"], r["income"],
                    r["score"], r["model"], r["cutoff"], round(r["risk"], 4), r["decision"]])
    return Response("\ufeff" + f.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="smartcredit-checks.csv"'})


@app.get("/api/report/{check_id}")
def report(check_id: int, u=Depends(user)):
    import json
    from report import build
    with db() as c:
        row = c.execute("SELECT * FROM checks WHERE id = ? AND user_id = ?", (check_id, u["id"])).fetchone()
    if not row:
        raise HTTPException(404, "That check no longer exists")
    return Response(build(json.loads(row["detail"]), row["created"], u["username"]), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="smartcredit-report-{check_id}.pdf"'})


# ---------------------------------------------------------------- models
@app.get("/api/models")
def models(u=Depends(user)):
    m = engine()
    return {"best": m.best, "cutoff": DEFAULT_CUTOFF, "train": m.n_train, "test": m.n_test,
            "base_rate": round(m.base_rate, 4), "models": m.report}


@app.get("/api/performance")
def performance(model: Literal["best", "logistic", "forest", "boosting"] = Query(default="best"),
                cutoff: float = Query(default=DEFAULT_CUTOFF, ge=0.05, le=0.6), u=Depends(user)):
    m = engine()
    return {**m.performance(model, cutoff), "importance": m.importance(model)}


# ---------------------------------------------------------------- market mood
MARKETS = {"NIFTY 50": "^NSEI", "India VIX": "^INDIAVIX", "S&P 500": "^GSPC", "US VIX": "^VIX"}
_market: dict = {"t": 0.0, "data": None}


def _series(item):
    name, symbol = item
    for wait in (0.4, 0.8):
        try:
            import yfinance as yf
            close = yf.Ticker(symbol).history(period="6mo", interval="1d")["Close"].dropna()
            if len(close) > 20:
                return {"name": name, "points": [{"d": i.date().isoformat(), "v": round(float(v), 2)} for i, v in close.items()]}
        except Exception:
            pass
        time.sleep(wait)
    return None


@app.get("/api/market")
def market(u=Depends(user)):
    """Real prices or nothing: a missing feed is reported, never filled in."""
    if _market["data"] and time.time() - _market["t"] < 900:
        return _market["data"]
    with ThreadPoolExecutor(4) as pool:
        found = [s for s in pool.map(_series, MARKETS.items()) if s]
    data = {"series": found, "missing": [n for n in MARKETS if n not in {s["name"] for s in found}]}
    if found:
        _market.update(t=time.time(), data=data)
    return data


# ---------------------------------------------------------------- pages
@app.middleware("http")
async def headers(request: Request, call_next):
    r = await call_next(request)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["X-Frame-Options"] = "DENY"
    r.headers["Referrer-Policy"] = "same-origin"
    r.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; img-src 'self' data:; frame-ancestors 'none'")
    if request.url.path.startswith("/api"):
        r.headers["Cache-Control"] = "no-store"
    else:
        r.headers["Cache-Control"] = "no-cache"
    return r


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html", media_type="text/html")
