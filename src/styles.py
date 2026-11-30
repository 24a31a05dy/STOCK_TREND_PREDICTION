"""styles.py - CSS and HTML snippets for the dashboard (no Streamlit import)."""
import html

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1250px; }
.stApp { background: radial-gradient(1000px 500px at 5% -10%, rgba(99,102,241,.28), transparent), radial-gradient(800px 450px at 100% 0%, rgba(6,182,212,.18), transparent), #0b1020; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#121a3a,#0b1020); border-right: 1px solid rgba(255,255,255,.07); }
section[data-testid="stSidebar"] h4 { margin-top: 1.2rem; color: #a5b4fc; }
.hero { position: relative; overflow: hidden; padding: 2rem 2.2rem; border-radius: 22px; margin-bottom: 1.2rem; background: linear-gradient(135deg,#4f46e5 0%,#7c3aed 45%,#06b6d4 100%); box-shadow: 0 20px 50px rgba(79,70,229,.35); }
.hero::after { content: ""; position: absolute; right: -60px; top: -70px; width: 260px; height: 260px; border-radius: 50%; background: rgba(255,255,255,.13); animation: float 6s ease-in-out infinite; }
.hero h1 { margin: 0; font-size: 2.3rem; font-weight: 800; color: #fff; letter-spacing: -.5px; }
.hero p { margin: .4rem 0 0; color: rgba(255,255,255,.9); font-size: 1.05rem; }
.badge { display: inline-block; padding: .25rem .8rem; margin-bottom: .7rem; border-radius: 999px; background: rgba(255,255,255,.2); color: #fff; font-size: .78rem; font-weight: 600; }
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(20px); } }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(255,255,255,.25); } 50% { box-shadow: 0 0 30px 6px rgba(255,255,255,.12); } }
.ticker-row { display: flex; gap: .8rem; overflow-x: auto; padding-bottom: .4rem; margin-bottom: 1rem; }
.chip { min-width: 150px; padding: .7rem 1rem; border-radius: 14px; background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08); transition: all .25s; }
.chip:hover { transform: translateY(-3px); border-color: rgba(139,92,246,.8); }
.chip .sym { font-size: .75rem; font-weight: 600; color: #94a3b8; }
.chip .px { font-size: 1.15rem; font-weight: 700; color: #f1f5f9; }
.up { color: #34d399; font-weight: 600; font-size: .85rem; }
.down { color: #f87171; font-weight: 600; font-size: .85rem; }
div[data-testid="stMetric"] { padding: 1rem 1.2rem; border-radius: 16px; background: linear-gradient(145deg, rgba(255,255,255,.07), rgba(255,255,255,.02)); border: 1px solid rgba(255,255,255,.08); transition: all .25s; }
div[data-testid="stMetric"]:hover { transform: translateY(-4px); border-color: rgba(139,92,246,.6); box-shadow: 0 12px 30px rgba(0,0,0,.35); }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
button[data-baseweb="tab"] { font-weight: 600; padding: .6rem 1.1rem; border-radius: 10px 10px 0 0; }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button { border-radius: 12px; font-weight: 600; transition: all .25s; border: 1px solid rgba(255,255,255,.14); }
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 22px rgba(124,58,237,.4); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] { background: linear-gradient(90deg,#6366f1,#8b5cf6); border: none; }
.user-card { padding: .8rem 1rem; border-radius: 14px; background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.08); margin-bottom: .6rem; }
.user-card span { font-size: .75rem; color: #34d399; }
.trend { padding: 1.5rem 1.6rem; border-radius: 20px; text-align: center; animation: pulse 3s ease-in-out infinite; }
.trend.bull { background: linear-gradient(135deg, rgba(16,185,129,.32), rgba(16,185,129,.06)); border: 1px solid rgba(52,211,153,.55); }
.trend.bear { background: linear-gradient(135deg, rgba(239,68,68,.32), rgba(239,68,68,.06)); border: 1px solid rgba(248,113,113,.55); }
.trend .label { font-size: .75rem; letter-spacing: .15em; color: #cbd5e1; }
.trend .value { font-size: 2.3rem; font-weight: 800; color: #fff; margin: .3rem 0; }
.trend .sub { color: #e2e8f0; font-size: .95rem; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: .9rem; margin-top: .8rem; }
.step { padding: 1rem 1.2rem; border-radius: 16px; background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08); transition: all .25s; }
.step:hover { transform: translateY(-4px); border-color: rgba(6,182,212,.7); }
.step .n { display: inline-block; width: 28px; height: 28px; line-height: 28px; text-align: center; border-radius: 50%; background: linear-gradient(135deg,#6366f1,#06b6d4); color: #fff; font-weight: 700; margin-bottom: .5rem; }
.step b { display: block; color: #f1f5f9; }
.step span { font-size: .85rem; color: #94a3b8; }
</style>"""


def hero(title, subtitle, badge=""):
    b = f'<div class="badge">{html.escape(badge)}</div>' if badge else ""
    return f'<div class="hero">{b}<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>'


def ticker_strip(rows):
    chips = []
    for sym, price, chg in rows:
        cls, arrow = ("up", "▲") if chg >= 0 else ("down", "▼")
        chips.append(f'<div class="chip"><div class="sym">{html.escape(sym)}</div>'
                     f'<div class="px">{price:,.2f}</div><div class="{cls}">{arrow} {abs(chg):.2f}%</div></div>')
    return '<div class="ticker-row">' + "".join(chips) + "</div>"


def trend_card(trend, change_pct, end_price, last_close, days):
    cls, icon = ("bull", "🚀") if trend == "Bullish" else ("bear", "🔻")
    return (f'<div class="trend {cls}"><div class="label">PREDICTED TREND · {days} DAYS</div>'
            f'<div class="value">{icon} {trend}</div>'
            f'<div class="sub">{change_pct:+.2f}% &nbsp;|&nbsp; {last_close:,.2f} → {end_price:,.2f}</div></div>')


def steps():
    items = [("1", "Download", "Live prices from Yahoo Finance"),
             ("2", "Prepare", "Scale data, build 60-day windows"),
             ("3", "Train", "2-layer LSTM with early stopping"),
             ("4", "Forecast", "Predict 1 to 30 days ahead")]
    cards = "".join(f'<div class="step"><div class="n">{n}</div><b>{t}</b><span>{d}</span></div>'
                    for n, t, d in items)
    return f'<div class="steps">{cards}</div>'