"""효모 생장 측정 도구 — 한 파일로 된 Streamlit 앱

올리는 법: 이 파일(app.py)과 requirements.txt 만 저장소 맨 위에 올리면 됩니다.
          코랩에서 만든 yeast_model.json 이 옆에 있으면 그 모델을 씁니다.
"""
import io, json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import curve_fit

st.set_page_config(page_title="효모 생장 측정 도구", page_icon="🧫", layout="centered",
                   initial_sidebar_state="collapsed")

BASE = Path(__file__).parent
MODEL_FILE = BASE / "yeast_model.json"

GAS_LABEL = "발효 가스 지표 (센서값)"
GAS_AXIS = "발효 가스 지표 (처음 대비 증가량)"
GAS_NOTE = "CO₂ 농도가 아니라, 발효로 생긴 기체에 센서가 반응한 정도예요"
TARGET_TEMP = 30.0
GAS_MAX = 1023
TEMP_OK = (5.0, 45.0)
GREEN, TEAL, GREY, WARN = "#0F6B5C", "#2f9e8a", "#9aa5a0", "#b3471a"
GLU_COLOR = {0: GREY, 1: "#5fb8a4", 2: TEAL, 3: "#1a8a76", 4: GREEN}

# ══════════════════════════════════════════════════════════
# 시범 실험 데이터 (2026-12-16) — 파일 없이 앱 안에 들어 있습니다
# ══════════════════════════════════════════════════════════
PILOT_T = [0, 90, 150, 210, 240]
PILOT_OD = {0: [1.625, 1.810, 1.995, 2.223, 2.050],
            2: [1.283, 1.712, 2.140, 2.180, 2.221],
            4: [1.471, 1.963, 2.454, 2.349, 2.244]}
PILOT = {
    "EXP-01": dict(glucose_g=0, gas=[283, 263, 273, 254, 258], temp=[25.5, 20.5, 22.3, 22.4, 22.4]),
    "EXP-02": dict(glucose_g=0, gas=[274, 286, 290, 320, 366], temp=[22.8, 21.8, 21.8, 22.4, 22.4]),
    "EXP-03": dict(glucose_g=2, gas=[372, 501, 316, 321, 370], temp=[22.7, 24.3, 22.2, 23.6, 23.0]),
    "EXP-04": dict(glucose_g=2, gas=[253, 480, 251, 484, 462], temp=[22.9, 24.3, 21.7, 24.0, 22.2]),
    "EXP-05": dict(glucose_g=4, gas=[260, 595, 578, 732, 781], temp=[21.9, 21.2, 23.7, 58.8, 28.3]),
    "EXP-06": dict(glucose_g=4, gas=[228, 470, 219, 578, 738], temp=[20.7, 22.4, 22.8, 28.0, 24.5]),
}


def _seed():
    """앱을 처음 열 때 시범 데이터를 기억에 올립니다."""
    if "runs" in st.session_state:
        return
    runs, meta = {}, []
    for eid, v in PILOT.items():
        runs[eid] = pd.DataFrame({"time_min": PILOT_T, "gas": v["gas"],
                                  "temp_c": v["temp"], "od": PILOT_OD[v["glucose_g"]]})
        meta.append({"id": eid, "date": "2026-12-16", "glucose_g": v["glucose_g"],
                     "yeast_g": 0.6, "memo": f"시범 실험 · 비커 {eid[-1]}"})
    st.session_state["runs"] = runs
    st.session_state["meta"] = pd.DataFrame(meta)
    st.session_state["trash"] = {}


_seed()


def experiments():
    return st.session_state["meta"].copy()


def get_run(eid):
    return st.session_state["runs"].get(eid)


def put_run(eid, df, meta):
    st.session_state["runs"][eid] = df.reset_index(drop=True)
    m = st.session_state["meta"]
    m = m[m["id"] != eid]
    st.session_state["meta"] = pd.concat([m, pd.DataFrame([meta])], ignore_index=True).sort_values("id")


def drop_run(eid):
    df = st.session_state["runs"].pop(eid, None)
    m = st.session_state["meta"]
    row = m[m["id"] == eid]
    if df is not None and not row.empty:
        st.session_state["trash"][eid] = (df, row.iloc[0].to_dict())
    st.session_state["meta"] = m[m["id"] != eid]


def undrop(eid):
    item = st.session_state["trash"].pop(eid, None)
    if item:
        put_run(eid, item[0], item[1])


def next_id():
    n = 0
    for v in st.session_state["meta"]["id"].astype(str):
        if v.startswith("EXP-"):
            try:
                n = max(n, int(v[4:]))
            except ValueError:
                pass
    return f"EXP-{n + 1:02d}"


# ══════════════════════════════════════════════════════════
# 계산
# ══════════════════════════════════════════════════════════
def process_run(raw):
    d = raw.copy()
    for c in ("temp_c", "od"):
        if c not in d.columns:
            d[c] = np.nan
    d = d.sort_values("time_min").reset_index(drop=True)
    d["time_h"] = d["time_min"] / 60
    win = 15 if len(d) > 60 else 1
    span = d["time_min"].max() - d["time_min"].min()
    head = d["gas"].head(max(1, win)) if span <= 0 else d.loc[d["time_min"] <= max(5, span * 0.02), "gas"]
    d["gas_change"] = d["gas"] - head.mean()
    smooth = d["gas_change"].rolling(win, center=True, min_periods=1).mean()
    dt = d["time_h"].diff().where(lambda x: x > 0)
    d["gas_rate"] = (smooth.diff() / dt).rolling(win, center=True, min_periods=1).mean().fillna(0)
    return d


def gas_rise_at(d, hours=1.5):
    return float(np.interp(hours, d["time_h"], d["gas_change"])) if len(d) else np.nan


def find_problems(d):
    out = []
    for _, r in d.iterrows():
        t, g, c = int(r["time_min"]), r.get("gas"), r.get("temp_c")
        if pd.notna(g) and (g > GAS_MAX or g < 0):
            out.append((t, "가스값", f"{g:g}", f"센서는 0~{GAS_MAX}까지만 나옵니다"))
        elif pd.notna(g) and g >= GAS_MAX - 3:
            out.append((t, "가스값", f"{g:g}", "센서가 최대치에 닿았습니다 (포화)"))
        if pd.notna(c) and not (TEMP_OK[0] <= c <= TEMP_OK[1]):
            out.append((t, "온도", f"{c:g} ℃", "물 온도로는 있을 수 없는 값입니다"))
    return out


def gompertz(t, A, mu, lam):
    return A * np.exp(-np.exp(mu * np.e / A * (lam - t) + 1))


def fit_gompertz(t, y, a_max=5.0, mu_max=1.0):
    """측정값에 곰페르츠 곡선을 맞춥니다 (AI 아님, 그냥 계산)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    m = ~np.isnan(y)
    if m.sum() < 4:
        return None
    t, y = t[m], y[m] - y[m][0]
    try:
        p, _ = curve_fit(gompertz, t, y, p0=[max(y.max(), a_max * 0.2), mu_max * 0.3, .2],
                         bounds=([1e-6, 1e-6, 0], [a_max, mu_max, 5]), maxfev=60000)
    except Exception:
        return None
    r2 = 1 - ((y - gompertz(t, *p)) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
    return {"A": p[0], "mu": p[1], "lam": p[2], "r2": r2}


def fit_gas_curve(d):
    """발효 가스 지표 자체에 곡선을 맞춥니다 — AI 파일이 필요 없습니다."""
    y = d["gas_change"].astype(float)
    if y.notna().sum() < 4:
        return None
    top = max(float(y.max()), 1.0)
    dur = max(float(d["time_h"].max()), 1.0)
    return fit_gompertz(d["time_h"], y, a_max=top * 2, mu_max=top / dur * 6)


# ══════════════════════════════════════════════════════════
# AI 모델
# ══════════════════════════════════════════════════════════
EXAMPLE_MODEL = {
    "is_example": True, "targets": ["A", "mu", "lam"],
    "model1": {"features": ["glucose"], "coef": [[0.08975], [0.18125], [0.03425]],
               "intercept": [0.5955, 0.321167, 0.861167]},
    "model2": {"features": ["glucose", "gas_rise_2h"],
               "coef": [[0.021067, 0.000939], [0.138688, 0.000582], [0.026721, 0.000103]],
               "intercept": [0.588064, 0.316559, 0.860352]},
    "range": {"glucose": [0, 4], "gas_rise_2h": [-20, 335]}, "t_measured": 4,
    "rmse": {"model1": {"A": 0.3871, "mu": 0.2399, "lam": 0.0424},
             "model2": {"A": 0.1731, "mu": 0.1073, "lam": 0.019}},
}


@st.cache_data(show_spinner=False)
def load_model(stamp):
    if MODEL_FILE.exists():
        try:
            m = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
            m.setdefault("is_example", False)
            return m
        except Exception:
            pass
    return dict(EXAMPLE_MODEL)


def get_model():
    return load_model(MODEL_FILE.stat().st_mtime if MODEL_FILE.exists() else 0)


def predict(model, glucose, gas_rise=None):
    key = "model2" if (gas_rise is not None and "model2" in model) else "model1"
    m = model[key]
    x = [glucose] if key == "model1" else [glucose, gas_rise]
    v = [float(np.dot(c, x) + b) for c, b in zip(m["coef"], m["intercept"])]
    return {"A": max(v[0], 0.0), "mu": max(v[1], 1e-3), "lam": max(v[2], 0.0), "used": key}


def out_of_range(model, glucose, gas_rise=None):
    msgs, rg = [], model.get("range", {})
    if "glucose" in rg and not (rg["glucose"][0] <= glucose <= rg["glucose"][1]):
        msgs.append(f"포도당 {glucose:g} g 은 배운 범위({rg['glucose'][0]:g}~{rg['glucose'][1]:g} g) 밖이에요")
    if gas_rise is not None and "gas_rise_2h" in rg and not (rg["gas_rise_2h"][0] <= gas_rise <= rg["gas_rise_2h"][1]):
        msgs.append(f"가스 증가량 {gas_rise:.0f} 은 배운 범위({rg['gas_rise_2h'][0]:.0f}~{rg['gas_rise_2h'][1]:.0f}) 밖이에요")
    return msgs


# ══════════════════════════════════════════════════════════
# 그래프 · 내려받기
# ══════════════════════════════════════════════════════════
def style_fig(fig, height=330, ytitle="", xtitle="시간 (h)"):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=34, b=10),
                      plot_bgcolor="white", paper_bgcolor="white", font=dict(size=13),
                      hovermode="x unified", legend=dict(orientation="h", y=1.13, x=0))
    fig.update_xaxes(title=xtitle, gridcolor="#eceee9", zeroline=False)
    fig.update_yaxes(title=ytitle, gridcolor="#eceee9", zeroline=False)
    return fig


def curve_figure(p, t_measured=4.0, t_max=8.0, points=None):
    ts = np.linspace(0, t_max, 160)
    y = gompertz(ts, p["A"], p["mu"], p["lam"])
    solid = ts <= t_measured
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts[solid], y=y[solid], mode="lines", name="AI가 추정한 곡선",
                             line=dict(color=GREEN, width=3)))
    if t_max > t_measured:
        fig.add_trace(go.Scatter(x=ts[~solid], y=y[~solid], mode="lines",
                                 name="실험으로 확인 안 한 구간",
                                 line=dict(color=GREEN, width=2, dash="dot")))
    if points is not None and len(points[0]):
        fig.add_trace(go.Scatter(x=points[0], y=points[1], mode="markers", name="실측 OD",
                                 marker=dict(color=WARN, size=9)))
    return style_fig(fig, ytitle="OD 증가량 (처음 대비)")


def to_excel(sheets):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()


def build_tables(rise_h=1.5):
    summary, longs = [], []
    for _, e in experiments().iterrows():
        raw = get_run(e["id"])
        if raw is None or raw.empty:
            continue
        d = process_run(raw)
        row = {"exp_id": e["id"], "date": e.get("date", ""), "glucose_g": e.get("glucose_g", np.nan),
               "gas_rise": gas_rise_at(d, rise_h), "gas_final": float(d["gas_change"].iloc[-1]),
               "gas_max_rate": float(d["gas_rate"].max()),
               "temp_mean": float(d["temp_c"][d["temp_c"].between(*TEMP_OK)].mean())
               if d["temp_c"].notna().any() else np.nan,
               "hit_max": int((d["gas"] >= GAS_MAX - 3).any()), "n_problem": len(find_problems(d))}
        fit = fit_gompertz(d["time_h"], d["od"]) if d["od"].notna().sum() >= 4 else None
        if fit:
            row.update({"od_A": fit["A"], "od_mu": fit["mu"], "od_lam": fit["lam"], "od_r2": fit["r2"]})
        summary.append(row)
        g = d.copy()
        g.insert(0, "glucose_g", e.get("glucose_g", np.nan))
        g.insert(0, "exp_id", e["id"])
        longs.append(g)
    s = pd.DataFrame(summary)
    l = pd.concat(longs, ignore_index=True) if longs else pd.DataFrame()
    return (s.round(4) if not s.empty else s), (l.round(4) if not l.empty else l)


def style():
    st.markdown("""<style>
      header[data-testid="stHeader"]{background:#0F6B5C}
      header[data-testid="stHeader"] *{color:#fff !important}
      [data-testid="stTopNavLink"]{color:#cfe3de !important}
      [data-testid="stTopNavLink"][aria-current="page"]{color:#fff !important;font-weight:600}
      .stApp{background:#F5F6F2}
      .block-container{padding-top:2.4rem;max-width:960px}
      [data-testid="stMetricValue"]{font-size:1.5rem;color:#0F6B5C}
      [data-testid="stBaseButton-primary"]{background:#0F6B5C;border-color:#0F6B5C;color:#fff}
      [data-testid="stBaseButton-primary"]:hover,
      [data-testid="stBaseButton-primary"]:focus{background:#0a5247;border-color:#0a5247;color:#fff}
      [data-testid="stBaseButton-secondary"]:hover{border-color:#0F6B5C;color:#0F6B5C}
      h1{letter-spacing:-.5px}
    </style>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# 화면 1 — 홈
# ══════════════════════════════════════════════════════════
def page_home():
    style()
    P = st.session_state["pages"]
    st.markdown("""
<div style="background:linear-gradient(135deg,#0F6B5C,#148974);color:#fff;
            border-radius:14px;padding:26px 22px;margin-bottom:18px">
  <div style="font-size:23px;font-weight:700;letter-spacing:-.5px;line-height:1.35">
    분광광도계가 없어도<br>효모 생장률을 구할 수 있어요</div>
  <div style="font-size:14.5px;opacity:.93;margin-top:9px">
    값싼 가스 센서로 잰 값을 넣으면, AI가 성장곡선과 생장률 숫자를 돌려줍니다.</div>
</div>""", unsafe_allow_html=True)

    steps = [("1", "실험 설계", "조건을 고르면 시간표가 나와요", "design"),
             ("2", "장치 만들기", "부품 · 배선 · 코드 · 점검", "device"),
             ("3", "측정 입력", "잰 값을 표에 적기", "entry"),
             ("4", "성장곡선", "곡선과 생장률 숫자", "growth")]
    for col, (n, title, desc, key) in zip(st.columns(4), steps):
        with col:
            st.markdown(
                f'<div style="background:#e6f2ef;color:#0a5247;width:28px;height:28px;border-radius:8px;'
                f'text-align:center;line-height:28px;font-weight:700;font-size:13px">{n}</div>'
                f'<div style="font-weight:700;font-size:14.5px;margin-top:7px">{title}</div>'
                f'<div style="font-size:11.5px;color:#6b7570;line-height:1.4;min-height:34px">{desc}</div>',
                unsafe_allow_html=True)
            if st.button("열기", key=f"go_{key}", width="stretch"):
                st.switch_page(P[key])

    st.divider()
    st.subheader("이 도구가 하는 일")
    st.write("효모가 자라는 정도는 보통 **분광광도계(OD600)** 로 잽니다. 학교나 작은 실험실에는 없는 경우가 많아요.")
    st.write("대신 발효로 생기는 기체를 **가스 센서**로 재고, 그 값에서 생장률을 되찾는 것이 이 도구입니다.")
    c1, c2 = st.columns(2)
    c1.info("**AI가 하는 일**\n\n실험에서 잰 발효 가스값으로 **생장률을 알아냅니다.** "
            "분광광도계가 있어야 알 수 있던 것을, 센서값만으로 구하는 거예요.")
    c2.info("**OD는 언제 쓰나요?**\n\nAI를 가르칠 때 썼습니다. 이 도구를 쓰는 사람은 **OD를 잴 필요가 없어요.**")
    st.caption(GAS_NOTE)

    st.divider()
    st.subheader("시범 실험")
    ex, m = experiments(), get_model()
    a, b, c = st.columns(3)
    a.metric("비커", f"{len(ex)}개")
    b.metric("포도당 조건", f"{ex['glucose_g'].nunique() if not ex.empty else 0}종")
    c.metric("총 시간", f"{m.get('t_measured', 4):g}시간")
    st.caption("포도당 0 / 2 / 4 g 을 각각 2개씩. 이 데이터가 도구 안에 들어 있어요.")
    if m.get("is_example"):
        st.warning("지금은 **예시 모델**로 움직입니다. 코랩에서 만든 `yeast_model.json` 을 "
                   "`app.py` 옆에 두면 그 모델을 씁니다.")
    else:
        st.success("코랩에서 만든 `yeast_model.json` 을 쓰고 있어요.")
    if st.button("실험 기록 보기"):
        st.switch_page(P["records"])


# ══════════════════════════════════════════════════════════
# 화면 2 — 실험 설계
# ══════════════════════════════════════════════════════════
def page_design():
    style()
    P = st.session_state["pages"]
    st.title("실험 설계")
    st.caption("조건을 고르면 측정 시간표와 점검표를 만들어 줍니다.")

    st.subheader("조건 고르기")
    c1, c2 = st.columns(2)
    glucose = c1.multiselect("포도당 종류 (g / 물 100 mL)", [0, 1, 2, 3, 4], default=[0, 2, 4])
    rep = c2.selectbox("종류마다 비커 수", [1, 2, 3], index=1)
    c3, c4 = st.columns(2)
    hours = c3.selectbox("총 실험 시간", [4, 6, 8, 10], index=2)
    step = c4.selectbox("측정 간격 (분)", [30, 50, 60, 90], index=2)

    n_beaker, n_round = len(glucose) * rep, int(hours * 60 // step) + 1
    a, b, c = st.columns(3)
    a.metric("비커 수", f"{n_beaker}개")
    b.metric("측정 횟수", f"{n_round}회")
    c.metric("학습 데이터", f"{n_beaker}줄")

    if n_beaker < 6:
        st.warning(f"**비커가 {n_beaker}개뿐이에요.** 학습 데이터가 {n_beaker}줄이라 AI가 제대로 배우기 어렵습니다. "
                   "종류마다 2개씩, 최소 6개를 권합니다.")
    if n_round < 6:
        st.warning(f"**측정이 {n_round}회뿐이에요.** 곡선 모양이 나오려면 6회 이상이 좋습니다.")
    if 0 not in glucose:
        st.warning("**포도당 0 g(대조군)이 빠졌어요.** 대조군이 없으면 "
                   "\"포도당 때문에 올라갔다\"를 보여줄 수 없습니다.")
    if n_beaker >= 6 and n_round >= 6 and 0 in glucose:
        st.success("이 조건이면 성장곡선과 AI 학습 모두 가능합니다.")

    st.divider()
    st.subheader("측정 시간표")
    rows = [{"회차": i + 1, "시각": f"{i*step}분" if i * step < 60 else
             (f"{i*step//60}시간" if (i * step) % 60 == 0 else f"{i*step//60}시간 {(i*step)%60}분"),
             "분": i * step, "잴 것": "가스 + 온도", "비커": f"{n_beaker}개 전부"} for i in range(n_round)]
    plan = pd.DataFrame(rows)
    st.dataframe(plan.drop(columns=["분"]), width="stretch", hide_index=True,
                 height=min(420, 45 + 35 * n_round))

    d1, d2 = st.columns(2)
    d1.download_button("시간표 내려받기 (CSV)", plan.to_csv(index=False).encode("utf-8-sig"),
                       file_name="측정시간표.csv", width="stretch")
    if d2.button("측정 입력표로 만들기", type="primary", width="stretch"):
        st.session_state["plan"] = {"times": [r["분"] for r in rows],
                                    "glucose": sorted(glucose), "rep": rep}
        st.switch_page(P["entry"])

    st.divider()
    st.subheader("지켜야 할 것")
    st.markdown(f"""
- 곡선이 제대로 나오려면 **측정 6회 이상** 필요해요
- 물 온도 **{TARGET_TEMP:g}℃ 유지**. 식으면 발효가 느려져 곡선이 안 펴져요
- 가스 센서 **예열 30분** 뒤에 효모를 넣으세요
- 센서를 옮겨 가며 잴 때는 비커마다 **1분 대기**, 다음 비커 전 **2~3분 회복**
- 뚜껑을 닫아야 기체가 쌓여요. 열려 있으면 값이 안 올라갑니다
""")

    st.divider()
    st.subheader("시범 실험은 이 권장안과 이렇게 달랐어요")
    st.dataframe(pd.DataFrame({
        "항목": ["총 시간", "측정 횟수", "OD 측정", "물 온도"],
        "권장": ["8시간", "9회", "모델 만들 때만", f"{TARGET_TEMP:g}℃"],
        "시범 실험": ["4시간", "5회", "종류당 1회", "약 22.9℃"]}),
        width="stretch", hide_index=True)
    st.caption("이 차이가 결과에 어떤 영향을 줬는지는 보고서의 한계 항목으로 그대로 쓸 수 있어요.")


ARDUINO_CODE = '''// 효모 발효 측정 — MQ-135 2개 + NTC 온도 센서 2개
// 1분마다 "가스①,온도①,가스②,온도②" 한 줄을 보냅니다.

const int PIN_GAS[2]  = {A0, A2};
const int PIN_TEMP[2] = {A1, A3};

const float R_FIXED = 10000.0;   // 모듈 고정저항 10kOhm
const float R0      = 10000.0;   // 25C 일 때 NTC 저항
const float B_VALUE = 3950.0;    // NTC B값
const float T0_K    = 298.15;

// 온도가 거꾸로 나오면 true 로 바꾸세요 (센서별로 따로)
const bool NTC_TO_VCC[2] = {false, false};
const bool TEST_MODE = false;    // 센서 없이 확인할 때 true

const int  SAMPLES  = 10;
const long INTERVAL = 60000;     // 1분마다
unsigned long lastSend = 0;

void setup() { Serial.begin(9600); }

float readAvg(int pin) {
  long sum = 0;
  for (int i = 0; i < SAMPLES; i++) { sum += analogRead(pin); delay(2); }
  return (float)sum / SAMPLES;
}

float readTempC(int n) {
  float raw = readAvg(PIN_TEMP[n]);
  if (raw < 1.0 || raw > 1022.0) return -999.0;   // 선 빠짐/합선
  float rNtc = NTC_TO_VCC[n] ? R_FIXED * (1023.0 - raw) / raw
                             : R_FIXED * raw / (1023.0 - raw);
  float invT = 1.0 / T0_K + (1.0 / B_VALUE) * log(rNtc / R0);
  return (1.0 / invT) - 273.15;
}

void loop() {
  if (millis() - lastSend < INTERVAL) return;
  lastSend = millis();
  for (int n = 0; n < 2; n++) {
    float gas, tempC;
    if (TEST_MODE) {
      gas   = 440.0 + (millis() / 60000.0) * (8.0 + n * 4) + random(-3, 4);
      tempC = 30.0 + random(-5, 6) / 10.0;
    } else {
      gas   = readAvg(PIN_GAS[n]);
      tempC = readTempC(n);
    }
    Serial.print(gas, 0); Serial.print(',');
    Serial.print(tempC, 1);
    if (n == 0) Serial.print(',');
  }
  Serial.println();
}
'''


# ══════════════════════════════════════════════════════════
# 화면 3 — 장치 만들기
# ══════════════════════════════════════════════════════════
def page_device():
    style()
    st.title("장치 만들기")
    st.caption("부품 → 배선 → 코드 → 점검까지 한 화면에 있습니다.")

    st.subheader("1. 부품")
    st.dataframe(pd.DataFrame({
        "부품": ["아두이노 우노", "MQ-135 가스 센서", "NTC 온도 센서", "점퍼선 / 브레드보드", "USB 케이블"],
        "개수": ["1", "2", "2", "—", "1"],
        "쓰임": ["값 읽기", "발효 기체", "물 온도", "연결", "노트북 연결"]}),
        width="stretch", hide_index=True)
    st.caption("아두이노 1대에 센서 2쌍이 들어갑니다. 비커 6개면 3대가 필요해요.")

    st.subheader("2. 배선")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame({
        "센서": ["MQ-135 ① AO", "온도 ① AO", "MQ-135 ② AO", "온도 ② AO", "VCC 전부", "GND 전부"],
        "핀": ["A0", "A1", "A2", "A3", "5V", "GND"]}), width="stretch", hide_index=True)
    with c2:
        st.info("센서는 **뚜껑 안쪽**에, 물에서 최대한 멀리 다세요. 물방울이 닿으면 값이 튑니다.")
        st.info("비커는 뚜껑을 **닫아야** 기체가 쌓여요.")

    st.subheader("3. 아두이노 코드")
    st.code(ARDUINO_CODE, language="cpp")
    st.download_button("코드 내려받기 (.ino)", ARDUINO_CODE.encode("utf-8"),
                       file_name="yeast_sensor.ino", type="primary")
    st.caption("아두이노 IDE → 파일 열기 → 업로드 → 시리얼 모니터(9600)")

    st.subheader("4. 잘 되는지 점검")
    res = st.data_editor(pd.DataFrame({
        "확인할 것": ["예열 시간 (분)", "기준값 (공기 중)", "입김 불었을 때 최고값", "회복까지 걸린 시간 (분)"],
        "기준": ["30 이상", "300~500", "기준값 +30 이상", "3 이내"],
        "내 값": [None, None, None, None]}),
        width="stretch", hide_index=True, disabled=["확인할 것", "기준"],
        column_config={"내 값": st.column_config.NumberColumn(format="%g")})
    v = res["내 값"]
    if v.notna().all():
        base, peak = float(v.iloc[1]), float(v.iloc[2])
        if float(v.iloc[0]) >= 30 and (peak - base) >= 30 and float(v.iloc[3]) <= 3:
            st.success(f"**통과** — 입김에 {peak - base:.0f} 만큼 올라갔어요. 실험을 시작해도 됩니다.")
        else:
            st.warning("기준을 못 넘은 항목이 있어요. 예열을 더 하거나 배선을 확인하세요.")
    else:
        st.caption("네 칸을 모두 채우면 통과 여부를 알려드려요.")

    st.info("입김을 불면 값이 **올라갔다가** 원래대로 **돌아와야** 정상입니다. "
            f"값이 {GAS_MAX} 근처에 붙어 있으면 센서가 포화된 것이라 실험에 쓸 수 없어요.")
    st.info("손으로 온도 센서를 감쌌을 때 숫자가 **내려가면** 코드의 `NTC_TO_VCC` 를 `true` 로 바꾸세요.")


# ══════════════════════════════════════════════════════════
# 화면 4 — 측정 입력
# ══════════════════════════════════════════════════════════
def page_entry():
    style()
    st.title("측정 입력")
    st.caption("가스값과 온도만 채우면 됩니다. OD는 넣지 않아요.")
    st.info("올린 값은 이 창을 닫으면 사라져요. **실험 기록** 화면에서 CSV로 내려받아 두세요.")

    mode = st.radio("무엇을 하시겠어요?", ["새 실험 입력", "이미 있는 실험 고치기", "CSV 올리기"],
                    horizontal=True, label_visibility="collapsed")

    if mode == "새 실험 입력":
        plan = st.session_state.get("plan")
        if plan:
            st.success(f"실험 설계에서 만든 시간표를 가져왔어요 — {len(plan['times'])}회 · "
                       f"포도당 {', '.join(str(g) for g in plan['glucose'])} g")
        times = plan["times"] if plan else [0, 60, 120, 180, 240]
        glus = plan["glucose"] if plan else [0, 2, 4]
        rep = plan["rep"] if plan else 2

        c1, c2 = st.columns(2)
        date = c1.date_input("실험 날짜")
        yeast = c2.number_input("효모 (g / 물 100 mL)", 0.0, 10.0, 0.6, 0.1, format="%g")

        beakers = [(i + 1, g) for i, g in enumerate([g for g in glus for _ in range(rep)])]
        st.caption(f"비커 {len(beakers)}개 — " + ", ".join(f"{n}번 {g}g" for n, g in beakers))

        blank = {"시간 (분)": times}
        for n, _ in beakers:
            blank[f"{n}번 가스"] = [None] * len(times)
            blank[f"{n}번 온도"] = [None] * len(times)
        cfg = {c: st.column_config.NumberColumn(format="%g") for c in blank}
        table = st.data_editor(pd.DataFrame(blank), num_rows="dynamic", width="stretch",
                               hide_index=True, column_config=cfg)
        st.caption("빈칸은 비워 두세요. 나중에 다시 와서 채울 수 있어요.")

        if st.button("저장", type="primary"):
            saved = []
            for n, g in beakers:
                gc, tc = f"{n}번 가스", f"{n}번 온도"
                sub = table[["시간 (분)", gc, tc]].dropna(subset=[gc])
                if sub.empty:
                    continue
                eid = next_id()
                put_run(eid, pd.DataFrame({"time_min": sub["시간 (분)"].astype(float),
                                           "gas": sub[gc].astype(float),
                                           "temp_c": sub[tc], "od": np.nan}),
                        {"id": eid, "date": str(date), "glucose_g": g, "yeast_g": yeast,
                         "memo": f"직접 입력 · 비커 {n}"})
                saved.append(f"{eid}(비커 {n}, {g}g)")
            if saved:
                st.success("저장했어요 — " + ", ".join(saved))
                st.session_state.pop("plan", None)
            else:
                st.warning("가스값이 하나도 없어요. 한 칸이라도 채워 주세요.")

    elif mode == "이미 있는 실험 고치기":
        ex = experiments()
        if ex.empty:
            st.info("저장된 실험이 없어요.")
            return
        label = {f"{r['id']} · 포도당 {r['glucose_g']:g}g": r["id"] for _, r in ex.iterrows()}
        eid = label[st.selectbox("실험 고르기", list(label))]
        raw = get_run(eid)
        show = raw.rename(columns={"time_min": "시간 (분)", "gas": GAS_LABEL, "temp_c": "온도 (℃)"})
        show = show[["시간 (분)", GAS_LABEL, "온도 (℃)"]]
        edited = st.data_editor(show, num_rows="dynamic", width="stretch", hide_index=True,
                                column_config={c: st.column_config.NumberColumn(format="%g") for c in show.columns})
        back = edited.rename(columns={"시간 (분)": "time_min", GAS_LABEL: "gas", "온도 (℃)": "temp_c"})
        bad = find_problems(back.dropna(subset=["time_min", "gas"]))
        if bad:
            st.warning("이상한 값이 있어요 — " + " / ".join(f"{t}분 {k} {v}" for t, k, v, _ in bad))
        if st.button("저장", type="primary"):
            old = raw.set_index("time_min")["od"] if "od" in raw.columns else None
            back = back.dropna(subset=["time_min", "gas"])
            back["od"] = back["time_min"].map(old) if old is not None else np.nan
            meta = ex[ex["id"] == eid].iloc[0].to_dict()
            put_run(eid, back, meta)
            st.success(f"{eid} 저장했어요.")

    else:
        st.info("필요한 열: `time_min`(분), `gas`(발효 가스 지표), `temp_c`(온도). `od`는 없어도 됩니다.")
        up = st.file_uploader("CSV 고르기", type="csv")
        c1, c2 = st.columns(2)
        glu = c1.number_input("포도당 (g / 물 100 mL)", 0.0, 50.0, 2.0, 0.5, format="%g")
        date = c2.date_input("실험 날짜")
        if up is not None:
            df = pd.read_csv(up)
            st.dataframe(df.head(10), width="stretch", hide_index=True)
            if {"time_min", "gas"} <= set(df.columns):
                if st.button("저장", type="primary"):
                    for c in ("temp_c", "od"):
                        if c not in df:
                            df[c] = np.nan
                    eid = next_id()
                    put_run(eid, df[["time_min", "gas", "temp_c", "od"]],
                            {"id": eid, "date": str(date), "glucose_g": glu,
                             "yeast_g": 0.6, "memo": "CSV 올림"})
                    st.success(f"{eid} 로 저장했어요.")
            else:
                st.error("`time_min` 과 `gas` 열이 꼭 있어야 해요.")
    st.caption(GAS_NOTE)


def _runs():
    out = {}
    for _, e in experiments().iterrows():
        raw = get_run(e["id"])
        if raw is not None and not raw.empty:
            out[e["id"]] = (e, process_run(raw))
    return out


# ══════════════════════════════════════════════════════════
# 화면 5 — 실험 데이터
# ══════════════════════════════════════════════════════════
def page_data():
    style()
    st.title("실험 데이터")
    st.caption("넣은 값을 그래프로 확인하고, 이상한 값을 자동으로 잡아냅니다.")
    runs = _runs()
    if not runs:
        st.info("저장된 실험이 없어요. **측정 입력** 화면에서 값을 먼저 넣어 주세요.")
        return

    bad = [(eid, *p) for eid, (e, d) in runs.items() for p in find_problems(d)]
    if bad:
        lines = "\n".join(f"- **{eid}** · {t}분 · {k} **{v}** — {why}" for eid, t, k, v, why in bad)
        st.warning(f"**이상한 값 {len(bad)}개를 찾았어요**\n\n{lines}\n\n분석에서 빼거나 고쳐 주세요.")
    else:
        st.success("이상한 값은 없어요.")

    groups = {}
    for eid, (e, d) in runs.items():
        groups.setdefault(float(e["glucose_g"]), []).append(d)

    st.subheader("포도당별 발효 가스 지표")
    fig = go.Figure()
    for g in sorted(groups):
        ds = groups[g]
        t = ds[0]["time_h"]
        y = np.nanmean([d["gas_change"].values[:len(t)] for d in ds], axis=0)
        fig.add_trace(go.Scatter(x=t, y=y, mode="lines+markers", name=f"{g:g} g",
                                 line=dict(color=GLU_COLOR.get(g, TEAL), width=3)))
    st.plotly_chart(style_fig(fig, ytitle=GAS_AXIS), width="stretch")
    st.caption(GAS_NOTE)

    st.subheader("대사열")
    st.write("효모가 양분을 쓰면서 내는 열입니다. 물 온도로 확인할 수 있어요.")
    tf, rows, allt = go.Figure(), [], []
    for g in sorted(groups):
        ds = groups[g]
        t = ds[0]["time_h"]
        arr = np.array([d["temp_c"].where(d["temp_c"].between(*TEMP_OK)).values[:len(t)] for d in ds], float)
        y = np.nanmean(arr, axis=0)
        allt.append(y)
        tf.add_trace(go.Scatter(x=t, y=y, mode="lines+markers", name=f"{g:g} g",
                                line=dict(color=GLU_COLOR.get(g, TEAL), width=3)))
        ok = y[~np.isnan(y)]
        if len(ok) >= 2:
            rows.append({"포도당": f"{g:g} g", "처음": round(float(ok[0]), 1),
                         "끝": round(float(ok[-1]), 1), "변화": round(float(ok[-1] - ok[0]), 1)})
    tf.add_hline(y=TARGET_TEMP, line=dict(color=WARN, width=2, dash="dash"),
                 annotation_text=f"목표 {TARGET_TEMP:g}℃", annotation_position="top left")
    st.plotly_chart(style_fig(tf, ytitle="물 온도 (℃)"), width="stretch")

    flat = np.concatenate([a[~np.isnan(a)] for a in allt]) if allt else np.array([])
    if flat.size:
        a, b, c = st.columns(3)
        a.metric("평균", f"{flat.mean():.1f}℃")
        b.metric("최저~최고", f"{flat.min():.1f}~{flat.max():.1f}")
        c.metric("목표와 차이", f"{flat.mean() - TARGET_TEMP:+.1f}℃")
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        up = [r["포도당"] for r in rows if r["변화"] > 1]
        if up:
            st.write(f"**{', '.join(up)}** 비커에서 온도가 올라갔어요. "
                     "포도당을 많이 쓴 비커일수록 대사열이 크게 나온 것으로 보입니다.")
    if flat.size and abs(flat.mean() - TARGET_TEMP) > 2:
        st.warning(f"**온도가 목표보다 {TARGET_TEMP - flat.mean():.1f}℃ 낮았어요**\n\n"
                   f"{TARGET_TEMP:g}℃로 맞추기로 했는데 평균 {flat.mean():.1f}℃였습니다. "
                   "효모는 온도가 낮으면 느리게 자라요. 곡선이 충분히 펴지지 않은 가장 큰 이유입니다.")
    if any(k == "온도" for _, _, k, _, _ in bad):
        st.warning("**대사열은 단정하면 안 돼요**\n\n온도 센서가 불가능한 값을 낸 적이 있습니다. "
                   "센서 문제일 수도 있어요. 다음 실험에서 다시 확인해야 할 항목입니다.")

    st.divider()
    st.subheader("비커별 자세히 보기")
    label = {f"{eid} · 포도당 {e['glucose_g']:g}g": eid for eid, (e, d) in runs.items()}
    e, d = runs[label[st.selectbox("비커 고르기", list(label))]]
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{GAS_LABEL} 처음 → 끝", f"{d['gas'].iloc[0]:g} → {d['gas'].iloc[-1]:g}")
    m2.metric("지표 증가량", f"{d['gas_change'].iloc[-1]:+.0f}")
    tv = d["temp_c"].where(d["temp_c"].between(*TEMP_OK))
    m3.metric("평균 온도", f"{tv.mean():.1f}℃" if tv.notna().any() else "—")
    st.dataframe(d[["time_min", "time_h", "gas", "gas_change", "temp_c"]].rename(columns={
        "time_min": "시간 (분)", "time_h": "시간 (h)", "gas": GAS_LABEL,
        "gas_change": "지표 증가량", "temp_c": "온도 (℃)"}).round(2),
        width="stretch", hide_index=True)


# ══════════════════════════════════════════════════════════
# 화면 6 — 성장곡선
# ══════════════════════════════════════════════════════════
def page_growth():
    style()
    st.title("성장곡선")
    st.caption("실험에서 잰 발효 가스값으로 성장곡선을 그립니다. 두 가지 방법을 나란히 보여줘요.")

    model = get_model()
    t_meas = float(model.get("t_measured", 4))

    ex = experiments()
    choices = {"직접 입력 (가스값 하나만)": None}
    for _, e in ex.iterrows():
        choices[f"{e['id']} · 포도당 {e['glucose_g']:g}g"] = e["id"]
    names = list(choices)
    best = 0
    if len(names) > 1:
        rises = {}
        for nm, i in choices.items():
            if i is None:
                continue
            r = get_run(i)
            if r is not None and not r.empty:
                rises[nm] = float(process_run(r)["gas_change"].max())
        if rises:
            best = names.index(max(rises, key=rises.get))
    pickname = st.selectbox("불러오기", names, index=best)
    eid = choices[pickname]

    glu_d, rise_d, temp_d, run = 2.0, 100.0, TARGET_TEMP, None
    if eid:
        raw = get_run(eid)
        if raw is not None and not raw.empty:
            run = process_run(raw)
            glu_d = float(ex.loc[ex["id"] == eid, "glucose_g"].iloc[0])
            rise_d = float(gas_rise_at(run, 1.5))
            tv = run["temp_c"].where(run["temp_c"].between(*TEMP_OK))
            temp_d = float(tv.mean()) if tv.notna().any() else TARGET_TEMP

    c1, c2, c3 = st.columns(3)
    glucose = c1.number_input("포도당 (g / 물 100 mL)", 0.0, 50.0, glu_d, 0.5, format="%g")
    rise = c2.number_input("가스값 증가량 (1.5시간째)", -500.0, 2000.0, rise_d, 1.0, format="%g")
    temp = c3.number_input("실험 중 평균 온도 (℃)", 0.0, 60.0, round(temp_d, 1), 0.1, format="%g")
    st.caption("OD는 넣지 않습니다. 실험에서는 재지 않는 값이에요.")

    if st.button("성장곡선 그리기", type="primary", width="stretch"):
        st.session_state["drew"] = {"eid": eid, "name": pickname, "glucose": glucose,
                                    "rise": rise, "temp": temp}
    drew = st.session_state.get("drew")
    if not drew:
        st.info("값을 확인하고 **성장곡선 그리기** 를 누르세요.")
        return
    if drew["eid"] != eid:
        st.caption(f"지금 보이는 결과는 **{drew['name']}** 입니다. 바꾸려면 버튼을 다시 누르세요.")
    glucose, rise, temp = drew["glucose"], drew["rise"], drew["temp"]
    run2 = process_run(get_run(drew["eid"])) if drew["eid"] else None

    st.divider()

    # ── ① 계산으로 그린 곡선 (AI 없음) ───────────────────
    st.subheader("① 계산으로 그린 곡선")
    st.caption("잰 발효 가스값에 곰페르츠 식을 직접 맞췄습니다. **AI를 쓰지 않아요.**")
    top = float(run2["gas_change"].max()) if run2 is not None else 0.0
    flat = run2 is not None and top < 20
    gfit = None if flat else (fit_gas_curve(run2) if run2 is not None else None)
    if flat:
        st.info(f"**가스값이 거의 안 올랐어요** (가장 많이 올랐을 때 {top:+.0f}). "
                "포도당을 안 넣은 대조군이거나, 발효가 일어나지 않은 실험이에요. "
                "올라가는 곡선이 없으니 맞출 곡선도 없습니다. **포도당을 넣은 비커**를 골라 보세요.")
    elif gfit is None:
        st.info("이 곡선은 **불러오기로 실험을 고른 경우**에만 그려져요. "
                "가스값이 4개 이상 있어야 곡선을 맞출 수 있습니다.")
    else:
        ts = np.linspace(0, max(8.0, t_meas + 2), 160)
        yc = gompertz(ts, gfit["A"], gfit["mu"], gfit["lam"])
        f1 = go.Figure()
        solid = ts <= t_meas
        f1.add_trace(go.Scatter(x=ts[solid], y=yc[solid], mode="lines", name="계산으로 그린 곡선",
                                line=dict(color=TEAL, width=3)))
        f1.add_trace(go.Scatter(x=ts[~solid], y=yc[~solid], mode="lines",
                                name="실험으로 확인 안 한 구간",
                                line=dict(color=TEAL, width=2, dash="dot")))
        f1.add_trace(go.Scatter(x=run2["time_h"], y=run2["gas_change"], mode="markers",
                                name="잰 가스값", marker=dict(color=TEAL, size=9, symbol="circle-open")))
        st.plotly_chart(style_fig(f1, ytitle=GAS_AXIS), width="stretch")
        a, b, c = st.columns(3)
        a.metric("최대 증가량 A", f"{gfit['A']:.0f}", help="센서값 단위")
        b.metric("최대 속도 µ", f"{gfit['mu']:.0f}", help="센서값 / 시간")
        c.metric("지연기 λ", f"{gfit['lam']:.2f}", help="시간")
        st.caption(f"곡선이 얼마나 잘 맞았나 (R²) : {gfit['r2']:.3f}")
        if gfit["r2"] < 0.7:
            st.warning(f"**가스값이 들쭉날쭉해서 곡선이 잘 안 맞았어요** (R² = {gfit['r2']:.2f}). "
                       "센서를 비커 사이에서 옮길 때 회복 시간이 모자랐을 수 있어요. "
                       "이 비커의 ① 숫자는 참고만 하세요.")

    # ── ② AI가 추정한 곡선 ────────────────────────────────
    st.divider()
    st.subheader("② AI가 추정한 곡선")
    st.caption(f"코랩에서 배운 모델이 **생장률(OD 기준)** 을 추정했습니다. "
               f"사용 중인 모델: {'예시 모델' if model.get('is_example') else 'yeast_model.json'}")
    p = predict(model, glucose, rise)
    points = None
    if run2 is not None and run2["od"].notna().sum() >= 2:
        od = run2[["time_h", "od"]].dropna()
        points = (od["time_h"].values, (od["od"] - od["od"].iloc[0]).values)
    st.plotly_chart(curve_figure(p, t_meas, max(8.0, t_meas + 2), points), width="stretch")
    a, b, c = st.columns(3)
    a.metric("최대 생장량 A", f"{p['A']:.2f}", help="OD 증가량")
    b.metric("최대 속도 µ", f"{p['mu']:.2f}", help="OD / 시간")
    c.metric("지연기 λ", f"{p['lam']:.2f}", help="시간")
    if model.get("is_example"):
        st.warning("지금은 **예시 모델**입니다. 코랩에서 만든 `yeast_model.json` 을 옆에 두면 그 모델을 씁니다.")

    # ── ③ 두 곡선 비교 ───────────────────────────────────
    if gfit:
        st.divider()
        st.subheader("③ 두 곡선 비교")
        st.caption("단위가 달라서(센서값 vs OD) 각자의 최대값을 1로 맞춰 **모양만** 겹쳤습니다.")
        ts = np.linspace(0, max(8.0, t_meas + 2), 160)
        y1 = gompertz(ts, gfit["A"], gfit["mu"], gfit["lam"]) / max(gfit["A"], 1e-9)
        y2 = gompertz(ts, p["A"], p["mu"], p["lam"]) / max(p["A"], 1e-9)
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=ts, y=y1, mode="lines", name="① 계산으로 그린 곡선",
                                line=dict(color=TEAL, width=3)))
        f3.add_trace(go.Scatter(x=ts, y=y2, mode="lines", name="② AI가 추정한 곡선",
                                line=dict(color=GREEN, width=3, dash="dash")))
        st.plotly_chart(style_fig(f3, ytitle="최대값을 1로 맞춘 값"), width="stretch")

        cmp = pd.DataFrame({
            "항목": ["지연기 λ (시간)", "최대 생장량 A", "최대 속도 µ"],
            "① 계산": [round(gfit["lam"], 2), f"{gfit['A']:.0f} (센서값)", f"{gfit['mu']:.0f} (센서값/h)"],
            "② AI 추정": [round(p["lam"], 2), f"{p['A']:.2f} (OD)", f"{p['mu']:.2f} (OD/h)"],
        })
        st.dataframe(cmp, width="stretch", hide_index=True)
        dl = abs(gfit["lam"] - p["lam"])
        if dl < 0.5:
            st.success(f"**지연기가 {dl:.2f}시간 차이**밖에 안 나요. 두 방법이 비슷한 때에 "
                       "발효·생장이 시작됐다고 보는 거예요.")
        else:
            st.info(f"지연기가 **{dl:.2f}시간** 차이 나요. 가스가 쌓이는 시점과 효모가 자라는 시점이 "
                    "어긋났거나, 둘 중 하나가 잘 안 맞은 거예요.")
        st.caption("A와 µ는 단위가 달라서 숫자를 직접 비교하면 안 돼요. 같은 단위인 **지연기 λ**만 "
                   "곧바로 비교할 수 있습니다.")

    # ── 경고 ─────────────────────────────────────────────
    st.divider()
    for m in out_of_range(model, glucose, rise):
        st.warning(f"**배운 범위 밖이에요** — {m}. 추정이 많이 어긋날 수 있습니다.")
    if abs(temp - TARGET_TEMP) > 2:
        worse = "작을" if temp < TARGET_TEMP else "클"
        st.warning(f"**온도가 기준에서 벗어났어요 — 추정을 그대로 믿지 마세요**\n\n"
                   f"이 모델은 **{TARGET_TEMP:g}℃** 를 기준으로 만들어졌는데, 이 실험의 평균 온도는 "
                   f"**{temp:.1f}℃** 였습니다. 실제 생장률은 추정값보다 {worse} 수 있어요.")

    # ── 실측 OD 비교 (시범 실험에만) ──────────────────────
    if run2 is not None and run2["od"].notna().sum() >= 4:
        real = fit_gompertz(run2["time_h"], run2["od"])
        if real:
            st.subheader("실측값과 비교")
            cmp2 = pd.DataFrame({"항목": ["최대 생장량 A", "최대 속도 µ", "지연기 λ"],
                                 "실측": [real["A"], real["mu"], real["lam"]],
                                 "AI 추정": [p["A"], p["mu"], p["lam"]]})
            cmp2["차이"] = (cmp2["AI 추정"] - cmp2["실측"]).abs()
            st.dataframe(cmp2.round(3), width="stretch", hide_index=True)
            st.info("이 비교는 **시범 실험처럼 OD를 따로 잰 경우**에만 나옵니다. "
                    "보통의 실험에서는 OD를 재지 않으니 이 표가 없어요.")
            sheets = {"AI vs 실측": cmp2.round(4),
                      "측정값": run2[["time_min", "gas", "gas_change", "temp_c", "od"]].round(3)}
            if gfit:
                sheets["두 곡선 비교"] = cmp
            st.download_button("이 결과 엑셀로 내려받기", to_excel(sheets),
                               file_name=f"{drew['eid']}_성장곡선.xlsx")

    rm = model.get("rmse", {})
    if rm:
        st.subheader("모델 정확도")
        rows = [{"입력": name, **{k: round(v, 3) for k, v in rm[key].items()}}
                for key, name in [("model1", "포도당만"), ("model2", "포도당 + 가스값")] if key in rm]
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption("하나씩 빼고 맞혀 보는 방식(LOOCV)의 평균 오차. 작을수록 좋아요.")

    st.warning("**지금 모델의 한계**\n\n시범 실험에서 OD를 포도당 종류당 한 번만 쟀습니다. "
               "학습에 쓸 수 있는 줄이 **3줄**뿐이라, 가스값이 생장률에 주는 영향을 모델이 충분히 "
               "배우지 못했습니다. 비커마다 OD를 따로 재면 크게 좋아집니다.")


# ══════════════════════════════════════════════════════════
# 화면 7 — 조건 비교
# ══════════════════════════════════════════════════════════
def page_compare():
    style()
    st.title("조건 비교")
    st.caption("포도당 양이 다른 비커들을 한 그래프에 겹쳐 봅니다.")
    runs = _runs()
    if not runs:
        st.info("저장된 실험이 없어요.")
        return

    groups = {}
    for eid, (e, d) in runs.items():
        groups.setdefault(float(e["glucose_g"]), []).append(d)
    pick = st.multiselect("비교할 포도당 (g)", sorted(groups), default=sorted(groups))
    if not pick:
        st.info("하나 이상 골라 주세요.")
        return

    model = get_model()
    t_meas = float(model.get("t_measured", 4))
    ts = np.linspace(0, max(8.0, t_meas + 2), 160)
    fc, fg, rows = go.Figure(), go.Figure(), []
    for g in sorted(pick):
        ds = groups[g]
        color = GLU_COLOR.get(g, TEAL)
        rise = float(np.mean([gas_rise_at(d, 1.5) for d in ds]))
        p = predict(model, float(g), rise)
        fc.add_trace(go.Scatter(x=ts, y=gompertz(ts, p["A"], p["mu"], p["lam"]), mode="lines",
                                name=f"{g:g} g", line=dict(color=color, width=3)))
        t = ds[0]["time_h"]
        y = np.nanmean([d["gas_change"].values[:len(t)] for d in ds], axis=0)
        fg.add_trace(go.Scatter(x=t, y=y, mode="lines+markers", name=f"{g:g} g",
                                line=dict(color=color, width=3)))
        tv = pd.concat([d["temp_c"].where(d["temp_c"].between(*TEMP_OK)) for d in ds])
        rows.append({"포도당": f"{g:g} g", "비커 수": len(ds), "최대 생장량 A": round(p["A"], 2),
                     "최대 속도 µ": round(p["mu"], 2), "지연기 λ": round(p["lam"], 2),
                     "가스 증가": round(rise), "평균 온도": round(tv.mean(), 1) if tv.notna().any() else None})

    st.subheader("AI가 추정한 성장곡선")
    st.plotly_chart(style_fig(fc, ytitle="OD 증가량 (처음 대비)"), width="stretch")
    st.subheader("발효 가스 지표")
    st.plotly_chart(style_fig(fg, ytitle=GAS_AXIS), width="stretch")
    st.subheader("숫자로 비교")
    tb = pd.DataFrame(rows)
    st.dataframe(tb, width="stretch", hide_index=True)
    st.download_button("엑셀 내려받기", to_excel({"조건 비교": tb}), file_name="조건비교.xlsx")
    st.caption("성장곡선은 가스값으로 추정한 값입니다. 실제로 잰 OD가 아니에요.")


# ══════════════════════════════════════════════════════════
# 화면 8 — 실험 기록
# ══════════════════════════════════════════════════════════
def page_records():
    style()
    P = st.session_state["pages"]
    st.title("실험 기록")
    st.caption("저장된 실험을 보고, AI 학습용 표를 내려받습니다.")
    ex = experiments()
    if ex.empty:
        st.info("저장된 실험이 없어요.")
        return

    summary, long_df = build_tables()
    a, b, c = st.columns(3)
    a.metric("저장된 비커", f"{len(ex)}개")
    b.metric("측정값", f"{len(long_df)}개")
    c.metric("만든 곡선", f"{int(summary['od_A'].notna().sum()) if 'od_A' in summary else 0}개")

    st.subheader("목록")
    q = st.text_input("검색", placeholder="실험 번호나 메모로 찾기")
    show = ex.copy()
    if q:
        show = show[show.astype(str).apply(lambda r: q.lower() in " ".join(r).lower(), axis=1)]
    show = show.rename(columns={"id": "비커", "date": "날짜", "glucose_g": "포도당 (g)",
                                "yeast_g": "효모 (g)", "memo": "메모"})
    sel = st.dataframe(show, width="stretch", hide_index=True,
                       on_select="rerun", selection_mode="single-row")
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        eid = show.iloc[rows[0]]["비커"]
        st.write(f"고른 실험: **{eid}**")
        c1, c2, c3 = st.columns(3)
        if c1.button("데이터 보기", width="stretch"):
            st.switch_page(P["data"])
        if c2.button("성장곡선 보기", width="stretch"):
            st.switch_page(P["growth"])
        if c3.button("삭제", width="stretch"):
            st.session_state["del"] = eid

    if st.session_state.get("del"):
        eid = st.session_state["del"]

        @st.dialog("정말 지울까요?")
        def ask():
            st.write(f"**{eid}** 을(를) 휴지통으로 보냅니다. 나중에 되살릴 수 있어요.")
            d1, d2 = st.columns(2)
            if d1.button("삭제", type="primary", width="stretch"):
                drop_run(eid)
                st.session_state.pop("del")
                st.rerun()
            if d2.button("취소", width="stretch"):
                st.session_state.pop("del")
                st.rerun()
        ask()

    trash = st.session_state.get("trash", {})
    if trash:
        with st.expander(f"휴지통 ({len(trash)}개)"):
            for eid in list(trash):
                c1, c2 = st.columns([3, 1])
                c1.write(f"{eid} · 포도당 {trash[eid][1].get('glucose_g', 0):g}g")
                if c2.button("되살리기", key=f"res_{eid}"):
                    undrop(eid)
                    st.rerun()

    st.divider()
    st.subheader("데이터 내려받기")
    d1, d2, d3 = st.columns(3)
    d1.download_button("AI 학습용 표 (CSV)", summary.to_csv(index=False).encode("utf-8-sig"),
                       file_name="ai_training.csv", type="primary", width="stretch",
                       help="실험 하나당 한 줄. 코랩에 바로 올려서 학습시킬 수 있어요.")
    d2.download_button("전체 측정값 (CSV)", long_df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="all_measurements.csv", width="stretch")
    d3.download_button("실험 목록 (엑셀)", to_excel({"실험 기록": show, "AI 학습용": summary}),
                       file_name="실험기록.xlsx", width="stretch")

    with st.expander("AI 학습용 표 미리 보기 · 열 설명"):
        st.dataframe(summary, width="stretch", hide_index=True)
        st.markdown("""
| 열 이름 | 뜻 |
|---|---|
| `glucose_g` | 포도당 양 — **AI 입력** |
| `gas_rise` | 1.5시간째까지 발효 가스 지표가 오른 양 — **AI 입력** |
| `gas_final`, `gas_max_rate` | 끝까지 오른 양, 가장 빠르게 오른 속도 |
| `temp_mean` | 실험 중 평균 온도 |
| `od_A`, `od_mu`, `od_lam` | 성장곡선의 최대 생장량·최대 속도·지연기 — **AI 정답** |
| `od_r2` | 곡선이 얼마나 잘 맞았는지 (1에 가까울수록 좋음) |
| `hit_max` | 센서가 최대치에 닿았으면 1 — 그 실험은 빼는 게 좋아요 |
| `n_problem` | 이상한 값의 개수 |
""")


# ══════════════════════════════════════════════════════════
# 메뉴
# ══════════════════════════════════════════════════════════
pages = {
    "home":    st.Page(page_home,    title="홈",          icon=":material/home:",              url_path="home", default=True),
    "design":  st.Page(page_design,  title="실험 설계",   icon=":material/event_note:",        url_path="design"),
    "device":  st.Page(page_device,  title="장치 만들기", icon=":material/build:",             url_path="device"),
    "entry":   st.Page(page_entry,   title="측정 입력",   icon=":material/edit_note:",         url_path="entry"),
    "data":    st.Page(page_data,    title="실험 데이터", icon=":material/insights:",          url_path="data"),
    "growth":  st.Page(page_growth,  title="성장곡선",    icon=":material/show_chart:",        url_path="growth"),
    "compare": st.Page(page_compare, title="조건 비교",   icon=":material/stacked_line_chart:", url_path="compare"),
    "records": st.Page(page_records, title="실험 기록",   icon=":material/folder_open:",       url_path="records"),
}
st.session_state["pages"] = pages
st.navigation(list(pages.values()), position="top").run()
