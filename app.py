"""
ML AutoPilot - single-page dashboard for CLASSIFICATION and REGRESSION
(same interface as app_onepage.py; the problem type is auto-detected from the
target column and can be overridden in the Preprocessing column)

Run:  streamlit run app_final.py
"""
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

st.set_page_config(page_title="ML AutoPilot", page_icon="🤖", layout="wide")
st.markdown("""
<style>
.stApp { background:#f5f6fc; }
section[data-testid="stSidebar"] { background:#1b2236; }
section[data-testid="stSidebar"] * { color:#e8ecf8; }
.block-container { padding-top: 1.5rem; }
.brand { text-align:center; padding:6px 0 12px; } .brand h2 { margin:4px 0 0; font-size:1.3rem; color:#fff; }
.brand p { margin:0; font-size:.75rem; color:#9aa6c7; }
.step { display:flex; gap:10px; align-items:center; padding:7px 0; border-left:2px solid #2d3756; padding-left:12px; margin-left:10px; }
.dot { width:22px; height:22px; border-radius:50%; display:flex; align-items:center; justify-content:center;
       font-size:.75rem; background:#2d3756; flex:none; margin-left:-24px; }
.dot.done { background:#2bb673; } .dot.now { background:#2f5bea; }
.step b { font-size:.85rem; display:block; } .step small { color:#9aa6c7; font-size:.7rem; }
.tip { background:linear-gradient(135deg,#4b5fd6,#6a4bd6); border-radius:12px; padding:12px; margin-top:18px; font-size:.85rem; }
.title h1 { margin:0; font-size:1.9rem; color:#1b2236; } .title h1 span { color:#2f5bea; }
.title p { margin:0; color:#6b7694; }
.banner { background:linear-gradient(90deg,#dfe6ff,#e9ddff); border-radius:14px; padding:16px 22px; margin:12px 0; color:#2b2f8a; }
.ok-box { background:#dff5e6; border:1px solid #bde5c9; color:#17653a; border-radius:10px; padding:10px 14px; margin-top:8px; }
.info-box { background:#e0efff; border:1px solid #bcd8f7; color:#1a4f8a; border-radius:10px; padding:10px 14px; margin-top:8px; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-radius:14px; }
.stButton > button, .stDownloadButton > button { background:#2f5bea; color:#fff; border:0; border-radius:8px; font-weight:600; }
.stButton > button:hover, .stDownloadButton > button:hover { background:#244bd0; color:#fff; }
h3 { font-size:1.05rem !important; }
</style>
""", unsafe_allow_html=True)

STEPS = [("Upload Dataset", "Choose a CSV file"), ("EDA", "View insights"), ("Data Cleaning", "Handle missing values"),
         ("Preprocessing", "Encode & scale"), ("Train-Test Split", "Set the test size"),
         ("Model Selection", "Choose algorithm"), ("Model Optimization", "Tune hyperparameters"),
         ("Results & Download", "Get insights")]

MODELS = {
    "Classification": {
        "Random Forest Classifier": (RandomForestClassifier, {"n_estimators": [50, 100], "max_depth": [None, 5, 10]}),
        "Gradient Boosting": (GradientBoostingClassifier, {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]}),
        "Logistic Regression": (lambda **k: LogisticRegression(max_iter=2000, **k), {"C": [0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeClassifier, {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5]}),
        "KNN": (KNeighborsClassifier, {"n_neighbors": [3, 5, 9], "weights": ["uniform", "distance"]}),
    },
    "Regression": {
        "Random Forest Regressor": (RandomForestRegressor, {"n_estimators": [50, 100], "max_depth": [None, 5, 10]}),
        "Gradient Boosting Regressor": (GradientBoostingRegressor, {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]}),
        "Linear Regression": (LinearRegression, {"fit_intercept": [True, False]}),
        "Decision Tree Regressor": (DecisionTreeRegressor, {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5]}),
        "KNN Regressor": (KNeighborsRegressor, {"n_neighbors": [3, 5, 9], "weights": ["uniform", "distance"]}),
    },
}
SCORING = {"Classification": "accuracy", "Regression": "r2"}
PLOT = dict(template="plotly_white", color_discrete_sequence=["#2f5bea", "#f5a623", "#2bb673", "#e5484d"])

S = st.session_state
for k in ["df", "fname", "prep", "base", "tuned"]:
    S.setdefault(k, None)
S.setdefault("cleaned", False)
S.setdefault("sampled", False)
MAX_ROWS = 50_000


def reset_models():
    S.prep = S.base = S.tuned = None


def shrink(d):
    """Keep memory low: cap rows and downcast numeric columns."""
    S.sampled = len(d) > MAX_ROWS
    if S.sampled:
        d = d.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
    for c in d.select_dtypes("float64").columns:
        d[c] = d[c].astype("float32")
    for c in d.select_dtypes("int64").columns:
        d[c] = pd.to_numeric(d[c], downcast="integer")
    return d


def detect_problem(y):
    if y.dtype == object or y.dtype == bool or str(y.dtype) == "category":
        return "Classification"
    return "Classification" if y.nunique() <= 10 else "Regression"


def metrics(y, p, problem):
    if problem == "Regression":
        mse = mean_squared_error(y, p)
        return {"R²": r2_score(y, p), "MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": float(np.sqrt(mse))}
    avg = "binary" if len(np.unique(y)) == 2 else "weighted"
    return {"Accuracy": accuracy_score(y, p),
            "Precision": precision_score(y, p, average=avg, zero_division=0),
            "Recall": recall_score(y, p, average=avg, zero_division=0),
            "F1 Score": f1_score(y, p, average=avg, zero_division=0)}


def fmt(problem, v):
    return f"{v:.2%}" if problem == "Classification" else f"{v:.4f}"


def headline(problem, m):
    if problem == "Classification":
        return f'Accuracy: {m["Accuracy"]:.2%}<br>F1 Score: {m["F1 Score"]:.2%}'
    return f'R²: {m["R²"]:.4f}<br>RMSE: {m["RMSE"]:.4f}'


def sidebar():
    flags = [S.df is not None, S.df is not None, S.cleaned, S.prep is not None, S.prep is not None,
             S.base is not None, S.tuned is not None, S.base is not None]
    cur = flags.index(False) if False in flags else len(flags) - 1
    html = '<div class="brand"><div style="font-size:2.4rem">🤖</div><h2>ML AutoPilot</h2><p>Automate • Explore • Predict</p></div>'
    for i, ((n, sub), f) in enumerate(zip(STEPS, flags)):
        cls = "done" if f else ("now" if i == cur else "")
        html += (f'<div class="step"><div class="dot {cls}">{"✓" if f else i + 1}</div>'
                 f'<div><b>{n}</b><small>{sub}</small></div></div>')
    html += '<div class="tip">💡 <b>Smart Tip</b><br>Use cross-validation for more reliable results!</div>'
    st.sidebar.markdown(html, unsafe_allow_html=True)


# ------------------------------------------------------------------ header
st.markdown('<div class="title"><h1>Machine Learning <span>Automation</span></h1>'
            '<p>Build, Train and Optimize your ML Model with Ease!</p></div>', unsafe_allow_html=True)
st.markdown('<div class="banner"><b style="font-size:1.1rem">From Data to Prediction in Just a Few Clicks!</b><br>'
            'Upload your dataset and let\'s build the best model together.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ row 1: upload
with st.container(border=True):
    st.markdown("### 🗄️ Upload Your Dataset")
    c1, c2 = st.columns(2)
    up = c1.file_uploader("Choose a CSV file to get started", type=["csv"])
    if up is not None and S.fname != up.name:
        S.df, S.fname, S.cleaned = shrink(pd.read_csv(up)), up.name, False
        reset_models()
        st.rerun()
    if c1.button("Or load demo dataset"):
        S.df, S.fname, S.cleaned = load_breast_cancer(as_frame=True).frame, "breast_cancer_demo.csv", False
        reset_models()
        st.rerun()
    if S.df is not None:
        c2.markdown(f'<div class="ok-box">✅ <b>Dataset Loaded Successfully!</b><br>File: {S.fname}<br>'
                    f'Rows: {S.df.shape[0]:,} | Columns: {S.df.shape[1]}</div>', unsafe_allow_html=True)
        if S.sampled:
            c2.caption(f"Large file: a random sample of {MAX_ROWS:,} rows is used to keep the app fast.")

if S.df is None:
    sidebar()
    st.stop()
df = S.df
num = df.select_dtypes("number").columns.tolist()

# ------------------------------------------------------------------ row 2: overview + EDA
left, right = st.columns([1, 1.5])
with left, st.container(border=True):
    st.markdown("### 📊 Data Overview")
    t1, t2, t3 = st.tabs(["Preview", "Statistics", "Missing Values"])
    t1.dataframe(df.head(8), use_container_width=True, height=250)
    t2.dataframe(df.describe(include="all").T, use_container_width=True, height=250)
    t3.dataframe(df.isna().sum().rename("missing").to_frame(), use_container_width=True, height=250)

with right, st.container(border=True):
    st.markdown("### 📈 Exploratory Data Analysis")
    e1, e2, e3 = st.columns(3)
    dfp = df.sample(min(len(df), 5000), random_state=0)  # plot a sample only
    low = df.columns[df.nunique() <= 10].tolist()
    if low:
        pc = e1.selectbox("Pie / donut column", low, label_visibility="collapsed")
        e1.plotly_chart(px.pie(dfp, names=pc, hole=.6, **PLOT).update_layout(
            height=230, margin=dict(t=10, b=10, l=0, r=0), legend=dict(orientation="h")), use_container_width=True)
    if num:
        hc = e2.selectbox("Histogram column", num, label_visibility="collapsed")
        e2.plotly_chart(px.histogram(dfp, x=hc, **PLOT).update_layout(
            height=230, margin=dict(t=10, b=10, l=0, r=0)), use_container_width=True)
    if len(num) > 1:
        sx = e3.selectbox("Scatter X", num, 0, label_visibility="collapsed")
        sy = e3.selectbox("Scatter Y", num, 1, label_visibility="collapsed")
        e3.plotly_chart(px.scatter(dfp, x=sx, y=sy, opacity=.7, **PLOT).update_layout(
            height=190, margin=dict(t=10, b=10, l=0, r=0)), use_container_width=True)

# ------------------------------------------------------------------ row 3: preparation
with st.container(border=True):
    st.markdown("### 🧹 Data Preparation")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.caption("Data Cleaning")
        drop = st.multiselect("Drop columns", df.columns.tolist())
        num_strat = st.selectbox("Numeric missing values", ["Leave as is", "Drop rows", "Fill with mean",
                                                            "Fill with median", "Fill with 0"])
        cat_strat = st.selectbox("Categorical missing values", ["Leave as is", "Drop rows", "Fill with mode",
                                                                "Fill with 'Unknown'"])
        dedupe = st.checkbox("Remove duplicates")
        if st.button("Apply cleaning"):
            d = df.drop(columns=drop)
            if dedupe:
                d = d.drop_duplicates()
            nc = d.select_dtypes("number").columns.tolist()
            cc = [c for c in d.columns if c not in nc]
            if num_strat == "Drop rows":
                d = d.dropna(subset=nc)
            elif num_strat == "Fill with mean":
                d[nc] = d[nc].fillna(d[nc].mean())
            elif num_strat == "Fill with median":
                d[nc] = d[nc].fillna(d[nc].median())
            elif num_strat == "Fill with 0":
                d[nc] = d[nc].fillna(0)
            if cat_strat == "Drop rows":
                d = d.dropna(subset=cc)
            elif cat_strat == "Fill with mode":
                for c in cc:
                    if d[c].isna().any() and d[c].notna().any():
                        d[c] = d[c].fillna(d[c].mode().iloc[0])
            elif cat_strat == "Fill with 'Unknown'":
                d[cc] = d[cc].fillna("Unknown")
            S.df, S.cleaned = d.reset_index(drop=True), True
            reset_models()
            st.rerun()
    with p2:
        st.caption("Preprocessing")
        target = st.selectbox("Target column", df.columns.tolist(), index=len(df.columns) - 1)
        ptype = st.selectbox("Problem type", ["Auto-detect", "Classification", "Regression"])
        detected = detect_problem(df[target])
        problem = detected if ptype == "Auto-detect" else ptype
        st.caption(f"Using: **{problem}**" + (f" (detected from '{target}')" if ptype == "Auto-detect" else ""))
        enc = st.selectbox("Categorical encoding", ["One-hot", "Label codes"])
        scaling = st.selectbox("Scaling", ["None", "StandardScaler", "MinMaxScaler"])
    with p3:
        st.caption("Train-Test Split")
        size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05)
        seed = st.number_input("Random seed", 0, 9999, 42)
        strat_split = st.checkbox("Stratified (classification only)", value=True)
        if st.button("Prepare data"):
            if df.isna().any().any():
                st.error("Missing values remain. Apply cleaning first.")
            elif problem == "Classification" and df[target].nunique() > 20:
                st.error("Target has >20 unique values. Choose 'Regression' if it is a continuous number.")
            elif problem == "Regression" and not pd.api.types.is_numeric_dtype(df[target]):
                st.error("Regression needs a numeric target column.")
            else:
                X, y = df.drop(columns=[target]), df[target]
                classes = []
                if problem == "Classification":
                    classes = sorted(y.unique().tolist(), key=str)
                    if y.dtype == object or y.dtype == bool or str(y.dtype) == "category":
                        le = LabelEncoder()
                        y = pd.Series(le.fit_transform(y), index=y.index)
                        classes = list(le.classes_)
                big = [c for c in X.select_dtypes(exclude="number").columns if X[c].nunique() > 50]
                X = X.drop(columns=big)
                cat = X.select_dtypes(exclude="number").columns
                if len(cat):
                    if enc == "One-hot":
                        X = pd.get_dummies(X, columns=cat, drop_first=True)
                    else:
                        for c in cat:
                            X[c] = X[c].astype("category").cat.codes
                can_strat = problem == "Classification" and strat_split and y.value_counts().min() >= 2
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=size, random_state=int(seed),
                                                      stratify=y if can_strat else None)
                if scaling != "None":
                    sc = StandardScaler() if scaling == "StandardScaler" else MinMaxScaler()
                    Xtr = pd.DataFrame(sc.fit_transform(Xtr), columns=X.columns, index=Xtr.index)
                    Xte = pd.DataFrame(sc.transform(Xte), columns=X.columns, index=Xte.index)
                S.prep = dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, classes=[str(c) for c in classes],
                              target=target, problem=problem, dropped=big, split=f"{int((1 - size) * 100)}/{int(size * 100)}")
                S.base = S.tuned = None
                st.rerun()
    if S.prep:
        st.markdown(f'<div class="ok-box">✅ {S.prep["problem"]} data ready: {len(S.prep["Xtr"])} train / '
                    f'{len(S.prep["Xte"])} test rows, {S.prep["Xtr"].shape[1]} features'
                    + (f'<br>Dropped high-cardinality columns: {", ".join(S.prep["dropped"])}' if S.prep["dropped"] else '')
                    + '</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ row 4: model, optimization, results
m_col, o_col, r_col = st.columns(3)
prob_now = S.prep["problem"] if S.prep else problem
models = MODELS[prob_now]

with m_col, st.container(border=True):
    st.markdown("### ⚙️ Model Selection")
    name = st.selectbox("Choose Algorithm", list(models), key=f"algo_{prob_now}")
    folds = st.number_input("Cross-validation folds", 2, 10, 5)
    if st.button("▶ Train Model"):
        if not S.prep:
            st.warning("Click 'Prepare data' first.")
        else:
            p = S.prep
            bar = st.progress(0, text="Starting...")
            with st.spinner("Training..."):
                model = models[name][0]()
                bar.progress(30, text="Cross-validating...")
                cv = cross_val_score(model, p["Xtr"], p["ytr"], cv=int(folds), scoring=SCORING[prob_now]).mean()
                bar.progress(70, text="Fitting model...")
                model.fit(p["Xtr"], p["ytr"])
                pred = model.predict(p["Xte"])
                S.base = dict(name=name, pred=pred, cv=cv, m=metrics(p["yte"], pred, prob_now))
                S.tuned = None
            bar.progress(100, text="Done")
            st.rerun()
    if S.base:
        cvlabel = "CV accuracy" if prob_now == "Classification" else "CV R²"
        st.markdown(f'<div class="info-box">✔ <b>Training completed!</b> ({S.base["name"]})<br>'
                    f'{headline(prob_now, S.base["m"])}<br>{cvlabel}: {fmt(prob_now, S.base["cv"])}</div>',
                    unsafe_allow_html=True)

with o_col, st.container(border=True):
    st.markdown("### 🚀 Model Optimization")
    st.selectbox("Select Optimization Technique", ["Grid Search CV"])
    base_name = S.base["name"] if S.base else name
    grid = models[base_name][1]
    with st.expander("Parameter grid (JSON)"):
        raw = st.text_area("Grid", json.dumps(grid), height=90, key=f"grid_{base_name}")
    tcv = st.number_input("CV folds", 2, 10, 3, key="tune_cv")
    if st.button("Run Optimization"):
        if not S.base:
            st.warning("Train a model first.")
        else:
            try:
                p = S.prep
                with st.spinner("Searching..."):
                    gs = GridSearchCV(models[base_name][0](), json.loads(raw), cv=int(tcv),
                                      scoring=SCORING[prob_now], n_jobs=1)
                    gs.fit(p["Xtr"], p["ytr"])
                pred = gs.best_estimator_.predict(p["Xte"])
                S.tuned = dict(params=gs.best_params_, cv=gs.best_score_, pred=pred,
                               m=metrics(p["yte"], pred, prob_now))
                st.rerun()
            except Exception as e:
                st.error(f"Could not run the search: {e}")
    if S.tuned:
        lab = "Accuracy" if prob_now == "Classification" else "R²"
        st.markdown(f'<div class="ok-box">✅ <b>Best Parameters:</b><br>{S.tuned["params"]}<br>'
                    f'<b>Best CV {lab}: {fmt(prob_now, S.tuned["cv"])}</b></div>', unsafe_allow_html=True)

with r_col, st.container(border=True):
    st.markdown("### 🏆 Results Summary")
    if not S.base:
        st.info("Train a model to see results here.")
    else:
        final, p = S.tuned or S.base, S.prep
        main = final["m"]["Accuracy" if prob_now == "Classification" else "R²"]
        good = main >= .9
        st.markdown(f'<div class="ok-box">✅ <b>{"Excellent Performance!" if good else "Model ready."}</b><br>'
                    f'Your model scored {fmt(prob_now, main)} ({"accuracy" if prob_now == "Classification" else "R²"})'
                    f'{" after optimization" if S.tuned else ""}.</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({"Metric": list(final["m"]),
                                   "Score": [fmt(prob_now, v) for v in final["m"].values()]}),
                     hide_index=True, use_container_width=True)
        with st.expander("Confusion matrix" if prob_now == "Classification" else "Predicted vs actual"):
            if prob_now == "Classification":
                cm = confusion_matrix(p["yte"], final["pred"])
                st.plotly_chart(px.imshow(cm, text_auto=True, x=p["classes"], y=p["classes"],
                                          labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Blues"),
                                use_container_width=True)
            else:
                fig = px.scatter(x=p["yte"], y=final["pred"], labels=dict(x="Actual", y="Predicted"), **PLOT)
                lo, hi = float(min(p["yte"].min(), final["pred"].min())), float(max(p["yte"].max(), final["pred"].max()))
                fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect fit",
                                         line=dict(dash="dash", color="#e5484d")))
                st.plotly_chart(fig, use_container_width=True)
        report = {"problem": prob_now, "model": S.base["name"], "target": p["target"], "split": p["split"],
                  "baseline_metrics": S.base["m"], "tuned_metrics": S.tuned["m"] if S.tuned else None,
                  "best_params": S.tuned["params"] if S.tuned else None, "features": list(p["Xtr"].columns)}
        st.download_button("⬇ Download Report", json.dumps(report, indent=2, default=float),
                           "ml_report.json", "application/json")

sidebar()