"""
╔══════════════════════════════════════════════════════════════════╗
║         LOAN APPROVAL PREDICTION - ML PIPELINE                  ║
║         End-to-End: EDA → Feature Engineering → Modelling       ║
╚══════════════════════════════════════════════════════════════════╝

Dataset: 614 rows × 13 columns
Target : Loan_Status (Approved) — binary: Y / N
"""

# ─────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – no display needed for file output
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings, pickle, os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, f1_score,
                                     confusion_matrix, classification_report)

warnings.filterwarnings("ignore")

# ─── palette ──────────────────────────────────────────────────────
PINK   = "#FF6B9D"
LPINK  = "#FFB3C6"
DPINK  = "#C9184A"
CREAM  = "#FFF0F5"
GREY   = "#555555"

plt.rcParams.update({
    "figure.facecolor": CREAM,
    "axes.facecolor"  : "white",
    "axes.edgecolor"  : LPINK,
    "axes.labelcolor" : GREY,
    "xtick.color"     : GREY,
    "ytick.color"     : GREY,
    "font.family"     : "DejaVu Sans",
})


# ══════════════════════════════════════════════════════════════════
# SECTION 1 — DATA LOADING & BASIC INFO
# ══════════════════════════════════════════════════════════════════

def load_data(path: str) -> pd.DataFrame:
    """Load CSV and print a quick audit."""
    df = pd.read_csv(path)

    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"  Rows × Columns : {df.shape}")
    print(f"  Columns        : {df.columns.tolist()}")
    print()
    print(df.head())
    print()
    print("── Data Types ──────────────────────────────────────────")
    print(df.dtypes)
    print()
    print("── Missing Values ──────────────────────────────────────")
    print(df.isnull().sum())
    print()
    return df


# ══════════════════════════════════════════════════════════════════
# SECTION 2 — MISSING VALUE HANDLING
# ══════════════════════════════════════════════════════════════════

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy:
      • Categorical → fill with MODE  (most common value)
      • Numerical   → fill with MEDIAN (robust to outliers)
    """
    df = df.copy()

    categorical_cols = ["Gender", "Married", "Self_Employed", "Credit_History"]
    for col in categorical_cols:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f"  ✔ {col:<20} filled with mode  → '{mode_val}'")

    # Dependents is string ("3+") so treat as categorical too
    df["Dependents"].fillna(df["Dependents"].mode()[0], inplace=True)
    print(f"  ✔ {'Dependents':<20} filled with mode  → '{df['Dependents'].mode()[0]}'")

    for col in ["LoanAmount", "Loan_Amount_Term"]:
        med = df[col].median()
        df[col].fillna(med, inplace=True)
        print(f"  ✔ {col:<20} filled with median → {med}")

    print()
    return df


# ══════════════════════════════════════════════════════════════════
# SECTION 3 — FEATURE ENGINEERING (MAIN FOCUS)
# ══════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create 7 new meaningful features that help the model understand
    the financial profile of each loan applicant.
    """
    df = df.copy()

    # ── 3.1  Dependents: convert "3+" → 3, rest → int ─────────────
    # ArrowStringArray can hold pd.NA; convert via Python-native strings first
    dep_series = df["Dependents"].astype(object)          # pd.NA → None (Python)
    dep_series = dep_series.fillna("0")                   # fill None with "0"
    dep_series = dep_series.replace("3+", "3")
    df["Dependents"] = dep_series.astype(str).astype(float).astype(int)
    print("  ✔ Dependents converted to numeric (3+ → 3)")

    # ── 3.2  Total Income ─────────────────────────────────────────
    # Combined household income gives a truer picture of repayment capacity.
    df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    print("  ✔ Total_Income = ApplicantIncome + CoapplicantIncome")

    # ── 3.3  Income-to-Loan Ratio ─────────────────────────────────
    # Higher ratio → easier to repay → more likely approved.
    df["Income_Loan_Ratio"] = df["Total_Income"] / (df["LoanAmount"] + 1)
    print("  ✔ Income_Loan_Ratio = Total_Income / LoanAmount")

    # ── 3.4  EMI Approximation ───────────────────────────────────
    # Rough monthly instalment; high EMI relative to income = risky.
    df["EMI"] = df["LoanAmount"] / (df["Loan_Amount_Term"] + 1)
    print("  ✔ EMI = LoanAmount / Loan_Amount_Term")

    # ── 3.5  Credit Score Category ───────────────────────────────
    # Credit_History is 1 (Good) or 0 (Bad) — make it explicit.
    df["Credit_Category"] = df["Credit_History"].apply(
        lambda x: "Good" if x >= 1 else "Bad"
    )
    print("  ✔ Credit_Category → Good / Bad")

    # ── 3.6  Income Category (binning) ───────────────────────────
    bins   = [0, 2500, 6000, float("inf")]
    labels = ["Low", "Medium", "High"]
    df["Income_Category"] = pd.cut(df["Total_Income"], bins=bins, labels=labels)
    print("  ✔ Income_Category → Low / Medium / High")

    # ── 3.7  Loan Amount Category ─────────────────────────────────
    loan_bins   = [0, 100, 200, float("inf")]
    loan_labels = ["Small", "Medium", "Large"]
    df["Loan_Category"] = pd.cut(df["LoanAmount"], bins=loan_bins, labels=loan_labels)
    print("  ✔ Loan_Category → Small / Medium / Large")

    print()
    return df


# ══════════════════════════════════════════════════════════════════
# SECTION 4 — EDA  (Exploratory Data Analysis)
# ══════════════════════════════════════════════════════════════════

def run_eda(df: pd.DataFrame, out_dir: str = ".") -> None:
    """Save four EDA plots as PNG files."""
    os.makedirs(out_dir, exist_ok=True)

    # ── Plot 1: Approval distribution ────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Loan_Status (Approved)"].value_counts()
    bars = ax.bar(["Approved (Y)", "Not Approved (N)"],
                  counts.values, color=[PINK, LPINK], width=0.5, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 3, str(val),
                ha="center", va="bottom", fontweight="bold", color=GREY)
    ax.set_title("Loan Approval Distribution", fontsize=14, color=DPINK, pad=12)
    ax.set_ylabel("Count", color=GREY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/eda_approval.png", dpi=130)
    plt.close()

    # ── Plot 2: Income & Loan Amount histograms ───────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title in zip(axes,
                               ["Total_Income", "LoanAmount", "EMI"],
                               ["Total Income", "Loan Amount (₹000)", "EMI (₹000)"]):
        ax.hist(df[col].dropna(), bins=30, color=PINK, edgecolor="white")
        ax.set_title(title, fontsize=12, color=DPINK)
        ax.set_xlabel(col, color=GREY)
        ax.set_ylabel("Frequency", color=GREY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Income & Loan Distributions", fontsize=14, color=DPINK, y=1.02)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/eda_histograms.png", dpi=130, bbox_inches="tight")
    plt.close()

    # ── Plot 3: Categorical count plots ──────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    cat_cols = ["Credit_Category", "Income_Category", "Loan_Category"]
    for ax, col in zip(axes, cat_cols):
        order = df[col].value_counts().index
        counts_c = df[col].value_counts()[order]
        palette   = [PINK, LPINK, DPINK][: len(order)]
        ax.bar(order, counts_c.values, color=palette, edgecolor="white")
        ax.set_title(col.replace("_", " "), fontsize=12, color=DPINK)
        ax.set_xlabel("")
        ax.set_ylabel("Count", color=GREY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Engineered Categorical Features", fontsize=14, color=DPINK, y=1.02)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/eda_categories.png", dpi=130, bbox_inches="tight")
    plt.close()

    # ── Plot 4: Correlation heatmap ───────────────────────────────
    num_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                "Loan_Amount_Term", "Credit_History",
                "Total_Income", "Income_Loan_Ratio", "EMI"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    pink_cmap = sns.diverging_palette(330, 10, as_cmap=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=pink_cmap,
                linewidths=0.5, linecolor=LPINK, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, color=DPINK, pad=12)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/eda_correlation.png", dpi=130)
    plt.close()

    print("  ✔ EDA plots saved to:", out_dir)
    print()


# ══════════════════════════════════════════════════════════════════
# SECTION 5 — ENCODING & PREPROCESSING
# ══════════════════════════════════════════════════════════════════

def preprocess(df: pd.DataFrame):
    """
    1. Label-encode binary columns (Yes/No, Male/Female …)
    2. One-hot-encode multi-class categoricals
    3. Target encode (Y → 1, N → 0)
    4. Scale numeric features
    Returns X_train, X_test, y_train, y_test, scaler, feature_names
    """
    df = df.copy()

    # Drop ID — carries no signal
    df.drop(columns=["Loan_ID"], inplace=True)

    # ── Label Encode binary columns ───────────────────────────────
    le = LabelEncoder()
    binary_cols = ["Gender", "Married", "Education", "Self_Employed", "Credit_Category"]
    for col in binary_cols:
        df[col] = le.fit_transform(df[col].astype(str))
        print(f"  ✔ LabelEncoded  : {col}")

    # ── One-Hot Encode multi-class categoricals ───────────────────
    ohe_cols = ["Property_Area", "Income_Category", "Loan_Category"]
    df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)
    print(f"  ✔ OneHotEncoded : {ohe_cols}")

    # ── Target encoding ───────────────────────────────────────────
    df["Loan_Status (Approved)"] = df["Loan_Status (Approved)"].map({"Y": 1, "N": 0})
    print(f"  ✔ Target encoded: Y→1, N→0")

    # ── Drop any remaining rows with NaN (edge-case safety net) ───
    df.dropna(inplace=True)
    print(f"  ✔ Rows after dropna: {len(df)}")

    # ── Split X / y ───────────────────────────────────────────────
    X = df.drop(columns=["Loan_Status (Approved)"])
    y = df["Loan_Status (Approved)"]
    feature_names = X.columns.tolist()

    # ── Train / Test split (80/20, stratified) ────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Standard scaling (helps LR and SVM) ──────────────────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print(f"\n  Train: {X_train.shape}  |  Test: {X_test.shape}")
    print()
    return X_train_s, X_test_s, y_train, y_test, scaler, feature_names, X_train


# ══════════════════════════════════════════════════════════════════
# SECTION 6 — MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════

def evaluate(name, model, X_test, y_test, results: list) -> None:
    """Compute and print all evaluation metrics for one model."""
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred)

    results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                    "Recall": rec, "F1": f1, "object": model})

    print(f"  [{name}]")
    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1-Score  : {f1:.4f}")
    print(f"    Confusion Matrix:\n{cm}")
    print()


def train_all(X_train, X_test, y_train, y_test) -> list:
    """Train four classifiers and return results list."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "Decision Tree"      : DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest"      : RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM"                : SVC(kernel="rbf", probability=True, random_state=42),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        evaluate(name, model, X_test, y_test, results)
    return results


# ══════════════════════════════════════════════════════════════════
# SECTION 7 — MODEL COMPARISON & SAVING
# ══════════════════════════════════════════════════════════════════

def compare_and_save(results: list, feature_names: list, out_dir: str = ".") -> dict:
    """Plot model comparison, feature importance, save best model."""

    # ── Comparison bar chart ──────────────────────────────────────
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    model_names = [r["Model"] for r in results]
    x = np.arange(len(model_names))
    width = 0.2
    colors = [PINK, LPINK, DPINK, "#FFD6E0"]

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [r[metric] for r in results]
        bars = ax.bar(x + i * width, vals, width, label=metric, color=color,
                      edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8, color=GREY)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, rotation=10)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Comparison — All Metrics", fontsize=14, color=DPINK, pad=12)
    ax.legend(loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/model_comparison.png", dpi=130)
    plt.close()

    # ── Pick best model by F1-score ───────────────────────────────
    best = max(results, key=lambda r: r["F1"])
    print(f"  🏆 Best model : {best['Model']}  (F1 = {best['F1']:.4f})")

    # ── Feature importance (tree-based models only) ────────────────
    rf_result = next((r for r in results if r["Model"] == "Random Forest"), None)
    if rf_result:
        importances = rf_result["object"].feature_importances_
        fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
        fi_df = fi_df.sort_values("importance", ascending=False).head(12)

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.barh(fi_df["feature"][::-1], fi_df["importance"][::-1],
                       color=PINK, edgecolor="white")
        ax.set_title("Random Forest — Feature Importance (Top 12)",
                     fontsize=13, color=DPINK, pad=12)
        ax.set_xlabel("Importance", color=GREY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/feature_importance.png", dpi=130)
        plt.close()
        print("  ✔ Feature importance plot saved")

    # ── Save best model + scaler (added later) ────────────────────
    # (scaler is saved separately in main)
    with open(f"{out_dir}/best_model.pkl", "wb") as f:
        pickle.dump(best["object"], f)
    print(f"  ✔ Best model saved → {out_dir}/best_model.pkl")
    print()
    return best


# ══════════════════════════════════════════════════════════════════
# MAIN — orchestrates every section
# ══════════════════════════════════════════════════════════════════
def main():
    BASE_DIR = os.path.dirname(__file__)

    DATA_PATH = os.path.join(BASE_DIR, "loan_approved.csv")
    OUT_DIR   = os.path.join(BASE_DIR, "loan_outputs")

    os.makedirs(OUT_DIR, exist_ok=True)

    print("\n" + "═" * 60)
    print("  SECTION 1 — LOADING DATA")
    print("═" * 60)
    df = load_data(DATA_PATH)

    print("\n" + "═" * 60)
    print("  SECTION 2 — HANDLING MISSING VALUES")
    print("═" * 60)
    df = handle_missing(df)

    print("\n" + "═" * 60)
    print("  SECTION 3 — FEATURE ENGINEERING")
    print("═" * 60)
    df = engineer_features(df)

    print("\n" + "═" * 60)
    print("  SECTION 4 — EDA PLOTS")
    print("═" * 60)
    run_eda(df, OUT_DIR)

    print("\n" + "═" * 60)
    print("  SECTION 5 — ENCODING & PREPROCESSING")
    print("═" * 60)
    X_train, X_test, y_train, y_test, scaler, feature_names, X_train_raw = \
        preprocess(df)

    # Save scaler for Streamlit
    with open(f"{OUT_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    # Save feature names for Streamlit
    with open(f"{OUT_DIR}/feature_names.pkl", "wb") as f:
        pickle.dump(feature_names, f)

    print("\n" + "═" * 60)
    print("  SECTION 6 — MODEL TRAINING & EVALUATION")
    print("═" * 60)
    results = train_all(X_train, X_test, y_train, y_test)

    print("\n" + "═" * 60)
    print("  SECTION 7 — COMPARISON & SAVING")
    print("═" * 60)
    best = compare_and_save(results, feature_names, OUT_DIR)

    print("\n" + "═" * 60)
    print("  ✅  PIPELINE COMPLETE")
    print(f"  All outputs saved to: {OUT_DIR}")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
