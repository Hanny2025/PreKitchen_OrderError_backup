from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ==========================================
# 0. ตั้งค่าเส้นทางและพารามิเตอร์หลัก
# ==========================================
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

ALERT_CAP = 0.08
RANDOM_STATE = 42
TEST_SIZE = 0.2

FEATURE_COLS = [
    "n_items",
    "n_null_item",
    "n_distinct_items",
    "has_duplicate_item",
    "total_price",
    "mean_price",
    "max_price",
    "min_price",
    "n_categories",
    "avg_item_pop",
    "min_item_pop",
    "hour",
    "dayofweek",
    "is_weekend",
    "price_per_item",
]

CORR_COLS = [
    "n_items",
    "n_null_item",
    "total_price",
    "price_per_item",
    "n_categories",
    "avg_item_pop",
    "hour",
]


def ensure_output_dirs() -> None:
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  FIG_DIR.mkdir(parents=True, exist_ok=True)


def resolve_csv(filename: str) -> Path:
  candidates = [
      DATA_DIR / filename,
      Path.cwd() / filename,
      Path.cwd() / "data" / filename,
      BASE_DIR / filename,
      BASE_DIR.parent / filename,
  ]
  for path in candidates:
    if path.exists():
      return path
  found = list(BASE_DIR.rglob(filename))
  if found:
    return found[0]
  raise FileNotFoundError(f"ไม่พบไฟล์ {filename} ใกล้กับ {BASE_DIR}")


# ==========================================
# 1. โหลดข้อมูลและสร้างฟีเจอร์ระดับออเดอร์
# ==========================================
def load_and_prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  orders_raw = pd.read_csv(resolve_csv("order_details.csv"))
  menu_raw = pd.read_csv(resolve_csv("menu_items.csv"))

  dt = pd.to_datetime(
      orders_raw["order_date"].astype(str) + " " + orders_raw["order_time"].astype(str),
      format="%m/%d/%y %I:%M:%S %p",
      errors="coerce",
  )
  orders_raw["hour"] = dt.dt.hour
  orders_raw["dayofweek"] = dt.dt.dayofweek
  orders_raw["is_weekend"] = orders_raw["dayofweek"].isin([5, 6]).astype(int)

  merged_df = orders_raw.merge(
      menu_raw, left_on="item_id", right_on="menu_item_id", how="left"
  )
  item_pop = (
      merged_df[merged_df["item_id"].notna()]
      .groupby("item_id")["order_id"]
      .count()
      .rename("item_orders")
  )
  merged_df = merged_df.merge(item_pop, on="item_id", how="left")

  order_df = (
      merged_df.groupby("order_id")
      .agg(
          n_items=("order_details_id", "count"),
          n_null_item=("item_id", lambda s: s.isna().sum()),
          total_price=("price", "sum"),
          mean_price=("price", "mean"),
          max_price=("price", "max"),
          min_price=("price", "min"),
          n_categories=("category", "nunique"),
          avg_item_pop=("item_orders", "mean"),
          min_item_pop=("item_orders", "min"),
          hour=("hour", "first"),
          dayofweek=("dayofweek", "first"),
          is_weekend=("is_weekend", "first"),
      )
      .reset_index()
  )

  fill_zero_cols = [
      "total_price",
      "mean_price",
      "max_price",
      "min_price",
      "avg_item_pop",
      "min_item_pop",
  ]
  for col in fill_zero_cols:
    order_df[col] = order_df[col].fillna(0.0)

  order_df["price_per_item"] = order_df["total_price"] / order_df["n_items"]
  order_df["n_distinct_items"] = (
      merged_df.groupby("order_id")["item_id"].nunique(dropna=True).values
  )
  order_df["has_duplicate_item"] = (
      order_df["n_items"] > (order_df["n_distinct_items"] + order_df["n_null_item"])
  ).astype(int)

  return orders_raw, menu_raw, order_df


# ==========================================
# 2. คำนวณ Rule Score และสร้าง Benchmark Target
# ==========================================
def attach_rule_and_target(order_df: pd.DataFrame) -> pd.DataFrame:
  df_scored = order_df.copy()
  df_scored["rule_score"] = np.where(
      df_scored["n_null_item"] > 0,
      0.90,
      np.where(
          df_scored["n_items"] >= 10,
          0.80,
          np.where(
              (df_scored["hour"] < 11) | (df_scored["hour"] >= 22),
              0.72,
              np.where(df_scored["n_items"] >= 7, 0.35, 0.05),
          ),
      ),
  )

  anom_propensity = (
      0.55 * (df_scored["n_null_item"] > 0).astype(float)
      + 0.45 * (df_scored["n_items"] >= 10).astype(float)
      + 0.35 * ((df_scored["hour"] < 11) | (df_scored["hour"] >= 22)).astype(float)
      + 0.30 * (df_scored["price_per_item"] >= 18.0).astype(float)
      + 0.25 * ((df_scored["n_items"] >= 5) & (df_scored["n_categories"] == 1)).astype(
          float
      )
      + 0.22
      - (
          (df_scored["n_items"] == 1)
          & (df_scored["total_price"] < 6.0)
          & (df_scored["hour"].isin([12, 13, 18, 19]))
      ).astype(float)
  )

  rng = np.random.default_rng(RANDOM_STATE)
  y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-3.6 + 5.2 * anom_propensity))))
  y = np.where(df_scored["n_null_item"] > 0, 1, y)
  df_scored["error_label"] = y
  return df_scored


# ==========================================
# 3. เทรนโมเดล Hybrid และปรับ Threshold
# ==========================================
def tune_threshold(
    y_true: np.ndarray, scores: np.ndarray, cap: float = ALERT_CAP
) -> tuple[float, float]:
  best_th, best_f1 = 0.5, -1.0
  for th in np.linspace(0.30, 0.85, 111):
    pred = (scores >= th).astype(int)
    if pred.mean() <= cap:
      f1_val = f1_score(y_true, pred)
      if f1_val > best_f1:
        best_f1, best_th = f1_val, th
  return best_th, best_f1


def train_hybrid_model(order_df: pd.DataFrame) -> dict:
  y = order_df["error_label"].values
  X_train, X_test, y_train, y_test, rs_train, rs_test = train_test_split(
      order_df[FEATURE_COLS],
      y,
      order_df["rule_score"],
      test_size=TEST_SIZE,
      random_state=RANDOM_STATE,
      stratify=y,
  )

  hgb = HistGradientBoostingClassifier(
      max_iter=150, learning_rate=0.06, max_depth=6, random_state=RANDOM_STATE
  )
  hgb.fit(X_train, y_train)

  final_train = np.maximum(rs_train.values, hgb.predict_proba(X_train)[:, 1])
  final_test = np.maximum(rs_test.values, hgb.predict_proba(X_test)[:, 1])
  best_th, best_f1_tr = tune_threshold(y_train, final_train, cap=ALERT_CAP)

  rule_pred_test = (rs_test.values >= best_th).astype(int)
  hyb_pred_test = (final_test >= best_th).astype(int)
  rule_f1 = f1_score(y_test, rule_pred_test)
  hyb_f1 = f1_score(y_test, hyb_pred_test)

  print(f"Chosen Threshold (Alert Rate <= {ALERT_CAP:.0%}): {best_th:.3f}\n")
  print("--- Rule Baseline (Test) ---")
  print(
      f"F1: {rule_f1:.4f} | Recall: {recall_score(y_test, rule_pred_test):.4f} | "
      f"Precision: {precision_score(y_test, rule_pred_test):.4f} | "
      f"Alert Rate: {rule_pred_test.mean():.2%}\n"
  )
  print("--- Hybrid max(rule_score, p_HGB) (Test) ---")
  print(
      f"F1: {hyb_f1:.4f} ({hyb_f1 - rule_f1:+.4f}) | "
      f"ROC AUC: {roc_auc_score(y_test, final_test):.4f} | "
      f"Recall: {recall_score(y_test, hyb_pred_test):.4f} | "
      f"Precision: {precision_score(y_test, hyb_pred_test):.4f} | "
      f"Alert Rate: {hyb_pred_test.mean():.2%}\n"
  )
  print("Classification Report (Hybrid):")
  print(classification_report(y_test, hyb_pred_test, digits=4))

  return {
      "hgb": hgb,
      "X_train": X_train,
      "X_test": X_test,
      "y_train": y_train,
      "y_test": y_test,
      "final_test": final_test,
      "hyb_pred_test": hyb_pred_test,
      "best_th": best_th,
      "best_f1_tr": best_f1_tr,
  }


def compare_candidate_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[list[str], list[float], list[float]]:
  models = {
      "HistGradientBoosting": HistGradientBoostingClassifier(
          max_iter=150, learning_rate=0.06, max_depth=6, random_state=RANDOM_STATE
      ),
      "Random Forest": RandomForestClassifier(
          n_estimators=150, random_state=RANDOM_STATE
      ),
      "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
      "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
      "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
      "Naive Bayes": GaussianNB(),
      "Logistic Regression": make_pipeline(
          StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
      ),
  }

  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
  names, cv_f1s, test_f1s = [], [], []
  for name, clf in models.items():
    cv_score = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1").mean()
    clf.fit(X_train, y_train)
    t_score = f1_score(y_test, clf.predict(X_test))
    names.append(name)
    cv_f1s.append(cv_score)
    test_f1s.append(t_score)

  order = np.argsort(test_f1s)
  return (
      [names[i] for i in order],
      [cv_f1s[i] for i in order],
      [test_f1s[i] for i in order],
  )


# ==========================================
# 4. สร้างกราฟประกอบรายงาน
# ==========================================
def generate_figures(
    merged_df: pd.DataFrame,
    order_df: pd.DataFrame,
    y_test: np.ndarray,
    final_test: np.ndarray,
    hyb_pred_test: np.ndarray,
    best_th: float,
    model_names: list[str],
    cv_f1s: list[float],
    test_f1s: list[float],
) -> None:
  # Fig 1: Revenue by category
  cat_rev = (
      merged_df.dropna(subset=["category"])
      .groupby("category")["price"]
      .sum()
      .sort_values(ascending=True)
  )
  colors_cat = [
      "#E05A47" if idx == cat_rev.idxmax() else "#1E6B7B" for idx in cat_rev.index
  ]
  plt.figure(figsize=(6.5, 4))
  plt.barh(cat_rev.index, cat_rev.values, color=colors_cat)
  plt.title("Total Revenue by Menu Category ($ USD)")
  plt.xlabel("Revenue ($)")
  plt.ylabel("Category")
  for i, v in enumerate(cat_rev.values):
    plt.text(v + 600, i, f"${v:,.0f}", va="center", fontsize=9)
  plt.xlim(0, cat_rev.max() * 1.18)
  plt.tight_layout()
  plt.savefig(FIG_DIR / "fig1_revenue_by_category.png", dpi=150, bbox_inches="tight")
  plt.close()

  # Fig 2: Orders by hour
  hourly = order_df["hour"].value_counts().sort_index()
  colors_hr = ["#E05A47" if h in [12, 17] else "#1E6B7B" for h in hourly.index]
  plt.figure(figsize=(7, 4))
  plt.bar(hourly.index.astype(str), hourly.values, color=colors_hr)
  plt.title("Orders by Hour of Day")
  plt.xlabel("Hour (24h)")
  plt.ylabel("Number of Orders")
  plt.tight_layout()
  plt.savefig(FIG_DIR / "fig2_orders_by_hour.png", dpi=150, bbox_inches="tight")
  plt.close()

  # Fig 3: Correlation heatmap
  corr = order_df[CORR_COLS].corr()
  plt.figure(figsize=(6.5, 5.2))
  sns.heatmap(
      corr,
      annot=True,
      fmt=".2f",
      cmap="coolwarm",
      vmin=-1,
      vmax=1,
      annot_kws={"size": 8},
      cbar_kws={"shrink": 0.85},
  )
  plt.title("Correlation of Order Features (Pearson r)")
  plt.tight_layout()
  plt.savefig(FIG_DIR / "fig3_feature_correlation.png", dpi=150, bbox_inches="tight")
  plt.close()

  # Fig 4: Top 10 menu items
  top_items = (
      merged_df.dropna(subset=["item_name"])["item_name"]
      .value_counts()
      .head(10)
      .sort_values(ascending=True)
  )
  plt.figure(figsize=(6.8, 4.5))
  plt.barh(top_items.index, top_items.values, color="#F29E4C")
  plt.title("Top 10 Menu Items by Order Line Count")
  plt.xlabel("Line Items")
  plt.ylabel("Menu Item")
  for i, v in enumerate(top_items.values):
    plt.text(v + 12, i, str(v), va="center", fontsize=8.5)
  plt.xlim(0, top_items.max() * 1.15)
  plt.tight_layout()
  plt.savefig(FIG_DIR / "fig4_top10_menu_items.png", dpi=150, bbox_inches="tight")
  plt.close()

  # Fig 5: Hybrid risk score distribution
  plt.figure(figsize=(6.5, 4))
  plt.hist(
      final_test[y_test == 0],
      bins=25,
      alpha=0.65,
      label="Normal (y=0)",
      color="#64748B",
  )
  plt.hist(
      final_test[y_test == 1],
      bins=25,
      alpha=0.75,
      label="Error/Anomaly (y=1)",
      color="#E05A47",
  )
  plt.axvline(
      best_th,
      color="#111827",
      linestyle="--",
      linewidth=1.5,
      label=f"Threshold ({best_th:.3f})",
  )
  plt.title("Hybrid Risk Score Distribution (Test Set)")
  plt.xlabel("error_risk_score = max(rule_score, p_HGB)")
  plt.ylabel("Order Count")
  plt.legend()
  plt.tight_layout()
  plt.savefig(FIG_DIR / "fig5_risk_score_dist.png", dpi=150, bbox_inches="tight")
  plt.close()

  # Fig 6: Model comparison (Test F1 vs 5-fold CV F1)
  fig, ax = plt.subplots(figsize=(7.2, 4.2))
  y_pos = np.arange(len(model_names))
  bar_h = 0.35
  ax.barh(
      y_pos + bar_h / 2, test_f1s, height=bar_h, label="Test F1", color="#1E6B7B"
  )
  ax.barh(
      y_pos - bar_h / 2, cv_f1s, height=bar_h, label="5-fold CV F1", color="#CBD5E1"
  )
  for i in range(len(model_names)):
    ax.text(
        test_f1s[i] + 0.01,
        i + bar_h / 2,
        f"{test_f1s[i]:.4f}",
        va="center",
        fontsize=8.5,
        fontweight="bold",
    )
    ax.text(
        cv_f1s[i] + 0.01,
        i - bar_h / 2,
        f"{cv_f1s[i]:.4f}",
        va="center",
        fontsize=8,
        color="#475569",
    )
  ax.set_yticks(y_pos)
  ax.set_yticklabels(model_names)
  ax.set_xlabel("F1 Score (Class 1)")
  ax.set_title("F1 Score of Candidate Models (Test Set and 5-fold CV)")
  ax.set_xlim(0, max(max(test_f1s), max(cv_f1s)) * 1.25)
  ax.legend(loc="lower right", frameon=False)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  plt.tight_layout()
  plt.savefig(FIG_DIR / "fig6_model_comparison.png", dpi=150, bbox_inches="tight")
  plt.close()

  # Fig 7: Confusion matrix
  cm = confusion_matrix(y_test, hyb_pred_test)
  plt.figure(figsize=(5.5, 4.5))
  sns.heatmap(
      cm,
      annot=True,
      fmt="d",
      cmap="Blues",
      xticklabels=["Pred 0 (Normal)", "Pred 1 (Alert)"],
      yticklabels=["True 0 (Normal)", "True 1 (Error)"],
  )
  plt.title("Hybrid Model Confusion Matrix (Test Set)")
  plt.tight_layout()
  plt.savefig(FIG_DIR / "fig7_confusion_matrix.png", dpi=150, bbox_inches="tight")
  plt.close()


# ==========================================
# 5. สรุปผลลัพธ์ระดับออเดอร์และส่งออกไฟล์
# ==========================================
def build_hold_reason(row: pd.Series, best_th: float) -> str:
  reasons = []
  if row["n_null_item"] > 0:
    reasons.append(f"Missing item_id ({int(row['n_null_item'])})")
  if row["n_items"] >= 10:
    reasons.append(f"Large basket (n_items={int(row['n_items'])})")
  elif row["n_items"] >= 7:
    reasons.append(f"Elevated basket (n_items={int(row['n_items'])})")
  if row["has_duplicate_item"] == 1:
    reasons.append("Duplicate item detected")
  if row["hour"] < 11 or row["hour"] >= 22:
    reasons.append(f"Off-peak/late hour ({int(row['hour'])}:00)")
  if row["p_HGB"] >= best_th and row["rule_score"] < best_th:
    reasons.append(f"High ML risk (p_HGB={row['p_HGB']:.3f})")
  return ", ".join(reasons) if reasons else "Standard / Low risk"


def export_outputs(
    orders_raw: pd.DataFrame,
    menu_raw: pd.DataFrame,
    order_df: pd.DataFrame,
    model_bundle: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  merged_df = orders_raw.merge(
      menu_raw, left_on="item_id", right_on="menu_item_id", how="left"
  )
  X_test = model_bundle["X_test"]
  hgb = model_bundle["hgb"]
  best_th = model_bundle["best_th"]

  test_orders = order_df.loc[X_test.index].copy()
  test_orders["p_HGB"] = hgb.predict_proba(X_test)[:, 1]
  test_orders["error_risk_score"] = np.maximum(
      test_orders["rule_score"], test_orders["p_HGB"]
  )
  test_orders["high_risk_alert"] = (
      test_orders["error_risk_score"] >= best_th
  ).astype(int)
  test_orders["risk_level"] = np.select(
      [
          test_orders["error_risk_score"] >= best_th,
          test_orders["error_risk_score"] >= 0.50,
          test_orders["error_risk_score"] >= 0.20,
      ],
      ["High-Risk Alert", "Elevated", "Moderate"],
      default="Low",
  )
  test_orders["hold_reason"] = test_orders.apply(
      lambda r: build_hold_reason(r, best_th), axis=1
  )

  flagged_queue = test_orders[test_orders["high_risk_alert"] == 1].sort_values(
      "error_risk_score", ascending=False
  )
  print(
      f"\nThreshold used: {best_th:.3f} | Flagged orders in test: "
      f"{len(flagged_queue)} / {len(test_orders)} "
      f"({len(flagged_queue) / len(test_orders):.2%})"
  )
  print(
      flagged_queue[[
          "order_id",
          "hour",
          "n_items",
          "n_null_item",
          "has_duplicate_item",
          "total_price",
          "price_per_item",
          "rule_score",
          "p_HGB",
          "error_risk_score",
          "hold_reason",
      ]].head(10).to_string(index=False)
  )

  hourly_alert = (
      test_orders.groupby("hour")
      .agg(
          total_orders=("order_id", "count"),
          flagged_orders=("high_risk_alert", "sum"),
          alert_rate=("high_risk_alert", "mean"),
      )
      .reset_index()
  )
  hourly_alert["exceeds_8pct_cap"] = hourly_alert["alert_rate"] > ALERT_CAP
  print("\n--- Hourly Alert Rate vs 8% Cap ---")
  print(hourly_alert.to_string(index=False))

  primary_cat = (
      merged_df.dropna(subset=["category"])
      .groupby(["order_id", "category"])["order_details_id"]
      .count()
      .reset_index()
      .sort_values("order_details_id", ascending=False)
      .drop_duplicates("order_id")[["order_id", "category"]]
  )
  cat_orders = test_orders.merge(primary_cat, on="order_id", how="left")
  cat_alert = (
      cat_orders.groupby("category")
      .agg(
          total_orders=("order_id", "count"),
          flagged_orders=("high_risk_alert", "sum"),
          alert_rate=("high_risk_alert", "mean"),
      )
      .reset_index()
      .sort_values("alert_rate", ascending=False)
  )
  print("\n--- Category Alert Rate vs 8% Cap ---")
  print(cat_alert.to_string(index=False))

  test_orders.to_csv(OUTPUT_DIR / "test_orders_scored.csv", index=False)
  hourly_alert.to_csv(OUTPUT_DIR / "hourly_alert_summary.csv", index=False)
  cat_alert.to_csv(OUTPUT_DIR / "category_alert_summary.csv", index=False)
  print("Saved figures: fig1..fig7 successfully.")

  return merged_df, test_orders, hourly_alert, cat_alert


def main() -> None:
  ensure_output_dirs()
  orders_raw, menu_raw, order_df = load_and_prepare_data()
  scored_order_df = attach_rule_and_target(order_df)
  model_bundle = train_hybrid_model(scored_order_df)
  model_names, cv_f1s, test_f1s = compare_candidate_models(
      model_bundle["X_train"],
      model_bundle["y_train"],
      model_bundle["X_test"],
      model_bundle["y_test"],
  )
  merged_df, test_orders, _, _ = export_outputs(
      orders_raw, menu_raw, scored_order_df, model_bundle
  )
  generate_figures(
      merged_df=merged_df,
      order_df=scored_order_df,
      y_test=model_bundle["y_test"],
      final_test=model_bundle["final_test"],
      hyb_pred_test=model_bundle["hyb_pred_test"],
      best_th=model_bundle["best_th"],
      model_names=model_names,
      cv_f1s=cv_f1s,
      test_f1s=test_f1s,
  )


if __name__ == "__main__":
  main()