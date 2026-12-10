import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")
    numeric = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
               "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
               "usage_change_pct", "usage_3m_avg_gb"]
    candidates = numeric + ["line", "contract"]
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    X = pd.get_dummies(df[candidates], columns=["line", "contract"], drop_first=True).astype(float)
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    split = {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(((y_test == 0).sum()) / len(y_test)),
        "lazy_recall": 0.0,
    }
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as handle:
        json.dump(split, handle)

    leak_rows = []
    for feature in numeric:
        values = df[feature].copy()
        if values.isna().any():
            values = values.fillna(values.median())
        auc = roc_auc_score(y, values)
        auc = max(auc, 1-auc)
        leak_rows.append((feature, auc, auc >= 0.90))
    for feature in ("retention_offer_declined",):
        auc = roc_auc_score(y, df[feature].fillna(0))
        leak_rows.append((feature, max(auc, 1-auc), max(auc, 1-auc) >= 0.90))
    cancellation = df["cancellation_reason"].fillna("").astype(str).ne("").astype(int)
    auc = roc_auc_score(y, cancellation)
    auc = max(auc, 1-auc)
    leak_rows.append(("cancellation_reason", auc, auc >= 0.90))
    pd.DataFrame(leak_rows, columns=["feature", "single_feature_auc", "flagged"]) \
        .to_csv("outputs/leakage_scan.csv", index=False)

    def compare_variant(with_leaks):
        xx = X.copy()
        if with_leaks:
            xx["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
            xx["cancellation_reason"] = cancellation.astype(float)
        xx_train, xx_test, yy_train, yy_test = train_test_split(
            xx, y, test_size=0.2, random_state=42, stratify=y
        )
        pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(max_iter=1000, random_state=42))
        pipeline.fit(xx_train, yy_train)
        probability = pipeline.predict_proba(xx_test)[:, 1]
        model = pipeline.named_steps["logisticregression"]
        coefficients = np.abs(model.coef_[0])
        return roc_auc_score(yy_test, probability), float(coefficients.max()), float(np.median(coefficients))

    clean_auc, clean_max, clean_median = compare_variant(False)
    leak_auc, leak_max, leak_median = compare_variant(True)
    pd.DataFrame([
        ("clean", clean_auc, clean_max, clean_median),
        ("with_leaks", leak_auc, leak_max, leak_median),
    ], columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"]) \
        .to_csv("outputs/leakage_model_comparison.csv", index=False)

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("knn_k3", KNeighborsClassifier(3)),
        ("knn_k5", KNeighborsClassifier(5)),
        ("knn_k7", KNeighborsClassifier(7)),
        ("knn_k9", KNeighborsClassifier(9)),
        ("knn_k11", KNeighborsClassifier(11)),
        ("knn_k7_manhattan", KNeighborsClassifier(7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]
    model_rows = []
    for name, model in models:
        pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        started = time.perf_counter()
        result = cross_validate(pipeline, X_train, y_train, cv=cv,
                                scoring={"f1": "f1", "roc_auc": "roc_auc", "accuracy": "accuracy"},
                                return_train_score=True)
        elapsed = time.perf_counter() - started
        f1_mean = np.mean(result["test_f1"])
        auc_mean = np.mean(result["test_roc_auc"])
        auc_std = np.std(result["test_roc_auc"], ddof=1)
        model_rows.append((name, f1_mean, np.std(result["test_f1"], ddof=1),
                           auc_mean, auc_std, auc_mean-2*auc_std, auc_mean+2*auc_std,
                           np.mean(result["test_accuracy"]), np.mean(result["train_accuracy"]),
                           elapsed / cv.n_splits))
    pd.DataFrame(model_rows, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
                                      "cv_auc_low", "cv_auc_high", "cv_accuracy_mean",
                                      "train_accuracy_mean", "fit_seconds_mean"]) \
        .to_csv("outputs/model_comparison.csv", index=False)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))
    imbalance_rows = []

    plain = LogisticRegression(max_iter=1000, random_state=42)
    plain.fit(X_train_scaled, y_train)
    plain_probability = plain.predict_proba(X_test_scaled)[:, 1]

    balanced = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    balanced.fit(X_train_scaled, y_train)
    balanced_probability = balanced.predict_proba(X_test_scaled)[:, 1]

    X_smote, y_smote = SMOTE(random_state=42).fit_resample(X_train_scaled, y_train)
    smote = LogisticRegression(max_iter=1000, random_state=42)
    smote.fit(X_smote, y_smote)
    smote_probability = smote.predict_proba(X_test_scaled)[:, 1]

    for name, probability in (("none", plain_probability),
                              ("class_weight_balanced", balanced_probability),
                              ("smote", smote_probability)):
        prediction = (probability >= 0.5).astype(int)
        imbalance_rows.append((name, accuracy_score(y_test, prediction),
                               precision_score(y_test, prediction),
                               recall_score(y_test, prediction),
                               f1_score(y_test, prediction),
                               roc_auc_score(y_test, probability)))
    pd.DataFrame(imbalance_rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]) \
        .to_csv("outputs/imbalance_comparison.csv", index=False)
    split["smote_train_rows"] = len(y_smote)
    split["smote_train_churners"] = int(y_smote.sum())
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as handle:
        json.dump(split, handle)

    probability = plain_probability
    threshold_rows = []
    threshold_values = np.arange(0.10, 0.71, 0.05)
    threshold_values = np.round(threshold_values, 2)
    for threshold in threshold_values:
        prediction = (probability >= threshold).astype(int)
        tp = int(((prediction == 1) & (y_test == 1)).sum())
        fp = int(((prediction == 1) & (y_test == 0)).sum())
        fn = int(((prediction == 0) & (y_test == 1)).sum())
        precision = precision_score(y_test, prediction, zero_division=0)
        recall = recall_score(y_test, prediction, zero_division=0)
        f1 = f1_score(y_test, prediction, zero_division=0)
        net = tp * 0.35 * 4800 - (tp + fp) * 500
        threshold_rows.append((threshold, tp, fp, fn, precision, recall, f1, int(round(net))))
    threshold_table = pd.DataFrame(threshold_rows, columns=[
        "threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"
    ])
    threshold_table.to_csv("outputs/threshold_table.csv", index=False)
    best_net_row = threshold_table.loc[threshold_table["net_value_inr"].idxmax()]
    f1_max = threshold_table["f1"].max()
    f1_row = threshold_table[threshold_table["f1"] == f1_max].sort_values("threshold").iloc[0]
    chosen = float(best_net_row["threshold"])
    chosen_info = {
        "threshold": chosen,
        "net_value_inr": int(best_net_row["net_value_inr"]),
        "f1_optimal_threshold": float(f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": int(f1_row["net_value_inr"]),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as handle:
        json.dump(chosen_info, handle)

    coefficient_frame = pd.DataFrame({
        "feature": X.columns,
        "coefficient": plain.coef_[0],
    })
    coefficient_frame.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(max_iter=1000, random_state=42))
    oof_probability = cross_val_predict(
        oof_pipeline, X, y, cv=cv, method="predict_proba"
    )[:, 1]
    churn_scores = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(oof_probability, 4),
    })
    churn_scores["risk_band"] = np.where(
        churn_scores["churn_probability"] >= chosen, "High",
        np.where(churn_scores["churn_probability"] >= chosen / 2, "Medium", "Low")
    )
    churn_scores.to_csv("outputs/churn_scores.csv", index=False)
    rows_per_band = churn_scores["risk_band"].value_counts().to_dict()
    actual = pd.concat([churn_scores, y.rename("churned")], axis=1)
    rates = actual.groupby("risk_band")["churned"].mean().to_dict()
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, oof_probability)),
        "threshold": chosen,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": rates,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle)


if __name__ == "__main__":
    main()