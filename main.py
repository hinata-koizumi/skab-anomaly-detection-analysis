import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import f1_score, precision_recall_curve, average_precision_score, accuracy_score, recall_score, precision_score
from sklearn.preprocessing import StandardScaler

# --- 1. 設定とスタイル ---
COLORS = {
    'primary': '#4C72B0',     
    'secondary': '#DD8452',    
    'tertiary': '#55A868',     
    'accent': '#C44E52',       
    'gray': '#8C8C8C',         
    'pos': '#4C72B0',          # 正の係数
    'neg': '#C44E52'           # 負の係数
}

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['grid.color'] = '#EDEDED'
plt.rcParams['axes.axisbelow'] = True

DATA_DIR = 'data'
DIRS = ['anomaly-free', 'valve1', 'valve2', 'other']
RESULTS_DIR = 'results'

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# --- 2. データ読み込み ---
def load_data():
    dfs = []
    file_id = 0
    for d in DIRS:
        path = os.path.join(DATA_DIR, d)
        if not os.path.exists(path): continue
        files = sorted([f for f in os.listdir(path) if f.endswith('.csv')])
        for file in files:
            file_path = os.path.join(path, file)
            df = pd.read_csv(file_path, sep=';')
            if 'anomaly' not in df.columns: df['anomaly'] = 0.0
            if 'changepoint' not in df.columns: df['changepoint'] = 0.0
            df['group_id'] = file_id
            file_id += 1
            dfs.append(df)
    full_df = pd.concat(dfs, ignore_index=True)
    return full_df

def save_plot(filename):
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    print(f"[Plot] Saved {path}")
    plt.close()

# --- 3. 実験関数 ---

def run_random_split_experiment(X, y):
    print("\n=== Experiment 1: Random Split (Baseline) ===")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # 1. XGBoost
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict(X_test)
    xgb_f1 = f1_score(y_test, y_pred_xgb)
    xgb_rec = recall_score(y_test, y_pred_xgb)
    print(f"XGBoost: F1={xgb_f1:.4f}, Recall={xgb_rec:.4f}")
    
    # 2. ランダムフォレスト
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    rf_f1 = f1_score(y_test, y_pred_rf)
    rf_rec = recall_score(y_test, y_pred_rf)
    print(f"Random Forest: F1={rf_f1:.4f}, Recall={rf_rec:.4f}")
    
    # 3. SVM
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    svm = LinearSVC(random_state=42, max_iter=10000)
    svm.fit(X_train_s, y_train)
    y_pred_svm = svm.predict(X_test_s)
    svm_f1 = f1_score(y_test, y_pred_svm)
    svm_rec = recall_score(y_test, y_pred_svm)
    print(f"SVM: F1={svm_f1:.4f}, Recall={svm_rec:.4f}")

    # プロット用に訓練済みモデルを返す
    return xgb, rf, svm, scaler, (xgb_f1, rf_f1, svm_f1), (xgb_rec, rf_rec, svm_rec)

def run_group_split_experiment(X, y, groups):
    print("\n=== Experiment 2: Group Split (5-Fold Validation) ===")
    gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    
    xgb_scores = []
    rf_scores = []
    
    for train_idx, test_idx in gss.split(X, y, groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        xgb.fit(X_train, y_train)
        xgb_scores.append(f1_score(y_test, xgb.predict(X_test)))
        
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        rf_scores.append(f1_score(y_test, rf.predict(X_test)))
        
    xgb_mean = np.mean(xgb_scores)
    rf_mean = np.mean(rf_scores)
    print(f"XGBoost (5-Fold Group): Mean F1={xgb_mean:.4f} ± {np.std(xgb_scores):.4f}")
    print(f"Random Forest (5-Fold Group): Mean F1={rf_mean:.4f} ± {np.std(rf_scores):.4f}")
    return xgb_mean, rf_mean

def analyze_correlations(xgb_model, X_sample, feature_names):
    print("\n=== Experiment 3: Feature Importance Correlation ===")
    gain_imp = xgb_model.feature_importances_
    
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_sample)
    shap_imp = np.abs(shap_values).mean(axis=0)
    
    corr, _ = spearmanr(gain_imp, shap_imp)
    print(f"Spearman Correlation (Gain vs SHAP): {corr:.4f}")
    
    # SHAPサマリープロットを生成
    plt.figure() # 新しい図を作成
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    save_plot('shap_summary_xgb.png')
    
    # プロット用の重要度データを返す（未使用だが）
    return gain_imp, shap_imp

# --- 4. プロット関数（プロフェッショナル） ---

def plot_model_comparison(f1_scores, recalls):
    models = ['XGBoost', 'Random Forest', 'SVM (Linear)']
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.grid(axis='y', linestyle='--')
    
    rects1 = ax.bar(x - width/2, f1_scores, width, label='F1 Score', color=COLORS['primary'], alpha=0.9)
    rects2 = ax.bar(x + width/2, recalls, width, label='Recall (Anomaly)', color=COLORS['secondary'], alpha=0.9)
    
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison\n(Random Split - Potential Leakage)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=True, framealpha=0.9)
    
    ax.bar_label(rects1, padding=3, fmt='%.2f', fontsize=10)
    ax.bar_label(rects2, padding=3, fmt='%.2f', fontsize=10)
    save_plot('model_comparison.png')

def plot_split_effect(random_xgb_f1, group_xgb_f1, group_rf_f1):
    scenarios = ['XGBoost\n(Random)', 'XGBoost\n(Group 5-Fold)', 'Random Forest\n(Group 5-Fold)']
    scores = [random_xgb_f1, group_xgb_f1, group_rf_f1]
    
    x = np.arange(len(scenarios))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.grid(axis='y', linestyle='--')
    
    colors = [COLORS['primary'], COLORS['accent'], COLORS['tertiary']]
    bars = ax.bar(x, scores, color=colors, alpha=0.9, width=0.6)
    
    ax.set_ylabel('Mean F1 Score')
    ax.set_title('Impact of Split Strategy on Generalization\n(Leakage Verification)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylim(0, 1.15)
    ax.bar_label(bars, padding=3, fmt='%.2f', fontsize=11, fontweight='bold')
    
    # 注釈
    diff = group_xgb_f1 - random_xgb_f1
    ax.annotate(f'$\Delta$F1 = {diff:.2f}', 
                xy=(1, group_xgb_f1), xycoords='data',
                xytext=(0.5, 1.05), textcoords='data',
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2", color='black', lw=1.5),
                ha='center', fontsize=10, color='#333333', fontweight='bold')
    save_plot('split_effect.png')

def plot_importance(importances, feature_names, title, color, filename):
    indices = np.argsort(importances)[::-1]
    top_n = 5
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.grid(axis='y', linestyle='--')
    bars = ax.bar(range(top_n), importances[indices][:top_n], align="center", color=color, alpha=0.9)
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([feature_names[i] for i in indices[:top_n]], rotation=45, ha='right')
    ax.set_ylabel('Importance Score')
    ax.set_title(title, fontweight='bold')
    ax.bar_label(bars, fmt='%.3f', padding=3)
    save_plot(filename)

def plot_signed_importance(coefs, feature_names, title, filename):
    indices = np.argsort(np.abs(coefs))[::-1]
    top_n = 5
    values = coefs[indices][:top_n]
    names = [feature_names[i] for i in indices[:top_n]]
    colors = [COLORS['pos'] if v >= 0 else COLORS['neg'] for v in values]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.grid(axis='x', linestyle='--')
    bars = ax.barh(range(top_n), values, align="center", color=colors, alpha=0.9)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel('Coefficient Value')
    ax.set_title(title, fontweight='bold')
    
    max_val = np.max(np.abs(values))
    ax.set_xlim(-max_val * 1.3, max_val * 1.3)
    
    for i, v in enumerate(values):
        label = f'{v:.2f}'
        if v >= 0:
            ax.text(v + max_val*0.02, i, label, va='center', ha='left', fontweight='bold', color=COLORS['pos'])
        else:
            ax.text(v - max_val*0.02, i, label, va='center', ha='right', fontweight='bold', color=COLORS['neg'])
    save_plot(filename)

def plot_pr_curve(model, X_test, y_test, baseline, title, filename):
    y_prob = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.grid(True, linestyle='--')
    ax.plot(recall, precision, color=COLORS['primary'], linewidth=2.5, label=f'Model AUC={pr_auc:.3f}')
    ax.fill_between(recall, precision, color=COLORS['primary'], alpha=0.1)
    ax.axhline(y=baseline, color=COLORS['accent'], linestyle='--', linewidth=1.5, label=f'Baseline (Pre={baseline:.2f})')
    
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='lower left', prop={'size': 12})
    save_plot(filename)

# --- 5. メインオーケストレーター ---
def main():
    print(">>> Starting SKAB Analysis...")
    
    # 1. データ読み込み
    print("[1] Loading Data...")
    df = load_data()
    drop_cols = ['datetime', 'changepoint', 'anomaly', 'group_id']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols]
    y = df['anomaly']
    groups = df['group_id']
    print(f"    Loaded {len(df)} samples. Features: {len(feature_cols)}")
    
    # 2. ランダム分割実験（ベースライン）
    xgb_base, rf_base, svm_base, scaler, f1_scores, recalls = run_random_split_experiment(X, y)
    plot_model_comparison(f1_scores, recalls)
    
    # 3. 特徴量重要度と相関
    print("[3] Analyzing Feature Importances...")
    # Gain
    plot_importance(xgb_base.feature_importances_, feature_cols, 
                   'XGBoost Feature Importance (Gain)', COLORS['primary'], 'xgb_gain_importance.png')
    # MDI
    plot_importance(rf_base.feature_importances_, feature_cols,
                   'Random Forest Feature Importance (MDI)', COLORS['tertiary'], 'rf_feature_importance.png')
    # SVM係数
    plot_signed_importance(svm_base.coef_[0], feature_cols,
                          'SVM Feature Coefficients (Signed)', 'svm_coefficients.png')
    # 相関
    analyze_correlations(xgb_base, X.sample(1000, random_state=42)[feature_cols], feature_cols) # 速度向上のためサンプルを使用
    
    # 4. グループ分割（高度）
    xgb_g_f1, rf_g_f1 = run_group_split_experiment(X, y, groups)
    plot_split_effect(f1_scores[0], xgb_g_f1, rf_g_f1)
    
    # 5. グループ分割PR曲線（可視化用に1フォールド）
    gss_vis = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss_vis.split(X, y, groups))
    xgb_vis = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_vis.fit(X.iloc[train_idx], y.iloc[train_idx])
    plot_pr_curve(xgb_vis, X.iloc[test_idx], y.iloc[test_idx], y.mean(), 
                 'Precision-Recall Curve (Group Split)', 'xgb_pr_curve_group_split.png')
    
    print("\n>>> Analysis Completed Successfully. All results in 'results/'")

if __name__ == "__main__":
    main()
