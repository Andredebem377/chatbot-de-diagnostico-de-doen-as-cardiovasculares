"""
=============================================================
N2 – Pipeline Completo de Machine Learning
Disciplina: Inteligência Artificial
Aluno: André de Bem Zanella
Dataset: Heart Disease (UCI)
=============================================================
Estrutura:
  1. Carregamento dos dados
  2. Análise Exploratória (EDA)
  3. Pré-processamento com ColumnTransformer
  4. Pipelines + GridSearchCV
  5. Avaliação e comparação de modelos
  6. Geração de gráficos
=============================================================
"""

# ── Dependências ──────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# Scikit-learn
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

# ── Configurações globais ─────────────────────────────────────
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 12
sns.set_theme(style="whitegrid", palette="Set2")

RANDOM_STATE = 42
OUTPUT_DIR   = "."          # pasta onde os gráficos serão salvos


# ══════════════════════════════════════════════════════════════
# 1. CARREGAMENTO DOS DADOS
# ══════════════════════════════════════════════════════════════
def carregar_dados() -> pd.DataFrame:
    """
    Tenta carregar o Heart Disease Dataset (UCI).
    Em caso de falha de rede, gera um dataset sintético equivalente.
    """
    colunas = [
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak", "slope",
        "ca", "thal", "target"
    ]
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases"
        "/heart-disease/processed.cleveland.data"
    )

    try:
        df = pd.read_csv(url, names=colunas, na_values="?")
        print("✅ Dataset carregado via UCI (URL)")
    except Exception:
        print("⚠️  URL indisponível — gerando dataset sintético equivalente…")
        rng = np.random.default_rng(RANDOM_STATE)
        n = 303
        df = pd.DataFrame({
            "age":      rng.integers(29, 78, n),
            "sex":      rng.integers(0, 2, n),
            "cp":       rng.integers(0, 4, n),
            "trestbps": rng.integers(94, 200, n),
            "chol":     rng.integers(126, 565, n),
            "fbs":      rng.integers(0, 2, n),
            "restecg":  rng.integers(0, 3, n),
            "thalach":  rng.integers(71, 202, n),
            "exang":    rng.integers(0, 2, n),
            "oldpeak":  np.round(rng.uniform(0, 6.2, n), 1),
            "slope":    rng.integers(0, 3, n),
            "ca":       rng.choice([0, 1, 2, 3, np.nan], n,
                                   p=[0.55, 0.20, 0.13, 0.10, 0.02]),
            "thal":     rng.choice([3.0, 6.0, 7.0, np.nan], n,
                                   p=[0.54, 0.06, 0.38, 0.02]),
            "target":   rng.integers(0, 5, n),
        })

    # Binarizar target
    df["target"] = (df["target"] > 0).astype(int)
    return df


# ══════════════════════════════════════════════════════════════
# 2. ANÁLISE EXPLORATÓRIA (EDA)
# ══════════════════════════════════════════════════════════════
def eda(df: pd.DataFrame) -> None:
    """Imprime estatísticas e gera 3 figuras de EDA."""

    print("\n" + "=" * 55)
    print(" INFORMAÇÕES DO DATASET")
    print("=" * 55)
    print(f"  Dimensões : {df.shape}")
    print(f"  Nulos     :\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\n  Distribuição do target:\n{df['target'].value_counts()}")
    print("\n  Estatísticas descritivas:")
    print(df.describe().round(2))

    # ── Figura 1: target + histograma de idade ────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    contagem = df["target"].value_counts()
    axes[0].pie(
        contagem,
        labels=["Sem doença (0)", "Com doença (1)"],
        autopct="%1.1f%%",
        colors=["#2ecc71", "#e74c3c"],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[0].set_title("Distribuição do Target", fontweight="bold")

    sns.histplot(
        data=df, x="age", hue="target", bins=20, ax=axes[1],
        palette={0: "#2ecc71", 1: "#e74c3c"}, alpha=0.7,
    )
    axes[1].set_title("Distribuição da Idade por Classe", fontweight="bold")
    axes[1].set_xlabel("Idade")
    axes[1].legend(["Sem doença", "Com doença"])

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_target_age.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n📊 eda_target_age.png salvo.")

    # ── Figura 2: mapa de correlação ─────────────────────────
    plt.figure(figsize=(12, 9))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0,
        linewidths=0.5, cbar_kws={"shrink": 0.8},
    )
    plt.title("Mapa de Correlação entre Features", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_correlacao.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 eda_correlacao.png salvo.")

    # ── Figura 3: boxplots por classe ─────────────────────────
    features_num = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(1, len(features_num), figsize=(18, 5))
    for ax, feat in zip(axes, features_num):
        df_bp = df.copy()
        df_bp["target_str"] = df_bp["target"].map({0: "Sem doença", 1: "Com doença"})
        sns.boxplot(
            data=df_bp, x="target_str", y=feat, ax=ax,
            palette={"Sem doença": "#2ecc71", "Com doença": "#e74c3c"},
            order=["Sem doença", "Com doença"],
        )
        ax.set_title(feat.upper(), fontweight="bold")
        ax.set_xlabel("")
    plt.suptitle(
        "Distribuição das Features Numéricas por Classe",
        fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 eda_boxplots.png salvo.")


# ══════════════════════════════════════════════════════════════
# 3. PRÉ-PROCESSAMENTO
# ══════════════════════════════════════════════════════════════
FEATURES_NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
FEATURES_CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def construir_preprocessador() -> ColumnTransformer:
    """
    Retorna um ColumnTransformer com:
      - Numéricas : Imputação (mediana) → StandardScaler
      - Categóricas: Imputação (moda)   → OneHotEncoder
    """
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, FEATURES_NUM),
        ("cat", categorical_transformer, FEATURES_CAT),
    ])
    return preprocessor


# ══════════════════════════════════════════════════════════════
# 4. PIPELINES + GRIDS DE HIPERPARÂMETROS
# ══════════════════════════════════════════════════════════════
def construir_pipelines(preprocessor: ColumnTransformer) -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocessor", preprocessor),
            ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]),
    }


PARAM_GRIDS = {
    "Logistic Regression": {
        "model__C":       [0.01, 0.1, 1, 10, 100],
        "model__penalty": ["l2"],
        "model__solver":  ["lbfgs", "saga"],
    },
    "Random Forest": {
        "model__n_estimators":      [50, 100, 200],
        "model__max_depth":         [None, 5, 10],
        "model__min_samples_split": [2, 5],
        "model__max_features":      ["sqrt", "log2"],
    },
    "Gradient Boosting": {
        "model__n_estimators":  [50, 100, 200],
        "model__learning_rate": [0.01, 0.1, 0.2],
        "model__max_depth":     [3, 5, 7],
    },
}


def ajustar_modelos(pipelines: dict, X_train, y_train) -> tuple[dict, dict]:
    """
    Executa GridSearchCV (AUC-ROC, k=5 estratificado) para cada pipeline.
    Retorna (melhores_modelos, resultados_cv).
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    melhores_modelos, resultados = {}, {}

    for nome, pipeline in pipelines.items():
        print(f"\n🔍 GridSearchCV → {nome}…")
        gs = GridSearchCV(
            estimator=pipeline,
            param_grid=PARAM_GRIDS[nome],
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=0,
            return_train_score=True,
        )
        gs.fit(X_train, y_train)
        melhores_modelos[nome] = gs.best_estimator_
        resultados[nome] = {
            "best_params":  gs.best_params_,
            "cv_auc_mean":  gs.best_score_,
            "cv_auc_std":   gs.cv_results_["std_test_score"][gs.best_index_],
        }
        print(f"  ✅ Melhor AUC (CV): {gs.best_score_:.4f}")
        print(f"  📌 Params: {gs.best_params_}")

    return melhores_modelos, resultados


# ══════════════════════════════════════════════════════════════
# 5. AVALIAÇÃO
# ══════════════════════════════════════════════════════════════
METRICAS_COLS = ["Accuracy", "F1-Score", "Precision", "Recall", "AUC-ROC"]


def avaliar_modelos(melhores_modelos: dict, X_test, y_test) -> dict:
    """Calcula métricas no conjunto de teste para cada modelo."""
    metricas = {}

    print("\n" + "=" * 65)
    print(f"{'MODELO':<22} {'ACC':>6} {'F1':>6} {'PREC':>6} {'REC':>6} {'AUC':>6}")
    print("=" * 65)

    for nome, modelo in melhores_modelos.items():
        y_pred = modelo.predict(X_test)
        y_prob = modelo.predict_proba(X_test)[:, 1]

        metricas[nome] = {
            "Accuracy":  accuracy_score(y_test, y_pred),
            "F1-Score":  f1_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall":    recall_score(y_test, y_pred),
            "AUC-ROC":   roc_auc_score(y_test, y_prob),
            "y_pred":    y_pred,
            "y_prob":    y_prob,
        }
        m = metricas[nome]
        print(
            f"{nome:<22} {m['Accuracy']:>6.4f} {m['F1-Score']:>6.4f} "
            f"{m['Precision']:>6.4f} {m['Recall']:>6.4f} {m['AUC-ROC']:>6.4f}"
        )

    print("=" * 65)
    return metricas


def imprimir_relatorios(metricas: dict, resultados: dict, y_test) -> None:
    """Imprime classification_report detalhado para cada modelo."""
    for nome, m in metricas.items():
        print(f"\n{'='*55}")
        print(f" RELATÓRIO – {nome}")
        print(f"{'='*55}")
        print(classification_report(
            y_test, m["y_pred"],
            target_names=["Sem doença", "Com doença"],
        ))
        cv = resultados[nome]
        print(f" CV AUC : {cv['cv_auc_mean']:.4f} ± {cv['cv_auc_std']:.4f}")
        print(f" Params : {cv['best_params']}")


# ══════════════════════════════════════════════════════════════
# 6. VISUALIZAÇÕES
# ══════════════════════════════════════════════════════════════
def plotar_roc(metricas: dict, y_test) -> None:
    plt.figure(figsize=(9, 6))
    cores = ["#3498db", "#e74c3c", "#2ecc71"]

    for (nome, m), cor in zip(metricas.items(), cores):
        fpr, tpr, _ = roc_curve(y_test, m["y_prob"])
        plt.plot(fpr, tpr, color=cor, lw=2,
                 label=f"{nome} (AUC = {m['AUC-ROC']:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Aleatório")
    plt.xlabel("Taxa de Falsos Positivos (FPR)")
    plt.ylabel("Taxa de Verdadeiros Positivos (TPR)")
    plt.title("Curvas ROC – Comparação de Modelos", fontweight="bold", fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 roc_curves.png salvo.")


def plotar_confusion(metricas: dict, y_test) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (nome, m) in zip(axes, metricas.items()):
        cm = confusion_matrix(y_test, m["y_pred"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Sem doença", "Com doença"],
            yticklabels=["Sem doença", "Com doença"],
            cbar=False, linewidths=0.5, linecolor="white",
        )
        ax.set_title(
            f"{nome}\nAcc={m['Accuracy']:.3f} | F1={m['F1-Score']:.3f}",
            fontweight="bold", fontsize=11,
        )
        ax.set_ylabel("Real")
        ax.set_xlabel("Predito")
    plt.suptitle("Matrizes de Confusão – Conjunto de Teste",
                 fontweight="bold", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 confusion_matrices.png salvo.")


def plotar_metricas(metricas: dict) -> None:
    df_m = pd.DataFrame(
        {nome: {k: v for k, v in m.items() if k in METRICAS_COLS}
         for nome, m in metricas.items()}
    ).T

    df_melt = (
        df_m.reset_index()
        .melt(id_vars="index", var_name="Métrica", value_name="Valor")
        .rename(columns={"index": "Modelo"})
    )

    plt.figure(figsize=(12, 6))
    ax = sns.barplot(
        data=df_melt, x="Métrica", y="Valor", hue="Modelo",
        palette="Set2", edgecolor="white", linewidth=0.8,
    )
    ax.set_ylim(0, 1.15)
    ax.set_title("Comparação de Métricas entre Modelos",
                 fontweight="bold", fontsize=14)
    ax.set_ylabel("Valor da Métrica")
    ax.axhline(y=0.8, color="gray", linestyle="--", alpha=0.5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.legend(title="Modelo", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/metricas_comparacao.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 metricas_comparacao.png salvo.")


def plotar_feature_importance(melhores_modelos: dict) -> None:
    rf = melhores_modelos["Random Forest"]
    clf = rf.named_steps["model"]
    ohe_features = (
        rf.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
        .get_feature_names_out(FEATURES_CAT)
        .tolist()
    )
    all_features = FEATURES_NUM + ohe_features
    importances = (
        pd.Series(clf.feature_importances_, index=all_features)
        .sort_values(ascending=True)
        .tail(15)
    )

    plt.figure(figsize=(10, 7))
    cores = ["#e74c3c" if v > 0.05 else "#3498db" for v in importances]
    importances.plot(kind="barh", color=cores, edgecolor="white")
    plt.xlabel("Importância (Gini)")
    plt.title("Top 15 Features – Random Forest", fontweight="bold", fontsize=14)
    plt.axvline(x=0.05, color="gray", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 feature_importance.png salvo.")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main() -> None:
    print("=" * 55)
    print(" N2 – Pipeline Completo de Machine Learning")
    print(" Aluno : André de Bem Zanella")
    print(" Disciplina : Inteligência Artificial")
    print("=" * 55)

    # 1. Dados
    df = carregar_dados()

    # 2. EDA
    eda(df)

    # 3. Divisão treino/teste
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTreino: {X_train.shape[0]} amostras | Teste: {X_test.shape[0]} amostras")

    # 4. Pré-processador e pipelines
    preprocessor = construir_preprocessador()
    pipelines = construir_pipelines(preprocessor)

    # 5. GridSearchCV
    melhores_modelos, resultados = ajustar_modelos(pipelines, X_train, y_train)

    # 6. Avaliação
    metricas = avaliar_modelos(melhores_modelos, X_test, y_test)
    imprimir_relatorios(metricas, resultados, y_test)

    # 7. Gráficos
    print("\n── Gerando visualizações ──")
    plotar_roc(metricas, y_test)
    plotar_confusion(metricas, y_test)
    plotar_metricas(metricas)
    plotar_feature_importance(melhores_modelos)

    # 8. Resumo final
    melhor = max(metricas, key=lambda n: metricas[n]["AUC-ROC"])
    print(f"\n🏆 Melhor modelo: {melhor}")
    print(f"   AUC-ROC no teste: {metricas[melhor]['AUC-ROC']:.4f}")

    print("\n✅ Execução concluída! Gráficos salvos na pasta atual.")


if __name__ == "__main__":
    main()
