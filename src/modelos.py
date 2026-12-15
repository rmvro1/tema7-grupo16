"""Classificadores de aprendizagem automática (passo 4).

Hiperparâmetros por procura em grelha com validação cruzada agrupada por
máquina (GroupKFold, 3 partes) e critério AUC-PR. Limiar de decisão escolhido
para maximizar o F1 nas previsões fora-da-amostra do treino. O conjunto de
teste não é usado em nenhuma escolha.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from avaliacao import limiar_otimo

SEED = 42
CV = GroupKFold(n_splits=3)

MODELOS = {
    "Regressão Logística": (
        Pipeline([("esc", StandardScaler()),
                  ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
        {"clf__C": [0.01, 0.1, 1, 10]}),
    "Árvore de Decisão": (   # profundidade 3 para poder ser lida como regras
        DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED),
        {"min_samples_leaf": [1, 10, 50]}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, class_weight="balanced",
                               random_state=SEED, n_jobs=-1),
        {"max_depth": [6, 12, None], "min_samples_leaf": [1, 5, 20]}),
    "SVM (RBF)": (           # probabilidades calibradas pelo método de Platt
        Pipeline([("esc", StandardScaler()),
                  ("clf", SVC(kernel="rbf", class_weight="balanced",
                              probability=True, random_state=SEED))]),
        {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]}),
}


def treinar(nome, X, y, grupos):
    """Devolve (modelo treinado, limiar, melhores hiperparâmetros, prob. de validação cruzada)."""
    modelo, grelha = MODELOS[nome]
    procura = GridSearchCV(modelo, grelha, cv=CV, scoring="average_precision", n_jobs=-1)
    procura.fit(X, y, groups=grupos)
    prob_cv = cross_val_predict(procura.best_estimator_, X, y, cv=CV, groups=grupos,
                                method="predict_proba")[:, 1]
    return procura.best_estimator_, limiar_otimo(y, prob_cv), procura.best_params_, prob_cv
