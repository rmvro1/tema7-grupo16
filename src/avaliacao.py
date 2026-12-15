"""Métricas de avaliação: por leitura, por falha (antecedência) e custo."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

CUSTO_FALHA = 10_000      # € por falha não antecipada (pressuposto do grupo)
CUSTO_ALARME_FALSO = 300  # € por leitura com alarme falso (pressuposto do grupo)


def metricas(y, pred, nome, prob=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    r = {"modelo": nome,
         "precisao": precision_score(y, pred, zero_division=0),
         "recall": recall_score(y, pred, zero_division=0),
         "F1": f1_score(y, pred, zero_division=0),
         "exatidao": accuracy_score(y, pred),
         "alarmes_falsos": int(fp), "falhas_perdidas": int(fn), "TP": int(tp),
         "AUC_ROC": np.nan, "AUC_PR": np.nan}
    if prob is not None:
        r["AUC_ROC"] = roc_auc_score(y, prob)
        r["AUC_PR"] = average_precision_score(y, prob)
    return r


def limiar_otimo(y, prob):
    """Limiar de decisão que maximiza o F1 (aula 7)."""
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[np.argmax(f1[:-1])])


def antecedencia_por_falha(d, alarme, janela=24):
    """Para cada falha: houve algum alarme nas `janela` horas anteriores?
    Com quantas horas de antecedência surgiu o primeiro?"""
    d = d.assign(_alarme=np.asarray(alarme))
    linhas = []
    for maq, m in d.groupby("id_maquina"):
        m = m.set_index("hora")
        for h in m.index[m.falha == 1]:
            jan = m.loc[max(1, h - janela):h - 1, "_alarme"]
            primeiro = jan.index[jan == 1].min() if jan.any() else None
            linhas.append({"id_maquina": maq, "hora": h, "tipo_falha": m.loc[h, "tipo_falha"],
                           "antecipada": primeiro is not None,
                           "antecedencia_h": (h - primeiro) if primeiro is not None else np.nan})
    return pd.DataFrame(linhas)


def custo_total(n_falhas_perdidas, n_alarmes_falsos,
                custo_falha=CUSTO_FALHA, custo_alarme=CUSTO_ALARME_FALSO):
    return n_falhas_perdidas * custo_falha + n_alarmes_falsos * custo_alarme
