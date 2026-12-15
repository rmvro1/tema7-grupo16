"""Sistema baseado em conhecimento: as 8 regras do técnico e o motor de inferência.

Cada regra é uma implicação SE <condição> ENTÃO <alarme>. O motor avalia todas
as regras para cada leitura (encadeamento para a frente, um passo de Modus
Ponens) e devolve o alarme e a lista das regras que dispararam (a explicação).

Os limiares de R1-R4 vêm das regras do processo (AI4I 2020). Os de vibração
seguem as zonas da ISO 20816-3 (4,5 mm/s zona C, 7,1 mm/s zona D).
"""
import pandas as pd

from gerar_dados import LIMITE_OSF

REGRAS = [
    # (nome, nível, falha, condição em texto, condição em Python)
    ("R1", "crítica", "TWF", "Desgaste da ferramenta ≥ 200 min",
     lambda d: d.desgaste_ferramenta_min >= 200),
    ("R2", "crítica", "HDF", "Diferença de temperatura < 8,6 K e velocidade < 1380 rpm",
     lambda d: (d.dif_temp_K < 8.6) & (d.velocidade_rpm < 1380)),
    ("R3", "crítica", "PWF", "Potência < 3500 W ou > 9000 W",
     lambda d: (d.potencia_W < 3500) | (d.potencia_W > 9000)),
    ("R4", "crítica", "OSF", "Desgaste × binário acima do limiar da qualidade (L 11000, M 12000, H 13000)",
     lambda d: d.desgaste_x_binario > d.tipo_qualidade.map(LIMITE_OSF)),
    ("R5", "crítica", "BRG", "Vibração ≥ 7,1 mm/s e pressão ≤ 3,2 bar",
     lambda d: (d.vibracao_mm_s >= 7.1) & (d.pressao_bar <= 3.2)),
    ("R6", "aviso", "TWF/OSF", "Desgaste da ferramenta ≥ 170 min",
     lambda d: d.desgaste_ferramenta_min >= 170),
    ("R7", "aviso", "BRG", "Mediana da vibração (6 h) ≥ 4,5 mm/s ou subida ≥ 1 mm/s em 24 h",
     lambda d: (d.vib_med6h >= 4.5) | (d.vib_med6h_var24h >= 1.0)),
    ("R8", "aviso", "BRG", "Mediana da pressão (6 h) ≤ 3,6 bar",
     lambda d: d.pressao_med6h <= 3.6),
]
CRITICAS = [r[0] for r in REGRAS if r[1] == "crítica"]
AVISOS = [r[0] for r in REGRAS if r[1] == "aviso"]


def tabela_regras():
    return pd.DataFrame([{"regra": n, "nivel": nv, "falha": f, "condicao_SE": t, "ENTAO": "ALARME"}
                         for n, nv, f, t, _ in REGRAS])


def motor_inferencia(d):
    """Devolve um DataFrame com uma coluna por regra (True/False), o alarme
    crítico, o aviso e a explicação (regras que dispararam)."""
    ativ = pd.DataFrame({n: cond(d).fillna(False).astype(bool) for n, _, _, _, cond in REGRAS},
                        index=d.index)
    out = ativ.copy()
    out["alarme_critico"] = ativ[CRITICAS].any(axis=1).astype(int)
    out["aviso"] = ativ[AVISOS].any(axis=1).astype(int)
    out["alarme_todas"] = ativ.any(axis=1).astype(int)
    out["explicacao"] = ativ.apply(lambda r: ", ".join(r.index[r]), axis=1)
    return out
