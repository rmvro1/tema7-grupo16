"""Pré-processamento e variáveis (features) do Tema 7.

Todas as variáveis usam só a leitura atual e as anteriores da mesma máquina,
para não haver fuga de informação do futuro.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from gerar_dados import LIMITE_OSF

RAIZ = Path(__file__).resolve().parents[1]
FICHEIRO = RAIZ / "data" / "dados_tema7.xlsx"
MAQUINAS_TESTE = ["M10", "M11", "M12"]
ALVOS = ["falha", "falha_nas_proximas_24h"]

SENSORES = ["temp_ar_K", "temp_processo_K", "velocidade_rpm", "binario_Nm",
            "desgaste_ferramenta_min", "vibracao_mm_s", "pressao_bar", "corrente_A",
            "horas_desde_manutencao"]
FISICAS = ["dif_temp_K", "potencia_W", "desgaste_x_binario", "desgaste_x_binario_rel"]
TEMPORAIS = ["vib_med6h", "pressao_med6h", "corrente_med6h",
             "vib_med6h_var24h", "pressao_med6h_var24h", "corrente_med6h_var24h",
             "vib_var1h"]
FEATURES = SENSORES + FISICAS + TEMPORAIS          # 20 variáveis
# leitura_anomala_sensor, tipo_falha e os alvos NUNCA entram nos modelos


def carregar_dados(ficheiro=FICHEIRO):
    return pd.read_excel(ficheiro, sheet_name="Leituras_Sensores")


def preparar(dados):
    d = dados.sort_values(["id_maquina", "hora"]).reset_index(drop=True).copy()
    g = d.groupby("id_maquina")
    # valores em falta: última leitura válida da mesma máquina (só passado)
    for col in ["vibracao_mm_s", "pressao_bar", "corrente_A"]:
        d[col] = g[col].ffill()
        d[col] = d[col].fillna(g[col].transform("first")).fillna(d[col].median())

    # variáveis com significado físico
    d["dif_temp_K"] = d.temp_processo_K - d.temp_ar_K
    d["potencia_W"] = d.binario_Nm * d.velocidade_rpm * 2 * np.pi / 60
    d["desgaste_x_binario"] = d.desgaste_ferramenta_min * d.binario_Nm
    d["desgaste_x_binario_rel"] = d.desgaste_x_binario / d.tipo_qualidade.map(LIMITE_OSF)

    # tendências: medianas móveis de 6 h (robustas aos picos) e variação a 24 h
    g = d.groupby("id_maquina")
    for col, nome in [("vibracao_mm_s", "vib"), ("pressao_bar", "pressao"),
                      ("corrente_A", "corrente")]:
        d[f"{nome}_med6h"] = g[col].transform(lambda s: s.rolling(6, min_periods=1).median())
        d[f"{nome}_med6h_var24h"] = (d[f"{nome}_med6h"]
                                     - d.groupby("id_maquina")[f"{nome}_med6h"].shift(24)).fillna(0)
    d["vib_var1h"] = g["vibracao_mm_s"].diff().fillna(0)
    return d


def dividir(d):
    """Divisão por máquina: M01-M09 para treino, M10-M12 só para o teste final."""
    teste = d.id_maquina.isin(MAQUINAS_TESTE)
    return d[~teste].reset_index(drop=True), d[teste].reset_index(drop=True)
