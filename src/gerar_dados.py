"""Gerador do dataset sintético do Tema 7 (Grupo 16).

Simula 12 máquinas com 400 leituras horárias cada uma, seguindo a ficha do
docente para o Tema 7 e as regras de falha do AI4I 2020 Predictive
Maintenance Dataset (Matzka, 2020), com uma falha de rolamento (BRG)
acrescentada.

Uso:  python src/gerar_dados.py      (cria data/dados_tema7.xlsx)

O ficheiro tem duas folhas:
  Leituras_Sensores     uma linha por máquina e por hora
  Conhecimento_Dominio  as 8 regras do técnico (ver src/regras.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_MAQUINAS = 12
N_LEITURAS = 400                     # 1 leitura por hora
LIMITE_OSF = {"L": 11000, "M": 12000, "H": 13000}   # desgaste x binário (min·N·m)
PROB_FALHA = {"HDF": 0.7, "PWF": 0.35, "OSF": 0.6, "RNF": 0.001}

RAIZ = Path(__file__).resolve().parents[1]
FICHEIRO = RAIZ / "data" / "dados_tema7.xlsx"


def _nova_vida_ferramenta(rng):
    """Vida útil da ferramenta, sorteada entre 200 e 240 min (regra TWF)."""
    return rng.uniform(200, 240)


def _novo_inicio_rolamento(rng, hora):
    """Hora em que o rolamento começa a degradar-se."""
    return hora + int(rng.integers(20, 120))


def gerar_maquina(id_maquina, rng):
    qualidade = rng.choice(["L", "M", "H"], p=[0.5, 0.3, 0.2])
    desgaste = rng.uniform(0, 150)
    vida = _nova_vida_ferramenta(rng)
    horas_manut = int(rng.integers(0, 100))
    temp_ar = 300 + rng.normal(0, 1)
    indice_brg = 0.0                      # índice latente de degradação do rolamento
    inicio_brg = _novo_inicio_rolamento(rng, 0)
    taxa_brg = rng.uniform(1 / 90, 1 / 40)  # o índice chega a 1,0 em 40 a 90 h
    linhas = []

    for hora in range(1, N_LEITURAS + 1):
        # ----- estado real do processo -----
        temp_ar += rng.normal(0, 0.3) - 0.05 * (temp_ar - 300)
        temp_proc = temp_ar + 10 + rng.normal(0, 1.0)
        rpm = rng.normal(1540, 95)
        binario = max(3.0, rng.normal(40, 7))
        potencia = binario * rpm * 2 * np.pi / 60                 # W
        desgaste += rng.uniform(1.5, 2.5)

        if hora >= inicio_brg:
            indice_brg += taxa_brg * rng.uniform(0.5, 1.5)
        vib = 2.5 + 5.0 * indice_brg ** 2 + rng.normal(0, 0.35)
        pressao = 5.2 - 2.2 * indice_brg + rng.normal(0, 0.15)
        corrente = 2 + potencia / 900 + 0.8 * indice_brg + rng.normal(0, 0.3)

        # ----- falhas (no máximo uma por hora, por esta ordem) -----
        tipo = ""
        if desgaste >= vida:
            tipo = "TWF"
        elif indice_brg > 1.0:
            tipo = "BRG"
        elif (temp_proc - temp_ar) < 8.6 and rpm < 1380 and rng.random() < PROB_FALHA["HDF"]:
            tipo = "HDF"
        elif (potencia < 3500 or potencia > 9000) and rng.random() < PROB_FALHA["PWF"]:
            tipo = "PWF"
        elif desgaste * binario > LIMITE_OSF[qualidade] and rng.random() < PROB_FALHA["OSF"]:
            tipo = "OSF"
        elif rng.random() < PROB_FALHA["RNF"]:
            tipo = "RNF"

        leitura = {
            "id_maquina": f"M{id_maquina:02d}",
            "hora": hora,
            "tipo_qualidade": qualidade,
            "temp_ar_K": temp_ar + rng.normal(0, 0.1),
            "temp_processo_K": temp_proc + rng.normal(0, 0.1),
            "velocidade_rpm": rpm,
            "binario_Nm": binario,
            "desgaste_ferramenta_min": desgaste,
            "vibracao_mm_s": vib,
            "pressao_bar": pressao,
            "corrente_A": corrente,
            "horas_desde_manutencao": horas_manut,
            "leitura_anomala_sensor": 0,
            "falha": int(tipo != ""),
            "tipo_falha": tipo,
        }
        # ~1 % de picos de sensor que NÃO são falhas
        if rng.random() < 0.01:
            sensor = rng.choice(["vibracao_mm_s", "pressao_bar", "temp_processo_K"])
            leitura[sensor] += {"vibracao_mm_s": 5.0, "pressao_bar": -2.0,
                                "temp_processo_K": 6.0}[sensor]
            leitura["leitura_anomala_sensor"] = 1
        linhas.append(leitura)

        # ----- reparação depois de uma falha -----
        horas_manut += 1
        if tipo:
            horas_manut = 0
        if tipo in ("TWF", "OSF"):
            desgaste, vida = 0.0, _nova_vida_ferramenta(rng)
        if tipo == "BRG":
            indice_brg = 0.0
            inicio_brg = _novo_inicio_rolamento(rng, hora)
            taxa_brg = rng.uniform(1 / 90, 1 / 40)

    df = pd.DataFrame(linhas)
    f = df["falha"].to_numpy()
    # alvo antecipado: a mesma máquina falha numa das 24 leituras seguintes
    df["falha_nas_proximas_24h"] = [int(f[i + 1:i + 25].any()) for i in range(len(f))]
    return df


def gerar_dados(seed=SEED):
    rng = np.random.default_rng(seed)
    dados = pd.concat([gerar_maquina(m, rng) for m in range(1, N_MAQUINAS + 1)],
                      ignore_index=True)
    # ~1 % de valores em falta em três sensores
    for col in ["vibracao_mm_s", "pressao_bar", "corrente_A"]:
        dados.loc[rng.random(len(dados)) < 0.01, col] = np.nan
    cols = ["temp_ar_K", "temp_processo_K", "velocidade_rpm", "binario_Nm",
            "desgaste_ferramenta_min", "vibracao_mm_s", "pressao_bar", "corrente_A"]
    dados[cols] = dados[cols].round(2)
    return dados


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from regras import tabela_regras

    dados = gerar_dados()
    FICHEIRO.parent.mkdir(exist_ok=True)
    with pd.ExcelWriter(FICHEIRO) as xl:
        dados.to_excel(xl, sheet_name="Leituras_Sensores", index=False)
        tabela_regras().to_excel(xl, sheet_name="Conhecimento_Dominio", index=False)
    print(f"{FICHEIRO.name}: {len(dados)} leituras, {dados.falha.sum()} falhas "
          f"({100 * dados.falha.mean():.1f} %)")
    print(dados.loc[dados.falha == 1, "tipo_falha"].value_counts().to_string())
    print(f"falha_nas_proximas_24h: {100 * dados.falha_nas_proximas_24h.mean():.1f} % de positivos")


if __name__ == "__main__":
    main()
