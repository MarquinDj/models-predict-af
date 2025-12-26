#%%

import pandas as pd
from graphsMult import plotar_metrica_individual, gerar_todos_graficos

df_as = pd.read_csv('As.csv')
df_aw = pd.read_csv('Aw.csv')
df_bsh = pd.read_csv('BSh.csv')
df_cfa = pd.read_csv('Cfa.csv')
TARGETS = ['af_total']

gerar_todos_graficos(
    df_as, df_aw, df_bsh, df_cfa, targets=TARGETS)