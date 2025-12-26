import pandas as pd

def preparar_dados(df_mensal, data_corte_treino):
    """
    Carrega e prepara dados para treinamento e teste
    """

    print(f"  Período: {df_mensal['data'].min()} até {df_mensal['data'].max()}")
    df_mensal['mes'] = pd.to_datetime(df_mensal['data']).dt.to_period('M')
    print(f"Dados mensais: {len(df_mensal)} registros")

    data_corte = pd.to_datetime(data_corte_treino).to_period('M')
    df_treino = df_mensal[df_mensal['mes'] < data_corte].copy()
    df_teste = df_mensal[df_mensal['mes'] >= data_corte].copy()

    print(f"Dados de treino: {len(df_treino)} registros")
    print(f"Período: {df_treino['mes'].min()} até {df_treino['mes'].max()}")
    print(f"Dados de teste: {len(df_teste)} registros")
    print(f"Período: {df_teste['mes'].min()} até {df_teste['mes'].max()}")

    return df_mensal, df_treino, df_teste