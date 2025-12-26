#%%

import pandas as pd
from dbConnect.dbFunctions import carregar_dados_municipio, obter_ids_cidades_aleatorias
from utils import preparar_dados
import traceback
import os
from pathlib import Path
from graphsMult import (
    treinar_avaliar_todos_modelos,
    plotar_comparacao_completa_com_ic,
    gerar_tabela_comparativa_geral,
    gerar_todos_graficos
)

TARGETS = ['af_total']
HORIZONTE = 12
DATA_TREINO_ATE = '2024-07-01'
CONFIGURACAO_CLASSES = {
    'AS': 2,
    'Aw': 2,
    'BSh': 2,
    'Cfa': 2
}
PASTA_RESULTADOS = 'resultados_classes'

def criar_diretorios():
    """Cria estrutura de diretórios para salvar resultados."""
    Path(PASTA_RESULTADOS).mkdir(exist_ok=True)
    for classe in CONFIGURACAO_CLASSES.keys():
        Path(f"{PASTA_RESULTADOS}/{classe}").mkdir(exist_ok=True)

def processar_cidade(cidade_id, cidade_nome, classe_koppen, targets, horizonte):
    """
    Processa uma cidade individual: carrega dados, treina modelos e retorna resultados.

    """
    try:
        df_dados = carregar_dados_municipio(cidade_id)

        if df_dados.empty:
            print(f"Sem dados para cidade {cidade_nome}")
            return None, None

        df_mensal, df_treino, df_teste = preparar_dados(df_dados, DATA_TREINO_ATE)

        resultados = treinar_avaliar_todos_modelos(df_treino, df_teste, targets, horizonte)

        tabela = gerar_tabela_comparativa_geral(resultados, targets)

        tabela['Cidade'] = cidade_nome
        tabela['Cidade_ID'] = cidade_id
        tabela['Classe_Koppen'] = classe_koppen

        arquivo_grafico = plotar_comparacao_completa_com_ic(
            resultados, df_treino, df_teste, targets, cidade_nome
        )


        return resultados, tabela

    except Exception as e:
        traceback.print_exc()
        return None, None


def processar_classe_climatica(classe_koppen, num_cidades, targets, horizonte):
    """
    Processa todas as cidades de uma classe climática específica.
    """

    df_cidades = obter_ids_cidades_aleatorias(num_cidades, classe_koppen)

    if df_cidades.empty:
        print(f"Nenhuma cidade encontrada para classe {classe_koppen}")
        return pd.DataFrame()

    print(f"\nCidades selecionadas para classe {classe_koppen}:")
    for idx, row in df_cidades.iterrows():
        print(f"  - {row['nome']} (ID: {row['id']})")

    tabelas_classe = []

    for idx, row in df_cidades.iterrows():
        cidade_id = int(row['id'])
        cidade_nome = str(row['nome'])

        resultados, tabela = processar_cidade(
            cidade_id, cidade_nome, classe_koppen, targets, horizonte
        )

        if tabela is not None and not tabela.empty:
            nome_arquivo_cidade = f"{PASTA_RESULTADOS}/{classe_koppen}/cidade_{cidade_id}_{cidade_nome.replace(' ', '_')}.csv"
            tabela.to_csv(nome_arquivo_cidade, index=False, encoding='utf-8-sig')
            tabelas_classe.append(tabela)

    if tabelas_classe:
        df_classe_consolidado = pd.concat(tabelas_classe, ignore_index=True)

        nome_arquivo_classe = f"{PASTA_RESULTADOS}/classe_{classe_koppen}_consolidado.csv"
        df_classe_consolidado.to_csv(nome_arquivo_classe, index=False, encoding='utf-8-sig')

        return df_classe_consolidado

    return pd.DataFrame()


def gerar_graficos_comparativos(df_as, df_aw, df_bsh, df_cfa, targets):
    """
    Gera gráficos comparativos entre classes climáticas.
    """
    if all(not df.empty for df in [df_as, df_aw, df_bsh, df_cfa]):
        gerar_todos_graficos(df_as, df_aw, df_bsh, df_cfa, targets)

    else:
        print("Erros dos dados das classes")


def gerar_resumo_final(resultados_classes):
    """
    Gera um resumo estatístico final de todos os resultados.
    """

    for classe, df in resultados_classes.items():
        if not df.empty:
            resumo = df.groupby('Modelo')[['MAE', 'RMSE', 'R2', 'Skill_Score']].mean()
            print(resumo.to_string())

def main():
    """Função principal de execução."""

    criar_diretorios()

    resultados_classes = {}

    for classe_koppen, num_cidades in CONFIGURACAO_CLASSES.items():
        df_classe = processar_classe_climatica(
            classe_koppen, num_cidades, TARGETS, HORIZONTE
        )
        resultados_classes[classe_koppen] = df_classe

    df_as = resultados_classes.get('AS', pd.DataFrame())
    df_aw = resultados_classes.get('Aw', pd.DataFrame())
    df_bsh = resultados_classes.get('BSh', pd.DataFrame())
    df_cfa = resultados_classes.get('Cfa', pd.DataFrame())

    gerar_graficos_comparativos(df_as, df_aw, df_bsh, df_cfa, TARGETS)

    gerar_resumo_final(resultados_classes)


if __name__ == "__main__":
    main()