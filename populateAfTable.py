#%%

import os
from dbConnect.dbFunctions import carregar_dados_municipio
import pandas as pd
from utils import preparar_dados
from models.functions.sarimaFunc import preparar_dados_sarima, treinar_sarima, prever_sarima
import mysql.connector
from datetime import datetime
import time

TARGETS = ['af_total']
HORIZONTE = 12
DATA_TREINO_ATE = '2025-07-01'

# Conexão
conn = mysql.connector.connect(
    host=os.getenv('DB_HOST'),
    user=os.getenv('DB_USER'),
    password=os.getenv('DB_PASSWORD'),
    database=os.getenv('DB_NAME')
)
cursor = conn.cursor()

query_insert = """
INSERT INTO af_previsto (municipio_id, data, af_total, lim_inf, lim_sup)
VALUES (%s, %s, %s, %s, %s)
"""

resultados = []
erros = []
inicio = time.time()

for municipio_id in range(1, 185):
    try:
        print(f"[{municipio_id}/184] Processando município {municipio_id}...", end=" ")
        
        df_municipios = carregar_dados_municipio(municipio_id)
        
        if df_municipios.empty or len(df_municipios) < 24:
            print("⚠ Dados insuficientes")
            erros.append({'municipio_id': municipio_id, 'erro': 'Dados insuficientes'})
            continue
        
        df_mensal, df_treino, df_teste = preparar_dados(df_municipios, DATA_TREINO_ATE)
        serie_treino = preparar_dados_sarima(df_treino, TARGETS[0])
        model = treinar_sarima(serie_treino)
        df_previsto = prever_sarima(model, HORIZONTE)
        
        # GERAR AS DATAS DE PREVISÃO
        # Pegar a última data do treino e adicionar meses
        ultima_data_treino = pd.to_datetime(df_treino['data'].max())
        datas_previsao = pd.date_range(
            start=ultima_data_treino + pd.DateOffset(months=1),
            periods=HORIZONTE,
            freq='MS'  # Month Start
        )
        
        # Preparar dados para inserção
        dados_insercao = []
        for i, data in enumerate(datas_previsao):
            dados_insercao.append((
                municipio_id,
                data.strftime('%Y-%m-%d'),  # Formato para MySQL
                float(df_previsto.iloc[i]['previsao']),
                float(df_previsto.iloc[i]['lower']),
                float(df_previsto.iloc[i]['upper'])
            ))
        
        # Inserir no banco
        cursor.executemany(query_insert, dados_insercao)
        conn.commit()
        
        print(f"✓ {len(dados_insercao)} previsões inseridas")
        resultados.append({'municipio_id': municipio_id, 'registros': len(dados_insercao)})
        
        # Checkpoint a cada 10 municípios
        if municipio_id % 10 == 0:
            tempo_decorrido = time.time() - inicio
            tempo_por_municipio = tempo_decorrido / municipio_id
            tempo_restante = tempo_por_municipio * (184 - municipio_id)
            print(f"  → Checkpoint: {municipio_id}/184 | Tempo restante: {tempo_restante/60:.1f}min")
        
    except Exception as e:
        print(f"✗ Erro: {str(e)}")
        erros.append({'municipio_id': municipio_id, 'erro': str(e)})
        conn.rollback()

cursor.close()
conn.close()

# Resumo final
tempo_total = time.time() - inicio
print("\n" + "="*60)
print(f"RESUMO FINAL")
print("="*60)
print(f"Municípios processados com sucesso: {len(resultados)}")
print(f"Municípios com erro: {len(erros)}")
print(f"Total de previsões inseridas: {sum([r['registros'] for r in resultados])}")
print(f"Tempo total: {tempo_total/60:.1f} minutos")

if erros:
    print("\nMunicípios com erro:")
    for erro in erros[:10]:  # Mostrar apenas os 10 primeiros
        print(f"  - Município {erro['municipio_id']}: {erro['erro']}")
    if len(erros) > 10:
        print(f"  ... e mais {len(erros)-10} erros")

# Salvar log
df_log_erros = pd.DataFrame(erros) if erros else pd.DataFrame()
df_log_sucesso = pd.DataFrame(resultados) if resultados else pd.DataFrame()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
if not df_log_erros.empty:
    df_log_erros.to_csv(f'log_erros_{timestamp}.csv', index=False)
if not df_log_sucesso.empty:
    df_log_sucesso.to_csv(f'log_sucesso_{timestamp}.csv', index=False)
