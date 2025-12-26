import mysql.connector
import pandas as pd
from dotenv import load_dotenv
import os

load_dotenv()

def obter_ids_cidades_aleatorias(num_cidades, class_koppen):
    """
    Obtém IDs de cidades aleatórias do banco de dados.
    """
    conn = mysql.connector.connect(
        host=os.getenv('DB_HOST'),
        user=os.getenv('DB_USER'),
        password=os.getenv('DB_PASSWORD'),
        database=os.getenv('DB_NAME')
    )

    query = """
        SELECT DISTINCT m.id, m.nome
        FROM municipios m
        WHERE m.class_koppen = %s
        ORDER BY RAND(42)
        LIMIT %s
    """

    df_cidades = pd.read_sql(query, conn, params=(class_koppen, num_cidades,))
    conn.close()

    return df_cidades

def carregar_dados_municipio(municipio_id=None):
    conn = mysql.connector.connect(
        host=os.getenv('DB_HOST'),
        user=os.getenv('DB_USER'),
        password=os.getenv('DB_PASSWORD'),
        database=os.getenv('DB_NAME')
    )
    query = """
        SELECT m.id as municipio_id, m.nome, data, af_total from municipios m
        JOIN dados_meteorologicos dm ON dm.municipio_id = m.id
        JOIN af ON dm.id = af.dado_met_id
        WHERE (%(mid)s IS NULL OR dm.municipio_id = %(mid)s)
        ORDER BY dm.data
    """
    return pd.read_sql(query, conn, params={"mid": municipio_id})
