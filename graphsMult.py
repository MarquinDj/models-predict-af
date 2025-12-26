import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calcular_baseline_persistencia(df_treino, df_teste, target_col, horizonte):
    """
    Calcula MAE do baseline usando naive sazonal
    """
    df_treino_sorted = df_treino.sort_values('mes').copy()
    df_teste_sorted = df_teste.sort_values('mes').copy()

    y_true = df_teste_sorted[target_col].values[:horizonte]

    y_pred_baseline = []

    for i in range(min(horizonte, len(df_teste_sorted))):
        mes_teste = df_teste_sorted['mes'].iloc[i]

        if hasattr(mes_teste, 'to_timestamp'):
            mes_teste_anterior = (mes_teste.to_timestamp() - pd.DateOffset(months=12)).to_period('M')
        else:
            mes_teste_anterior = (pd.to_datetime(mes_teste) - pd.DateOffset(months=12)).to_period('M')

        valores_mesmo_mes = df_treino_sorted[df_treino_sorted['mes'] == mes_teste_anterior][target_col]

        if len(valores_mesmo_mes) > 0:

            y_pred_baseline.append(valores_mesmo_mes.iloc[-1])
        else:

            y_pred_baseline.append(df_treino_sorted[target_col].iloc[-1])

    y_pred_baseline = np.array(y_pred_baseline)
    mae_baseline = mean_absolute_error(y_true[:len(y_pred_baseline)], y_pred_baseline)

    return mae_baseline


def calcular_skill_score(mae_modelo, mae_baseline):
    """Calcula MAE Skill Score: SS = 1 - (MAE_modelo / MAE_baseline)"""
    return 1 - (mae_modelo / mae_baseline)


def avaliar_previsoes_generica(previsoes, df_treino, df_teste, target_col, meses_horizonte):
    y_true = df_teste.sort_values('mes')[target_col].values[:meses_horizonte]

    if isinstance(previsoes, pd.DataFrame):
        if 'previsao' in previsoes.columns:
            y_pred = previsoes['previsao'].values[:meses_horizonte]
        else:
            y_pred = previsoes.iloc[:, 0].values[:meses_horizonte]
    elif isinstance(previsoes, pd.Series):
        y_pred = previsoes.values[:meses_horizonte]
    else:
        y_pred = np.array(previsoes).flatten()[:meses_horizonte]

    min_len = min(len(y_true), len(y_pred))
    if min_len == 0:
        return None, None

    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    mae = mean_absolute_error(y_true, y_pred)
    mae_baseline = calcular_baseline_persistencia(df_treino, df_teste, target_col, meses_horizonte)
    skill_score = calcular_skill_score(mae, mae_baseline)

    metricas = {
        'MAE': mae,
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred),
        'MAPE': np.mean(np.abs((y_true - y_pred) / y_true)) * 100 if np.all(y_true != 0) else np.nan,
        'Skill_Score': skill_score,
        'MAE_Baseline': mae_baseline
    }

    return metricas, y_pred


def treinar_avaliar_todos_modelos(df_treino, df_teste, targets, horizonte=12):
    """
    Treina e avalia todos os modelos, retornando também intervalos de confiança quando disponíveis.
    """
    from models.functions.sarimaFunc import preparar_dados_sarima, treinar_sarima, prever_sarima
    from models.functions.prophetFunc import preparar_dados_prophet, treinar_prophet, prever_prophet
    from models.functions.XGBFunc import treinar_xgboost, prever_xgboost

    resultados = {}

    for target in targets:
        print(f"\n{'='*80}")
        print(f"Processando target: {target}")
        print(f"{'='*80}")

        resultados[target] = {}

        print(f"\n[1/3] Treinando SARIMA para {target}...")
        try:
            serie_treino = preparar_dados_sarima(df_treino, target)
            modelo_sarima = treinar_sarima(serie_treino)

            forecast_result = modelo_sarima.get_forecast(steps=horizonte)
            previsao_sarima = forecast_result.predicted_mean
            conf_int = forecast_result.conf_int(alpha=0.05)

            previsao_sarima_df = pd.DataFrame({
                'previsao': previsao_sarima.values,
                'lower': conf_int.iloc[:, 0].values,
                'upper': conf_int.iloc[:, 1].values
            })

            metricas_sarima, previsao_sarima_array = avaliar_previsoes_generica(
                previsao_sarima_df, df_treino, df_teste, target, horizonte
            )

            resultados[target]['SARIMA'] = {
                'previsoes': previsao_sarima_array,
                'metricas': metricas_sarima,
                'lower': previsao_sarima_df['lower'].values,
                'upper': previsao_sarima_df['upper'].values
            }
        except Exception as e:
            print(f"SARIMA ERRO: {str(e)}")
            import traceback
            traceback.print_exc()
            resultados[target]['SARIMA'] = None

        print(f"\n[2/3] Treinando Prophet para {target}...")
        try:
            prophet_treino = preparar_dados_prophet(df_treino, target)
            modelo_prophet = treinar_prophet(prophet_treino, n_trials=50)
            previsao_prophet_df = prever_prophet(modelo_prophet, horizonte)

            metricas_prophet, previsao_prophet = avaliar_previsoes_generica(
                previsao_prophet_df['yhat'].values, df_treino, df_teste, target, horizonte
            )

            resultados[target]['Prophet'] = {
                'previsoes': previsao_prophet,
                'metricas': metricas_prophet,
                'lower': previsao_prophet_df['yhat_lower'].values,
                'upper': previsao_prophet_df['yhat_upper'].values
            }
        except Exception as e:
            print(f"Prophet ERRO: {str(e)}")
            import traceback
            traceback.print_exc()
            resultados[target]['Prophet'] = None

        print(f"\n[3/3] Treinando XGBoost para {target}...")
        try:
            modelo_xgb, feature_cols, X_train, y_train = treinar_xgboost(df_treino, target, horizonte)
            previsao_xgb_array = prever_xgboost(modelo_xgb, df_treino, target, feature_cols, horizonte)

            metricas_xgb, previsao_xgb = avaliar_previsoes_generica(
                previsao_xgb_array, df_treino, df_teste, target, horizonte
            )

            y_pred_train = modelo_xgb.predict(X_train)

            residuos = y_train.iloc[:, 0].values - y_pred_train[:, 0]
            std_residuos = np.std(residuos)

            lower_xgb = previsao_xgb - 1.96 * std_residuos
            upper_xgb = previsao_xgb + 1.96 * std_residuos

            resultados[target]['XGBoost'] = {
                'previsoes': previsao_xgb,
                'metricas': metricas_xgb,
                'lower': lower_xgb,
                'upper': upper_xgb
            }
        except Exception as e:
            print(f"XGBoost ERRO: {str(e)}")
            import traceback
            traceback.print_exc()
            resultados[target]['XGBoost'] = None

        y_true = df_teste.sort_values('mes')[target].values[:horizonte]
        resultados[target]['valores_reais'] = y_true

    return resultados


def plotar_comparacao_completa_com_ic(resultados, df_treino, df_teste, targets, cidade_nome=""):
    """
    Versão adaptada com intervalos de confiança nos gráficos.
    """
    modelos = ['SARIMA', 'Prophet', 'XGBoost']

    cores_modelos = {
        'SARIMA': '#E74C3C',
        'Prophet': '#3498DB',
        'XGBoost': '#2ECC71'
    }

    marcadores = {
        'SARIMA': 's',
        'Prophet': 'o',
        'XGBoost': '^'
    }

    plt.style.use('seaborn-v0_8-darkgrid')
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = '#F8F9FA'

    fig = plt.figure(figsize=(24, 6 * len(targets)))
    
    titulo_cidade = f" - {cidade_nome}" if cidade_nome else ""

    for idx, target in enumerate(targets):
        dados_target = resultados[target]
        valores_reais = dados_target['valores_reais']

        teste_mes = pd.to_datetime(df_teste.sort_values('mes')['mes'].astype(str))[:len(valores_reais)]

        ax1 = plt.subplot(len(targets), 3, idx * 3 + 1)


        ax1.plot(teste_mes, valores_reais, 
                 label='Valores Reais (Teste)', 
                 color='#000000',
                 linewidth=3.5, 
                 marker='o', 
                 markersize=10, 
                 markerfacecolor='#FFD700',
                 markeredgecolor='#000000',
                 markeredgewidth=2,
                 zorder=10)

        for modelo in modelos:
            if dados_target.get(modelo) and dados_target[modelo] is not None:
                previsoes = dados_target[modelo]['previsoes']
                lower = dados_target[modelo].get('lower')
                upper = dados_target[modelo].get('upper')

                if previsoes is not None and len(previsoes) > 0:

                    ax1.plot(
                        teste_mes[:len(previsoes)],
                        previsoes,
                        label=f'{modelo}',
                        color=cores_modelos[modelo],
                        linewidth=3,
                        marker=marcadores[modelo],
                        markersize=8,
                        linestyle='--',
                        alpha=0.9,
                        markeredgecolor='white',
                        markeredgewidth=1.5
                    )

                    if lower is not None and upper is not None:
                        ax1.fill_between(
                            teste_mes[:len(previsoes)],
                            lower[:len(previsoes)],
                            upper[:len(previsoes)],
                            color=cores_modelos[modelo],
                            alpha=0.2,
                            label=f'{modelo} IC 95%'
                        )

        ax1.set_title(f'{target} - Período de Validação (12 meses){titulo_cidade}',
                      fontsize=15,
                      fontweight='bold',
                      color='#2C3E50',
                      pad=15)
        ax1.set_xlabel('Mês de Previsão', fontsize=12, fontweight='bold', color='#34495E')
        ax1.set_ylabel('Valor', fontsize=12, fontweight='bold', color='#34495E')
        ax1.legend(fontsize=9,
                   loc='best',
                   frameon=True,
                   fancybox=True,
                   shadow=True,
                   framealpha=0.95)
        ax1.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
        ax1.tick_params(axis='x', rotation=45, labelsize=10)
        ax1.tick_params(axis='y', labelsize=10)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # GRÁFICO 2: Skill Score
        ax2 = plt.subplot(len(targets), 3, idx * 3 + 2)
        skill_scores = []
        modelos_disponiveis = []

        for modelo in modelos:
            if dados_target.get(modelo) and dados_target[modelo] is not None:
                metricas = dados_target[modelo]['metricas']
                if metricas is not None:
                    skill_scores.append(metricas['Skill_Score'])
                    modelos_disponiveis.append(modelo)

        if len(modelos_disponiveis) > 0:
            x = np.arange(len(modelos_disponiveis))
            cores = [cores_modelos[m] for m in modelos_disponiveis]
            
            bars = ax2.bar(x, skill_scores,
                           color=cores,
                           alpha=0.85,
                           edgecolor='#2C3E50',
                           linewidth=2.5,
                           width=0.6)

            ax2.axhline(y=0,
                        color='#C0392B',
                        linestyle='--',
                        linewidth=3,
                        label='Baseline (SS=0)',
                        alpha=0.8)
            
            ax2.set_title(f'{target} - Skill Score MAE{titulo_cidade}',
                          fontsize=15,
                          fontweight='bold',
                          color='#2C3E50',
                          pad=15)
            ax2.set_ylabel('Skill Score', fontsize=12, fontweight='bold', color='#34495E')
            ax2.set_xticks(x)
            ax2.set_xticklabels(modelos_disponiveis, fontsize=11, fontweight='bold')
            ax2.legend(fontsize=11,
                       loc='best',
                       frameon=True,
                       fancybox=True,
                       shadow=True,
                       framealpha=0.95)
            ax2.grid(True, alpha=0.4, axis='y', linestyle='--', linewidth=0.8)
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)

            for i, (bar, ss) in enumerate(zip(bars, skill_scores)):
                height = bar.get_height()
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f'{ss:.3f}',
                    ha='center',
                    va='bottom' if ss >= 0 else 'top',
                    fontsize=11,
                    fontweight='bold',
                    color='#2C3E50',
                    bbox=dict(boxstyle='round,pad=0.3', 
                              facecolor='white', 
                              edgecolor='gray',
                              alpha=0.8)
                )

        # GRÁFICO 3: Métricas por Modelo
        ax3 = plt.subplot(len(targets), 3, idx * 3 + 3)
        metricas_comparacao = {'MAE': [], 'RMSE': [], 'R2': []}

        for modelo in modelos:
            if dados_target.get(modelo) and dados_target[modelo] is not None:
                metricas = dados_target[modelo]['metricas']
                if metricas is not None:
                    metricas_comparacao['MAE'].append(metricas['MAE'])
                    metricas_comparacao['RMSE'].append(metricas['RMSE'])
                    metricas_comparacao['R2'].append(metricas['R2'])

        if len(modelos_disponiveis) > 0:
            x = np.arange(len(modelos_disponiveis))
            width = 0.25

            bars1 = ax3.bar(x - width, metricas_comparacao['MAE'],
                            width,
                            label='MAE',
                            color='#E67E22',
                            alpha=0.85,
                            edgecolor='#2C3E50',
                            linewidth=1.5)

            bars2 = ax3.bar(x, metricas_comparacao['RMSE'],
                            width,
                            label='RMSE',
                            color='#9B59B6',
                            alpha=0.85,
                            edgecolor='#2C3E50',
                            linewidth=1.5)

            bars3 = ax3.bar(x + width, metricas_comparacao['R2'],
                            width,
                            label='R²',
                            color='#1ABC9C',
                            alpha=0.85,
                            edgecolor='#2C3E50',
                            linewidth=1.5)

            ax3.set_title(f'{target} - Métricas por Modelo{titulo_cidade}',
                          fontsize=15,
                          fontweight='bold',
                          color='#2C3E50',
                          pad=15)
            ax3.set_ylabel('Valor', fontsize=12, fontweight='bold', color='#34495E')
            ax3.set_xticks(x)
            ax3.set_xticklabels(modelos_disponiveis, fontsize=11, fontweight='bold')
            ax3.legend(fontsize=11,
                       loc='best',
                       frameon=True,
                       fancybox=True,
                       shadow=True,
                       framealpha=0.95)
            ax3.grid(True, alpha=0.4, axis='y', linestyle='--', linewidth=0.8)
            ax3.spines['top'].set_visible(False)
            ax3.spines['right'].set_visible(False)

            for bars in [bars1, bars2, bars3]:
                for bar in bars:
                    height = bar.get_height()
                    ax3.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        height,
                        f'{height:.3f}',
                        ha='center',
                        va='bottom',
                        fontsize=9,
                        fontweight='bold',
                        color='#2C3E50'
                    )

    plt.tight_layout(pad=3.0)

    nome_arquivo = f'comparacao_completa_{cidade_nome.replace(" ", "_")}.png' if cidade_nome else 'comparacao_completa_todos_modelos.png'
    plt.savefig(nome_arquivo, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return nome_arquivo


def gerar_tabela_comparativa_geral(resultados, targets):
    dados_tabela = []

    for target in targets:
        for modelo in ['SARIMA', 'Prophet', 'XGBoost']:
            if resultados[target].get(modelo) and resultados[target][modelo] is not None:
                metricas = resultados[target][modelo]['metricas']
                if metricas is not None:
                    dados_tabela.append({
                        'Target': target,
                        'Modelo': modelo,
                        'MAE': metricas['MAE'],
                        'RMSE': metricas['RMSE'],
                        'R2': metricas['R2'],
                        'MAPE': metricas['MAPE'],
                        'Skill_Score': metricas['Skill_Score'],
                        'MAE_Baseline': metricas['MAE_Baseline']
                    })

    df_comparativo = pd.DataFrame(dados_tabela)

    print(df_comparativo.to_string(index=False))

    return df_comparativo

def plotar_metrica_individual(df_as, df_aw, df_bsh, df_cfa, metrica, targets):
    """
    Gera um gráfico individual para uma métrica específica,
    comparando modelos e classes climáticas.
    """
    modelos = ['SARIMA', 'Prophet', 'XGBoost']
    classes = ['AS', 'AW', 'BSh', 'CFA']

    cores_classes = {
        'AS': '#E74C3C',
        'AW': '#3498DB',
        'BSh': '#F39C12',
        'CFA': '#27AE60'
    }

    dfs_dict = {
        'AS': df_as,
        'AW': df_aw,
        'BSh': df_bsh,
        'CFA': df_cfa
    }

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['font.size'] = 20
    plt.rcParams['axes.labelsize'] = 20
    plt.rcParams['axes.titlesize'] = 24
    plt.rcParams['legend.fontsize'] = 18
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['ytick.labelsize'] = 16
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['axes.edgecolor'] = '#2C3E50'
    plt.rcParams['axes.linewidth'] = 2.5
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['lines.linewidth'] = 2.5

    fig, ax = plt.subplots(figsize=(20, 10))

    titulos = {
        'Skill_Score': 'Skill Score Médio por Modelo e Classe Climática',
        'MAE': 'MAE Médio por Modelo e Classe Climática',
        'RMSE': 'RMSE Médio por Modelo e Classe Climática',
        'R2': 'R² Médio por Modelo e Classe Climática'
    }

    ax.set_title(titulos[metrica], fontsize=26, fontweight='bold',
                color='#2C3E50', pad=20)

    dados_plot = []
    for classe, df in dfs_dict.items():
        for target in targets:
            df_target = df[df['Target'] == target]

            for modelo in modelos:
                df_modelo = df_target[df_target['Modelo'] == modelo]

                if len(df_modelo) > 0:
                    valor_medio = df_modelo[metrica].mean()
                    dados_plot.append({
                        'Classe': classe,
                        'Modelo': modelo,
                        'Valor': valor_medio
                    })

    df_plot = pd.DataFrame(dados_plot)

    df_agrupado = df_plot.groupby(['Modelo', 'Classe'])['Valor'].mean().reset_index()

    x = np.arange(len(modelos))
    width = 0.2

    for i, classe in enumerate(classes):
        df_classe = df_agrupado[df_agrupado['Classe'] == classe]
        valores = [df_classe[df_classe['Modelo'] == m]['Valor'].values[0]
                  if len(df_classe[df_classe['Modelo'] == m]) > 0 else 0
                  for m in modelos]

        bars = ax.bar(x + i * width, valores, width,
                     label=f'Classe {classe}',
                     color=cores_classes[classe],
                     alpha=0.9,
                     edgecolor='#2C3E50',
                     linewidth=2)

        for bar, val in zip(bars, valores):
            height = bar.get_height()

            if metrica == 'Skill_Score' and val < 0:
                va_position = 'top'
                y_offset = -0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0])
            else:
                va_position = 'bottom'
                y_offset = 0.015 * (ax.get_ylim()[1] - ax.get_ylim()[0])

            ax.text(bar.get_x() + bar.get_width() / 2.0,
                   height + y_offset,
                   f'{val:.3f}',
                   ha='center',
                   va=va_position,
                   fontsize=16,
                   fontweight='bold',
                   color='#2C3E50',
                   bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='white',
                            edgecolor='#2C3E50',
                            linewidth=1.5,
                            alpha=0.85))

    ax.set_ylabel(f'{metrica.replace("_", " ")} Médio', fontsize=20,
                 fontweight='bold', color='#2C3E50', labelpad=12)
    ax.set_xlabel('Modelo', fontsize=20, fontweight='bold',
                 color='#2C3E50', labelpad=12)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(modelos, fontsize=18, fontweight='bold')

    ax.legend(fontsize=17, loc='best', frameon=True,
             fancybox=False, shadow=False,
             framealpha=0.95, edgecolor='#2C3E50',
             borderpad=1.0, labelspacing=0.7,
             handlelength=2.5, handleheight=1.2,
             ncol=2)

    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=1.2)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2.5)
    ax.spines['bottom'].set_linewidth(2.5)

    if metrica == 'Skill_Score':
        ax.axhline(y=0, color='#C0392B', linestyle='--',
                  linewidth=2.5, alpha=0.75, zorder=1)
        ax.text(len(modelos) - 0.5, 0.02, 'Baseline (SS=0)',
               fontsize=15, color='#C0392B',
               verticalalignment='bottom',
               bbox=dict(boxstyle='round,pad=0.5',
                        facecolor='white',
                        edgecolor='#C0392B',
                        linewidth=2.0,
                        alpha=0.85))

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    ax.set_ylim(y_min - 0.05 * y_range, y_max + 0.22 * y_range)

    ax.tick_params(axis='both', which='major', width=2.5, length=9)

    plt.tight_layout(pad=2)

    nome_arquivo = f'comparacao_{metrica.lower()}_por_classe.png'
    plt.savefig(nome_arquivo, dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()

    return nome_arquivo


def gerar_todos_graficos(df_as, df_aw, df_bsh, df_cfa, targets=['af_total']):
    """
    Gera os 4 gráficos separados (um para cada métrica).

    """
    metricas = ['Skill_Score', 'MAE', 'RMSE', 'R2']
    arquivos_gerados = []


    for metrica in metricas:
        arquivo = plotar_metrica_individual(df_as, df_aw, df_bsh, df_cfa,
                                           metrica, targets)
        arquivos_gerados.append(arquivo)

    for arq in arquivos_gerados:
        print(f"  - {arq}")

    return arquivos_gerados
