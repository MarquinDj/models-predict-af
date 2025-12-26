import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm


def preparar_dados_sarima(df_treino, target_col):
    """
    Prepara série temporal para SARIMA
    """
    serie = df_treino.sort_values('mes').set_index('mes')[target_col]
    return serie

def treinar_sarima(serie):
    """Treina modelo SARIMA"""
    order, seasonal_order = buscar_melhor_ordem(serie)
    model = SARIMAX(
        serie,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    model_fit = model.fit(disp=False)
    return model_fit

def prever_sarima(model_fit, horizonte):
    """Gera previsões mantendo o índice temporal"""
    if model_fit is None:
        raise ValueError("Modelo não foi treinado!")

    forecast_result = model_fit.get_forecast(steps=horizonte)
    previsao_sarima = forecast_result.predicted_mean
    conf_int = forecast_result.conf_int(alpha=0.05)

    previsao_sarima_df = pd.DataFrame({
        'previsao': previsao_sarima.values,
        'lower': conf_int.iloc[:, 0].values,
        'upper': conf_int.iloc[:, 1].values
    })

    return previsao_sarima_df


def buscar_melhor_ordem(serie, seasonal=True, m=12):
    """
    Busca automática usando pmdarima
    """
    model = pm.auto_arima(
        serie,
        start_p=0, max_p=5,
        start_q=0, max_q=5,
        d=None,
        start_P=0, max_P=5,
        start_Q=0, max_Q=5,
        D=None,
        seasonal=seasonal,
        m=m,
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore',
        trace=False,
        information_criterion='aicc',
        n_jobs=-1,
        maxiter=1000,
        test='adf',
        method='lbfgs',
        seasonal_test='ocsb'
    )
    return model.order, model.seasonal_order