import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import optuna


def preparar_dados_prophet(df, target_col):
    """
    Prepara dados para Prophet (necessita formato específico: ds, y)
    """
    df_prophet = pd.DataFrame({
        'ds': df['mes'].dt.to_timestamp(),
        'y': df[target_col].values
    })
    df_prophet = df_prophet.sort_values('ds').reset_index(drop=True)
    return df_prophet


def objective_prophet(trial, df_prophet):
    """
    Função objetivo para otimização do Prophet com Optuna.
    """
    params = {
        'changepoint_prior_scale': trial.suggest_float('changepoint_prior_scale', 0.001, 0.5, log=True),
        'seasonality_prior_scale': trial.suggest_float('seasonality_prior_scale', 0.01, 10.0, log=True),
        'seasonality_mode': trial.suggest_categorical('seasonality_mode', ['additive', 'multiplicative']),
        'changepoint_range': trial.suggest_float('changepoint_range', 0.8, 0.95),
        'holidays_prior_scale': trial.suggest_float('holidays_prior_scale', 0.01, 10.0, log=True),
        'yearly_seasonality': trial.suggest_categorical('yearly_seasonality', [True, False, 10, 20]),
        'weekly_seasonality': False,
        'daily_seasonality': False,
    }

    n_splits = 5
    total_rows = len(df_prophet)
    test_size = total_rows // (n_splits + 1)

    scores = []

    for i in range(1, n_splits + 1):
        train_size = test_size * i
        val_size = test_size

        df_train = df_prophet.iloc[:train_size].copy()
        df_val = df_prophet.iloc[train_size:train_size + val_size].copy()

        if len(df_train) < 2 or len(df_val) < 1:
            continue

        model = Prophet(**params)
        model.fit(df_train)

        future = model.make_future_dataframe(periods=len(df_val), freq='MS')
        forecast = model.predict(future)

        y_pred = forecast.tail(len(df_val))['yhat'].values
        y_true = df_val['y'].values
        mae = mean_absolute_error(y_true, y_pred)
        scores.append(mae)

    if len(scores) == 0:
        return float('inf')

    return np.mean(scores)


def treinar_prophet(df_prophet, n_trials=1000):
    """
    Treina modelo Prophet com otimização de hiperparâmetros usando Optuna.
    """
    study = optuna.create_study(
        direction='minimize',
        study_name='prophet_optimization'
    )

    study.optimize(
        lambda trial: objective_prophet(trial, df_prophet),
        n_trials=n_trials,
        show_progress_bar=False
    )

    best_params = study.best_params

    model = Prophet(**best_params, weekly_seasonality=False, daily_seasonality=False)
    model.fit(df_prophet)

    return model


def prever_prophet(model, meses_horizonte):
    """
    Gera previsões para horizonte futuro
    """
    future = model.make_future_dataframe(periods=meses_horizonte, freq='MS')
    forecast = model.predict(future)

    return forecast.tail(meses_horizonte)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
