import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import TimeSeriesSplit
import optuna


def preparar_dados_xgboost(df_mensal, target_col):
    df = df_mensal.copy()
    df = df.sort_values(['municipio_id', 'mes']).reset_index(drop=True)

    df['mes_num'] = df['mes'].dt.month
    df['mes_sin'] = np.sin(2 * np.pi * df['mes_num'] / 12)
    df['mes_cos'] = np.cos(2 * np.pi * df['mes_num'] / 12)
    df['trimestre'] = df['mes'].dt.quarter
    df['semestre'] = (df['mes'].dt.month - 1) // 6 + 1
    df['ano'] = df['mes'].dt.year
    df['tendencia'] = df.groupby('municipio_id').cumcount()

    lags = [1, 2, 3, 6, 9, 12, 18, 24]
    for lag in lags:
        df[f'{target_col}_lag{lag}'] = df.groupby('municipio_id')[target_col].shift(lag)

    for lag in [1, 3, 6, 12]:
        df[f'{target_col}_diff{lag}'] = df.groupby('municipio_id')[target_col].diff(lag)

    janelas = [3, 6, 12, 24]
    for janela in janelas:
        df[f'{target_col}_ma{janela}'] = (
            df.groupby('municipio_id')[target_col]
            .shift(1)
            .rolling(window=janela, min_periods=janela//2)
            .mean()
        )

        df[f'{target_col}_std{janela}'] = (
            df.groupby('municipio_id')[target_col]
            .shift(1)
            .rolling(window=janela, min_periods=janela//2)
            .std()
        )

        df[f'{target_col}_max{janela}'] = (
            df.groupby('municipio_id')[target_col]
            .shift(1)
            .rolling(window=janela, min_periods=janela//2)
            .max()
        )

        df[f'{target_col}_min{janela}'] = (
            df.groupby('municipio_id')[target_col]
            .shift(1)
            .rolling(window=janela, min_periods=janela//2)
            .min()
        )

    df['media_mensal_historica'] = df.groupby(['municipio_id', 'mes_num'])[target_col].transform(
        lambda x: x.shift(1).expanding().mean()
    )

    df[f'{target_col}_volatilidade_12m'] = (
        df.groupby('municipio_id')[target_col]
        .shift(1)
        .rolling(window=12, min_periods=6)
        .std() /
        df.groupby('municipio_id')[target_col]
        .shift(1)
        .rolling(window=12, min_periods=6)
        .mean()
    )

    df[f'{target_col}_aceleracao'] = df.groupby('municipio_id')[f'{target_col}_diff1'].diff(1)

    exclude_cols = [
        'municipio_id', 'mes', 'data', 'nome', 'latitude', 'longitude',
        'temperatura_2m', 'umidade_relativa', 'radiacao_solar', 'indice_uv'
    ]

    feature_cols = [col for col in df.columns if col not in exclude_cols]

    df_features = df.dropna(subset=[f'{target_col}_lag1', f'{target_col}_lag12']).reset_index(drop=True)

    for col in feature_cols:
        if df_features[col].isnull().any():
            df_features[col] = df_features.groupby('municipio_id')[col].ffill()
            df_features[col] = df_features[col].fillna(0)

    return df_features, feature_cols

def objective_multi(trial, X, y):
    params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
            'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 2, 10),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 100, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.01, 100, log=True),
            'gamma': trial.suggest_float('gamma', 0.01, 10, log=True),
            'random_state': 42
    }

    n_splits = min(3, len(X) // 20)
    if n_splits < 2:
        n_splits = 2

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []

    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = MultiOutputRegressor(XGBRegressor(**params))
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        mae = mean_absolute_error(y_val, y_pred)
        scores.append(mae)

    return np.mean(scores)


def treinar_xgboost(df_treino, target_col, horizonte=12):
    df_prep = df_treino.copy()
    df_prep = df_prep.sort_values(['municipio_id', 'mes']).reset_index(drop=True)

    targets = []
    for h in range(1, horizonte + 1):
        df_prep[f'{target_col}_h{h}'] = df_prep.groupby('municipio_id')[target_col].shift(-h)
        targets.append(f'{target_col}_h{h}')

    df_features, feature_cols = preparar_dados_xgboost(df_prep, target_col)

    feature_cols_clean = [col for col in feature_cols if col not in targets]

    df_features = df_features.dropna(subset=targets)

    if len(df_features) < 10:
        raise ValueError("Dados insuficientes para treinamento")

    X = df_features[feature_cols_clean]
    y = df_features[targets]

    study = optuna.create_study(direction='minimize', study_name='xgboost_multioutput_optimization')
    study.optimize(
        lambda trial: objective_multi(trial, X, y),
        n_trials=20,
        show_progress_bar=True
    )

    best_params = study.best_params
    best_params['random_state'] = 42
    best_params['n_jobs'] = -1
    best_params['verbosity'] = 0

    model = MultiOutputRegressor(XGBRegressor(**best_params))
    model.fit(X, y)

    return model, feature_cols_clean, X, y


def prever_xgboost(model, df_treino, target_col, feature_cols, meses_horizonte=12):
    df_features, _ = preparar_dados_xgboost(df_treino, target_col)

    X_base = df_features.iloc[[-1]][feature_cols]
    X_base = X_base.ffill(axis=1).bfill(axis=1).fillna(0)

    previsoes = model.predict(X_base)[0]

    return previsoes[:meses_horizonte]