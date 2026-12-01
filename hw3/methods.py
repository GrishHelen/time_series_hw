"""Географическая иерархия, прогнозы и согласование для ДЗ 3."""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# Группируем исходные значения Country по частям света (регионам).
REGIONS = {
    'Европа': ('Austria', 'Belgium', 'Channel Islands', 'Czech Republic',
               'Denmark', 'EIRE', 'European Community', 'Finland', 'France',
               'Germany', 'Greece', 'Iceland', 'Italy', 'Lithuania', 'Malta',
               'Netherlands', 'Norway', 'Poland', 'Portugal', 'Spain',
               'Sweden', 'Switzerland', 'United Kingdom'),
    'Азия': ('Bahrain', 'Cyprus', 'Hong Kong', 'Israel', 'Japan', 'Lebanon',
             'Saudi Arabia', 'Singapore', 'United Arab Emirates'),
    'Америка': ('Brazil', 'Canada', 'USA'),
    'Океания': ('Australia',),
    'Африка': ('RSA',),
    'Регион не указан': ('Unspecified',),
}
REGION_OF = {country: region for region, countries in REGIONS.items() for country in countries}
ROOT_NODE = 'Все'
NEW_COUNTRIES = 'Новые страны'
LEVELS = (ROOT_NODE, 'Части света (регионы)', 'Страны')
MODELS = ('Наивный', 'SES', 'Holt', 'ARIMA', 'Бустинг')
RECONCILERS = ('Bottom-Up', 'Top-Down (история)', 'Top-Down (прогноз)', 'OLS', 'WLS')


def weekly_sales(data):
    """Суммирует продажи по неделям и отдельно возвращает полные недели."""
    data = data.set_index('InvoiceDate')
    total = data['Quantity'].resample('W-SUN').sum().rename(ROOT_NODE)

    def sales_by(field, columns=None):
        amounts = data.groupby([pd.Grouper(freq='W-SUN'), field])['Quantity'].sum()
        return amounts.unstack(fill_value=0).reindex(index=total.index, columns=columns, fill_value=0)

    regions = sales_by('Region', list(REGIONS))
    weekly = pd.concat([total, regions, sales_by('Country')], axis=1)
    first_full_end = data.index.min().normalize() + pd.DateOffset(days=6)
    return weekly, weekly.loc[first_full_end:data.index.max()]


def split_data(weekly_data, horizon, gap):
    """Оставляет последние horizon недель для теста и отделяет их от обучения разрывом."""
    test_start = len(weekly_data) - horizon
    gap_start = test_start - gap
    return (
        weekly_data.iloc[:gap_start],
        weekly_data.iloc[gap_start:test_start],
        weekly_data.iloc[test_start:],
    )


def make_hierarchy(train_countries):
    """Строит таблицу узлов и матрицу S для суммирования продаж по дереву."""
    by_region = {region: [] for region in REGIONS}
    for country in sorted(set(train_countries)):
        by_region[REGION_OF[country]].append(country)

    rows = [(ROOT_NODE, LEVELS[0], None)]
    rows.extend((region, LEVELS[1], ROOT_NODE) for region in REGIONS)
    for region, countries in by_region.items():
        members = ['Unspecified'] if region == REGION_OF['Unspecified'] else [*countries, NEW_COUNTRIES]
        for country in members:
            rows.append((f'{region} / {country}', LEVELS[2], region))
    nodes = pd.DataFrame(rows, columns=['node', 'level', 'parent']).set_index('node')

    # Столбец S содержит единицы у самой страны, ее региона и узла «Все».
    parents = nodes.loc[nodes['level'] == LEVELS[2], 'parent']
    columns = {node: nodes.index.isin([ROOT_NODE, region, node]) for node, region in parents.items()}
    S = pd.DataFrame(columns, index=nodes.index, dtype='int64')
    return nodes, S


def make_panel(weekly_data, S):
    """Возвращает недельные продажи по узлам и соответствие стран этим узлам."""
    upper_nodes = [ROOT_NODE, *REGIONS]
    country_sales = weekly_data.drop(columns=upper_nodes)
    country_node = {}
    for country in country_sales:
        region = REGION_OF[country]
        node = f'{region} / {country}'
        country_node[country] = node if node in S.columns else f'{region} / {NEW_COUNTRIES}'

    by_node = country_sales.T.groupby(country_node).sum().T
    sales = pd.concat([weekly_data[upper_nodes], by_node], axis=1)
    mapping = pd.Series(country_node, name='node').rename_axis('Country')
    return sales.reindex(columns=S.index, fill_value=0), mapping


def balance_errors(values, nodes):
    """Для каждой недели вычитает из значения родителя сумму значений его детей."""
    children_by_parent = nodes.groupby('parent', sort=False).groups
    return pd.DataFrame({
        parent: values[parent] - values[children].sum(axis=1)
        for parent, children in children_by_parent.items()
    })


def boosting_forecast(y, steps):
    """Прогнозирует все горизонты одним бустингом и возвращает одношаговые остатки на train."""
    y = pd.Series(y)
    window = y.rolling(4)
    features = pd.DataFrame({
        'lag_1': y, 'lag_2': y.shift(1), 'lag_4': y.shift(3),
        'mean_4': window.mean(), 'std_4': window.std(),
    })

    # В строке для недели t и горизонта lead цель - продажи недели t + lead.
    leads = range(1, steps + 1)
    examples = [features.assign(lead=lead, target=y.shift(-lead)) for lead in leads]
    X_train = pd.concat(examples, ignore_index=True).dropna()
    y_train = X_train.pop('target')
    model = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=2,
        min_samples_leaf=3, random_state=42,
    ).fit(X_train, y_train)

    future = pd.concat([features.tail(1)] * steps, ignore_index=True).assign(lead=leads)
    one_step = X_train['lead'] == 1
    residuals = y_train.loc[one_step].to_numpy() - model.predict(X_train.loc[one_step])
    return model.predict(future), residuals


def fit_forecast(y, name, steps):
    """Возвращает прогноз одного ряда и дисперсию одношаговых ошибок на обучении."""
    y = np.asarray(y, dtype=float)
    if np.ptp(y) == 0:
        return np.full(steps, y[-1]), 0.0

    scale = max(np.abs(y).mean(), 1.0)
    scaled = y / scale
    if name == 'Наивный':
        forecast, errors = np.full(steps, scaled[-1]), np.diff(scaled)
    elif name == 'Бустинг':
        forecast, errors = boosting_forecast(scaled, steps)
    else:
        if name == 'ARIMA':
            model = ARIMA(scaled, order=(1, 1, 0), trend='n').fit(method_kwargs={'maxiter': 200})
        elif name in ('SES', 'Holt'):
            has_trend = name == 'Holt'
            model = ExponentialSmoothing(
                scaled, trend='add' if has_trend else None, damped_trend=has_trend,
            ).fit(use_brute=False)
        else:
            raise ValueError(f'Неизвестная модель {name}')
        forecast, errors = model.forecast(steps), model.resid[1:]

    return forecast * scale, float(np.var(errors * scale, ddof=1))


def forecast_nodes(train, dates, model_by_node):
    """Строит прогноз от конца train, включая разрыв, и выбирает запрошенные даты."""
    forecast_dates = pd.date_range(train.index[-1], dates[-1], freq='W-SUN')[1:]
    steps = len(forecast_dates)
    predictions, variances = {}, {}
    for node, history in train.items():
        predictions[node], variances[node] = fit_forecast(history, model_by_node[node], steps)
    forecast = pd.DataFrame(predictions, index=forecast_dates)
    return forecast.loc[dates], pd.Series(variances)


def _distribute_forecast(parent, children):
    """Делит прогноз родителя между детьми пропорционально их прогнозам на ту же дату."""
    children = children.astype(float)
    total = children.sum(axis=1, skipna=False)
    total = total.where(total.abs() >= 1e-8)
    shares = children.div(total, axis=0)
    # Если не получается определить, все получают равную часть
    shares.loc[total.isna()] = 1 / len(children.columns)
    return shares.mul(parent, axis=0)


def _least_squares_bottom(base, S, std=1.0):
    """Решает систему S @ продажи_стран = прогнозы_узлов с учетом масштаба ошибок std."""
    matrix = S.to_numpy(dtype=float) / std
    targets = base.to_numpy(dtype=float).T / std
    bottom, *_ = np.linalg.lstsq(matrix, targets, rcond=None)
    return bottom.T


def reconcile(base, train, S, method, variances=None):
    """Получает согласованный прогноз по странам и суммирует его по иерархии."""
    base = base.loc[:, S.index]
    if method == 'Bottom-Up':
        bottom = base[S.columns].to_numpy()
    elif method == 'Top-Down (история)':
        country_totals = train[S.columns].sum()
        shares = country_totals / country_totals.sum()
        bottom = np.outer(base[ROOT_NODE], shares)
    elif method == 'Top-Down (прогноз)':
        regions = _distribute_forecast(base[ROOT_NODE], base[list(REGIONS)])
        countries = base[S.columns].copy()
        for region in REGIONS:
            members = S.columns[S.loc[region] == 1]
            countries[members] = _distribute_forecast(regions[region], base[members])
        bottom = countries.to_numpy()
    elif method == 'OLS':
        bottom = _least_squares_bottom(base, S)
    elif method == 'WLS':
        std = np.sqrt(variances.loc[S.index].clip(lower=1.0))
        bottom = _least_squares_bottom(base, S, std.to_numpy()[:, None])
    else:
        raise ValueError(f'Неизвестный метод согласования {method}')
    all_nodes = bottom @ S.to_numpy().T
    return pd.DataFrame(all_nodes, index=base.index, columns=S.index)


def metrics(actual, forecast):
    """MAE и RMSE в штуках, WAPE в процентах по всем переданным узлам и датам."""
    actual = actual.to_numpy()
    error = forecast.to_numpy() - actual
    absolute_error = np.abs(error)
    total_volume = np.abs(actual).sum()
    return {
        'MAE': absolute_error.mean(),
        'RMSE': np.sqrt(np.mean(error ** 2)),
        'WAPE, %': 100 * absolute_error.sum() / total_volume if total_volume else np.nan,
    }


def metrics_by_group(actual, forecast, groups):
    """Одна строка метрик для каждой группы узлов."""
    scores = {group: metrics(actual[nodes], forecast[nodes]) for group, nodes in groups.items()}
    return pd.DataFrame(scores).T


def metrics_by_level(actual, forecast, nodes):
    """Считает метрики отдельно для общего ряда, регионов и стран."""
    groups = nodes.groupby('level', sort=False).groups
    return metrics_by_group(actual, forecast, groups).rename_axis('Уровень')


def _forecast_profiles(train_sales, dates, nodes, profiles):
    """Собирает исходные прогнозы каждого сочетания моделей на одни и те же даты."""
    predictions, variances = {}, {}
    used_models = {model for models in profiles.values() for model in models}
    for model in sorted(used_models):
        model_by_node = dict.fromkeys(train_sales.columns, model)
        predictions[model], variances[model] = forecast_nodes(train_sales, dates, model_by_node)

    for profile, models in profiles.items():
        by_node = nodes['level'].map(dict(zip(LEVELS, models)))
        base = pd.DataFrame({node: predictions[model][node] for node, model in by_node.items()})
        variance = pd.Series({node: variances[model][node] for node, model in by_node.items()})
        yield profile, base, variance


def validation_windows(train_data, horizon=8, gap=1, n_folds=3):
    """В каждом следующем окне обучение длиннее на horizon недель, длина проверки та же."""
    first_end = len(train_data) - (n_folds - 1) * horizon
    for end in range(first_end, len(train_data) + 1, horizon):
        train, _, validation = split_data(train_data.iloc[:end], horizon, gap)
        yield train, validation


def validate_models(windows, profiles):
    """Оценивает исходные прогнозы и сохраняет их для следующего шага."""
    scores, splits = [], []
    forecasts = {profile: [] for profile in profiles}
    for fold, (train_weeks, eval_weeks, train_countries) in enumerate(windows, start=1):
        nodes, S = make_hierarchy(train_countries)
        train_sales, _ = make_panel(train_weeks, S)
        eval_sales, _ = make_panel(eval_weeks, S)
        splits.append((fold, len(train_weeks), train_weeks.index[-1],
                       eval_weeks.index[0], eval_weeks.index[-1]))

        for profile, base, variance in _forecast_profiles(train_sales, eval_sales.index, nodes, profiles):
            score = metrics_by_level(eval_sales, base, nodes)
            scores.append(score.assign(Окно=fold, Модели=profile))
            forecasts[profile].append((train_sales, eval_sales, nodes, S, base, variance))

    columns = ['Окно', 'Недель train', 'Конец train', 'Начало проверки', 'Конец проверки']
    return pd.concat(scores).reset_index(), pd.DataFrame(splits, columns=columns), forecasts


def validate_reconciliation(fold_forecasts):
    """Сравнивает методы согласования на прогнозах выбранных моделей."""
    scores = []
    for fold, forecasts in enumerate(fold_forecasts, start=1):
        train, actual, nodes, S, base, variance = forecasts
        for method in RECONCILERS:
            adjusted = reconcile(base, train, S, method, variance)
            score = metrics_by_level(actual, adjusted, nodes)
            scores.append(score.assign(Окно=fold, Согласование=method))
    return pd.concat(scores).reset_index()
