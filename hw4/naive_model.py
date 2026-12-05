import pandas as pd


def fit_seasonal_naive(train, horizon, season_length, quantiles, min_pairs=28):
    error_quantiles = {}
    for lag in range(season_length, horizon + season_length, season_length):
        errors = train.diff(lag)
        by_item = errors.loc[:, errors.count() >= min_pairs].quantile(quantiles).T
        pooled = errors.stack().quantile(quantiles)
        error_quantiles[lag] = (by_item, pooled)

    first_days = train.notna().cumsum() <= 2 * season_length
    early_sales = train.where(first_days).stack()
    weekdays = early_sales.index.get_level_values(0).dayofweek
    new_item_quantiles = early_sales.groupby(weekdays).quantile(quantiles).unstack()
    return error_quantiles, new_item_quantiles


def forecast_seasonal_naive(context, dates, error_quantiles, new_item_quantiles, season_length=7):
    forecasts = []
    for date in dates:
        days_ahead = (date - context.index[-1]).days
        lag = ((days_ahead - 1) // season_length + 1) * season_length
        last_sales = context.loc[date - pd.Timedelta(days=lag)]

        by_item, pooled = error_quantiles[lag]
        errors = by_item.reindex(context.columns).fillna(pooled)
        offsets = errors.sub(errors[0.5], axis=0)
        prediction = offsets.add(last_sales, axis=0).clip(lower=0)
        prediction = prediction.fillna(new_item_quantiles.loc[date.dayofweek])
        forecasts.append(prediction.assign(date=date))

    result = pd.concat(forecasts).rename_axis('StockCode').reset_index()
    return result.rename(columns={0.1: 'P10', 0.5: 'P50', 0.9: 'P90'})[['StockCode', 'date', 'P10', 'P50', 'P90']]
