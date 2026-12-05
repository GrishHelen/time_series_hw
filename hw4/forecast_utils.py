import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_pinball_loss


def forecast_window(data, start, context_length, horizon, gap=0):
    history_end = start - pd.Timedelta(days=gap + 1)
    forecast_end = start + pd.Timedelta(days=horizon - 1)

    context = data.loc[:history_end].tail(context_length).dropna(axis=1, how='all')
    actual = data.loc[start:forecast_end, context.columns]
    return context, actual


def iter_forecast_windows(panel, starts, context_length, horizon, gap=0):
    for start in starts:
        context, actual = forecast_window(panel, start, context_length, horizon, gap)
        yield start, context, actual


def closest_to_median(values):
    return (values - values.median()).abs().idxmin()


def compare_models(forecasts):
    scores = {}
    for model, rows in forecasts.groupby('model'):
        y = rows['actual']
        scores[model] = {
            'MAE P50': mean_absolute_error(y, rows['P50']),
            'Pinball P10': mean_pinball_loss(y, rows['P10'], alpha=0.1),
            'Pinball P50': mean_pinball_loss(y, rows['P50'], alpha=0.5),
            'Pinball P90': mean_pinball_loss(y, rows['P90'], alpha=0.9),
            'Покрытие, %': 100 * y.between(rows['P10'], rows['P90']).mean(),
            'Ширина интервала': (rows['P90'] - rows['P10']).mean(),
        }
    return pd.DataFrame.from_dict(scores, orient='index').rename_axis('Модель')


def peak_metrics(forecasts, actual, thresholds):
    pred = forecasts.set_index(actual.index.names).loc[actual.index]
    limit = actual.index.get_level_values('StockCode').map(thresholds).to_numpy()
    peak, normal = actual > limit, actual <= limit
    error = pred['Mean'] - actual
    return pd.Series({
        'RMSE среднего': np.sqrt(error.pow(2).mean()),
        'RMSE P50': np.sqrt((pred['P50'] - actual).pow(2).mean()),
        'Число пиков': peak.sum(),
        'Средний факт на пиках': actual[peak].mean(),
        'Средний прогноз на пиках': pred.loc[peak, 'Mean'].mean(),
        'P50 на пиках': pred.loc[peak, 'P50'].mean(),
        'RMSE на пиках': np.sqrt(error[peak].pow(2).mean()),
        'Пик выше P90, %': 100 * (actual[peak] > pred.loc[peak, 'P90']).mean(),
    })


def plot_forecast(ax, history, forecast, actual, mean=None):
    """Показывает историю и прогноз одного товара. Ряды индексированы датами."""
    dates = forecast.index
    ax.plot(history.index, history, '.-', color='0.5', lw=1, ms=3, label='История')
    ax.fill_between(dates, forecast['P10'], forecast['P90'], color='tab:blue', alpha=0.2, label='P10-P90')
    ax.plot(dates, forecast['P50'], 'o--', color='tab:orange', ms=3, label='P50')
    if mean is not None:
        ax.plot(mean.index, mean, 's:', color='seagreen', ms=3, label='Среднее DeepAR')
    ax.plot(actual.index, actual, 'x-', color='black', lw=1.2, ms=5, label='Факт')
    ax.grid(axis='y', alpha=0.2)


def plot_forecast_examples(context, forecasts, examples, deepar_name):
    """Сравнивает seasonal-naive и DeepAR для выбранных товаров в одном окне."""
    selected = forecasts.loc[forecasts['StockCode'].isin(examples.values())]
    by_item = selected.set_index('date').sort_index().groupby(['StockCode', 'model'])
    boundary = selected['date'].min() - pd.Timedelta(hours=12)
    models = ['Seasonal-naive', deepar_name]
    fig, axes = plt.subplots(len(examples), 2, figsize=(12, 2.2 * len(examples)),
                             sharex=True, sharey='row', squeeze=False, layout='constrained')
    for (group, sku), row in zip(examples.items(), axes):
        row[0].set_ylabel(f'{group}\n{sku}')
        for model, ax in zip(models, row):
            q = by_item.get_group((sku, model))
            mean = q['Mean'] if model == deepar_name else None
            plot_forecast(ax, context[sku], q, q['actual'], mean=mean)
            ax.axvline(boundary, color='0.4', ls=':', lw=1)

    for ax, title in zip(axes[0], models):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel('Дата')
    axes[-1, 0].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.FR))
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m'))
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels), frameon=False)
    fig.suptitle('Дневные продажи и прогноз на 14 дней')
    plt.show()
