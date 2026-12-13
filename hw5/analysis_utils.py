import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from neuralforecast.tsdataset import TimeSeriesDataset
from utilsforecast.losses import mae, rmse, smape


MODELS = ['Seasonal-naive', 'N-BEATS']
PARTS = ['Уровень', 'Тренд', 'Колебания']


def to_long(panel):
    """Одна строка на дату и товар с известным объемом продаж, включая нулевой."""
    sales = panel.rename_axis(index='ds', columns='unique_id')
    return sales.stack().reset_index(name='y')


def forecast_parts(nf, history, dates):
    """Обычный прогноз N-BEATS и его слагаемые для каждого товара и дня."""
    frame = to_long(history)
    forecast = nf.predict(df=frame).rename(columns={'N-BEATS': 'Сырой прогноз'})
    dataset, ids, *_ = TimeSeriesDataset.from_df(frame)
    values = nf.models[0].decompose(dataset=dataset)
    # values[товар, компонента, день]. Один столбец таблицы на компоненту.
    index = pd.MultiIndex.from_product([ids, dates], names=['unique_id', 'ds'])
    parts = pd.DataFrame({name: values[:, i, :].ravel() for i, name in enumerate(PARTS)},
                         index=index)
    result = forecast.join(parts, on=['unique_id', 'ds'], validate='one_to_one')
    result['N-BEATS'] = result['Сырой прогноз'].clip(lower=0)
    result['Поправка до нуля'] = result['N-BEATS'] - result['Сырой прогноз']
    return result


def metrics(rows, group, models=MODELS):
    """Ошибки выбранных моделей по значениям столбца group."""
    return pd.concat({
        'MAE': mae(rows, models, id_col=group).set_index(group),
        'sMAPE, %': 200 * smape(rows, models, id_col=group).set_index(group),
        'RMSE': rmse(rows, models, id_col=group).set_index(group),
    }, axis=1)


def plot_components(panel, results, sku, origins, history_days=28):
    """Для каждого окна показывает историю, факт, прогноз и его слагаемые."""
    item = results.loc[results.unique_id == sku].set_index('ds').sort_index()
    fig, axes = plt.subplots(2, len(origins), figsize=(5.7 * len(origins), 5.8),
                             sharey='row', squeeze=False, layout='constrained')
    for start, (top, bottom) in zip(origins, axes.T):
        q = item.loc[item.origin == start]
        history = panel.loc[panel.index < start, sku].tail(history_days)
        top.plot(history, '.-', color='0.55', ms=3, label='История')
        top.plot(q.y, 'x-', color='black', label='Факт')
        top.plot(q['N-BEATS'], '.-', color='tab:blue', label='Прогноз')
        top.set_title(f'Прогноз с {start:%d.%m.%Y}')
        top.axvline(start, color='0.5', ls=':')
        for name, style in zip(PARTS + ['Поправка до нуля'], ['--', '-', '-', ':']):
            bottom.plot(q[name], linestyle=style, label=name)
        bottom.axhline(0, lw=0.7, color='0.55')
        bottom.set_xlabel('Дата')
        for ax, interval in ((top, 7), (bottom, 3)):
            ax.grid(axis='y', alpha=0.2)
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m'))
    for ax in axes[:, 0]:
        ax.legend(fontsize=8)
    fig.suptitle(f'Товар {sku}')
    plt.show()
