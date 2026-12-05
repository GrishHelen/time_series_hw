from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from gluonts.core.component import validated
from gluonts.dataset.common import ListDataset
from gluonts.time_feature import day_of_week
from gluonts.torch.distributions import NegativeBinomialOutput
from gluonts.torch.model.deepar import DeepAREstimator
from gluonts.transform.sampler import ExpectedNumInstanceSampler
from lightning.pytorch import seed_everything


class HurdleCount(torch.distributions.Distribution):
    """Вероятность продажи и число единиц сверх первой при наличии продажи."""
    arg_constraints = {}
    support = torch.distributions.constraints.nonnegative_integer

    def __init__(self, sale_logits, total_count, count_logits):
        self.sale = torch.distributions.Bernoulli(logits=sale_logits)
        self.extra_units = torch.distributions.NegativeBinomial(total_count, logits=count_logits)
        super().__init__(self.extra_units.batch_shape)

    def log_prob(self, value):
        sold = value > 0
        extra = self.extra_units.log_prob((value - 1).clamp_min(0))
        return self.sale.log_prob(sold.to(value.dtype)) + torch.where(sold, extra, 0.0)

    def sample(self, sample_shape=torch.Size()):
        return self.sale.sample(sample_shape) * (1 + self.extra_units.sample(sample_shape))


class HurdleCountOutput(NegativeBinomialOutput):
    args_dim = {"sale_logits": 1, "total_count": 1, "count_logits": 1}

    @classmethod
    def domain_map(cls, sale_logits, total_count, count_logits):
        count, logits = super().domain_map(total_count, count_logits)
        return sale_logits.squeeze(-1), count, logits

    def distribution(self, distr_args, loc=None, scale=None):
        sale_logits, total_count, count_logits = distr_args
        if scale is not None:
            count_logits = count_logits + scale.log()
        return HurdleCount(sale_logits, total_count, count_logits)


class NegativeBinomialWithMSE(NegativeBinomialOutput):
    """Правдоподобие продаж и квадрат ошибки среднего в выбранном масштабе."""
    @validated()
    def __init__(self, weight: float, mse_scale: float = 0.0):
        super().__init__()
        self.weight = weight
        self.mse_scale = mse_scale

    def loss(self, target, distr_args, loc=None, scale=None):
        distribution = self.distribution(distr_args, loc=loc, scale=scale)
        error = distribution.mean - target
        if self.mse_scale > 0:
            error = error / self.mse_scale
        elif scale is not None:
            error = error / scale.clamp_min(1.0)
        return -distribution.log_prob(target) + self.weight * error.square()


def make_dataset(history, sku_ids):
    """По одному дневному ряду на товар, начиная с его первой продажи."""
    items = []
    for sku, series in history.items():
        start = series.first_valid_index()
        items.append({
            "item_id": sku,
            "start": start,
            "target": series.loc[start:].to_numpy(),
            "feat_static_cat": [sku_ids.get(sku, 0)],
        })
    return ListDataset(items, freq="D")


def fit_deepar(dataset, config, n_categories, *, max_epochs, hurdle=False, mse_weight=0.0, mse_scale=0.0, **model_params):
    seed_everything(config["seed"], verbose=False)
    torch.set_num_threads(config["cpu_threads"])
    horizon = config["prediction_length"]
    output = HurdleCountOutput() if hurdle else NegativeBinomialOutput()
    lags = model_params.get("lags_seq", config["base_params"]["lags_seq"])
    if mse_weight:
        output = NegativeBinomialWithMSE(weight=mse_weight, mse_scale=mse_scale)
    with TemporaryDirectory() as checkpoints:
        BASE_PARAMS = {
            **config["base_params"],
            **model_params,
            "prediction_length": horizon,
            # GluonTS добавляет к контексту max(lags) - 1 дней для расчета лагов.
            "context_length": config["context_length"] - max(lags) + 1,
            "cardinality": [n_categories],
            "distr_output": output,
            "time_features": [day_of_week],
            "train_sampler": ExpectedNumInstanceSampler(num_instances=1, min_past=1, min_future=horizon),
            "trainer_kwargs": {**config["trainer_kwargs"], "max_epochs": max_epochs, "default_root_dir": checkpoints},
        }
        estimator = DeepAREstimator(**BASE_PARAMS)
        return estimator.train(dataset, shuffle_buffer_length=512)


def forecast_deepar(predictor, dataset, quantiles, include_mean=False):
    """Квантили и, по запросу, среднее продаж по траекториям на каждую дату."""
    frames = []
    for forecast in predictor.predict(dataset):
        values = {f"P{100 * q:.0f}": forecast.quantile(q) for q in quantiles}
        if include_mean:
            values["Mean"] = forecast.mean
        frames.append(pd.DataFrame(dict(StockCode=forecast.item_id,
                                        date=forecast.index.to_timestamp(), **values)))
    return pd.concat(frames, ignore_index=True)


def validation_scores(forecasts, actual, quantiles):
    """Сравнение на одних и тех же парах товар-день, отдельно для каждого окна."""
    levels = np.asarray(quantiles)
    columns = [f"P{100 * q:.0f}" for q in levels]
    indexed = forecasts.set_index(actual.index.names, verify_integrity=True)
    aligned = indexed.loc[actual.index]
    q = aligned[columns].to_numpy()
    median = aligned["P50"].to_numpy()
    y = actual.to_numpy()
    error = y[:, None] - q
    scores = pd.DataFrame({
        "Pinball": np.maximum(levels * error, (levels - 1) * error).mean(axis=1),
        "MAE P50": np.abs(y - median),
        "P50 = 0, %": 100 * (median == 0),
        "Факт = 0, %": 100 * (y == 0),
        "Покрытие, %": 100 * ((q[:, 0] <= y) & (y <= q[:, -1])),
        "Ширина интервала.": q[:, -1] - q[:, 0],
    }, index=actual.index)
    return scores.groupby(level="origin").mean()
