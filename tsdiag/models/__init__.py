"""Model adapters: thin wrappers that expose a unified train/predict interface."""
from tsdiag.models.base import ForecastModel
from tsdiag.models.linear import DLinearModel, LinearRegressionModel
from tsdiag.models.patchtst import PatchTSTModel
from tsdiag.models.chronos import ChronosModel
from tsdiag.models.nbeats import NBEATSModel, NHiTSModel
from tsdiag.models.itransformer import iTransformerModel
from tsdiag.models.timesnet import TimesNetModel
from tsdiag.models.mamba_model import MambaModel
from tsdiag.models.timemixer import TimeMixerModel
from tsdiag.models.smamba import SMambaModel
from tsdiag.models.autoformer import AutoformerModel
from tsdiag.models.tsmixer import TSMixerModel
from tsdiag.models.segrnn import SegRNNModel
from tsdiag.models.paifilter import PaiFilterModel
from tsdiag.models.texfilter import TexFilterModel
from tsdiag.models.cats import CATSModel
from tsdiag.models.timekan import TimeKANModel

__all__ = [
    "ForecastModel",
    "DLinearModel",
    "LinearRegressionModel",
    "PatchTSTModel",
    "ChronosModel",
    "NBEATSModel",
    "NHiTSModel",
    "iTransformerModel",
    "TimesNetModel",
    "MambaModel",
    "TimeMixerModel",
    "SMambaModel",
    "AutoformerModel",
    "TSMixerModel",
    "SegRNNModel",
    "PaiFilterModel",
    "TexFilterModel",
    "CATSModel",
    "TimeKANModel",
]
