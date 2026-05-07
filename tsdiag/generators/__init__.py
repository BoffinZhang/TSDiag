"""Public API exports for tsdiag.generators."""
from tsdiag.generators.trend import (
    Linear, Polynomial, Exponential, Piecewise,
    Logarithmic, Logistic, Gompertz, PowerLaw, Step, GaussianBell,
)
from tsdiag.generators.seasonality import (
    Fourier, MultiScale,
    Triangle, Sawtooth, Square, Sinc, ExpSine,
)
from tsdiag.generators.gp_kernel import GPGenerator, KernelSynth, KERNEL_BANK
from tsdiag.generators.arma import AR, MA, ARMA, SARIMA, RandomWalk, GARCH
from tsdiag.generators.sde import OrnsteinUhlenbeck, GeometricBrownianMotion, CIR, JumpDiffusion
from tsdiag.generators.chaos import LogisticMap, Lorenz, Rossler, MackeyGlass, VanDerPol
from tsdiag.generators.long_memory import FractionalBrownianMotion, ARFIMA
from tsdiag.generators.composite import (
    StockPrice, ElectricityConsumption, IndustrialSensor, NetworkTraffic,
    RetailSales, EconomicIndicator, IoTBattery, WebsiteTraffic, TemperatureSensor,
)

__all__ = [
    # Trend
    "Linear", "Polynomial", "Exponential", "Piecewise",
    "Logarithmic", "Logistic", "Gompertz", "PowerLaw", "Step", "GaussianBell",
    # Seasonality / Waveforms
    "Fourier", "MultiScale",
    "Triangle", "Sawtooth", "Square", "Sinc", "ExpSine",
    # GP
    "GPGenerator", "KernelSynth", "KERNEL_BANK",
    # ARMA family
    "AR", "MA", "ARMA", "SARIMA", "RandomWalk", "GARCH",
    # SDE
    "OrnsteinUhlenbeck", "GeometricBrownianMotion", "CIR", "JumpDiffusion",
    # Chaos
    "LogisticMap", "Lorenz", "Rossler", "MackeyGlass", "VanDerPol",
    # Long memory
    "FractionalBrownianMotion", "ARFIMA",
    # Composite scenarios
    "StockPrice", "ElectricityConsumption", "IndustrialSensor", "NetworkTraffic",
    "RetailSales", "EconomicIndicator", "IoTBattery", "WebsiteTraffic", "TemperatureSensor",
]
