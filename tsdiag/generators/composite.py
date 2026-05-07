"""Composite scenario generators: domain-specific synthetic time series.

These generators reproduce the 9 complex univariate scenarios from SynTSBench,
combining trends, seasonalities, noise, and domain-specific features into
realistic synthetic series. Each generator follows the TSDiag contract:
output shape (n, T, C=1), explicit RNG.
"""
from __future__ import annotations

import numpy as np

from tsdiag.core import Generator, _spawn


class StockPrice(Generator):
    """Simulated stock price: exponential trend + composite sine (market cycles)
    + weekly oscillation + random walk + GARCH-like volatility clustering.

    Parameters
    ----------
    trend_rate : float or tuple
        Exponential growth rate.
    volatility : float or tuple
        Base volatility scale.
    """

    name = "StockPrice"

    def __init__(self, trend_rate=(0.0005, 0.002), volatility=(0.01, 0.03)):
        self.trend_rate = trend_rate
        self.volatility = volatility

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 5)
        data = np.zeros((n, T, 1))

        for i in range(n):
            rate = rngs[0].uniform(*self.trend_rate) if isinstance(self.trend_rate, tuple) else self.trend_rate
            vol = rngs[1].uniform(*self.volatility) if isinstance(self.volatility, tuple) else self.volatility

            t = np.arange(T, dtype=float)
            # Trend
            trend = np.exp(rate * t)
            # Market cycle (composite sine)
            cycle = 0.05 * np.sin(2 * np.pi * t / (T * 0.3)) + 0.03 * np.sin(2 * np.pi * t / (T * 0.7))
            # Weekly oscillation
            weekly = 0.01 * np.sin(2 * np.pi * t / 5)
            # Random walk component
            rw = np.cumsum(rngs[2].standard_normal(T) * vol)
            # GARCH-like volatility
            garch = np.zeros(T)
            sigma2 = vol ** 2
            for tt in range(1, T):
                sigma2 = 0.01 * vol ** 2 + 0.15 * garch[tt - 1] ** 2 + 0.8 * sigma2
                garch[tt] = rngs[3].standard_normal() * np.sqrt(sigma2)

            price = trend * (1 + cycle + weekly) + rw + garch
            data[i, :, 0] = price

        return data, {"generator": self.name, "params": {"trend_rate": self.trend_rate, "volatility": self.volatility}}


class ElectricityConsumption(Generator):
    """Simulated electricity consumption: linear trend + daily/weekly/seasonal
    patterns + noise + demand spikes.

    Parameters
    ----------
    base_load : float or tuple
        Baseline power consumption.
    spike_prob : float
        Probability of a demand spike per time step.
    """

    name = "ElectricityConsumption"

    def __init__(self, base_load=(100.0, 200.0), spike_prob=0.02):
        self.base_load = base_load
        self.spike_prob = float(spike_prob)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 4)
        data = np.zeros((n, T, 1))

        for i in range(n):
            base = rngs[0].uniform(*self.base_load) if isinstance(self.base_load, tuple) else self.base_load
            t = np.arange(T, dtype=float)

            trend = base + 0.01 * t
            daily = 20 * np.sin(2 * np.pi * t / 24)
            weekly = 10 * np.sin(2 * np.pi * t / 168)
            seasonal = 15 * np.sin(2 * np.pi * t / (365.25 * 24))
            noise = rngs[1].standard_normal(T) * 5

            signal = trend + daily + weekly + seasonal + noise
            # Demand spikes
            spikes = rngs[2].random(T) < self.spike_prob
            signal[spikes] += rngs[3].uniform(30, 80, size=spikes.sum())

            data[i, :, 0] = signal

        return data, {"generator": self.name, "params": {"base_load": self.base_load, "spike_prob": self.spike_prob}}


class IndustrialSensor(Generator):
    """Simulated industrial sensor (vibration): composite sine + daily cycle
    + degradation trend + increasing noise + pre-failure anomalies.

    Parameters
    ----------
    degradation_rate : float or tuple
        Rate of performance degradation.
    failure_frac : float
        Fraction of series length where pre-failure anomalies begin.
    """

    name = "IndustrialSensor"

    def __init__(self, degradation_rate=(0.001, 0.005), failure_frac=0.8):
        self.degradation_rate = degradation_rate
        self.failure_frac = float(failure_frac)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 3)
        data = np.zeros((n, T, 1))

        for i in range(n):
            rate = rngs[0].uniform(*self.degradation_rate) if isinstance(self.degradation_rate, tuple) else self.degradation_rate
            t = np.arange(T, dtype=float)

            # Vibration (composite sine)
            vibration = np.sin(2 * np.pi * t / 50) + 0.5 * np.sin(2 * np.pi * t / 13)
            # Daily cycle
            daily = 0.3 * np.sin(2 * np.pi * t / 24)
            # Degradation
            degradation = rate * t
            # Increasing noise
            noise_scale = 0.1 * (1 + rate * t)
            noise = rngs[1].standard_normal(T) * noise_scale
            # Pre-failure anomalies
            signal = vibration + daily + degradation + noise
            failure_start = int(T * self.failure_frac)
            n_anomalies = max(1, int((T - failure_start) * 0.1))
            anom_pos = rngs[2].choice(np.arange(failure_start, T), size=min(n_anomalies, T - failure_start), replace=False)
            signal[anom_pos] += rngs[2].uniform(2, 5, size=len(anom_pos))

            data[i, :, 0] = signal

        return data, {"generator": self.name, "params": {"degradation_rate": self.degradation_rate, "failure_frac": self.failure_frac}}


class NetworkTraffic(Generator):
    """Simulated network traffic: diurnal pattern + weekly cycle + linear trend
    + burst events + downtime periods.

    Parameters
    ----------
    base_rate : float or tuple
        Baseline traffic rate.
    burst_prob : float
        Probability of burst per step.
    downtime_prob : float
        Probability of downtime event per step.
    """

    name = "NetworkTraffic"

    def __init__(self, base_rate=(50.0, 150.0), burst_prob=0.01, downtime_prob=0.005):
        self.base_rate = base_rate
        self.burst_prob = float(burst_prob)
        self.downtime_prob = float(downtime_prob)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 4)
        data = np.zeros((n, T, 1))

        for i in range(n):
            base = rngs[0].uniform(*self.base_rate) if isinstance(self.base_rate, tuple) else self.base_rate
            t = np.arange(T, dtype=float)

            diurnal = base * (0.5 + 0.5 * np.sin(2 * np.pi * t / 24 - np.pi / 2))
            weekly = 0.2 * base * np.sin(2 * np.pi * t / 168)
            trend = 0.005 * t
            noise = rngs[1].standard_normal(T) * base * 0.1

            signal = diurnal + weekly + trend + noise
            # Bursts
            bursts = rngs[2].random(T) < self.burst_prob
            signal[bursts] *= rngs[2].uniform(2, 5, size=bursts.sum())
            # Downtime
            downtimes = rngs[3].random(T) < self.downtime_prob
            signal[downtimes] *= 0.05

            data[i, :, 0] = np.maximum(signal, 0)

        return data, {"generator": self.name, "params": {"base_rate": self.base_rate}}


class RetailSales(Generator):
    """Simulated retail sales: power-law trend + weekly/monthly/quarterly/annual
    seasonality + promotions + noise.

    Parameters
    ----------
    base_sales : float or tuple
        Baseline daily sales.
    promo_prob : float
        Probability of promotion per time step.
    """

    name = "RetailSales"

    def __init__(self, base_sales=(100.0, 500.0), promo_prob=0.05):
        self.base_sales = base_sales
        self.promo_prob = float(promo_prob)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 3)
        data = np.zeros((n, T, 1))

        for i in range(n):
            base = rngs[0].uniform(*self.base_sales) if isinstance(self.base_sales, tuple) else self.base_sales
            t = np.arange(T, dtype=float)

            # Power-law trend
            trend = base * (1 + t / T) ** 0.3
            # Seasonalities
            weekly = 0.15 * base * np.sin(2 * np.pi * t / 7)
            monthly = 0.1 * base * np.sin(2 * np.pi * t / 30)
            quarterly = 0.2 * base * np.sin(2 * np.pi * t / 91)
            annual = 0.25 * base * np.sin(2 * np.pi * t / 365)
            # Noise
            noise = rngs[1].standard_normal(T) * base * 0.05

            signal = trend + weekly + monthly + quarterly + annual + noise
            # Promotions
            promos = rngs[2].random(T) < self.promo_prob
            signal[promos] *= rngs[2].uniform(1.3, 2.0, size=promos.sum())

            data[i, :, 0] = np.maximum(signal, 0)

        return data, {"generator": self.name, "params": {"base_sales": self.base_sales, "promo_prob": self.promo_prob}}


class EconomicIndicator(Generator):
    """Simulated economic indicator: linear trend + composite sine (business cycles)
    + random walk component.

    Parameters
    ----------
    trend_slope : float or tuple
        Linear growth per time step.
    cycle_amplitude : float or tuple
        Amplitude of business cycles.
    """

    name = "EconomicIndicator"

    def __init__(self, trend_slope=(0.001, 0.01), cycle_amplitude=(0.5, 2.0)):
        self.trend_slope = trend_slope
        self.cycle_amplitude = cycle_amplitude

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 3)
        data = np.zeros((n, T, 1))

        for i in range(n):
            slope = rngs[0].uniform(*self.trend_slope) if isinstance(self.trend_slope, tuple) else self.trend_slope
            amp = rngs[1].uniform(*self.cycle_amplitude) if isinstance(self.cycle_amplitude, tuple) else self.cycle_amplitude
            t = np.arange(T, dtype=float)

            trend = slope * t
            # Business cycle (composite sine)
            cycle = amp * (np.sin(2 * np.pi * t / (T * 0.4)) + 0.5 * np.sin(2 * np.pi * t / (T * 0.8)))
            # Random walk
            rw = 0.2 * np.cumsum(rngs[2].standard_normal(T))

            data[i, :, 0] = trend + cycle + rw

        return data, {"generator": self.name, "params": {"trend_slope": self.trend_slope, "cycle_amplitude": self.cycle_amplitude}}


class IoTBattery(Generator):
    """Simulated IoT battery level: 100 - (power-law degradation + periodic
    usage oscillation + noise).

    Parameters
    ----------
    degradation_exp : float or tuple
        Exponent for power-law battery drain.
    usage_amplitude : float or tuple
        Amplitude of periodic usage pattern.
    """

    name = "IoTBattery"

    def __init__(self, degradation_exp=(0.3, 0.7), usage_amplitude=(3.0, 8.0)):
        self.degradation_exp = degradation_exp
        self.usage_amplitude = usage_amplitude

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 2)
        data = np.zeros((n, T, 1))

        for i in range(n):
            deg_exp = rngs[0].uniform(*self.degradation_exp) if isinstance(self.degradation_exp, tuple) else self.degradation_exp
            usage_amp = rngs[0].uniform(*self.usage_amplitude) if isinstance(self.usage_amplitude, tuple) else self.usage_amplitude
            t = np.arange(T, dtype=float)

            # Normalized time
            t_norm = t / T
            # Power-law degradation
            degradation = 100 * t_norm ** deg_exp
            # Periodic usage
            usage = usage_amp * np.sin(2 * np.pi * t / 24)
            # Noise
            noise = rngs[1].standard_normal(T) * 1.0

            battery = 100 - degradation - usage + noise
            data[i, :, 0] = np.clip(battery, 0, 100)

        return data, {"generator": self.name, "params": {"degradation_exp": self.degradation_exp, "usage_amplitude": self.usage_amplitude}}


class WebsiteTraffic(Generator):
    """Simulated website traffic: multi-scale sine (daily+weekly+monthly)
    + step surge + noise.

    Parameters
    ----------
    base_visitors : float or tuple
        Base visitor count.
    surge_frac : float or tuple
        Time fraction at which surge occurs.
    """

    name = "WebsiteTraffic"

    def __init__(self, base_visitors=(1000.0, 5000.0), surge_frac=(0.4, 0.7)):
        self.base_visitors = base_visitors
        self.surge_frac = surge_frac

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 2)
        data = np.zeros((n, T, 1))

        for i in range(n):
            base = rngs[0].uniform(*self.base_visitors) if isinstance(self.base_visitors, tuple) else self.base_visitors
            surge_t = rngs[0].uniform(*self.surge_frac) if isinstance(self.surge_frac, tuple) else self.surge_frac
            t = np.arange(T, dtype=float)

            # Multi-scale periodicity
            daily = 0.3 * base * np.sin(2 * np.pi * t / 24)
            weekly = 0.2 * base * np.sin(2 * np.pi * t / 168)
            monthly = 0.1 * base * np.sin(2 * np.pi * t / 720)
            # Step surge (e.g. viral event)
            surge = np.zeros(T)
            surge_idx = int(T * surge_t)
            surge[surge_idx:] = 0.5 * base
            # Noise
            noise = rngs[1].standard_normal(T) * base * 0.05

            signal = base + daily + weekly + monthly + surge + noise
            data[i, :, 0] = np.maximum(signal, 0)

        return data, {"generator": self.name, "params": {"base_visitors": self.base_visitors, "surge_frac": self.surge_frac}}


class TemperatureSensor(Generator):
    """Simulated temperature sensor: base + yearly cycle + daily cycle + noise.

    Parameters
    ----------
    base_temp : float or tuple
        Mean temperature (Celsius).
    yearly_amplitude : float or tuple
        Amplitude of yearly cycle.
    daily_amplitude : float or tuple
        Amplitude of daily cycle.
    """

    name = "TemperatureSensor"

    def __init__(self, base_temp=(20.0, 30.0), yearly_amplitude=(8.0, 15.0),
                 daily_amplitude=(2.0, 5.0)):
        self.base_temp = base_temp
        self.yearly_amplitude = yearly_amplitude
        self.daily_amplitude = daily_amplitude

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, 2)
        data = np.zeros((n, T, 1))

        for i in range(n):
            base = rngs[0].uniform(*self.base_temp) if isinstance(self.base_temp, tuple) else self.base_temp
            yearly_amp = rngs[0].uniform(*self.yearly_amplitude) if isinstance(self.yearly_amplitude, tuple) else self.yearly_amplitude
            daily_amp = rngs[0].uniform(*self.daily_amplitude) if isinstance(self.daily_amplitude, tuple) else self.daily_amplitude
            t = np.arange(T, dtype=float)

            yearly = yearly_amp * np.sin(2 * np.pi * t / (365.25 * 24))
            daily = daily_amp * np.sin(2 * np.pi * t / 24)
            noise = rngs[1].standard_normal(T) * 0.5

            data[i, :, 0] = base + yearly + daily + noise

        return data, {"generator": self.name, "params": {"base_temp": self.base_temp, "yearly_amplitude": self.yearly_amplitude, "daily_amplitude": self.daily_amplitude}}
