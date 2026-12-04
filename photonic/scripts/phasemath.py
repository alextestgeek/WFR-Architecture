"""Shared phase-diffusion relations for the photonic section (white frequency noise, Lorentzian linewidth)."""
import math

C = 299_792_458.0          # m/s
LAMBDA = 1550e-9           # m, reference wavelength
NU0 = C / LAMBDA           # Hz, optical carrier (~193.4 THz)


def sigma(dnu_hz: float, t_s: float) -> float:
    """RMS phase error [rad] after time t for a Lorentzian linewidth dnu (FWHM): sqrt(2*pi*dnu*t)."""
    return math.sqrt(2 * math.pi * dnu_hz * t_s)


def t_cross(dnu_hz: float, sigma_rad: float = 1.0) -> float:
    """Time at which sigma(t) reaches sigma_rad: sigma^2 / (2*pi*dnu)."""
    return sigma_rad ** 2 / (2 * math.pi * dnu_hz)


def dnu_max(sigma_rad: float, t_s: float) -> float:
    """Largest linewidth that keeps sigma <= sigma_rad up to time t: sigma^2 / (2*pi*t)."""
    return sigma_rad ** 2 / (2 * math.pi * t_s)


def q_for_lifetime(tau_s: float, nu_hz: float = NU0) -> float:
    """Quality factor for photon lifetime tau: Q = 2*pi*nu*tau."""
    return 2 * math.pi * nu_hz * tau_s


# Linewidth classes used in the hero figure. Every value is a number read from the cited source (see docs/sources.md).
LINEWIDTH_CLASSES = [
    # key, label, linewidth [Hz], reference key, note
    ("fr_dfb", "Free-running semiconductor laser", 2.0e6, "sun25", "Voigt linewidth before injection locking"),
    ("sil_comb", "Microresonator-locked comb line (TFLN)", 4.7e3, "lv25", "self-injection-locked soliton comb"),
    ("brillouin", "Chip Brillouin laser, instantaneous", 31e-3, "liu25", "31 mHz instantaneous linewidth, 4 m coil resonator"),
    ("cryo_cavity", "Cryogenic silicon-cavity laser (off-chip)", 2.5e-3, "lewis26", "6 K, 21 cm cavity"),
]
