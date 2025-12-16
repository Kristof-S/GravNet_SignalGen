import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import constants
from typing import Callable, Tuple, Iterable
from scipy.integrate import quad
from matplotlib.colors import LogNorm




def plot_power_and_phase(t_s: np.ndarray,
    I: np.ndarray,
    Q: np.ndarray,
    signal_power: np.ndarray,
    IQ_power: np.ndarray,
    signal_freq: np.ndarray,
    cav_f0: float,
    Q_factor: np.float64,
    freq_unit: str = "MHz",
    power_scaling: str = "log"):

    """
    Produces two plots with shared x-axis (time and signal frequency).
    Top: Plot true signal power and IQ-derived power.
    Bottom Plot the instantaneous phase derived from I and Q samples. Phase = arctan (Q/I)
    Args:
        t_s (np.ndarray): Time vector in seconds.
        I (np.ndarray): In-phase component samples.
        Q (np.ndarray): Quadrature component samples.
        signal_power (np.ndarray): True signal power in watts.
        IQ_power (np.ndarray): Power computed from I and Q, in watts.
        signal_freq (np.ndarray): Instantaneous signal frequency in Hz.
        cav_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (np.float64): Effective cavity Q-factor.
        freq_unit (str): Frequency unit for labeling ("GHz", "MHz", "kHz", or "Hz").
        power_scaling (str): Y-axis scaling for power ("log" or "linear").
    Returns:
        (fig, (ax_power, ax_phase)): The Matplotlib figure and axes.
    """
    # Figure & axes
    fig, (ax_power, ax_phase) = plt.subplots(2, 1, sharex=True, constrained_layout=True)
    try:
        fig.canvas.manager.set_window_title("IQ Power & Phase")
    except Exception:
        pass

    # ---------- Top: Power plot ----------
    ax_power.plot(t_s, signal_power, label="Signal Power")
    ax_power.plot(t_s, IQ_power, label=r"$P = (I^2 + Q^2) / 50\,\Omega$")
    ax_power.set_ylabel("Power in W")
    ax_power.legend(loc="upper right")
    ax_power.set_yscale(power_scaling if power_scaling in ["log", "linear"] else "log")

    # Frequency unit scaling
    if freq_unit == "GHz":
        f_unit = 1e9
    elif freq_unit == "MHz":
        f_unit = 1e6
    elif freq_unit == "kHz":
        f_unit = 1e3
    elif freq_unit == "Hz":
        f_unit = 1.0
    else:
        print("Didn't recognize frequency unit. Defaulting to Hz. Choose between kHz, MHz and GHz.")
        f_unit = 1.0

    # Time <-> frequency mapping for the secondary axis
    def t_to_freq(t):
        f = np.interp(t, t_s, signal_freq)
        return f / f_unit

    def freq_to_t(f_scaled):
        f = f_scaled * f_unit
        return np.interp(f, signal_freq, t_s)

    secax = ax_power.secondary_xaxis("top", functions=(t_to_freq, freq_to_t))
    secax.set_xlabel(f"Signal Frequency [{freq_unit}]")

    # Cavity markers at f0 and f0 ± f0/Q
    t_f0 = freq_to_t(cav_f0 / f_unit)
    t_f0_plus_Q = freq_to_t(cav_f0 * (1 + 1 / Q_factor) / f_unit)
    t_f0_minus_Q = freq_to_t(cav_f0 * (1 - 1 / Q_factor) / f_unit)

    if t_f0_minus_Q > t_s[0]:
        if t_f0_plus_Q < t_s[-1]:
            ax_power.axvline(t_f0, color="red", linestyle="-", linewidth=2,
                             label=r"Cavity $f_0 \pm \frac{f_0}{Q_\mathrm{eff}}$")
            ax_power.axvline(t_f0_plus_Q, color="red", linestyle="--", linewidth=2)
            ax_power.axvline(t_f0_minus_Q, color="red", linestyle="--", linewidth=2)
        else:
            print("Cavity resonance above readout frequency.")
    else:
        print("Cavity resonance below readout frequency.")
    ax_power.legend(loc="lower left")

    # ---------- Bottom: Phase plot ----------
    IQ_phase = np.arctan2(Q, I)
    ax_phase.scatter(t_s, IQ_phase / np.pi, s=1,
                     label=r"Phase $\phi_0 = \arctan(Q/I)$ (using arctan2)")
    ax_phase.set_xlabel("Time [s]")
    ax_phase.set_ylabel(r"Phase [$\pi$]")
    ax_phase.legend(loc="upper left")

    return fig, (ax_power, ax_phase)

def plot_IQ_power_MA(t_s: np.ndarray, IQ_power: np.ndarray, int_time_in_s: float, scaling: str="linear"):
    """
    Plot a centered moving average of IQ power, normalized by the out-of-window mean.
    Args:
        t_s (np.ndarray): Time vector in seconds.
        IQ_power (np.ndarray): IQ power samples.
        int_time_in_s (float): Integration window length for the moving average in seconds.
        scaling (str): Y-axis scale, either "log" or "linear".

    Returns:
        None: Displays a plot of the normalized moving-average IQ power.
    """

    N = len(IQ_power)
    W = int(round(int_time_in_s * N))

    c = np.cumsum(np.insert(IQ_power, 0, 0.0))
    IQ_power_MA = (c[W:] - c[:-W]) / W

    half_W = W // 2

    if W % 2 == 1:
        t_valid = t_s[half_W : N - half_W]
    else:
        left  = t_s[half_W - 1 : N - half_W]
        right = t_s[half_W     : N - half_W + 1]
        t_valid = 0.5 * (left + right)

    M = len(IQ_power_MA)

    if W % 2 == 1:
        left  = np.arange(M) - half_W
        right = np.arange(M) + half_W + 1
    else:
        left  = np.arange(M) - half_W + 1
        right = np.arange(M) + half_W + 1

    left  = np.clip(left,  0, M)
    right = np.clip(right, 0, M)

    S  = np.concatenate([[0.0], np.cumsum(IQ_power_MA)])

    total_sum  = S[-1]

    win_sum   = S[right] - S[left]
    win_len   = (right - left).astype(float)

    out_sum   = total_sum - win_sum
    out_len   = (M - win_len)

    out_mean = out_sum / out_len

    MA_powers_rescaled = IQ_power_MA / out_mean


    plt.figure("IQ running avg")

    plt.plot(t_valid, MA_powers_rescaled, label=f'{int_time_in_s}-second Running Avg', linewidth=2)

    plt.xlabel('Time [s]')
    plt.ylabel('Power')
    plt.title(f'Centered Running Average of IQ Power ({int_time_in_s} s window)')
    plt.legend(loc="upper left")
    plt.yscale(scaling)
    plt.grid(True)

def plot_I_and_Q(t_s: np.ndarray, I: np.ndarray, Q: np.ndarray):
    """
    Plot the In-phase (I) and Quadrature (Q) components versus time.
    Args:
        t_s (np.ndarray): Time vector in seconds.
        I (np.ndarray): In-phase component samples.
        Q (np.ndarray): Quadrature component samples.

    Returns:
        None: Displays I and Q time-series plots.
    """

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    fig.canvas.manager.set_window_title("I and Q")
    # Plot I
    ax1.plot(t_s, I, label="$I$")
    ax1.legend(loc='upper right')
    ax1.set_ylabel("Amplitude [V]")
    ax1.set_title("Signal I")
    # Plot Q
    ax2.plot(t_s, Q, label="$Q$")
    ax2.legend(loc='upper right')
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Amplitude [V]")
    ax2.set_title("Signal Q")

def plot_signal_freq_change(t_s: np.ndarray, sweep_rate_hz_per_s: float | None, signal_phase: np.ndarray, f_start_hz: float, f_dot_at_t: np.ndarray | None, freq_unit: str = "GHz"):
    """
    Plot the instantaneous frequency change rate (sweep velocity) of the signal over time.
    Args:
        t_s (np.ndarray): Time vector in seconds.
        sweep_rate_hz_per_s (float | None): Constant sweep rate in Hz/s, or None for dynamic sweep.
        signal_phase (np.ndarray): Instantaneous signal phase in radians.
        f_start_hz (float): Start frequency in Hz.
        f_dot_at_t (np.ndarray | None): Instantaneous frequency derivative for dynamic sweep, None for constant sweep rate.
        freq_unit (str): Frequency unit for labeling ("GHz", "MHz", "kHz", or "Hz").
    Returns:
        None: Displays the sweep velocity plot.
    """

    if freq_unit == "GHz":
        f_unit = 1e9
    elif freq_unit == "MHz":
        f_unit = 1e6
    elif freq_unit == "kHz":
        f_unit = 1e3
    else:
        print("Didn't recognize frequency unit. Defaulting to Hz. Choose between kHz, MHz and GHz.")
        f_unit = 1
    
    plt.figure("Signal Frequency Change")
    if sweep_rate_hz_per_s is not None:
        sweep_velocity = (signal_phase[1:] / (2 * np.pi * t_s[1:]) - f_start_hz) / t_s[1:]
    else:
        sweep_velocity = f_dot_at_t[1:]
    plt.plot(t_s[1:], sweep_velocity / f_unit, label = f"Signal Frequency Change [{freq_unit}/s]")
    plt.legend(loc='upper left')
    plt.xlabel("Time [s]")
    plt.ylabel(f"Signal Frequency Change [{freq_unit}/s]")

def plot_phase(t_s: np.ndarray, I: np.ndarray, Q: np.ndarray):
    """
    Plot the instantaneous phase derived from I and Q samples. Phase = arctan (Q/I)
    Args:
        t_s (np.ndarray): Time vector in seconds.
        I (np.ndarray): In-phase component samples.
        Q (np.ndarray): Quadrature component samples.
    Returns:
        None: Displays the phase plot.
    """

    plt.figure("Phase")
    IQ_phase = np.arctan2(Q,I)
    plt.scatter(t_s, IQ_phase / np.pi, s=1, label = r"Phase $\phi_0 = \arctan(Q/I)$ (using arctan2)")
    plt.legend(loc='upper left')
    plt.xlabel("Time [s]")
    plt.ylabel(r"Phase [$\pi$]")

def plot_signal_freq_and_strain(t_s: np.ndarray, signal_freq: np.ndarray, M_b: float, distance: float, h0: float | None, freq_unit: str = "GHz"):
    """
    Plot signal frequency and corresponding strain versus time.
    Args:
        t_s (np.ndarray): Time vector in seconds.
        signal_freq (np.ndarray): Instantaneous signal frequency in Hz.
        M_b (float): Binary mass in solar masses.
        distance (float): Source distance in parsecs.
        h0 (float | None): Constant strain to use; if None, compute from distance, mass, and frequency.
        freq_unit (str): Frequency unit for labeling ("GHz", "MHz", "kHz", or "Hz").
    Returns:
        None: Displays the dual-axis plot of frequency and strain.
    """

    if freq_unit == "GHz":
        f_unit = 1e9
    elif freq_unit == "MHz":
        f_unit = 1e6
    elif freq_unit == "kHz":
        f_unit = 1e3
    else:
        print("Didn't recognize frequency unit. Defaulting to Hz. Choose between kHz, MHz and GHz.")
        f_unit = 1

    strain_eval = make_strain(distance=distance, M_b=M_b, h0=h0)

    strain_value = strain_eval(signal_freq)

    if type(strain_value) == float:
        strain_value = np.repeat(strain_value, len(signal_freq))       # if strain is defined as constant (not dynamically calculated by setting h0 = None)

    fig, ax1 = plt.subplots()
    fig.canvas.manager.set_window_title("Signal Frequency and Strain")

    # --- Left Y-axis: Signal frequency ---
    freq_color = "tab:blue"
    ax1.plot(t_s, signal_freq / f_unit, color=freq_color, label=f"Signal Frequency [{freq_unit}]")
    ax1.set_ylabel(f"Signal Frequency [{freq_unit}]", color=freq_color)
    ax1.tick_params(axis='y', labelcolor=freq_color)

    # --- Right Y-axis: Strain ---
    ax2 = ax1.twinx()
    strain_color = "tab:red"
    ax2.plot(t_s, strain_value, color=strain_color, label="Strain $h_0$")
    ax2.set_ylabel("Strain $h_0$", color=strain_color)
    ax2.tick_params(axis='y', labelcolor=strain_color)

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper left')
    ax1.set_xlabel("Time [s]")

def plot_integration_time_vs_merger_mass(cav_f0: float, Q_factor: float, min_mass_power: float, max_mass_power: float):
    """
    Plot sweep rate at the cavity frequency versus PBH mass and show equivalent integration time for the bandwidth f0/Q_L.
    Args:
        cav_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (float): Loaded Q-factor of the cavity.
        min_mass_power (float): Lower exponent for PBH mass (10**min_mass_power solar masses).
        max_mass_power (float): Upper exponent for PBH mass (10**max_mass_power solar masses).

    Returns:
        None: Displays the sweep rate and integration time plot.
    """

    solar_mass = 1.988e30       # solar mass in kg
    masses = []
    sweep_rates = []

    for power in range(min_mass_power, max_mass_power+1):
        mass_power = 10**power
        chirp_mass = mass_power * solar_mass / 2**(1/5)
        
        sweep_rate = 96/5 * (np.pi)**(8/3) * cav_f0**(11/3) * (constants.G * chirp_mass / constants.c**3 )**(5/3)   # in 1/s^2 (or Hz/s)
        sweep_rates.append(sweep_rate * 1e-6)                                                                       # append in MHz / s
        masses.append(mass_power)

    fig, ax1 = plt.subplots(num="Sweep rates by mass")

    ax1.plot(masses, sweep_rates,
            label=f"frequency change at $f = {cav_f0 / 1e9}$ GHz")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("PBH mass in solar masses")
    ax1.set_ylabel("Sweep rate (MHz/s)")

    bandwidth_MHz = (cav_f0 / Q_factor) * 1e-6

    def MHz_per_s_to_s_for_bandwidth(y):
        with np.errstate(divide='ignore', invalid='ignore'):
            return bandwidth_MHz / y
    def s_per_MHz_to_MHz_for_bandwidth(y):
        with np.errstate(divide='ignore', invalid='ignore'):
            return bandwidth_MHz / y

    ax2 = ax1.secondary_yaxis('right', functions=(MHz_per_s_to_s_for_bandwidth, s_per_MHz_to_MHz_for_bandwidth))
    ax2.set_ylabel("Integration time [s]\n" + fr"(for bandwidth $\frac{{f_0}}{{Q_L}} = \frac{{{cav_f0/1e9:.1f}\,\mathrm{{GHz}}}}{{{Q_factor:g}}} \approx {{{bandwidth_MHz:.2f}}} \mathrm{{MHz}}$)")

    if 2.2e3 / cav_f0 < max(masses):
        ax1.axvline(2.2e3 / cav_f0, color="r", label=f"PBH mass with ISCO = {cav_f0/1e9} GHz")
        xmax = ax1.get_xlim()[1]
        ax1.axvspan(2.2e3 / cav_f0, xmax, color='r', alpha=0.2, label=f"PBH to heavy to emit {cav_f0/1e9:.1f} GHz ($f_0$) GW")
        ax1.set_xlim(xmax=xmax)

    ax1.legend(loc="upper left")
    plt.grid(True)

def plot_signal_in_Volts(t_s: np.ndarray, signal_E_field: np.ndarray, signal_freq: np.ndarray, cav_f0: float, Q_factor: np.float64, freq_unit: str = "MHz", power_scaling: str = "linear"):
    """
    Plot the cavity-enhanced signal voltage versus time with a secondary x-axis for instantaneous frequency.
    Args:
        t_s (np.ndarray): Time vector in seconds.
        signal_E_field (np.ndarray): Signal voltage samples in volts.
        signal_freq (np.ndarray): Instantaneous signal frequency in Hz.
        cav_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (np.float64): Effective cavity Q-factor.
        freq_unit (str): Frequency unit for labeling ("GHz", "MHz", "kHz", or "Hz").
        power_scaling (str): Y-axis scaling for voltage ("log" or "linear").

    Returns:
        None: Displays the signal voltage plot with frequency markers.
    """

    fig, ax = plt.subplots()
    fig.canvas.manager.set_window_title("Signal in V")

    ax.plot(t_s, signal_E_field, label="Signal in V")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Signal in V")
    ax.legend(loc='upper right')
    ax.set_yscale(power_scaling if power_scaling in ["log", "linear"] else "linear")

    if freq_unit == "GHz":
        f_unit = 1e9
    elif freq_unit == "MHz":
        f_unit = 1e6
    elif freq_unit == "kHz":
        f_unit = 1e3
    else:
        print("Didn't recognize frequency unit. Defaulting to Hz. Choose between kHz, MHz and GHz.")
        f_unit = 1

    def t_to_freq(t):
        f = np.interp(t, t_s, signal_freq)
        return f / f_unit

    def freq_to_t(f_scaled):
        f = f_scaled * f_unit
        return np.interp(f, signal_freq, t_s)

    secax = ax.secondary_xaxis('top', functions=(t_to_freq, freq_to_t))
    secax.set_xlabel(f"Signal Frequency [{freq_unit}]")

    t_f0 = freq_to_t(cav_f0 /f_unit)
    t_f0_plus_Q = freq_to_t(cav_f0 * (1+1/Q_factor) / f_unit)
    t_f0_minus_Q = freq_to_t(cav_f0 * (1-1/Q_factor) / f_unit)
    if t_f0_minus_Q > t_s[0]:
        if t_f0_plus_Q < t_s[-1]:
            ax.axvline(t_f0, color='red', linestyle='-', linewidth=2, label=r"Cavity $f_0 \pm \frac{f_0}{Q_\mathrm{eff}}$")
            ax.axvline(t_f0_plus_Q, color='red', linestyle='--', linewidth=2)
            ax.axvline(t_f0_minus_Q, color='red', linestyle='--', linewidth=2)
        else:
            print("Cavity resonance above readout frequency.")
    else:
        print("Cavity resonance below readout frequency.")
    ax.legend(loc='upper right')

def plot_signal_and_IQ_power(t_s: np.ndarray, signal_power: np.ndarray, IQ_power: np.ndarray, signal_freq: np.ndarray, cav_f0: float, Q_factor: np.float64, freq_unit: str = "MHz", power_scaling: str = "log"):
    """
    Plot true signal power and IQ-derived power versus time with a secondary axis for instantaneous frequency.
    Args:
        t_s (np.ndarray): Time vector in seconds.
        signal_power (np.ndarray): True signal power in watts.
        IQ_power (np.ndarray): Power computed from I and Q, in watts.
        signal_freq (np.ndarray): Instantaneous signal frequency in Hz.
        cav_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (np.float64): Effective cavity Q-factor.
        freq_unit (str): Frequency unit for labeling ("GHz", "MHz", "kHz", or "Hz").
        power_scaling (str): Y-axis scaling for power ("log" or "linear").

    Returns:
        None: Displays the power comparison plot with cavity bandwidth markers.
    """
    fig, ax = plt.subplots()
    fig.canvas.manager.set_window_title("IQ and Signal Power")

    ax.plot(t_s, signal_power, label="Signal Power")
    ax.plot(t_s, IQ_power, label=r"$P = (I^2 + Q^2) / 50\,\Omega$")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Power in W")
    ax.legend(loc='upper right')
    ax.set_yscale(power_scaling if power_scaling in ["log", "linear"] else "log")

    if freq_unit == "GHz":
        f_unit = 1e9
    elif freq_unit == "MHz":
        f_unit = 1e6
    elif freq_unit == "kHz":
        f_unit = 1e3
    else:
        print("Didn't recognize frequency unit. Defaulting to Hz. Choose between kHz, MHz and GHz.")
        f_unit = 1

    def t_to_freq(t):
        f = np.interp(t, t_s, signal_freq)
        return f / f_unit

    def freq_to_t(f_scaled):
        f = f_scaled * f_unit
        return np.interp(f, signal_freq, t_s)

    secax = ax.secondary_xaxis('top', functions=(t_to_freq, freq_to_t))
    secax.set_xlabel(f"Signal Frequency [{freq_unit}]")

    t_f0 = freq_to_t(cav_f0 /f_unit)
    t_f0_plus_Q = freq_to_t(cav_f0 * (1+1/Q_factor) / f_unit)
    t_f0_minus_Q = freq_to_t(cav_f0 * (1-1/Q_factor) / f_unit)
    if t_f0_minus_Q > t_s[0]:
        if t_f0_plus_Q < t_s[-1]:
            ax.axvline(t_f0, color='red', linestyle='-', linewidth=2, label=r"Cavity $f_0 \pm \frac{f_0}{Q_\mathrm{eff}}$")
            ax.axvline(t_f0_plus_Q, color='red', linestyle='--', linewidth=2)
            ax.axvline(t_f0_minus_Q, color='red', linestyle='--', linewidth=2)
        else:
            print("Cavity resonance above readout frequency.")
    else:
        print("Cavity resonance below readout frequency.")
    ax.legend(loc='upper right')

def plot_IQ_over_signal_power(t_s: np.ndarray, signal_power: np.ndarray, IQ_power: np.ndarray, signal_freq: np.ndarray, cav_f0: float, Q_factor: np.float64, masking_factor: float, freq_unit: str = "MHz", power_scaling: str = "log"):
    """
    Plot the ratio of IQ power to true signal power versus time with a secondary frequency axis.
    Can be tricky to produce sensible results since the signal power can be very small and dividing by it can produce unphysical results (measured power > signal power).
    Masking helps by filtering out the smallest values of signal_power.
    Args:
        t_s (np.ndarray): Time vector in seconds.
        signal_power (np.ndarray): True signal power in watts.
        IQ_power (np.ndarray): Power computed from I and Q, in watts.
        signal_freq (np.ndarray): Instantaneous signal frequency in Hz.
        cav_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (np.float64): Effective cavity Q-factor.
        masking_factor (float): Helps filtering out smallest values of signal power by setting limit at min(signal_power)*masking_factor. Usually between 1e10 and 1e20.
        freq_unit (str): Frequency unit for labeling ("GHz", "MHz", "kHz", or "Hz").
        power_scaling (str): Y-axis scaling for the ratio ("log" or "linear").
    Returns:
        None: Displays the ratio plot with cavity bandwidth markers.
    """
    
    fig, ax = plt.subplots()
    fig.canvas.manager.set_window_title("IQ Power over Signal Power")

    mask = signal_power > min([x for x in signal_power if x > 0]) * masking_factor
    ax.plot(t_s[mask], (IQ_power[mask] / signal_power[mask]), label=r"$P_\mathrm{IQ} / P_\mathrm{sig}$")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"$P_\mathrm{IQ} / P_\mathrm{sig}$")
    ax.legend(loc='upper right')
    ax.set_yscale(power_scaling if power_scaling in ["log", "linear"] else "log")

    if freq_unit == "GHz":
        f_unit = 1e9
    elif freq_unit == "MHz":
        f_unit = 1e6
    elif freq_unit == "kHz":
        f_unit = 1e3
    else:
        print("Didn't recognize frequency unit. Defaulting to Hz. Choose between kHz, MHz and GHz.")
        f_unit = 1

    def t_to_freq(t):
        f = np.interp(t, t_s, signal_freq)
        return f / f_unit

    def freq_to_t(f_scaled):
        f = f_scaled * f_unit
        return np.interp(f, signal_freq, t_s)

    secax = ax.secondary_xaxis('top', functions=(t_to_freq, freq_to_t))
    secax.set_xlabel(f"Signal Frequency [{freq_unit}]")

    t_f0 = freq_to_t(cav_f0 /f_unit)
    t_f0_plus_Q = freq_to_t(cav_f0 * (1+1/Q_factor) / f_unit)
    t_f0_minus_Q = freq_to_t(cav_f0 * (1-1/Q_factor) / f_unit)
    if t_f0_minus_Q > t_s[0]:
        if t_f0_plus_Q < t_s[-1]:
            ax.axvline(t_f0, color='red', linestyle='-', linewidth=2, label=r"Cavity $f_0 \pm \frac{f_0}{Q_\mathrm{eff}}$")
            ax.axvline(t_f0_plus_Q, color='red', linestyle='--', linewidth=2)
            ax.axvline(t_f0_minus_Q, color='red', linestyle='--', linewidth=2)
        else:
            print("Cavity resonance above readout frequency.")
    else:
        print("Cavity resonance below readout frequency.")
    ax.legend(loc='upper right')

def power_vs_sweep_rate(f_start_hz: float,
                        cavity_f0: float,
                        Q_factor: float,
                        fc_hz: float,
                        BW_hz: float,
                        fs_cx_hz:float,
                        duration_s: float,
                        sim_range: Iterable[float],
                        impedance: float,
                        cav_volume: float,
                        overlap_eta: float,
                        mag_field: float,
                        antenna_coupling: float,
                        M_b: float,
                        distance: float,
                        h0: float | None,
                        T_sys: float = 0):
    """
    Simulate and plot total recorded and intrinsic signal power versus a range of (constant) transient sweep rates.
    Args:
        f_start_hz (float): Start frequency in Hz.
        cavity_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (float): Effective cavity Q-factor.
        fc_hz (float): Analyzer/local-oscillator center frequency in Hz.
        BW_hz (float): Analysis bandwidth in Hz.
        fs_cx_hz (float): Complex sample rate in samples per second.
        duration_s (float): Acquisition duration in seconds.
        sim_range (Iterable[float]): Iterable of sweep rates (Hz/s) to simulate.
        impedance (float): System impedance in Ohms.
        cav_volume (float): Cavity volume in m^3.
        overlap_eta (float): Mode overlap factor.
        mag_field (float): Magnetic field in Tesla.
        antenna_coupling (float): Antenna coupling factor.
        M_b (float): Binary mass in solar masses.
        distance (float): Source distance in parsecs.
        h0 (float | None): Constant strain to use; if None, compute from distance, mass, and frequency.
        T_sys (float): System noise temperature in Kelvin. (0 by default)

    Returns:
        None: Displays two plots: 1) Recorded and signal power versus sweep rates and 2) Ratio of recorded over signal power versus sweep rates.
    """
    
    sweep_rates = []
    total_V = []
    total_V_signal = []

    for sr in tqdm(sim_range):        # sr in Hz / s
        t_s, I, Q = rsa_sample_iq(
            voltage_fn=voltage_cav_enhanced_at_t,
            f_start_hz=f_start_hz,
            sweep_rate_hz_per_s=sr,
            cavity_f0=cavity_f0,
            Q_factor=Q_factor,
            fc_hz=fc_hz,
            BW_hz=BW_hz,
            fs_cx_hz=fs_cx_hz,
            duration_s=duration_s,
            cav_volume=cav_volume,
            overlap_eta=overlap_eta,
            mag_field=mag_field,
            antenna_coupling=antenna_coupling,
            impedance=impedance,
            M_b=M_b,
            distance=distance,
            h0=h0,
            T_sys=T_sys)

        V = np.sqrt(I**2 + Q**2)

        signal_V = np.abs(voltage_cav_enhanced_at_t(f_start_hz=f_start_hz,
                                                    sweep_rate_hz_per_s=sr,
                                                    t_in_s=t_s,
                                                    cavity_f0=cavity_f0,
                                                    Q_factor=Q_factor,
                                                    cav_volume=cav_volume,
                                                    overlap_eta=overlap_eta,
                                                    mag_field=mag_field,
                                                    antenna_coupling=antenna_coupling,
                                                    impedance=impedance,
                                                    M_b=M_b,
                                                    distance=distance,
                                                    h0=h0,
                                                    T_sys=T_sys,
                                                    BW_hz=BW_hz))


        total_V_signal.append(sum(signal_V))
        total_V.append(sum(V))
        
        sweep_rates.append(sr * 1e-6)       # append sweep rates in MHz /s

    total_signal_power = (np.array(total_V_signal))**2 / impedance
    total_recorded_power = (np.array(total_V))**2 / impedance

    plt.figure("Total P")
    plt.plot(sweep_rates, total_recorded_power, label = "Total recorded power")
    plt.plot(sweep_rates, total_signal_power, label = "Total signal power")
    plt.xlabel("Transient sweep rate [MHz / s]")
    plt.yscale('log')
    plt.legend()

    plt.figure("Power loss")
    plt.plot(sweep_rates, np.array(total_recorded_power) / np.array(total_signal_power), label = r"$P_{IQ} / P_{\mathrm{signal}}$")
    plt.xlabel("Transient sweep rate [MHz / s]")
    plt.ylabel("captured power / signal power")
    plt.legend()

def n_cavities_iq_samples(f_start_hz: float,
                          sweep_rate_hz_per_s: float | None,
                          cavity_f0: float,
                          Q_factor: float,
                          fc_hz: float,
                          BW_hz: float,
                          fs_cx_hz: float,
                          duration_s: float,
                          cav_volume: float,
                          overlap_eta: float,
                          mag_field: float,
                          antenna_coupling: float,
                          impedance: float,
                          M_b:float,
                          distance: float,
                          h0: float | None,
                          n: float,
                          T_sys: float = 0,
                          signal_phase_alignment: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Average IQ samples from multiple identical cavities by repeating the IQ sampling and summing.
    Args:
        f_start_hz (float): Start frequency in Hz.
        sweep_rate_hz_per_s (float | None): Constant sweep rate in Hz/s, or None for dynamic sweep.
        cavity_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (float): Effective cavity Q-factor.
        fc_hz (float): RSA/local-oscillator center frequency in Hz.
        BW_hz (float): Analysis bandwidth in Hz.
        fs_cx_hz (float): Complex sample rate in samples per second.
        duration_s (float): Acquisition duration in seconds.
        cav_volume (float): Cavity volume in m^3.
        overlap_eta (float): Mode overlap factor.
        mag_field (float): Magnetic field in Tesla.
        antenna_coupling (float): Antenna coupling factor.
        impedance (float): System impedance in Ohms.
        M_b (float): Binary mass in solar masses.
        distance (float): Source distance in parsecs.
        h0 (float | None): Constant strain to use; if None, compute from distance, mass, and frequency.
        n (float): Number of cavities to average.
        T_sys (float): System noise temperature in Kelvin (0 by default).
        signal_phase_alignment (bool): State wether signal is phase aligned in all n cavities or not (True by default, relevant for n>1 cavities).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Time vector, averaged I samples, and averaged Q samples.
    """
    if signal_phase_alignment:
        print(f"Simulating the average of the I and Q values for {n} cavities assuming the GW signal is phase aligned.")
    else:
        print(f"Simulating the average of the I and Q values for {n} cavities assuming the GW signal is NOT phase aligned.")

    t_s, I0, Q0 = rsa_sample_iq(
        voltage_fn=voltage_cav_enhanced_at_t,
        f_start_hz=f_start_hz,
        sweep_rate_hz_per_s=sweep_rate_hz_per_s,
        cavity_f0=cavity_f0,
        Q_factor=Q_factor,
        fc_hz=fc_hz,
        BW_hz=BW_hz,
        fs_cx_hz=fs_cx_hz,
        duration_s=duration_s,
        cav_volume=cav_volume,
        overlap_eta=overlap_eta,
        mag_field=mag_field,
        antenna_coupling=antenna_coupling,
        impedance=impedance,
        M_b=M_b,
        distance=distance,
        h0=h0,
        T_sys=T_sys,
        signal_phase_alignment=signal_phase_alignment)
    
    print("Cavity 1 finished.")
    
    I_sum = np.copy(I0)
    Q_sum = np.copy(Q0)

    for i in range(n - 1):
        _, I, Q = rsa_sample_iq(
        voltage_fn=voltage_cav_enhanced_at_t,
        f_start_hz=f_start_hz,
        sweep_rate_hz_per_s=sweep_rate_hz_per_s,
        cavity_f0=cavity_f0,
        Q_factor=Q_factor,
        fc_hz=fc_hz,
        BW_hz=BW_hz,
        fs_cx_hz=fs_cx_hz,
        duration_s=duration_s,
        cav_volume=cav_volume,
        overlap_eta=overlap_eta,
        mag_field=mag_field,
        antenna_coupling=antenna_coupling,
        impedance=impedance,
        M_b=M_b,
        distance=distance,
        h0=h0,
        T_sys=T_sys,
        signal_phase_alignment=signal_phase_alignment)

        I_sum += I
        Q_sum += Q
        print(f"Cavity {i+2} finished.")

    return t_s, I_sum/n, Q_sum/n

def freq_and_signalshape_at_t(f_start_hz: float, sweep_rate_hz_per_s: float | None, t_in_s: np.ndarray, M_b: float, signal_phase_alignment: bool = True):
    """
    Compute instantaneous frequency, RF waveform, phase, and optional frequency derivative versus time.
    Args:
        f_start_hz (float): Start frequency in Hz.
        sweep_rate_hz_per_s (float | None): Constant sweep rate in Hz/s, or None for dynamic sweep.
        t_in_s (np.ndarray): Time vector in seconds.
        M_b (float): Binary mass in solar masses.
        signal_phase_alignment (bool): State wether signal is phase aligned in all n cavities or not (True by default, relevant for n>1 cavities).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]: Instantaneous frequency (Hz), RF waveform (V, unitless shape), phase (rad), and ḟ(t) (Hz/s) for dynamic sweep or None if constant sweep.
    """

    t = np.asarray(t_in_s, dtype=float)

    freq_fn, sweep_fn = make_freq_sweep(f_start_hz=f_start_hz, M_b=M_b, sweep_rate_hz_per_s=sweep_rate_hz_per_s)

    f_t = freq_fn(t)

    if sweep_rate_hz_per_s is not None:
        phase = 2.0 * np.pi * (t * (f_start_hz + 0.5 * sweep_rate_hz_per_s * t))
        f_dot_t = None
    else:
        S_t = sweep_fn(t)
        phase = 2.0 * np.pi * S_t
        f_dot_t = f_dot(t=t, M_b=M_b, f_start_hz=f_start_hz, sweep_rate_hz_per_s=sweep_rate_hz_per_s)

    if signal_phase_alignment == True:
        rf_voltage = np.sin(phase)
    else:
        rf_voltage = np.sin(phase + 2 * np.pi * np.random.uniform(-1, 1))
    
    return f_t, rf_voltage, phase, f_dot_t

def f_dot(t: float, M_b: float, f_start_hz: float, sweep_rate_hz_per_s: float | None):
    """
    Compute the instantaneous frequency derivative \dot{f}(t) in the Newtonian model for compact objects (such as PBHs).
    Args:
        t (float): Time in seconds (scalar or array-like).
        M_b (float): Binary mass in solar masses.
        f_start_hz (float): Start frequency in Hz.
        sweep_rate_hz_per_s (float | None): Unused when dynamic model is selected; included for API consistency.

    Returns:
        np.ndarray: Instantaneous frequency derivative ḟ(t) in Hz/s.
    """

    freq_fn, sweep_fn = make_freq_sweep(f_start_hz=f_start_hz, M_b=M_b, sweep_rate_hz_per_s=sweep_rate_hz_per_s)
    f_t = freq_fn(t)
    solar_mass = 1.988e30       # solar mass in kg
    return 96/5 * (np.pi)**(8/3) * (constants.G * M_b * solar_mass / (2**(1/5) * constants.c**3))**(5/3) * f_t**(11/3)

def cavity_voltage_enhancement(signal_freq: float, cavity_f0: float, Q_factor: float):
    """
    Compute the cavity voltage enhancement factor from a Lorentzian power response.
    Args:
        signal_freq (float): Signal frequency in Hz (scalar or array-like).
        cavity_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (float): Effective cavity Q-factor.

    Returns:
        np.ndarray | float: Voltage enhancement factor matching the shape of signal_freq.
    """

    power_enhancement = np.abs(-1j * signal_freq**2 / (cavity_f0**2 - signal_freq**2 - 1j * signal_freq * cavity_f0 / Q_factor))
    voltage_enhancement = np.sqrt(power_enhancement)

    return voltage_enhancement

def voltage_cav_enhanced_at_t(
    f_start_hz: float,
    sweep_rate_hz_per_s: float | None,
    t_in_s: np.ndarray,
    cavity_f0: float,
    Q_factor: float,
    cav_volume: float,
    overlap_eta: float,
    mag_field: float,
    antenna_coupling: float,
    impedance: float,
    M_b: float,
    distance: float,
    h0: float | None,
    BW_hz: float,
    T_sys: float = 0,
    signal_phase_alignment: bool = True):
    """
    Generate the cavity-enhanced RF voltage versus time including thermal noise (T_sys = 0 for simulation without noise).
    Args:
        f_start_hz (float): Start frequency in Hz.
        sweep_rate_hz_per_s (float | None): Constant sweep rate in Hz/s, or None for dynamic sweep.
        t_in_s (np.ndarray): Time vector in seconds.
        cavity_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (float): Effective cavity Q-factor.
        cav_volume (float): Cavity volume in m^3.
        overlap_eta (float): Mode overlap factor.
        mag_field (float): Magnetic field in Tesla.
        antenna_coupling (float): Antenna coupling factor.
        impedance (float): System impedance in Ohms.
        M_b (float): Binary mass in solar masses.
        distance (float): Source distance in parsecs.
        h0 (float | None): Constant strain to use; if None, compute from distance, mass, and frequency.
        BW_hz (float): Bandwidth in Hz used to set noise power.
        T_sys (float): System noise temperature in Kelvin.
        signal_phase_alignment (bool): State wether signal is phase aligned in all n cavities or not (True by default, relevant for n>1 cavities).

    Returns:
        np.ndarray: Cavity-enhanced voltage samples in volts.
    """

    freq_at_t, signal_shape, phase_at_t, f_dot_at_t = freq_and_signalshape_at_t(
        f_start_hz=f_start_hz,
        sweep_rate_hz_per_s=sweep_rate_hz_per_s,
        t_in_s=t_in_s,
        M_b=M_b,
        signal_phase_alignment=signal_phase_alignment
    )

    cav_enhancement = cavity_voltage_enhancement(signal_freq=freq_at_t, cavity_f0=cavity_f0, Q_factor=Q_factor)

    strain_eval = make_strain(distance=distance, M_b=M_b, h0=h0)

    strain_value = strain_eval(freq_at_t)
    signal_power = antenna_coupling/(antenna_coupling+1) * Q_factor * (freq_at_t * 2*np.pi)**3 * cav_volume**(5/3) * (overlap_eta * strain_value * mag_field)**2 * constants.epsilon_0
    
    mean_noise_voltage = np.sqrt(constants.Boltzmann * T_sys * BW_hz * impedance)
    noise_voltage = np.random.normal(scale=mean_noise_voltage, size=len(signal_power))

    signal_voltage = signal_shape * np.sqrt(signal_power * impedance) * cav_enhancement + noise_voltage

    return signal_voltage

def rsa_sample_iq(
    voltage_fn: Callable,
    f_start_hz: float,
    sweep_rate_hz_per_s: float | None,
    cavity_f0: float,
    Q_factor: float,
    fc_hz: float,
    BW_hz: float,
    fs_cx_hz: float,
    duration_s: float,
    cav_volume: float,
    overlap_eta: float,
    mag_field: float,
    antenna_coupling: float,
    impedance: float,
    M_b:float,
    distance: float,
    h0: float | None,
    T_sys: float = 0,
    signal_phase_alignment: bool = True,
    plot_BW_effect: bool = False,
    start_sec_low: float | int | None = None,
    start_sec_high: float | int | None = None,
    intervall_sec: float | int | None = None):
    """
    Simulate IQ sampling: generate RF voltage, mix to baseband, low-pass filter, and return I/Q samples + sample timestamps in seconds.
    Args:
        voltage_fn (Callable): Function generating RF voltage versus time.
        f_start_hz (float): Start frequency in Hz.
        sweep_rate_hz_per_s (float | None): Constant sweep rate in Hz/s, or None for dynamic sweep.
        cavity_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (float): Effective cavity Q-factor.
        fc_hz (float): Analyzer/local-oscillator center frequency in Hz.
        BW_hz (float): Analysis bandwidth in Hz.
        fs_cx_hz (float): Complex sample rate in samples per second.
        duration_s (float): Acquisition duration in seconds.
        cav_volume (float): Cavity volume in m^3.
        overlap_eta (float): Mode overlap factor.
        mag_field (float): Magnetic field in Tesla.
        antenna_coupling (float): Antenna coupling factor.
        impedance (float): System impedance in Ohms.
        M_b (float): Binary mass in solar masses.
        distance (float): Source distance in parsecs.
        h0 (float | None): Constant strain to use; if None, compute from distance, mass, and frequency.
        T_sys (float): System noise temperature in Kelvin (0 by default).
        signal_phase_alignment (bool): State wether signal is phase aligned in all n cavities or not (True by default, relevant only for n>1 cavities).
        plot_BW_effect (bool): Create plot showing how much power is lost by IQ sampling due to the bandpass filter in the selected bandwidth (False by default).
        start_sec_low (float | int | None): Start time 1 (in s) for plot_BW_effect (None by default).
        start_sec_high (float | int | None): Start time 2 (in s) for plot_BW_effect (None by default).
        intervall_sec (float | int | None): Duration (in s) for both intervals in plot_BW_effect (None by default).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Time vector (s), I samples, and Q samples.
    """

    if sweep_rate_hz_per_s == None:
        f_ISCO_hz = 2.2e3 / M_b
        max_sim_time_s = maximum_sim_time_s(M_b=M_b, start_freq_hz=f_start_hz)
        print(f"ISCO frequency {round(f_ISCO_hz*1e-9)} GHz")
        print(f"Merger happens {round(max_sim_time_s, 3)} seconds after simulation start.")    

        if f_start_hz > f_ISCO_hz:
            raise ValueError(f"\nBinary ISCO frequency ({round(f_ISCO_hz*1e-6)} MHz) is smaller than chosen start frequency ({round(f_start_hz*1e-9, 3)} GHz). Choose lower start frequency.")
        if duration_s > max_sim_time_s:
            raise ValueError(
                f"\nThis package is designed only for inspiral phase, but the ISCO frequency is reached already {round(max_sim_time_s, 3)} seconds after simulation start for your chosen parameters of:\n"
                +f"Start frequency: {round(f_start_hz*1e-9,3)} GHz\n"
                +f"PBH merger mass: {M_b} solar masses\n"
                +f"For these a maximum of <{round(max_sim_time_s, 3)} seconds can be simulated (currently {duration_s}s chosen). Choose lower start frequency, merger mass or simulation duration.\n"
                +"Terminating the script as no simulation was possible.")

    N = int(round(duration_s * fs_cx_hz))
    t = np.arange(N, dtype=np.float64) / fs_cx_hz

    v_rf = voltage_fn(f_start_hz=f_start_hz,
                      sweep_rate_hz_per_s=sweep_rate_hz_per_s,
                      t_in_s=t,
                      cavity_f0=cavity_f0,
                      Q_factor=Q_factor,
                      cav_volume=cav_volume,
                      overlap_eta=overlap_eta,
                      mag_field=mag_field,
                      antenna_coupling=antenna_coupling,
                      impedance=impedance,
                      M_b=M_b,
                      distance=distance,
                      h0=h0,
                      T_sys=T_sys,
                      BW_hz=BW_hz,
                      signal_phase_alignment=signal_phase_alignment)

    # Complex mixing (downconvert)
    lo_i = np.cos(2.0 * np.pi * fc_hz * t)
    lo_q = - np.sin(2.0 * np.pi * fc_hz * t)
    s_bb = v_rf * (lo_i + 1j*lo_q)

    # Low pass filter
    S = np.fft.fft(s_bb)                                  # to frequency domain
    f = np.fft.fftfreq(len(s_bb), d=1.0/fs_cx_hz)         # bin frequencies (Hz)

    # Construct smooth (cosine-tapered) low-pass filter mask, values chosen to fit Tektronix RSA518
    rolloff = BW_hz*0.2
    fpass = BW_hz / 2.0
    fstop = fpass + rolloff
    H = np.zeros_like(f, dtype=float)
    H[np.abs(f) <= fpass] = 1.0
    edge = (np.abs(f) > fpass) & (np.abs(f) < fstop)
    x = (np.abs(f[edge]) - fpass) / rolloff
    H[edge] = 0.5 * (1 + np.cos(np.pi * x))

    s_bb_f = np.fft.ifft(S * H)                           # back to time domain
    
    I = np.real(s_bb_f).astype(np.float64, copy=False)
    Q = np.imag(s_bb_f).astype(np.float64, copy=False)


    if plot_BW_effect:
        try:
            low_int_start   = int(start_sec_low  / duration_s * len(s_bb))
            high_int_start  = int(start_sec_high / duration_s * len(s_bb))
            interval_size   = int(intervall_sec  / duration_s * len(s_bb))
 
            low_int_end     = low_int_start  + interval_size
            high_int_end    = high_int_start + interval_size
            f_window        = np.fft.fftshift(np.fft.fftfreq(interval_size, d=1.0/fs_cx_hz))
            S_low           = np.fft.fft(s_bb[low_int_start:low_int_end])
            S_high          = np.fft.fft(s_bb[high_int_start:high_int_end])
            H_sampled       = np.interp(np.linspace(0, len(H) - 1, interval_size), np.arange(len(H)), H)

            plt.figure("Power distribution")
            plt.plot(f_window, np.fft.fftshift(np.abs(S_low)),  label=f"t = {round(t[low_int_start],2)} - {round(t[low_int_end],2)} s")
            plt.plot(f_window, np.fft.fftshift(np.abs(S_high)), label=f"t = {round(t[high_int_start],2)} - {round(t[high_int_end],2)} s")
            plt.axvline(x= +fpass, color="r", linewidth=2, label="Readout Bandwidth")
            plt.axvline(x= -fpass, color="r", linewidth=2)

            BW_filter_voltage_remains_low  = np.sum(np.fft.fftshift(np.abs(S_low * H_sampled)))/np.sum(np.fft.fftshift(np.abs(S_low)))
            BW_filter_voltage_remains_high = np.sum(np.fft.fftshift(np.abs(S_high * H_sampled)))/np.sum(np.fft.fftshift(np.abs(S_high)))

            BW_filter_power_remains_low  = BW_filter_voltage_remains_low**2
            BW_filter_power_remains_high = BW_filter_voltage_remains_high**2

            BW_filter_power_loss_low  = 1 - BW_filter_power_remains_low
            BW_filter_power_loss_high = 1 - BW_filter_power_remains_high

            plt.fill_between(f_window, np.fft.fftshift(np.abs(S_low)),  np.fft.fftshift(np.abs(S_low * H_sampled)),
                            alpha=0.5, label=f"BW filter power loss ({round(BW_filter_power_loss_low * 100, 2)} %)")
            plt.fill_between(f_window, np.fft.fftshift(np.abs(S_high)), np.fft.fftshift(np.abs(S_high * H_sampled)),
                            alpha=0.5, label=f"BW filter power loss ({round(BW_filter_power_loss_high * 100, 2)} %)")

            plt.axvspan(-fstop, -fpass, color="r", alpha=0.1, label="BW Roll-off region")
            plt.axvspan(+fpass, +fstop, color="r", alpha=0.1)

            plt.legend(ncol=2)
            plt.xlabel(f"Frequency [Hz] + {fc_hz/1e9} GHz")
            plt.ylabel("Voltage [A.U.]")
        except TypeError:
            print("Provide low_int_start, high_int_start and interval_size in rsa_sample_iq to plot BW effect.")       
        except ValueError:
            print(f"At least one of the to-be-plotted time windows ({round(start_sec_low, 2)}-{round(start_sec_low + intervall_sec, 2)}, {round(start_sec_high, 2)}-{round(start_sec_high + intervall_sec, 2)}s) is out of scope of the simulation duration ({duration_s} s).")  

    return t, I, Q

def strain_formula(distance: float, M_b: float, GW_freq: float | np.ndarray) -> float:
    """
    Compute gravitational-wave strain as a function of distance, mass, and GW frequency.
    Args:
        distance (float): Source distance in parsecs.
        M_b (float): Binary mass in solar masses.
        GW_freq (float | np.ndarray): Gravitational-wave frequency in Hz.

    Returns:
        float | np.ndarray: Estimated strain amplitude.
    """

    return 1e-29 * (1/distance) * (M_b / 1e-11)**(5/3) * (GW_freq * 2 * np.pi / 1e9)**(2/3)

def make_strain(distance: float, M_b: float, h0: float | None) -> Callable[[float], float]:
    """
    Create a function that returns strain versus GW frequency, or a constant strain if provided.
    Args:
        distance (float): Source distance in parsecs.
        M_b (float): Binary mass in solar masses.
        h0 (float | None): Constant strain to use; if None, compute from distance, mass, and frequency.

    Returns:
        Callable[[float], float]: Function mapping GW frequency (Hz) to strain.
    """

    if h0 is not None:
        return lambda GW_freq: h0
    return lambda GW_freq: strain_formula(distance, M_b, GW_freq)

def maximum_sim_time_s(M_b: float, start_freq_hz: float):
    """
    Compute the maximum simulation time before merger for a dynamic chirp starting at a given frequency.
    Args:
        M_b (float): Binary mass in solar masses.
        start_freq_hz (float): Start frequency in Hz.

    Returns:
        float: Maximum allowable simulation time in seconds.
    """

    solar_mass = 1.988e30       # solar mass in kg
    return 5/256 * (np.pi)**(-8/3) * (constants.G * M_b * solar_mass / (2**(1/5) * (constants.c)**3))**(-5/3) * (start_freq_hz**(-8/3) - (2.2e3 / M_b)**(-8/3))

def make_freq_sweep(
    f_start_hz: float,
    M_b: float,
    sweep_rate_hz_per_s: float | None) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """
    Build functions for instantaneous frequency and accumulated sweep versus time.
    Args:
        f_start_hz (float): Start frequency in Hz.
        M_b (float): Binary mass in solar masses.
        sweep_rate_hz_per_s (float | None): Constant sweep rate in Hz/s, or None for dynamic PN-inspired sweep.

    Returns:
        Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]: (freq_at_t_fn, sweep_at_t_fn), both mapping time vector (s) to arrays.
    """

    # Constant sweep case
    if sweep_rate_hz_per_s is not None:
        def freq_at_t_fn(t: np.ndarray) -> np.ndarray:
            t = np.asarray(t, dtype=float)
            return f_start_hz + sweep_rate_hz_per_s * t

        def sweep_at_t_fn(t: np.ndarray) -> np.ndarray:
            t = np.asarray(t, dtype=float)
            return np.full_like(t, sweep_rate_hz_per_s, dtype=float)

        return freq_at_t_fn, sweep_at_t_fn
    
    # Dynamic sweep case
    solar_mass = 1.988e30       # solar mass in kg

    C = (constants.G * M_b * solar_mass / ((2.0**(1/5)) * (constants.c**3)))
    A = (256.0/5.0) * (np.pi**(8.0/3.0)) * (C**(5.0/3.0))
    B = (1.0/32.0) * (np.pi**(-8.0/3.0)) * (C**(-5.0/3.0))

    def freq_at_t_fn(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        term = (f_start_hz**(-8.0/3.0)) - A * t
        return np.power(term, -3.0/8.0)

    def sweep_at_t_fn(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        f_t = freq_at_t_fn(t)
        return B * (f_start_hz**(-5.0/3.0) - f_t**(-5.0/3.0))

    return freq_at_t_fn, sweep_at_t_fn

def effective_Q_factor(M_b: float, cav_f0: float, Q_cav: float):
    """
    Estimate the number of GW cycles within the cavity bandwidth and report effective Q factor. Returns Q_cav if Q_cav > N_cyc, else returns N_cyc.
    Args:
        M_b (float): Binary mass in solar masses.
        cav_f0 (float): Cavity resonance frequency in Hz.
        Q_cav (float): Cavity Q-factor.

    Returns:
        float: Effective Quality factor (min(Q_cav, N_cyc)).
    """

    f_max = cav_f0 * (1 + 1/Q_cav)
    f_min = cav_f0 * (1 - 1/Q_cav)
    solar_mass = 1.988e30       # solar mass in kg
    N_cycles = 1/(32 * (np.pi)**(8/3)) * (constants.G * M_b * solar_mass / (2**(1/5) * constants.c**3))**(-5/3) * (f_min**(-5/3) - f_max**(-5/3))
    if N_cycles < Q_cav:
        print("Cavity not fully rung up. Effective quality factor:", round(N_cycles))
        return N_cycles
    else:
        return Q_cav

def signal_shape_vs_IQ_capture(fs_cx_hz: float, signal_phase: np.ndarray, fc_hz: float, t_s: np.ndarray, IQ_power: np.ndarray, t_min: float, t_max: float):
    """
    Plot phase-alignment terms and IQ power over a selected time window to visualize power capture.
    Look at the signal shape to check if it's in or out phase between a fixed time intervall t_min and t_max.
    Test with different RSA BW to see how the IQ sampling can loose power by filtering out frequencies (and the power stored in them) induced by mixing the signal with the local oscillator and then applying the bandpass filter (enforcing the bandwidth of the RSA).
    If the upper and lower plot don't look the same you're filtering out power - also visible as "straight" or "not noisy" line in the log-scale signal power vs IQ power plot.

    Args:
        fs_cx_hz (float): Complex sample rate in samples per second.
        signal_phase (np.ndarray): Instantaneous signal phase in radians.
        fc_hz (float): Local-oscillator frequency in Hz.
        t_s (np.ndarray): Time vector in seconds.
        IQ_power (np.ndarray): IQ-derived power in watts.
        t_min (float): Window start time in seconds.
        t_max (float): Window end time in seconds.

    Returns:
        None: Displays phase and power plots over the selected interval.
    """

    t_min = int(t_min * fs_cx_hz)
    t_max = int(t_max * fs_cx_hz)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    fig.canvas.manager.set_window_title("Phase alignments and Power Comparison")

    ax1.plot(t_s[t_min:t_max],
             (np.sin(signal_phase)[t_min:t_max] * np.sin(2.0 * np.pi * fc_hz * t_s)[t_min:t_max])**2 + (np.sin(signal_phase)[t_min:t_max] * np.cos(2.0 * np.pi * fc_hz * t_s)[t_min:t_max])**2,
             label = r"$\sin(F(t))\cdot (\sin^2(2 \pi \cdot f_\mathrm{LO} t) + \cos^2(2 \pi \cdot f_\mathrm{LO} t))$")
    ax1.legend(loc='lower left')
    ax1.set_xlabel("Time [s]")
    ax1.set_yscale('log')
    ax1.set_title(str(round(t_min/fs_cx_hz,2)))

    ax2.plot(t_s[t_min:t_max], IQ_power[t_min:t_max], label = "$P = (I^2 + Q^2) / 50 \Omega$")
    ax2.legend(loc='lower left')
    ax2.set_yscale('log')
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Signal Power in W")
    ax2.set_title("IQ and Signal Power ("+str(round(t_min/fs_cx_hz,2))+")")

def compute_photon_count(distance: float | np.ndarray, M_b: float | np.ndarray, cav_f0: float, Q_factor: float, cav_volume: float, overlap_eta: float, mag_field: float, antenna_coupling: float, print_isco_warning: bool = True):
    """
    Compute deposited GW-induced energy and corresponding photon number for a given binary mass and distance.
    Works for scalar inputs and array-valued (vectorized) inputs over distance and mass.
    Args:
        distance (float | np.ndarray): Source distance in parsecs
        M_b (float | np.ndarray): Binary mass in solar masses.
        cav_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (float): Effective cavity Q-factor.
        cav_volume (float): Cavity volume in m^3.
        overlap_eta (float): Mode overlap factor.
        mag_field (float): Magnetic field in Tesla.
        antenna_coupling (float): Antenna coupling factor.
        print_isco_warning (bool): Whether to print warning if the ISCO frequency of any input mass lies below the f0. (True by default)

    Returns:
        tuple[np.ndarray | float, float, np.ndarray | float]:
            calculated_energy:
                Expected GW energy in J.
            single_photon_E:
                Energy of one photon at the cavity resonance frequency in J.
            photon_count:
                Expected photon number (integer), with entries set to zero where the ISCO < f0.
    """
    solar_mass = 1.988e30

    def compute_integral(f0, Q):
        a = f0 - f0 / (2.0 * Q)
        b = f0 + f0 / (2.0 * Q)

        def integrand(f):
            num = -1j * f**2
            den = f0**2 - f**2 - 1j * f * f0 / Q
            return f**(2.0/3.0) * np.abs(num / den)

        result, _ = quad(integrand, a, b)
        
        return result

    integral = compute_integral(cav_f0, Q_factor)
    single_photon_E = constants.Planck * cav_f0

    A_factor = (
        (1e-29 * 1 / distance * (M_b / 1e-11)**(5/3) * (2 * np.pi * 1e-9)**(2/3))**2
        * antenna_coupling / (antenna_coupling + 1)
        * (2 * np.pi)**3
        * cav_volume**(5/3)
        * (overlap_eta * mag_field)**2
        * constants.epsilon_0)

    alpha = (
        96 / 5
        * (np.pi)**(8/3)
        * (constants.gravitational_constant * M_b * solar_mass
        * 1 / (2**(1/5) * (constants.speed_of_light)**3))**(5/3))

    calculated_energy = A_factor / alpha * integral
    photon_count = calculated_energy / single_photon_E
    photon_count = np.floor(photon_count).astype(int)

    isco_freq = 2.2e3 / M_b

    mask = isco_freq < cav_f0 * (1 + 1/(2*Q_factor))

    # Zero photons if GW frequency of merger can't reach cavity resonance frequency (plus half resonance BW)
    calculated_energy = np.where(mask, 0, calculated_energy)
    photon_count      = np.where(mask, 0, photon_count)

    if print_isco_warning and np.any(mask):
        print(f"GW emitted by PBH merger of mass M_b = {M_b:.0e} solar masses will not reach cavity resonance frequency of {cav_f0/1e9:.1f} GHz. ISCO: {isco_freq/1e9:.1e} GHz")

    return calculated_energy, single_photon_E, photon_count

def plot_photon_colormap(distance_bounds: tuple[float, float], M_b_bounds: tuple[float, float], cav_f0: float, Q_factor: float, cav_volume: float, overlap_eta: float, mag_field: float, antenna_coupling: float, n_distance: int = 100, n_M_b: int = 100):
    """
    Generate a 2D colormap of the expected number of photons as a function of merger mass and distance.
    Args:
        distance_bounds (tuple[float, float]): Minimum and maximum source distance in parsecs (log-spaced sampling).
        M_b_bounds (tuple[float, float]): Minimum and maximum PBH mass in solar masses (log-spaced sampling).
        cav_f0 (float): Cavity resonance frequency in Hz.
        Q_factor (float): Effective cavity Q-factor.
        cav_volume (float): Cavity volume in m^3.
        overlap_eta (float): Mode overlap factor.
        mag_field (float): Magnetic field in Tesla.
        antenna_coupling (float): Antenna coupling factor.
        n_distance (int): Number of sampling points along the distance axis (default: 100).
        n_M_b (int): Number of sampling points along the mass axis (default: 100).

    Returns:
        None: Displays a colormap of the expected photon number over the (distance, mass) parameter space, including ISCO cutoff indication when relevant.
    """

    d_min, d_max = distance_bounds
    mb_min, mb_max = M_b_bounds

    distances = np.logspace(np.log10(d_min), np.log10(d_max), n_distance)
    M_bs      = np.logspace(np.log10(mb_min), np.log10(mb_max), n_M_b)
    D, M = np.meshgrid(distances, M_bs)

    _, _, photon_count = compute_photon_count(
        distance=D,
        M_b=M,
        cav_f0=cav_f0,
        Q_factor=Q_factor,
        cav_volume=cav_volume,
        overlap_eta=overlap_eta,
        mag_field=mag_field,
        antenna_coupling=antenna_coupling,
        print_isco_warning=False)

    ############ Plot ############
    fig, ax = plt.subplots(num="Photon color map")

    c = ax.pcolormesh(distances, M_bs, photon_count, shading='auto', norm=LogNorm())
    
    ax.set_xscale('log')
    ax.set_yscale('log')

    ax.set_xlabel("Distance [pc]")
    ax.set_ylabel(r"$M_b$ [solar masses]")
    cb = fig.colorbar(c, ax=ax)
    cb.set_label("Number of photons")

    M_isco = 2.2e3 / cav_f0 * (1 + 1/(2*Q_factor))

    if M_isco < M_bs.max():
        ax.axhline(M_isco, color="r")
        ymax = ax.get_ylim()[1]
        ax.axhspan(M_isco, ymax, color="r", alpha=0.2, label=f"PBH too heavy to emit $f_0 =${cav_f0/1e9:.1f} GHz GW")
        ax.set_ylim(top=ymax)

    plt.legend(loc="lower right")
