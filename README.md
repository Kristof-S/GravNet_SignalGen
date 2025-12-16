<a id="readme-top"></a>



<br />
<div align="center">
  <a href="https://gitlab.uni-bonn.de/grp_gravnet/signalgeneration">
    <img src="images/gravnet_logo.png">
  </a>

<h3 align="center">GWsignal_simul</h3>

  <p align="center">
    Simulation and visualization tools for cavity-enhanced gravitational-wave RF signals and IQ readout.
  </p>
</div>





<summary>Table of Contents</summary>
<ol>
    <li><a href="#about-the-project">About The Project</a></li>
    <li><a href="#getting-started">Getting Started</a></li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <!-- <li><a href="#citation">Citation</a></li> -->
    <li><a href="#contact">Contact</a></li>
    <li><a href="#sources">Sources</a></li>
</ol>








## About The Project

`GWsignal_simul` is a lightweight Python toolkit to simulate gravitational-wave–induced RF signals in a resonant cavity and their readout via IQ sampling (e.g., with a real-time spectrum analyzer).

It provides:

- **Signal & cavity modeling**
  - Generation of cavity-enhanced RF voltages from a compact binary system (e.g. PBHs).
  - Newtonian inspiral–style frequency evolution (dynamic chirps) or constant sweep rates.
  - Gravitational-wave strain models as functions of the mass of and distance to a PBH merger, and the observed frequency range.

- **IQ sampling & readout**
  - A realistic IQ acquisition chain: mixing to baseband, band-limited filtering, and complex sampling.
  - Optional diagnostics for bandwidth-induced power loss.

- **Analysis & visualization**
  - Plotting helpers for:
    - I/Q time series and phase.
    - True signal power vs. IQ-derived power.
    - Instantaneous frequency and sweep rate.
    - Signal strain and frequency vs. time.
    - Effective integration time vs. merger mass.
  - Tools to explore multiple cavity combinations and phase alignment effects.

The package ships with an `example.py` file that acts as a full end-to-end demo: from defining physical parameters and hardware settings to simulating the data and generating plots.

You can adapt this code to:

- Test different cavity parameters (frequency, quality factor, volume, coupling).
- Explore different GW source parameters (mass, distance).
- Optimize readout bandwidth, center frequency, and integration times.
<p align="right">(<a href="#readme-top">back to top</a>)</p>







### Built With

* [![Python][Python]][Python-url]
* [![NumPy][NumPy]][NumPy-url]
* [![SciPy][SciPy]][SciPy-url]
* [![Matplotlib][Matplotlib]][Matplotlib-url]
* [![tqdm][tqdm]][tqdm-url]
<p align="right">(<a href="#readme-top">back to top</a>)</p>







## Getting Started

This section describes how to set up the project locally and run the provided example simulation.




### Prerequisites

You will need:

* Python 3.10+  
* `pip` (Python package manager)



### Installation

1. Clone the repository or download the source from GitLab. Then use pip for installing and uninstalling `GWsignal_simul`.

       pip install -r requirements.txt
       pip install .

2. Verify that you can import the package in Python

       python -c "from GWsignal_simul import rsa_sample_iq, voltage_cav_enhanced_at_t; print('Import OK')"

    If the command returns without any error you should be able to use the package, or run the provided example script showcasing some of the available tools.

3. (Optional) Run the example script

       python example.py

   This will:
   - Simulate a cavity-enhanced GW signal.
   - Perform IQ sampling with RSA-like bandwidth and filtering.
   - Plot the comparison between true signal power and IQ-derived power.
   - Plot the difference between a readout period where IQ sampling and source are in phase and out of phase.
<p align="right">(<a href="#readme-top">back to top</a>)</p>












## Usage

The example.py contains all availlable tools and plots, most of which are deactivated (commented out) in the PLOTTING section of the script. For the IQ readout it chooses parameters consistent with the Tektronix RSA518 used in the SUPAX experiment.

Here is a more minimal example showing the core functions. This will:

1. Define physical and hardware parameters.
2. Simulate IQ data.
3. Generate plots comparing “true” signal power to IQ-derived power.

```
    from GWsignal_simul import *

    # --- Source parameters ---
    f_start_hz          = 10e9 - 5e6      # RF start frequency at t = 0 [Hz]
    distance            = 1.0             # source distance [pc]
    M_b                 = 1e-14           # binary mass [solar masses]
        # script calculates frequency change and strain 
        # based on merger mass and distance
    sweep_rate_hz_per_s = None            
    h0                  = None

    # --- Cavity parameters ---
    cav_f0           = 10e9                           # cavity resonance [Hz]
    Q_cav            = 90000                          # cavity loaded Q-factor
    cav_volume       = 100000 * (constants.milli)**3  # cavity volume [m^3]
    overlap_eta      = 1.0                            # mode overlap factor eta
    mag_field        = 12.0                           # magnetic field [T]
    antenna_coupling = 1.0                            # antenna coupling factor

    # --- RSA / readout parameters ---
    fc_hz      = 10e9 - 3e6   # RSA center frequency [Hz]
    BW_hz      = 10e6         # analysis bandwidth [Hz]
    RSA_fs_ref = 112e6        # reference sampling [samples/s] @ 40 MHz BW
    duration_s = 1.0          # acquisition time [s]
    impedance  = 50.0         # system impedance [Ohm]
    T_sys      = 0.0          # system temperature [K] (set to 0 by default)

    fs_cx_hz = RSA_fs_ref * (BW_hz / 40e6) * 0.5
    
    # calculate minimum of loaded Q-factor and number of source cycles near
    # cavity peak --> relevant for high Q-factors and very dynamic sources 
    Q_factor = effective_Q_factor(M_b=M_b, cav_f0=cav_f0, Q_cav=Q_cav)

    # --- Simulate IQ data ---
    t_s, I, Q = rsa_sample_iq(
        voltage_fn=voltage_cav_enhanced_at_t,
        f_start_hz=f_start_hz,
        sweep_rate_hz_per_s=sweep_rate_hz_per_s,
        cavity_f0=cav_f0,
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

    IQ_power = (I**2 + Q**2) / impedance

    # --- Simulate direct cavity voltage (not restrained by IQ readout) ---
    signal = voltage_cav_enhanced_at_t(
        f_start_hz=f_start_hz,
        sweep_rate_hz_per_s=sweep_rate_hz_per_s,
        t_in_s=t_s,
        cavity_f0=cav_f0,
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
        BW_hz=BW_hz)

    signal_power = np.array(signal)**2 / impedance

    signal_freq, signal_E_field, signal_phase, f_dot_at_t = freq_and_signalshape_at_t(
        f_start_hz=f_start_hz,
        sweep_rate_hz_per_s=sweep_rate_hz_per_s,
        t_in_s=t_s,
        M_b=M_b)

    # --- Plot comparison ---
    plot_signal_and_IQ_power(
        t_s=t_s,
        signal_power=signal_power,
        IQ_power=IQ_power,
        signal_freq=signal_freq,
        cav_f0=cav_f0,
        Q_factor=Q_factor,
        freq_unit="MHz",
        power_scaling="log")

    plt.show()
```

Additional capabilities (see `example.py`):

- Simulate and compare **multiple cavities** with or without signal phase alignment:
  - `n_cavities_iq_samples(...)`
- Explore how much power is generated dependent on the sweep rate and how much is lost due to the IQ sampling:
  - `power_vs_sweep_rate(...)`
- Visualize **frequency change rate**, **strain**, and **integration time vs merger mass**:
  - `plot_signal_freq_change(...)`
  - `plot_signal_freq_and_strain(...)`
  - `plot_integration_time_vs_merger_mass(...)`
- Diagnose **bandwidth-dependent power loss** by setting `plot_BW_effect=True` in `rsa_sample_iq` and providing necessary parameters:
  - `rsa_sample_iq(..., plot_BW_effect=True, ...)`
- Plot narrow zoom into the **signal time series**:
  - `signal_shape_vs_IQ_capture(...)`

_For more details and examples, please refer to `example.py` and the inline docstrings in `GWsignal_simul`._
<p align="right">(<a href="#readme-top">back to top</a>)</p>












## Contributing

If you spot a mistake, run into an unexpected error or have a suggestions that would improve this package, please reach out to me via e-mail or Mattermost. Any contributions are **greatly appreciated**.
<p align="right">(<a href="#readme-top">back to top</a>)</p>









## License

Distributed under the MIT License. See `LICENSE` for more information.  
<p align="right">(<a href="#readme-top">back to top</a>)</p>






<!--
## Citation

If you use **GWsignal_simul** in academic work, please cite the following:

* **PhD Thesis**: Tim Schneemann, Title of Thesis (tba), Johannes Gutenberg-Universität Mainz, 2026. (Full citation once published)

**Relevant papers**
* A. Author et al., *Paper Title*
* B. Author et al., *Paper Title*

BibTeX entries will be added when available.
<p align="right">(<a href="#readme-top">back to top</a>)</p>
-->

## Contact

* Tim Schneemann - tschneem@students.uni-mainz.de (until 07/2026)
* Kristof Schmieden - kristof.schmieden@cern.ch
* Project Link: [https://gitlab.uni-bonn.de/grp_gravnet/signalgeneration](https://gitlab.uni-bonn.de/grp_gravnet/signalgeneration)

<p align="right">(<a href="#readme-top">back to top</a>)</p>








## Sources

The physics behind this package is mostly based on:
* [A. Berlin, et al., "Detecting High-Frequency Gravitational Waves with Microwave Cavities"](https://arxiv.org/abs/2112.11465)
* [M. Maggiore, "Gravitational Waves. Vol. 1: Theory and Experiments"](https://doi.org/10.1093/acprof:oso/9780198570745.001.0001)
* [C. Gatti, et al., "Cavity Detection of Gravitational Waves: Where Do We Stand?"](https://arxiv.org/abs/2403.18610) (effective Q-factor)

<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- Tech badges -->
[Python]: https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[NumPy]: https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white
[NumPy-url]: https://numpy.org/
[SciPy]: https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white
[SciPy-url]: https://scipy.org/
[Matplotlib]: https://img.shields.io/badge/Matplotlib-013243?style=for-the-badge&logo=matplotlib&logoColor=white
[Matplotlib-url]: https://matplotlib.org/
[tqdm]: https://img.shields.io/badge/tqdm-progress-4B8BBE?style=for-the-badge
[tqdm-url]: https://tqdm.github.io/