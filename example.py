from GWsignal_simul import *

# personal plotting preferences
plt.rcParams['figure.figsize'] = (16, 9)
plt.rcParams['figure.dpi'] = 80
plt.rcParams['font.size'] = 20
plt.rcParams['figure.autolayout'] = True

def main():
    ###################################################################### INITIALIZATION WITH YOUR SPECIFICS ######################################################################
    
    # =========================
    # SIGNAL GENERATION
    # =========================
    f_start_hz          = 10e9-5e6          # RF start frequency at t=0 (Hz)

    distance            = 1                 # in pc
    M_b                 = 1e-14             # in solar masses
    
    # set both to "None" to calculate dynamically via the PBH mass and distance to merger event
    # sweep_rate_hz_per_s = 10e6              # assumed constant frequency change (in Hz/s)
    # h0                  = 1e-20             # assumed strain
    sweep_rate_hz_per_s = None            # calculated dynamically
    h0                  = None            # calculated dynamically


    # Cavity parameters
    cav_f0              = 10e9                              # resonance frequency
    Q_cav               = 90000                             # Q-factor
    cav_volume          = 100000 * (constants.milli)**3     # Volume
    overlap_eta         = 1                                 # mode overlap factor eta
    mag_field           = 12                                # Tesla
    antenna_coupling    = 1                                 # antenna coupling factor beta

    # =========================
    # RSA (read-out)
    # You can optimize the center frequency and bandwidth to the resonance of your cavity.
    # For example: With cav_f0 = 10GHz a good choice is 9.997 GHz +- 20 MHz (fc_hz = 10e9-3e6, BW_hz = 20e6)
    # =========================
    fc_hz        = 10e9-3e6            # analyzer center frequency (Hz) = local oscillator (LO) frequency
    BW_hz        = 10e6                # analysis bandwidth (Hz) - for example maximum of Tektronix RSA518 (used in Mainz) is 40MHz (BW_hz = 40e6)
    RSA_sampling = 112e6               # reference sample rate @ 40 MHz BW in MS/s for Tektronix RSA518 used in Mainz
    duration_s   = 1                   # acquisition time (s)
    impedance    = 50                  # in Ohm
    T_sys        = 0                   # in K (0 to not add any thermal noise)


    fs_cx_hz = RSA_sampling * (BW_hz / 40e6) * 0.5                              # complex sample rate (IQ pairs per second) for given bandwidth
    Q_factor = effective_Q_factor(M_b=M_b, cav_f0=cav_f0, Q_cav=Q_cav)          # returns the smaller of loaded Q factor and GW cycles in cavity



    ######################################################################## Simulate IQ Data for 1 cavity ########################################################################
    # Simulate 1 Cavity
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
        T_sys=T_sys,
        plot_BW_effect=True,
        start_sec_low=0.2,
        start_sec_high=0.6,
        intervall_sec=0.05)
    IQ_power = (I**2 + Q**2) / impedance
    ######################################################################## Simulate IQ Data for 1 cavity ########################################################################





    # ############################################## Simulate n cavities with True/ False phase alignment of the signal in the cavities #############################################
    # n_cavities = 10
    # phase_alignment = True
    # t_s, I, Q = n_cavities_iq_samples(rsa_sample_iq,
    #                                   f_start_hz=f_start_hz,
    #                                   sweep_rate_hz_per_s=sweep_rate_hz_per_s,
    #                                   cavity_f0=cav_f0,
    #                                   Q_factor=Q_factor,
    #                                   fc_hz=fc_hz,
    #                                   BW_hz=BW_hz,
    #                                   fs_cx_hz=fs_cx_hz,
    #                                   duration_s=duration_s,
    #                                   cav_volume=cav_volume,
    #                                   overlap_eta=overlap_eta,
    #                                   mag_field=mag_field,
    #                                   antenna_coupling=antenna_coupling,
    #                                   impedance=impedance,
    #                                   M_b=M_b,
    #                                   distance=distance,
    #                                   h0=h0,
    #                                   T_sys=T_sys,
    #                                   n=n_cavities,
    #                                   signal_phase_alignment=phase_alignment)
    # IQ_power = (I**2 + Q**2) / impedance
    # ############################################## Simulate n cavities with True/ False phase alignment of the signal in the cavities #############################################



    ############################################# Simulate the GW signal (enhanced by the cavity) - direct sampling (no IQ/RSA sampling) ############################################
    signal = voltage_cav_enhanced_at_t(f_start_hz=f_start_hz,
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
    signal_freq, signal_E_field, signal_phase, f_dot_at_t = freq_and_signalshape_at_t(f_start_hz = f_start_hz, sweep_rate_hz_per_s=sweep_rate_hz_per_s, t_in_s=t_s, M_b=M_b)
    calculated_energy, single_photon_E, photon_count = compute_photon_count(
        distance=distance,
        M_b=M_b,
        cav_f0=cav_f0,
        Q_factor=Q_factor,
        cav_volume=cav_volume,
        overlap_eta=overlap_eta,
        mag_field=mag_field,
        antenna_coupling=antenna_coupling)
    print(f"Deposited Energy in resonance band:     {calculated_energy:.2e} J")
    print(f"Energy of one photon in resonance band: {single_photon_E:.2e} J")
    print(f"Number of photons in resonance band:    {photon_count}")
    ############################################# Simulate the GW signal (enhanced by the cavity) - direct sampling (no IQ/RSA sampling) ############################################


    ################################################################################################################################################################################
    ################################################################################### PLOTTING ###################################################################################
    ################################################################################################################################################################################

    # power_vs_sweep_rate(f_start_hz=f_start_hz,
    #                         cavity_f0=cav_f0,
    #                         Q_factor=Q_factor,
    #                         fc_hz=fc_hz,
    #                         BW_hz=BW_hz,
    #                         fs_cx_hz=fs_cx_hz,
    #                         duration_s=duration_s,
    #                         sim_range=np.arange(100_000_000, 1_031_000_000, 100_000_000, dtype=int),
    #                         cav_volume=cav_volume,
    #                         overlap_eta=overlap_eta,
    #                         mag_field=mag_field,
    #                         antenna_coupling=antenna_coupling,
    #                         impedance=impedance,
    #                         M_b=M_b,
    #                         distance=distance,
    #                         h0=h0,
    #                         T_sys=T_sys)

    # plot_signal_freq_change(t_s=t_s, sweep_rate_hz_per_s=sweep_rate_hz_per_s, signal_phase=signal_phase, f_start_hz=f_start_hz, f_dot_at_t=f_dot_at_t, freq_unit="MHz")

    # plot_I_and_Q(t_s=t_s, I=I, Q=Q)

    # plot_phase(t_s=t_s, I=I, Q=Q)

    # plot_signal_freq_and_strain(t_s=t_s, signal_freq=signal_freq, M_b=M_b, distance=distance, h0=h0, freq_unit="MHz")

    # plot_integration_time_vs_merger_mass(cav_f0=cav_f0, Q_factor=Q_factor, min_mass_power= -21, max_mass_power = -5)

    # plot_signal_in_Volts(t_s=t_s, signal_E_field=signal_E_field, signal_freq=signal_freq, cav_f0=cav_f0, Q_factor=Q_factor, freq_unit="MHz", power_scaling="linear")

    # plot_IQ_over_signal_power(t_s=t_s, signal_power=signal_power, IQ_power=IQ_power, signal_freq=signal_freq, cav_f0=cav_f0, Q_factor=Q_factor, masking_factor=1e15, freq_unit="MHz", power_scaling="linear")

    plot_signal_and_IQ_power(t_s=t_s, signal_power=signal_power, IQ_power=IQ_power, signal_freq=signal_freq, cav_f0=cav_f0, Q_factor=Q_factor, freq_unit="MHz", power_scaling="log")

    # plot_IQ_power_MA(t_s=t_s, IQ_power=IQ_power, int_time_in_s=0.01, scaling="linear")

    distance_bounds = (1e-10, 1e-5)    # in pc
    M_b_bounds      = (1e-10, 1e-6)    # in solar masses
    plot_photon_colormap(
        distance_bounds=distance_bounds,
        M_b_bounds=M_b_bounds,
        cav_f0=cav_f0,
        Q_factor=Q_factor,
        cav_volume=cav_volume,
        overlap_eta=overlap_eta,
        mag_field=mag_field,
        antenna_coupling=antenna_coupling,
        n_distance=1000,
        n_M_b=1000)



    # ########################################################################################################################################################################
    # # for f_start_hz = 10e9-5e6 , sweep_rate_hz_per_s = 10e6, cav_f0 = 10e9, fc_hz = 10e9-3e6, BW_hz = 10e6, duration_s = 1 and enough signal strength without noise you can
    # # observe the three kinds of RSA alignment:
    # #     0.23s (in phase, we want that)
    # #     0.63s and 0.83s (out of phase, losing signal power due to too small RSA read out bandwidth)

    # cut_duration = 0.01 * 1e-3              # in ms (1e3 converts to s))

    # t_min=0.23
    # t_max=t_min + cut_duration
    # signal_shape_vs_IQ_capture(fs_cx_hz=fs_cx_hz, signal_phase=signal_phase, fc_hz=fc_hz, t_s=t_s, IQ_power=IQ_power, t_min=t_min, t_max=t_max)
    
    # t_min=0.63
    # t_max=t_min + cut_duration
    # signal_shape_vs_IQ_capture(fs_cx_hz=fs_cx_hz, signal_phase=signal_phase, fc_hz=fc_hz, t_s=t_s, IQ_power=IQ_power, t_min=t_min, t_max=t_max)

    # t_min=0.83
    # t_max=t_min + cut_duration
    # signal_shape_vs_IQ_capture(fs_cx_hz=fs_cx_hz, signal_phase=signal_phase, fc_hz=fc_hz, t_s=t_s, IQ_power=IQ_power, t_min=t_min, t_max=t_max)

    # plot_power_and_phase(t_s=t_s, I=I, Q=Q, signal_power=signal_power, IQ_power=IQ_power, signal_freq=signal_freq, cav_f0=cav_f0, Q_factor=Q_factor, freq_unit="MHz", power_scaling="log")
    # ########################################################################################################################################################################



    plt.show()


if __name__ == "__main__":
    main()