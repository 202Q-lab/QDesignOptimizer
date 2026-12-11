"""Physical targets of the chip_qdo demo (Hz)."""

PARAM_TARGETS = {
    "resonator_R1_freq": 5.2e9,
    "resonator_R1_kappa": 0.6e6,
    "resonator_R2_freq": 4.9e9,
    "resonator_R2_kappa": 0.4e6,
}

# How close each must come: a fraction, or {"abs": ...} in Hz. A loop
# stops on a target that has one (study_sequences/tune_R1_kappa_loop.yaml).
PARAM_SPECS = {
    "resonator_R1_freq": {"tolerance": {"abs": 20e6}},
    "resonator_R1_kappa": {"tolerance": 0.05},
    "resonator_R2_freq": {"tolerance": {"abs": 20e6}},
    "resonator_R2_kappa": {"tolerance": 0.05},
}
