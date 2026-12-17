#!/usr/bin/env python3
"""
Every number the Strata insertion simulator uses, with where it came from.

Each parameter carries a `kind`:

  datasheet    published by the part's manufacturer or seller
  literature   measured value from a cited paper or standard
  derived      computed from datasheet / literature / CAD values by the formula in `note`
  setting      a choice the team makes in firmware or test protocol (not data)
  assumed      no source found; a placeholder to replace with a bench measurement

Run `python3 params.py` to write parameter_provenance.csv and print the count per kind.
Change values without editing this file by passing `--override my_values.json` to the simulator
(a JSON object of {"key": value}).
"""
import csv
import json
import math
from dataclasses import dataclass

REFS = {
    "SEBRO2022": "Sebro R. Statistical estimation of deltoid subcutaneous fat pad thickness: implications for needle "
                 "length for vaccination. Sci Rep 2022 (386 patients; men 9.6 mm, women 15.5 mm; regression Model 2). "
                 "https://pmc.ncbi.nlm.nih.gov/articles/PMC8776900",
    "POLAND1997": "Poland GA et al. Determination of deltoid fat pad thickness: implications for needle length in adult "
                  "immunization. JAMA 1997. https://pubmed.ncbi.nlm.nih.gov/9169899/",
    "THAI2023": "Deltoid MRI study, 509 shoulders. Front Immunol 2023. "
                "https://pmc.ncbi.nlm.nih.gov/articles/PMC10757374/",
    "LAURENT2007": "Laurent A et al. Echographic measurement of skin thickness in adults by high frequency ultrasound. "
                   "Vaccine 2007;25(34):6423-6430. https://doi.org/10.1016/j.vaccine.2007.05.046",
    "IM5MM": "Needle length for intramuscular deltoid injection, 5 mm minimum muscle penetration. "
             "https://pmc.ncbi.nlm.nih.gov/articles/PMC4223174/",
    "VANGERWEN2012": "van Gerwen DJ, Dankelman J, van den Dobbelsteen JJ. Needle-tissue interaction forces: a survey of "
                     "experimental data. Med Eng Phys 2012. https://www.sciencedirect.com/science/article/abs/pii/S1350453312000938",
    "OKAMURA2004": "Okamura AM, Simone C, O'Leary MD. Force modeling for needle insertion into soft tissue. "
                   "IEEE Trans Biomed Eng 2004;51(10). https://www.researchgate.net/publication/8225839",
    "KHADEM2016": "Khadem M, Rossa C, Sloboda RS, Usmani N, Tavakoli M. Mechanics of tissue cutting during needle "
                  "insertion in biological tissue. IEEE RA-L 2016. https://www.biomechatronics.ca/publications/publies/RAL2016_3.pdf",
    "FUKUSHIMA2014": "Fukushima Y, Naemura K. Estimation of the friction force during the needle insertion using the "
                     "disturbance observer and the recursive least square. ROBOMECH J 2014. "
                     "https://robomechjournal.springeropen.com/articles/10.1186/s40648-014-0014-7",
    "SUTURE2016": "Experiment study on puncture force between MIS suture needle and soft tissue. 2016. "
                  "https://www.sciencedirect.com/science/article/pii/S2405451816300101",
    "ETASR2023": "Investigation of the penetration force of disposable sterile needles (ISO 7864 test, 18G to 31G). "
                 "Eng Technol Appl Sci Res 2023. https://mail.etasr.com/index.php/ETASR/article/download/5459/2982",
    "LAYERFORCE": "Average puncture force by tissue: skin 6.0 N, subcutaneous fat 2.0 N, muscle 4.4 N, as quoted on the "
                  "ResearchGate page for 'Modeling the behavior of human body tissues on penetration'. Only the ratios are "
                  "used. Trace the primary source before publishing. https://www.researchgate.net/publication/323339081",
    "ACOUSTIC_A": "Speed of sound, density and impedance of skin, fat, muscle. https://pmc.ncbi.nlm.nih.gov/articles/PMC5126009",
    "ACOUSTIC_B": "Attenuation of skin, fat, muscle (Np/m/MHz), Table 3. https://pmc.ncbi.nlm.nih.gov/articles/PMC4521448/table/Tab3",
    "ACOUSTIC_C": "Tissue acoustic property table (cross-check). https://arxiv.org/pdf/2210.02446",
    "GAUGE": "Needle gauge chart, 23G: OD 0.6414 mm, ID 0.337 mm. https://www.ciamedical.com/23-gauge-needles",
    "ISO7864": "ISO 7864 needle tube length tolerance, 25 to 39 mm nominal: +1.5 / -2.5 mm (as tabulated by Sol-Millennium). "
               "https://www.ciamedical.com/sol-millennium-medical-112310-case-sol-m-hypodermic-needle-23g-1-1000-case",
    "BEVEL": "Hypodermic needle, 12 degree regular medical point. https://www.fishersci.com/shop/products/cadence-science-hypodermic-needles-3/14825F",
    "ADS1256": "TI ADS1256 datasheet SBAS288, input-referred noise tables. https://www.ti.com/lit/SBAS288",
    "DYMH103": "DYMH-103 miniature load cell specification. https://ksensors.co.kr/en/product/daysensor-dymh-103-miniature-load-cell",
    "AMT102": "Same Sky (CUI) AMT10 series datasheet: 48 to 2048 PPR, accuracy 0.25 degrees. "
              "https://www.sameskydevices.com/product/motion-and-control/rotary-encoders/incremental/modular/amt102-v",
    "PIC0RICK": "pic0rick specifications: 60 Msps 10-bit ADC, AD8331 7.5 to 55.5 dB, +/-25 V pulser. "
                "http://un0rick.cc/pic0rick and https://certification.oshwa.org/fr000023.html",
    "C109": "Evident (Olympus) Centrascan C109-RM contact transducer: 5 MHz, 0.5 in element (catalog value, check the "
            "test sheet shipped with the unit).",
    "XARM5": "UFactory xArm 5 technical specifications: repeatability +/-0.1 mm. "
             "https://docs.xarm.ufactory.cc/8.technical_specifications.html",
    "STAGE": "NEMA 11 T6 lead-screw stage, AliExpress item 3256813165833311 and matching seller listings: 50 mm stroke, "
             "2 mm lead option, 1.8 degree step, 0.07 N.m, 1 kg vertical load, screw precision 0.1 mm.",
    "TMC2209": "BigTreeTech TMC2209 V1.3 driver: up to 256 microsteps.",
    "PETG": "Prusament PETG technical data sheet: tensile modulus 1.5 +/- 0.1 GPa (printed, horizontal). "
            "https://www.3dprintergear.com.au/assets/files/technical-data-sheet%20(1).pdf",
    "HELIOS": "LUCID Helios2+ ToF camera: accuracy +/-4 mm (1250 mm mode), precision 1.0 mm at 0.5 m. "
              "https://thinklucid.com/product/helios2plus-time-of-flight-tof-ip67-3d-camera/",
    "CAD": "Team CTRL needle carriage CAD rev 2 (cad/build_carriage.py, config/carriage_geometry.yaml).",
}


@dataclass(frozen=True)
class Param:
    """One simulator parameter with its value, unit, kind (datasheet, literature, derived, setting, assumed) and source."""
    key: str
    value: float
    unit: str
    kind: str
    source: str
    note: str = ""


def _p(key, value, unit, kind, source="", note=""):
    """Create a Param, checking that its kind is one of the allowed tags."""
    assert kind in ("datasheet", "literature", "derived", "setting", "assumed"), kind
    return Param(key, value, unit, kind, source, note)


# ---------------------------------------------------------------- derived values, computed here
_NEEDLE_OD, _NEEDLE_ID, _NEEDLE_LEN, _E_STEEL = 0.6414, 0.337, 38.1, 200e3      # mm, mm, mm, N/mm^2
_I_NEEDLE = math.pi * (_NEEDLE_OD ** 4 - _NEEDLE_ID ** 4) / 64
_BEVEL_DEG = 12.0
_BEVEL_LEN = _NEEDLE_OD / math.tan(math.radians(_BEVEL_DEG))

_OD_18G = 1.27                                   # needle used by Khadem 2016 (and assumed for Okamura 2004)
_SCALE_23G = _NEEDLE_OD / _OD_18G                # contact width and circumference both scale with diameter
_CUT_MUSCLE = 0.5 * (0.6 + 1.4) * _SCALE_23G     # Khadem cutting force range 0.6 to 1.4 N at 18G
_FRIC_MUSCLE = 0.5 * (0.0051 + 0.0078) * _SCALE_23G
_R_SKIN, _R_FAT = 6.0 / 4.4, 2.0 / 4.4           # layer force ratios relative to muscle

_PUNCT_21G = (0.89 + 0.99 + 0.80 + 0.78 + 1.09 + 0.99 + 1.15 + 0.80 + 0.79 + 0.81) / 10
_PUNCT_25G = (0.82 + 0.75 + 0.81 + 0.76 + 0.85 + 0.76 + 0.84 + 0.80 + 0.84 + 0.75) / 10
_PUNCT_23G = _PUNCT_25G + (_NEEDLE_OD - 0.5144) / (0.8192 - 0.5144) * (_PUNCT_21G - _PUNCT_25G)

_OKA_A1, _OKA_A2 = 0.0480, 0.0052                # Okamura pre-puncture stiffness polynomial (liver)
_TENT_AT_PUNCTURE = 5.0                          # mm, Fukushima 2014 and SUTURE2016
_K1 = _PUNCT_23G / (_TENT_AT_PUNCTURE + (_OKA_A2 / _OKA_A1) * _TENT_AT_PUNCTURE ** 2)
_K2 = _K1 * _OKA_A2 / _OKA_A1

_LEAD, _STEP_DEG, _MICRO, _T_HOLD = 2.0, 1.8, 16, 0.07
_SCREW_MEAN_D, _SCREW_MU = 5.0, 0.2
_lam = math.atan(_LEAD / (math.pi * _SCREW_MEAN_D))
_phi = math.atan(_SCREW_MU / math.cos(math.radians(15.0)))
_SCREW_EFF = math.tan(_lam) / math.tan(_lam + _phi)
_THRUST = 2 * math.pi * _SCREW_EFF * _T_HOLD / (_LEAD * 1e-3)

_E_PETG, _ARM_W, _ARM_T, _ARM_L = 1500.0, 36.0, 4.0, 31.0      # N/mm^2, mm, mm, mm
_ARM_K = 3 * _E_PETG * (_ARM_W * _ARM_T ** 3 / 12) / _ARM_L ** 3

_LC_FS_N = 5.0 * 9.80665
_ADC_NOISE_UV = 0.365


def _z(c, rho):                                  # acoustic impedance, MRayl
    """Acoustic impedance in MRayl from sound speed c (m/s) and density rho (kg/m^3)."""
    return c * rho * 1e-6


_Z_GEL, _Z_SKIN, _Z_FAT, _Z_MUSCLE, _Z_TRAY = _z(1480, 1000), _z(1540, 1110), _z(1478, 950), _z(1547, 1050), 3.2


def _refl(z1, z2):
    """Pressure reflection coefficient at a boundary from impedance z1 into z2."""
    return (z2 - z1) / (z2 + z1)


_NP = 8.686 / 100                                # Np/m/MHz -> dB/cm/MHz

PARAMS = [
    # ------------------------------------------------------------------ arm
    _p("arm.repeatability_mm", 0.1, "mm", "datasheet", "XARM5",
       "Applied as a uniform +/- error on each axis for every move (probe pose, then needle pose)."),
    _p("arm.compliance_mm_per_N", 0.05, "mm/N", "assumed", "",
       "Deflection of the arm at the flange under axial needle load. Not published. Measure by pressing the flange on a scale."),
    _p("arm.probe_align_sd_deg", 0.3, "deg", "assumed", "",
       "How square the probe sits to the phantom surface. xArm publishes no orientation repeatability."),
    _p("camera.site_xy_sd_mm", 1.0, "mm", "assumed", "HELIOS",
       "Where on the phantom face the cell lands relative to the planned site, on the order of the Helios2+ precision "
       "(1.0 mm at 0.5 m). The camera is not in the depth chain."),
    # ------------------------------------------------------------------ carriage geometry (CAD)
    _p("cad.probe_ahead_of_tip_mm", 2.0, "mm", "derived", "CAD",
       "Probe face z 211.8 mm minus retracted needle tip z 209.8 mm."),
    _p("cad.probe_to_needle_offset_mm", 32.0, "mm", "derived", "CAD", "Lateral distance between needle axis and probe axis."),
    _p("cad.moving_mass_kg", 0.06404 + 0.040 + 0.01993, "kg", "derived", "CAD",
       "Stage carriage + arm, load cell, needle holder + syringe + needle (syringe empty)."),
    _p("cad.mass_below_load_cell_kg", 0.01993 + 0.020, "kg", "derived", "CAD",
       "Needle holder, syringe, needle, plus half the load cell body."),
    _p("carriage.compliance_mm_per_N", 1.0 / _ARM_K, "mm/N", "derived", "CAD, PETG",
       "Printed PETG arm as a cantilever: L = 31 mm (screw axis to needle axis), section 36 x 4 mm, E = 1.5 GPa. k = 3EI/L^3."),
    # ------------------------------------------------------------------ linear stage
    _p("stage.stroke_mm", 50.0, "mm", "datasheet", "STAGE"),
    _p("stage.lead_mm", _LEAD, "mm/rev", "datasheet", "STAGE", "T6x2 screw option."),
    _p("stage.step_deg", _STEP_DEG, "deg", "datasheet", "STAGE"),
    _p("stage.holding_torque_Nm", _T_HOLD, "N.m", "datasheet", "STAGE"),
    _p("stage.max_vertical_load_N", 9.81, "N", "datasheet", "STAGE", "1 kg."),
    _p("stage.lead_accuracy_mm", 0.1, "mm", "datasheet", "STAGE",
       "Listing: screw precision 0.1 mm. Modelled as a linear lead error of up to +/-0.1 mm over the 50 mm stroke, drawn "
       "once for this screw."),
    _p("stage.backlash_mm", 0.05, "mm", "assumed", "",
       "Not in the listing. Taken up when the axial needle force exceeds the weight of the moving parts. Measure with a dial indicator."),
    _p("stage.screw_efficiency", _SCREW_EFF, "-", "derived", "STAGE",
       "Trapezoidal thread, mean diameter 5 mm, lead 2 mm, friction coefficient 0.2 (assumed brass on steel)."),
    _p("stage.thrust_at_holding_torque_N", _THRUST, "N", "derived", "STAGE",
       "F = 2 pi eta T / lead. Used only as a stall check against the simulated needle force."),
    _p("driver.microsteps", _MICRO, "-", "setting", "TMC2209", "Travel per microstep = lead / (200 x microsteps) = 0.625 um."),
    _p("motion.speed_mm_s", 5.0, "mm/s", "setting", "",
       "Insertion speed. Same order as the cited force studies (3 to 5 mm/s)."),
    _p("motion.accel_mm_s2", 100.0, "mm/s^2", "setting", ""),
    _p("motion.dwell_s", 0.5, "s", "setting", "", "Logging continues this long after the stage stops."),
    # ------------------------------------------------------------------ encoder
    _p("encoder.ppr", 2048, "PPR", "datasheet", "AMT102", "DIP switch setting. Counts per rev = 4 x PPR."),
    _p("encoder.accuracy_deg", 0.25, "deg", "datasheet", "AMT102", "Modelled as a once-per-rev sinusoidal error."),
    # ------------------------------------------------------------------ needle and syringe
    _p("needle.od_mm", _NEEDLE_OD, "mm", "literature", "GAUGE", "23G."),
    _p("needle.id_mm", _NEEDLE_ID, "mm", "literature", "GAUGE"),
    _p("needle.length_mm", _NEEDLE_LEN, "mm", "datasheet", "", "23G x 1.5 in."),
    _p("needle.length_tol_plus_mm", 1.5, "mm", "literature", "ISO7864"),
    _p("needle.length_tol_minus_mm", 2.5, "mm", "literature", "ISO7864"),
    _p("needle.length_sd_mm", 0.3, "mm", "assumed", "ISO7864",
       "Needle-to-needle spread inside the ISO tolerance band. The standard gives the band, not the spread."),
    _p("needle.insertions_per_needle", 5, "-", "setting", "", "A fresh needle is fitted this often."),
    _p("needle.bevel_deg", _BEVEL_DEG, "deg", "literature", "BEVEL, ETASR2023", "Regular bevel. ETASR tested 11 +/- 2 degrees."),
    _p("needle.bevel_len_mm", _BEVEL_LEN, "mm", "derived", "BEVEL", "OD / tan(bevel angle)."),
    _p("needle.hub_clearance_mm", 3.0, "mm", "setting", "", "Needle length kept out of the tissue. Max insertion = length - clearance."),
    _p("needle.buckling_load_pinned_N", math.pi ** 2 * _E_STEEL * _I_NEEDLE / (0.7 * _NEEDLE_LEN) ** 2, "N", "derived", "GAUGE",
       "Euler load, fixed at the hub and pinned at the tissue, E = 200 GPa. A check, not used in the force model."),
    _p("needle.buckling_load_free_N", math.pi ** 2 * _E_STEEL * _I_NEEDLE / (2.0 * _NEEDLE_LEN) ** 2, "N", "derived", "GAUGE",
       "Euler load with the tip unsupported (before it enters the skin)."),
    # ------------------------------------------------------------------ load cell and ADC
    _p("loadcell.capacity_N", _LC_FS_N, "N", "datasheet", "DYMH103", "5 kg."),
    _p("loadcell.rated_output_min_mV_V", 1.0, "mV/V", "datasheet", "DYMH103"),
    _p("loadcell.rated_output_max_mV_V", 1.5, "mV/V", "datasheet", "DYMH103", "This unit's value is drawn once inside the range."),
    _p("loadcell.nonlinearity_frac_fs", 0.003, "-", "datasheet", "DYMH103", "0.3 % FS. Modelled as a parabolic bow, zero at 0 and FS."),
    _p("loadcell.cal_gain_sd", 0.005, "-", "assumed", "", "Residual gain error after a dead-weight calibration."),
    _p("adc.excitation_V", 5.0, "V", "setting", "ADS1256", "Bridge excitation from the ADS1256 module's 5 V rail."),
    _p("adc.vref_V", 2.5, "V", "datasheet", "ADS1256"),
    _p("adc.pga", 64, "-", "setting", "ADS1256"),
    _p("adc.rate_sps", 1000, "SPS", "setting", "ADS1256", "Also the logging rate for force and encoder."),
    _p("adc.noise_uV_rms", _ADC_NOISE_UV, "uV rms", "datasheet", "ADS1256", "Input-referred, 1000 SPS, PGA 64, buffer off."),
    _p("adc.bits", 24, "bit", "datasheet", "ADS1256"),
    _p("force.vibration_N_rms", 0.002, "N rms", "assumed", "", "Stepper vibration reaching the load cell while the stage moves."),
    # ------------------------------------------------------------------ ultrasound hardware
    _p("us.f0_Hz", 5e6, "Hz", "datasheet", "C109"),
    _p("us.element_mm", 12.7, "mm", "datasheet", "C109", "Sets how fast an echo fades as the reflecting interface tilts."),
    _p("us.frac_bandwidth", 0.6, "-", "assumed", "C109", "-6 dB fractional bandwidth. Read it off the transducer's test sheet."),
    _p("us.fs_Hz", 60e6, "Hz", "datasheet", "PIC0RICK"),
    _p("us.adc_bits", 10, "bit", "datasheet", "PIC0RICK"),
    _p("us.n_samples", 5400, "samples", "setting", "PIC0RICK", "90 us record, about 60 mm of tissue below the standoff."),
    _p("us.rx_gain", 8.0, "x", "setting", "PIC0RICK",
       "Fixed receive gain relative to a perfect-reflector echo filling the ADC. The AD8331 covers a 48 dB range."),
    _p("us.noise_rms", 0.0008, "rel.", "assumed", "",
       "Receiver noise relative to a perfect-reflector echo (about 62 dB single-shot SNR). Measure against a steel block in water."),
    _p("us.main_bang_amp", 1.5, "rel.", "assumed", "", "Transmit ring-down amplitude."),
    _p("us.main_bang_tau_s", 0.8e-6, "s", "assumed", "", "Transmit ring-down time constant."),
    _p("us.face_reflectivity", 0.5, "-", "assumed", "", "Reflection at the transducer face. Sets the standoff reverberation."),
    _p("standoff.thickness_mm", 10.0, "mm", "setting", "", "Gel standoff pad between probe face and skin."),
    _p("standoff.thickness_tol_mm", 0.5, "mm", "assumed", "", "Pad compression under probe contact, uniform +/-."),
    _p("standoff.c_m_s", 1480.0, "m/s", "assumed", "", "Water-based gel pad, taken as water at 20 C."),
    _p("standoff.rho_kg_m3", 1000.0, "kg/m^3", "assumed", "", "Water-based gel pad."),
    # ------------------------------------------------------------------ tissue acoustics
    _p("skin.c_m_s", 1540.0, "m/s", "literature", "ACOUSTIC_A"),
    _p("skin.rho_kg_m3", 1110.0, "kg/m^3", "literature", "ACOUSTIC_A"),
    _p("fat.c_m_s", 1478.0, "m/s", "literature", "ACOUSTIC_A", "ACOUSTIC_C lists 1450."),
    _p("fat.rho_kg_m3", 950.0, "kg/m^3", "literature", "ACOUSTIC_A"),
    _p("muscle.c_m_s", 1547.0, "m/s", "literature", "ACOUSTIC_A", "ACOUSTIC_C lists 1584."),
    _p("muscle.rho_kg_m3", 1050.0, "kg/m^3", "literature", "ACOUSTIC_A"),
    _p("skin.atten_dB_cm_MHz", 19.7 * _NP, "dB/cm/MHz", "literature", "ACOUSTIC_B", "19.7 Np/m/MHz."),
    _p("fat.atten_dB_cm_MHz", 7.0 * _NP, "dB/cm/MHz", "literature", "ACOUSTIC_B", "7 Np/m/MHz. ACOUSTIC_C lists 0.63."),
    _p("muscle.atten_dB_cm_MHz", 11.0 * _NP, "dB/cm/MHz", "literature", "ACOUSTIC_B", "11 Np/m/MHz."),
    _p("refl.standoff_skin", _refl(_Z_GEL, _Z_SKIN), "-", "derived", "ACOUSTIC_A", "R = (Z2 - Z1) / (Z2 + Z1), Z = rho c."),
    _p("refl.skin_fat", _refl(_Z_SKIN, _Z_FAT), "-", "derived", "ACOUSTIC_A", "R = (Z2 - Z1) / (Z2 + Z1)."),
    _p("refl.fat_muscle", _refl(_Z_FAT, _Z_MUSCLE), "-", "derived", "ACOUSTIC_A", "R = (Z2 - Z1) / (Z2 + Z1)."),
    _p("refl.muscle_tray", _refl(_Z_MUSCLE, _Z_TRAY), "-", "derived", "ACOUSTIC_A", "Acrylic tray, Z = 3.2 MRayl (assumed material)."),
    _p("acoustic.c_batch_sd_frac", 0.005, "-", "assumed", "", "Phantom-to-phantom spread in speed of sound."),
    _p("skin.speckle_rms", 0.0030, "rel.", "assumed", "", "Diffuse backscatter level. Set by scatterer loading in a phantom."),
    _p("fat.speckle_rms", 0.0007, "rel.", "assumed", "", "Diffuse backscatter level."),
    _p("muscle.speckle_rms", 0.0020, "rel.", "assumed", "", "Diffuse backscatter level."),
    # ------------------------------------------------------------------ needle-tissue mechanics
    _p("skin.puncture_N", _PUNCT_23G, "N", "derived", "ETASR2023",
       "ISO 7864 penetration test means for 21G (0.909 N) and 25G (0.798 N), interpolated on outer diameter to 23G."),
    _p("skin.puncture_cv", 0.10, "-", "literature", "ETASR2023", "Sample-to-sample spread in the same test (5 to 15 %)."),
    _p("tissue.tent_at_puncture_mm", _TENT_AT_PUNCTURE, "mm", "literature", "FUKUSHIMA2014, SUTURE2016",
       "Surface deformation when the needle breaks through: about 5 mm in pork, 3.4 to 5.2 mm for suture needles."),
    _p("tissue.k1_N_mm", _K1, "N/mm", "derived", "OKAMURA2004, FUKUSHIMA2014",
       "Tissue spring F = k1 u + k2 u^2. Shape (k2/k1) from Okamura's liver fit (0.0480, 0.0052); scaled so the 23G "
       "puncture force is reached at the cited 5 mm deformation. The least certain value in the model."),
    _p("tissue.k2_N_mm2", _K2, "N/mm^2", "derived", "OKAMURA2004, FUKUSHIMA2014", "See tissue.k1_N_mm."),
    _p("muscle.cut_N", _CUT_MUSCLE, "N", "derived", "KHADEM2016, OKAMURA2004",
       "Cutting force 0.6 to 1.4 N for an 18G (1.27 mm) needle in porcine tissue, midpoint scaled by diameter to 23G. "
       "Okamura's 0.94 N in liver scales to 0.47 N if their needle was also 1.27 mm (check the paper)."),
    _p("fat.cut_N", _CUT_MUSCLE * _R_FAT, "N", "derived", "LAYERFORCE", "Muscle value x 2.0 / 4.4."),
    _p("skin.cut_N", _CUT_MUSCLE * _R_SKIN, "N", "derived", "LAYERFORCE", "Muscle value x 6.0 / 4.4."),
    _p("muscle.friction_N_mm", _FRIC_MUSCLE, "N/mm", "derived", "KHADEM2016",
       "Coulomb friction 0.0051 to 0.0078 N per mm of shaft at 18G (Table II, read from extracted text; their Fig. 7 "
       "spans -0.01 to 0.015 N/mm), mean scaled by circumference to 23G."),
    _p("fat.friction_N_mm", _FRIC_MUSCLE * _R_FAT, "N/mm", "assumed", "LAYERFORCE",
       "Muscle value x 2.0 / 4.4. The ratio was measured for puncture force; applying it to friction is an assumption."),
    _p("skin.friction_N_mm", _FRIC_MUSCLE * _R_SKIN, "N/mm", "assumed", "LAYERFORCE", "Muscle value x 6.0 / 4.4. Same caveat."),
    _p("tissue.site_cv", 0.15, "-", "assumed", "VANGERWEN2012",
       "Site-to-site spread of cutting, friction and stiffness. The survey reports large scatter but no single figure."),
    _p("tissue.cut_fluct_cv", 0.08, "-", "assumed", "", "Fluctuation of cutting force along the track."),
    _p("tissue.cut_fluct_corr_mm", 0.5, "mm", "assumed", "", "Length scale of that fluctuation."),
    _p("tissue.cut_viscous_N_s_mm", 0.01, "N.s/mm", "assumed", "",
       "Rate term on cutting. Sets how fast tissue springs back along the needle after a puncture."),
    _p("tissue.relax_fraction", 0.7, "-", "assumed", "KHADEM2016",
       "Force remaining after stress relaxation once the needle stops. The paper reports relaxation but this value is not from it."),
    _p("tissue.relax_tau_s", 0.3, "s", "assumed", ""),
    # ------------------------------------------------------------------ phantom
    _p("phantom.thickness_mm", 76.2, "mm", "setting", "", "3 in."),
    _p("phantom.width_mm", 101.6, "mm", "setting", "", "4 in."),
    _p("phantom.length_mm", 127.0, "mm", "setting", "", "5 in."),
    _p("phantom.sites_x", 5, "-", "setting", "", "Insertion sites along the 5 in side."),
    _p("phantom.sites_y", 3, "-", "setting", "", "Insertion sites along the 4 in side."),
    _p("phantom.site_margin_mm", 15.0, "mm", "setting", "", "Sites stay this far from the edges. Spacing is then 24 x 36 mm."),
    _p("skin.thickness_mm", 2.02, "mm", "literature", "LAURENT2007", "Mean skin thickness at the deltoid, adults."),
    _p("anatomy.age_years", 40, "years", "setting", "", "Age entered into the fat-thickness regression."),
    _p("phantom.cast_sd_skin_mm", 0.2, "mm", "assumed", "", "As-cast error in skin layer thickness, per phantom."),
    _p("phantom.cast_sd_fat_mm", 0.5, "mm", "assumed", "", "As-cast error in fat layer thickness, per phantom."),
    _p("phantom.interface_tilt_sd_deg", 0.3, "deg", "assumed", "", "How far each cast interface is from parallel to the top face."),
    # ------------------------------------------------------------------ planner (the baseline controller)
    _p("planner.c_assumed_m_s", 1540.0, "m/s", "setting", "", "Single speed of sound used to turn echo time into depth."),
    _p("planner.max_scans", 3, "-", "setting", "", "Scans per site before falling back. The probe is re-seated between scans."),
    _p("planner.margin_mm", 5.0, "mm", "literature", "IM5MM", "Depth of tip past the fat-muscle boundary."),
    _p("planner.fallback_boundary_mm", 2.02 + 12.2, "mm", "derived", "SEBRO2022, LAURENT2007",
       "Used when no echo is found: mean skin thickness + overall mean fat pad (12.2 mm, n = 386)."),
]

P = {p.key: p.value for p in PARAMS}


# ---------------------------------------------------------------- body-type phantoms
def sebro_fat_mm(sex, bmi, age):
    """
    Deltoid subcutaneous fat pad thickness (mm), Sebro 2022 Model 2 (adjusted R^2 0.648, n = 386).
    The paper does not spell out the sex coding; Male = 1 reproduces its reported means (men thinner than women).
    """
    male = 1.0 if sex == "M" else 0.0
    return (6.267199 - 2.711159 * male + 0.228407 * bmi + 0.012295 * bmi ** 2
            - 0.294211 * bmi * male - 0.110063 * age + 0.085589 * age * male)


def phantom_specs(age=None):
    """Ten phantoms: sample-average man and woman, then four BMI classes for each sex."""
    age = P["anatomy.age_years"] if age is None else age
    specs = [
        dict(id="M_avg", sex="M", body_type="average", bmi=float("nan"), fat_nominal_mm=9.6,
             basis="Sebro 2022 sample mean, men (n = 219)"),
        dict(id="F_avg", sex="F", body_type="average", bmi=float("nan"), fat_nominal_mm=15.5,
             basis="Sebro 2022 sample mean, women (n = 167)"),
    ]
    for sex in ("M", "F"):
        for body_type, bmi in (("lean", 20.0), ("overweight", 27.5), ("obese_1", 32.5), ("obese_2", 37.5)):
            specs.append(dict(id=f"{sex}_{body_type}", sex=sex, body_type=body_type, bmi=bmi,
                              fat_nominal_mm=round(sebro_fat_mm(sex, bmi, age), 2),
                              basis=f"Sebro 2022 regression, BMI {bmi:g}, age {age:g}"))
    return specs


def bmi_class(bmi):
    """Body type label from BMI: lean, overweight, obese_1 or obese_2."""
    return "lean" if bmi < 25 else "overweight" if bmi < 30 else "obese_1" if bmi < 35 else "obese_2"


def random_phantom_specs(n, rng, bmi_range=(18.5, 40.0), age_range=(20.0, 65.0)):
    """
    n phantoms with sex alternating, BMI and age drawn uniformly, fat from the Sebro 2022 regression.
    Gives smoothly varied fat thickness instead of ten fixed body types.
    """
    specs = []
    for i in range(n):
        sex = "M" if i % 2 == 0 else "F"
        bmi = float(rng.uniform(*bmi_range))
        age = float(rng.uniform(*age_range))
        fat = max(3.0, sebro_fat_mm(sex, bmi, age))
        specs.append(dict(id=f"P{i:03d}_{sex}", sex=sex, body_type=bmi_class(bmi), bmi=round(bmi, 1), age=round(age),
                          fat_nominal_mm=round(fat, 2),
                          basis=f"Sebro 2022 regression, BMI {bmi:.1f}, age {age:.0f}"))
    return specs


def apply_overrides(path):
    """Replace values in P from a JSON file of {key: value}. Returns the keys changed."""
    with open(path) as f:
        over = json.load(f)
    unknown = [k for k in over if k not in P]
    if unknown:
        raise KeyError(f"unknown parameter keys: {unknown}")
    P.update(over)
    return sorted(over)


def write_provenance(path, overrides=()):
    """Write every parameter (and the reference list) to CSV, marking any that were overridden."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "value", "unit", "kind", "source", "note", "overridden"])
        for p in PARAMS:
            w.writerow([p.key, f"{P[p.key]:.6g}", p.unit, p.kind, p.source, p.note, "yes" if p.key in overrides else ""])
    with open(str(path).replace(".csv", "_references.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "reference"])
        for k, v in REFS.items():
            w.writerow([k, v])


if __name__ == "__main__":
    write_provenance("parameter_provenance.csv")
    counts = {}
    for p in PARAMS:
        counts[p.kind] = counts.get(p.kind, 0) + 1
    print(f"{len(PARAMS)} parameters:", ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    for s in phantom_specs():
        print(f"  {s['id']:<14} fat {s['fat_nominal_mm']:5.2f} mm   {s['basis']}")
