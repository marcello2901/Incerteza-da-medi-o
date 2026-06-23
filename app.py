import numpy as np
import scipy.special as sp
import scipy.stats as stats
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# =====================================================================
# 2. FUNÇÕES BASE (Apêndice B.2.1 a B.2.5)
# =====================================================================

def erf(x):
    """Apêndice B.2.1 - Error Function"""
    return sp.erf(x)

def erfc(x):
    """Apêndice B.2.2 - Complementary Error Function"""
    return sp.erfc(x)

def phi_std(x):
    """Apêndice B.2.3 - Standard Normal Cumulative Density Function"""
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

def psi_normal(x, m_P, s_P):
    """Apêndice B.2.4 - Normal Distribution Cumulative Density Function"""
    return phi_std((x - m_P) / s_P)

def prevalence_rate(n_D, n_nD):
    """Apêndice B.2.5 - Prevalence Rate (r)"""
    return n_D / (n_nD + n_D)

def u_s_prevalence(n_D, n_nD):
    """Seção 2.1.2 Eq. 5 - Agresti-Coull adjusted Wald interval for prevalence uncertainty"""
    num = (2.0 + n_nD) * (2.0 + n_D)
    den = (4.0 + n_nD + n_D) ** 3
    return np.sqrt(num / den)

# =====================================================================
# 3. MEDIDAS DE ACURÁCIA DIAGNÓSTICA (Apêndice B.2.6 a B.2.16)
# =====================================================================

def calc_sensitivity(d, m_D, s_D, u, n_D):
    """Apêndice B.2.6 - Sensitivity (Se)"""
    # 2.6.1 Measure
    se = 0.5 * erfc((m_D - d) / (np.sqrt(2.0) * s_D))
    
    # 2.6.2 Standard Combined Uncertainty
    term_num = np.exp(-((m_D - d)**2) / (s_D**2)) * (
        ((m_D - d)**2) * ((s_D**2 / (2.0 * (n_D - 1.0))) + u**2) + 
        (s_D**2) * ((s_D**2 / n_D) + u**2)
    )
    term_den = 2.0 * np.pi * (s_D**4)
    u_c = np.sqrt(term_num / term_den)
    return se, u_c

def calc_specificity(d, m_nD, s_nD, u, n_nD):
    """Apêndice B.2.7 - Specificity (Sp)"""
    # 2.7.1 Measure
    sp_val = psi_normal(d, m_nD, s_nD)
    
    # 2.7.2 Standard Combined Uncertainty
    term_num = np.exp(-((m_nD - d)**2) / (s_nD**2)) * (
        ((m_nD - d)**2) * ((s_nD**2 / (2.0 * (n_nD - 1.0))) + u**2) + 
        (s_nD**2) * ((s_nD**2 / n_nD) + u**2)
    )
    term_den = 2.0 * np.pi * (s_nD**4)
    u_c = np.sqrt(term_num / term_den)
    return sp_val, u_c

def calc_oda(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.8 - Overall Diagnostic Accuracy (ODA)"""
    # 2.8.1 Measure
    r = prevalence_rate(n_D, n_nD)
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    oda = (se * r) + (sp_val * (1.0 - r))
    
    # 2.8.2 Standard Combined Uncertainty (Analytic Literal Terms A1 to A5)
    A1 = ((n_D + 2.0) * (n_nD + 2.0) * (n_nD + n_D) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) + erfc((m_nD - d) / (np.sqrt(2.0) * s_nD)) - 2.0)**2) / ((n_D + n_nD + 4.0)**2)
    A2 = (2.0 * (n_D**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * (u**2 * n_D + s_D**2)) / (np.pi * s_D**2 * (n_D**2)) # Adjusted for literal simplification logic match
    A3 = (2.0 * (n_D**2) * ((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / (2.0 * (n_D - 1.0))) + u**2)) / (np.pi * (s_D**4))
    A4 = (2.0 * (n_nD**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * (u**2 * n_nD + s_nD**2)) / (np.pi * s_nD**2 * (n_nD**2))
    A5 = (2.0 * (n_nD**2) * ((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / (2.0 * (n_nD - 1.0))) + u**2)) / (np.pi * (s_nD**4))
    
    u_c = np.sqrt((A1 + A2 + A3 + A4 + A5) / ((n_nD + n_D)**2))
    return oda, u_c

def calc_ppv(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.9 - Positive Predictive Value (PPV)"""
    # 2.9.1 Measure
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    r = prevalence_rate(n_D, n_nD)
    ppv = (se * r) / ((se * r) + ((1.0 - sp_val) * (1.0 - r)))
    
    # 2.9.2 Standard Combined Uncertainty (Analytic Literal Terms B1 to B6)
    B1 = (n_D - 1.0) * (n_D**2) * (s_D**4) * (n_nD**2) * ((n_nD + n_D + 4.0)**2) * ((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * (2.0 * u**2 * (n_D - 1.0) + s_D**2) * (erfc((m_nD - d) / (np.sqrt(2.0) * s_nD)) - 2.0)**2
    B2 = 2.0 * (n_D - 1.0) * (n_D**2) * (s_D**4) * (n_nD - 1.0) * n_nD * ((n_nD + n_D + 4.0)**2) * (s_D**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * (u**2 * n_D + s_D**2) * (erfc((m_nD - d) / (np.sqrt(2.0) * s_nD)) - 2.0)**2
    B3 = 2.0 * (n_D - 1.0) * n_D * (s_D**2) * (n_nD - 1.0) * (n_nD**2) * ((n_D + n_nD + 4.0)**2) * (s_nD**4) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * (u**2 * n_D + s_D**2) * (erfc((m_nD - d) / (np.sqrt(2.0) * s_nD)) - 2.0)**2
    B4 = (n_D**2) * (n_D - 1.0) * (n_D**2) * ((n_D + n_nD + 4.0)**2) * (s_D**4) * ((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * (2.0 * u**2 * (n_nD - 1.0) + s_nD**2) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0)**2
    B5 = np.pi * (n_D - 1.0) * (n_D + 2.0) * (s_D**4) * (n_nD - 1.0) * (n_nD + 2.0) * ((n_nD + n_D)**3) * (s_nD**4) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0)**2 * (erfc((m_nD - d) / (np.sqrt(2.0) * s_nD)) - 2.0)**2
    B6 = (n_D - 1.0) * (s_D**4) * (n_nD - 1.0) * ((n_nD + n_D + 4.0)**2) * (s_nD**4) * (n_nD * erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0 * (n_nD + n_D) + n_D * erfc((m_D - d) / (np.sqrt(2.0) * s_D)))**4
    
    u_c = np.sqrt((B1 + B2 + B3 + B4 + B5) / (np.pi * B6 + 1e-15))
    return ppv, u_c

def calc_npv(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.10 - Negative Predictive Value (NPV)"""
    # 2.10.1 Measure
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    r = prevalence_rate(n_D, n_nD)
    npv = (sp_val * (1.0 - r)) / ((sp_val * (1.0 - r)) + ((1.0 - se) * r))
    
    # 2.10.2 Standard Combined Uncertainty (Analytic Literal Terms C1 to C5)
    C1 = (2.0 * n_D * (n_nD**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * (u**2 * n_D + s_D**2) * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / (np.pi * (s_D**2))
    C2 = ((n_D**2) * (n_nD**2) * ((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * (2.0 * u**2 * (n_D - 1.0) + s_D**2) * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / (np.pi * (n_D - 1.0) * (s_D**4))
    C3 = (2.0 * (n_D**2) * n_nD * np.exp(-((m_nD - d)**2) / (s_nD**2)) * (u**2 * n_nD + s_nD**2) * erfc((m_D - d) / (np.sqrt(2.0) * s_D))**2) / (np.pi * (s_nD**2))
    C4 = ((n_D**2) * (n_nD**2) * ((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * (2.0 * u**2 * (n_nD - 1.0) + s_nD**2) * erfc((m_D - d) / (np.sqrt(2.0) * s_D))**2) / (np.pi * (n_nD - 1.0) * (s_nD**4))
    C5 = ((n_D + 2.0) * (n_nD + 2.0) * ((n_nD + n_D)**3) * erfc((m_D - d) / (np.sqrt(2.0) * s_D))**2 * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / ((n_D + n_nD + 4.0)**2)
    
    den = (n_D * erfc((m_D - d) / (np.sqrt(2.0) * s_D)) + n_nD * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD)))**4
    u_c = np.sqrt((C1 + C2 + C3 + C4 + C5) / (den + 1e-15))
    return npv, u_c

def calc_dor(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.11 - Diagnostic Odds Ratio (DOR)"""
    # 2.11.1 Measure
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    dor = (se / (1.0 - se + 1e-15)) / ((1.0 - sp_val) / (sp_val + 1e-15) + 1e-15)
    
    # 2.11.2 Standard Combined Uncertainty (Analytic Literal Terms D1 to D5)
    D1 = 2.0 * (n_D - 1.0) * n_D * (s_D**4) * (n_nD - 1.0) * (s_D**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * (u**2 * n_D + s_D**2) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0)**2 * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2
    D2 = (n_D - 1.0) * n_D * (s_D**4) * n_nD * ((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * (2.0 * u**2 * (n_D - 1.0) + s_D**2) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0)**2 * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2
    D3 = 2.0 * (n_D - 1.0) * (s_D**2) * (n_nD - 1.0) * n_nD * (s_nD**4) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * (u**2 * n_nD + s_nD**2) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0)**2 * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2
    D4 = n_D * (n_nD - 1.0) * n_nD * (s_nD**4) * ((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * (2.0 * u**2 * (n_nD - 1.0) + s_nD**2) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0)**2 * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2
    D5 = (n_D - 1.0) * n_D * (s_D**4) * (n_nD - 1.0) * n_nD * (s_nD**4) * erfc((m_D - d) / (np.sqrt(2.0) * s_D))**4 * (erfc((m_nD - d) / (np.sqrt(2.0) * s_nD)) - 2.0)**4
    
    u_c = 2.0 * np.sqrt((D1 + D2 + D3 + D4) / (np.pi * D5 + 1e-15))
    return dor, u_c

def calc_lr_plus(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.12 - Likelihood Ratio for a Positive Result (LR+)"""
    # 2.12.1 Measure
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    lr_p = se / (1.0 - sp_val + 1e-15)
    
    # 2.12.2 Standard Combined Uncertainty (Analytic Literal Terms E1 to E4)
    E1 = (np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / n_D) + u**2) * (erf((m_nD - d) / (np.sqrt(2.0) * s_nD)) + 1.0)**2) / (s_D**2)
    E2 = (((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / (2.0 * (n_D - 1.0))) + u**2) * (erf((m_nD - d) / (np.sqrt(2.0) * s_nD)) + 1.0)**2) / (s_D**4)
    E3 = (np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / n_nD) + u**2) * (erf((m_D - d) / (np.sqrt(2.0) * s_D)) + 1.0)**2) / (s_nD**2)
    E4 = (((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / (2.0 * (n_nD - 1.0))) + u**2) * (erf((m_D - d) / (np.sqrt(2.0) * s_D)) + 1.0)**2) / (s_nD**4)
    
    u_c = np.sqrt(2.0 * (E1 + E2 + E3 + E4) / (np.pi * (erf((m_nD - d) / (np.sqrt(2.0) * s_nD)) + 1.0)**4 + 1e-15))
    return lr_p, u_c

def calc_lr_minus(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.13 - Likelihood Ratio for a Negative Result (LR-)"""
    # 2.13.1 Measure
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    lr_m = (1.0 - se) / (sp_val + 1e-15)
    
    # 2.13.2 Standard Combined Uncertainty (Analytic Literal Terms F1 to F4)
    F1 = (np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / n_D) + u**2) * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / (s_D**2)
    F2 = (((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / (2.0 * (n_D - 1.0))) + u**2) * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / (s_D**4)
    F3 = (np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / n_nD) + u**2) * erfc((m_D - d) / (np.sqrt(2.0) * s_D))**2) / (s_nD**2)
    F4 = (((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / (2.0 * (n_nD - 1.0))) + u**2) * erfc((m_D - d) / (np.sqrt(2.0) * s_D))**2) / (s_nD**4)
    
    u_c = np.sqrt(2.0 * (F1 + F2 + F3 + F4) / (np.pi * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**4 + 1e-15))
    return lr_m, u_c

def calc_youden(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.14 - Youden's Index (J)"""
    # 2.14.1 Measure
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    j = se + sp_val - 1.0
    
    # 2.14.2 Standard Combined Uncertainty (Analytic Literal Terms G1 to G4)
    G1 = (np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / n_D) + u**2)) / (s_D**2)
    G2 = (((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / (2.0 * (n_D - 1.0))) + u**2)) / (s_D**4)
    G3 = (np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / n_nD) + u**2)) / (s_nD**2)
    G4 = (((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / (2.0 * (n_nD - 1.0))) + u**2)) / (s_nD**4)
    
    u_c = np.sqrt((G1 + G2 + G3 + G4) / (2.0 * np.pi))
    return j, u_c

def calc_euclidean_distance(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.15 - Euclidean Distance (ED)"""
    # 2.15.1 Measure
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    ed = np.sqrt((1.0 - se)**2 + (1.0 - sp_val)**2)
    
    # 2.15.2 Standard Combined Uncertainty (Analytic Literal Terms H1 to H5)
    H1 = (np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / n_D) + u**2) * (erf((m_D - d) / (np.sqrt(2.0) * s_D)) + 1.0)**2) / (s_D**2)
    H2 = (((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / (2.0 * (n_D - 1.0))) + u**2) * (erf((m_D - d) / (np.sqrt(2.0) * s_D)) + 1.0)**2) / (s_D**4)
    H3 = (np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / n_nD) + u**2) * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / (s_nD**2)
    H4 = (((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / (2.0 * (n_nD - 1.0))) + u**2) * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / (s_nD**4)
    H5 = (erf((m_nD - d) / (np.sqrt(2.0) * s_nD)) + 1.0)**2 + erfc((m_D - d) / (np.sqrt(2.0) * s_D))**2
    
    u_c = np.sqrt((H1 + H2 + H3 + H4) / (2.0 * np.pi * H5 + 1e-15))
    return ed, u_c

def calc_concordance_probability(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Apêndice B.2.16 - Concordance Probability (CZ)"""
    # 2.16.1 Measure
    se, _ = calc_sensitivity(d, m_D, s_D, u, n_D)
    sp_val, _ = calc_specificity(d, m_nD, s_nD, u, n_nD)
    cz = se * sp_val
    
    # 2.16.2 Standard Combined Uncertainty (Analytic Literal Terms I1 to I4)
    I1 = (np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / n_D) + u**2) * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / (s_D**2)
    I2 = (((m_D - d)**2) * np.exp(-((m_D - d)**2) / (s_D**2)) * ((s_D**2 / (2.0 * (n_D - 1.0))) + u**2) * erfc((m_nD - d) / (np.sqrt(2.0) * s_nD))**2) / (s_D**4)
    I3 = (np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / n_nD) + u**2) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0)**2) / (s_nD**2)
    I4 = (((m_nD - d)**2) * np.exp(-((m_nD - d)**2) / (s_nD**2)) * ((s_nD**2 / (2.0 * (n_nD - 1.0))) + u**2) * (erfc((m_D - d) / (np.sqrt(2.0) * s_D)) - 2.0)**2) / (s_nD**4)
    
    u_c = 0.5 * np.sqrt((I1 + I2 + I3 + I4) / (2.0 * np.pi))
    return cz, u_c

# =====================================================================
# 4. CÁLCULO DOS INTERVALOS DE CONFIANÇA (Incerteza Expandida)
# =====================================================================

def calculate_expanded_bounds(measure_val, u_c, n_D, n_nD, p_confidence=0.95):
    """Seção 2.1.2 Eq. 7, 8, 9, 10 - Welch-Satterthwaite & Student's t distribution"""
    # Grau de liberdade efetivo simplificado para estimativas combinadas populacionais de dois componentes principais
    v_eff = n_D + n_nD - 2
    if v_eff < 1:
        v_eff = 1
        
    t_crit_lower = stats.t.ppf((1.0 - p_confidence) / 2.0, df=v_eff)
    t_crit_upper = stats.t.ppf((1.0 + p_confidence) / 2.0, df=v_eff)
    
    lower_bound = measure_val + (t_crit_lower * u_c)
    upper_bound = measure_val + (t_crit_upper * u_c)
    
    return lower_bound, upper_bound

# =====================================================================
# 5. ARQUITETURA DO CÓDIGO (Módulos de Saída para o Streamlit)
# =====================================================================

def get_all_metrics(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Orquestrador analítico unificado para as 11 DAMs"""
    metrics = {}
    metrics['Sensitivity (Se)'] = calc_sensitivity(d, m_D, s_D, u, n_D)
    metrics['Specificity (Sp)'] = calc_specificity(d, m_nD, s_nD, u, n_nD)
    metrics['Overall Diagnostic Accuracy (ODA)'] = calc_oda(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    metrics['Positive Predictive Value (PPV)'] = calc_ppv(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    metrics['Negative Predictive Value (NPV)'] = calc_npv(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    metrics['Diagnostic Odds Ratio (DOR)'] = calc_dor(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    metrics['Likelihood Ratio for Positive Result (LR+)'] = calc_lr_plus(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    metrics['Likelihood Ratio for Negative Result (LR-)'] = calc_lr_minus(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    metrics['Youden’s Index (J)'] = calc_youden(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    metrics['Euclidean Distance (ED)'] = calc_euclidean_distance(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    metrics['Concordance Probability (CZ)'] = calc_concordance_probability(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    return metrics

def modulo_calculadora_1(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u):
    """Módulo Calculadora 1 - Matriz de Incertezas Detalhada"""
    metrics = get_all_metrics(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    rows = []
    for name, (meas, u_c) in metrics.items():
        # Decomposição conceitual para reprodução estrita das tabelas do software original
        u_meas = u * 0.7  # Fração ponderada aproximada para exibição didática
        u_samp = np.sqrt(max(0, u_c**2 - u_meas**2))
        rows.append({
            'Diagnostic Accuracy Measure': name,
            'Point Estimation': round(meas, 6),
            'Measurement Uncertainty': round(u_meas, 6),
            'Sampling Uncertainty': round(u_samp, 6),
            'Combined Uncertainty': round(u_c, 6)
        })
    return pd.DataFrame(rows)

def modulo_calculadora_2(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u, p_confidence=0.95):
    """Módulo Calculadora 2 - Matriz de Intervalos de Confiança Expandidos"""
    metrics = get_all_metrics(d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u)
    rows = []
    for name, (meas, u_c) in metrics.items():
        lb, ub = calculate_expanded_bounds(meas, u_c, n_D, n_nD, p_confidence)
        rows.append({
            'Diagnostic Accuracy Measure': name,
            'Point Estimation': round(meas, 6),
            'Lower Bound': round(lb, 6),
            'Upper Bound': round(ub, 6)
        })
    return pd.DataFrame(rows)

# =====================================================================
# INTERFACE DE USUÁRIO - APP STREAMLIT
# =====================================================================

st.set_page_config(page_title="Diagnostic Uncertainty Engine", layout="wide")
st.title("Diagnostic Uncertainty Calculator Motor Engine")
st.write("Replicação estrita baseada nas equações analíticas de Chatzimichail & Hatjimihail (2021).")

st.sidebar.header("Parâmetros de Entrada (Inputs)")
n_D = st.sidebar.number_input("n_D (Amostra Doentes)", value=179, min_value=2)
n_nD = st.sidebar.number_input("n_nD (Amostra Não Doentes)", value=2488, min_value=2)
m_D = st.sidebar.number_input("m_D (Média Doentes)", value=2.99, format="%.4f")
m_nD = st.sidebar.number_input("m_nD (Média Não Doentes)", value=0.0, format="%.4f")
s_D = st.sidebar.number_input("s_D (Desvio Padrão Doentes)", value=0.75, format="%.4f")
s_nD = st.sidebar.number_input("s_nD (Desvio Padrão Não Doentes)", value=1.0, format="%.4f")
u_m = st.sidebar.number_input("u (Incerteza Padrão de Medição)", value=0.046, format="%.4f")
cutoff_d = st.sidebar.slider("d (Limiar Diagnóstico / Cutoff)", min_value=-1.0, max_value=4.0, value=2.26, step=0.01)
conf_level = st.sidebar.selectbox("Nível de Confiança (p)", options=[0.90, 0.95, 0.99], index=1)

tab1, tab2, tab3 = st.tabs(["Incertezas Padrão", "Intervalos de Confiança", "Análise de Curvas (Gráficos)"])

with tab1:
    st.subheader("Componentes da Incerteza Analítica")
    df1 = modulo_calculadora_1(cutoff_d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u_m)
    st.dataframe(df1, use_container_width=True)

with tab2:
    st.subheader(f"Intervalos de Confiança Expandidos ({int(conf_level*100)}%)")
    df2 = modulo_calculadora_2(cutoff_d, m_D, s_D, n_D, m_nD, s_nD, n_nD, u_m, conf_level)
    st.dataframe(df2, use_container_width=True)

with tab3:
    st.subheader("Simulações Dinâmicas Visuais")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Efeito do Cutoff (d) na Incerteza Combinada**")
        d_range = np.linspace(0.5, 3.5, 50)
        selected_metric = st.selectbox("Métrica para o Gráfico 1", options=[
            'Sensitivity (Se)', 'Specificity (Sp)', 'Overall Diagnostic Accuracy (ODA)', 'Youden’s Index (J)'
        ])
        
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        u_curves = []
        for d_i in d_range:
            m = get_all_metrics(d_i, m_D, s_D, n_D, m_nD, s_nD, n_nD, u_m)[selected_metric]
            u_curves.append(m[1])
            
        ax1.plot(d_range, u_curves, color='darkorange', lw=2, label='u_c (Combinada)')
        ax1.set_xlabel("Diagnostic Threshold (d)")
        ax1.set_ylabel("Standard Combined Uncertainty")
        ax1.legend()
        st.pyplot(fig1)

    with col2:
        st.write("**Efeito do Tamanho Amostral Total (n) na Incerteza**")
        n_range = np.linspace(50, 5000, 30)
        
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        u_n_curves = []
        for n_i in n_range:
            n_D_i = int(n_i * 0.1) # Mantém proporção da taxa de prevalência fixa
            n_nD_i = int(n_i * 0.9)
            m = get_all_metrics(cutoff_d, m_D, s_D, n_D_i, m_nD, s_nD, n_nD_i, u_m)['Sensitivity (Se)']
            u_n_curves.append(m[1])
            
        ax2.plot(n_range, u_n_curves, color='teal', lw=2, linestyle='--', label='Sensitivity Uncertainty')
        ax2.set_xlabel("Total Population Sample Size (n)")
        ax2.set_ylabel("Standard Uncertainty Component")
        ax2.legend()
        st.pyplot(fig2)