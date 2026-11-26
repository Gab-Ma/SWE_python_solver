import numpy as np
import matplotlib.pyplot as plt
from schema import *
from BC import *
                
def compute_SWE_EE(qn, hn, b, dx, dt, g):
    q = qn.copy()
    h = hn.copy()
    apply_BC(q, h)

    # ===================================
    # Résolution du débit et itération
    # ===================================
    dbdx, dhu2dx_conv, dhu2dx_shall = derivee_centree(q, h, b, dx)
    dhudt = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    
    qn = q + dt*dhudt
    apply_BC(qn, h)

    # ===================================
    # Résolution de la hauteur
    # ===================================
    dqdx = DCG(qn, dx)
    
    hn = h + dt* (-dqdx)
    apply_BC(qn,hn)
    
    return qn, hn

def compute_SWE_RK2(qn, hn, b, dx, dt, g):
    q = qn.copy()
    h = hn.copy()

    # ===================================
    # Résolution du débit et iteration du débit
    # ===================================
    dbdx, dhu2dx_conv, dhu2dx_shall = derivee_centree(q, h, b, dx)
    
    dhudt = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k1 = dhudt

    dbdx, dhu2dx_conv, dhu2dx_shall = derivee_centree(q + dt*k1, h, b, dx)
    dhudt2 = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k2 = dhudt2
    
    qn = q + dt *(k1/2 + k2/2)
    
    apply_BC(qn, h)

    # ===================================
    # Résolution de la hauteur
    # ===================================
    dqdx = DCG(qn, dx)
    k1 = -dqdx
    k2 = -DCG(qn + dt*k1, dx)
    hn = h + dt *(k1/2 + k2/2)
    apply_BC(qn,hn)
    
    return qn, hn

    
def compute_SWE_RK4(qn, hn, b, dx, dt, g):
    q = qn.copy()
    h = hn.copy()

    # ===================================
    # Résolution du débit et itération
    # ===================================
    dbdx, dhu2dx_conv, dhu2dx_shall = derivee_centree(q, h, b, dx)
    
    dhudt = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k1 = dhudt

    dbdx, dhu2dx_conv, dhu2dx_shall = derivee_centree(q + dt*k1/2, h, b, dx)
    dhudt2 = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k2 = dhudt2
    
    dbdx, dhu2dx_conv, dhu2dx_shall = derivee_centree(q + dt*k2/2, h, b, dx)
    dhudt3 = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k3 = dhudt3

    dbdx, dhu2dx_conv, dhu2dx_shall = derivee_centree(q + dt*k3, h, b, dx)
    dhudt4 = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k4 = dhudt4
    
    qn = q + dt *(k1/6 + k2/3 + k3/3 + k4/6)
    
    apply_BC(qn, h)

    # ===================================
    # Résolution de la hauteur
    # ===================================
    dqdx = DCG(q, dx)
    k1 = -dqdx
    k2 = -DCG(q + dt*k1/2, dx)
    k3 = -DCG(q + dt*k2/2, dx)
    k4 = -DCG(q + dt*k3, dx)
    
    hn = h + dt *(k1/6 + k2/3 + k3/3 + k4/6)
    
    apply_BC(qn,hn)
    
    return qn, hn

# =====================================================================
# Schema upwind
# =====================================================================

def compute_SWE_EE_up(qn, hn, b, dx, dt, g):
    q = qn.copy()
    h = hn.copy()
    apply_BC(q, h)
    # ===================================
    # Résolution du débit et itération
    # ===================================
    dbdx, dhu2dx_conv, dhu2dx_shall = upwind2(q, h, b, dx)
    dhudt = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    
    qn = q + dt*dhudt
    apply_BC(qn, h)

    # ===================================
    # Résolution de la hauteur
    # ===================================
    dqdx = DCG(qn, dx)
    # dqdx = upwind_simple(q, dx)
    
    hn = h + dt* (-dqdx)
    apply_BC(qn,hn)
    
    return qn, hn
    
def compute_SWE_RK2_up(qn, hn, b, dx, dt, g, q0, h0):
    # 1. Copies pour ne pas modifier les tableaux d'origine par référence
    q = qn.copy()
    h = hn.copy()
    apply_BC(q, h, q0, h0, g) # Assure que l'état initial est propre
    
    # ===================================
    # ÉTAPE 1 : Calcul des pentes à l'état t (k1)
    # ===================================
    dbdx, dhu2dx_conv, dhu2dx_shall = upwind2(q, h, b, dx)
    
    k1q = g * h * dbdx - dhu2dx_conv - dhu2dx_shall
    k1h = -upwind_simple_rusanov(q, h, dx, g)
    
    # ===================================
    # ÉTAPE 2 : Prédiction de l'état intermédiaire (Euler explicite)
    # ===================================
    q_pred = q + dt * k1q
    h_pred = h + dt * k1h
    
    # CRITIQUE : Il faut appliquer les conditions aux limites sur l'état prédit
    # pour que le calcul de k2 aux frontières soit correct !
    apply_BC(q_pred, h_pred, q0, h0, g)
    
    # ===================================
    # ÉTAPE 3 : Calcul des pentes à l'état prédit (k2)
    # ===================================
    dbdx_pred, dhu2dx_conv_pred, dhu2dx_shall_pred = upwind2(q_pred, h_pred, b, dx)
    
    k2q = g * h_pred * dbdx_pred - dhu2dx_conv_pred - dhu2dx_shall_pred
    k2h = -upwind_simple_rusanov(q_pred, h_pred, dx, g)
    
    # ===================================
    # ÉTAPE 4 : Mise à jour finale (Moyenne des pentes)
    # ===================================
    qn_new = q + dt * 0.5 * (k1q + k2q)
    hn_new = h + dt * 0.5 * (k1h + k2h)
    
    # On réapplique les CL sur le résultat final
    apply_BC(qn_new, hn_new, q0, h0, g)
    
    return qn_new, hn_new
    
# def compute_SWE_RK2_up(qn, hn, b, dx, dt, g):
#     q = qn.copy()
#     h = hn.copy()
#     apply_BC(q, h)
#     # ===================================
#     # Résolution du débit et iteration du débit
#     # ===================================
#     dbdx, dhu2dx_conv, dhu2dx_shall = upwind2(q, h, b, dx)
#     dhudt = g*h*dbdx - dhu2dx_conv - dhu2dx_shall
#     k1q = dhudt

#     k1h = -upwind_simple(q, dx)

    
#     dbdx, dhu2dx_conv, dhu2dx_shall = upwind2(q + dt*k1q, h + dt*k1h, b, dx)
#     dhudt2 = g*(h + dt*k1h)*dbdx - dhu2dx_conv - dhu2dx_shall
#     k2q = dhudt2
    
#     k2h = -upwind_simple(q + dt*k1q, dx)
    
    
#     qn = q + dt *(k1q/2 + k2q/2)
#     hn = h + dt *(k1h/2 + k2h/2)
    
#     apply_BC(qn, hn)

#     # ===================================
#     # Résolution de la hauteur
#     # ===================================
#     # k1 = -DCG(qn, dx)
#     # k2 = -DCG(qn + dt*k1, dx)
    
#     # apply_BC(qn,hn)
    
#     return qn, hn

    
def compute_SWE_RK4_up(qn, hn, b, dx, dt, g):
    q = qn.copy()
    h = hn.copy()
    apply_BC(q, h)
    # ===================================
    # Résolution du débit et itération
    # ===================================
    dbdx, dhu2dx_conv, dhu2dx_shall = upwind2(q, h, b, dx)
    dhudt = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k1 = dhudt

    dbdx, dhu2dx_conv, dhu2dx_shall = upwind2(q + dt*k1/2, h, b, dx)
    dhudt2 = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k2 = dhudt2
    
    dbdx, dhu2dx_conv, dhu2dx_shall = upwind2(q + dt*k2/2, h, b, dx)
    dhudt3 = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k3 = dhudt3

    dbdx, dhu2dx_conv, dhu2dx_shall = upwind2(q + dt*k3, h, b, dx)
    dhudt4 = g*h*dbdx - dhu2dx_conv - dhu2dx_shall*g
    k4 = dhudt4
    
    qn = q + dt *(k1/6 + k2/3 + k3/3 + k4/6)
     
    apply_BC(qn, h)

    # ===================================
    # Résolution de la hauteur
    # ===================================
    # k1 = -DCG(q, dx)
    # k2 = -DCG(q + dt*k1/2, dx)
    # k3 = -DCG(q + dt*k2/2, dx)
    # k4 = -DCG(q + dt*k3, dx)

    k1 = -upwind_simple(q, dx)
    k2 = -upwind_simple(q + dt*k1/2, dx)
    k3 = -upwind_simple(q + dt*k2/2, dx)
    k4 = -upwind_simple(q + dt*k3, dx)
    
    hn = h + dt *(k1/6 + k2/3 + k3/3 + k4/6)
    
    apply_BC(qn,hn)
    
    return qn, hn