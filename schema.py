import numpy as np
from scipy.optimize import fsolve

def DCG(q, dx):
    dqdx = np.zeros_like(q)
    for i in range(1, len(q)-1):
        dqdx[i] = (q[i+1] - q[i-1]) / (2*dx)

    return dqdx
        
def derivee_centree(q, h, b, dx):
    dbdx = np.zeros_like(h)
    dhu2dx_conv = np.zeros_like(h)
    dhu2dx_shall = np.zeros_like(h)
    for i in range(1, len(h)-1):
        dhu2dx_conv[i] = ((q[i+1]**2)/h[i+1] - (q[i-1]**2)/h[i-1]) / (2*dx)
        dhu2dx_shall[i] = (((h[i+1]**2)/2) - ((h[i-1]**2)/2)) / (2*dx)
        dbdx[i] = (b[i+1] - b[i-1]) / (2*dx)

    return dbdx, dhu2dx_conv, dhu2dx_shall
import numpy as np

def upwind_simple_rusanov(q, h, dx, g):  # Enlève le "b" si tu ne l'utilises pas, ou laisse-le s'il est imposé par ta liste
    n = len(q)
    dqdx = np.zeros_like(q)
    
    # 1. Sécurité hauteurs d'eau et vitesse
    h_safe = np.maximum(h, 1e-6)
    u = q / h_safe
    c = np.sqrt(g * h_safe)
    
    # 2. Flux physique aux nœuds (F = q)
    F = q.copy()
    
    # 3. Calcul aux interfaces (il y a exactement n-1 interfaces)
    la_i = np.abs(u[:-1]) + c[:-1]
    la_ip1 = np.abs(u[1:]) + c[1:]
    la_max = np.maximum(la_i, la_ip1)
    
    # F_interface aura une taille de (n-1)
    F_interface = 0.5 * (F[:-1] + F[1:]) - 0.5 * la_max * (h[1:] - h[:-1])
    
    # 4. Bilan des flux aux points intérieurs
    # F_interface[1:] - F_interface[:-1] aura une taille de (n-2)
    # dqdx[1:-1] demande EXACTEMENT une taille de (n-2). Ça matchera à tous les coups !
    dqdx[1:-1] = (F_interface[1:] - F_interface[:-1]) / dx
    
    # 5. Bords
    dqdx[0] = (q[1] - q[0]) / dx
    dqdx[-1] = (q[-1] - q[-2]) / dx
    
    return dqdx
    
def upwind_simple(q, dx):
    dqdx = np.zeros_like(q)
    for i in range(1, len(q)-1):
        if q[i] >= 0:
            dqdx[i] = (q[i] - q[i-1]) / dx
        else :
            dqdx[i] = (q[i+1] - q[i]) / dx
    return dqdx

def upwind_simple2(q, h, b, dx):
    n = len(q)
    dqdx = np.zeros(n)
    
    # Upwind ordre 2 sur les points intérieurs (i=2 à n-3)
    mask_pos = q[2:-2] >= 0
    mask_neg = ~mask_pos
    
    # si q >= 0 : (3q_i - 4q_{i-1} + q_{i-2}) / 2dx
    dqdx[2:-2][mask_pos] = (3*q[2:-2][mask_pos] - 4*q[1:-3][mask_pos] + q[:-4][mask_pos]) / (2*dx)
    # si q < 0 : (-3q_i + 4q_{i+1} - q_{i+2}) / 2dx
    dqdx[2:-2][mask_neg] = (-3*q[2:-2][mask_neg] + 4*q[3:-1][mask_neg] - q[4:][mask_neg]) / (2*dx)
    
    # Bords : repli sur upwind ordre 1
    # i=1
    if q[1] >= 0:
        dqdx[1] = (q[1] - q[0]) / dx
    else:
        dqdx[1] = (q[2] - q[1]) / dx
    # i=n-2
    if q[-2] >= 0:
        dqdx[-2] = (q[-2] - q[-3]) / dx
    else:
        dqdx[-2] = (q[-1] - q[-2]) / dx
    
    return dqdx
# def upwind_simple(q, dx):
#     dqdx = np.zeros_like(q)
#     if q[1] >= 0:
#         dqdx[1] = (q[1] - q[0])/dx
#     else :
#         dqdx[1] = (q[2] - q[1])/dx
#     if q[-2] >= 0:
#         dqdx[-2] = (q[-2] - q[-3])/dx
#     else :
#         dqdx[-2] = (q[-1] - q[-2])/dx
        
#     for i in range(2, len(q)-2):
#         if q[i] >= 0:
#             dqdx[i] = (3*q[i] - 4*q[i-1] + q[i-2]) / (2*dx)
#         else:
#             dqdx[i] = (4*q[i+1] - 3*q[i] - q[i+2]) / (2*dx)

#     return dqdx

def upwind2(q, h, b, dx):
    dbdx = np.zeros_like(h)
    dhu2dx_conv = np.zeros_like(h)
    dhu2dx_shall = np.zeros_like(h)
    g = 9.81
    
    # Terne convectif - 1ere valeur et derniere en upwind ordre 1
    
    if q[1] >= 0:
        dhu2dx_conv[1] = (q[1]**2)/h[1] - (q[0]**2)/h[0] / dx
    else:
        dhu2dx_conv[1] = (q[2]**2)/h[2] - (q[1]**2)/h[1] / dx
    if q[-2] >= 0:
        # dhu2dx_conv[-2] = (q[-2]**2)/h[-2] - (q[-3]**2)/h[-3] / dx
        dhu2dx_conv[-2] = ((3*q[-2]**2)/h[-2] - 4*(q[-3]**2)/h[-3] + (q[-4]**2)/h[-4]) / (2*dx)
    else:
        dhu2dx_conv[-2] = (q[-1]**2)/h[-1] - (q[-2]**2)/h[-2] / dx
    # dhu2dx_conv[-2] = ((3*q[-2]**2)/h[-2] - 4*(q[-3]**2)/h[-3] + (q[-4]**2)/h[-4]) / (2*dx)
    
    # Terme convectif - autre valeurs en upwind ordre 2
    for i in range(2, len(h)-2):
        if q[i] >= 0:
            dhu2dx_conv[i] = ((3*q[i]**2)/h[i] - 4*(q[i-1]**2)/h[i-1] + (q[i-2]**2)/h[i-2]) / (2*dx)
        else:
            dhu2dx_conv[i] = (4*(q[i+1]**2)/h[i+1] - 3*(q[i]**2)/h[i] - (q[i+2]**2)/h[i+2]) / (2*dx)

    # Gradient de la surface libre eta = h + b
    eta = h + b
    for i in range(1, len(h)-1):
        # Terme source de pression : g * h * d(eta)/dx
        detadx = (eta[i+1] - eta[i-1]) / (2*dx)
        dhu2dx_shall[i] = h[i] * detadx
        dbdx[i] = (b[i+1] - b[i-1]) / (2*dx)

    # Conditions aux limites
    dbdx[0] = dbdx[1]
    dhu2dx_conv[0] = dhu2dx_conv[1]
    dhu2dx_shall[0] = dhu2dx_shall[1]
    dbdx[-1] = dbdx[-2]
    dhu2dx_conv[-1] = dhu2dx_conv[-2]
    dhu2dx_shall[-1] = dhu2dx_shall[-2]
    dbdx = 0
    
    return dbdx, dhu2dx_conv, dhu2dx_shall

def upwind1(un, hn, eta, dx, u_in):
    u = un.copy()
    h = hn.copy()

    duhdx = np.zeros_like(h)
    ududx = np.zeros_like(u)
    detadx = np.zeros_like(u)

    # duhdx[1] = (u[1]*h[1] - u_in*h[0]) / dx
    # ududx[1] = u[1]*(u[1] - u_in) / dx
    # detadx[1] = (eta[1] - eta[0]) / (2*dx)
    
    for i in range(1, len(u)-1):
        if u[i] >= 0:
            duhdx[i] = (u[i]*h[i] - u[i-1]*h[i-1]) / dx
            ududx[i] = u[i]*(u[i] - u[i-1]) / dx
        else :
            duhdx[i] = (u[i+1]*h[i+1] - u[i]*h[i]) / dx
            ududx[i] = u[i]*(u[i+1] - u[i]) / dx

        detadx[i] = (eta[i+1] - eta[i-1]) / (2*dx)

    return duhdx, ududx, detadx