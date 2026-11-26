import numpy as np

def apply_BC(q, h, q0, h0, g):
    # Sécurité pour éviter les divisions par zéro si h est très petit
    eps = 1e-6

    # ===================================
    # ENTRÉE (i=0) : régime fluvial
    # ===================================
    h1_safe = max(h[1], eps)
    u1 = q[1] / h1_safe
    c1 = np.sqrt(g * h1_safe)
    R_minus = u1 - 2 * c1  # Invariant sortant venant de l'intérieur
    
    q[0] = q0
    
    # Pour éviter l'équation implicite sur h[0], on linéarise :
    # On utilise c1 pour estimer la vitesse u0 = q0 / h0 ~ q0 / (c1^2 / g)
    # Ou plus simple et standard : on injecte u0_approx = q0 / h[1]
    u0_approx = q0 / h1_safe
    
    # On en déduit c0 puis h[0]
    c0 = (u0_approx - R_minus) / 2
    c0 = max(c0, eps) # Sécurité physique (célérité positive)
    h[0] = (c0**2) / g

    # ===================================
    # SORTIE (i=-1) : régime fluvial
    # ===================================
    h_n2_safe = max(h[-2], eps)
    u_n2 = q[-2] / h_n2_safe
    c_n2 = np.sqrt(g * h_n2_safe)
    R_plus = u_n2 + 2 * c_n2  # Invariant sortant venant de l'intérieur
    
    # Hauteur imposée en sortie
    h[-1] = h0
    c_out = np.sqrt(g * max(h[-1], eps))
    
    # On libère le débit q[-1] via R+
    u_out = R_plus - 2 * c_out
    q[-1] = u_out * h[-1]
    
# def apply_BC(q, h):
#     q[-1] = q[-2]
    # h[0] = h[1]
    # h[-1] = h[-2]
    # a = 1

def bot_ref(x):
    return np.where(
        (x > 8) & (x < 12),
        (0.2 - 0.05 * (x - 10.)**2)*4,
        0.0
    )
    
def bot_plat(x):
    return np.zeros_like(x)

def bot_lincroi(x):
    return np.zeros_like(x) + 2*x/len(x)

def bot_descente(x):
    return 0.5*np.cos(2*np.pi*x/len(x))+0.25
    
def bot_descente2(x):
    return 0.5*np.cos(15*np.pi*x/len(x))+0.25

def bot_chute1(x):
    b = np.zeros_like(x)
    for k in range(len(b)):
        if k == (len(b) // 2):
            b[k:] = 1
    return b    

def bot_cote(x):
    b = np.zeros_like(x)
    for k in range(len(b)):
        if k >= (len(b)*2 // 3):
            b[k] = b[k-1]+0.1
    return b