import numpy as np
import matplotlib.pyplot as plt
from schema import *
from BC import *
from solver import *

def compile(x, q, h, b, dx, dt, g, nt, schema, q0, h0):
    h_init = h[0]
    timestosave = np.arange( 0 , 64 , 1 ) #
    savedsolutions = [ ]
    savedtimes = [ ]

    
    for n in range(nt):
        # ===================================
        # Calcul des solutions
        # ===================================
        if schema == 'EE':
            q, h = compute_SWE_EE(q, h, b, dx, dt, g) # Euler Explicite
        elif schema == 'EE_up':
            q, h = compute_SWE_EE_up(q, h, b, dx, dt, g, q0, h0) # EE upwind
        elif schema == 'RK2':
            q, h = compute_SWE_RK2(q, h, b, dx, dt, g) # Runge-Kutta 2
        elif schema == 'RK4':
            q, h = compute_SWE_RK4(q, h, b, dx, dt, g) # Runge-Kutta 4
        elif schema == 'RK2_up':
            q, h = compute_SWE_RK2_up(q, h, b, dx, dt, g) # Runge-Kutta 2 upwind
        elif schema == 'RK4_up':
            q, h = compute_SWE_RK4_up(q, h, b, dx, dt, g) # Runge-Kutta 4 upwind
        else:
            print('Mauvais schéma. Entree valide : EE - RK2 - RK4 - EE_up - RK2_up - RK4_up')
            break

        # ===================================
        # Sécurité
        # ===================================
        
        if np.isnan(q).any():
            print("Instabilité détectée.")
            break
        # ===================================
        # Visualisation
        # ===================================

        if n % 100 == 0:
            plt.clf()
            plt.plot(x, h, 'b-', linewidth=2, label='Surface')
            plt.plot(x, b, color='orange',linewidth=2, label='Fond')
            plt.fill_between(x, b, h, color='skyblue', alpha=0.5)
            plt.fill_between(x, -1, b, color='gray', alpha=0.3)
            
            plt.title(f"SWE - t = {n*dt:.2f}s")
            plt.ylim(min(b) - 0.5, 5*h_init/3)
            plt.xlim(0, max(x))
            plt.grid(True, alpha=0.5)
            plt.savefig(f'{n}.png')
            plt.show()

        if n % 1000:
            if len( savedtimes ) < len(timestosave) :
                if n*dt >= timestosave[len(savedtimes)] :
                    savedsolutions.append( h.copy())
                    savedtimes.append(n*dt)
                    print(n , "t =" , n*dt )

    fig , axes = plt.subplots( 8 , 4 , figsize=(8, 13 ) )
    nx = len(x)

    for k , ax in enumerate ( axes.flat ):
        if k < len(savedsolutions) :
            hplot = savedsolutions[k]
            ax.plot( x , hplot , color='blue')
            ax.plot( x , b, color='orange')
            ax.fill_between(x, b, hplot, color='skyblue', alpha=0.5)
            ax.fill_between(x, -1, b, color='gray', alpha=0.3)
            ax.set_ylim(min(b) - 0.5, 5*h_init/3)
            ax.set_title(f"t={k}" , loc='left' , fontsize=6)
            ax.tick_params(axis='both' , labelsize=6)
            ax.set_xlabel("x" ,fontsize=5 )
            ax.set_ylabel( "h" , fontsize = 5)
    plt.subplots_adjust( left=0.06 , right=0.98 , bottom =0.06 , top =0.95 , wspace =0.25 , hspace =0.35)
    plt.savefig(f'image/SWE_sol_{schema}.png')
    plt.show()


def compile_comp(x, q, h, b, dx, dt, g, nt, schema, q0, h0):
    instability = 0
    h_init = h[0]
    timestosave = np.arange( 0 , 64 , 1 ) #
    savedsolutions = {}
    data_saved = {}
    savedtimes = []
    
    for n in range(nt):
        data = {}
        # ===================================
        # Controle des schemas
        # ===================================
        for schem in schema:
            if schem == 'EE':
                q, h = compute_SWE_EE(q, h, b, dx, dt, g) # Euler Explicite
            elif schem == 'EE_up':
                q, h = compute_SWE_EE_up(q, h, b, dx, dt, g) # EE upwind
            elif schem == 'RK2':
                q, h = compute_SWE_RK2(q, h, b, dx, dt, g) # Runge-Kutta 2
            elif schem == 'RK4':
                q, h = compute_SWE_RK4(q, h, b, dx, dt, g) # Runge-Kutta 4
            elif schem == 'RK2_up':
                q, h = compute_SWE_RK2_up(q, h, b, dx, dt, g, q0, h0) # Runge-Kutta 2 upwind
            elif schem == 'RK4_up':
                q, h = compute_SWE_RK4_up(q, h, b, dx, dt, g) # Runge-Kutta 4 upwind
                
            # ===================================
            # Sécurité
            # ===================================
            if np.isnan(q).any():
                print("Instabilité détectée.")
                instability = 1
                break
            
            d1 = {schem : [q, h]}
            data = data | d1
        if instability == 1:
            break
        # ===================================
        # Visualisation pour le GIF
        # ===================================
        if n % 100 == 0:
            plt.clf()
            for k, v in enumerate(data):
                hplot = data[v][1]
                plt.plot(x, hplot, linewidth=2, label=f'Surface - {v}')
            plt.plot(x, b, color='orange',linewidth=2, label='Fond')
            plt.fill_between(x, b, hplot, color='skyblue', alpha=0.5)
            plt.fill_between(x, -1, b, color='gray', alpha=0.3)
            plt.legend()
            plt.title(f"SWE - t = {n*dt:.2f}s")
            plt.ylim(min(b) - 0.5, 5*h_init/3)
            plt.xlim(0, max(x))
            plt.grid(True, alpha=0.5)
            plt.savefig(f'{n}.png')
            plt.show()

        # ===================================
        # Visualisation pour le tableau
        # ===================================
        if n % 1000:
            tmp = {}
            if len( savedtimes ) < len(timestosave) :
                if n*dt >= timestosave[len(savedtimes)] :
                    savedtimes.append(n*dt)
                    for k, v in enumerate(data):
                        tmp = {f'{v}' : data[v][1]}
                        savedsolutions = savedsolutions | tmp
                    data_saved = data_saved | {n*dt : savedsolutions}
                    print(n , "t =" , n*dt )
    
    fig , axes = plt.subplots( 8 , 4 , figsize=(8, 13 ) )
    nx = len(x)
    
    for k , ax in enumerate ( axes.flat ):
        if k < len(data_saved) :
            for key, val in enumerate(data_saved):
                tmp = data_saved[list(data_saved.keys())[k]]
                for sch in schema:
                    hplot = tmp[sch]
                    ax.plot( x , hplot, label=f'{val}')
            ax.plot( x , b, color='orange')
            ax.fill_between(x, b, hplot, color='skyblue', alpha=0.5)
            ax.fill_between(x, -1, b, color='gray', alpha=0.3)
            ax.set_ylim(min(b) - 0.5, 5*h_init/3)
            ax.set_title(f"t={k}" , loc='left' , fontsize=6)
            ax.tick_params(axis='both' , labelsize=6)
            ax.set_xlabel("x" ,fontsize=5 )
            ax.set_ylabel( "h" , fontsize = 5)
    plt.subplots_adjust( left=0.06 , right=0.98 , bottom =0.06 , top =0.95 , wspace =0.25 , hspace =0.35)
    plt.savefig(f'image/SWE_sol_{schema}.png')
    plt.show()
    
    # return(data_saved)