#Import relevant libraries
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import numba as nb
import matplotlib
import matplotlib.style as mplstyle
mplstyle.use('fast')
matplotlib.use('Agg') 

#Simulation Parameters
gamma_a = 1 #Friction coefficient of axon [Pa.s]
gamma_m = 1 #Friction coefficient of mitochondria [Pa.s]
R = 1 #Radius of the axon [su = .5 micron]
N = 96 #Discretization - number of nodes to complete a full rotation about the cylinder (angular nodes)
dtheta = 2*np.pi/N #Angle discretization 
Lx = 101 #Number of nodes along the length of the cylinder (101 ~ 3.8 micron)
per = 5 #Number of membrane nodes in between actin rings
l0 = 2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.) #initial distances between nodes in triangular mesh [su]
l0_a = 1 #Rest length of actin rings [su]
kb = 5E-19 #Membrane bending modulus [J]
kb_mito = 1E-19 #Mitochondrial bending modulus [N.m^{2}]
ks = 2.06E-4 #Spectrin spring constant [N/m]
ks_mito = 100 #Mitochondrial stretching modulus [N/m]
ka = .26 #Actin spring constant [N/m]
km = 1E-15 #Area Elasticity modulus [J]
kt = 0 #Surface Tension coefficient [N/m]
mito_size = .5 #Diameter of mitochondria [su]
kw = 5E-15 #WCA energy coefficient [J]
k_mito = 40 #Mito-mito steric spring constant [N/m]
#k_osm = 1E6 #Osmotic pressure Coefficient [N/m^2]
#VT = 3. #Target Volume as a factor of initial volume for osmotic pressure
v0 = .5E-6 #Self propulsion velocity [m/s]
Ainit = 4*np.tan(np.pi/6.)*(R*np.sin(dtheta/2.))**2. #Calculates initial area for area elasticity [su^2]
den = 0.9 #Max density as a multiplicative factor of max volume fraction for HCP spheres in an arbitrary volume \phi_{max} ~ .741 
savefreq = 10 #Save frequency
feed_dt = 50 #Number of timesteps in between trying to introduce a new mitochondrial particle
dt = 5E-3 #timestep [s]
T = 40 #Total simulation time [s]
mito_on = 1 #Include mitochondria? (0 no ; 1 yes)
mem_def = 0 #Deformable membrane? (0 no ; 1 yes)
mitopoly = 1 #Polymeric mitochondria (0 spheres ; 1 chains)
polylen = 5 #Number of beads in a mito chain
fis = 0 #Include mitochondrial fission? (0 no ; 1 yes)
kfis = 0 #Mitochondrial fission rate [s^{-1}]
fus = 0 #Include mitochondrial fusion? (0 no ; 1 yes)
kfus = 0 #Mitochondrial fusion rate [s^{-1}]
fus_cut = 0 #Cutoff distance for mitochondrial fusion
runnum = 0 #Which simulation replicate will be made into a movie/picture
    
#Initialize figure
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
#Plotting function
def plot_axon(T,dt,savefreq,mito_on,path,fig,ax):
    #Make the directory of the above parameters if it does not already exist
    if os.path.exists('../Pictures/'+dirparams+'_'+str(runnum)) == False:
        os.makedirs('../Pictures/'+dirparams+'_'+str(runnum))
        
    for i in range(0,frame,savefreq): #For movies
    #for i in frames: #For stills
    
        print(i)
        #format figure
        ax.set_xlim([0,Lx*l0])
        ax.set_ylim([-R,R])
        ax.set_zlim([-R,R])
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_xlabel(r'$X [\mu m]$')
        ax.set_ylabel(r'$Y [\mu m]$')
        ax.set_zlabel(r'$Z [\mu m]$')

        #Checks to see if the pictures have already been made - also let's you partially make movies as it can take a while
        if os.path.exists('../Pictures/'+dirparams+'_'+str(runnum)+f'/{i}.png') == True:
        #if os.path.exists('../Pictures/'+dirparams+'_'+str(runnum)+f'/{i}.svg') == True:
            continue
            
        #Import data
        data = np.load(path+f'/run_{runnum}/time_'+str(i)+'.npz')
        
        #extract mitochondrial positions, and membrane neighbor information for spectrin/actin
        pos = data['positions']
        if mito_on == 1:
            mito_a = data['mito_a']
            mito_r = data['mito_r']
        adj = data['adj']
        adja = data['adja']
        
        if mito_on == 1:
            
            #Plots anterograde(darkseagreen) and retrograde(thistle) mitochondria
            ax.scatter3D(mito_a[:,0],mito_a[:,1],mito_a[:,2],color='darkseagreen',s = 400*(R/1.)*(mito_size/.5),alpha=.5)
            ax.scatter3D(mito_r[:,0],mito_r[:,1],mito_r[:,2],color='thistle',s=400*(R/1.)*(mito_size/.5),alpha=.5)
            
        #Plot spectrin(bisque) and actin(darkgoldenrod)
        for j in range(len(pos)):
            for k in range(j,len(pos)):
                if adj[j][k] == 1 and j != k:
                    ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'bisque',alpha = 0.25)
                if adja[j][k] == 1 and j != k:
                    ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'darkgoldenrod',alpha = .25)
                    
        #Save the frame(s) as svg, png, or both
        fig.savefig('../Pictures/'+dirparams+'_'+str(runnum)+f'/{i}.svg',dpi=400)
        fig.savefig('../Pictures/'+dirparams+'_'+str(runnum)+f'/{i}.png',dpi=400)
        
        #Clears ax so that next frame can be plotted
        plt.cla()
        #plt.clf()
      
#For Movie 1:
'''
den = 0.3
kb_mito = 1E-21
frame = 8000
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/physiological/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)
'''
#For Movie 2:
'''
den = 0.9
kb_mito = 1E-21
frame = 8000
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/physiological/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)      
'''      
#For Movie 3:

den = 0.3
kb_mito = 1E-21
frame = 8000
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/Fig2/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)

#For Movie 4:
'''
den = 0.9
kb_mito = 1E-21
frame = 8000
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/Fig2/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)
'''

#For Movie 5:
'''
den = 0.9
kb_mito = 1E-19
frame = 8000
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/Fig3/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)
'''

#For Movie 6:

'''
den = 0.9
kb_mito = 1E-19
frame = 8000
mitopoly = 0
polylen = 1
feed_dt = feed_dt0*polylen
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/Fig4/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)
'''

#For Movie 7:

'''
den = 0.9
kb_mito = 1E-19
frame = 8000
mitopoly = 1
polylen = 5
fis = 1
kfis = 100
feed_dt = feed_dt0*polylen
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/Fig5/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)
'''

#For Movie 8:

'''
den = 0.9
kb_mito = 1E-19
frame = 8000
mitopoly = 1
polylen = 5
fus = 1
kfus = 100
fus_cut = 1.1
feed_dt = feed_dt0*polylen
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/Fig5/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)
'''
    
#For Movie 9:
'''
den = 0.9
kb = 5E-19
frame = 8000
mitopoly = 0
polylen = 1
mem_def = 1
feed_dt = feed_dt0*polylen
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/Fig6/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)
'''
#For Movie 10:
'''
den = 0.9
kb = 5E-19
frame = 8000
mitopoly = 1
polylen = 5
mem_def = 1
feed_dt = feed_dt0*polylen
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
path = '../Trajectories/Fig6/'+dirparams
plot_axon(T,dt,savefreq,mito_on,path,fig,ax)
'''
    
