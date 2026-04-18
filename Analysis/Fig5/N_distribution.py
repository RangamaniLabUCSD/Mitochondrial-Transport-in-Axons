#Import relevant libraries
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import curve_fit
import os
import numba as nb
import matplotlib as mpl
import scipy
import math
from scipy.stats import gaussian_kde
from scipy.interpolate import UnivariateSpline
from scipy import interpolate
from scipy.optimize import curve_fit

#State plotting style parameters
fs = 20.
plt.rcParams.update({'font.size': fs, 'font.family':'arial', 'font.weight'
                    :'normal'})
plt.rcParams["axes.linewidth"] = 1.0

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
feed_dt0 = 10 #Number of timesteps in between trying to introduce a new mitochondrial particle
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
runnum = 10 #Number of simulations to analyze per parameter set

Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
feed_dt = feed_dt0*polylen

#Computes chain length array
@nb.jit()
def len_dist(mito_a,mito_r):
    mito = np.concatenate((mito_a,mito_r),axis = 0)
    if len(mito) == 0:
        return 0
    chain_len = np.zeros(int(np.max(mito[:,4]))+1) #Gives the maximum chain ID
    for i in range(0,max(mito[:,4])+1): #Loops over the maximum chain ID
        count = 0 #Initialize a counter
        for j in range(0,len(mito)): #Loops over all of the mitochondrial beads
            if mito[j][4] == i: #If the mitochondrial chain ID matches the current chain ID, uptick count
                count += 1
        chain_len[i] = count #So number of beads with the chain ID 'i' stored in ith element of chain_len

    chain_den = np.zeros(int(np.max(chain_len)+1))  #Makes a longest chain +1 size array
    for i in range(0,len(chain_len)):  #Again loops over chain IDs
        chain_den[int(chain_len[i])] += 1 #If the count at chain ID i is x, adds one to chain_den at x
    avg_len = 0
    for i in range(1,len(chain_den)):
        avg_len += i*chain_den[i]    
    if np.sum(chain_den[1:]) == 0:
        return 0
    else:
        avg_len = avg_len/np.sum(chain_den[1:])
        return avg_len 

#For Fission
fus = 0
kfus = 0
fus_cut = 0
fisparam = [0,.01,.1,1,10,100]
endcalc = 8000
avg_len_mast = np.zeros((len(fisparam),runnum,int(endcalc/savefreq)-1))
x = np.linspace(dt,endcalc*dt,len(avg_len_mast[0,0,:]))
den = .9
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.))
for i in range(len(fisparam)):
    #print(i)
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        countrel = 0
        avg_len_temp = np.zeros(int(endcalc/savefreq)-1)
        feed_dt = feed_dt0*polylen
        
        if i == 0:
            fis = 0
            kfis = 0
        else:
            fis = 1
            kfis = fisparam[i]
        
        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq): 
        
            if i == 0:
                data1 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            else:
                data1 = np.load('../../Trajectories/Fig5/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            
            avg_len_temp[int(l/savefreq - 1)] = len_dist(mito_a_1,mito_r_1)

        avg_len_mast[i][m][:] = avg_len_temp
        
avg_len_mast_mean = np.zeros((len(fisparam),int(endcalc/savefreq)-1))
avg_len_mast_stdev = np.zeros((len(fisparam),int(endcalc/savefreq)-1))
for j in range(0,len(fisparam)):
    avg_len_mast_mean[j,:] = np.mean(avg_len_mast[j,:,:],axis=0)
    avg_len_mast_stdev[j,:] = np.std(avg_len_mast[j,:,:],axis=0)
    
cmap = mpl.colormaps['Blues']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]] 
plt.figure(figsize=(8, 6))
fs = 20

for i in range(0,len(fisparam)):
    if i == 0:
        plt.plot(x,avg_len_mast_mean[i],color = 'black',label = r'$k_{fission} = 0$')
        plt.fill_between(x,avg_len_mast_mean[i]-avg_len_mast_stdev[i],avg_len_mast_mean[i]+avg_len_mast_stdev[i],color='black',alpha = 0.2)  
    else:
        plt.plot(x,avg_len_mast_mean[i],label = r'$k_{fission} = %.2f s^{-1}$'%fisparam[i],color=colors_use[i-1])
        plt.fill_between(x,avg_len_mast_mean[i]-avg_len_mast_stdev[i],avg_len_mast_mean[i]+avg_len_mast_stdev[i],color=colors_use[i-1],alpha = 0.2)     
plt.ylim(1,6)
plt.xlim(0,28)
plt.ylabel(r'$\langle N_{chain} \rangle$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(fontsize = fs)
plt.savefig('Fig5_a.svg',dpi=400,bbox_inches='tight')
plt.clf()

#For Fusion
fis = 0
kfis = 0
fusparam = [0,.01,.1,1,10,100]
endcalc = 8000
avg_len_mast = np.zeros((len(fusparam),runnum,int(endcalc/savefreq)-1))
den = .9
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.))
for i in range(len(fusparam)):
    #print(i)
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        countrel = 0
        avg_len_temp = np.zeros(int(endcalc/savefreq)-1)
        feed_dt = feed_dt0*polylen
        
        if i == 0:
            fus = 0
            kfus = 0
            fus_cut = 0
        else:
            fus = 1
            kfus = fusparam[i]
            fus_cut = 1.1
            
        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq):
        
            if i == 0:
                data1 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            else:
                data1 = np.load('../../Trajectories/Fig5/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            
            avg_len_temp[int(l/savefreq - 1)] = len_dist(mito_a_1,mito_r_1)

        avg_len_mast[i][m][:] = avg_len_temp
        
avg_len_mast_mean = np.zeros((len(fisparam),int(endcalc/savefreq)-1))
avg_len_mast_stdev = np.zeros((len(fisparam),int(endcalc/savefreq)-1))
for j in range(0,len(fisparam)):
    avg_len_mast_mean[j,:] = np.mean(avg_len_mast[j,:,:],axis=0)
    avg_len_mast_stdev[j,:] = np.std(avg_len_mast[j,:,:],axis=0)

cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]] 
plt.figure(figsize=(8, 6))
fs = 20

for i in range(0,len(fusparam)):
    if i == 0:
        plt.plot(x,avg_len_mast_mean[i],color = 'black',label = r'$k_{fusion} = 0$')
        plt.fill_between(x,avg_len_mast_mean[i]-avg_len_mast_stdev[i],avg_len_mast_mean[i]+avg_len_mast_stdev[i],color='black',alpha = 0.2)  
    else:
        plt.plot(x,avg_len_mast_mean[i],label = r'$k_{fusion} = %.2f s^{-1}$'%fusparam[i],color=colors_use[i-1])
        plt.fill_between(x,avg_len_mast_mean[i]-avg_len_mast_stdev[i],avg_len_mast_mean[i]+avg_len_mast_stdev[i],color=colors_use[i-1],alpha = 0.2)     
plt.ylim(1,11)
plt.xlim(0,28)
plt.ylabel(r'$\langle N_{chain} \rangle$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(fontsize = fs)
plt.savefig('Fig5_d.svg',dpi=400,bbox_inches='tight')
plt.clf()

