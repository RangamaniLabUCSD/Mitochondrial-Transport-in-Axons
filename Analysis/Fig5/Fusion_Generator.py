#Import relevant libraries
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import curve_fit
import os
import numba as nb
import matplotlib as mpl
import scipy
from scipy.stats import gaussian_kde

#State plotting style parameters
fs = 20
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

Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.))
feed_dt = feed_dt0*polylen
    
def sigmoid (x, A, h, slope, C):
    return 1 / (1 + np.exp ((x - h) / slope)) *  A + C

@nb.jit()
def mag(a):
    mag = np.sqrt(np.dot(a,a))
    return mag
    
#Ensemble speed calculator
@nb.jit(parallel=True)
def calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt):
    vel = np.zeros(len(mito_a_1)+len(mito_r_1))
    velx = np.zeros(len(mito_a_1)+len(mito_r_1))
    velr = np.zeros(len(mito_a_1)+len(mito_r_1))
    avg_vel = 0
    avg_velx = 0
    avg_velr = 0
    
    #Anterograde population
    for k in range (0,len(mito_a_2)):
        for j in range(0,len(mito_a_1)):
            if mito_a_2[k][3] == mito_a_1[j][3] and mag(mito_a_2[k,0:3] - mito_a_1[j,0:3]) < 2.*R:
                avg_vel += mag(mito_a_2[k,0:3] - mito_a_1[j,0:3])
                avg_velx += abs(mito_a_2[k][0] - mito_a_1[j][0])
                avg_velr += np.sqrt((mito_a_2[k][1] - mito_a_1[j][1])**2.+(mito_a_2[k][2] - mito_a_1[j][2])**2.)
    #Retrograde population
    for k in range (0,len(mito_r_2)):
        for j in range(0,len(mito_r_1)):
            if mito_r_2[k][3] == mito_r_1[j][3] and mag(mito_r_2[k,0:3] - mito_r_1[j,0:3]) < 2.*R:
                avg_vel += mag(mito_r_2[k,0:3] - mito_r_1[j,0:3])
                avg_velx += abs(mito_r_2[k][0] - mito_r_1[j][0])
                avg_velr += np.sqrt((mito_r_2[k][1] - mito_r_1[j][1])**2.+(mito_r_2[k][2] - mito_r_1[j][2])**2.)
    if len(mito_a_1)+len(mito_r_1) != 0:
        return .5*avg_vel/((len(mito_a_1)+len(mito_r_1))*savefreq*dt), .5*avg_velx/((len(mito_a_1)+len(mito_r_1))*savefreq*dt), .5*avg_velr/((len(mito_a_1)+len(mito_r_1))*savefreq*dt) #10 converts to micron/sec ; dividing by num mito makes it a particle avg
    else:
        return 0, 0, 0
        
#Calculates nematic order about the long axis of the axon
def calc_NematicOrder(mito_a,mito_r,mito_size,eps):
    nem = []
    refvec = np.array([1.,0,0])
    for i in range(0,len(mito_a)):
        for j in range(0,len(mito_a)):
            if mag(mito_a[j][0:3] - mito_a[i][0:3]) <= mito_size + eps and mito_a[j][4] == mito_a[i][4] and i!=j:
                orvec = mito_a[j][0:3] - mito_a[i][0:3]
                nem = np.append(nem,3*(np.dot(orvec,refvec)/(mag(orvec)*mag(refvec)))**2. - 1)
    for i in range(0,len(mito_r)):
        for j in range(0,len(mito_r)):
            if mag(mito_r[j][0:3] - mito_r[i][0:3]) <= mito_size + eps and mito_r[j][4] == mito_r[i][4] and i!=j:
                orvec = mito_r[j][0:3] - mito_r[i][0:3]
                nem = np.append(nem,3*(np.dot(orvec,refvec)/(mag(orvec)*mag(refvec)))**2. - 1)
    nem = .5*np.mean(nem)
    #print(nem)
    if nem.size == 0 or np.isnan(nem) == True:
        return 0
    else:
        return nem
        
#Calculates average shape factor of mitochondria       
@nb.jit()
def Shape_Factor(mito_a,mito_r):
    mito = np.concatenate((mito_a,mito_r))
    sf = 0
    sfind = np.zeros(len(set(mito[:,4])))
    for i in set(mito[:,4]):
        sftemp = 0
        count = 0
        COMtemp = np.zeros(3)
        for j in range(0,len(mito)):
            if mito[j][4] == i:
                COMtemp += mito[j][0:3]
                count += 1
        for j in range(0,len(mito)):
            if mito[j][4] == i and mag(mito[j][0:3] - (COMtemp/count)) <= count/2.:
                sftemp += 4*(mag(mito[j][0:3] - (COMtemp/count)))**2.
        sf += sftemp/((count**2.)*len(set(mito[:,4])))
    return sf

fusparam = [0,.01,.1,1,10,100]
endcalc = 8000
nemor = np.zeros((len(fusparam),runnum,int(endcalc/savefreq)-1))
sf_mast = np.zeros((len(fusparam),runnum,int(endcalc/savefreq)-1))
corr = np.zeros((len(fusparam),runnum))
avg_vel_mast = np.zeros((len(fusparam),runnum,int(endcalc/savefreq)-1))
avg_vel_mastx = np.zeros((len(fusparam),runnum,int(endcalc/savefreq)-1))
avg_vel_mastr = np.zeros((len(fusparam),runnum,int(endcalc/savefreq)-1))
x = np.linspace(dt,endcalc*dt,len(avg_vel_mast[0,0,:]))
maxvind = np.zeros(len(fusparam))
maxNind = np.zeros(len(fusparam))
reltime_mast = np.zeros((len(fusparam),runnum))
#Master function - Calculates absolute velocity, shape factor, and nematic order as functions of time, relief time, and max indices
for i in range(len(fusparam)):
    #print(i)
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        countrel = 0
        nemor_temp = np.zeros(int(endcalc/savefreq)-1)
        sf_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr = np.zeros(int(endcalc/savefreq)-1)
        
        if i == 0:
            dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
        else:
            fus = 1
            kfus = fusparam[i]
            fus_cut = 1.1
            dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq): #For calculating relative velocities
            #print(l)
            
            if i == 0:
                data1 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
                data2 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            else:
                data1 = np.load('../../Trajectories/Fig5/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
                data2 = np.load('../../Trajectories/Fig5/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            nemor_temp[int(l/savefreq - 1)] = calc_NematicOrder(mito_a_1,mito_r_1,mito_size,mito_size/10)
            sf_temp[int(l/savefreq - 1)] = Shape_Factor(mito_a_1,mito_r_1)
            if nemor_temp[int(l/savefreq - 1)] == 0 and (maxNind[i] == 0 or int(l/savefreq - 1) < maxNind[i]) and (l/savefreq - 1) > 80:
                maxNind[i] = int(l/savefreq - 1)
                    
            avg_vel_temp[int(l/savefreq - 1)],avg_vel_tempx[int(l/savefreq - 1)],avg_vel_tempr[int(l/savefreq - 1)] = calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt)
            if avg_vel_tempx[int(l/savefreq - 1)] == 0 and (maxvind[i] == 0 or int(l/savefreq - 1) < maxvind[i]) and (l/savefreq - 1) > 80:
                maxvind[i] = int(l/savefreq - 1)
                      
            if (l/savefreq - 1) > 80 and avg_vel_tempx[int(l/savefreq - 1)] >= .475 and countrel == 0:
                reltime_mast[i][m] = int(l/savefreq - 1)*.05
                countrel = 1
        
        corr[i][m] = np.corrcoef(sf_temp[0:int(reltime_mast[i][m]/.05)],nemor_temp[0:int(reltime_mast[i][m]/.05)])[0,1] 
        print(fusparam[i],m)   
        print(sf_temp[0:int(reltime_mast[i][m]/.05)])
        print(nemor_temp[0:int(reltime_mast[i][m]/.05)])
        print(np.corrcoef(sf_temp[0:int(reltime_mast[i][m]/.05)],nemor_temp[0:int(reltime_mast[i][m]/.05)])[0,1])     
        sf_mast[i][m][:] = sf_temp
        nemor[i][m][:] = nemor_temp
        avg_vel_mast[i][m][:] = avg_vel_temp
        avg_vel_mastx[i][m][:] = avg_vel_tempx
        avg_vel_mastr[i][m][:] = avg_vel_tempr
        #print(avg_vel_temp)
        
for i in range(0,len(maxvind)):
    if maxvind[i] == 0:
        maxvind[i] = int(endcalc/savefreq)    
print('maxvind: ',maxvind)

reltime_avg = np.zeros(len(fusparam))
reltime_std = np.zeros(len(fusparam))
for i in range(0,len(fusparam)):
    reltime_avg[i] = np.mean(reltime_mast[i][:])
    reltime_std[i] = np.std(reltime_mast[i][:])
        
avg_vel_mast_mean = np.zeros((len(fusparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanx = np.zeros((len(fusparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev = np.zeros((len(fusparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevx = np.zeros((len(fusparam),int(endcalc/savefreq)-1))
nemor_mean = np.zeros((len(fusparam),int(endcalc/savefreq)-1))
nemor_std = np.zeros((len(fusparam),int(endcalc/savefreq)-1))
sf_mean = np.zeros((len(fusparam),int(endcalc/savefreq)-1))
sf_std = np.zeros((len(fusparam),int(endcalc/savefreq)-1))
corr_mean = np.zeros(len(fusparam))
corr_std = np.zeros(len(fusparam))
for j in range(0,len(fusparam)):
    avg_vel_mast_mean[j,:] = np.mean(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_stdev[j,:] = np.std(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_meanx[j,:] = np.mean(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_stdevx[j,:] = np.std(avg_vel_mastx[j,:,:],axis=0)
    nemor_mean[j,:] = np.mean(nemor[j,:,:],axis=0)
    nemor_std[j,:] = np.std(nemor[j,:,:],axis=0)
    sf_mean[j,:] = np.mean(sf_mast[j,:,:],axis=0)
    sf_std[j,:] = np.std(sf_mast[j,:,:],axis=0)
    corr_mean[j] = np.mean(corr[j,:],axis=0)
    corr_std[j] = np.std(corr[j,:],axis=0)
    
p0 = [max(reltime_avg),np.mean(fusparam),max(reltime_avg)-min(reltime_avg),np.mean(reltime_avg)]
popt,pcov = curve_fit(sigmoid,fusparam,reltime_avg,p0,method='lm')

cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]] 
plt.figure(figsize=(8, 6))
fs = 20

for i in range(0,len(fusparam)):
    if i == 0:
        pass
    else:
        plt.plot(x[0:int(maxvind[i])],avg_vel_mast_meanx[i][0:int(maxvind[i])],label = r'$k_{fusion} = %.1e s^{-1}$'%fusparam[i],color=colors_use[i-1])
        plt.fill_between(x[0:int(maxvind[i])],avg_vel_mast_meanx[i][0:int(maxvind[i])]-avg_vel_mast_stdevx[i][0:int(maxvind[i])],avg_vel_mast_meanx[i][0:int(maxvind[i])]+avg_vel_mast_stdevx[i][0:int(maxvind[i])],color=colors_use[i-1],alpha = 0.2)     
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,25)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(fontsize = fs)
plt.savefig('Vx_Fusion.svg',dpi=400,bbox_inches='tight')
plt.clf()

cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]] 
plt.figure(figsize=(8, 6))
fs = 20
den = .9
for i in range(0,len(fusparam)):
    if i == 0:
        pass
    else:
        plt.plot(x[0:int(maxvind[i])],avg_vel_mast_mean[i][0:int(maxvind[i])],label = r'$k_{fusion} = %.1e s^{-1}$'%fusparam[i],color=colors_use[i-1])
        plt.fill_between(x[0:int(maxvind[i])],avg_vel_mast_mean[i][0:int(maxvind[i])]-avg_vel_mast_stdev[i][0:int(maxvind[i])],avg_vel_mast_mean[i][0:int(maxvind[i])]+avg_vel_mast_stdev[i][0:int(maxvind[i])],color=colors_use[i-1],alpha = 0.2)     
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,25)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(fontsize = fs)
plt.savefig('V_Fusion.svg',dpi=400,bbox_inches='tight')
plt.clf()

cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]
plt.figure(figsize=(8, 6))
fs = 20

fusres = np.logspace(-3,2,100)
fusparambar = [0,1,2,3,4,5]
fusparambarres = np.linspace(0,max(fusparambar),100)
plt.bar(np.asarray(fusparambar[0:5]),np.flip(reltime_avg[1:6]),yerr = np.flip(reltime_std[1:6]), capsize=8, color=colors_use)
plt.plot(fusparambarres,sigmoid(np.flip(fusres), *popt),linestyle='--',linewidth = 5, color = 'red',label = r'fit: $\tau_{relieve} = \frac{%.2f}{1+e^{\frac{k_{fusion} - %.2f}{%.2f}}} + %.2f$'%tuple(popt))
plt.bar(5,reltime_avg[0],yerr=reltime_std[0], capsize=8, color = 'white',edgecolor='black',hatch='*')
plt.xticks(fusparambar,[r'$10^{2}$',r'$10^{1}$',r'$10^{0}$',r'$10^{-1}$',r'$10^{-2}$','0'],fontsize=fs)
plt.ylabel(r'$\tau_{relieve} [s]$',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xlabel(r'$k_{fusion} [s^{-1}]$',fontsize = fs)
plt.legend(fontsize=fs)
plt.ylim(0,16)
plt.savefig('Fig5_H.svg',dpi=400,bbox_inches='tight')
plt.clf()

fusparambar = [0,1,2,3,4,5]
plt.bar(np.asarray(fusparambar[1:6]),corr_mean[1:6],yerr = corr_std[1:6], capsize=8, color=colors_use)
plt.bar(0,corr_mean[0],yerr=corr_std[0], capsize=8, color = 'white',edgecolor='black',hatch='*')
plt.xticks(fusparambar,['0',r'$10^{-2}$',r'$10^{-1}$',r'$10^{0}$',r'$10^{1}$',r'$10^{2}$'],fontsize=fs)
plt.ylabel(r'Correlation ($\rho_{SF,S_{x}}$)',fontsize = fs)
plt.ylim(-1,1)
plt.yticks(fontsize=fs)
plt.xlabel(r'$k_{fusion} [s^{-1}]$',fontsize = fs)
plt.legend(fontsize=fs)
plt.savefig('Fig5_fus_corr.svg',dpi=400,bbox_inches='tight')
plt.clf()

prop = 0.8

min_ind = [np.argmin(nemor_mean[0][0:int(maxNind[0]*prop)]),np.argmin(nemor_mean[1][0:int(maxNind[1]*prop)]),np.argmin(nemor_mean[2][0:int(maxNind[2]*prop)]),np.argmin(nemor_mean[3][0:int(maxNind[3]*prop)]),np.argmin(nemor_mean[4][0:int(maxNind[4]*prop)]),np.argmin(nemor_mean[5][0:int(maxNind[5]*prop)])]

sfavg = [sf_mean[0][min_ind[0]],sf_mean[1][min_ind[1]],sf_mean[2][min_ind[2]],sf_mean[3][min_ind[3]],sf_mean[4][min_ind[4]],sf_mean[5][min_ind[5]]]
sfstd = [sf_std[0][min_ind[0]],sf_std[1][min_ind[1]],sf_std[2][min_ind[2]],sf_std[3][min_ind[3]],sf_std[4][min_ind[4]],sf_std[5][min_ind[5]]]

nemoravg = [nemor_mean[0][min_ind[0]],nemor_mean[1][min_ind[1]],nemor_mean[2][min_ind[2]],nemor_mean[3][min_ind[3]],nemor_mean[4][min_ind[4]],nemor_mean[5][min_ind[5]]]
nemorstd = [nemor_std[0][min_ind[0]],nemor_std[1][min_ind[1]],nemor_std[2][min_ind[2]],nemor_std[3][min_ind[3]],nemor_std[4][min_ind[4]],nemor_std[5][min_ind[5]]]

plt.bar(np.asarray(fusparambar[0:5]),np.flip(nemoravg[1:6]),yerr = np.flip(nemorstd[1:6]), capsize=8, color=colors_use)
plt.bar(5,nemoravg[0],yerr=nemorstd[0], capsize=8, color = 'white',edgecolor='black',hatch='*')
plt.xticks(fusparambar,[r'$10^{2}$',r'$10^{1}$',r'$10^{0}$',r'$10^{-1}$',r'$10^{-2}$','0'],fontsize=fs)
plt.ylabel(r'Minimum Nematic Order, $S_{x,min}$',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xlabel(r'$k_{fusion} [s^{-1}]$',fontsize = fs)
plt.savefig('Fig5_E.svg',dpi=400,bbox_inches='tight')
plt.clf()

plt.bar(np.asarray(fusparambar[0:5]),np.flip(sfavg[1:6]),yerr = np.flip(sfstd[1:6]), capsize=8, color=colors_use)
plt.bar(5,sfavg[0],yerr=sfstd[0], capsize=8, color = 'white',edgecolor='black',hatch='*')
plt.xticks(fusparambar,[r'$10^{2}$',r'$10^{1}$',r'$10^{0}$',r'$10^{-1}$',r'$10^{-2}$','0'],fontsize=fs)
plt.ylabel(r'Shape Factor @ $S_{x} = S_{x,min}$',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xlabel(r'$k_{fusion} [s^{-1}]$',fontsize = fs)
plt.savefig('Fig5_F.svg',dpi=400,bbox_inches='tight')
plt.clf()
