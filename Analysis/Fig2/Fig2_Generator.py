#Import relevant libraries
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import curve_fit
import os
import numba as nb
import matplotlib as mpl
import scipy
import matplotlib as mpl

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
kb_mito = 1E-21 #Mitochondrial bending modulus [N.m^{2}]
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


#Master function - Calculates absolute velocity as a function of time, relief time, and max indices
denparam = [.3,.6,.9] #x\phi_{max}
endcalc = 8000
avg_vel_mast = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Absolute velocity
avg_vel_mastx = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Speed along the long axis of the axon
avg_vel_mastr = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Radial speed component
reltime_mast = np.zeros((len(denparam),runnum)) #Relieve time array
maxvind = np.zeros(len(denparam)) #Max viable index - meant to constrain analyses to time of simulation when mito have exited
x = np.linspace(dt,endcalc*dt,len(avg_vel_mast[0,0,:])) #Time array
for i in range(len(denparam)): #Loop over densities
    #print(i)
    countvel0 = 0
    for m in range(0,runnum): #Loop over simulation runs
        #print(m)
        avg_vel_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr = np.zeros(int(endcalc/savefreq)-1)
        countrel = 0
        if mitopoly == 1:
            feed_dt = feed_dt0*polylen
        Nmito = int(denparam[i]*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction

        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,denparam[i],Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
        #print(dirparams)

        for l in range(savefreq,endcalc,savefreq): #Loop over time points
            #print(l)
            
            data1 = np.load('../../Trajectories/Fig2/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../Trajectories/Fig2/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            avg_vel_temp[int(l/savefreq - 1)],avg_vel_tempx[int(l/savefreq - 1)],avg_vel_tempr[int(l/savefreq - 1)] = calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt)
            if avg_vel_tempx[int(l/savefreq - 1)] == 0 and (maxvind[i] == 0 or int(l/savefreq - 1) < maxvind[i]) and (l/savefreq - 1) > 80:
                maxvind[i] = int(l/savefreq - 1)
            
            if (l/savefreq - 1) > 80 and avg_vel_tempx[int(l/savefreq - 1)] >= .475 and countrel == 0:
                reltime_mast[i][m] = int(l/savefreq - 1)*.05
                countrel = 1

        avg_vel_mast[i][m][:] = avg_vel_temp
        avg_vel_mastx[i][m][:] = avg_vel_tempx
        avg_vel_mastr[i][m][:] = avg_vel_tempr
        #print(avg_vel_temp)

#Compute statistics for velocity and relief time data
for i in range(0,len(maxvind)):
    if maxvind[i] == 0:
        maxvind[i] = int(endcalc/savefreq)
avg_vel_mast_mean = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanx = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevx = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanr = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevr = np.zeros((len(denparam),int(endcalc/savefreq)-1))
for j in range(0,len(denparam)):
    avg_vel_mast_mean[j,:] = np.mean(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_stdev[j,:] = np.std(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_meanx[j,:] = np.mean(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_stdevx[j,:] = np.std(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_meanr[j,:] = np.mean(avg_vel_mastr[j,:,:],axis=0)
    avg_vel_mast_stdevr[j,:] = np.std(avg_vel_mastr[j,:,:],axis=0)
reltime_avg = np.zeros(len(denparam))
reltime_std = np.zeros(len(denparam))
for i in range(0,len(denparam)):
    reltime_avg[i] = np.mean(reltime_mast[i][:])
    reltime_std[i] = np.std(reltime_mast[i][:])

print(np.min(avg_vel_mast_meanx[0][0:int(maxvind[0])]))
print(np.min(avg_vel_mast_meanx[1][0:int(maxvind[1])]))
print(np.min(avg_vel_mast_meanx[2][0:int(maxvind[2])]))
i1 = np.where(avg_vel_mast_meanx[0] == np.min(avg_vel_mast_meanx[0][0:int(maxvind[0])]))
i2 = np.where(avg_vel_mast_meanx[1] == np.min(avg_vel_mast_meanx[1][0:int(maxvind[1])]))
i3 = np.where(avg_vel_mast_meanx[2] == np.min(avg_vel_mast_meanx[2][0:int(maxvind[2])]))
print('i1: ',i1,'i2: ',i2,'i3: ',i3)

#Plot time courses of <|v_{x,mito}|>
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.figure(figsize=(8, 6))
fs = 20

for i in range(0,len(denparam)):
    plt.plot(x[0:int(maxvind[i])],avg_vel_mast_meanx[i][0:int(maxvind[i])],label = r'$%.1f\phi_{max}$'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind[i])],avg_vel_mast_meanx[i][0:int(maxvind[i])]-avg_vel_mast_stdevx[i][0:int(maxvind[i])],avg_vel_mast_meanx[i][0:int(maxvind[i])]+avg_vel_mast_stdevx[i][0:int(maxvind[i])],color=colors_use[i],alpha = 0.2)
    plt.vlines(x = reltime_avg[i],ymin=0,ymax=.475, color='black',linestyle = ':')
    if i == 2:
        plt.vlines(x = reltime_avg[i],ymin=0,ymax=.475, color='black',linestyle = ':',label=r'$\tau_{relieve}$')
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,1.2)
plt.xlim(0,25)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(loc='upper center',fontsize = fs)
plt.tight_layout()
plt.savefig('Fig2_a_x_new.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plot time courses of <|v_{mito}|>
'''
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.figure(figsize=(8, 6))
fs = 20
for i in range(0,len(denparam)):
    plt.plot(x[0:int(maxvind[i])],avg_vel_mast_mean[i][0:int(maxvind[i])],label = r'$%.1f\phi_{max}$'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind[i])],avg_vel_mast_mean[i][0:int(maxvind[i])]-avg_vel_mast_stdev[i][0:int(maxvind[i])],avg_vel_mast_mean[i][0:int(maxvind[i])]+avg_vel_mast_stdev[i][0:int(maxvind[i])],color=colors_use[i],alpha = 0.2)
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,25)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(loc='upper center',fontsize = fs)
plt.tight_layout()
plt.savefig('Fig2_a.svg',dpi=400,bbox_inches='tight')
plt.clf()
'''

reltime_avg_nophys = reltime_avg
reltime_std_nophys = reltime_std
'''
#Plot relief time of <|v_{x,mito}|>
plt.figure(figsize=(8, 6))
fs = 20
plt.bar(denparam,reltime_avg,yerr=reltime_std,width=0.2,capsize=5,color=colors_use)
plt.xlim(0,1.2)
plt.ylabel(r'$\tau_{relieve} [s]$',fontsize = fs)
plt.yticks(fontsize = fs)
plt.xlabel('Filling Fraction',fontsize = fs)
plt.xticks(denparam,[r'$0.3\phi_{max}$',r'$0.6\phi_{max}$',r'$0.9\phi_{max}$'],fontsize=fs)
plt.savefig('Fig2_b.svg',dpi = 400,bbox_inches='tight')
plt.clf()
'''

################################################################################## Physiological ###########################################################################################################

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
kb_mito = 1E-21 #Mitochondrial bending modulus [N.m^{2}]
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

@nb.jit()
def mag(a):
    mag = np.sqrt(np.dot(a,a))
    return mag

#Ensemble speed calculator
@nb.jit(parallel=True)
def calc_vel_a(mito_a_1,mito_a_2,dt):
    vel = np.zeros(len(mito_a_1))
    velx = np.zeros(len(mito_a_1))
    velr = np.zeros(len(mito_a_1))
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
    if len(mito_a_1) != 0:
        return .5*avg_vel/((len(mito_a_1))*savefreq*dt), .5*avg_velx/((len(mito_a_1))*savefreq*dt), .5*avg_velr/((len(mito_a_1))*savefreq*dt) #10 converts to micron/sec ; dividing by num mito makes it a particle avg
    else:
        return 0, 0, 0
        
@nb.jit(parallel=True)
def calc_vel_r(mito_r_1,mito_r_2,dt):
    vel = np.zeros(len(mito_r_1))
    velx = np.zeros(len(mito_r_1))
    velr = np.zeros(len(mito_r_1))
    avg_vel = 0
    avg_velx = 0
    avg_velr = 0
    
    #Retrograde population
    for k in range (0,len(mito_r_2)):
        for j in range(0,len(mito_r_1)):
            if mito_r_2[k][3] == mito_r_1[j][3] and mag(mito_r_2[k,0:3] - mito_r_1[j,0:3]) < 2.*R:
                avg_vel += mag(mito_r_2[k,0:3] - mito_r_1[j,0:3])
                avg_velx += abs(mito_r_2[k][0] - mito_r_1[j][0])
                avg_velr += np.sqrt((mito_r_2[k][1] - mito_r_1[j][1])**2.+(mito_r_2[k][2] - mito_r_1[j][2])**2.)
    if len(mito_r_1) != 0:
        return .5*avg_vel/((len(mito_r_1))*savefreq*dt), .5*avg_velx/((len(mito_r_1))*savefreq*dt), .5*avg_velr/((len(mito_r_1))*savefreq*dt) #10 converts to micron/sec ; dividing by num mito makes it a particle avg
    else:
        return 0, 0, 0


#Master function - Calculates absolute velocity as a function of time, relief time, and max indices
denparam = [.3,.6,.9] #x\phi_{max}
endcalc = 8000
avg_vel_mast_a = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Absolute velocity
avg_vel_mastx_a = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Speed along the long axis of the axon
avg_vel_mastr_a = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Radial speed component
avg_vel_mast_r = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Absolute velocity
avg_vel_mastx_r = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Speed along the long axis of the axon
avg_vel_mastr_r = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Radial speed component
reltime_mast = np.zeros((len(denparam),runnum)) #Relieve time array
maxvind = np.zeros(len(denparam)) #Max viable index - meant to constrain analyses to time of simulation when mito have exited
x = np.linspace(dt,endcalc*dt,len(avg_vel_mast_a[0,0,:])) #Time array
for i in range(len(denparam)): #Loop over densities
    print(i)
    countvel0 = 0
    for m in range(0,runnum): #Loop over simulation runs
        print(m)
        avg_vel_temp_a = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx_a = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr_a = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_temp_r = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx_r = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr_r = np.zeros(int(endcalc/savefreq)-1)
        countrel = 0
        if mitopoly == 1:
            feed_dt = feed_dt0*polylen
        Nmito = int(denparam[i]*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction

        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,denparam[i],Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
        #print(dirparams)

        for l in range(savefreq,endcalc,savefreq): #Loop over time points
            #print(l)
            
            #data1 = np.load('../../../Revision_Simulations/physiological/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            #data2 = np.load('../../../Revision_Simulations/physiological/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            data1 = np.load('../../Trajectories/Revision_Simulations/physiological/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../Trajectories/Revision_Simulations/physiological/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            avg_vel_temp_a[int(l/savefreq - 1)],avg_vel_tempx_a[int(l/savefreq - 1)],avg_vel_tempr_a[int(l/savefreq - 1)] = calc_vel_a(mito_a_1,mito_a_2,dt)
            avg_vel_temp_r[int(l/savefreq - 1)],avg_vel_tempx_r[int(l/savefreq - 1)],avg_vel_tempr_r[int(l/savefreq - 1)] = calc_vel_r(mito_r_1,mito_r_2,dt)
            if (avg_vel_tempx_a[int(l/savefreq - 1)] == 0 or avg_vel_tempx_r[int(l/savefreq - 1)] == 0) and (maxvind[i] == 0 or int(l/savefreq - 1) < maxvind[i]) and (l/savefreq - 1) > 80:
                maxvind[i] = int(l/savefreq - 1)
            
            if (l/savefreq - 1) > 80 and (avg_vel_tempx_r[int(l/savefreq - 1)] >= .475 or avg_vel_tempx_a[int(l/savefreq - 1)] >= .7125) and countrel == 0:
                reltime_mast[i][m] = int(l/savefreq - 1)*.05
                countrel = 1

        avg_vel_mast_a[i][m][:] = avg_vel_temp_a
        avg_vel_mastx_a[i][m][:] = avg_vel_tempx_a
        avg_vel_mastr_a[i][m][:] = avg_vel_tempr_a
        avg_vel_mast_r[i][m][:] = avg_vel_temp_r
        avg_vel_mastx_r[i][m][:] = avg_vel_tempx_r
        avg_vel_mastr_r[i][m][:] = avg_vel_tempr_r
        #print(avg_vel_temp)

#Compute statistics for velocity and relief time data
for i in range(0,len(maxvind)):
    if maxvind[i] == 0:
        maxvind[i] = int(endcalc/savefreq)
avg_vel_mast_mean_a = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev_a = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanx_a = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevx_a = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanr_a = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevr_a = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_mean_r = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev_r = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanx_r = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevx_r = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanr_r = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevr_r = np.zeros((len(denparam),int(endcalc/savefreq)-1))
for j in range(0,len(denparam)):
    avg_vel_mast_mean_a[j,:] = np.mean(avg_vel_mast_a[j,:,:],axis=0)
    avg_vel_mast_stdev_a[j,:] = np.std(avg_vel_mast_a[j,:,:],axis=0)
    avg_vel_mast_meanx_a[j,:] = np.mean(avg_vel_mastx_a[j,:,:],axis=0)
    avg_vel_mast_stdevx_a[j,:] = np.std(avg_vel_mastx_a[j,:,:],axis=0)
    avg_vel_mast_meanr_a[j,:] = np.mean(avg_vel_mastr_a[j,:,:],axis=0)
    avg_vel_mast_stdevr_a[j,:] = np.std(avg_vel_mastr_a[j,:,:],axis=0)
    avg_vel_mast_mean_r[j,:] = np.mean(avg_vel_mast_r[j,:,:],axis=0)
    avg_vel_mast_stdev_r[j,:] = np.std(avg_vel_mast_r[j,:,:],axis=0)
    avg_vel_mast_meanx_r[j,:] = np.mean(avg_vel_mastx_r[j,:,:],axis=0)
    avg_vel_mast_stdevx_r[j,:] = np.std(avg_vel_mastx_r[j,:,:],axis=0)
    avg_vel_mast_meanr_r[j,:] = np.mean(avg_vel_mastr_r[j,:,:],axis=0)
    avg_vel_mast_stdevr_r[j,:] = np.std(avg_vel_mastr_r[j,:,:],axis=0)
reltime_avg = np.zeros(len(denparam))
reltime_std = np.zeros(len(denparam))
for i in range(0,len(denparam)):
    reltime_avg[i] = np.mean(reltime_mast[i][:])
    reltime_std[i] = np.std(reltime_mast[i][:])

#Plot time courses of <|v_{x,mito}|>
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.figure(figsize=(8, 6))
fs = 20

for i in range(0,len(denparam)):
    plt.plot(x[0:int(maxvind[i])],avg_vel_mast_meanx_a[i][0:int(maxvind[i])],linestyle='--',label = r'$%.1f\phi_{max}$ - Anterograde'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind[i])],avg_vel_mast_meanx_a[i][0:int(maxvind[i])]-avg_vel_mast_stdevx_a[i][0:int(maxvind[i])],avg_vel_mast_meanx_a[i][0:int(maxvind[i])]+avg_vel_mast_stdevx_a[i][0:int(maxvind[i])],color=colors_use[i],alpha = 0.2)
    plt.plot(x[0:int(maxvind[i])],avg_vel_mast_meanx_r[i][0:int(maxvind[i])],label = r'$%.1f\phi_{max}$ - Retrograde'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind[i])],avg_vel_mast_meanx_r[i][0:int(maxvind[i])]-avg_vel_mast_stdevx_r[i][0:int(maxvind[i])],avg_vel_mast_meanx_r[i][0:int(maxvind[i])]+avg_vel_mast_stdevx_r[i][0:int(maxvind[i])],color=colors_use[i],alpha = 0.2)
    plt.vlines(x = reltime_avg[i],ymin=0,ymax=.475, color='black',linestyle = ':')
    if i == 2:
        plt.vlines(x = reltime_avg[i],ymin=0,ymax=1.2, color='black',linestyle = ':',label=r'$\tau_{relieve}$')
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,1.2)
plt.xlim(0,25)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(loc='upper center',fontsize = fs)
plt.tight_layout()
plt.savefig('Phys_Fig2_N5soft_x.svg',dpi=400,bbox_inches='tight')
plt.savefig('Phys_Fig2_N5soft_x.png',dpi=400,bbox_inches='tight')
plt.clf()

#Anterograde
for i in range(0,len(denparam)):
    plt.plot(x[0:int(maxvind[i])],avg_vel_mast_meanx_a[i][0:int(maxvind[i])],label = r'$%.1f\phi_{max}$ - Anterograde'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind[i])],avg_vel_mast_meanx_a[i][0:int(maxvind[i])]-avg_vel_mast_stdevx_a[i][0:int(maxvind[i])],avg_vel_mast_meanx_a[i][0:int(maxvind[i])]+avg_vel_mast_stdevx_a[i][0:int(maxvind[i])],color=colors_use[i],alpha = 0.2)
    plt.vlines(x = reltime_avg[i],ymin=0,ymax=.475, color='black',linestyle = ':')
    if i == 2:
        plt.vlines(x = reltime_avg[i],ymin=0,ymax=1.2, color='black',linestyle = ':',label=r'$\tau_{relieve}$')
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,1.2)
plt.xlim(0,11)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(loc='upper center',fontsize = fs)
plt.title(r'Anterograde',fontsize = fs)
plt.tight_layout()
plt.savefig('Phys_Fig2_N5soft_x_ant.svg',dpi=400,bbox_inches='tight')
plt.savefig('Phys_Fig2_N5soft_x_ant.png',dpi=400,bbox_inches='tight')
plt.clf()

#Retrograde
for i in range(0,len(denparam)):
    plt.plot(x[0:int(maxvind[i])],avg_vel_mast_meanx_r[i][0:int(maxvind[i])],label = r'$%.1f\phi_{max}$ - Retrograde'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind[i])],avg_vel_mast_meanx_r[i][0:int(maxvind[i])]-avg_vel_mast_stdevx_r[i][0:int(maxvind[i])],avg_vel_mast_meanx_r[i][0:int(maxvind[i])]+avg_vel_mast_stdevx_r[i][0:int(maxvind[i])],color=colors_use[i],alpha = 0.2)
    plt.vlines(x = reltime_avg[i],ymin=0,ymax=.475, color='black',linestyle = ':')
    if i == 2:
        plt.vlines(x = reltime_avg[i],ymin=0,ymax=1.2, color='black',linestyle = ':',label=r'$\tau_{relieve}$')
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,11)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(loc='upper center',fontsize = fs)
plt.title(r'Retrograde',fontsize = fs)
plt.tight_layout()
plt.savefig('Phys_Fig2_N5soft_x_ret.svg',dpi=400,bbox_inches='tight')
plt.savefig('Phys_Fig2_N5soft_x_ret.png',dpi=400,bbox_inches='tight')
plt.clf()

#Plot relief time of <|v_{x,mito}|>
plt.figure(figsize=(8, 6))
fs = 20
#plt.bar(np.asarray(denparam)-.05,reltime_avg,yerr=reltime_std,width=0.1,capsize=5,color=colors_use,hatch='//',label=r'Physiological ($\phi_{a} = 2\phi_{r}, v_{a} = 1.5v_{r}$)')
#plt.bar(np.asarray(denparam)+.05,reltime_avg_nophys,yerr=reltime_std_nophys,width=0.1,capsize=5,color=colors_use,label=r'Symmetric ($\phi_{a} = \phi_{r}, v_{a} = v_{r}$)')
plt.bar(np.asarray(denparam)-.05,reltime_avg,yerr=reltime_std,width=0.1,capsize=5,color=colors_use,hatch='//',label=r'Asymmetric ($J_{a} = 2J_{r}, v_{a} = 1.5v_{r}$)')
plt.bar(np.asarray(denparam)+.05,reltime_avg_nophys,yerr=reltime_std_nophys,width=0.1,capsize=5,color=colors_use,label=r'Symmetric ($J_{a} = J_{r}, v_{a} = v_{r}$)')
plt.xlim(0,1.2)
plt.ylabel(r'$\tau_{relieve} [s]$',fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(loc='upper center',fontsize = fs)
plt.xlabel('Filling Fraction',fontsize = fs)
plt.xticks(denparam,[r'$0.3\phi_{max}$',r'$0.6\phi_{max}$',r'$0.9\phi_{max}$'],fontsize=fs)
plt.savefig('Fig2_b_new.svg',dpi = 400,bbox_inches='tight')
plt.clf()