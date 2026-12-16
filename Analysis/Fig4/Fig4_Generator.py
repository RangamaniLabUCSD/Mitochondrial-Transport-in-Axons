#Import relevant libraries
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import curve_fit
import os
import numba as nb
import matplotlib as mpl
import scipy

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

polyparam = [1,2,3,4,5]
endcalc = 8000
nemorp3 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Nematic Order for lowest density
nemorp6 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Nematic Order for middle density
nemorp9 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Nematic Order for highest density
sf_mastp3 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Shape Factor for lowest density
sf_mastp6 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Shape Factor for middle density
sf_mastp9 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Shape Factor for highest density
corrp3 = np.zeros((len(polyparam),runnum)) #SF/NO correlation for lowest density
corrp6 = np.zeros((len(polyparam),runnum)) #SF/NO correlation for middle density
corrp9 = np.zeros((len(polyparam),runnum)) #SF/NO correlation for highest density
avg_vel_mastp3 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Absolute velocity for lowest density
avg_vel_mastp6 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Absolute velocity for middle density
avg_vel_mastp9 = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Absolute velocity for highest density
avg_vel_mastp3x = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Speed along the long axis of the axon for lowest density
avg_vel_mastp6x = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Speed along the long axis of the axon for middle density
avg_vel_mastp9x = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Speed along the long axis of the axon for highest density
avg_vel_mastp3r = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Radial speed for lowest density
avg_vel_mastp6r = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Radial speed for middle density
avg_vel_mastp9r = np.zeros((len(polyparam),runnum,int(endcalc/savefreq)-1)) #Radial speed for highest density
maxvindp3 = np.zeros(len(polyparam)) #Max viable index for lowest density - meant to constrain analyses to time of simulation when mito have exited
maxNindp3 = np.zeros(len(polyparam)) #Max index for lowest density for which nematic order can be calculated
reltime_mastp3 = np.zeros((len(polyparam),runnum)) #Relieve time array for lowest density
maxvindp6 = np.zeros(len(polyparam)) #Max viable index for middle density - meant to constrain analyses to time of simulation when mito have exited
maxNindp6 = np.zeros(len(polyparam)) #Max index for middle density for which nematic order can be calculated
reltime_mastp6 = np.zeros((len(polyparam),runnum)) #Relieve time array for middle density
maxvindp9 = np.zeros(len(polyparam)) #Max viable index for highest density - meant to constrain analyses to time of simulation when mito have exited
maxNindp9 = np.zeros(len(polyparam)) #Max index for highest density for which nematic order can be calculated
reltime_mastp9 = np.zeros((len(polyparam),runnum)) #Relieve time array for highest density
x = np.linspace(dt,endcalc*dt,len(avg_vel_mastp3[0,0,:])) #Time array
den = .3
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction

#Master function - Calculates absolute velocity, shape factor, and nematic order as functions of time, relief time, and max indices
for i in range(len(polyparam)): #Loop over mitochondrial lengths
    #print(i)
    if i == 0:
        mitopoly = 0
    else:
        mitopoly = 1
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        countrel = 0
        nemor_temp = np.zeros(int(endcalc/savefreq)-1)
        sf_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr = np.zeros(int(endcalc/savefreq)-1)
        feed_dt = feed_dt0*polyparam[i]
        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polyparam[i],fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq): #For calculating relative velocities
            #print(l)
            
            data1 = np.load('../../Trajectories/Fig4/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../Trajectories/Fig4/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            if polyparam[i] != 1:
                nemor_temp[int(l/savefreq - 1)] = calc_NematicOrder(mito_a_1,mito_r_1,mito_size,mito_size/10)
                sf_temp[int(l/savefreq - 1)] = Shape_Factor(mito_a_1,mito_r_1)
                if nemor_temp[int(l/savefreq - 1)] == 0 and (maxNindp3[i] == 0 or int(l/savefreq - 1) < maxNindp3[i]) and (l/savefreq - 1) > 80:
                    maxNindp3[i] = int(l/savefreq - 1)
            
            avg_vel_temp[int(l/savefreq - 1)],avg_vel_tempx[int(l/savefreq - 1)],avg_vel_tempr[int(l/savefreq - 1)] = calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt)
            if avg_vel_tempx[int(l/savefreq - 1)] == 0 and (maxvindp3[i] == 0 or int(l/savefreq - 1) < maxvindp3[i]) and (l/savefreq - 1) > 80:
                maxvindp3[i] = int(l/savefreq - 1)
                
            if (l/savefreq - 1) > 80 and avg_vel_tempx[int(l/savefreq - 1)] >= .475 and countrel == 0:
                reltime_mastp3[i][m] = int(l/savefreq - 1)*.05
                countrel = 1
        
        if polyparam[i] != 1:
            print(reltime_mastp3[i][m])
            print('sftemp: ',sf_temp[0:int(reltime_mastp3[i][m])])
            print('nemortemp: ',nemor_temp[0:int(reltime_mastp3[i][m])])
            #corrp3[i][m] = np.corrcoef(sf_temp[0:int(maxNindp3[i])],nemor_temp[0:int(maxNindp3[i])])[0,1]
            corrp3[i][m] = np.corrcoef(sf_temp[0:int(reltime_mastp3[i][m]/.05)],nemor_temp[0:int(reltime_mastp3[i][m]/.05)])[0,1]
            print(corrp3[i])
        sf_mastp3[i][m][:] = sf_temp
        nemorp3[i][m][:] = nemor_temp
        avg_vel_mastp3[i][m][:] = avg_vel_temp
        avg_vel_mastp3x[i][m][:] = avg_vel_tempx
        avg_vel_mastp3r[i][m][:] = avg_vel_tempr
 
#Repeat above for the remaining densities 
den = .6
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.))
for i in range(len(polyparam)): #Loop over mitochondrial lengths
    #print(i)
    if i == 0:
        mitopoly = 0
    else:
        mitopoly = 1
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        countrel = 0
        nemor_temp = np.zeros(int(endcalc/savefreq)-1)
        sf_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr = np.zeros(int(endcalc/savefreq)-1)
        feed_dt = feed_dt0*polyparam[i]
        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polyparam[i],fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq): #For calculating relative velocities
            #print(l)
            
            data1 = np.load('../../Trajectories/Fig4/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../Trajectories/Fig4/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            if polyparam[i] != 1:
                nemor_temp[int(l/savefreq - 1)] = calc_NematicOrder(mito_a_1,mito_r_1,mito_size,mito_size/10)
                sf_temp[int(l/savefreq - 1)] = Shape_Factor(mito_a_1,mito_r_1)
                if nemor_temp[int(l/savefreq - 1)] == 0 and (maxNindp6[i] == 0 or int(l/savefreq - 1) < maxNindp6[i]) and (l/savefreq - 1) > 80:
                    maxNindp6[i] = int(l/savefreq - 1)
            
            avg_vel_temp[int(l/savefreq - 1)],avg_vel_tempx[int(l/savefreq - 1)],avg_vel_tempr[int(l/savefreq - 1)] = calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt)
            if avg_vel_tempx[int(l/savefreq - 1)] == 0 and (maxvindp6[i] == 0 or int(l/savefreq - 1) < maxvindp6[i]) and (l/savefreq - 1) > 80:
                maxvindp6[i] = int(l/savefreq - 1)
                
            if (l/savefreq - 1) > 80 and avg_vel_tempx[int(l/savefreq - 1)] >= .475 and countrel == 0:
                reltime_mastp6[i][m] = int(l/savefreq - 1)*.05
                countrel = 1
        
        if polyparam[i] != 1:
            corrp6[i][m] = np.corrcoef(sf_temp[0:int(reltime_mastp6[i][m]/.05)],nemor_temp[0:int(reltime_mastp6[i][m]/.05)])[0,1]
        sf_mastp6[i][m][:] = sf_temp
        nemorp6[i][m][:] = nemor_temp
        avg_vel_mastp6[i][m][:] = avg_vel_temp
        avg_vel_mastp6x[i][m][:] = avg_vel_tempx
        avg_vel_mastp6r[i][m][:] = avg_vel_tempr
        
den = .9
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.))
for i in range(len(polyparam)): #Loop over mitochondrial lengths
    #print(i)
    if i == 0:
        mitopoly = 0
    else:
        mitopoly = 1
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        countrel = 0
        nemor_temp = np.zeros(int(endcalc/savefreq)-1)
        sf_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr = np.zeros(int(endcalc/savefreq)-1)
        feed_dt = feed_dt0*polyparam[i]
        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polyparam[i],fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq): #For calculating relative velocities
            #print(l)
            
            data1 = np.load('../../Trajectories/Fig4/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../Trajectories/Fig4/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            if polyparam[i] != 1:
                nemor_temp[int(l/savefreq - 1)] = calc_NematicOrder(mito_a_1,mito_r_1,mito_size,mito_size/10)
                sf_temp[int(l/savefreq - 1)] = Shape_Factor(mito_a_1,mito_r_1)
                if nemor_temp[int(l/savefreq - 1)] == 0 and (maxNindp9[i] == 0 or int(l/savefreq - 1) < maxNindp9[i]) and (l/savefreq - 1) > 80:
                    maxNindp9[i] = int(l/savefreq - 1)
            
            avg_vel_temp[int(l/savefreq - 1)],avg_vel_tempx[int(l/savefreq - 1)],avg_vel_tempr[int(l/savefreq - 1)] = calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt)
            if avg_vel_tempx[int(l/savefreq - 1)] == 0 and (maxvindp9[i] == 0 or int(l/savefreq - 1) < maxvindp9[i]) and (l/savefreq - 1) > 80:
                maxvindp9[i] = int(l/savefreq - 1)
                
            if (l/savefreq - 1) > 80 and avg_vel_tempx[int(l/savefreq - 1)] >= .475 and countrel == 0:
                reltime_mastp9[i][m] = int(l/savefreq - 1)*.05
                countrel = 1
        
        if polyparam[i] != 1:
            corrp9[i][m] = np.corrcoef(sf_temp[0:int(reltime_mastp9[i][m]/.05)],nemor_temp[0:int(reltime_mastp9[i][m]/.05)])[0,1]
        sf_mastp9[i][m][:] = sf_temp
        nemorp9[i][m][:] = nemor_temp
        avg_vel_mastp9[i][m][:] = avg_vel_temp
        avg_vel_mastp9x[i][m][:] = avg_vel_tempx
        avg_vel_mastp9r[i][m][:] = avg_vel_tempr

#Compute statistics for velocity, nematic order, shape factor, correlation, and relief time data
for i in range(0,len(maxvindp3)):
    if maxvindp3[i] == 0:
        maxvindp3[i] = int(endcalc/savefreq) 
for i in range(0,len(maxvindp6)):
    if maxvindp6[i] == 0:
        maxvindp6[i] = int(endcalc/savefreq)
for i in range(0,len(maxvindp9)):
    if maxvindp9[i] == 0:
        maxvindp9[i] = int(endcalc/savefreq)   

for i in range(0,len(polyparam)):
    for m in range(0,runnum):
        if reltime_mastp3[i][m] == 0:
            reltime_mastp3[i][m] = int(endcalc/savefreq)*.05
        if reltime_mastp6[i][m] == 0:
            reltime_mastp6[i][m] = int(endcalc/savefreq)*.05
        if reltime_mastp9[i][m] == 0:
            reltime_mastp9[i][m] = int(endcalc/savefreq)*.05

reltime_avgp3 = np.zeros(len(polyparam))
reltime_stdp3 = np.zeros(len(polyparam))
for i in range(0,len(polyparam)):
    reltime_avgp3[i] = np.mean(reltime_mastp3[i][:])
    reltime_stdp3[i] = np.std(reltime_mastp3[i][:])
    
reltime_avgp6 = np.zeros(len(polyparam))
reltime_stdp6 = np.zeros(len(polyparam))
for i in range(0,len(polyparam)):
    reltime_avgp6[i] = np.mean(reltime_mastp6[i][:])
    reltime_stdp6[i] = np.std(reltime_mastp6[i][:])
    
reltime_avgp9 = np.zeros(len(polyparam))
reltime_stdp9 = np.zeros(len(polyparam))
for i in range(0,len(polyparam)):
    reltime_avgp9[i] = np.mean(reltime_mastp9[i][:])
    reltime_stdp9[i] = np.std(reltime_mastp9[i][:])
        
avg_vel_mast_meanp3 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevp3 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanp6 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevp6 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanp9 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevp9 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanp3x = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevp3x = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanp6x = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevp6x = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanp9x = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevp9x = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
nemor_meanp3 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
nemor_stdevp3 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
nemor_meanp6 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
nemor_stdevp6 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
nemor_meanp9 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
nemor_stdevp9 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
sf_meanp3 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
sf_stdevp3 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
sf_meanp6 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
sf_stdevp6 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
sf_meanp9 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
sf_stdevp9 = np.zeros((len(polyparam),int(endcalc/savefreq)-1))
corr_meanp3 = np.zeros(len(polyparam))
corr_stdevp3 = np.zeros(len(polyparam))
corr_meanp6 = np.zeros(len(polyparam))
corr_stdevp6 = np.zeros(len(polyparam))
corr_meanp9 = np.zeros(len(polyparam))
corr_stdevp9 = np.zeros(len(polyparam))
for j in range(0,len(polyparam)):
    avg_vel_mast_meanp3[j,:] = np.mean(avg_vel_mastp3[j,:,:],axis=0)
    avg_vel_mast_stdevp3[j,:] = np.std(avg_vel_mastp3[j,:,:],axis=0)
    avg_vel_mast_meanp6[j,:] = np.mean(avg_vel_mastp6[j,:,:],axis=0)
    avg_vel_mast_stdevp6[j,:] = np.std(avg_vel_mastp6[j,:,:],axis=0)
    avg_vel_mast_meanp9[j,:] = np.mean(avg_vel_mastp9[j,:,:],axis=0)
    avg_vel_mast_stdevp9[j,:] = np.std(avg_vel_mastp9[j,:,:],axis=0)
    avg_vel_mast_meanp3x[j,:] = np.mean(avg_vel_mastp3x[j,:,:],axis=0)
    avg_vel_mast_stdevp3x[j,:] = np.std(avg_vel_mastp3x[j,:,:],axis=0)
    avg_vel_mast_meanp6x[j,:] = np.mean(avg_vel_mastp6x[j,:,:],axis=0)
    avg_vel_mast_stdevp6x[j,:] = np.std(avg_vel_mastp6x[j,:,:],axis=0)
    avg_vel_mast_meanp9x[j,:] = np.mean(avg_vel_mastp9x[j,:,:],axis=0)
    avg_vel_mast_stdevp9x[j,:] = np.std(avg_vel_mastp9x[j,:,:],axis=0)
    nemor_meanp3[j,:] = np.mean(nemorp3[j,:,:],axis=0)
    nemor_stdevp3[j,:] = np.std(nemorp3[j,:,:],axis=0)
    nemor_meanp6[j,:] = np.mean(nemorp6[j,:,:],axis=0)
    nemor_stdevp6[j,:] = np.std(nemorp6[j,:,:],axis=0)
    nemor_meanp9[j,:] = np.mean(nemorp9[j,:,:],axis=0)
    nemor_stdevp9[j,:] = np.std(nemorp9[j,:,:],axis=0)
    sf_meanp3[j,:] = np.mean(sf_mastp3[j,:,:],axis=0)
    sf_stdevp3[j,:] = np.std(sf_mastp3[j,:,:],axis=0)
    sf_meanp6[j,:] = np.mean(sf_mastp6[j,:,:],axis=0)
    sf_stdevp6[j,:] = np.std(sf_mastp6[j,:,:],axis=0)
    sf_meanp9[j,:] = np.mean(sf_mastp9[j,:,:],axis=0)
    sf_stdevp9[j,:] = np.std(sf_mastp9[j,:,:],axis=0)
    corr_meanp3[j] = np.mean(corrp3[j,:],axis = 0)
    corr_stdevp3[j] = np.std(corrp3[j,:],axis = 0)
    corr_meanp6[j] = np.mean(corrp6[j,:],axis = 0)
    corr_stdevp6[j] = np.std(corrp6[j,:],axis = 0)
    corr_meanp9[j] = np.mean(corrp9[j,:],axis = 0)
    corr_stdevp9[j] = np.std(corrp9[j,:],axis = 0)

#Plots the mean speed of the lowest density for all N_{chain}
plt.figure(figsize=(8, 6))
fs = 20
cmap = mpl.colormaps['Purples']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]     
den = .3
for i in range(0,len(polyparam)):
    plt.plot(x[0:int(maxvindp3[i])],avg_vel_mast_meanp3[i][0:int(maxvindp3[i])],label = '$N_{chain} = %d$'%polyparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvindp3[i])],avg_vel_mast_meanp3[i][0:int(maxvindp3[i])]-avg_vel_mast_stdevp3[i][0:int(maxvindp3[i])],avg_vel_mast_meanp3[i][0:int(maxvindp3[i])]+avg_vel_mast_stdevp3[i][0:int(maxvindp3[i])],color=colors_use[i],alpha = 0.2)        
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,16)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(fontsize = fs)
plt.title(r'$0.3 \phi_{max}$',fontsize = fs)
plt.savefig('MeanSpeed_den%.2f.svg'%den,dpi=400,bbox_inches='tight')
plt.clf()

#Plots the x component of speed of the lowest density for all N_{chain}
plt.figure(figsize=(8, 6))
fs = 20
cmap = mpl.colormaps['Purples']
disc = 100
colors = cmap(np.linspace(0, 1, disc)) 
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]
den = .3
for i in range(0,len(polyparam)):
    plt.plot(x[0:int(maxvindp3[i])],avg_vel_mast_meanp3x[i][0:int(maxvindp3[i])],label = '$N_{chain} = %d$'%polyparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvindp3[i])],avg_vel_mast_meanp3x[i][0:int(maxvindp3[i])]-avg_vel_mast_stdevp3x[i][0:int(maxvindp3[i])],avg_vel_mast_meanp3x[i][0:int(maxvindp3[i])]+avg_vel_mast_stdevp3x[i][0:int(maxvindp3[i])],color=colors_use[i],alpha = 0.2)        
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,16)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(fontsize = fs)
plt.title(r'$0.3 \phi_{max}$',fontsize = fs)
plt.savefig('MeanSpeed_x_den%.2f.svg'%den,dpi=400,bbox_inches='tight')
plt.clf()

#Plots the mean speed of the middle density for all N_{chain}
plt.figure(figsize=(8, 6))
fs = 20
cmap = mpl.colormaps['Blues']
disc = 100
colors = cmap(np.linspace(0, 1, disc)) 
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]] 
den = .6
for i in range(0,len(polyparam)):
    plt.plot(x[0:int(maxvindp6[i])],avg_vel_mast_meanp6[i][0:int(maxvindp6[i])],label = 'N_chain = %d'%polyparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvindp6[i])],avg_vel_mast_meanp6[i][0:int(maxvindp6[i])]-avg_vel_mast_stdevp6[i][0:int(maxvindp6[i])],avg_vel_mast_meanp6[i][0:int(maxvindp6[i])]+avg_vel_mast_stdevp6[i][0:int(maxvindp6[i])],color=colors_use[i],alpha = 0.2)        
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,26)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(fontsize = fs)
plt.title(r'$0.6 \phi_{max}$',fontsize = fs)
plt.savefig('MeanSpeed_den%.2f.svg'%den,dpi=400,bbox_inches='tight')
plt.clf()

#Plots the x component of speed of the middle density for all N_{chain}
plt.figure(figsize=(8, 6))
fs = 20
cmap = mpl.colormaps['Blues']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]] 
den = .6
for i in range(0,len(polyparam)):
    plt.plot(x[0:int(maxvindp6[i])],avg_vel_mast_meanp6x[i][0:int(maxvindp6[i])],label = 'N_chain = %d'%polyparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvindp6[i])],avg_vel_mast_meanp6x[i][0:int(maxvindp6[i])]-avg_vel_mast_stdevp6x[i][0:int(maxvindp6[i])],avg_vel_mast_meanp6x[i][0:int(maxvindp6[i])]+avg_vel_mast_stdevp6x[i][0:int(maxvindp6[i])],color=colors_use[i],alpha = 0.2)        
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,26)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.legend(fontsize = fs)
plt.title(r'$0.6 \phi_{max}$',fontsize = fs)
plt.savefig('MeanSpeed_x_den%.2f.svg'%den,dpi=400,bbox_inches='tight')
plt.clf()

#Plots the mean speed of the highest density for all N_{chain}
plt.figure(figsize=(8, 6))
fs = 20
cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]] 
den = .9
for i in range(0,len(polyparam)):
    plt.plot(x[0:int(maxvindp9[i])],avg_vel_mast_meanp9[i][0:int(maxvindp9[i])],label = 'N_chain = %d'%polyparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvindp9[i])],avg_vel_mast_meanp9[i][0:int(maxvindp9[i])]-avg_vel_mast_stdevp9[i][0:int(maxvindp9[i])],avg_vel_mast_meanp9[i][0:int(maxvindp9[i])]+avg_vel_mast_stdevp9[i][0:int(maxvindp9[i])],color=colors_use[i],alpha = 0.2)        
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,34)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.title(r'$0.9 \phi_{max}$',fontsize = fs)
plt.legend(fontsize = fs)
plt.savefig('MeanSpeed_den%.2f.svg'%den,dpi=400,bbox_inches='tight')
plt.clf()

#Plots the x component of speed of the highest density for all N_{chain}
plt.figure(figsize=(8, 6))
fs = 20
cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]] 
den = .9
for i in range(0,len(polyparam)):
    plt.plot(x[0:int(maxvindp9[i])],avg_vel_mast_meanp9x[i][0:int(maxvindp9[i])],label = 'N_chain = %d'%polyparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvindp9[i])],avg_vel_mast_meanp9x[i][0:int(maxvindp9[i])]-avg_vel_mast_stdevp9x[i][0:int(maxvindp9[i])],avg_vel_mast_meanp9x[i][0:int(maxvindp9[i])]+avg_vel_mast_stdevp9x[i][0:int(maxvindp9[i])],color=colors_use[i],alpha = 0.2)        
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,34)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{x,mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'Time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.title(r'$0.9 \phi_{max}$',fontsize = fs)
plt.legend(fontsize = fs)
plt.savefig('MeanSpeed_x_den%.2f.svg'%den,dpi=400,bbox_inches='tight')
plt.clf()

#Plots relief time of all data
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
fs = 20
plt.bar(np.asarray(polyparam) - .25, [reltime_avgp3[4],reltime_avgp3[3],reltime_avgp3[2],reltime_avgp3[1],reltime_avgp3[0]], yerr=[reltime_stdp3[4],reltime_stdp3[3],reltime_stdp3[2],reltime_stdp3[1],reltime_stdp3[0]], width=0.25, capsize=8,color=colors_use[0],label=r'$%.1f\phi_{max}$'%0.3)
plt.bar(np.asarray(polyparam), [reltime_avgp6[4],reltime_avgp6[3],reltime_avgp6[2],reltime_avgp6[1],reltime_avgp6[0]], yerr=[reltime_stdp6[4],reltime_stdp6[3],reltime_stdp6[2],reltime_stdp6[1],reltime_stdp6[0]], width=0.25, capsize=8,color=colors_use[1],label=r'$%.1f\phi_{max}$'%0.6)
plt.bar(np.asarray(polyparam) + .25, [reltime_avgp9[4],reltime_avgp9[3],reltime_avgp9[2],reltime_avgp9[1],reltime_avgp9[0]], yerr=[reltime_stdp9[4],reltime_stdp9[3],reltime_stdp9[2],reltime_stdp9[1],reltime_stdp9[0]], width=0.25, capsize=8,color=colors_use[2],label=r'$%.1f\phi_{max}$'%0.9)
plt.xlim(0,6)
plt.ylim(0,40)
plt.ylabel(r'$\tau_{relieve} [s]$',fontsize = fs)
plt.yticks(fontsize = fs)
plt.xlabel(r'$N_{chain}$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks(polyparam,['5','4','3','2','1'],fontsize=fs)
plt.savefig('Relief_times_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots the shape factor/nematic order correlation
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
fs = 20
plt.bar(np.asarray(polyparam) - .25, [corr_meanp3[4],corr_meanp3[3],corr_meanp3[2],corr_meanp3[1],corr_meanp3[0]], yerr=[corr_stdevp3[4],corr_stdevp3[3],corr_stdevp3[2],corr_stdevp3[1],corr_stdevp3[0]], width=0.25, capsize=8,color=colors_use[0],label=r'$%.1f\phi_{max}$'%0.3)
plt.bar(np.asarray(polyparam), [corr_meanp6[4],corr_meanp6[3],corr_meanp6[2],corr_meanp6[1],corr_meanp6[0]], yerr=[corr_stdevp6[4],corr_stdevp6[3],corr_stdevp6[2],corr_stdevp6[1],corr_stdevp6[0]], width=0.25, capsize=8,color=colors_use[1],label=r'$%.1f\phi_{max}$'%0.6)
plt.bar(np.asarray(polyparam) + .25, [corr_meanp9[4],corr_meanp9[3],corr_meanp9[2],corr_meanp9[1],corr_meanp9[0]], yerr=[corr_stdevp9[4],corr_stdevp9[3],corr_stdevp9[2],corr_stdevp9[1],corr_stdevp9[0]], width=0.25, capsize=8,color=colors_use[2],label=r'$%.1f\phi_{max}$'%0.9)
plt.xlim(0,6)
plt.ylim(0,1)
plt.ylabel(r'Correlation ($\rho_{SF,S_{x}}$)',fontsize = fs)
plt.yticks(fontsize = fs)
plt.xlabel(r'$N_{chain}$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks(polyparam,['5','4','3','2','1'],fontsize=fs)
plt.savefig('SFSX_Correlation_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Calculates time of minimum nematic order. We only consider the first eighty percent of the trajectory to minimize the effect of mitochondria leaving the axon
prop = .8
min_ind = [np.argmin(nemor_meanp3[0][0]),np.argmin(nemor_meanp3[1][0:int(maxNindp3[1]*prop)]),np.argmin(nemor_meanp3[2][0:int(maxNindp3[2]*prop)]),np.argmin(nemor_meanp3[3][0:int(maxNindp3[3]*prop)]),np.argmin(nemor_meanp3[4][0:int(maxNindp3[4]*prop)]),np.argmin(nemor_meanp6[0][0]),np.argmin(nemor_meanp6[1][0:int(maxNindp6[1]*prop)]),np.argmin(nemor_meanp6[2][0:int(maxNindp6[2]*prop)]),np.argmin(nemor_meanp6[3][0:int(maxNindp6[3]*prop)]),np.argmin(nemor_meanp6[4][0:int(maxNindp6[4]*prop)]),np.argmin(nemor_meanp9[0][0]),np.argmin(nemor_meanp9[1][0:int(maxNindp9[1]*prop)]),np.argmin(nemor_meanp9[2][0:int(maxNindp9[2]*prop)]),np.argmin(nemor_meanp9[3][0:int(maxNindp9[3]*prop)]),np.argmin(nemor_meanp9[4][0:int(maxNindp9[4]*prop)])]

#Plots the shape factor at the time of minimum nematic order
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
fs = 20
sfavg = [sf_meanp3[0][min_ind[0]],sf_meanp3[1][min_ind[1]],sf_meanp3[2][min_ind[2]],sf_meanp3[3][min_ind[3]],sf_meanp3[4][min_ind[4]],sf_meanp6[0][min_ind[0]],sf_meanp6[1][min_ind[1]],sf_meanp6[2][min_ind[2]],sf_meanp6[3][min_ind[3]],sf_meanp6[4][min_ind[4]],sf_meanp9[0][min_ind[0]],sf_meanp9[1][min_ind[1]],sf_meanp9[2][min_ind[2]],sf_meanp9[3][min_ind[3]],sf_meanp9[4][min_ind[4]]]
sfdev = [sf_stdevp3[0][min_ind[0]],sf_stdevp3[1][min_ind[1]],sf_stdevp3[2][min_ind[2]],sf_stdevp3[3][min_ind[3]],sf_stdevp3[4][min_ind[4]],sf_stdevp6[0][min_ind[0]],sf_stdevp6[1][min_ind[1]],sf_stdevp6[2][min_ind[2]],sf_stdevp6[3][min_ind[3]],sf_stdevp6[4][min_ind[4]],sf_stdevp9[0][min_ind[0]],sf_stdevp9[1][min_ind[1]],sf_stdevp9[2][min_ind[2]],sf_stdevp9[3][min_ind[3]],sf_stdevp9[4][min_ind[4]]]
plt.bar(np.asarray(polyparam) - .25, np.flip(sfavg[0:5]),yerr = np.flip(sfdev[0:5]),width=0.25, capsize=8,color=colors_use[0],label=r'$%.1f\phi_{max}$'%0.3)
plt.bar(np.asarray(polyparam), np.flip(sfavg[5:10]),yerr = np.flip(sfdev[5:10]),width=0.25, capsize=8,color=colors_use[1],label=r'$%.1f\phi_{max}$'%0.6)
plt.bar(np.asarray(polyparam) + .25, np.flip(sfavg[10:15]),yerr = np.flip(sfdev[10:15]),width=0.25, capsize=8,color=colors_use[2],label=r'$%.1f\phi_{max}$'%0.9)
plt.ylabel(r'Shape Factor @ $S_{x} = S_{x,min}$',fontsize = fs)
plt.yticks(fontsize = fs)
plt.xlabel(r'$N_{chain}$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks(polyparam,['5','4','3','2','1'],fontsize=fs)
plt.savefig('ShapeFactor_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots the minimum nematic order
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
fs = 20
nemoravg = [nemor_meanp3[0][min_ind[0]],nemor_meanp3[1][min_ind[1]],nemor_meanp3[2][min_ind[2]],nemor_meanp3[3][min_ind[3]],nemor_meanp3[4][min_ind[4]],nemor_meanp6[0][min_ind[0]],nemor_meanp6[1][min_ind[1]],nemor_meanp6[2][min_ind[2]],nemor_meanp6[3][min_ind[3]],nemor_meanp6[4][min_ind[4]],nemor_meanp9[0][min_ind[0]],nemor_meanp9[1][min_ind[1]],nemor_meanp9[2][min_ind[2]],nemor_meanp9[3][min_ind[3]],nemor_meanp9[4][min_ind[4]]]
nemordev = [nemor_stdevp3[0][min_ind[0]],nemor_stdevp3[1][min_ind[1]],nemor_stdevp3[2][min_ind[2]],nemor_stdevp3[3][min_ind[3]],nemor_stdevp3[4][min_ind[4]],nemor_stdevp6[0][min_ind[0]],nemor_stdevp6[1][min_ind[1]],nemor_stdevp6[2][min_ind[2]],nemor_stdevp6[3][min_ind[3]],nemor_stdevp6[4][min_ind[4]],nemor_stdevp9[0][min_ind[0]],nemor_stdevp9[1][min_ind[1]],nemor_stdevp9[2][min_ind[2]],nemor_stdevp9[3][min_ind[3]],nemor_stdevp9[4][min_ind[4]]]
plt.bar(np.asarray(polyparam) - .25, np.flip(nemoravg[0:5]),yerr = np.flip(nemordev[0:5]),width=0.25, capsize=8,color=colors_use[0],label=r'$%.1f\phi_{max}$'%0.3)
plt.bar(np.asarray(polyparam), np.flip(nemoravg[5:10]),yerr = np.flip(nemordev[5:10]),width=0.25, capsize=8,color=colors_use[1],label=r'$%.1f\phi_{max}$'%0.6)
plt.bar(np.asarray(polyparam) + .25, np.flip(nemoravg[10:15]),yerr = np.flip(nemordev[10:15]),width=0.25, capsize=8,color=colors_use[2],label=r'$%.1f\phi_{max}$'%0.9)
plt.ylabel(r'Minimum Nematic Order, $S_{x,min}$',fontsize = fs)
plt.yticks(fontsize = fs)
plt.xlabel(r'$N_{chain}$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks(polyparam,['5','4','3','2','1'],fontsize=fs)
plt.savefig('NematicOrder_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Nematic order in time of highest density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]
plt.plot(x[0:int(maxNindp9[0])],nemor_meanp9[0][0:int(maxNindp9[0])],label = r'$N_{chain} = 1$',color=colors_use[0])
plt.fill_between(x[0:int(maxNindp9[0])],nemor_meanp9[0][0:int(maxNindp9[0])]-nemor_stdevp9[0][0:int(maxNindp9[0])],nemor_meanp9[0][0:int(maxNindp9[0])]+nemor_stdevp9[0][0:int(maxNindp9[0])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNindp9[1])],nemor_meanp9[1][0:int(maxNindp9[1])],label = r'$N_{chain} = 2$',color=colors_use[1])
plt.fill_between(x[0:int(maxNindp9[1])],nemor_meanp9[1][0:int(maxNindp9[1])]-nemor_stdevp9[1][0:int(maxNindp9[1])],nemor_meanp9[1][0:int(maxNindp9[1])]+nemor_stdevp9[1][0:int(maxNindp9[1])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNindp9[2])],nemor_meanp9[2][0:int(maxNindp9[2])],label = r'$N_{chain} = 3$',color=colors_use[2])
plt.fill_between(x[0:int(maxNindp9[2])],nemor_meanp9[2][0:int(maxNindp9[2])]-nemor_stdevp9[2][0:int(maxNindp9[2])],nemor_meanp9[2][0:int(maxNindp9[2])]+nemor_stdevp9[2][0:int(maxNindp9[2])],color=colors_use[2],alpha = 0.2)
plt.plot(x[0:int(maxNindp9[3])],nemor_meanp9[3][0:int(maxNindp9[3])],label = r'$N_{chain} = 4$',color=colors_use[3])
plt.fill_between(x[0:int(maxNindp9[3])],nemor_meanp9[3][0:int(maxNindp9[3])]-nemor_stdevp9[3][0:int(maxNindp9[3])],nemor_meanp9[3][0:int(maxNindp9[3])]+nemor_stdevp9[3][0:int(maxNindp9[3])],color=colors_use[3],alpha = 0.2)
plt.plot(x[0:int(maxNindp9[4])],nemor_meanp9[4][0:int(maxNindp9[4])],label = r'$N_{chain} = 5$',color=colors_use[4])
plt.fill_between(x[0:int(maxNindp9[4])],nemor_meanp9[4][0:int(maxNindp9[4])]-nemor_stdevp9[4][0:int(maxNindp9[4])],nemor_meanp9[4][0:int(maxNindp9[4])]+nemor_stdevp9[4][0:int(maxNindp9[4])],color=colors_use[4],alpha = 0.2)
plt.ylabel(r'Nematic Order, $S_{x}$',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.ylim(0,1)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.9\phi_{max}$',fontsize=fs)
plt.savefig('Nem_Order_.9_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Nematic order in time of middle density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Blues']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]
plt.plot(x[0:int(maxNindp6[0])],nemor_meanp6[0][0:int(maxNindp6[0])],label = r'$N_{chain} = 1$',color=colors_use[0])
plt.fill_between(x[0:int(maxNindp6[0])],nemor_meanp6[0][0:int(maxNindp6[0])]-nemor_stdevp6[0][0:int(maxNindp6[0])],nemor_meanp6[0][0:int(maxNindp6[0])]+nemor_stdevp6[0][0:int(maxNindp6[0])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNindp6[1])],nemor_meanp6[1][0:int(maxNindp6[1])],label = r'$N_{chain} = 2$',color=colors_use[1])
plt.fill_between(x[0:int(maxNindp6[1])],nemor_meanp6[1][0:int(maxNindp6[1])]-nemor_stdevp6[1][0:int(maxNindp6[1])],nemor_meanp6[1][0:int(maxNindp6[1])]+nemor_stdevp6[1][0:int(maxNindp6[1])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNindp6[2])],nemor_meanp6[2][0:int(maxNindp6[2])],label = r'$N_{chain} = 3$',color=colors_use[2])
plt.fill_between(x[0:int(maxNindp6[2])],nemor_meanp6[2][0:int(maxNindp6[2])]-nemor_stdevp6[2][0:int(maxNindp6[2])],nemor_meanp6[2][0:int(maxNindp6[2])]+nemor_stdevp6[2][0:int(maxNindp6[2])],color=colors_use[2],alpha = 0.2)
plt.plot(x[0:int(maxNindp6[3])],nemor_meanp6[3][0:int(maxNindp6[3])],label = r'$N_{chain} = 4$',color=colors_use[3])
plt.fill_between(x[0:int(maxNindp6[3])],nemor_meanp6[3][0:int(maxNindp6[3])]-nemor_stdevp6[3][0:int(maxNindp6[3])],nemor_meanp6[3][0:int(maxNindp6[3])]+nemor_stdevp6[3][0:int(maxNindp6[3])],color=colors_use[3],alpha = 0.2)
plt.plot(x[0:int(maxNindp6[4])],nemor_meanp6[4][0:int(maxNindp6[4])],label = r'$N_{chain} = 5$',color=colors_use[4])
plt.fill_between(x[0:int(maxNindp6[4])],nemor_meanp6[4][0:int(maxNindp6[4])]-nemor_stdevp6[4][0:int(maxNindp6[4])],nemor_meanp6[4][0:int(maxNindp6[4])]+nemor_stdevp6[4][0:int(maxNindp6[4])],color=colors_use[4],alpha = 0.2)
plt.ylabel(r'Nematic Order, $S_{x}$',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.ylim(0,1)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.6\phi_{max}$',fontsize=fs)
plt.savefig('Nem_Order_.6_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Nematic order in time of smallest density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Purples']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]
plt.plot(x[0:int(maxNindp3[0])],nemor_meanp3[0][0:int(maxNindp3[0])],label = r'$N_{chain} = 1$',color=colors_use[0])
plt.fill_between(x[0:int(maxNindp3[0])],nemor_meanp3[0][0:int(maxNindp3[0])]-nemor_stdevp3[0][0:int(maxNindp3[0])],nemor_meanp3[0][0:int(maxNindp3[0])]+nemor_stdevp3[0][0:int(maxNindp3[0])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNindp3[1])],nemor_meanp3[1][0:int(maxNindp3[1])],label = r'$N_{chain} = 2$',color=colors_use[1])
plt.fill_between(x[0:int(maxNindp3[1])],nemor_meanp3[1][0:int(maxNindp3[1])]-nemor_stdevp3[1][0:int(maxNindp3[1])],nemor_meanp3[1][0:int(maxNindp3[1])]+nemor_stdevp3[1][0:int(maxNindp3[1])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNindp3[2])],nemor_meanp3[2][0:int(maxNindp3[2])],label = r'$N_{chain} = 3$',color=colors_use[2])
plt.fill_between(x[0:int(maxNindp3[2])],nemor_meanp3[2][0:int(maxNindp3[2])]-nemor_stdevp3[2][0:int(maxNindp3[2])],nemor_meanp3[2][0:int(maxNindp3[2])]+nemor_stdevp3[2][0:int(maxNindp3[2])],color=colors_use[2],alpha = 0.2)
plt.plot(x[0:int(maxNindp3[3])],nemor_meanp3[3][0:int(maxNindp3[3])],label = r'$N_{chain} = 4$',color=colors_use[3])
plt.fill_between(x[0:int(maxNindp3[3])],nemor_meanp3[3][0:int(maxNindp3[3])]-nemor_stdevp3[3][0:int(maxNindp3[3])],nemor_meanp3[3][0:int(maxNindp3[3])]+nemor_stdevp3[3][0:int(maxNindp3[3])],color=colors_use[3],alpha = 0.2)
plt.plot(x[0:int(maxNindp3[4])],nemor_meanp3[4][0:int(maxNindp3[4])],label = r'$N_{chain} = 5$',color=colors_use[4])
plt.fill_between(x[0:int(maxNindp3[4])],nemor_meanp3[4][0:int(maxNindp3[4])]-nemor_stdevp3[4][0:int(maxNindp3[4])],nemor_meanp3[4][0:int(maxNindp3[4])]+nemor_stdevp3[4][0:int(maxNindp3[4])],color=colors_use[4],alpha = 0.2)
plt.ylabel(r'Nematic Order, $S_{x}$',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.ylim(0,1)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.3\phi_{max}$',fontsize=fs)
plt.savefig('Nem_Order_.3_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Shape factor in time of highest density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]
plt.plot(x[0:int(maxNindp9[0])],sf_meanp9[0][0:int(maxNindp9[0])],label = r'$N_{chain} = 1$',color=colors_use[0])
plt.fill_between(x[0:int(maxNindp9[0])],sf_meanp9[0][0:int(maxNindp9[0])]-sf_stdevp9[0][0:int(maxNindp9[0])],sf_meanp9[0][0:int(maxNindp9[0])]+sf_stdevp9[0][0:int(maxNindp9[0])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNindp9[1])],sf_meanp9[1][0:int(maxNindp9[1])],label = r'$N_{chain} = 2$',color=colors_use[1])
plt.fill_between(x[0:int(maxNindp9[1])],sf_meanp9[1][0:int(maxNindp9[1])]-sf_stdevp9[1][0:int(maxNindp9[1])],sf_meanp9[1][0:int(maxNindp9[1])]+sf_stdevp9[1][0:int(maxNindp9[1])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNindp9[2])],sf_meanp9[2][0:int(maxNindp9[2])],label = r'$N_{chain} = 3$',color=colors_use[2])
plt.fill_between(x[0:int(maxNindp9[2])],sf_meanp9[2][0:int(maxNindp9[2])]-sf_stdevp9[2][0:int(maxNindp9[2])],sf_meanp9[2][0:int(maxNindp9[2])]+sf_stdevp9[2][0:int(maxNindp9[2])],color=colors_use[2],alpha = 0.2)
plt.plot(x[0:int(maxNindp9[3])],sf_meanp9[3][0:int(maxNindp9[3])],label = r'$N_{chain} = 4$',color=colors_use[3])
plt.fill_between(x[0:int(maxNindp9[3])],sf_meanp9[3][0:int(maxNindp9[3])]-sf_stdevp9[3][0:int(maxNindp9[3])],sf_meanp9[3][0:int(maxNindp9[3])]+sf_stdevp9[3][0:int(maxNindp9[3])],color=colors_use[3],alpha = 0.2)
plt.plot(x[0:int(maxNindp9[4])],sf_meanp9[4][0:int(maxNindp9[4])],label = r'$N_{chain} = 5$',color=colors_use[4])
plt.fill_between(x[0:int(maxNindp9[4])],sf_meanp9[4][0:int(maxNindp9[4])]-sf_stdevp9[4][0:int(maxNindp9[4])],sf_meanp9[4][0:int(maxNindp9[4])]+sf_stdevp9[4][0:int(maxNindp9[4])],color=colors_use[4],alpha = 0.2)
plt.ylabel('Shape Factor',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.9\phi_{max}$',fontsize=fs)
plt.savefig('Shape_Factor_.9_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Shape factor in time of middle density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Blues']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]
plt.plot(x[0:int(maxNindp6[0])],sf_meanp6[0][0:int(maxNindp6[0])],label = r'$N_{chain} = 1$',color=colors_use[0])
plt.fill_between(x[0:int(maxNindp6[0])],sf_meanp6[0][0:int(maxNindp6[0])]-sf_stdevp6[0][0:int(maxNindp6[0])],sf_meanp6[0][0:int(maxNindp6[0])]+sf_stdevp6[0][0:int(maxNindp6[0])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNindp6[1])],sf_meanp6[1][0:int(maxNindp6[1])],label = r'$N_{chain} = 2$',color=colors_use[1])
plt.fill_between(x[0:int(maxNindp6[1])],sf_meanp6[1][0:int(maxNindp6[1])]-sf_stdevp6[1][0:int(maxNindp6[1])],sf_meanp6[1][0:int(maxNindp6[1])]+sf_stdevp6[1][0:int(maxNindp6[1])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNindp6[2])],sf_meanp6[2][0:int(maxNindp6[2])],label = r'$N_{chain} = 3$',color=colors_use[2])
plt.fill_between(x[0:int(maxNindp6[2])],sf_meanp6[2][0:int(maxNindp6[2])]-sf_stdevp6[2][0:int(maxNindp6[2])],sf_meanp6[2][0:int(maxNindp6[2])]+sf_stdevp6[2][0:int(maxNindp6[2])],color=colors_use[2],alpha = 0.2)
plt.plot(x[0:int(maxNindp6[3])],sf_meanp6[3][0:int(maxNindp6[3])],label = r'$N_{chain} = 4$',color=colors_use[3])
plt.fill_between(x[0:int(maxNindp6[3])],sf_meanp6[3][0:int(maxNindp6[3])]-sf_stdevp6[3][0:int(maxNindp6[3])],sf_meanp6[3][0:int(maxNindp6[3])]+sf_stdevp6[3][0:int(maxNindp6[3])],color=colors_use[3],alpha = 0.2)
plt.plot(x[0:int(maxNindp6[4])],sf_meanp6[4][0:int(maxNindp6[4])],label = r'$N_{chain} = 5$',color=colors_use[4])
plt.fill_between(x[0:int(maxNindp6[4])],sf_meanp6[4][0:int(maxNindp6[4])]-sf_stdevp6[4][0:int(maxNindp6[4])],sf_meanp6[4][0:int(maxNindp6[4])]+sf_stdevp6[4][0:int(maxNindp6[4])],color=colors_use[4],alpha = 0.2)
plt.ylabel('Shape Factor',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.6\phi_{max}$',fontsize=fs)
plt.savefig('Shape_Factor_.6_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Shape factor in time of smallest density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Purples']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]
plt.plot(x[0:int(maxNindp3[0])],sf_meanp3[0][0:int(maxNindp3[0])],label = r'$N_{chain} = 1$',color=colors_use[0])
plt.fill_between(x[0:int(maxNindp3[0])],sf_meanp3[0][0:int(maxNindp3[0])]-sf_stdevp3[0][0:int(maxNindp3[0])],sf_meanp3[0][0:int(maxNindp3[0])]+sf_stdevp3[0][0:int(maxNindp3[0])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNindp3[1])],sf_meanp3[1][0:int(maxNindp3[1])],label = r'$N_{chain} = 2$',color=colors_use[1])
plt.fill_between(x[0:int(maxNindp3[1])],sf_meanp3[1][0:int(maxNindp3[1])]-sf_stdevp3[1][0:int(maxNindp3[1])],sf_meanp3[1][0:int(maxNindp3[1])]+sf_stdevp3[1][0:int(maxNindp3[1])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNindp3[2])],sf_meanp3[2][0:int(maxNindp3[2])],label = r'$N_{chain} = 3$',color=colors_use[2])
plt.fill_between(x[0:int(maxNindp3[2])],sf_meanp3[2][0:int(maxNindp3[2])]-sf_stdevp3[2][0:int(maxNindp3[2])],sf_meanp3[2][0:int(maxNindp3[2])]+sf_stdevp3[2][0:int(maxNindp3[2])],color=colors_use[2],alpha = 0.2)
plt.plot(x[0:int(maxNindp3[3])],sf_meanp3[3][0:int(maxNindp3[3])],label = r'$N_{chain} = 4$',color=colors_use[3])
plt.fill_between(x[0:int(maxNindp3[3])],sf_meanp3[3][0:int(maxNindp3[3])]-sf_stdevp3[3][0:int(maxNindp3[3])],sf_meanp3[3][0:int(maxNindp3[3])]+sf_stdevp3[3][0:int(maxNindp3[3])],color=colors_use[3],alpha = 0.2)
plt.plot(x[0:int(maxNindp3[4])],sf_meanp3[4][0:int(maxNindp3[4])],label = r'$N_{chain} = 5$',color=colors_use[4])
plt.fill_between(x[0:int(maxNindp3[4])],sf_meanp3[4][0:int(maxNindp3[4])]-sf_stdevp3[4][0:int(maxNindp3[4])],sf_meanp3[4][0:int(maxNindp3[4])]+sf_stdevp3[4][0:int(maxNindp3[4])],color=colors_use[4],alpha = 0.2)
plt.ylabel('Shape Factor',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.3\phi_{max}$',fontsize=fs)
plt.savefig('Shape_Factor_.3_N_chain.svg',dpi=400,bbox_inches='tight')
plt.clf()

############################################################################################# Physiological #################################################################################################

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

denparam = [.3,.6,.9] #x\phi_{max}
endcalc = 8000
kb_mito = 1E-19
polylen = 5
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
            
            data1 = np.load('../../../Revision_Simulations/physiological/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../../Revision_Simulations/physiological/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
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
    
reltime_avg_poly = reltime_avg
reltime_std_poly = reltime_std

denparam = [.3,.6,.9] #x\phi_{max}
endcalc = 8000
polylen = 1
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
            
            data1 = np.load('../../../Revision_Simulations/physiological/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../../Revision_Simulations/physiological/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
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
    
reltime_avg_sphere = reltime_avg
reltime_std_sphere = reltime_std

plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
fs = 20
plt.bar(np.asarray(polyparam) - .25, [reltime_avgp3[4],reltime_avgp3[3],reltime_avgp3[2],reltime_avgp3[1],reltime_avgp3[0]], yerr=[reltime_stdp3[4],reltime_stdp3[3],reltime_stdp3[2],reltime_stdp3[1],reltime_stdp3[0]], width=0.25, capsize=8,color=colors_use[0],label=r'$%.1f\phi_{max}$'%0.3)
plt.bar(np.asarray(polyparam), [reltime_avgp6[4],reltime_avgp6[3],reltime_avgp6[2],reltime_avgp6[1],reltime_avgp6[0]], yerr=[reltime_stdp6[4],reltime_stdp6[3],reltime_stdp6[2],reltime_stdp6[1],reltime_stdp6[0]], width=0.25, capsize=8,color=colors_use[1],label=r'$%.1f\phi_{max}$'%0.6)
plt.bar(np.asarray(polyparam) + .25, [reltime_avgp9[4],reltime_avgp9[3],reltime_avgp9[2],reltime_avgp9[1],reltime_avgp9[0]], yerr=[reltime_stdp9[4],reltime_stdp9[3],reltime_stdp9[2],reltime_stdp9[1],reltime_stdp9[0]], width=0.25, capsize=8,color=colors_use[2],label=r'$%.1f\phi_{max}$'%0.9)
plt.bar([-.25,0,.25],[reltime_avg_poly[0],reltime_avg_poly[1],reltime_avg_poly[2]],yerr = [reltime_std_poly[0],reltime_std_poly[1],reltime_std_poly[2]],width=0.25, capsize=8,color=colors_use,hatch='//')
plt.bar([6-.25,6,6+.25],[reltime_avg_sphere[0],reltime_avg_sphere[1],reltime_avg_sphere[2]],yerr = [reltime_std_sphere[0],reltime_std_sphere[1],reltime_std_sphere[2]],width=0.25, capsize=8,color=colors_use,hatch='//')
plt.xlim(-1,7)
plt.ylim(0,40)
plt.ylabel(r'$\tau_{relieve} [s]$',fontsize = fs)
plt.yticks(fontsize = fs)
plt.xlabel(r'$N_{chain}$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks([0,1,2,3,4,5,6],['5','5','4','3','2','1','1'],fontsize=fs)
plt.savefig('Relief_times_N_chain_new.svg',dpi=400,bbox_inches='tight')
plt.clf()