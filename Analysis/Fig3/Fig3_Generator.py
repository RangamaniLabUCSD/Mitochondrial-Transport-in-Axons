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

#Master function - Calculates absolute velocity, shape factor, and nematic order as functions of time, relief time, and max indices
denparam = [.3,.6,.9] #x\phi_{max}
kb_mito = 1E-19 #Mitochondrial bending modulus [Nm^{2}]
endcalc = 8000
nemor = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Nematic Order
sf_mast = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Shape Factor
avg_vel_mast = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Absolute Velocity
avg_vel_mastx = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Speed along the long axis of the axon
avg_vel_mastr = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1)) #Radial speed component
reltime_mast19 = np.zeros((len(denparam),runnum)) #Relieve time array
maxvind19 = np.zeros(len(denparam)) #Max viable index - meant to constrain analyses to time of simulation when mito have exited
maxNind19 = np.zeros(len(denparam)) #Max index for which nematic order can be calculated
corr = np.zeros((len(denparam),runnum)) #SF/NO correlation
x = np.linspace(dt,endcalc*dt,len(avg_vel_mast[0,0,:])) #Time array
for i in range(len(denparam)): #Loop over densities
    #print(i)
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        nemor_temp = np.zeros(int(endcalc/savefreq)-1)
        sf_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr = np.zeros(int(endcalc/savefreq)-1)
        countrel = 0
        if mitopoly == 1:
            feed_dt = feed_dt0*polylen
        Nmito = int(denparam[i]*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction

        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,denparam[i],Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq): #Loop over time points
            #print(l)
            
            data1 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            nemor_temp[int(l/savefreq - 1)] = calc_NematicOrder(mito_a_1,mito_r_1,mito_size,mito_size/10)
            sf_temp[int(l/savefreq - 1)] = Shape_Factor(mito_a_1,mito_r_1)
            if nemor_temp[int(l/savefreq - 1)] == 0 and (maxNind19[i] == 0 or int(l/savefreq - 1) < maxNind19[i]) and (l/savefreq - 1) > 80:
                maxNind19[i] = int(l/savefreq - 1)
            
            avg_vel_temp[int(l/savefreq - 1)],avg_vel_tempx[int(l/savefreq - 1)],avg_vel_tempr[int(l/savefreq - 1)] = calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt)
            if avg_vel_tempx[int(l/savefreq - 1)] == 0 and (maxvind19[i] == 0 or int(l/savefreq - 1) < maxvind19[i]) and (l/savefreq - 1) > 80:
                maxvind19[i] = int(l/savefreq - 1)
                
            if (l/savefreq - 1) > 80 and avg_vel_tempx[int(l/savefreq - 1)] >= .475 and countrel == 0:
                reltime_mast19[i][m] = int(l/savefreq - 1)*.05
                countrel = 1
        
        corr[i][m] = np.corrcoef(sf_temp[0:int(reltime_mast19[i][m]/.05)],nemor_temp[0:int(reltime_mast19[i][m]/.05)])[0,1]
        sf_mast[i][m][:] = sf_temp
        nemor[i][m][:] = nemor_temp
        avg_vel_mast[i][m][:] = avg_vel_temp
        avg_vel_mastx[i][m][:] = avg_vel_tempx
        avg_vel_mastr[i][m][:] = avg_vel_tempr
        #print(avg_vel_temp)

#Compute statistics for velocity, nematic order, shape factor, and relief time data
for i in range(0,len(maxvind19)):
    if maxvind19[i] == 0:
        maxvind19[i] = int(endcalc/savefreq)
nemor_mean19 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
nemor_stdev19 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
sf_mean19 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
sf_stdev19 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
corr_mean19 = np.zeros(len(denparam))
corr_stdev19 = np.zeros(len(denparam))
avg_vel_mast_mean19 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev19 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_mean19x = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev19x = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanr = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevr = np.zeros((len(denparam),int(endcalc/savefreq)-1))
for j in range(0,len(denparam)):
    nemor_mean19[j,:] = np.mean(nemor[j,:,:],axis=0)
    nemor_stdev19[j,:] = np.std(nemor[j,:,:],axis=0)
    sf_mean19[j,:] = np.mean(sf_mast[j,:,:],axis=0)
    sf_stdev19[j,:] = np.std(sf_mast[j,:,:],axis=0)
    corr_mean19[j] = np.mean(corr[j,:],axis=0)
    corr_stdev19[j] = np.std(corr[j,:],axis=0)
    avg_vel_mast_mean19[j,:] = np.mean(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_stdev19[j,:] = np.std(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_mean19x[j,:] = np.mean(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_stdev19x[j,:] = np.std(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_meanr[j,:] = np.mean(avg_vel_mastr[j,:,:],axis=0)
    avg_vel_mast_stdevr[j,:] = np.std(avg_vel_mastr[j,:,:],axis=0)
reltime_avg19 = np.zeros(len(denparam))
reltime_std19 = np.zeros(len(denparam))
for i in range(0,len(denparam)):
    reltime_avg19[i] = np.mean(reltime_mast19[i][:])
    reltime_std19[i] = np.std(reltime_mast19[i][:])

#Repeat the above analysis for the other bending stiffnesses

denparam = [.3,.6,.9]
kb_mito = 1E-20 #Mitochondrial bending modulus [Nm^{2}]
endcalc = 8000
nemor = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
sf_mast = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
corr = np.zeros((len(denparam),runnum))
avg_vel_mast = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
avg_vel_mastx = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
avg_vel_mastr = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
reltime_mast20 = np.zeros((len(denparam),runnum))
maxvind20 = np.zeros(len(denparam))
maxNind20 = np.zeros(len(denparam))
x = np.linspace(dt,endcalc*dt,len(avg_vel_mast[0,0,:]))
for i in range(len(denparam)):
    #print(i)
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        nemor_temp = np.zeros(int(endcalc/savefreq)-1)
        sf_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr = np.zeros(int(endcalc/savefreq)-1)
        countrel = 0
        if mitopoly == 1:
            feed_dt = feed_dt0*polylen
            
        Nmito = int(denparam[i]*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.))

        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,denparam[i],Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq): #For calculating relative velocities
            #print(l)
            
            data1 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            nemor_temp[int(l/savefreq - 1)] = calc_NematicOrder(mito_a_1,mito_r_1,mito_size,mito_size/10)
            sf_temp[int(l/savefreq - 1)] = Shape_Factor(mito_a_1,mito_r_1)
            if nemor_temp[int(l/savefreq - 1)] == 0 and (maxNind20[i] == 0 or int(l/savefreq - 1) < maxNind20[i]) and (l/savefreq - 1) > 80:
                maxNind20[i] = int(l/savefreq - 1)
            
            avg_vel_temp[int(l/savefreq - 1)],avg_vel_tempx[int(l/savefreq - 1)],avg_vel_tempr[int(l/savefreq - 1)] = calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt)
            if avg_vel_tempx[int(l/savefreq - 1)] == 0 and (maxvind20[i] == 0 or int(l/savefreq - 1) < maxvind20[i]) and (l/savefreq - 1) > 80:
                maxvind20[i] = int(l/savefreq - 1)
                
            if (l/savefreq - 1) > 80 and avg_vel_tempx[int(l/savefreq - 1)] >= .475 and countrel == 0:
                reltime_mast20[i][m] = int(l/savefreq - 1)*.05
                countrel = 1
        
        #corr[i][m] = np.corrcoef(sf_temp[0:int(maxvind20[i])],nemor_temp[0:int(maxvind20[i])])[0,1]
        corr[i][m] = np.corrcoef(sf_temp[0:int(reltime_mast20[i][m]/.05)],nemor_temp[0:int(reltime_mast20[i][m]/.05)])[0,1]
        sf_mast[i][m][:] = sf_temp
        nemor[i][m][:] = nemor_temp
        avg_vel_mast[i][m][:] = avg_vel_temp
        avg_vel_mastx[i][m][:] = avg_vel_tempx
        avg_vel_mastr[i][m][:] = avg_vel_tempr

for i in range(0,len(maxvind20)):
    if maxvind20[i] == 0:
        maxvind20[i] = int(endcalc/savefreq)
nemor_mean20 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
nemor_stdev20 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
sf_mean20 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
sf_stdev20 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
corr_mean20 = np.zeros(len(denparam))
corr_stdev20 = np.zeros(len(denparam))
avg_vel_mast_mean20 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev20 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_mean20x = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev20x = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanr = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevr = np.zeros((len(denparam),int(endcalc/savefreq)-1))
for j in range(0,len(denparam)):
    nemor_mean20[j,:] = np.mean(nemor[j,:,:],axis=0)
    nemor_stdev20[j,:] = np.std(nemor[j,:,:],axis=0)
    sf_mean20[j,:] = np.mean(sf_mast[j,:,:],axis=0)
    sf_stdev20[j,:] = np.std(sf_mast[j,:,:],axis=0)
    corr_mean20[j] = np.mean(corr[j,:],axis=0)
    corr_stdev20[j] = np.std(corr[j,:],axis=0)
    avg_vel_mast_mean20[j,:] = np.mean(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_stdev20[j,:] = np.std(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_mean20x[j,:] = np.mean(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_stdev20x[j,:] = np.std(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_meanr[j,:] = np.mean(avg_vel_mastr[j,:,:],axis=0)
    avg_vel_mast_stdevr[j,:] = np.std(avg_vel_mastr[j,:,:],axis=0)
reltime_avg20 = np.zeros(len(denparam))
reltime_std20 = np.zeros(len(denparam))
for i in range(0,len(denparam)):
    reltime_avg20[i] = np.mean(reltime_mast20[i][:])
    reltime_std20[i] = np.std(reltime_mast20[i][:])

denparam = [.3,.6,.9]
kb_mito = 1E-21 #Mitochondrial bending modulus [Nm^{2}]
endcalc = 8000
nemor = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
sf_mast = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
corr = np.zeros((len(denparam),runnum))
avg_vel_mast = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
avg_vel_mastx = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
avg_vel_mastr = np.zeros((len(denparam),runnum,int(endcalc/savefreq)-1))
reltime_mast21 = np.zeros((len(denparam),runnum))
maxvind21 = np.zeros(len(denparam))
maxNind21 = np.zeros(len(denparam))
x = np.linspace(dt,endcalc*dt,len(avg_vel_mast[0,0,:]))
for i in range(len(denparam)):
    #print(i)
    countvel0 = 0
    for m in range(0,runnum):
        #print(m)
        nemor_temp = np.zeros(int(endcalc/savefreq)-1)
        sf_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_temp = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempx = np.zeros(int(endcalc/savefreq)-1)
        avg_vel_tempr = np.zeros(int(endcalc/savefreq)-1)
        countrel = 0
        if mitopoly == 1:
            feed_dt = feed_dt0*polylen
            
        Nmito = int(denparam[i]*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.))

        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,denparam[i],Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)

        for l in range(savefreq,endcalc,savefreq): #For calculating relative velocities
            #print(l)
            
            data1 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l-savefreq)+'.npz')
            data2 = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{m}/time_'+str(l)+'.npz')
            
            mito_a_1 = data1['mito_a']
            mito_r_1 = data1['mito_r']
            mito_a_2 = data2['mito_a']
            mito_r_2 = data2['mito_r']
            
            nemor_temp[int(l/savefreq - 1)] = calc_NematicOrder(mito_a_1,mito_r_1,mito_size,mito_size/10)
            sf_temp[int(l/savefreq - 1)] = Shape_Factor(mito_a_1,mito_r_1)
            if nemor_temp[int(l/savefreq - 1)] == 0 and (maxNind21[i] == 0 or int(l/savefreq - 1) < maxNind21[i]) and (l/savefreq - 1) > 80:
                maxNind21[i] = int(l/savefreq - 1)
            
            avg_vel_temp[int(l/savefreq - 1)],avg_vel_tempx[int(l/savefreq - 1)],avg_vel_tempr[int(l/savefreq - 1)] = calc_vel(mito_a_1,mito_r_1,mito_a_2,mito_r_2,dt)
            if avg_vel_tempx[int(l/savefreq - 1)] == 0 and (maxvind21[i] == 0 or int(l/savefreq - 1) < maxvind21[i]) and (l/savefreq - 1) > 80:
                maxvind21[i] = int(l/savefreq - 1)
                
            if (l/savefreq - 1) > 80 and avg_vel_tempx[int(l/savefreq - 1)] >= .475 and countrel == 0:
                reltime_mast21[i][m] = int(l/savefreq - 1)*.05
                countrel = 1
        
        #corr[i][m] = np.corrcoef(sf_temp[0:int(maxvind21[i])],nemor_temp[0:int(maxvind21[i])])[0,1]
        corr[i][m] = np.corrcoef(sf_temp[0:int(reltime_mast21[i][m]/.05)],nemor_temp[0:int(reltime_mast21[i][m]/.05)])[0,1]
        sf_mast[i][m][:] = sf_temp
        nemor[i][m][:] = nemor_temp
        avg_vel_mast[i][m][:] = avg_vel_temp
        avg_vel_mastx[i][m][:] = avg_vel_tempx
        avg_vel_mastr[i][m][:] = avg_vel_tempr

for i in range(0,len(maxvind21)):
    if maxvind21[i] == 0:
        maxvind21[i] = int(endcalc/savefreq)
nemor_mean21 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
nemor_stdev21 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
sf_mean21 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
sf_stdev21 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
corr_mean21 = np.zeros(len(denparam))
corr_stdev21 = np.zeros(len(denparam))
avg_vel_mast_mean21 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev21 = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_mean21x = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdev21x = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_meanr = np.zeros((len(denparam),int(endcalc/savefreq)-1))
avg_vel_mast_stdevr = np.zeros((len(denparam),int(endcalc/savefreq)-1))
for j in range(0,len(denparam)):
    nemor_mean21[j,:] = np.mean(nemor[j,:,:],axis=0)
    nemor_stdev21[j,:] = np.std(nemor[j,:,:],axis=0)
    sf_mean21[j,:] = np.mean(sf_mast[j,:,:],axis=0)
    sf_stdev21[j,:] = np.std(sf_mast[j,:,:],axis=0)
    corr_mean21[j] = np.mean(corr[j,:],axis=0)
    corr_stdev21[j] = np.std(corr[j,:],axis=0)
    avg_vel_mast_mean21[j,:] = np.mean(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_stdev21[j,:] = np.std(avg_vel_mast[j,:,:],axis=0)
    avg_vel_mast_mean21x[j,:] = np.mean(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_stdev21x[j,:] = np.std(avg_vel_mastx[j,:,:],axis=0)
    avg_vel_mast_meanr[j,:] = np.mean(avg_vel_mastr[j,:,:],axis=0)
    avg_vel_mast_stdevr[j,:] = np.std(avg_vel_mastr[j,:,:],axis=0)
reltime_avg21 = np.zeros(len(denparam))
reltime_std21 = np.zeros(len(denparam))
for i in range(0,len(denparam)):
    reltime_avg21[i] = np.mean(reltime_mast21[i][:])
    reltime_std21[i] = np.std(reltime_mast21[i][:])

#Plots Nematic order in time of highest density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.plot(x[0:int(maxNind19[2])],nemor_mean19[2][0:int(maxNind19[2])],label = r'$k_{b,mito} = 10^{-19} \ \text{Nm}^{2}$',color=colors_use[0])
plt.fill_between(x[0:int(maxNind19[2])],nemor_mean19[2][0:int(maxNind19[2])]-nemor_stdev19[2][0:int(maxNind19[2])],nemor_mean19[2][0:int(maxNind19[2])]+nemor_stdev19[2][0:int(maxNind19[2])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNind20[2])],nemor_mean20[2][0:int(maxNind20[2])],label = r'$k_{b,mito} = 10^{-20} \ \text{Nm}^{2}$',color=colors_use[1])
plt.fill_between(x[0:int(maxNind20[2])],nemor_mean20[2][0:int(maxNind20[2])]-nemor_stdev20[2][0:int(maxNind20[2])],nemor_mean20[2][0:int(maxNind20[2])]+nemor_stdev20[2][0:int(maxNind20[2])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNind21[2])],nemor_mean21[2][0:int(maxNind21[2])],label = r'$k_{b,mito} = 10^{-21} \ \text{Nm}^{2}$',color=colors_use[2])
plt.fill_between(x[0:int(maxNind21[2])],nemor_mean21[2][0:int(maxNind21[2])]-nemor_stdev21[2][0:int(maxNind21[2])],nemor_mean21[2][0:int(maxNind21[2])]+nemor_stdev21[2][0:int(maxNind21[2])],color=colors_use[2],alpha = 0.2)
plt.ylabel(r'Nematic Order, $S_{x}$',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.ylim(0,1)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.9\phi_{max}$',fontsize=fs)
plt.savefig('Nem_Order_.9_kb_mito.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Nematic order in time of intermediate density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Blues']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.plot(x[0:int(maxNind19[1])],nemor_mean19[1][0:int(maxNind19[1])],label = r'$k_{b,mito} = 10^{-19} \ \text{Nm}^{2}$',color=colors_use[0])
plt.fill_between(x[0:int(maxNind19[1])],nemor_mean19[1][0:int(maxNind19[1])]-nemor_stdev19[1][0:int(maxNind19[1])],nemor_mean19[1][0:int(maxNind19[1])]+nemor_stdev19[1][0:int(maxNind19[1])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNind20[1])],nemor_mean20[1][0:int(maxNind20[1])],label = r'$k_{b,mito} = 10^{-20} \ \text{Nm}^{2}$',color=colors_use[1])
plt.fill_between(x[0:int(maxNind20[1])],nemor_mean20[1][0:int(maxNind20[1])]-nemor_stdev20[1][0:int(maxNind20[1])],nemor_mean20[1][0:int(maxNind20[1])]+nemor_stdev20[1][0:int(maxNind20[1])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNind21[1])],nemor_mean21[1][0:int(maxNind21[1])],label = r'$k_{b,mito} = 10^{-21} \ \text{Nm}^{2}$',color=colors_use[2])
plt.fill_between(x[0:int(maxNind21[1])],nemor_mean21[1][0:int(maxNind21[1])]-nemor_stdev21[1][0:int(maxNind21[1])],nemor_mean21[1][0:int(maxNind21[1])]+nemor_stdev21[1][0:int(maxNind21[1])],color=colors_use[2],alpha = 0.2)
plt.ylabel(r'Nematic Order, $S_{x}$',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.ylim(0,1)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.6\phi_{max}$',fontsize=fs)
plt.savefig('Nem_Order_.6_kb_mito.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Nematic order in time of lowest density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Purples']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.plot(x[0:int(maxNind19[0])],nemor_mean19[0][0:int(maxNind19[0])],label = r'$k_{b,mito} = 10^{-19} \ \text{Nm}^{2}$',color=colors_use[0])
plt.fill_between(x[0:int(maxNind19[0])],nemor_mean19[0][0:int(maxNind19[0])]-nemor_stdev19[0][0:int(maxNind19[0])],nemor_mean19[0][0:int(maxNind19[0])]+nemor_stdev19[0][0:int(maxNind19[0])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNind20[0])],nemor_mean20[0][0:int(maxNind20[0])],label = r'$k_{b,mito} = 10^{-20} \ \text{Nm}^{2}$',color=colors_use[1])
plt.fill_between(x[0:int(maxNind20[0])],nemor_mean20[0][0:int(maxNind20[0])]-nemor_stdev20[0][0:int(maxNind20[0])],nemor_mean20[0][0:int(maxNind20[0])]+nemor_stdev20[0][0:int(maxNind20[0])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNind21[0])],nemor_mean21[0][0:int(maxNind21[0])],label = r'$k_{b,mito} = 10^{-21} \ \text{Nm}^{2}$',color=colors_use[2])
plt.fill_between(x[0:int(maxNind21[0])],nemor_mean21[0][0:int(maxNind21[0])]-nemor_stdev21[0][0:int(maxNind21[0])],nemor_mean21[0][0:int(maxNind21[0])]+nemor_stdev21[0][0:int(maxNind21[0])],color=colors_use[2],alpha = 0.2)
plt.ylabel(r'Nematic Order, $S_{x}$',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.ylim(0,1)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.3\phi_{max}$',fontsize=fs)
plt.savefig('Nem_Order_.3_kb_mito.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Shape factor in time of highest density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.plot(x[0:int(maxNind19[2])],sf_mean19[2][0:int(maxNind19[2])],label = r'$k_{b,mito} = 10^{-19} \ \text{Nm}^{2}$',color=colors_use[0])
plt.fill_between(x[0:int(maxNind19[2])],sf_mean19[2][0:int(maxNind19[2])]-sf_stdev19[2][0:int(maxNind19[2])],sf_mean19[2][0:int(maxNind19[2])]+sf_stdev19[2][0:int(maxNind19[2])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNind20[2])],sf_mean20[2][0:int(maxNind20[2])],label = r'$k_{b,mito} = 10^{-20} \ \text{Nm}^{2}$',color=colors_use[1])
plt.fill_between(x[0:int(maxNind20[2])],sf_mean20[2][0:int(maxNind20[2])]-sf_stdev20[2][0:int(maxNind20[2])],sf_mean20[2][0:int(maxNind20[2])]+sf_stdev20[2][0:int(maxNind20[2])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNind21[2])],sf_mean21[2][0:int(maxNind21[2])],label = r'$k_{b,mito} = 10^{-21} \ \text{Nm}^{2}$',color=colors_use[2])
plt.fill_between(x[0:int(maxNind21[2])],sf_mean21[2][0:int(maxNind21[2])]-sf_stdev21[2][0:int(maxNind21[2])],sf_mean21[2][0:int(maxNind21[2])]+sf_stdev21[2][0:int(maxNind21[2])],color=colors_use[2],alpha = 0.2)
plt.ylabel('Shape Factor',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.9\phi_{max}$',fontsize=fs)
plt.savefig('Shape_Factor_.9_kb_mito.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Shape factor in time of intermediate density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Blues']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.plot(x[0:int(maxNind19[1])],sf_mean19[1][0:int(maxNind19[1])],label = r'$k_{b,mito} = 10^{-19} \ \text{Nm}^{2}$',color=colors_use[0])
plt.fill_between(x[0:int(maxNind19[1])],sf_mean19[1][0:int(maxNind19[1])]-sf_stdev19[1][0:int(maxNind19[1])],sf_mean19[1][0:int(maxNind19[1])]+sf_stdev19[1][0:int(maxNind19[1])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNind20[1])],sf_mean20[1][0:int(maxNind20[1])],label = r'$k_{b,mito} = 10^{-20} \ \text{Nm}^{2}$',color=colors_use[1])
plt.fill_between(x[0:int(maxNind20[1])],sf_mean20[1][0:int(maxNind20[1])]-sf_stdev20[1][0:int(maxNind20[1])],sf_mean20[1][0:int(maxNind20[1])]+sf_stdev20[1][0:int(maxNind20[1])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNind21[1])],sf_mean21[1][0:int(maxNind21[1])],label = r'$k_{b,mito} = 10^{-21} \ \text{Nm}^{2}$',color=colors_use[2])
plt.fill_between(x[0:int(maxNind21[1])],sf_mean21[1][0:int(maxNind21[1])]-sf_stdev21[1][0:int(maxNind21[1])],sf_mean21[1][0:int(maxNind21[1])]+sf_stdev21[1][0:int(maxNind21[1])],color=colors_use[2],alpha = 0.2)
plt.ylabel('Shape Factor',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.6\phi_{max}$',fontsize=fs)
plt.savefig('Shape_Factor_.6_kb_mito.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots Shape factor in time of lowest density
fs = 20
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['Purples']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.plot(x[0:int(maxNind19[0])],sf_mean19[0][0:int(maxNind19[0])],label = r'$k_{b,mito} = 10^{-19} \ \text{Nm}^{2}$',color=colors_use[0])
plt.fill_between(x[0:int(maxNind19[0])],sf_mean19[0][0:int(maxNind19[0])]-sf_stdev19[0][0:int(maxNind19[0])],sf_mean19[0][0:int(maxNind19[0])]+sf_stdev19[0][0:int(maxNind19[0])],color=colors_use[0],alpha = 0.2)
plt.plot(x[0:int(maxNind20[0])],sf_mean20[0][0:int(maxNind20[0])],label = r'$k_{b,mito} = 10^{-20} \ \text{Nm}^{2}$',color=colors_use[1])
plt.fill_between(x[0:int(maxNind20[0])],sf_mean20[0][0:int(maxNind20[0])]-sf_stdev20[0][0:int(maxNind20[0])],sf_mean20[0][0:int(maxNind20[0])]+sf_stdev20[0][0:int(maxNind20[0])],color=colors_use[1],alpha = 0.2)
plt.plot(x[0:int(maxNind21[0])],sf_mean21[0][0:int(maxNind21[0])],label = r'$k_{b,mito} = 10^{-21} \ \text{Nm}^{2}$',color=colors_use[2])
plt.fill_between(x[0:int(maxNind21[0])],sf_mean21[0][0:int(maxNind21[0])]-sf_stdev21[0][0:int(maxNind21[0])],sf_mean21[0][0:int(maxNind21[0])]+sf_stdev21[0][0:int(maxNind21[0])],color=colors_use[2],alpha = 0.2)
plt.ylabel('Shape Factor',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.yticks(fontsize=fs)
plt.xticks(fontsize=fs)
plt.legend(fontsize=fs)
plt.title('$0.3\phi_{max}$',fontsize=fs)
plt.savefig('Shape_Factor_.3_kb_mito.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots speed along the long axis of the axon for the highest bending stiffness
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
for i in range(0,len(denparam)):
    plt.plot(x[0:int(maxvind19[i])],avg_vel_mast_mean19x[i][0:int(maxvind19[i])],label = r'$%.1f\phi_{max}$'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind19[i])],avg_vel_mast_mean19x[i][0:int(maxvind19[i])]-avg_vel_mast_stdev19x[i][0:int(maxvind19[i])],avg_vel_mast_mean19x[i][0:int(maxvind19[i])]+avg_vel_mast_stdev19x[i][0:int(maxvind19[i])],color=colors_use[i],alpha = 0.2)
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,17)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'time [s]',fontsize = fs)
plt.xticks(fontsize = fs)
plt.yticks(fontsize = fs)
plt.title(r'$k_{b,mito} = 10^{-19} \ \text{Nm}^{2}$',fontsize=fs)
plt.legend(fontsize=fs)
plt.tight_layout()
plt.savefig('Velx_ke-19.svg',dpi=400)
plt.clf()

#Plots speed along the long axis of the axon for the middle bending stiffness
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
for i in range(0,len(denparam)):
    plt.plot(x[0:int(maxvind20[i])],avg_vel_mast_mean20x[i][0:int(maxvind20[i])],label = r'$%.1f\phi_{max}$'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind20[i])],avg_vel_mast_mean20x[i][0:int(maxvind20[i])]-avg_vel_mast_stdev20x[i][0:int(maxvind20[i])],avg_vel_mast_mean20x[i][0:int(maxvind20[i])]+avg_vel_mast_stdev20x[i][0:int(maxvind20[i])],color=colors_use[i],alpha = 0.2)
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,20)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'time [s]',fontsize = fs)
plt.xticks([0,10,20],fontsize = fs)
plt.yticks([0,.5,.8],fontsize = fs)
plt.legend(fontsize=fs)
plt.title(r'$k_{b,mito} = 10^{-20} \ \text{Nm}^{2}$',fontsize=fs)
plt.tight_layout()
plt.savefig('Velx_ke-20.svg',dpi=400)
plt.clf()

#Plots speed along the long axis of the axon for the highest bending stiffness
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
for i in range(0,len(denparam)):
    plt.plot(x[0:int(maxvind21[i])],avg_vel_mast_mean21x[i][0:int(maxvind21[i])],label = r'$%.1f\phi_{max}$'%denparam[i],color=colors_use[i])
    plt.fill_between(x[0:int(maxvind21[i])],avg_vel_mast_mean21x[i][0:int(maxvind21[i])]-avg_vel_mast_stdev21x[i][0:int(maxvind21[i])],avg_vel_mast_mean21x[i][0:int(maxvind21[i])]+avg_vel_mast_stdev21x[i][0:int(maxvind21[i])],color=colors_use[i],alpha = 0.2)
plt.axhline(y = 0.5,color='black',linestyle = '--')
plt.ylim(0,0.8)
plt.xlim(0,25)
plt.ylabel('Mean Speed of Mitochondria'+r'$( \langle | v_{mito} | \rangle [\frac{\mu m}{s}] )$',fontsize = fs*.9)
plt.xlabel(r'time [s]',fontsize = fs)
plt.xticks([0,8,16],fontsize = fs)
plt.yticks([0,.5,.8],fontsize = fs)
plt.title(r'$k_{b,mito} = 10^{-21} \ \text{Nm}^{2}$',fontsize=fs)
plt.legend(fontsize=fs)
plt.tight_layout()
plt.savefig('Velx_ke-21.svg',dpi=400)
plt.clf()

#Plots relief times
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.bar(np.asarray(denparam) - .075,[reltime_avg19[0],reltime_avg20[0],reltime_avg21[0]],yerr=[reltime_std19[0],reltime_std20[0],reltime_std21[0]], capsize=5, width=0.075,color=colors_use[0],label=r'$%.1f\phi_{max}$'%denparam[0])
plt.bar(np.asarray(denparam),[reltime_avg19[1],reltime_avg20[1],reltime_avg21[1]],yerr=[reltime_std19[1],reltime_std20[1],reltime_std21[1]], capsize=5, width=0.075,color=colors_use[1],label=r'$%.1f\phi_{max}$'%denparam[1])
plt.bar(np.asarray(denparam) + .075,[reltime_avg19[2],reltime_avg20[2],reltime_avg21[2]],yerr=[reltime_std19[2],reltime_std20[2],reltime_std21[2]], capsize=5, width=0.075,color=colors_use[2],label=r'$%.1f\phi_{max}$'%denparam[2])
plt.xlim(0,1.2)
plt.ylim(0,30)
plt.ylabel(r'$\tau_{relieve} [s]$',fontsize = fs)
plt.yticks([0,10,20,30],fontsize = fs)
plt.xlabel(r'$k_{b,mito} [\text{Nm}^{2}]$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks(denparam,[r'$10^{-19}$',r'$10^{-20}$',r'$10^{-21}$'],fontsize=fs)
plt.tight_layout()
plt.savefig('Relief_times_kb_mito.svg',dpi=400)

#Calculates time of minimum nematic order. We only consider the first eighty percent of the trajectory to minimize the effect of mitochondria leaving the axon
prop = .8
min_ind = [np.argmin(nemor_mean19[0][0:int(maxNind19[0]*prop)]),np.argmin(nemor_mean19[1][0:int(maxNind19[1]*prop)]),np.argmin(nemor_mean19[2][0:int(maxNind19[2]*prop)]),np.argmin(nemor_mean20[0][0:int(maxNind20[0]*prop)]),np.argmin(nemor_mean20[1][0:int(maxNind20[1]*prop)]),np.argmin(nemor_mean20[2][0:int(maxNind20[2]*prop)]),np.argmin(nemor_mean21[0][0:int(maxNind21[0]*prop)]),np.argmin(nemor_mean21[1][0:int(maxNind21[1]*prop)]),np.argmin(nemor_mean21[2][0:int(maxNind21[2]*prop)])]

#Plots the shape factor at the time of minimum nematic order
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
fs = 19
sfavg = [sf_mean19[0][min_ind[0]],sf_mean19[1][min_ind[1]],sf_mean19[2][min_ind[2]],sf_mean20[0][min_ind[3]],sf_mean20[1][min_ind[4]],sf_mean20[2][min_ind[5]],sf_mean21[0][min_ind[6]],sf_mean21[1][min_ind[7]],sf_mean21[2][min_ind[8]]]
sfdev = [sf_stdev19[0][min_ind[0]],sf_stdev19[1][min_ind[1]],sf_stdev19[2][min_ind[2]],sf_stdev20[0][min_ind[3]],sf_stdev20[1][min_ind[4]],sf_stdev20[2][min_ind[5]],sf_stdev21[0][min_ind[6]],sf_stdev21[1][min_ind[7]],sf_stdev21[2][min_ind[8]]]
layout = [1,2,3]
plt.bar(np.asarray(layout) - .25, [sfavg[0],sfavg[3],sfavg[6]],yerr = [sfdev[0],sfdev[3],sfdev[6]],width=0.25, capsize=8,color=colors_use[0],label=r'$%.1f\phi_{max}$'%0.3)
plt.bar(np.asarray(layout), [sfavg[1],sfavg[4],sfavg[7]],yerr = [sfdev[1],sfdev[4],sfdev[7]],width=0.25, capsize=8,color=colors_use[1],label=r'$%.1f\phi_{max}$'%0.6)
plt.bar(np.asarray(layout) + .25, [sfavg[2],sfavg[5],sfavg[8]],yerr = [sfdev[2],sfdev[5],sfdev[8]],width=0.25, capsize=8,color=colors_use[2],label=r'$%.1f\phi_{max}$'%0.9)
plt.ylabel(r'Shape Factor @ $S_{x} = S_{x,min}$',fontsize = fs)
plt.yticks(fontsize = fs)
plt.xlabel(r'$k_{b,mito} [\text{Nm}^{2}]$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks(layout,[r'$10^{-19}$',r'$10^{-20}$',r'$10^{-21}$'],fontsize=fs)
plt.savefig('ShapeFactor_kb_mito.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots the minimum nematic order
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
fs = 20
nemoravg = [nemor_mean19[0][min_ind[0]],nemor_mean19[1][min_ind[1]],nemor_mean19[2][min_ind[2]],nemor_mean20[0][min_ind[3]],nemor_mean20[1][min_ind[4]],nemor_mean20[2][min_ind[5]],nemor_mean21[0][min_ind[6]],nemor_mean21[1][min_ind[7]],nemor_mean21[2][min_ind[8]]]
nemordev = [nemor_stdev19[0][min_ind[0]],nemor_stdev19[1][min_ind[1]],nemor_stdev19[2][min_ind[2]],nemor_stdev20[0][min_ind[3]],nemor_stdev20[1][min_ind[4]],nemor_stdev20[2][min_ind[5]],nemor_stdev21[0][min_ind[6]],nemor_stdev21[1][min_ind[7]],nemor_stdev21[2][min_ind[8]]]
plt.bar(np.asarray(layout) - .25, [nemoravg[0],nemoravg[3],nemoravg[6]],yerr = [nemordev[0],nemordev[3],nemordev[6]],width=0.25, capsize=8,color=colors_use[0],label=r'$%.1f\phi_{max}$'%0.3)
plt.bar(np.asarray(layout), [nemoravg[1],nemoravg[4],nemoravg[7]],yerr = [nemordev[1],nemordev[4],nemordev[7]],width=0.25, capsize=8,color=colors_use[1],label=r'$%.1f\phi_{max}$'%0.6)
plt.bar(np.asarray(layout) + .25, [nemoravg[2],nemoravg[5],nemoravg[8]],yerr = [nemordev[2],nemordev[5],nemordev[8]],width=0.25, capsize=8,color=colors_use[2],label=r'$%.1f\phi_{max}$'%0.9)
plt.ylabel(r'Minimum Nematic Order, $S_{x,min}$',fontsize = fs)
plt.yticks(fontsize = fs)
plt.xlabel(r'$k_{b,mito} [\text{Nm}^{2}]$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks(layout,[r'$10^{-19}$',r'$10^{-20}$',r'$10^{-21}$'],fontsize=fs)
plt.savefig('NematicOrder_kb_mito.svg',dpi=400,bbox_inches='tight')
plt.clf()

#Plots shape factor/nematic order correlation
plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.bar(np.asarray(denparam) - .075,[corr_mean19[0],corr_mean20[0],corr_mean21[0]],yerr=[corr_stdev19[0],corr_stdev20[0],corr_stdev21[0]], capsize=5, width=0.075,color=colors_use[0],label=r'$%.1f\phi_{max}$'%denparam[0])
plt.bar(np.asarray(denparam),[corr_mean19[1],corr_mean20[1],corr_mean21[1]],yerr=[corr_stdev19[1],corr_stdev20[1],corr_stdev21[1]], capsize=5, width=0.075,color=colors_use[1],label=r'$%.1f\phi_{max}$'%denparam[1])
plt.bar(np.asarray(denparam) + .075,[corr_mean19[2],corr_mean20[2],corr_mean21[2]],yerr=[corr_stdev19[2],corr_stdev20[2],corr_stdev21[2]], capsize=5, width=0.075,color=colors_use[2],label=r'$%.1f\phi_{max}$'%denparam[2])
plt.xlim(0,1.2)
plt.ylim(0,1)
plt.ylabel(r'Correlation ($\rho_{SF,S_{x}}$)',fontsize = fs)
plt.yticks([0,1],fontsize = fs)
plt.xlabel(r'$k_{b,mito} [\text{Nm}^{2}]$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks(denparam,[r'$10^{-19}$',r'$10^{-20}$',r'$10^{-21}$'],fontsize=fs)
plt.tight_layout()
plt.savefig('SFSX_Correlation_kb_mito.svg',dpi=400)

########################################################################################### Physiological ################################################################################################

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
    
reltime_avg_stiff = reltime_avg
reltime_std_stiff = reltime_std

denparam = [.3,.6,.9] #x\phi_{max}
endcalc = 8000
kb_mito = 1E-21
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
    
reltime_avg_soft = reltime_avg
reltime_std_soft = reltime_std

plt.figure(figsize=(8, 6))
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.bar(np.asarray(denparam) - .075,[reltime_avg19[0],reltime_avg20[0],reltime_avg21[0]],yerr=[reltime_std19[0],reltime_std20[0],reltime_std21[0]], capsize=5, width=0.075,color=colors_use[0],label=r'$%.1f\phi_{max}$'%denparam[0])
plt.bar(np.asarray(denparam),[reltime_avg19[1],reltime_avg20[1],reltime_avg21[1]],yerr=[reltime_std19[1],reltime_std20[1],reltime_std21[1]], capsize=5, width=0.075,color=colors_use[1],label=r'$%.1f\phi_{max}$'%denparam[1])
plt.bar(np.asarray(denparam) + .075,[reltime_avg19[2],reltime_avg20[2],reltime_avg21[2]],yerr=[reltime_std19[2],reltime_std20[2],reltime_std21[2]], capsize=5, width=0.075,color=colors_use[2],label=r'$%.1f\phi_{max}$'%denparam[2])
plt.bar([-.075,0,.075],[reltime_avg_stiff[0],reltime_avg_stiff[1],reltime_avg_stiff[2]],yerr=[reltime_std_stiff[0],reltime_std_stiff[1],reltime_std_stiff[2]], capsize=5, width=0.075,color=colors_use,hatch='//')
plt.bar([1.2-.075,1.2,1.2+.075],[reltime_avg_soft[0],reltime_avg_soft[1],reltime_avg_soft[2]],yerr=[reltime_std_soft[0],reltime_std_soft[1],reltime_std_soft[2]], capsize=5, width=0.075,color=colors_use,hatch='//')
plt.xlim(0-.3,1.5)
plt.ylim(0,30)
plt.ylabel(r'$\tau_{relieve} [s]$',fontsize = fs)
plt.yticks([0,10,20,30],fontsize = fs)
plt.xlabel(r'$k_{b,mito} [\text{Nm}^{2}]$',fontsize = fs)
plt.legend(fontsize=fs)
plt.xticks([0,.3,.6,.9,1.2],[r'$10^{-19}$',r'$10^{-19}$',r'$10^{-20}$',r'$10^{-21}$',r'$10^{-21}$'],fontsize=fs)
plt.tight_layout()
plt.savefig('Relief_times_kb_mito_new.svg',dpi=400)