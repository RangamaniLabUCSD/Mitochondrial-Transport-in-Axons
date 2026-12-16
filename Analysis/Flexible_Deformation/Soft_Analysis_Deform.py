#Import relevant libraries
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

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
mem_def = 1 #Deformable membrane? (0 no ; 1 yes)
mitopoly = 1 #Polymeric mitochondria (0 spheres ; 1 chains)
polylen = 5 #Number of beads in a mito chain
fis = 0 #Include mitochondrial fission? (0 no ; 1 yes)
kfis = 0 #Mitochondrial fission rate [s^{-1}]
fus = 0 #Include mitochondrial fusion? (0 no ; 1 yes)
kfus = 0 #Mitochondrial fusion rate [s^{-1}]
fus_cut = 0 #Cutoff distance for mitochondrial fusion
runnum = 10 #Number of simulations to analyze per parameter set

Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.))

#Computes azimuthally averaged membrane deformation along the long axis
def calc_deform(runnum,tp,Lx,d):
    Ravg_t = np.zeros(shape = ((endcalc // tp),2*Lx))
    count = 0
    Maxtemp = 0
    Maxind = 0
    for count, i in enumerate(range(0, endcalc, tp)):
        #print(i)
        
        #N = 1, No Fission
        if d == 4:
            kb_mito = 1E-19
            fis = 0
            fus = 0
            kfis = 0
            kfus = 0
            mitopoly = 0 #Polymeric mitochondria (0 spheres ; 1 chains)
            polylen = 1
            fus_cut = 0
            feed_dt = feed_dt0*polylen
            dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
            
        #N = 5, No Fission
        if d == 0:
            kb_mito = 1E-21
            fis = 0
            fus = 0
            kfis = 0
            kfus = 0
            mitopoly = 1 #Polymeric mitochondria (0 spheres ; 1 chains)
            polylen = 5
            fus_cut = 0
            feed_dt = feed_dt0*polylen
            dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
        
        #N = 5, + Fission (.1s^{1]})
        if d == 1:
            kb_mito = 1E-21
            fis = 1
            fus = 0
            kfis = .1
            kfus = 0
            mitopoly = 1 #Polymeric mitochondria (0 spheres ; 1 chains)
            polylen = 5
            fus_cut = 0
            feed_dt = feed_dt0*polylen
            dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
            
        #N = 5, + Fission (1s^{1]})
        if d == 2:
            kb_mito = 1E-21
            fis = 1
            fus = 0
            kfis = 1
            kfus = 0
            mitopoly = 1 #Polymeric mitochondria (0 spheres ; 1 chains)
            polylen = 5
            fus_cut = 0
            feed_dt = feed_dt0*polylen
            dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
            
        #N = 5, + Fission (10s^{1]})
        if d == 3:
            kb_mito = 1E-21
            fis = 1
            fus = 0
            kfis = 10
            kfus = 0
            mitopoly = 1 #Polymeric mitochondria (0 spheres ; 1 chains)
            polylen = 5
            fus_cut = 0
            feed_dt = feed_dt0*polylen
            dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
                
        data = np.load('./../../Trajectories/Revision_Simulations/soft_mito_deform/'+dirparams+f'/run_{runnum}/time_'+str(i)+'.npz')

        pos = data['positions']
            
        Ravg = np.zeros(2*Lx)
            
        for j in range(0,Lx):
            count2 = 0
            for k in range(j,N*Lx,2*Lx):
                count2 += 1
                Ravg[j] += np.sqrt(pos[k][1]**2.+pos[k][2]**2.)
            Ravg[j] = Ravg[j]/count2
                
        for j in range(Lx,2*Lx):
            count2 = 0
            for k in range(j,N*Lx,2*Lx):
                count2 += 1
                Ravg[j] += np.sqrt(pos[k][1]**2.+pos[k][2]**2.)
            Ravg[j] = Ravg[j]/count2
            
        x1 = np.linspace(0,(Lx-1)*l0,Lx)
        x2 = np.linspace(l0/2.,l0/2.+(Lx-1)*l0,Lx)
        x = np.concatenate((x1,x2))    
                
        if np.max(Ravg) > Maxtemp:
            Maxtemp = np.max(Ravg)
            Maxind = i 
                
        Ravg_t[count,:] = Ravg
        
    return Ravg_t, x
    
#Calculates deformations in the interval of 2.5 seconds
endcalc = 8000
tp = 500

#Computes radial deformation for the N = 5 static case
d = 0
Ravg_mast = np.zeros(shape = (runnum,endcalc // tp,2*Lx))
for j in range(0,runnum):
    Ravg_t,x = calc_deform(j,tp,Lx,d)
    Ravg_mast[j,:,:] = Ravg_t
Ravg_mast_avg0 = np.mean(Ravg_mast,axis = 0)
Ravg_mast_std0 = np.std(Ravg_mast,axis = 0)
sorted_indices = np.argsort(x)
x = x[sorted_indices]
Ravg_mast_avg0[2] = Ravg_mast_avg0[2][sorted_indices]
Ravg_mast_std0[2] = Ravg_mast_std0[2][sorted_indices]
Ravg_mast_avg0[4] = Ravg_mast_avg0[4][sorted_indices]
Ravg_mast_std0[4] = Ravg_mast_std0[4][sorted_indices]
Ravg_mast_avg0[5] = Ravg_mast_avg0[5][sorted_indices]
Ravg_mast_std0[5] = Ravg_mast_std0[5][sorted_indices]
Ravg_mast_avg0[6] = Ravg_mast_avg0[6][sorted_indices]
Ravg_mast_std0[6] = Ravg_mast_std0[6][sorted_indices]
Ravg_mast_avg0[8] = Ravg_mast_avg0[8][sorted_indices]
Ravg_mast_std0[8] = Ravg_mast_std0[8][sorted_indices]
Ravg_mast_avg0[10] = Ravg_mast_avg0[10][sorted_indices]
Ravg_mast_std0[10] = Ravg_mast_std0[10][sorted_indices]
    
#Plots deformation profile for the N = 5 static case
'''
cmap = mpl.colormaps['Purples']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
plt.figure(figsize=(8, 6))
fs = 20
plt.plot(x, Ravg_mast_avg0[2],color = colors_use[0],label = r'Time = 5s ($N_{chain} = 1$)')
plt.fill_between(x , Ravg_mast_avg0[2]-Ravg_mast_std0[2], Ravg_mast_avg0[2]+Ravg_mast_std0[2],color = colors_use[0],alpha = 0.2)    
plt.plot(x, Ravg_mast_avg0[5],color = colors_use[1],label = r'Time = 12.5s ($N_{chain} = 1$)')
plt.fill_between(x , Ravg_mast_avg0[5]-Ravg_mast_std0[5], Ravg_mast_avg0[5]+Ravg_mast_std0[5],color = colors_use[1],alpha = 0.2) 
plt.plot(x, Ravg_mast_avg0[8],color = colors_use[2],label = r'Time = 20s ($N_{chain} = 1$')
plt.fill_between(x , Ravg_mast_avg0[8]-Ravg_mast_std0[8], Ravg_mast_avg0[8]+Ravg_mast_std0[8],color = colors_use[2],alpha = 0.2) 
'''

#Computes radial deformation for the N = 5 slow fission case
d = 1
Ravg_mast = np.zeros(shape = (runnum,endcalc // tp,2*Lx))
for j in range(0,runnum):
    Ravg_t,x = calc_deform(j,tp,Lx,d)
    Ravg_mast[j,:,:] = Ravg_t
Ravg_mast_avg1 = np.mean(Ravg_mast,axis = 0)
Ravg_mast_std1 = np.std(Ravg_mast,axis = 0)
sorted_indices = np.argsort(x)
x = x[sorted_indices]
Ravg_mast_avg1[2] = Ravg_mast_avg1[2][sorted_indices]
Ravg_mast_std1[2] = Ravg_mast_std1[2][sorted_indices]
Ravg_mast_avg1[4] = Ravg_mast_avg1[4][sorted_indices]
Ravg_mast_std1[4] = Ravg_mast_std1[4][sorted_indices]
Ravg_mast_avg1[5] = Ravg_mast_avg1[5][sorted_indices]
Ravg_mast_std1[5] = Ravg_mast_std1[5][sorted_indices]
Ravg_mast_avg1[6] = Ravg_mast_avg1[6][sorted_indices]
Ravg_mast_std1[6] = Ravg_mast_std1[6][sorted_indices]
Ravg_mast_avg1[8] = Ravg_mast_avg1[8][sorted_indices]
Ravg_mast_std1[8] = Ravg_mast_std1[8][sorted_indices]
Ravg_mast_avg1[10] = Ravg_mast_avg1[10][sorted_indices]
Ravg_mast_std1[10] = Ravg_mast_std1[10][sorted_indices]

#Plots deformation profile for the N = 5 slow fission case
'''
cmap = mpl.colormaps['Blues']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]]
fs = 20
plt.plot(x, Ravg_mast_avg1[2],color = colors_use[0],label = r'Time = 5s ($N_{chain} = 5$)')
plt.fill_between(x , Ravg_mast_avg1[2]-Ravg_mast_std1[2], Ravg_mast_avg1[2]+Ravg_mast_std1[2],color = colors_use[0],alpha = 0.2)    
plt.plot(x, Ravg_mast_avg1[5],color = colors_use[1],label = r'Time = 12.5s ($N_{chain} = 5$)')
plt.fill_between(x , Ravg_mast_avg1[5]-Ravg_mast_std1[5], Ravg_mast_avg1[5]+Ravg_mast_std1[5],color = colors_use[1],alpha = 0.2) 
plt.plot(x, Ravg_mast_avg1[8],color = colors_use[2],label = r'Time = 20s ($N_{chain} = 5$)')
plt.fill_between(x , Ravg_mast_avg1[8]-Ravg_mast_std1[8], Ravg_mast_avg1[8]+Ravg_mast_std1[8],color = colors_use[2],alpha = 0.2) 
'''
    
#Computes radial deformation for the N = 5 intermediate fission case
d = 2
for j in range(0,runnum):
    Ravg_t,x = calc_deform(j,tp,Lx,d)
    Ravg_mast[j,:,:] = Ravg_t
Ravg_mast_avg2 = np.mean(Ravg_mast,axis = 0)
Ravg_mast_std2 = np.std(Ravg_mast,axis = 0)
sorted_indices = np.argsort(x)
x = x[sorted_indices]
Ravg_mast_avg2[2] = Ravg_mast_avg2[2][sorted_indices]
Ravg_mast_std2[2] = Ravg_mast_std2[2][sorted_indices]
Ravg_mast_avg2[4] = Ravg_mast_avg2[4][sorted_indices]
Ravg_mast_std2[4] = Ravg_mast_std2[4][sorted_indices]
Ravg_mast_avg2[5] = Ravg_mast_avg2[5][sorted_indices]
Ravg_mast_std2[5] = Ravg_mast_std2[5][sorted_indices]
Ravg_mast_avg2[6] = Ravg_mast_avg2[6][sorted_indices]
Ravg_mast_std2[6] = Ravg_mast_std2[6][sorted_indices]
Ravg_mast_avg2[8] = Ravg_mast_avg2[8][sorted_indices]
Ravg_mast_std2[8] = Ravg_mast_std2[8][sorted_indices]
Ravg_mast_avg2[10] = Ravg_mast_avg2[10][sorted_indices]
Ravg_mast_std2[10] = Ravg_mast_std2[10][sorted_indices]

#Plots deformation profile for the N = 5 intermediate fission case
'''
cmap = mpl.colormaps['Greens']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[33],colors[66],colors[99]] 
fs = 20
plt.plot(x, Ravg_mast_avg2[2],color = colors_use[0],label = r'Time = 5s ($N_{chain} = 5, k_{fission} = .1s^{-1}$)')
plt.fill_between(x , Ravg_mast_avg2[2]-Ravg_mast_std2[2], Ravg_mast_avg2[2]+Ravg_mast_std2[2],color = colors_use[0],alpha = 0.2)    
plt.plot(x, Ravg_mast_avg2[5],color = colors_use[1],label = r'Time = 12.5s ($N_{chain} = 5, k_{fission} = .1s^{-1}$)')
plt.fill_between(x , Ravg_mast_avg2[5]-Ravg_mast_std2[5], Ravg_mast_avg2[5]+Ravg_mast_std2[5],color = colors_use[1],alpha = 0.2) 
plt.plot(x, Ravg_mast_avg2[8],color = colors_use[2],label = r'Time = 20s ($N_{chain} = 5, k_{fission} = .1s^{-1}$)')
plt.fill_between(x , Ravg_mast_avg2[8]-Ravg_mast_std2[8], Ravg_mast_avg2[8]+Ravg_mast_std2[8],color = colors_use[2],alpha = 0.2)    
'''

#Computes radial deformation for the N = 5 fast fission case
d = 3
for j in range(0,runnum):
    Ravg_t,x = calc_deform(j,tp,Lx,d)
    Ravg_mast[j,:,:] = Ravg_t
Ravg_mast_avg3 = np.mean(Ravg_mast,axis = 0)
Ravg_mast_std3 = np.std(Ravg_mast,axis = 0) 
sorted_indices = np.argsort(x)
x = x[sorted_indices]
Ravg_mast_avg3[2] = Ravg_mast_avg3[2][sorted_indices]
Ravg_mast_std3[2] = Ravg_mast_std3[2][sorted_indices]
Ravg_mast_avg3[4] = Ravg_mast_avg3[4][sorted_indices]
Ravg_mast_std3[4] = Ravg_mast_std3[4][sorted_indices]
Ravg_mast_avg3[5] = Ravg_mast_avg3[5][sorted_indices]
Ravg_mast_std3[5] = Ravg_mast_std3[5][sorted_indices]
Ravg_mast_avg3[6] = Ravg_mast_avg3[6][sorted_indices]
Ravg_mast_std3[6] = Ravg_mast_std3[6][sorted_indices]
Ravg_mast_avg3[8] = Ravg_mast_avg3[8][sorted_indices]
Ravg_mast_std3[8] = Ravg_mast_std3[8][sorted_indices]
Ravg_mast_avg3[10] = Ravg_mast_avg3[10][sorted_indices]
Ravg_mast_std3[10] = Ravg_mast_std3[10][sorted_indices]

#Computes radial deformation for the N = 1 static case
d = 4
for j in range(0,runnum):
    Ravg_t,x = calc_deform(j,tp,Lx,d)
    Ravg_mast[j,:,:] = Ravg_t
Ravg_mast_avg4 = np.mean(Ravg_mast,axis = 0)
Ravg_mast_std4 = np.std(Ravg_mast,axis = 0) 
sorted_indices = np.argsort(x)
x = x[sorted_indices]
Ravg_mast_avg4[2] = Ravg_mast_avg4[2][sorted_indices]
Ravg_mast_std4[2] = Ravg_mast_std4[2][sorted_indices]
Ravg_mast_avg4[4] = Ravg_mast_avg4[4][sorted_indices]
Ravg_mast_std4[4] = Ravg_mast_std4[4][sorted_indices]
Ravg_mast_avg4[5] = Ravg_mast_avg4[5][sorted_indices]
Ravg_mast_std4[5] = Ravg_mast_std4[5][sorted_indices]
Ravg_mast_avg4[6] = Ravg_mast_avg4[6][sorted_indices]
Ravg_mast_std4[6] = Ravg_mast_std4[6][sorted_indices]
Ravg_mast_avg4[8] = Ravg_mast_avg4[8][sorted_indices]
Ravg_mast_std4[8] = Ravg_mast_std4[8][sorted_indices]
Ravg_mast_avg4[10] = Ravg_mast_avg4[10][sorted_indices]
Ravg_mast_std4[10] = Ravg_mast_std4[10][sorted_indices]
    
'''
plt.xlabel(r'$x [\mu m]$',fontsize = fs)
plt.xticks([0,4,8],['0','2','4'],fontsize = fs)
plt.yticks(fontsize = fs)
plt.ylabel('Relative Radial Axonal Deformation '+r'$\frac{ \langle R(x) \rangle}{R_{0}}$',fontsize = fs)
plt.legend(fontsize=fs*.9)
plt.savefig('Radial_Deform_Trial_New_Fig_v1.svg',dpi = 400)
plt.clf()  
'''  

#Plots maximum deformation as a function of time
cmap = mpl.colormaps['PuBuGn']
disc = 100
colors = cmap(np.linspace(0, 1, disc))
colors_use = [colors[19],colors[39],colors[59],colors[79],colors[99]]

plt.figure(figsize=(8, 6))
fs = 20

ind_N5 = np.asarray([float(Ravg_mast_std0[2][np.where(Ravg_mast_avg0[2] == np.max(Ravg_mast_avg0[2]))]),float(Ravg_mast_std0[4][np.where(Ravg_mast_avg0[4] == np.max(Ravg_mast_avg0[4]))]),float(Ravg_mast_std0[6][np.where(Ravg_mast_avg0[6] == np.max(Ravg_mast_avg0[6]))]),float(Ravg_mast_std0[8][np.where(Ravg_mast_avg0[8] == np.max(Ravg_mast_avg0[8]))]),float(Ravg_mast_std0[10][np.where(Ravg_mast_avg0[10] == np.max(Ravg_mast_avg0[10]))])])

ind_fisp1 = np.asarray([float(Ravg_mast_std1[2][np.where(Ravg_mast_avg1[2] == np.max(Ravg_mast_avg1[2]))]),float(Ravg_mast_std1[4][np.where(Ravg_mast_avg1[4] == np.max(Ravg_mast_avg1[4]))]),float(Ravg_mast_std1[6][np.where(Ravg_mast_avg1[6] == np.max(Ravg_mast_avg1[6]))]),float(Ravg_mast_std1[8][np.where(Ravg_mast_avg1[8] == np.max(Ravg_mast_avg1[8]))]),float(Ravg_mast_std1[10][np.where(Ravg_mast_avg1[10] == np.max(Ravg_mast_avg1[10]))])])

ind_fis1 = np.asarray([float(Ravg_mast_std2[2][np.where(Ravg_mast_avg2[2] == np.max(Ravg_mast_avg2[2]))]),float(Ravg_mast_std1[4][np.where(Ravg_mast_avg1[4] == np.max(Ravg_mast_avg1[4]))]),float(Ravg_mast_std1[6][np.where(Ravg_mast_avg1[6] == np.max(Ravg_mast_avg1[6]))]),float(Ravg_mast_std1[8][np.where(Ravg_mast_avg1[8] == np.max(Ravg_mast_avg1[8]))]),float(Ravg_mast_std1[10][np.where(Ravg_mast_avg1[10] == np.max(Ravg_mast_avg1[10]))])])

ind_fis10 = np.asarray([float(Ravg_mast_std3[2][np.where(Ravg_mast_avg3[2] == np.max(Ravg_mast_avg3[2]))]),float(Ravg_mast_std3[4][np.where(Ravg_mast_avg3[4] == np.max(Ravg_mast_avg3[4]))]),float(Ravg_mast_std3[6][np.where(Ravg_mast_avg3[6] == np.max(Ravg_mast_avg3[6]))]),float(Ravg_mast_std3[8][np.where(Ravg_mast_avg3[8] == np.max(Ravg_mast_avg3[8]))]),float(Ravg_mast_std3[10][np.where(Ravg_mast_avg3[10] == np.max(Ravg_mast_avg3[10]))])])

ind_N1 = np.asarray([float(Ravg_mast_std4[2][np.where(Ravg_mast_avg4[2] == np.max(Ravg_mast_avg4[2]))]),float(Ravg_mast_std4[4][np.where(Ravg_mast_avg4[4] == np.max(Ravg_mast_avg4[4]))]),float(Ravg_mast_std4[6][np.where(Ravg_mast_avg4[6] == np.max(Ravg_mast_avg4[6]))]),float(Ravg_mast_std4[8][np.where(Ravg_mast_avg4[8] == np.max(Ravg_mast_avg4[8]))]),float(Ravg_mast_std4[10][np.where(Ravg_mast_avg4[10] == np.max(Ravg_mast_avg4[10]))])])
    
plt.figure(figsize=(8, 6))
time = [3,6,9,12,15]
plt.bar(np.asarray(time) - 1, [np.max(Ravg_mast_avg0[2]),np.max(Ravg_mast_avg0[4]),np.max(Ravg_mast_avg0[6]),np.max(Ravg_mast_avg0[8]),np.max(Ravg_mast_avg0[10])],yerr = ind_N5,width=0.5, capsize=8,color=colors_use[0],label=r'Mitochondrial Chains ($N_{chain} = 5$)')
plt.bar(np.asarray(time) - .5, [np.max(Ravg_mast_avg1[2]),np.max(Ravg_mast_avg1[4]),np.max(Ravg_mast_avg1[6]),np.max(Ravg_mast_avg1[8]),np.max(Ravg_mast_avg1[10])],yerr = ind_fisp1,width=0.5, capsize=8,color=colors_use[1],label=r'Slow Fission ($N_{chain} = 5, k_{fission} = .1s^{-1}$)')
plt.bar(np.asarray(time), [np.max(Ravg_mast_avg2[2]),np.max(Ravg_mast_avg2[4]),np.max(Ravg_mast_avg2[6]),np.max(Ravg_mast_avg2[8]),np.max(Ravg_mast_avg2[10])],yerr = ind_fis1,width=0.5, capsize=8,color=colors_use[2],label=r'Intermediate Fission ($N_{chain} = 5, k_{fission} = 1s^{-1}$)')
plt.bar(np.asarray(time) + .5, [np.max(Ravg_mast_avg3[2]),np.max(Ravg_mast_avg3[4]),np.max(Ravg_mast_avg3[6]),np.max(Ravg_mast_avg3[8]),np.max(Ravg_mast_avg3[10])],yerr = ind_fis10,width=0.5, capsize=8,color=colors_use[3],label=r'Fast Fission ($N_{chain} = 5, k_{fission} = 10s^{-1}$)')
plt.bar(np.asarray(time) + 1, [np.max(Ravg_mast_avg4[2]),np.max(Ravg_mast_avg4[4]),np.max(Ravg_mast_avg4[6]),np.max(Ravg_mast_avg4[8]),np.max(Ravg_mast_avg4[10])],yerr = ind_N1,width=0.5, capsize=8,color=colors_use[4],label=r'Fragmented Mitochondria ($N_{chain} = 1$)')
plt.xticks([3,6,9,12,15],['5s','10s','15s','20s','25s'],fontsize = fs)
plt.ylabel('Max Radial Axon Deformation '+r'$\left( \langle \frac{R(x)_{max}}{R_{0}} \rangle \right)$',fontsize = fs)
plt.xlabel('Time [s]',fontsize = fs)
plt.legend(fontsize=fs*.9)
plt.ylim(1,1.7)
plt.tight_layout()
plt.savefig('Fig6_b_revision.svg',dpi = 400)
plt.clf() 
    