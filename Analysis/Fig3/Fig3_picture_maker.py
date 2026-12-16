import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import numba as nb

#Initialize figure and axes
#fig = plt.figure(figsize=(8,6))
#ax = fig.add_subplot(111, projection='3d')

'''
#These are the parameters corresponding to the run we want to generate movies for
gamma = 1. #Friction coefficient
R = 1 #Radius of the axon
#N = 20 #Discretization - number of nodes to complete a full rotation about the cylinder (angular nodes)
N = 96
dtheta = 2*np.pi/N #Angle discretization 
Lx = 51 #Number of nodes along the length of the cylinder
per = 5 #Spacing of actin rings
l0 = 2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.) #initial distances between nodes in triangular mesh
kb = 1. #Membrane bending modulus 
ks = 1. #Spectrin spring constant
ka = 1. #Actin spring constant
km = 1. #Area Elasticity modulus
Ainit = 4*np.tan(np.pi/6.)*(R*np.sin(dtheta/2.))**2. #Calculates initial area for area elasticity
runnum = 4
'''
'''
gamma = 1. #Friction coefficient
R = 1 #Radius of the axon
#N = 20 #Discretization - number of nodes to complete a full rotation about the cylinder (angular nodes)
N = 96
dtheta = 2*np.pi/N #Angle discretization 
Lx = 51 #Number of nodes along the length of the cylinder
per = 5 #Spacing of actin rings
l0 = 2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.) #initial distances between nodes in triangular mesh
l0_a = 1. #Rest length of actin rings
kb = .001 #Membrane bending modulus 
ks = 1. #Spectrin spring constant
ka = 100. #Actin spring constant
km = .01 #Area Elasticity modulus
mito_size = .5 #Diameter of mitochondria
kw = .05 #WCA energy coefficient
k_mito = 500. #Mito-mito steric spring constant
v0 = 50. #Self propulsion velocity
Ainit = 4*np.tan(np.pi/6.)*(R*np.sin(dtheta/2.))**2. #Calculates initial area for area elasticity
mitogen = 1 #number of timesteps to generate new mitochondria
savefreq = 10 #Save frequency
dt = .001 #timestep
T = .1 #number of timesteps
mito_on = 1
runnum = 4
'''
'''
#Define model parameters by hand
#From literature search
gamma_a = 1E0 #Friction coefficient of axon [Pa.s]
gamma_m = 1E0 #Friction coefficient of mitochondria (10.61/mito_size) [Pa.s]
R = 1. #Radius of the axon [su = .5 micron]
#N = 20 #Discretization - number of nodes to complete a full rotation about the cylinder (angular nodes)
N = 96
dtheta = 2*np.pi/N #Angle discretization 
#Lx = 51 #Number of nodes along the length of the cylinder (51 ~ 2 micron)
Lx = 101
#Lx = 11
per = 5 #Spacing of actin rings
l0 = 2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.) #initial distances between nodes in triangular mesh [su]
l0_a = 1 #Rest length of actin rings [su]
#l0_a = .6 #Rest length of actin rings [su]
kb = 1E-19 #Membrane bending modulus [J]
#kb_mito = 1E-15
#kb = 1E-15 #Membrane bending modulus 
ks = 2.06E-4 #Spectrin spring constant [N/m]
#ks_mito = 1
#ka = .26E2 #Actin spring constant [N/m]
ka = .26 #Actin spring constant [N/m]
#km = .01 #Area Elasticity modulus
#km = .2 #Area Elasticity modulus [N/m]
#km = 0 #Area Elasticity modulus [J]
km = 1E-15 #Area Elasticity modulus [J]
kt = .1 #Surface Tension coefficient [N/m]
#kt = .01 #Surface Tension coefficient [N/m]
mito_size = .5 #Diameter of mitochondria [su]
Nmito = 200
kw = 5E-15 #WCA energy coefficient (fit) [J]
#kw = 2E-14 #WCA energy coefficient (fit) [J]
k_mito = 5 #Mito-mito steric spring constant (fit) [N/m]
k_osm = 1E6 #Osmotic Pressure Coefficient [N/m^2]
VT = 3. #Target Volume as a factor of initial volume for osmotic pressure
v0 = .5E-6 #Self propulsion velocity [m/s]
Ainit = 4*np.tan(np.pi/6.)*(R*np.sin(dtheta/2.))**2. #Calculates initial area for area elasticity [su^2]
#mitogen = 10 #number of timesteps to generate new mitochondria
feed_dt = 1
savefreq = 10 #Save frequency
#dt = 1E8 #timestep [*.5s]
#T = 1E10 #number of timesteps
#dt = 1E-2 #timestep [s]
dt = 5E-3 #timestep [s]
#T = 10 #number of timesteps
#T = 2E1 #number of timesteps
T = 4E1 #number of timesteps
mito_on = 1
mem_def = 0
#sendtil = .2
runnum = 0
mitopoly = 0
polylen = 0
'''

#Define model parameters by hand
gamma_a = 1 #Friction coefficient of axon [Pa.s]
gamma_m = 1 #Friction coefficient of mitochondria (10.61/mito_size) [Pa.s]
R = 1 #Radius of the axon [su = .5 micron]
#N = 20 #Discretization - number of nodes to complete a full rotation about the cylinder (angular nodes)
N = 96
dtheta = 2*np.pi/N #Angle discretization 
#Lx = 51 #Number of nodes along the length of the cylinder (51 ~ 2 micron)
Lx = 101
#Lx = 11
per = 5 #Spacing of actin rings
l0 = 2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.) #initial distances between nodes in triangular mesh [su]
l0_a = 1 #Rest length of actin rings [su]
#l0_a = .6 #Rest length of actin rings [su]
kb = 5E-19 #Membrane bending modulus [J]
kb_mito = 1E-19 #Mitochondrial bending modulus [J]
#kb = 1E-15 #Membrane bending modulus 
ks = 2.06E-4 #Spectrin spring constant [N/m]
ks_mito = 100 #Mitochondrial stretching modulus [N/m]
#ka = .26E2 #Actin spring constant [N/m]
ka = .26 #Actin spring constant [N/m]
#km = .01 #Area Elasticity modulus
#km = .2 #Area Elasticity modulus [N/m]
km = 1E-15 #Area Elasticity modulus [J]
kt = 0 #Surface Tension coefficient [N/m]
mito_size = .5 #Diameter of mitochondria [su]
kw = 5E-15 #WCA energy coefficient (fit) [J]
#kw = 2E-14 #WCA energy coefficient (fit) [J]
k_mito = 40 #Mito-mito steric spring constant (fit) [N/m]
#k_osm = 1E6 #Osmotic Pressure Coefficient [N/m^2]
#VT = 3. #Target Volume as a factor of initial volume for osmotic pressure
v0 = .5E-6 #Self propulsion velocity [m/s]
Ainit = 4*np.tan(np.pi/6.)*(R*np.sin(dtheta/2.))**2. #Calculates initial area for area elasticity [su^2]
#mitogen = int(sys.argv[17]) #number of timesteps to generate new mitochondria
#Nmito = 200
den = 0.9
savefreq = 10 #Save frequency
feed_dt0 = 10 #The number of timesteps in between trying to introduce a new mitochondria
#dt = 1E8 #timestep [*.5s]
#T = 1E10 #number of timesteps
#dt = 1E-2 #timestep [s]
dt = 5E-3 #timestep [s]
#T = 10 #number of timesteps
T = 40 #Total simulation time [s]
#T = 1E-1 #Total simulation time [s]
#T = 20 #Total simulation time [s]
mito_on = 1 #Include mitochondria? (0 no ; 1 yes)
mem_def = 0 #Deformable membrane? (0 no ; 1 yes)
mitopoly = 1 #Polymeric mitochondria (0 spheres ; 1 chains)
polylen = 5 #Number of beads in a mito chain
fis = 0 #Include mitochondrial fission? (0 no ; 1 yes)
kfis = 0 #Mochondrial fission rate [s^{-1}]
fus = 0 #Include mitochondrial fusion? (0 no ; 1 yes)
kfus = 0 #Mitochondrial fusion rate [s^{-1}]
fus_cut = 0 #Cutoff distance for mitochondrial fusion
runnum = 2

l0 = 2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.) #initial distances between nodes in triangular mesh
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
feed_dt = feed_dt0*polylen

#dirparams = 'R_%d_N_%d_dtheta_%.2f_Lx_%d_per_%d_kb_%.2f_ks_%.2f_ka_%.2f_km_%.2f_%d'%(R,N,dtheta,Lx,per,kb,ks,ka,km,runnum)
#dirparams = 'R_%d_N_%d_dtheta_%.2f_Lx_%d_per_%d_kb_%.2f_ks_%.2f_ka_%.2f_km_%.2f'%(R,N,dtheta,Lx,per,kb,ks,ka,km)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2f_ks_%.2f_ka_%.2f_km_%.2f_mito_size_%.2f_kw_%.2f_k_mito_%.2f_v0_%.2f_gamma_%.2f_mitogen_%d_savefreq_%d_dt_%.2f_T_%.2f_mito_on_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,mito_size,kw,k_mito,v0,gamma,mitogen,savefreq,dt,T,mito_on)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2f_ks_%.2f_ka_%.2f_km_%.2f_mito_size_%.2f_kw_%.2f_k_mito_%.2f_v0_%.2f_gamma_%.2f_mitogen_%d_savefreq_%d_dt_%.2f_T_%.2f_mito_on_%d_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,mito_size,kw,k_mito,v0,gamma,mitogen,savefreq,dt,T,mito_on,runnum)

#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2f_ks_%.2f_ka_%.2f_km_%.2f_kt_%.2f_mito_size_%.2f_kw_%.2f_k_mito_%.2f_v0_%.2f_gamma_a_%.2f_gamma_m_%.2f_mitogen_%d_savefreq_%d_dt_%.2f_T_%.2f_mito_on_%d_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,mitogen,savefreq,dt,T,mito_on,runnum)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2f_ks_%.2f_ka_%.2f_km_%.2f_kt_%.2f_mito_size_%.2f_kw_%.2f_k_mito_%.2f_v0_%.2f_gamma_a_%.2f_gamma_m_%.2f_mitogen_%d_savefreq_%d_dt_%.2f_T_%.2f_mito_on_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,mitogen,savefreq,dt,T,mito_on)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2f_ks_%.2f_ka_%.2f_km_%.2f_kt_%.2f_mito_size_%.2f_kw_%.2f_k_mito_%.2f_v0_%.2f_gamma_a_%.2f_gamma_m_%.2f_mitogen_%d_savefreq_%d_dt_%.2f_T_%.2f_mito_on_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,mitogen,savefreq,dt,T,mito_on)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2f_ks_%.2f_ka_%.2f_km_%.2f_kt_%.2f_mito_size_%.2f_kw_%.3e_k_mito_%.2f_v0_%.2f_gamma_a_%.2f_gamma_m_%.2f_mitogen_%d_savefreq_%d_dt_%.2f_T_%.2f_mito_on_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,mitogen,savefreq,dt,T,mito_on)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_ks_%.4f_ka_%.2f_km_%.3e_kt_%.2f_mito_size_%.2f_kw_%.3e_k_mito_%.2f_v0_%.3e_gamma_a_%.3e_gamma_m_%.3e_mitogen_%d_savefreq_%d_dt_%.3e_T_%.2f_mito_on_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,mitogen,savefreq,dt,T,mito_on)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_ks_%.4f_ka_%.2f_km_%.3e_kt_%.2f_mito_size_%.2f_kw_%.3e_k_mito_%.2f_v0_%.3e_gamma_a_%.3e_gamma_m_%.3e_mitogen_%d_savefreq_%d_dt_%.3e_T_%.2f_mito_on_%d_mem_def_%d_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,mitogen,savefreq,dt,T,mito_on,mem_def,runnum)

#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_ks_%.4f_ka_%.2f_km_%.3e_kt_%.2f_mito_size_%.2f_kw_%.3e_k_mito_%.2f_v0_%.3e_gamma_a_%.3e_gamma_m_%.3e_Nmito_%d_savefreq_%d_dt_%.3e_T_%.2f_mito_on_%d_mem_def_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,dt,T,mito_on,mem_def)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_ks_%.4f_ka_%.2f_km_%.3e_kt_%.2f_mitosize_%.2f_kw_%.3e_kmito_%.2f_v0_%.3e_ga_%.3e_gm_%.3e_Nmito_%d_savefreq_%d_fdt_%d_dt_%.3e_T_%.2f_mito_on_%d_mem_def_%d_mp_%d_pl_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_kbm%.3e_ks_%.4f_ksm%d_ka_%.2f_km_%.3e_kt_%.2f_ms_%.2f_kw_%.3e_kmito_%.2f_v0_%.3e_ga_%.3e_gm_%.3e_Nmito_%d_sf_%d_fdt_%d_dt_%.3e_T_%.2f_mito_on_%d_mem_def_%d_mp_%d_pl_%d'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_kbm%.3e_ks_%.4f_ksm%d_ka_%.2f_km_%.3e_kt_%.2f_ms_%.2f_kw_%.3e_kmito_%.2f_v0_%.3e_ga_%.3e_gm_%.3e_Nmito_%d_sf_%d_fdt_%d_dt_%.3e_T_%.2f_mito_on_%d_mem_def_%d_mp_%d_pl_%d'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen)
#dirparams = 'R_%.3f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_kbm%.3e_ks_%.4f_ksm%d_ka_%.2f_km_%.3e_kt_%.2f_ms_%.2f_kw_%.3e_kmito_%.2f_v0_%.3e_ga_%.3e_gm_%.3e_Nmito_%d_sf_%d_fdt_%d_dt_%.3e_T_%.2f_mito_on_%d_mem_def_%d_mp_%d_pl_%d'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_ks_%.4f_ka_%.2f_km_%.3e_kt_%.2f_mitosize_%.2f_kw_%.3e_kmito_%.2f_v0_%.3e_ga_%.3e_gm_%.3e_Nmito_%d_savefreq_%d_fdt_%d_dt_%.3e_T_%.2f_mito_on_%d_mem_def_%d_mp_%d_pl_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen)
#dirparams = 'R_%.3f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2e_kbm%.2e_ks_%.4f_ksm%d_ka_%.2f_km_%.2e_kt_%.2f_ms_%.2f_kw_%.2e_kmito_%.2f_v0_%.2e_ga_%.2e_gm_%.2e_Nmito_%d_sf_%d_fdt_%d_dt_%.2e_T_%.2f_mo_%d_md_%d_mp_%d_pl_%d'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen)
#dirparams = 'R_%.3f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2e_kbm%.2e_ks_%.4f_ksm%d_ka_%.2f_km_%.2e_kt_%.2f_ms_%.2f_kw_%.2e_kmito_%.2f_v0_%.2e_ga_%.2e_gm_%.2e_Nmito_%d_sf_%d_fdt_%d_dt_%.2e_T_%.2f_mo_%d_md_%d_mp_%d_pl_%d_fis_%d_kf_%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis)
#dirparams = 'R%.3f_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
#dirparams = 'R_%.2f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.3e_ks_%.4f_ka_%.2f_km_%.3e_kt_%.2f_mitosize_%.2f_kw_%.3e_kmito_%.2f_v0_%.3e_ga_%.3e_gm_%.3e_Nmito_%d_savefreq_%d_fdt_%d_dt_%.3e_T_%.2f_mito_on_%d_mem_def_%d_mp_%d_pl_%d'%(R,N,Lx,per,l0_a,kb,ks,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen)
#dirparams = 'R%.3f_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
#dirparams = 'R%.3f_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kto%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nm%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.1e_fus%d_kfus%.1e_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)


#dirparams = 'R%.3f_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt0,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)

if os.path.exists('Pictures/'+dirparams) == False:
    os.makedirs('Pictures/'+dirparams)
#if os.path.exists('Pictures/Fusion_Trial') == False:
#    os.makedirs('Pictures/Fusion_Trial')

'''
#Loop over frames
for i in range(0,100,100):
    data = np.load('./Trajectories/'+dirparams+'/time_'+str(i)+'.npz')
    pos = data['positions']
    fb = data['fb']
    fs = data['fs']
    fa = data['fa']
    fm = data['fm']
    adj = data['adj']
    adja = data['adja']
    
    ax.scatter3D(pos[:,0],pos[:,1],pos[:,2])
    ax.quiver(pos[:,0],pos[:,1],pos[:,2],fb[:,0],fb[:,1],fb[:,2],length = 0.2,color = 'green')
    ax.quiver(pos[:,0],pos[:,1],pos[:,2],fs[:,0],fs[:,1],fs[:,2],length = 0.2,color = 'red')
    ax.quiver(pos[:,0],pos[:,1],pos[:,2],fa[:,0],fa[:,1],fa[:,2],length = 0.2,color = 'orange')
    ax.quiver(pos[:,0],pos[:,1],pos[:,2],fm[:,0],fm[:,1],fm[:,2],length = 0.2,color = 'purple')
    for j in range(len(pos)):
        for k in range(len(pos)):
            if adj[j][k] == 1 and j != k:
                ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'blue',alpha = 0.25)
            if adja[j][k] == 1 and j != k:
                ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'magenta',alpha = .75)
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim([0,Lx*l0])
    ax.set_ylim([-R,R])
    ax.set_zlim([-R,R])
    
    plt.show()
    
    #fig.savefig('./Pictures/'+dirparams+'/time_'+str(i)+'.png')
    
    #plt.cla()
'''    
    
#Loop over frames
#for i in range(99,100):
#@nb.jit(nopython=True)
frame1 = 600
frame2 = 1000
frame3 = 1400
#frame = 8000
frame = 1000
#frames = [400,800,1200]
frames = [600,1000,1400,1800,2200,2600,3000]
#frames = [1000,2000,3000,4000,5000,6000,7000]
def plot_axon(T,dt,savefreq,mito_on,q):
    #frame = 1600
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    if os.path.exists('Pictures/'+dirparams) == False:
        os.makedirs('Pictures/'+dirparams)
    #ax.set_aspect('equal', adjustable='box')
    #ax.set_xlim([0,Lx*l0])
    #ax.set_ylim([-R,R])
    #ax.set_zlim([-R,R])
    #for i in range(0,int(T/dt),savefreq):
    #for i in range(0,frame3,savefreq):
    #for i in range(0,frame,savefreq):
    
    #for i in range(0,frame,savefreq):
    for i in frames:
    
    #for i in (0,frame):
    #for i in frames:
    #for i in range(0,frame,savefreq*10):
    #for i in range (frame,frame+1):
    
    #for i in (frame1,frame2,frame3):
    
    #for i in (0,int(T/dt)-savefreq): #Just plots initial and final states
    #for i in range(10,11):
    
        #ax.set_aspect('equal', adjustable='box')
        #ax.set_aspect('equal')
        print(i)
        ax.set_xlim([0,Lx*l0])
        ax.set_ylim([-R,R])
        ax.set_zlim([-R,R])
        ax.set_aspect('equal')
        ax.axis('off')
        '''
        ax.set_xticks([0, 2, 4, 6, 8]) 
        #ax.set_xticks([0, 2, 4])  
        ax.set_yticks([-1, 0, 1])
        ax.set_zticks([-1, 0, 1])   
        ax.set_xticklabels(['0', '1', '2', '3', '4'])
        #ax.set_xticklabels(['0', '1', '2'])
        ax.set_yticklabels(['-0.5', '0', '0.5'])
        ax.set_zticklabels(['-0.5', '0', '0.5'])
        '''
        
        data = np.load('../../Trajectories/Fig3/'+dirparams+f'/run_{runnum}/time_'+str(i)+'.npz')
        #data = np.load('../../../../../scratch/pnoerr/Trajectories/'+dirparams+f'/run_{runnum}/time_'+str(i)+'.npz')
        
        #data = np.load('../../../../../scratch/pnoerr/Trajectories/Fusion_Trial/run_3/time_'+str(i)+'.npz')
        #data = np.load('Trajectories/'+dirparams+f'/run_{runnum}/time_'+str(i)+'.npz')
        pos = data['positions']
        if mito_on == 1:
            mito_a = data['mito_a']
            mito_r = data['mito_r']
        #fb = data['fb']
        #fs = data['fs']
        #fa = data['fa']
        #fm = data['fm']
        #ft = data['ft']
        #fosm = data['fosm']
        #ftot = np.sum(np.abs(fb)+np.abs(fs)+np.abs(fa)+np.abs(fm)+np.abs(ft)+np.abs(fosm))
        #ftot = np.sum(np.abs(fb)+np.abs(fs)+np.abs(fa)+np.abs(fm)+np.abs(ft))
        adj = data['adj']
        adja = data['adja']
        
        
        #print('mito_a')
        #print(mito_a)
        #print('mito_r')
        #print(mito_r)
        all_c_values = np.concatenate((mito_a[:,4], mito_r[:,4]))
        vmin = np.min(all_c_values)
        vmax = np.max(all_c_values)
        print(set(all_c_values))
        
        
        
        #ax.scatter3D(pos[:,0],pos[:,1],pos[:,2],s = .01*(R/1.),alpha = 0.25)
        
        #ax.scatter3D(pos[:,0],pos[:,1],pos[:,2],s = .01*(R/1.),alpha = 0.5,color = 'tan')
        
        #ax.scatter3D(pos[:,0],pos[:,1],pos[:,2],s = 1)
        #ax.scatter3D(mito_a[:,0],mito_a[:,1],mito_a[:,2],color='green',s = 90)
        #ax.scatter3D(mito_r[:,0],mito_r[:,1],mito_r[:,2],color='red',s=90)
        if mito_on == 1:
            #ax.scatter3D(mito_a[:,0],mito_a[:,1],mito_a[:,2],color='green',s = 400*(R/1.))
            #ax.scatter3D(mito_r[:,0],mito_r[:,1],mito_r[:,2],color='red',s=400*(R/1.))
            
            for j in range(0,len(mito_a)):
                if mito_a[j][4] == 40: #Was mito_a[j][4] == 10 for original manuscript
                    #ax.scatter3D(mito_a[j][0],mito_a[j][1],mito_a[j][2],c=mito_a[j][4],s = 400*(R/1.)*(mito_size/.5),vmin=vmin, vmax=vmax, cmap='viridis')
                    ax.scatter3D(mito_a[j][0],mito_a[j][1],mito_a[j][2],color='darkseagreen',edgecolors='black',s = 400*(R/1.)*(mito_size/.5),alpha=.5)
            
            #ax.scatter3D(mito_a[:,0],mito_a[:,1],mito_a[:,2],color='palegreen',s = 400*(R/1.)*(mito_size/.5))
            #ax.scatter3D(mito_r[:,0],mito_r[:,1],mito_r[:,2],color='plum',s=400*(R/1.)*(mito_size/.5))
            #ax.scatter3D(mito_a[:,0],mito_a[:,1],mito_a[:,2],color='darkseagreen',s = 400*(R/1.)*(mito_size/.5),alpha=.5)
            #ax.scatter3D(mito_r[:,0],mito_r[:,1],mito_r[:,2],color='thistle',s=400*(R/1.)*(mito_size/.5),alpha=.5)
            
            #ax.scatter3D(mito_a[:,0],mito_a[:,1],mito_a[:,2],c=mito_a[:,4],s = 400*(R/1.)*(mito_size/.5),vmin=vmin, vmax=vmax, cmap='viridis')
            #ax.scatter3D(mito_r[:,0],mito_r[:,1],mito_r[:,2],c=mito_r[:,4],s = 400*(R/1.)*(mito_size/.5),vmin=vmin, vmax=vmax, cmap='viridis')
            
            #print(mito_a[:,4])
            #print(mito_r[:,4])
            #print(mito_a)
        '''
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fb[:,0],fb[:,1],fb[:,2],length = 0.2,color = 'green')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fs[:,0],fs[:,1],fs[:,2],length = 0.2,color = 'red')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fa[:,0],fa[:,1],fa[:,2],length = 0.2,color = 'orange')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fm[:,0],fm[:,1],fm[:,2],length = 0.2,color = 'purple')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],ft[:,0],ft[:,1],ft[:,2],length = 0.2,color = 'violet')
        '''
        
        #ax.quiver(pos[:,0],pos[:,1],pos[:,2],fb[:,0],fb[:,1],fb[:,2],length = 200/ftot,color = 'green')
        #ax.quiver(pos[:,0],pos[:,1],pos[:,2],fs[:,0],fs[:,1],fs[:,2],length = 200/ftot,color = 'red')
        #ax.quiver(pos[:,0],pos[:,1],pos[:,2],fa[:,0],fa[:,1],fa[:,2],length = 200/ftot,color = 'orange')
        #ax.quiver(pos[:,0],pos[:,1],pos[:,2],fm[:,0],fm[:,1],fm[:,2],length = 200/ftot,color = 'purple')
        #ax.quiver(pos[:,0],pos[:,1],pos[:,2],ft[:,0],ft[:,1],ft[:,2],length = 200/ftot,color = 'violet')
        #ax.quiver(pos[:,0],pos[:,1],pos[:,2],fosm[:,0],fosm[:,1],fosm[:,2],length = 200/ftot,color = 'lime')
        
        '''
        SF = 200
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fb[:,0],fb[:,1],fb[:,2],length = SF/np.sum(np.abs(fb)), color = 'green')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fs[:,0],fs[:,1],fs[:,2],length = SF/np.sum(np.abs(fs)), color = 'red')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fa[:,0],fa[:,1],fa[:,2],length = SF/np.sum(np.abs(fa)), color = 'orange')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fm[:,0],fm[:,1],fm[:,2],length = SF/np.sum(np.abs(fm)), color = 'purple')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],ft[:,0],ft[:,1],ft[:,2],length = SF/np.sum(np.abs(ft)), color = 'violet')
        ax.quiver(pos[:,0],pos[:,1],pos[:,2],fosm[:,0],fosm[:,1],fosm[:,2],length = SF/np.sum(np.abs(fosm)), color = 'lime')
        '''
        '''
        for j in range(len(pos)):
            for k in range(len(pos)):
                if adj[j][k] == 1 and j != k:
                    #ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'blue',alpha = 0.25)
                    ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'bisque',alpha = 0.25)
                    #ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'blue',alpha = 0.1)
                if adja[j][k] == 1 and j != k:
                    #ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'magenta',alpha = .75)
                    #ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'magenta',alpha = .25)
                    ax.plot3D([pos[j][0],pos[k][0]],[pos[j][1],pos[k][1]],[pos[j][2],pos[k][2]],color = 'darkgoldenrod',alpha = .25)
        '''
        
        ax.set_xlabel(r'$X [\mu m]$')
        ax.set_ylabel(r'$Y [\mu m]$')
        ax.set_zlabel(r'$Z [\mu m]$')
        #ax.set_aspect('equal', adjustable='box')
        #ax.set_xlim([0,Lx*l0])
        #ax.set_ylim([-R,R])
        #ax.set_zlim([-R,R])
        #print(mito_a)
        
        #plt.show()
        
        #fig.savefig('./Pictures/'+dirparams+f'/run_{runnum}_time_forces_'+str(i)+'.png')
        
        #fig.savefig('./Pictures/'+dirparams+f'/run_{runnum}_time_forces_'+str(i)+'.png',dpi=400)
        
        #fig.savefig('./Pictures/Fusion_Trial/run_2_time_forces_'+str(i)+'.png')
        
        fig.savefig('./Pictures/'+dirparams+f'/{q}_{i}.png',dpi=400)
        fig.savefig('./Pictures/'+dirparams+f'/{q}_{i}.svg',dpi=400)
        #fig.savefig('Fig5_{m}.png',dpi=400)
        
        plt.cla()
        #plt.clf()
      
#for q in (1E-19,1E-20,1E-21):
for q in (1E-20,0):
    for m in frames:
        print(q)
        #dirparams = 'R_%.3f_N_%d_Lx_%d_per_%d_l0_a_%.2f_kb_%.2e_kbm%.2e_ks_%.4f_ksm%d_ka_%.2f_km_%.2e_kt_%.2f_ms_%.2f_kw_%.2e_kmito_%.2f_v0_%.2e_ga_%.2e_gm_%.2e_Nmito_%d_sf_%d_fdt_%d_dt_%.2e_T_%.2f_mo_%d_md_%d_mp_%d_pl_%d'%(R,N,Lx,per,l0_a,kb,q,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen)
        dirparams = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,q,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)

    
        if os.path.exists('Pictures/'+dirparams) == False:
            os.makedirs('Pictures/'+dirparams)
        
        plot_axon(T,dt,savefreq,mito_on,q)