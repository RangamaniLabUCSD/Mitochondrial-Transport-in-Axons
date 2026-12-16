#Import relevant libraries
import numpy as np
import os
import numba as nb
import random
import sys
import csv
import math

#Import forces from forces.py file
from forces import vec_dist
from forces import mag
from forces import make_adj
from forces import make_adja
from forces import make_tube
from forces import bending
from forces import mem_elastic
#from forces import surf_ten
from forces import stretching
from forces import WCA
from forces import mito_mito
from forces import mito_mito_poly
from forces import self_prop
from forces import calc_bending
from forces import prune_mito
from forces import prune_mito_poly
#from forces import CalcVol
#from forces import OsPress
from forces import mito_bend
from forces import mito_stretch
from forces import fission
#from forces import fusion
from forces import fusion_constrained
   
#Create Folder to store trajectories for the run
def create_incremented_directory(base_name):

    base_path = os.path.join('Trajectories', base_name)
    index = 0
    
    # Check if the base directory exists
    if not os.path.exists(base_path):
        os.makedirs(base_path)
    
    # Find the next available index
    while os.path.exists(f'{base_path}/run_{index}'):
        index += 1
        
    new_dir = f'run_{index}'
    os.makedirs(f'{base_path}/{new_dir}')
    
    return new_dir

'''
#Define model parameters by hand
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
feed_dt = 10 #Number of timesteps in between trying to introduce a new mitochondrial particle
dt = 5E-3 #timestep [s]
T = 40 #Total simulation time [s]
mito_on = 1 #Include mitochondria? (0 no ; 1 yes)
mem_def = 0 #Deformable membrane? (0 no ; 1 yes)
mitopoly = 1 #Polymeric mitochondria (0 spheres ; 1 chains)
polylen = 5 #Number of beads in a mito chain
fis = 1 #Include mitochondrial fission? (0 no ; 1 yes)
kfis = 1 #Mitochondrial fission rate [s^{-1}]
fus = 1 #Include mitochondrial fusion? (0 no ; 1 yes)
kfus = 1 #Mitochondrial fusion rate [s^{-1}]
fus_cut = 1.1 #Cutoff distance for mitochondrial fusion
'''

#Define model parameters from command line arguments (parameters.txt)
gamma_a = float(sys.argv[1]) #Friction coefficient of axon [Pa.s]
gamma_m = float(sys.argv[2]) #Friction coefficient of mitochondria [Pa.s]
R = float(sys.argv[3]) #Radius of the axon [su = .5 micron]
N = int(sys.argv[4]) #Discretization - number of nodes to complete a full rotation about the cylinder (angular nodes)
dtheta = 2*np.pi/N #Angle discretization 
Ainit = .5*np.sin(np.pi/3.)*(2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.))**2. #Calculates initial area for area elasticity
Lx = int(sys.argv[5]) #Number of nodes along the length of the cylinder (101 ~ 4 micron)
per = int(sys.argv[6]) #Number of membrane nodes in between actin rings
l0 = 2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.) #initial distances between nodes in triangular mesh [su]
l0_a = float(sys.argv[7]) #Factor by which to shrink or expand actin rings (0 < l0_a < 1 for contraction)
l0_a = 4*R*np.sin(dtheta/2.)*np.cos(dtheta/2.)*l0_a #Rest length of actin rings [su]
d0a = .5E-6 #Simulation unit in meters - used to non-dimensionalize forces
kb = float(sys.argv[8]) #Membrane bending modulus [J]
kb_mito = float(sys.argv[9]) #Mitochondrial bending modulus [N.m^{2}]
ks = float(sys.argv[10]) #Spectrin spring constant [N/m]
ks_mito = float(sys.argv[11]) #Mitochondrial stretching modulus [N/m]
ka = float(sys.argv[12]) #Actin spring constant [N/m]
km = float(sys.argv[13]) #Area Elasticity modulus [J]
kt = float(sys.argv[14]) #Surface Tension coefficient [N/m]
mito_size = float(sys.argv[15]) #Diameter of mitochondria [su]
kw = float(sys.argv[16]) #WCA energy coefficient [J]
k_mito = float(sys.argv[17]) #Mito-mito steric spring constant [N/m]
#k_osm = 1E6 #Osmotic Pressure Coefficient [N/m^2]
#VT = 3. #Target Volume as a factor of initial volume for osmotic pressure
v0 = float(sys.argv[18]) #Self propulsion velocity [m/s]
Ainit = 4*np.tan(np.pi/6.)*(R*np.sin(dtheta/2.))**2. #Calculates initial area for area elasticity [su^2]
den = float(sys.argv[19]) #Max density as a multiplicative factor of max volume fraction for HCP spheres in an arbitrary volume \phi_{max} ~ .741 
Nmito = int(den*(6*.74*(R**2.)*Lx*l0)/(mito_size**3.)) #Calculates max mito based on desired filling fraction
savefreq = int(sys.argv[20]) #Save frequency
feed_dt = int(sys.argv[21]) #Number of timesteps in between trying to introduce a new mitochondrial particle
dt = float(sys.argv[22]) #timestep [s]
T = float(sys.argv[23]) #Total simulation time [s]
mito_on = int(sys.argv[24]) #Include mitochondria? (0 no ; 1 yes)
mem_def = int(sys.argv[25]) #Deformable membrane? (0 no ; 1 yes)
mitopoly = int(sys.argv[26]) #Polymeric mitochondria (0 spheres ; 1 chains)
polylen = int(sys.argv[27]) #Number of beads in a mito chain
fis = int(sys.argv[28]) #Include mitochondrial fission? (0 no ; 1 yes)
kfis = float(sys.argv[29]) #Mitochondrial fission rate [s^{-1}]
fus = int(sys.argv[30]) #Include mitochondrial fusion? (0 no ; 1 yes)
kfus = float(sys.argv[31]) #Mitochondrial fusion rate [s^{-1}]
fus_cut = float(sys.argv[32]) #Cutoff distance for mitochondrial fusion
#alpha = float(sys.argv[33]) #Force generation parameter [N^{-1}]

#Scale time between mitochondrial generation events by number of beads in a chain so that #beads/time is a constant for various chain sizes
if mitopoly == 1:
    feed_dt = feed_dt*polylen

#Trajectory file named according to parameter list
base_name = 'R%d_N%d_Lx%d_per%d_l0_a%.2f_kb%.2e_kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f'%(R,N,Lx,per,l0_a,kb,kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut)
new_dir = create_incremented_directory(base_name)
#base_name = 'kbm%.2e_ks%.4f_ksm%d_ka%.2f_km%.2e_kt%.2f_ms%.2f_kw%.2e_kmito%.2f_v0%.2e_ga%.2e_gm%.2e_den%.2f_Nmito%d_sf%d_fdt%d_dt%.2e_T%.2f_mo%d_md%d_mp%d_pl%d_fis%d_kfis%.2f_fus%d_kfus%.2f_fc%.2f_a_%.2e'%(kb_mito,ks,ks_mito,ka,km,kt,mito_size,kw,k_mito,v0,gamma_a,gamma_m,den,Nmito,savefreq,feed_dt,dt,T,mito_on,mem_def,mitopoly,polylen,fis,kfis,fus,kfus,fus_cut,alpha) #Strictly for force dependent velocity revision

#Generate lattice and neighborlists
r_init = np.asarray(make_tube(R,dtheta,Lx)) #Generates triangular mesh cylinder
adj = np.asarray(make_adj(r_init,l0)) #Adjacency matrix for spectrin
adja = np.asarray(make_adja(r_init,per,Lx,R,dtheta,N)) #Actin ring adjacency matrix

#Osmotic - save for later
'''
vol_i = CalcVol(r_init,adj,Lx,N)
print('volume: '+str(vol_i))
VT = VT*vol_i
'''

#Initialize Mitochondria
if mito_on == 1:
    
    mito_ind = 0
    chain_ind = 0
    #The mito_a and mito_r arrays indicate ([xpos],[ypos],[zpos],mito_id)
    if mitopoly == 0:
        mito_a = np.asarray([np.min(np.transpose(r_init)[0])+mito_size,0,0,mito_ind]) #Initialize anterograde mito
        mito_r = np.asarray([np.max(np.transpose(r_init)[0])-mito_size,0,0,mito_ind+1]) #Initialize retrograde mito
        mito_a = np.stack((mito_a,np.asarray([np.min(np.transpose(r_init)[0]),(2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.),(2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.),mito_ind+2])))
        mito_r = np.stack((mito_r,np.asarray([np.max(np.transpose(r_init)[0]),(2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.),(2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.),mito_ind+3])))
        mito_ind = 3
    
    #The mito_a and mito_r arrays indicate ([xpos],[ypos],[zpos],mito_id,chain_id)    
    if mitopoly == 1:
        Neigh_a = np.full((polylen,3),-1)
        Neigh_r = np.full((polylen,3),-1)
        mito_a = []
        mito_r = []
        for i in range(0,polylen):
            mito_a.append(np.asarray([np.min(np.transpose(r_init)[0])+i*mito_size,0,0,mito_ind,chain_ind])) #Initialize anterograde mito
            if polylen != 1:
                if i == 0:
                    Neigh_a[i][1] = i+1
                elif i == polylen-1:
                    Neigh_a[i][1] = i-1
                else:
                    Neigh_a[i][1],Neigh_a[i][2] = i-1,i+1
            Neigh_a[i][0] = mito_a[i][3]
            mito_ind += 1
        chain_ind += 1
        for i in range(0,polylen):
            mito_r.append(np.asarray([np.max(np.transpose(r_init)[0])-i*mito_size,0,0,mito_ind,chain_ind])) #Initialize retrograde mito
            if polylen != 1:
                if i == 0:
                    Neigh_r[i][1] = mito_ind+1
                elif i == polylen-1:
                    Neigh_r[i][1] = mito_ind-1
                else:
                    Neigh_r[i][1],Neigh_r[i][2] = mito_ind-1,mito_ind+1
            Neigh_r[i][0] = mito_r[i][3]
            mito_ind += 1
        chain_ind += 1
        mito_a = np.asarray(mito_a)
        mito_r = np.asarray(mito_r)

#Master time loop (generates mitochondria until genstop = 1 condition is met when number of mito >= Nmito)
genstop = 0
for i in range (0,int(T/dt)):   

    print(i)

    #Mitochondrial particle generation
    if mitopoly == 0:
        if i > 0 and mito_on == 1 and (len(mito_a)+len(mito_r)) < Nmito and i % feed_dt == 0 and genstop == 0:
        #if i > 0 and mito_on == 1 and (len(mito_a)+len(mito_r)) < Nmito and i % int(feed_dt/2) == 0 and genstop == 0: #For physiological revision condition of double the anterograde flux
            mito_ind += 1
            mito_a = np.vstack((mito_a,np.asarray([np.min(np.transpose(r_init)[0]),(2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.),(2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.),mito_ind])))
        if i > 0 and mito_on == 1 and (len(mito_a)+len(mito_r)) < Nmito and i % feed_dt == 0 and genstop == 0:
            mito_ind += 1
            mito_r = np.vstack((mito_r,np.asarray([np.max(np.transpose(r_init)[0]),(2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.),(2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.),mito_ind])))
            
    #Mitochondrial chain generation
    if mitopoly == 1:
        if i > 0 and mito_on == 1 and (len(mito_a)+len(mito_r)) < Nmito and i % feed_dt == 0 and genstop == 0:
        #if i > 0 and mito_on == 1 and (len(mito_a)+len(mito_r)) < Nmito and i % int(feed_dt/2) == 0 and genstop == 0: #For physiological revision condition of double the anterograde flux
            len_a = len(Neigh_a)
            y_a = (2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.)
            z_a = (2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.)
            for j in range(0,polylen):
                mito_a = np.vstack((mito_a,np.asarray([np.min(np.transpose(r_init)[0])+j*mito_size,y_a,z_a,mito_ind,chain_ind])))
                if polylen != 1:
                    if j == 0:
                        Neigh_a=np.vstack((Neigh_a,np.asarray([mito_ind,mito_ind+1,-1])))
                    elif j == polylen-1:
                        Neigh_a=np.vstack((Neigh_a,np.asarray([mito_ind,mito_ind-1,-1])))
                    else:
                        Neigh_a=np.vstack((Neigh_a,np.asarray([mito_ind,mito_ind+1,mito_ind-1])))
                #To handle N_{chain} = 1 case
                else:
                    Neigh_a = np.vstack((Neigh_a,np.asarray([mito_ind, -1, -1])))
                mito_ind += 1
            chain_ind += 1
        if i > 0 and mito_on == 1 and (len(mito_a)+len(mito_r)) < Nmito and i % feed_dt == 0 and genstop == 0:
            len_r = len(Neigh_r)
            y_r = (2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.)
            z_r = (2*random.random() - 1)*(1/np.sqrt(2))*(R-mito_size/2.)
            for j in range(0,polylen):
                mito_r = np.vstack((mito_r,np.asarray([np.max(np.transpose(r_init)[0])-j*mito_size,y_r,z_r,mito_ind,chain_ind])))
                if polylen != 1:
                    if j == 0:
                        Neigh_r=np.vstack((Neigh_r,np.asarray([mito_ind,mito_ind+1,-1])))
                    elif j == polylen-1:
                        Neigh_r=np.vstack((Neigh_r,np.asarray([mito_ind,mito_ind-1,-1])))
                    else:
                        Neigh_r=np.vstack((Neigh_r,np.asarray([mito_ind,mito_ind+1,mito_ind-1])))
                #To handle N_{chain} = 1 case
                else:
                    Neigh_r = np.vstack((Neigh_r,np.asarray([mito_ind, -1, -1])))
                mito_ind += 1
            chain_ind += 1
        
        #Fission and/or fusion implementation
        if fis == 1:    
            mito_a, Neigh_a, chain_ind = fission(mito_a,Neigh_a,kfis,chain_ind,dt,polylen)
            mito_r, Neigh_r, chain_ind = fission(mito_r,Neigh_r,kfis,chain_ind,dt,polylen)
        if fus == 1:
            #mito_a, mito_r, Neigh_a, Neigh_r = fusion(mito_a,mito_r,Neigh_a,Neigh_r,kfus,chain_ind,dt,fus_cut*mito_size)
            mito_a, mito_r, Neigh_a, Neigh_r = fusion_constrained(mito_a,mito_r,Neigh_a,Neigh_r,kfus,chain_ind,dt,fus_cut*mito_size,0.866)
                          
    #Osmotic - save for later
    '''
    vol = CalcVol(r_init,adj,Lx,N)
    print('volume: '+str(vol))
    fosm = (d0a**2.)*OsPress(r_init,vol,VT,adj,k_osm,N,Lx)
    '''
    
    #Compute forces on mitochondria
    if mito_on == 1:
        #Particles
        if mitopoly == 0: 
            mito_a,mito_r = prune_mito(mito_a,mito_r,Lx,l0) #Pruning step
            f_mito_a,f_mito_r = mito_mito(mito_a,mito_r,mito_size,k_mito,d0a) #Steric interaction
        #Chains
        if mitopoly == 1:
            mito_a,mito_r,Neigh_a,Neigh_r = prune_mito_poly(mito_a,mito_r,Lx,l0,Neigh_a,Neigh_r) #Pruning step
            fb_mito_a = mito_bend(mito_a,kb_mito,Neigh_a) #Bending
            fb_mito_r = mito_bend(mito_r,kb_mito,Neigh_r) #Bending
            fs_mito_a = d0a*mito_stretch(mito_a,ks_mito,Neigh_a,mito_size) #Stretching
            fs_mito_r = d0a*mito_stretch(mito_r,ks_mito,Neigh_r,mito_size) #Stretching
            f_mito_a,f_mito_r = mito_mito_poly(mito_a,mito_r,mito_size,k_mito,d0a,Neigh_a,Neigh_r) #Steric interaction
            
        fw_m, fw_mito_a, fw_mito_r = WCA(r_init,mito_a,mito_r,mito_size,kw,Lx,d0a) #Membrane-mito interaction
        v_a,v_r = self_prop(mito_a,mito_r,v0) #Self propulsion
    
    #Compute forces on Membrane/MPS composite w/ mito
    if mito_on == 1:
        #Deformable membrane
        if mem_def == 1:
            fb = (1/d0a)*bending(r_init,adj,kb,N,Lx) #Bending
            fa,fs = stretching(r_init,l0,l0_a,adj,adja,ks,ka,Lx,d0a) # Actin and spectrin stretching
            fm = (1/d0a)*mem_elastic(N,r_init,adj,km,Ainit,Lx) #Area Elasticity
            ft = d0a*surf_ten(N,r_init,adj,kt,Lx) #Surface Tension
            r_init = r_init + (1/(gamma_a*v0))*(fb+fs+fa+ft+fm+fw_m)*dt #update node positions (Forward Euler)
        #Fixed membrane
        else:
            r_init = r_init #Static 

        #Update mitochondria positions
        #Particles
        if mitopoly == 0:
            #mito_a[:,0:3] = mito_a[:,0:3] + (1/(gamma_m*v0))*(fw_mito_a[:,0:3]+f_mito_a[:,0:3])*dt + 1.5*v_a[:,0:3]*dt #For physiological revision condition of 1.5x anterograde speed
            #mito_a[:,0:3] = mito_a[:,0:3] + (1/(gamma_m*v0))*(fw_mito_a[:,0:3]+f_mito_a[:,0:3])*dt + dt*v_a[:,0:3]*np.exp(-alpha*np.sum(abs(f_mito_a[:,0:3]))) #For force dependent velocity
            #mito_r[:,0:3] = mito_r[:,0:3] + (1/(gamma_m*v0))*(fw_mito_r[:,0:3]+f_mito_r[:,0:3])*dt + dt*v_r[:,0:3]*np.exp(-alpha*np.sum(abs(f_mito_r[:,0:3]))) #For force dependent velocity
            mito_a[:,0:3] = mito_a[:,0:3] + (1/(gamma_m*v0))*(fw_mito_a[:,0:3]+f_mito_a[:,0:3])*dt + v_a[:,0:3]*dt
            mito_r[:,0:3] = mito_r[:,0:3] + (1/(gamma_m*v0))*(fw_mito_r[:,0:3]+f_mito_r[:,0:3])*dt + v_r[:,0:3]*dt
            mito_a,mito_r = prune_mito(mito_a,mito_r,Lx,l0)
        #Chains
        if mitopoly == 1:
            #mito_a[:,0:3] = mito_a[:,0:3] + (1/(gamma_m*v0))*(fb_mito_a[:,0:3]+fs_mito_a[:,0:3]+fw_mito_a[:,0:3]+f_mito_a[:,0:3])*dt + 1.5*v_a[:,0:3]*dt #For physiological revision condition of 1.5x anterograde speed
            #mito_a[:,0:3] = mito_a[:,0:3] + (1/(gamma_m*v0))*(fb_mito_a[:,0:3]+fs_mito_a[:,0:3]+fw_mito_a[:,0:3]+f_mito_a[:,0:3])*dt + dt*v_a[:,0:3]*np.exp(-alpha*np.sum(abs(f_mito_a[:,0:3]))) #For force dependent velocity
            #mito_r[:,0:3] = mito_r[:,0:3] + (1/(gamma_m*v0))*(fb_mito_r[:,0:3]+fs_mito_r[:,0:3]+fw_mito_r[:,0:3]+f_mito_r[:,0:3])*dt + dt*v_r[:,0:3]*np.exp(-alpha*np.sum(abs(f_mito_r[:,0:3]))) #For force dependent velocity
            mito_a[:,0:3] = mito_a[:,0:3] + (1/(gamma_m*v0))*(fb_mito_a[:,0:3]+fs_mito_a[:,0:3]+fw_mito_a[:,0:3]+f_mito_a[:,0:3])*dt + v_a[:,0:3]*dt
            mito_r[:,0:3] = mito_r[:,0:3] + (1/(gamma_m*v0))*(fb_mito_r[:,0:3]+fs_mito_r[:,0:3]+fw_mito_r[:,0:3]+f_mito_r[:,0:3])*dt + v_r[:,0:3]*dt
            mito_a,mito_r,Neigh_a,Neigh_r = prune_mito_poly(mito_a,mito_r,Lx,l0,Neigh_a,Neigh_r)
        #print(len(mito_a)+len(mito_r))
        #Once number of mitochondria equal or exceed limit set by Nmito, set stopping condition 'genstop' to 1
        if len(mito_a)+len(mito_r) >= Nmito:
            genstop = 1   
    #No mitochondria membrane forces and position update 
    else:
        fb = (1/d0a)*bending(r_init,adj,kb,N,Lx) #membrane bending force
        fa,fs = stretching(r_init,l0,l0_a,adj,adja,ks,ka,Lx,d0a) # filament stretching force
        fm = (1/d0a)*mem_elastic(N,r_init,adj,km,Ainit,Lx) #membrane stretching force
        ft = d0a*surf_ten(N,r_init,adj,kt,Lx) #membrane surface tension
        r_init = r_init + (1/(gamma_a*v0))*(fb+fs+fa+ft+fm)*dt #update node positions
    
    #Save node information (positions, forces, and neighborlists) and mitochondria information (positions, mito ID, and chain ID, neighborlists, and forces) to corresponding trajectory directory
    if i%savefreq == 0:
        if mito_on == 1:
            if mem_def == 1:
                np.savez_compressed('Trajectories/'+base_name+'/'+new_dir+'/time_%d'%i,positions = r_init,mito_a = mito_a,mito_r = mito_r, Neigh_a = Neigh_a, Neigh_r = Neigh_r,fb = fb, fs = fs, ft = ft, fa = fa, fm = fm, fw_m = fw_m, fb_mito_a = fb_mito_a, fb_mito_r = fb_mito_r, fs_mito_a = fs_mito_a, fs_mito_r = fs_mito_r, f_mito_a=f_mito_a,f_mito_r=f_mito_r,fw_mito_a=fw_mito_a,fw_mito_r=fw_mito_r,adj = adj, adja = adja)
            else:
                np.savez_compressed('Trajectories/'+base_name+'/'+new_dir+'/time_%d'%i,positions = r_init,mito_a = mito_a,mito_r = mito_r, Neigh_a = Neigh_a, Neigh_r = Neigh_r, fb_mito_a = fb_mito_a, fb_mito_r = fb_mito_r, fs_mito_a = fs_mito_a, fs_mito_r = fs_mito_r, f_mito_a=f_mito_a,f_mito_r=f_mito_r,fw_mito_a=fw_mito_a,fw_mito_r=fw_mito_r,adj = adj, adja = adja)
        else:
            np.savez_compressed('Trajectories/'+base_name+'/'+new_dir+'/time_%d'%i,positions = r_init,fb = fb, fs = fs, fa = fa, fm = fm, ft = ft, adj = adj, adja = adja)

