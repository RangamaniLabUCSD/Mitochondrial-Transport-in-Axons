#Import relevant libraries

import numpy as np
import numba as nb
import random

#distance between two position vectors
@nb.jit()
def vec_dist(a,b):
    dist = np.sqrt((a[0]-b[0])**2.+(a[1]-b[1])**2.+(a[2]-b[2])**2.)
    return dist

#vector magnitude
@nb.jit()
def mag(a):
    mag = np.sqrt(np.dot(a,a))
    return mag

#Generates neighborlist for spectrin fibers
@nb.jit()
def make_adj(r_init,a):
    adj = np.zeros((len(r_init),len(r_init)))
    eps = a/10.
    for i in range (0,len(adj[0])):
        for j in range (0,len(adj[0])):
            #print(a,vec_dist(r_init[i],r_init[j]))
            if vec_dist(r_init[i],r_init[j]) <= a+eps and i!=j:
                adj[i][j] = 1
    return adj

#Computes neighborlists for actin rings
@nb.jit()
def make_adja(r_init,per,Lx,R,dtheta,N): #For Actin Rings
    adja = np.zeros((len(r_init),len(r_init)))
    eps = 2*R*np.sin(dtheta/2.)/10.
    for i in range(0,Lx,per):
        for k in range(0,N/2.):
            if (k*2*Lx+i != i + (k+1)*2*Lx) and vec_dist(r_init[k*2*Lx+i],r_init[i + (k+1)*2*Lx]) <= 2*2*R*np.sin(dtheta/2.)*np.cos(dtheta/2.)+eps:
                adja[k*2*Lx+i][i + (k+1)*2*Lx] = 1
                adja[i + (k+1)*2*Lx][k*2*Lx+i] = 1
            if i + (k+1)*2*Lx >= len(r_init):
                adja[i][k*2*Lx+i] = 1
                adja[k*2*Lx+i][i] = 1
    
    return adja

#Generates triangular mesh according to R and \Theta discretization    
@nb.jit()
def make_tube(R,dtheta,Lx):
    dl = 2*R*np.sin(dtheta/2.)/np.cos(np.pi/6.)
    r_init = np.zeros((int(2*np.pi/dtheta)*Lx,3))
    for i in range (0,int(2*np.pi/dtheta)):
        for j in range(0,int(Lx)):
            if i%2 == 0:
                #r_init[j+Lx*i] = [j*dl*np.tan(np.pi/6), R*np.sin(i*dtheta/2.), R*np.cos(i*dtheta/2.)]
                r_init[j+Lx*i] = [j*dl, R*np.sin(i*dtheta), R*np.cos(i*dtheta)]
            else:
                #r_init[j+Lx*i] = [j*dl*np.tan(np.pi/6)+dl*np.tan(np.pi/6)/2., R*np.sin(i*dtheta/2.), R*np.cos(i*dtheta/2.)]
                r_init[j+Lx*i] = [j*dl+(2*R*np.sin(dtheta/2.)*np.tan(np.pi/6.)), R*np.sin(i*dtheta), R*np.cos(i*dtheta)]
    #print(r_init)
    return r_init

#Calculates forces from pure bending modes on membrane nodes i,j,k,l
@nb.jit()
def calc_bending(i,j,k,l,r_init,Lx,fb,kb):
    e0 = r_init[j] - r_init[i]
    e1 = r_init[l] - r_init[i]
    e2 = r_init[k] - r_init[i]
    e3 = r_init[l] - r_init[j]
    e4 = r_init[k] - r_init[j]
    A = 0
                                    
    n0 = np.cross(e0,e1)
    A1 = .5*mag(n0)
    n0 = n0/mag(n0)
    n1 = np.cross(e2,e0)
    A2 = .5*mag(n1)
    n1 = n1/mag(n1)
    A = A1 + A2
                                    
    r_x = [0,r_init[i][1],r_init[i][2]]
    r_x = np.asarray(r_x)
                              
    if np.dot(r_x,n0) < 0:
        n0 = -n0
    if np.dot(r_x,n1) < 0:
        n1 = -n1
                                    
    alpha1 = np.arccos(np.dot(e0,e1)/(mag(e0)*mag(e1)))
    alpha2 = np.arccos(np.dot(e0,e2)/(mag(e0)*mag(e2)))
    alpha3 = np.arccos(np.dot(e0,e3)/(mag(e0)*mag(e3)))
    alpha4 = np.arccos(np.dot(e0,e4)/(mag(e0)*mag(e4)))
                                    
    if alpha1 > np.pi/2.:
        alpha1 = np.pi - alpha1
    if alpha2 > np.pi/2.:
        alpha2 = np.pi - alpha2
    if alpha3 > np.pi/2.:
        alpha3 = np.pi - alpha3
    if alpha4 > np.pi/2.:
        alpha4 = np.pi - alpha4
                                  
    #We add the if conditions to avoid updating boundary nodes which have unbalanced forces even in rest state
    if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
        fb[i] -= .25*2*kb*mag(e0)*np.sin(-np.sign(np.dot(n0,e2))*np.arccos(-np.round(np.dot(n0,n1),10)))*((1./np.tan(alpha3))*n0 + (1./np.tan(alpha4))*n1)/A
    if j % Lx != 0 and (j - (Lx-1)) % Lx != 0:
        fb[j] -= .25*2*kb*mag(e0)*np.sin(-np.sign(np.dot(n0,e2))*np.arccos(-np.round(np.dot(n0,n1),10)))*((1./np.tan(alpha1))*n0 + (1./np.tan(alpha2))*n1)/A
    if l % Lx != 0 and (l - (Lx-1)) % Lx != 0:
        fb[l] += .25*2*kb*(mag(e0)**3.)*np.sin(-np.sign(np.dot(n0,e2))*np.arccos(-np.round(np.dot(n0,n1),10)))*n0/(2*A*A1)
    if k % Lx != 0 and (k - (Lx-1)) % Lx != 0:
        fb[k] += .25*2*kb*(mag(e0)**3.)*np.sin(-np.sign(np.dot(n0,e2))*np.arccos(-np.round(np.dot(n0,n1),10)))*n1/(2*A*A2) 
        
    return fb

#Computes membrane bending forces according to simplified Helfrich formulation excluding in-plane deformation
@nb.jit()
def bending(r_init,adj,kb,N,Lx): #Out of plane deformation
    fb = np.zeros(np.shape(r_init))
    for i in range (0,len(r_init)):
            #Now we define vectors that we will eventually calculate bending energies with
            #First we have to decide what central edge we are considering (hinge)
            count1 = 0
            count2 = 0
            count3 = 0
            count4 = 0
            count5 = 0
            cop = 0
            for p in range(0,N,2):
                if p*Lx <= i < (p+1)*Lx:       #Even Row
                    count1 = 1
            if i%Lx == 0:                   #Left boundary node
                count2 = 1
            if (i - (Lx-1)) % Lx == 0:      #Right boundary node
                count3 = 1
            if i<Lx:                        #First row
                count4 = 1
            if N*Lx - Lx <= i < N*Lx:       #Last row
                count5 = 1
            
            if count1 == 1: #Even Rows
            
                if count4 == 1 and count2 == 1: #First row left boundary
                    j = i + 1
                    for k in (N*Lx - Lx,Lx):
                        for l in (N*Lx - Lx,Lx):
                            #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                            if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                #print(i,j,k,l)
                                fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                cop += 1
                    
                if count4 == 1 and count3 == 1: #First row right boundary
                    for j in (N*Lx - 2,i - 1,i+Lx-1):
                        for k in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                            for l in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                                #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                    fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                    cop += 1
                                    
                if count4 == 1 and count2 == 0 and count3 == 0: #First row bulk
                    #for j in (i+1,i-1,i+Lx,i+Lx-1,Lx*(N-1)-1+(i-1),Lx*(N-1)-1+(i+2)):
                    #    for k in (i+1,i-1,i+Lx,i+Lx-1,Lx*(N-1)-1+(i-1),Lx*(N-1)-1+(i+2)):
                    #        for l in (i+1,i-1,i+Lx,i+Lx-1,Lx*(N-1)-1+(i-1),Lx*(N-1)-1+(i+2)):
                    for j in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                        for k in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                            for l in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                                #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                    fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                    cop += 1
                                    
                if count4 == 0 and count2 == 1: #Non-first left boundary
                    j = i + 1
                    #k = i+Lx
                    #l = i-Lx
                    for k in (i+Lx,i-Lx):
                        for l in (i+Lx,i-Lx):
                            #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                            if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                cop += 1
                    
                if count4 == 0 and count3 == 1: #Non-first right boundary
                    for j in (i-Lx-1,i-1,i+Lx-1):
                        for k in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                            for l in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                                #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                    fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                    cop += 1
                                    
                if count4 == 0 and count2 == 0 and count3 == 0: #Even bulk
                    for j in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                        for k in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                            for l in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                                #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                    fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                    cop += 1
                                    
            if count1 == 0: #Odd row

                if count5 == 1 and count2 == 1: #Last row left boundary
                    for j in (1,i+1,i-Lx+1):
                        for k in (0,1,i+1,i-Lx+1,i-Lx):
                            for l in (0,1,i+1,i-Lx+1,i-Lx):
                                #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                    fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                    cop += 1
                
                if count5 == 1 and count3 == 1: #Last row right boundary
                    j = i-1
                    #k = Lx-1
                    #l = i-Lx
                    for k in (Lx-1,i-Lx):
                        for l in (Lx-1,i-Lx):
                            #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                            if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                cop += 1
                    
                if count5 == 1 and count2 == 0 and count3 == 0: #Last row bulk
                    for j in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                        for k in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                            for l in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                                #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                    fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                    cop += 1
                                    
                if count5 == 0 and count2 == 1: #Non-last left boundary
                    for j in (i-Lx+1,i+1,i+Lx+1):
                        for k in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                            for l in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                                #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                    fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                    cop += 1
                                    
                if count5 == 0 and count3 == 1: #Non-last right boundary
                    j = i-1
                    #k = i-Lx
                    #l = i+Lx
                    for k in (i-Lx,i+Lx):
                        for l in (i-Lx,i+Lx):
                            #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                            if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                cop += 1
                                
                if count5 == 0 and count2 == 0 and count3 == 0: #Odd bulk
                    for j in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                        for k in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                            for l in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                                #if j != k and j!= l and k!= l and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                if j != k and j!= l and k!= l and adj[i][j] == 1 and adj[i][k] == 1 and adj[i][l] == 1 and adj[j][k] == 1 and adj[j][l] == 1:
                                    fb = calc_bending(i,j,k,l,r_init,Lx,fb,kb)
                                    cop += 1
                                    
            #print('node: '+str(i)+', num_ops = '+str(cop))
            
    return fb

#Area Elasticity Force
@nb.jit()
def calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm):
    e1 = r_init[j] - r_init[i]
    e2 = r_init[k] - r_init[i]
                    
    n0 = np.cross(e1,e2)
    A = .5*mag(n0)
    n0 = n0/mag(n0)
                    
    r_x = [0,r_init[i][1],r_init[i][2]]
    r_x = np.asarray(r_x)
    if np.dot(r_x,n0) < 0:
        n0 = -n0
                    
    vdisp = (km/A0)*(A/A0 - 1)*np.cross(n0,(r_init[k]-r_init[j]))
                    
    if mag(np.cross(r_init[j] - (r_init[i]+vdisp),r_init[k] - (r_init[i]+vdisp))) >= mag(np.cross(e1,e2)) and A > A0:
        if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
            fm[i] -= .5*(km/A0)*(A/A0 - 1)*np.cross(n0,r_init[k]-r_init[j])
                        #print(-.25*(km/A0)*(A/A0 - 1)*np.cross(n0,r_init[k]-r_init[j]))
                        
    if mag(np.cross(r_init[j] - (r_init[i]+vdisp),r_init[k] - (r_init[i]+vdisp))) < mag(np.cross(e1,e2)) and A > A0:
        if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
            fm[i] += .5*(km/A0)*(A/A0 - 1)*np.cross(n0,r_init[k]-r_init[j]) 
                        #print(.25*(km/A0)*(A/A0 - 1)*np.cross(n0,r_init[k]-r_init[j]))
                        
    if mag(np.cross(r_init[j] - (r_init[i]+vdisp),r_init[k] - (r_init[i]+vdisp))) >= mag(np.cross(e1,e2)) and A < A0:
        if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
            fm[i] += .5*(km/A0)*(A/A0 - 1)*np.cross(n0,r_init[k]-r_init[j])
                        #print(.25*(km/A0)*(A/A0 - 1)*np.cross(n0,r_init[k]-r_init[j]))
                        
    if mag(np.cross(r_init[j] - (r_init[i]+vdisp),r_init[k] - (r_init[i]+vdisp))) < mag(np.cross(e1,e2)) and A < A0:
        if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
            fm[i] -= .5*(km/A0)*(A/A0 - 1)*np.cross(n0,r_init[k]-r_init[j])
    
    return fm

#Computes membrane stretching via area elasticity  
@nb.jit()
def mem_elastic(N,r_init,adj,km,A0,Lx):
    fm = np.zeros(np.shape(r_init))
    for i in range (0,len(r_init)):
        count1 = 0
        count2 = 0
        count3 = 0
        count4 = 0
        count5 = 0
        for p in range(0,N,2):
            if p*Lx <= i < (p+1)*Lx:       #Even Row
                count1 = 1
        if i%Lx == 0:                   #Left boundary node
            count2 = 1
        if (i - (Lx-1)) % Lx == 0:      #Right boundary node
            count3 = 1
        if i<Lx:                        #First row
            count4 = 1
        if N*Lx - Lx <= i < N*Lx:       #Last row
            count5 = 1
            
        if count1 == 1: #Even Rows
            
            if count4 == 1 and count2 == 1: #First row left boundary
                for j in (i + 1,Lx,N*Lx-Lx):
                    for k in (i + 1,Lx,N*Lx-Lx):                   
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                                    #print(i,j,k,l)
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                    
            if count4 == 1 and count3 == 1: #First row right boundary
                for j in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                    for k in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                                    
            if count4 == 1 and count2 == 0 and count3 == 0: #First row bulk
                for j in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                    for k in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                                    
            if count4 == 0 and count2 == 1: #Non-first left boundary
                for j in (i-Lx,i+1,i+Lx):
                    for k in (i-Lx,i+1,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                    
            if count4 == 0 and count3 == 1: #Non-first right boundary
                for j in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                    for k in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                                    
            if count4 == 0 and count2 == 0 and count3 == 0: #Even bulk
                for j in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                    for k in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                                    
        if count1 == 0: #Odd row

            if count5 == 1 and count2 == 1: #Last row left boundary
                for j in (0,1,i+1,i-Lx+1,i-Lx):
                    for k in (0,1,i+1,i-Lx+1,i-Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                
            if count5 == 1 and count3 == 1: #Last row right boundary
                for j in (i-1,Lx-1,i-Lx):
                    for k in (i-1,Lx-1,i-Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                    
            if count5 == 1 and count2 == 0 and count3 == 0: #Last row bulk
                for j in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                    for k in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                                    
            if count5 == 0 and count2 == 1: #Non-last left boundary
                for j in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                    for k in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                                    
            if count5 == 0 and count3 == 1: #Non-last right boundary
                for j in (i-1,i-Lx,i+Lx):
                    for k in (i-1,i-Lx,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                                
            if count5 == 0 and count2 == 0 and count3 == 0: #Odd bulk
                for j in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                    for k in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fm = calc_mem_elast(i,j,k,r_init,adj,km,A0,Lx,fm)
                        
    return fm       

@nb.jit()
def calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft):
    e1 = r_init[j] - r_init[i]
    e2 = r_init[k] - r_init[i]
                    
    n0 = np.cross(e1,e2)
    A = .5*mag(n0)
    n0 = n0/mag(n0)
    #print(A)
                    
    r_x = [0,r_init[i][1],r_init[i][2]]
    r_x = np.asarray(r_x)
    if np.dot(r_x,n0) < 0:
        n0 = -n0
                                  
    if np.dot(np.cross(n0,r_init[k]-r_init[j]),e1) < 0:
        vdisp = -.5*sigma*np.cross(n0,r_init[k]-r_init[j])
    else:
        vdisp = .5*sigma*np.cross(n0,r_init[k]-r_init[j])
    if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
        ft[i] += vdisp
 
    return ft
    
#Computes surface tension force
@nb.jit()
def surf_ten(N,r_init,adj,sigma,Lx):
    ft = np.zeros(np.shape(r_init))
    for i in range (0,len(r_init)):
        count1 = 0
        count2 = 0
        count3 = 0
        count4 = 0
        count5 = 0
        for p in range(0,N,2):
            if p*Lx <= i < (p+1)*Lx:       #Even Row
                count1 = 1
        if i%Lx == 0:                   #Left boundary node
            count2 = 1
        if (i - (Lx-1)) % Lx == 0:      #Right boundary node
            count3 = 1
        if i<Lx:                        #First row
            count4 = 1
        if N*Lx - Lx <= i < N*Lx:       #Last row
            count5 = 1
            
        if count1 == 1: #Even Rows
            
            if count4 == 1 and count2 == 1: #First row left boundary
                for j in (i + 1,Lx,N*Lx-Lx):
                    for k in (i + 1,Lx,N*Lx-Lx):                   
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                                    #print(i,j,k,l)
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                    
            if count4 == 1 and count3 == 1: #First row right boundary
                for j in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                    for k in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                                    
            if count4 == 1 and count2 == 0 and count3 == 0: #First row bulk
                for j in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                    for k in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                                    
            if count4 == 0 and count2 == 1: #Non-first left boundary
                for j in (i-Lx,i+1,i+Lx):
                    for k in (i-Lx,i+1,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                    
            if count4 == 0 and count3 == 1: #Non-first right boundary
                for j in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                    for k in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                                    
            if count4 == 0 and count2 == 0 and count3 == 0: #Even bulk
                for j in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                    for k in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                                    
        if count1 == 0: #Odd row

            if count5 == 1 and count2 == 1: #Last row left boundary
                for j in (0,1,i+1,i-Lx+1,i-Lx):
                    for k in (0,1,i+1,i-Lx+1,i-Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                
            if count5 == 1 and count3 == 1: #Last row right boundary
                for j in (i-1,Lx-1,i-Lx):
                    for k in (i-1,Lx-1,i-Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                    
            if count5 == 1 and count2 == 0 and count3 == 0: #Last row bulk
                for j in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                    for k in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                                    
            if count5 == 0 and count2 == 1: #Non-last left boundary
                for j in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                    for k in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                                    
            if count5 == 0 and count3 == 1: #Non-last right boundary
                for j in (i-1,i-Lx,i+Lx):
                    for k in (i-1,i-Lx,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                                
            if count5 == 0 and count2 == 0 and count3 == 0: #Odd bulk
                for j in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                    for k in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            ft = calc_surf_ten(i,j,k,r_init,adj,sigma,Lx,ft)
                        
    return ft                 
        
#Computes stretching forces for both actin rings and spectrin fibers                                   
@nb.jit()                
def stretching(r_init,r0s,r0a,adj,adja,ks,ka,Lx,d0a):
    fs = np.zeros(np.shape(r_init))
    fa = np.zeros(np.shape(r_init))
    for i in range (0,len(r_init)):
        for j in range (0,len(r_init)):
            if adj[i][j] == 1:
                r_ij = r_init[j] - r_init[i] 
                d = mag(r_ij)
                if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
                    fs[i] += .5*ks*(d - r0s)*r_ij/d
                if j % Lx != 0 and (j - (Lx-1)) % Lx != 0:
                    fs[j] -= .5*ks*(d - r0s)*r_ij/d
                #if i == 0:
                #    print(l0,r_init[i],r_init[j],r_ij,d,fs[i])
            if adja[i][j] == 1:
                r_ij = r_init[j] - r_init[i] 
                d = mag(r_ij)
                if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
                    fa[i] += .5*ka*(d - r0a)*r_ij/d
                if j % Lx != 0 and (j - (Lx-1)) % Lx != 0:
                    fa[j] -= .5*ka*(d - r0a)*r_ij/d
                #print(i,j,d)
    return d0a*fa,d0a*fs
    
#Calculates WCA force between membrane nodes and mitochondrial particles
@nb.jit(parallel=True)
def WCA(r_init,mito_a,mito_r,mito_size,kw,Lx,d0a):          
    fw_m = np.zeros(np.shape(r_init))
    fw_mito_a = np.zeros(np.shape(mito_a))
    fw_mito_r = np.zeros(np.shape(mito_r))
    for i in range(0,len(r_init)):
        for j in range(0,len(mito_a)):
            if vec_dist(mito_a[j,0:3],r_init[i]) < ((2.**(1./6.))*(mito_size/2.)):
                r_ij = mito_a[j,0:3] - r_init[i]
                d = mag(r_ij)
                if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
                    fw_m[i] += -(24.*kw/(mito_size/2.))*(1/d0a)*(2*(d/(mito_size/2.))**(-13)-(d/(mito_size/2.))**(-7))*r_ij/d
                fw_mito_a[j,0:3] -= -(24.*kw/(mito_size/2.))*(1/d0a)*(2*(d/(mito_size/2.))**(-13)-(d/(mito_size/2.))**(-7))*r_ij/d
                #print(d,-(24.*kw/(mito_size/2.))*(2*(d/(mito_size/2.))**(-13)-(d/(mito_size/2.))**(-7))*r_ij/d)
    for i in range(0,len(r_init)):
        for j in range(0,len(mito_r)):
            if vec_dist(mito_r[j,0:3],r_init[i]) < (2.**(1./6.))*(mito_size/2.):
                r_ij = mito_r[j,0:3] - r_init[i]
                d = mag(r_ij)
                if i % Lx != 0 and (i - (Lx-1)) % Lx != 0:
                    fw_m[i] += -(24.*kw/(mito_size/2.))*(1/d0a)*(2*(d/(mito_size/2.))**(-13)-(d/(mito_size/2.))**(-7))*r_ij/d
                fw_mito_r[j,0:3] -= -(24.*kw/(mito_size/2.))*(1/d0a)*(2*(d/(mito_size/2.))**(-13)-(d/(mito_size/2.))**(-7))*r_ij/d
                #print(d,-(24.*kw/(mito_size/2.))*(2*(d/(mito_size/2.))**(-13)-(d/(mito_size/2.))**(-7))*r_ij/d)
    return fw_m, fw_mito_a, fw_mito_r
    
#Mitochondrial particle steric interactions
@nb.jit(parallel=True)
def mito_mito(mito_a,mito_r,mito_size,k_mito,d0a):
    f_mito_a = np.zeros(np.shape(mito_a))
    f_mito_r = np.zeros(np.shape(mito_r))
    for i in range(0,len(mito_a)):
        for j in range(0,len(mito_a)):
            if vec_dist(mito_a[j,0:3],mito_a[i,0:3]) < mito_size and i != j:
                r_ij = mito_a[j,0:3] - mito_a[i,0:3]
                d = mag(r_ij)
                #print(i,j,.5*k_mito*(d - mito_size)*r_ij/d)
                f_mito_a[i,0:3] += .5*k_mito*d0a*(d - mito_size)*r_ij/d
                f_mito_a[j,0:3] -= .5*k_mito*d0a*(d - mito_size)*r_ij/d
    for i in range(0,len(mito_r)):
        for j in range(0,len(mito_r)):
            if vec_dist(mito_r[j,0:3],mito_r[i,0:3]) < mito_size and i != j:
                r_ij = mito_r[j,0:3] - mito_r[i,0:3]
                d = mag(r_ij)
                f_mito_r[i,0:3] += .5*k_mito*d0a*(d - mito_size)*r_ij/d
                f_mito_r[j,0:3] -= .5*k_mito*d0a*(d - mito_size)*r_ij/d
    for i in range(0,len(mito_a)):
        for j in range(0,len(mito_r)):
            if vec_dist(mito_a[i,0:3],mito_r[j,0:3]) < mito_size:
                r_ij = mito_r[j,0:3] - mito_a[i,0:3]
                d = mag(r_ij)
                #print(i,j,mito_a[i],mito_r[j],d,k_mito*(d - mito_size)*r_ij/d)
                f_mito_a[i,0:3] += .5*k_mito*d0a*(d - mito_size)*r_ij/d
                f_mito_r[j,0:3] -= .5*k_mito*d0a*(d - mito_size)*r_ij/d
    return f_mito_a, f_mito_r
    
#Mitochondrial chain steric interactions
@nb.jit(parallel=True)
def mito_mito_poly(mito_a,mito_r,mito_size,k_mito,d0a,Neigh_a,Neigh_r):
    f_mito_a = np.zeros(np.shape(mito_a))
    f_mito_r = np.zeros(np.shape(mito_r))
    for i in range(0,len(mito_a)):
        for j in range(0,len(mito_a)):
            #if vec_dist(mito_a[j,0:3],mito_a[i,0:3]) < mito_size and i != j and i not in Neigh_a[j] and j not in Neigh_a[i]:
            if vec_dist(mito_a[j,0:3],mito_a[i,0:3]) < mito_size and i != j and mito_a[i][3] not in Neigh_a[j] and mito_a[j][3] not in Neigh_a[i]:
                r_ij = mito_a[j,0:3] - mito_a[i,0:3]
                d = mag(r_ij)
                #print(i,j,.5*k_mito*(d - mito_size)*r_ij/d)
                f_mito_a[i,0:3] += .5*k_mito*d0a*(d - mito_size)*r_ij/d
                f_mito_a[j,0:3] -= .5*k_mito*d0a*(d - mito_size)*r_ij/d
    for i in range(0,len(mito_r)):
        for j in range(0,len(mito_r)):
            #if vec_dist(mito_r[j,0:3],mito_r[i,0:3]) < mito_size and i != j and i not in Neigh_r[j] and j not in Neigh_r[i]:
            if vec_dist(mito_r[j,0:3],mito_r[i,0:3]) < mito_size and i != j and mito_r[i][3] not in Neigh_r[j] and mito_r[j][3] not in Neigh_r[i]:
                r_ij = mito_r[j,0:3] - mito_r[i,0:3]
                d = mag(r_ij)
                f_mito_r[i,0:3] += .5*k_mito*d0a*(d - mito_size)*r_ij/d
                f_mito_r[j,0:3] -= .5*k_mito*d0a*(d - mito_size)*r_ij/d
    for i in range(0,len(mito_a)):
        for j in range(0,len(mito_r)):
            if vec_dist(mito_a[i,0:3],mito_r[j,0:3]) < mito_size:
                r_ij = mito_r[j,0:3] - mito_a[i,0:3]
                d = mag(r_ij)
                #print(i,j,mito_a[i],mito_r[j],d,k_mito*(d - mito_size)*r_ij/d)
                f_mito_a[i,0:3] += .5*k_mito*d0a*(d - mito_size)*r_ij/d
                f_mito_r[j,0:3] -= .5*k_mito*d0a*(d - mito_size)*r_ij/d
    return f_mito_a, f_mito_r
    
#Self Propulsion
@nb.jit()
def self_prop(mito_a,mito_r,v0):
    v_a = np.zeros(np.shape(mito_a))
    v_r = np.zeros(np.shape(mito_r))
    for i in range(0,len(mito_a)):
        v_a[i][0] = 1
    for j in range(0,len(mito_r)):
        v_r[j][0] = -1
    return v_a,v_r
    
#Pruning function to remove escaped mitochondrial particles
def prune_mito(mito_a,mito_r,Lx,l0):
    a_rem = []
    r_rem = []
    for i in range(0,len(mito_a)):
        #if mito_a[i][0] < -.1 or mito_a[i][0] > Lx*l0:
        if mito_a[i][0] < -.1 or mito_a[i][0] > Lx*l0 or np.isnan(mito_a[i][0:3]).any() == True:
            a_rem.append(i)
    for i in range(0,len(mito_r)):
        #if mito_r[i][0] < 0 or mito_r[i][0] > Lx*l0 +.1:
        if mito_r[i][0] < 0 or mito_r[i][0] > Lx*l0 +.1 or np.isnan(mito_r[i][0:3]).any() == True:
            r_rem.append(i)
    mito_a = np.asarray(np.delete(mito_a, a_rem,axis=0))
    mito_r = np.asarray(np.delete(mito_r, r_rem,axis=0))
    return mito_a,mito_r
      
#Pruning function to remove escaped mitochondrial chains  
def prune_mito_poly(mito_a,mito_r,Lx,l0,Neigh_a,Neigh_r):
    a_rem = []
    r_rem = []
    for i in range(0,len(mito_a)):
        #if mito_a[i][0] < -.1 or mito_a[i][0] > Lx*l0:
        if mito_a[i][0] < -.1 or mito_a[i][0] > Lx*l0 or np.isnan(mito_a[i][0:3]).any() == True:
            a_rem.append(i)
            #print('anterograde(s) pruned: ',i)
    for i in range(0,len(mito_r)):
        #if mito_r[i][0] < 0 or mito_r[i][0] > Lx*l0 +.1:
        if mito_r[i][0] < 0 or mito_r[i][0] > Lx*l0 +.1 or np.isnan(mito_r[i][0:3]).any() == True:
            r_rem.append(i)
            #print('retrograde(s) pruned: ',i)
    print(len(Neigh_a))
    for i in a_rem:
        for j in range(len(Neigh_a)):
            #if i in Neigh_a[j]:
            if mito_a[i][3] in Neigh_a[j][1:3]:
                for k in (1,2):
                    #if Neigh_a[j][k] == i:
                    if Neigh_a[j][k] == mito_a[i][3]:
                        Neigh_a[j][k] = -1
    for i in r_rem:
        for j in range(len(Neigh_r)):
            #if i in Neigh_r[j]:
            if mito_r[i][3] in Neigh_r[j][1:3]:
                for k in (1,2):
                    #if Neigh_r[j][k] == i:
                    if Neigh_r[j][k] == mito_r[i][3]:
                        Neigh_r[j][k] = -1

    mito_a = np.asarray(np.delete(mito_a, a_rem,axis=0))
    mito_r = np.asarray(np.delete(mito_r, r_rem,axis=0))
    Neigh_a = np.asarray(np.delete(Neigh_a, a_rem,axis=0))
    Neigh_r = np.asarray(np.delete(Neigh_r, r_rem,axis=0))

    return mito_a,mito_r,Neigh_a,Neigh_r
    
#Volume and Osmotic Pressure preliminary implementation
'''
@nb.jit()    
def CalcVol(r_init,adj,Lx,N):
    vol = 0
    for i in range (0,len(r_init)):
        count1 = 0
        count2 = 0
        count3 = 0
        count4 = 0
        count5 = 0
        for p in range(0,N,2):
            if p*Lx <= i < (p+1)*Lx:       #Even Row
                count1 = 1
        if i%Lx == 0:                   #Left boundary node
            count2 = 1
        if (i - (Lx-1)) % Lx == 0:      #Right boundary node
            count3 = 1
        if i<Lx:                        #First row
            count4 = 1
        if N*Lx - Lx <= i < N*Lx:       #Last row
            count5 = 1
            
        if count1 == 1: #Even Rows
            
            if count4 == 1 and count2 == 1: #First row left boundary
                for j in (i + 1,Lx,N*Lx-Lx):
                    for k in (i + 1,Lx,N*Lx-Lx):                   
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                                    #print(i,j,k,l)
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                    
            if count4 == 1 and count3 == 1: #First row right boundary
                for j in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                    for k in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                                    
            if count4 == 1 and count2 == 0 and count3 == 0: #First row bulk
                for j in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                    for k in (i+1,i-1,i+Lx,i+Lx-1,i+(N-1)*Lx, i-1+(N-1)*Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                                    
            if count4 == 0 and count2 == 1: #Non-first left boundary
                for j in (i-Lx,i+1,i+Lx):
                    for k in (i-Lx,i+1,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                    
            if count4 == 0 and count3 == 1: #Non-first right boundary
                for j in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                    for k in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                                    
            if count4 == 0 and count2 == 0 and count3 == 0: #Even bulk
                for j in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                    for k in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                                    
        if count1 == 0: #Odd row

            if count5 == 1 and count2 == 1: #Last row left boundary
                for j in (0,1,i+1,i-Lx+1,i-Lx):
                    for k in (0,1,i+1,i-Lx+1,i-Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                
            if count5 == 1 and count3 == 1: #Last row right boundary
                for j in (i-1,Lx-1,i-Lx):
                    for k in (i-1,Lx-1,i-Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                    
            if count5 == 1 and count2 == 0 and count3 == 0: #Last row bulk
                for j in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                    for k in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                                    
            if count5 == 0 and count2 == 1: #Non-last left boundary
                for j in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                    for k in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                                    
            if count5 == 0 and count3 == 1: #Non-last right boundary
                for j in (i-1,i-Lx,i+Lx):
                    for k in (i-1,i-Lx,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                                
            if count5 == 0 and count2 == 0 and count3 == 0: #Odd bulk
                for j in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                    for k in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            arr = np.array([[r_init[i][0],r_init[j][0],r_init[k][0]],[r_init[i][1],r_init[j][1],r_init[k][1]],[r_init[i][2],r_init[j][2],r_init[k][2]]])
                            vol += abs(np.linalg.det(arr))
                            
    return ((1./6.)*vol)  
    
@nb.jit()
def calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm):
    e1 = r_init[j] - r_init[i]
    e2 = r_init[k] - r_init[i]
                    
    n0 = np.cross(e1,e2)
    A = .5*mag(n0)
    n0 = n0/mag(n0)
                    
    r_x = [0,r_init[i][1],r_init[i][2]]
    r_x = np.asarray(r_x)
    if np.dot(r_x,n0) < 0:
        n0 = -n0
     
                             
    #if np.dot(np.cross(n0,r_init[k]-r_init[j]),e1) < 0:
    #    vdisp = (1./3.)*k_osm*A*np.log(vol/VT)*A
    #else:
    #    vdisp = -(1./3.)*k_osm*A*np.log(vol/VT)*A
    #fosm[i] += vdisp

    
    fosm[i] -= (1./3.)*k_osm*A*np.log(vol/VT)*n0
    
    return fosm
        
        
@nb.jit()    
def OsPress(r_init,vol,VT,adj,k_osm,N,Lx):
    fosm = np.zeros(np.shape(r_init))
    for i in range (0,len(r_init)):
        count1 = 0
        count2 = 0
        count3 = 0
        count4 = 0
        count5 = 0
        for p in range(0,N,2):
            if p*Lx <= i < (p+1)*Lx:       #Even Row
                count1 = 1
        if i%Lx == 0:                   #Left boundary node
            count2 = 1
        if (i - (Lx-1)) % Lx == 0:      #Right boundary node
            count3 = 1
        if i<Lx:                        #First row
            count4 = 1
        if N*Lx - Lx <= i < N*Lx:       #Last row
            count5 = 1
            
        if count1 == 1: #Even Rows
            
            if count4 == 1 and count2 == 1: #First row left boundary
                for j in (i + 1,Lx,N*Lx-Lx):
                    for k in (i + 1,Lx,N*Lx-Lx):                   
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                                    #print(i,j,k,l)
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                    
            if count4 == 1 and count3 == 1: #First row right boundary
                for j in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                    for k in (N*Lx - 1,N*Lx - 2, i - 1, i+Lx,i+Lx-1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                                    
            if count4 == 1 and count2 == 0 and count3 == 0: #First row bulk
                for j in (i+1,i-1,i+Lx,i+Lx-1,Lx*(N-1)-1+(i-1),Lx*(N-1)-1+(i+2)):
                    for k in (i+1,i-1,i+Lx,i+Lx-1,Lx*(N-1)-1+(i-1),Lx*(N-1)-1+(i+2)):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                                    
            if count4 == 0 and count2 == 1: #Non-first left boundary
                for j in (i-Lx,i+1,i+Lx):
                    for k in (i-Lx,i+1,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                    
            if count4 == 0 and count3 == 1: #Non-first right boundary
                for j in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                    for k in (i-Lx,i-Lx-1, i - 1, i+Lx,i+Lx-1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                                    
            if count4 == 0 and count2 == 0 and count3 == 0: #Even bulk
                for j in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                    for k in (i-Lx-1,i-1,i+1,i+Lx-1,i-Lx,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                                    
        if count1 == 0: #Odd row

            if count5 == 1 and count2 == 1: #Last row left boundary
                for j in (0,1,i+1,i-Lx+1,i-Lx):
                    for k in (0,1,i+1,i-Lx+1,i-Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                
            if count5 == 1 and count3 == 1: #Last row right boundary
                for j in (i-1,Lx-1,i-Lx):
                    for k in (i-1,Lx-1,i-Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                    
            if count5 == 1 and count2 == 0 and count3 == 0: #Last row bulk
                for j in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                    for k in (i+1,i-1,i-Lx,i-Lx+1,i-(N-1)*Lx,i-(N-1)*Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                                    
            if count5 == 0 and count2 == 1: #Non-last left boundary
                for j in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                    for k in (i+Lx,i-Lx,i-Lx+1,i+1,i+Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                                    
            if count5 == 0 and count3 == 1: #Non-last right boundary
                for j in (i-1,i-Lx,i+Lx):
                    for k in (i-1,i-Lx,i+Lx):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                                
            if count5 == 0 and count2 == 0 and count3 == 0: #Odd bulk
                for j in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                    for k in (i+1,i-1,i+Lx,i+Lx+1,i-Lx,i-Lx+1):
                        if j != k and adj[i][j] == 1 and adj[i][k] == 1 and adj[j][k] == 1:
                            fosm = calc_OsPress(i,j,k,r_init,vol,VT,k_osm,fosm)
                            
    return fosm
'''
    
#Mitochondrial chain bending forces
@nb.jit(parallel=True)
def mito_bend(mito,kb_mito,Neigh):
    fb_mito = np.zeros(np.shape(mito))
    
    for i in range(0,len(Neigh)):
        if -1 not in Neigh[i][1:3]:
            for j in range(len(mito)):
                for k in range(len(mito)):
                    if mito[j][3] in Neigh[i][1:3] and mito[k][3] in Neigh[i][1:3] and j != k:
                        for l in range(len(mito)):
                            if mito[l][3] == Neigh[i][0]:
                                a = l
                                c = mito[a,0:3]
                                
                        #Compute all the relevant vector
                        ri = mito[a,0:3]
                        rim1 = mito[j,0:3]
                        rip1 = mito[k,0:3]
                        ei = mito[a,0:3] - mito[j,0:3]
                        eip1 = mito[k,0:3] - mito[a,0:3]
                        mi = mag(ei)
                        mip1 = mag(eip1)
                        ti = ei/mi
                        tip1 = eip1/mip1
                        theta = np.arccos(np.dot(ti,tip1))
                        
                        #Ensure the denominator doesn't diverge when the bond is straight
                        if -1 < np.dot(ti,tip1) < 1: 
                            PF = -(kb_mito*theta)/(((.5E-6)**2.)*(np.sqrt(1-(np.dot(ti,tip1)**2.)))) #The .5E-6^{2} is converting two simulation length scales to meters so that kb can be in Nm^{2}
                        else:
                            PF = 0
                        
                        #Dot products of the Jacobians
                        Fjx = tip1[0]*(1/mi)*(-1+(((ri[0]-rim1[0])**2.)/(mi**2.))) + tip1[1]*(1/(mi**3.))*((ri[1]-rim1[1])*(ri[0]-rim1[0])) + tip1[2]*(1/(mi**3.))*((ri[2]-rim1[2])*(ri[0]-rim1[0]))
                        Fjy = tip1[0]*(1/(mi**3.))*((ri[1]-rim1[1])*(ri[0]-rim1[0])) + tip1[1]*(1/mi)*(-1+(((ri[1]-rim1[1])**2.)/(mi**2.))) + tip1[2]*(1/(mi**3.))*((ri[2]-rim1[2])*(ri[1]-rim1[1]))
                        Fjz = tip1[0]*(1/(mi**3.))*((ri[2]-rim1[2])*(ri[0]-rim1[0])) + tip1[1]*(1/(mi**3.))*((ri[2]-rim1[2])*(ri[1]-rim1[1])) + tip1[2]*(1/mi)*(-1+(((ri[2]-rim1[2])**2.)/(mi**2.)))
                        
                        Fkx = ti[0]*(1/mip1)*(1-(((rip1[0]-ri[0])**2.)/(mip1**2.))) - ti[1]*(1/(mip1**3.))*((rip1[1]-ri[1])*(rip1[0]-ri[0])) - ti[2]*(1/(mip1**3.))*((rip1[2]-ri[2])*(rip1[0]-ri[0]))
                        Fky = - ti[0]*(1/(mip1**3.))*((rip1[1]-ri[1])*(rip1[0]-ri[0])) + ti[1]*(1/mip1)*(1-(((rip1[1]-ri[1])**2.)/(mip1**2.))) - ti[2]*(1/(mip1**3.))*((rip1[2]-ri[2])*(rip1[1]-ri[1]))
                        Fkz = - ti[0]*(1/(mip1**3.))*((rip1[2]-ri[2])*(rip1[0]-ri[0])) - ti[1]*(1/(mip1**3.))*((rip1[2]-ri[2])*(rip1[1]-ri[1])) + ti[2]*(1/mip1)*(1-(((rip1[2]-ri[2])**2.)/(mip1**2.)))
                        
                        #Update forces
                        fb_mito[j][0] -= PF*Fjx
                        fb_mito[j][1] -= PF*Fjy
                        fb_mito[j][2] -= PF*Fjz
                        fb_mito[k][0] -= PF*Fkx
                        fb_mito[k][1] -= PF*Fky
                        fb_mito[k][2] -= PF*Fkz
                        fb_mito[a][0] += PF*(Fjx+Fkx)
                        fb_mito[a][1] += PF*(Fjy+Fky)
                        fb_mito[a][2] += PF*(Fjz+Fkz)                           

    return fb_mito
    
#Mitochondrial chain stretching/compression forces
@nb.jit(parallel=True)
def mito_stretch(mito,ks_mito,mito_Neigh,mito_size):
    fs_mito = np.zeros(np.shape(mito))
    for i in range(0,len(mito)):
        for j in range(0,len(mito)):
            count = 0
            for k in range(0,len(mito_Neigh)):
                if mito_Neigh[k][0] == mito[i][3] and mito[j][3] in mito_Neigh[k] and i != j:
                    fs_mito[i,0:3] -= .5*ks_mito*(mag(mito[i,0:3]-mito[j,0:3]) - mito_size)*(mito[i,0:3]-mito[j,0:3])/mag(mito[i,0:3]-mito[j,0:3])
                    fs_mito[j,0:3] += .5*ks_mito*(mag(mito[i,0:3]-mito[j,0:3]) - mito_size)*(mito[i,0:3]-mito[j,0:3])/mag(mito[i,0:3]-mito[j,0:3])
                
    return fs_mito
    
#Mitochondrial fission implementation
@nb.jit(parallel=True)
def fission(mito,mito_Neigh,kfis,chain_ind,dt,polylen):
    
    visited = []
    chain_ids = set(mito[:,4])
    #Loop over each chain
    for j in range(0,len(mito)):
        for k in chain_ids:
            prob = np.random.random()
            if k not in visited:
                visited.append(k)
                #If this if condition is met, fission happens
                if prob <= kfis*dt:
                    fis_poss = np.where(mito[:,4] == k)[0]
                    if len(fis_poss) == 1:
                        continue
                    rand_index = np.random.randint(0, len(fis_poss))
                    u = fis_poss[rand_index] 
                    Neigh_ind = np.where(mito_Neigh[:,0] == mito[u][3])[0]
                    if np.sum(mito_Neigh[Neigh_ind,1:3]) != -2 :
                        pass
                    else:
                        continue
                    mito[u][4] = chain_ind
                    
                    #If end cap
                    if -1 in mito_Neigh[u]:
                        for q in range (1,3):
                            if mito_Neigh[u][q] != -1:
                                mito_Neigh[u][q] = -1
                        for l in fis_poss:
                            if l != u and mito[u][3] in mito_Neigh[l]:
                                for q in range (1,3):
                                    if mito_Neigh[l][q] == mito[u][3]:
                                        mito_Neigh[l][q] = -1
                                        
                    #If bulk
                    chain_max = 20
                    if -1 not in mito_Neigh[u]:
                        choices = np.asarray([int(mito_Neigh[u][1]),int(mito_Neigh[u][2])])
                        c = np.random.choice(choices)
                        for l in fis_poss:
                            if mito[l][3] == c:
                                mito[l][4] = chain_ind
                        seed = c
                        for l in range(0,chain_max):
                            for m in(fis_poss):
                                if seed in mito_Neigh[m,1:3] and mito[m][4] != chain_ind:
                                    mito[m][4] = chain_ind
                                    seed = mito[m][3]
                        
                        #Sever
                        if c == mito_Neigh[u][1]:
                            for q in range(1,3):
                                if mito_Neigh[u][q] == mito_Neigh[u][2]:
                                    mito_Neigh[u][q] = -1          
                        if c == mito_Neigh[u][2]:
                            for q in range(1,3):
                                if mito_Neigh[u][q] == mito_Neigh[u][1]:
                                    mito_Neigh[u][q] = -1
                        for l in fis_poss:
                            if mito[u][3] in mito_Neigh[l,1:3] and mito[u][4] != mito[l][4]:
                                for q in range(1,3):
                                    if mito_Neigh[l][q] == mito[u][3]:
                                        mito_Neigh[l][q] = -1
                    
                    chain_ind += 1
    
    return mito, mito_Neigh, chain_ind
                    
#Mitochondrial fusion implementation (angle constrained)
def fusion_constrained(mito_a,mito_r,Neigh_a,Neigh_r,kfus,chain_ind,dt,rcut,anglecut):
    #Anterograde-Anterograde Fusion
    for j in range(0,len(mito_a)): 
        for l in range(j+1,len(mito_a)):
            if -1 in Neigh_a[j] and -1 in Neigh_a[l] and mag(mito_a[j][0:3]-mito_a[l][0:3]) <= rcut and mito_a[j][4] != mito_a[l][4]: #Checks to see if both beads have at least one open end and are close
                prob = np.random.random()
                if prob<kfus*dt: #Potential fusion event
                
                    n1temp = -1 
                    n2temp = -1
                    for n in range(1,len(Neigh_a[j])):
                        if Neigh_a[j][n] != -1:
                            n1temp = Neigh_a[j][n] #Sets the neighboring bead of mito_a[j]
                        if Neigh_a[l][n] != -1:
                            n2temp = Neigh_a[l][n] #Sets the neighboring bead of mito_a[l]
                    if n1temp == -1 and n2temp == -1: #If both beads have no neighbors, fusion will happen
                        pass
                    if n1temp != -1 and n2temp == -1: #Sets the orientation vector of mito_a[j] according to neighbor 
                        for p in range(0,len(mito_a)):
                            if mito_a[p][3] == n1temp:
                                vec1 = mito_a[p][0:3]
                        angcheck = -np.dot(mito_a[j][0:3] - vec1,mito_a[j][0:3]-mito_a[l][0:3])/(mag(mito_a[j][0:3] - vec1)*mag(mito_a[j][0:3]-mito_a[l][0:3]))
                        if angcheck >= anglecut:
                            pass
                        else:
                            continue
                    if n1temp == -1 and n2temp != -1: #Sets the orientation vector of mito_a[l] according to neighbor 
                        for p in range(0,len(mito_a)):
                            if mito_a[p][3] == n2temp:
                                vec2 = mito_a[p][0:3]
                        angcheck = -np.dot(mito_a[l][0:3] - vec2,mito_a[l][0:3]-mito_a[j][0:3])/(mag(mito_a[l][0:3] - vec2)*mag(mito_a[j][0:3]-mito_a[l][0:3]))
                        if angcheck >= anglecut:
                            pass
                        else:
                            continue
                    if n1temp != -1 and n2temp != -1: #If both beads end beads have a neighbor, two angle checks will need to be performed
                        for p in range(0,len(mito_a)):
                            if mito_a[p][3] == n1temp:
                                vec1 = mito_a[p][0:3]
                            if mito_a[p][3] == n2temp:
                                vec2 = mito_a[p][0:3]
                        angcheck1 = -np.dot(mito_a[j][0:3] - vec1,mito_a[j][0:3]-mito_a[l][0:3])/(mag(mito_a[j][0:3] - vec1)*mag(mito_a[j][0:3]-mito_a[l][0:3]))
                        angcheck2 = -np.dot(mito_a[l][0:3] - vec2,mito_a[l][0:3]-mito_a[j][0:3])/(mag(mito_a[l][0:3] - vec2)*mag(mito_a[j][0:3]-mito_a[l][0:3]))
                        if angcheck1 >= anglecut and angcheck2 >= anglecut:
                            pass
                        else:
                            continue
 
                    #Connect the fusing mitochondria
                    c1 = mito_a[j][4]
                    c2 = mito_a[l][4]
                    chain1 = np.where(mito_a[:,4] == c1)[0]
                    chain2 = np.where(mito_a[:,4] == c2)[0]
                    counttemp1 = 0
                    counttemp2 = 0
                    for q in range (1,3):
                        if Neigh_a[j][q] == -1 and counttemp1 == 0:
                            Neigh_a[j][q] = mito_a[l][3]
                            counttemp1 += 1
                        if Neigh_a[l][q] == -1 and counttemp2 == 0:
                            Neigh_a[l][q] = mito_a[j][3]
                            counttemp2 += 1
                    #Update the chain IDs
                    choices = np.array([c1, c2])
                    lc = np.random.choice(choices)
                    if lc == c1:
                        mito_a[chain2,4] = c1
                    else:
                        mito_a[chain1,4] = c2

    #Retrograde-Retrograde Fusion
    for j in range(0,len(mito_r)):
        for l in range(j+1,len(mito_r)):
            if -1 in Neigh_r[j] and -1 in Neigh_r[l] and mag(mito_r[j][0:3]-mito_r[l][0:3]) <= rcut and mito_r[j][4] != mito_r[l][4]:
                prob = np.random.random()
                if prob<kfus*dt:
                
                    n1temp = -1
                    n2temp = -1
                    for n in range(1,len(Neigh_r[j])):
                        if Neigh_r[j][n] != -1:
                            n1temp = Neigh_r[j][n]
                        if Neigh_r[l][n] != -1:
                            n2temp = Neigh_r[l][n]
                    if n1temp == -1 and n2temp == -1:
                        pass
                    if n1temp != -1 and n2temp == -1:
                        for p in range(0,len(mito_r)):
                            if mito_r[p][3] == n1temp:
                                vec1 = mito_r[p][0:3]
                        angcheck = -np.dot(mito_r[j][0:3] - vec1,mito_r[j][0:3]-mito_r[l][0:3])/(mag(mito_r[j][0:3] - vec1)*mag(mito_r[j][0:3]-mito_r[l][0:3]))
                        if angcheck >= anglecut:
                            pass
                        else:
                            continue
                    if n1temp == -1 and n2temp != -1:
                        for p in range(0,len(mito_r)):
                            if mito_r[p][3] == n2temp:
                                vec2 = mito_r[p][0:3]
                        angcheck = -np.dot(mito_r[l][0:3] - vec2,mito_r[l][0:3]-mito_r[j][0:3])/(mag(mito_r[l][0:3] - vec2)*mag(mito_r[j][0:3]-mito_r[l][0:3]))
                        if angcheck >= anglecut:
                            pass
                        else:
                            continue
                    if n1temp != -1 and n2temp != -1:
                        for p in range(0,len(mito_r)):
                            if mito_r[p][3] == n1temp:
                                vec1 = mito_r[p][0:3]
                            if mito_r[p][3] == n2temp:
                                vec2 = mito_r[p][0:3]
                        angcheck1 = -np.dot(mito_r[j][0:3] - vec1,mito_r[j][0:3]-mito_r[l][0:3])/(mag(mito_r[j][0:3] - vec1)*mag(mito_r[j][0:3]-mito_r[l][0:3]))
                        angcheck2 = -np.dot(mito_r[l][0:3] - vec2,mito_r[l][0:3]-mito_r[j][0:3])/(mag(mito_r[l][0:3] - vec2)*mag(mito_r[j][0:3]-mito_r[l][0:3]))
                        if angcheck1 >= anglecut and angcheck2 >= anglecut:
                            pass
                        else:
                            continue
                
                    c1 = mito_r[j][4]
                    c2 = mito_r[l][4]
                    chain1 = np.where(mito_r[:,4] == c1)[0]
                    chain2 = np.where(mito_r[:,4] == c2)[0]
                    counttemp1 = 0
                    counttemp2 = 0
                    for q in range (1,3):
                        if Neigh_r[j][q] == -1 and counttemp1 == 0:
                            Neigh_r[j][q] = mito_r[l][3]
                            counttemp1 += 1
                        if Neigh_r[l][q] == -1 and counttemp2 == 0:
                            Neigh_r[l][q] = mito_r[j][3]
                            counttemp2 += 1    
                    choices = np.array([c1, c2])
                    lc = np.random.choice(choices)
                    if lc == c1:
                        mito_r[chain2,4] = c1
                    else:
                        mito_r[chain1,4] = c2
    
    #Anterograde-Retrograde Fusion
    for j in range(0,len(mito_a)):
        for l in range(0,len(mito_r)):
            if j >= len(mito_a) or l >= len(mito_r):
                break
            if -1 in Neigh_a[j] and -1 in Neigh_r[l] and mag(mito_a[j][0:3]-mito_r[l][0:3]) <= rcut and mito_a[j][4] != mito_r[l][4]:
                prob = np.random.random()
                if prob<kfus*dt:
                
                    n1temp = -1
                    n2temp = -1
                    for n in range(1,len(Neigh_a[j])):
                        if Neigh_a[j][n] != -1:
                            n1temp = Neigh_a[j][n]
                        if Neigh_r[l][n] != -1:
                            n2temp = Neigh_r[l][n]
                    if n1temp == -1 and n2temp == -1:
                        pass
                    if n1temp != -1 and n2temp == -1:
                        for p in range(0,len(mito_a)):
                            if mito_a[p][3] == n1temp:
                                vec1 = mito_a[p][0:3]
                        angcheck = -np.dot(mito_a[j][0:3] - vec1,mito_a[j][0:3]-mito_r[l][0:3])/(mag(mito_a[j][0:3] - vec1)*mag(mito_a[j][0:3]-mito_r[l][0:3]))
                        if angcheck >= anglecut:
                            pass
                        else:
                            continue
                    if n1temp == -1 and n2temp != -1:
                        for p in range(0,len(mito_r)):
                            if mito_r[p][3] == n2temp:
                                vec2 = mito_r[p][0:3]
                        angcheck = -np.dot(mito_r[l][0:3] - vec2,mito_r[l][0:3]-mito_a[j][0:3])/(mag(mito_r[l][0:3] - vec2)*mag(mito_r[l][0:3]-mito_a[j][0:3]))
                        if angcheck >= anglecut:
                            pass
                        else:
                            continue
                    if n1temp != -1 and n2temp != -1:
                        for p in range(0,len(mito_a)):
                            if mito_a[p][3] == n1temp:
                                vec1 = mito_a[p][0:3]
                        for p in range(0,len(mito_r)):
                            if mito_r[p][3] == n2temp:
                                vec2 = mito_r[p][0:3]
                        angcheck1 = -np.dot(mito_a[j][0:3] - vec1,mito_a[j][0:3]-mito_r[l][0:3])/(mag(mito_a[j][0:3] - vec1)*mag(mito_a[j][0:3]-mito_r[l][0:3]))
                        angcheck2 = -np.dot(mito_r[l][0:3] - vec2,mito_r[l][0:3]-mito_a[j][0:3])/(mag(mito_r[l][0:3] - vec2)*mag(mito_a[j][0:3]-mito_r[l][0:3]))
                        if angcheck1 >= anglecut and angcheck2 >= anglecut:
                            pass
                        else:
                            continue
                
                    ca = mito_a[j][4]
                    cr = mito_r[l][4]
                    choices = np.array([ca, cr])
                    lc = np.random.choice(choices)
                    
                    if lc == ca: #The new chain becomes anterograde
                        r_rem = np.where(mito_r[:,4] == cr)[0]
                        element_to_move = mito_r[r_rem].copy()
                        element_to_move[:, 4] = ca
                        len_prev = len(mito_a)
                        mito_a = np.vstack([mito_a, element_to_move])
                        Neigh_a = np.vstack([Neigh_a, Neigh_r[r_rem]])
                        counttemp = 0
                        for k in range(len_prev,len(mito_a)):
                            for q in range (1,3):
                                if Neigh_a[k][q] == -1 and Neigh_a[k][0] == mito_r[l][3] and counttemp == 0:
                                    Neigh_a[k][q] = mito_a[j][3]
                                    counttemp += 1
                        counttemp = 0
                        for k in range(0,len_prev):
                            for q in range (1,3):
                                if Neigh_a[k][q] == -1 and Neigh_a[k][0] == mito_a[j][3] and counttemp == 0:
                                    Neigh_a[k][q] = mito_r[l][3]
                                    counttemp += 1
                        mito_r = np.delete(mito_r, r_rem, axis=0)
                        Neigh_r = np.delete(Neigh_r, r_rem, axis=0)
                                
                    if lc == cr: #The new chain becomes retrograde
                        a_rem = np.where(mito_a[:,4] == ca)[0]
                        element_to_move = mito_a[a_rem].copy()
                        element_to_move[:, 4] = cr
                        len_prev = len(mito_r)
                        mito_r = np.vstack([mito_r, element_to_move])
                        Neigh_r = np.vstack([Neigh_r, Neigh_a[a_rem]])
                        counttemp = 0
                        for k in range(len_prev,len(mito_r)):
                            for q in range (1,3):
                                if Neigh_r[k][q] == -1 and Neigh_r[k][0] == mito_a[j][3] and counttemp == 0:
                                    Neigh_r[k][q] = mito_r[l][3]
                                    counttemp += 1
                        counttemp = 0
                        for k in range(0,len_prev):
                            for q in range (1,3):
                                if Neigh_r[k][q] == -1 and Neigh_r[k][0] == mito_r[l][3] and counttemp == 0:
                                    Neigh_r[k][q] = mito_a[j][3]
                                    counttemp += 1
                        mito_a = np.delete(mito_a, a_rem, axis=0)
                        Neigh_a = np.delete(Neigh_a, a_rem, axis=0)
                        
    return mito_a,mito_r,Neigh_a,Neigh_r
    
    
    
    