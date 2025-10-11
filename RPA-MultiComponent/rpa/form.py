
import numpy as np
import networkx as nx

def Assemble_F(phi, Flist, Nlist, Nref):
    F = []
    for i in range(len(Flist)):
        F.append(Flist[i]*(Nlist[i]/Nref)*phi[i])
        
    F = np.array(F)
    F = np.sum(F,axis = 0)
    return F


def Sreduce(Sinv,pop_out):
    def pop_row_and_column_3d(matrix, index):
        # Remove the row at the specified index across all layers
        new_matrix = np.delete(matrix, index, axis=1)
        # Remove the column at the specified index across all layers
        new_matrix = np.delete(new_matrix, index, axis=2)
        return new_matrix

    def get_row_excluding_index_3d_numpy(matrix, row_index):
        # Convert the matrix to a NumPy array
        matrix_np = np.array(matrix)
        # Exclude the element at the specified index
        row = np.delete(matrix_np[:, row_index], row_index, axis=1)
        return np.vstack(row.tolist())

    def xTAx(x,A):
        xT = np.transpose(x,axes = (0,2,1))
        return np.matmul(xT,np.matmul(A,x))

    reduced_Sinv = pop_row_and_column_3d(Sinv,pop_out)
    reduced_S = np.linalg.inv(reduced_Sinv)
    Sinv_i = get_row_excluding_index_3d_numpy(Sinv,pop_out)
    shape_Sinv_i = np.shape(Sinv_i)
    Sinv_i = Sinv_i.reshape((shape_Sinv_i[0],shape_Sinv_i[1],1))
    return Sinv[:,pop_out,pop_out]-np.squeeze(xTAx(Sinv_i,reduced_S))

def checkphase_learning(detSinv):
    # redo of function where 
    is_negative = detSinv <= 0.0

    if np.prod(is_negative):
        return 0

    if np.any(is_negative):
        if detSinv[0] <= 0.0 and np.argmin(detSinv) == 0:
            return 1
        elif detSinv[0] <= 0.0 and np.argmin(detSinv) != 0:
            return 2
        else:
            return 2
    return 0


def checkphase(detSinv):
    # redo of function where 
    is_negative = detSinv <= 0.0
    if np.any(is_negative):
        if detSinv[0] <= 0.0 and np.argmin(detSinv) == 0:
            return 1
        elif detSinv[0] <= 0.0 and np.argmin(detSinv) != 0:
            return 3
        else:
            return 2
    return 0

# a better version of this will be better if we add surfactants and other stuff
def obtain_philist(phi_p, phio, species):
    if species == 2:
        phi_S = 1 - phio-phi_p
        phi_N = phio
        phi = np.array([phi_p, phi_S, phi_N])
    elif species == 3:
        phi_S = phio
        phi_N = 1 - phio-phi_p
        phi = np.array([phi_p, phi_S, phi_N])
    return phi
def ReportPhase(phase):
    if phase == 0:
        return 'Mix'
    elif phase == 1:
        return 'Macro'
    elif phase==3:
        return 'Macro/Micro'
    else:
        return 'Micro'

def find_spinodal(phi_min,phi_max,dphi,species,Nlist,Nref,Flist,Glist,U,dphi_p,refinement,detS_method = True,Selement = 0):
    #this section is pretty general
    #1. Compute the structure factor
    #2. Compute the inverse of the structure factor
    #3. Compute the determinant of the inverse of the structure factor
    #4. Check if the determinant is negative
    #5. If it is negative, then we have a spinodal point we label 0 (mix) 1 (macro) 2 (micro)
    tol = 1e-5 #check if we became a 2 comp system

    spinodal_loc = []
    phi_list = np.arange(phi_min, phi_max+1e-6, dphi)
    phistore = np.zeros(len(Glist))
    for i, phio in enumerate(phi_list):
        phi_p = 1e-6
        #this section needs to be generalized
        count=0
        while phi_p < 1.0-phio:
            if count>0:
                phistore *= 0
                phistore += phi
                phi_p += dphi_p
            phi = obtain_philist(phi_p, phio, species)
            S = Assemble_F(phi, Flist, Nlist, Nref, Glist)
            try:
                Sinv = np.linalg.inv(S)+U
            except:
                continue
            if detS_method:
                checkSinv = np.linalg.det(Sinv)
            else:
                checkSinv = Sreduce(Sinv,Selement)
            phase = checkphase(checkSinv)
            count+=1

            if phase != 0:
                # break
                #restore old phi
                if refinement!=0:
                    for j in range(refinement):
                        phi *= 0
                        phi += phistore
                        phi_p = phi[0]

                        dphi_pr = dphi_p/(10**j) 
                        count=0
                        while phi_p < 1.0-phio:
                            
                            if count>0:            
                                phistore *= 0
                                phistore += phi
                                phi_p += dphi_pr
                            phi = obtain_philist(phi_p, phio, species)
                            S = Assemble_F(phi, Flist, Nlist, Nref, Glist)
                            try:
                                Sinv = np.linalg.inv(S)+U
                            except:
                                continue
                            if detS_method:
                                checkSinv = np.linalg.det(Sinv)
                            else:
                                checkSinv = Sreduce(Sinv,Selement)

                            phase = checkphase(checkSinv)
                            count+=1
                            if phase != 0:
                                break
                    #found spinodal break!
                break
        skiplogic = False
        for j in range(len(Glist)):
            if np.abs(phi[j])<tol:
                skiplogic = True
        if skiplogic:
            continue
        temp = [phi[0], phi[1], phi[2], phase]
        spinodal_loc.append(temp)
    return spinodal_loc

def generate_grid(gridpoints,Nlist,Nref,Flist,Glist,U):
    #this section is pretty general
    #1. Compute the structure factor
    #2. Compute the inverse of the structure factor
    #3. Compute the determinant of the inverse of the structure factor
    #4. Check if the determinant is negative
    #5. If it is negative, then we have a spinodal point we label 0 (mix) 1 (macro) 2 (micro)
    phase_loc = []
    for i, phi in enumerate(gridpoints):
        S = Assemble_F(phi, Flist, Nlist, Nref, Glist)
        try:
            Sinv = np.linalg.inv(S)+U
        except:
            continue
        detSinv = np.linalg.det(Sinv)
        phase = checkphase(detSinv)
        temp = phi.tolist()
        temp.append(phase)

        phase_loc.append(temp)
    return np.vstack(phase_loc)

def generate_grid_return_Sinv(gridpoints,Nlist,Nref,Flist,Glist,U):
    #this section is pretty general
    #1. Compute the structure factor
    #2. Compute the inverse of the structure factor
    #3. Compute the determinant of the inverse of the structure factor
    #4. Check if the determinant is negative
    #5. If it is negative, then we have a spinodal point we label 0 (mix) 1 (macro) 2 (micro)
    phase_loc = []
    for i, phi in enumerate(gridpoints):
        S = Assemble_F(phi, Flist, Nlist, Nref, Glist)
        try:
            Sinv = np.linalg.inv(S)+U
        except:
            continue
        detSinv = np.linalg.det(Sinv)
        phase = checkphase(detSinv)
        data = {'phi':phi, 'Sinv':Sinv,'phase':phase,'phase_str':ReportPhase(phase)}
        phase_loc.append(data)
    return phase_loc


def find_spinodal_gen(s1,s2,phi_min,phi_max,dphi1,dphi2,Nlist,Nref,Flist,Glist,U,refinement,detS_method = True,Selement = 0):
    #species should be set to fixed
    #this section is pretty general
    #1. Compute the structure factor
    #2. Compute the inverse of the structure factor
    #3. Compute the determinant of the inverse of the structure factor
    #4. Check if the determinant is negative
    #5. If it is negative, then we have a spinodal point we label 0 (mix) 1 (macro) 2 (micro)    
    spinodal_loc = []
    phi_list = np.arange(phi_min, phi_max+1e-6, dphi1)
    phistore = np.zeros(len(Glist))
    tol = 1e-5 #check if we became a 2 comp system

    for i, phio in enumerate(phi_list):
        phi_search = 1e-6
        #this section needs to be generalized
        count=0
        while phi_search < 1.0-phio:
            if count>0:
                phistore *= 0
                phistore += phi
                phi_search += dphi2
            phi = obtain_philist(s1,s2,phi_search,phio)
            S = Assemble_F(phi, Flist, Nlist, Nref, Glist)
            try:
                Sinv = np.linalg.inv(S)+U
            except:
                continue
            if detS_method:
                checkSinv = np.linalg.det(Sinv)
            else:
                checkSinv = Sreduce(Sinv,Selement)
            phase = checkphase(checkSinv)
            count+=1
            maxcount = 10
            if phase != 0:
                # break
                #restore old phi
                if refinement!=0:
                    for j in range(refinement):
                        phi *= 0
                        phi += phistore
                        phi_search = phi[0]

                        dphi_search_r = dphi2/(10**j) 
                        count=0
                        while phi_search < 1.0-phio:
                            
                            if count>0:            
                                phistore *= 0
                                phistore += phi
                                phi_search += dphi_search_r
                            phi = obtain_philist(s1,s2,phi_search,phio)
                            S = Assemble_F(phi, Flist, Nlist, Nref, Glist)
                            try:
                                Sinv = np.linalg.inv(S)+U
                            except:
                                continue
                            if detS_method:
                                checkSinv = np.linalg.det(Sinv)
                            else:
                                checkSinv = Sreduce(Sinv,Selement)

                            phase = checkphase(checkSinv)
                            count+=1
                            if phase != 0:
                                break
                    #found spinodal break!
                break
        skiplogic = False
        for j in range(len(Glist)):
            if np.abs(phi[j])<tol:
                skiplogic = True
        if skiplogic:
            continue
        temp = phi.tolist()
        temp.append(phase)
        spinodal_loc.append(temp)
    return spinodal_loc

