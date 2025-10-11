import numpy as np
import sys
sys.path.append('../../../')
from rpa.arch import *
from rpa.form import *
from rpa.plot import *
from rpa.misc import *
from rpa.chain_tracker import *
from rpa.interact import *
from Misc import *
from scipy.interpolate import CubicSpline
from scipy.optimize import fsolve
from multiprocessing import Pool
from copy import deepcopy
from scipy.spatial import Delaunay
from sklearn.cluster import KMeans
import multiprocessing
# ok so we will initially use a SNIPS simulations to generate the data
# eventually we move to Charles' system, in that case we need a way to convert our system to his by setting the nonsolvent equal to zero and zero the Jacobian.
# In this case we should add the feature where any parameter that is set should be punched out, we do not want to pay the computational cost of calculating the Jacobian for a parameter that is not used.

# Things to try:
# 1. Use the filtered map to the do the matching
# 2. use the unfiltered map (that does not use thresholding) to do the matching
# 3. Use weighted cross entropy loss 
# 4. I need to revisit the loss function here to make sure it uses one-hot encoding 


def find_phase_boundaries(compositions,b_allboundary = True,class_1 = 0,class_2 = 1):
    # Extract compositions and classifications
    compositions_xy = compositions[:, :2]
    classifications = compositions[:, -1]

    # Perform Delaunay triangulation
    tri = Delaunay(compositions_xy)
    class_3 = 1
    if class_1==0 and class_2==1:
        class_3 = 2
    elif class_1 ==1 and class_2==0:
        class_3 = 2
    elif class_1==1 and class_2==2:
        class_3 = 0
    elif class_1==1 and class_2==2:
        class_3 = 0
    # Initialize a set to store phase boundaries
    phase_boundaries = set()
    midpoints = []
    # Iterate through the triangles
    for simplex in tri.simplices:
        # Get the vertices of the triangle
        v0, v1, v2 = simplex

        # Get the classifications of the vertices
        class_v0 = classifications[v0]
        class_v1 = classifications[v1]
        class_v2 = classifications[v2]

        # Check if vertices belong to different phases
        # Check if edge 1 is a phase boundary
        if b_allboundary:

            if class_v0 != class_v1:
                # Mark edge 1 as a phase boundary
                edge1 = tuple(sorted((v0, v1)))
                phase_boundaries.add(edge1)
                # Calculate and store midpoint of edge 1
                midpoints.append((compositions_xy[edge1[0]] + compositions_xy[edge1[1]]) / 2)

            # Check if edge 2 is a phase boundary
            if class_v1 != class_v2:
                # Mark edge 2 as a phase boundary
                edge2 = tuple(sorted((v1, v2)))
                phase_boundaries.add(edge2)
                # Calculate and store midpoint of edge 2
                midpoints.append((compositions_xy[edge2[0]] + compositions_xy[edge2[1]]) / 2)

            # Check if edge 3 is a phase boundary
            if class_v2 != class_v0:
                # Mark edge 3 as a phase boundary
                edge3 = tuple(sorted((v2, v0)))
                phase_boundaries.add(edge3)
                # Calculate and store midpoint of edge 3
                midpoints.append((compositions_xy[edge3[0]] + compositions_xy[edge3[1]]) / 2)

        else:
            if class_v0 != class_v1 and class_v0 != class_3 and class_v1 != class_3:
                # Mark edge 1 as a phase boundary
                edge1 = tuple(sorted((v0, v1)))
                phase_boundaries.add(edge1)
                # Calculate and store midpoint of edge 1
                midpoints.append((compositions_xy[edge1[0]] + compositions_xy[edge1[1]]) / 2)

            # Check if edge 2 is a phase boundary
            if class_v1 != class_v2 and class_v1 != class_3 and class_v2 != class_3:
                # Mark edge 2 as a phase boundary
                edge2 = tuple(sorted((v1, v2)))
                phase_boundaries.add(edge2)
                # Calculate and store midpoint of edge 2
                midpoints.append((compositions_xy[edge2[0]] + compositions_xy[edge2[1]]) / 2)

            # Check if edge 3 is a phase boundary
            if class_v2 != class_v0 and class_v2 != class_3 and class_v0 != class_3:
                # Mark edge 3 as a phase boundary
                edge3 = tuple(sorted((v2, v0)))
                phase_boundaries.add(edge3)
                # Calculate and store midpoint of edge 3
                midpoints.append((compositions_xy[edge3[0]] + compositions_xy[edge3[1]]) / 2)

    midpoints = np.vstack(midpoints)
    midpoints = np.hstack((midpoints,(1-np.sum(midpoints,axis = 1)).reshape(-1,1)))
    return phase_boundaries, midpoints

def reduce_points(compositions, n_clusters):
    # Perform k-means clustering
    kmeans = KMeans(n_clusters=n_clusters)
    kmeans.fit(compositions)
    cluster_centers = kmeans.cluster_centers_
    
    return cluster_centers

def convert_to_one_hot(labels, num_classes):
    """
    Convert a list of class labels to one-hot encoding.
    
    Parameters:
        labels (list): List of class labels.
        num_classes (int): Total number of classes.
    
    Returns:
        numpy.ndarray: One-hot encoded labels.
    """
    labels = np.asarray(labels, dtype=int)
    one_hot_labels = np.zeros((len(labels), num_classes))
    one_hot_labels[np.arange(len(labels)), labels] = 1
    return one_hot_labels

def L1_regularization(x,alpha):
    return alpha*np.sum(np.abs(x))
def L2_regularization(x,alpha):
    return alpha*np.sum(np.square(x))

def create_interaction_list(_setinteract,_x,_xinteract,zetavalue=1e5):
    interactions = []        
    for interact,values in zip(_xinteract,_x):
        interactions.append({'type':'chi',0:interact[0],1:interact[1],'value':values})
    
    for interact in _setinteract:
        interactions.append({'type':'chi',0:interact[0],1:interact[1],'value':interact['value']})
    interactions.append({'type':'zeta','value':zetavalue})
    return interactions

def process_grid_row(args):
    i, phi_p_i, phi_s_i, interactions, flist, karray, nref, args_chain_track = args
    phi_list = [phi_p_i, phi_s_i, 1 - phi_p_i - phi_s_i]
    chain_tracker = TrackChains(args_chain_track['Glist'], args_chain_track['phi_list'], \
                                args_chain_track['species_to_index'], args_chain_track['charge_to_index'])
    chain_tracker.update_phi(phi_list)
    U = return_interaction_matrix(chain_tracker, interactions, karray)
    U = U[0, :, :]
    phi_list_temp = chain_tracker.return_list(phi_list)
    f_temp = chain_tracker.downsizeFlist(flist)
    F = Assemble_F(phi_list_temp, f_temp, chain_tracker.getNlist(), nref)
    chain_tracker.restore()
    try:
        Sinv = np.linalg.inv(F) + U
    except:
        chain_tracker.restore()
        return 0
    phase = checkphase_learning(np.linalg.det(Sinv))
    return i, phase

def getMap_parallel(interactions, flist, karray, phi_p, phi_s, nref, args_chain_track,num_processes):
    grid_shape = np.shape(phi_p)
    phaselist_det = np.zeros((grid_shape[0]))

    with Pool(processes=num_processes) as pool:
        args_list = [(i, phi_p[i], phi_s[i], interactions, flist, karray, nref, args_chain_track) for i in range(grid_shape[0])]
        results = pool.imap(process_grid_row, args_list)

        # Iterate through the results and update the phaselist_det accordingly while preserving the order
        for i, phase in results:
            phaselist_det[i] = phase

    return phaselist_det

def getMap(_Interactions,_Flist,_Chaintracker,_karray,_Phi_P,_Phi_S,_Nref):
    grid_shape = np.shape(_Phi_P)
    phaselist_det = np.zeros((grid_shape[0]))

    for i in range(grid_shape[0]):
        phi_list = [_Phi_P[i],_Phi_S[i],1-_Phi_P[i]-_Phi_S[i]]
        _Chaintracker.update_phi(phi_list)
        U = return_interaction_matrix(_Chaintracker,_Interactions,_karray)
        U = U[0,:,:]
        phi_list_temp = _Chaintracker.return_list(phi_list)
        Ftemp = _Chaintracker.downsizeFlist(_Flist)
        F = Assemble_F(phi_list_temp,Ftemp,_Chaintracker.getNlist(),_Nref)
        _Chaintracker.restore()
        try:
            Sinv = np.linalg.inv(F)+U
        except:
            _Chaintracker.restore()
            continue
        phase = checkphase_learning(np.linalg.det(Sinv))
        phaselist_det[i] = phase
    return phaselist_det


def getSK(_Interactions,_Flist,_Chaintracker,_karray,_Phi_P,_Phi_S,_Nref):
    grid_shape = np.shape(_Phi_P)
    Sinvlist = []
    for i in range(grid_shape[0]):
        phi_list = [_Phi_P[i],_Phi_S[i],1-_Phi_P[i]-_Phi_S[i]]
        _Chaintracker.update_phi(phi_list)
        U = return_interaction_matrix(_Chaintracker,_Interactions,_karray)
        U = U[0,:,:]
        phi_list_temp = _Chaintracker.return_list(phi_list)
        Ftemp = _Chaintracker.downsizeFlist(_Flist)
        F = Assemble_F(phi_list_temp,Ftemp,_Chaintracker.getNlist(),_Nref)
        _Chaintracker.restore()
        try:
            Sinv = np.linalg.inv(F)+U
        except:
            _Chaintracker.restore()
            continue
        Sinvlist.append(Sinv)
    return Sinvlist



def getMap_ABS(_Interactions,_Flist,_Chaintracker,_karray,_fA,_fAlist,_Phi_p,_Nref):
    grid_shape = np.shape(_Phi_p)
    phaselist_det = np.zeros((grid_shape[0]))
    
    for i in range(grid_shape[0]):
        loc = np.where(_fAlist==_fA[i])[0][0]
        phi_list = [0]*(len(_fAlist)+1)

        phi_list[loc] = _Phi_p[i]
        phi_list[-1] = 1-_Phi_p[i]
        _Chaintracker.update_phi(phi_list)
        U = return_interaction_matrix(_Chaintracker,_Interactions,_karray)
        U = U[0,:,:]
        phi_list_temp = _Chaintracker.return_list(phi_list)
        Ftemp = _Chaintracker.downsizeFlist(_Flist)
        F = Assemble_F(phi_list_temp,Ftemp,_Chaintracker.getNlist(),_Nref)
        _Chaintracker.restore()
        try:
            Sinv = np.linalg.inv(F)+U
        except:
            _Chaintracker.restore()
            continue
        phase = checkphase_learning(np.linalg.det(Sinv))
        phaselist_det[i] = phase
    return phaselist_det
def getMap_ABS_alt(_Interactions,_Flist,_Chaintracker_list,_karray,_fA,_fAlist,_Phi_p,_Nref):
    tempstore = []
    index = []
    for i, fA in enumerate(_fAlist):
        loc = np.where(_fA==fA)[0]

        for j,index in enumerate(loc):

            temp_phi_p = _Phi_p[index]
            phi_list = [0]*(len(_fAlist)+1)
            phi_list[i] = _Phi_p[index]
            phi_list[-1] = 1-_Phi_p[index]
            _Chaintracker_list[i].update_phi(phi_list)
            U = return_interaction_matrix(_Chaintracker_list[i],_Interactions,_karray)
            U = U[0,:,:]
            phi_list_temp = _Chaintracker_list[i].return_list(phi_list)
            Ftemp = _Chaintracker_list[i].downsizeFlist(_Flist)
            F = Assemble_F(phi_list_temp,Ftemp,_Chaintracker_list[i].getNlist(),_Nref)
            _Chaintracker_list[i].restore()
            try:
                Sinv = np.linalg.inv(F)+U
            except:
                _Chaintracker_list[i].restore()
                continue
            phase = checkphase_learning(np.linalg.det(Sinv))
            #row in fA list and phi_p list
            t_index = np.where((_fA == fA) & (_Phi_p == temp_phi_p))[0][0]
            tempstore.append([t_index,phase])
    tempstore = np.vstack(tempstore)
    return tempstore[tempstore[:,0],1]    


def process_grid_row_charles(args):
    i, fA_i, fAlist, phi_p_i, interactions, flist, karray, nref, args_chain_track = args
    loc = np.where(fAlist == fA_i)[0][0]
    phi_list = [0] * (len(fAlist) + 1)
    phi_list[loc] = phi_p_i
    phi_list[-1] = 1-phi_p_i

    chain_tracker = TrackChains(args_chain_track['Glist'], args_chain_track['phi_list'], \
                                args_chain_track['species_to_index'], args_chain_track['charge_to_index'])
    chain_tracker.update_phi(phi_list)
    U = return_interaction_matrix(chain_tracker, interactions, karray)
    U = U[0, :, :]
    phi_list_temp = chain_tracker.return_list(phi_list)
    f_temp = chain_tracker.downsizeFlist(flist)
    F = Assemble_F(phi_list_temp, f_temp, chain_tracker.getNlist(), nref)
    chain_tracker.restore()
    try:
        Sinv = np.linalg.inv(F) + U
    except:
        chain_tracker.restore()
        return 0
    phase = checkphase_learning(np.linalg.det(Sinv))
    return i, phase


def worker(task):
    i, fA, _fA, _fAlist, _Phi_p, _Chaintracker_list, _Interactions, _karray, _Flist, _Nref = task
    loc = np.where(_fA == fA)[0]
    results = []
    for j, index in enumerate(loc):
        temp_phi_p = _Phi_p[index]
        phi_list = [0] * (len(_fAlist) + 1)
        phi_list[i] = _Phi_p[index]
        phi_list[-1] = 1 - _Phi_p[index]
        _Chaintracker_list[i].update_phi(phi_list)
        U = return_interaction_matrix(_Chaintracker_list[i], _Interactions, _karray)
        U = U[0,:,:]
        phi_list_temp = _Chaintracker_list[i].return_list(phi_list)
        Ftemp = _Chaintracker_list[i].downsizeFlist(_Flist)
        F = Assemble_F(phi_list_temp, Ftemp, _Chaintracker_list[i].getNlist(), _Nref)
        _Chaintracker_list[i].restore()
        try:
            Sinv = np.linalg.inv(F) + U
        except:
            _Chaintracker_list[i].restore()
            continue
        phase = checkphase_learning(np.linalg.det(Sinv))
        t_index = np.where((_fA == fA) & (_Phi_p == temp_phi_p))[0][0]
        results.append([t_index, phase])
    return results

def getMap_ABS_parallel(_Interactions, _Flist, _Chaintracker_list, _karray, _fA, _fAlist, _Phi_p, _Nref, num_processes):
    tasks = [(i, fA, _fA, _fAlist, _Phi_p, _Chaintracker_list, _Interactions, _karray, _Flist, _Nref) for i, fA in enumerate(_fAlist)]
    if num_processes == -1:
        num_processes = multiprocessing.cpu_count() - 1
    pool = Pool(processes=num_processes)
    results = pool.map(worker, tasks)
    pool.close()
    pool.join()
    tempstore = np.vstack([item for sublist in results for item in sublist])
    return tempstore[tempstore[:, 0].astype(int), 1]


def getSK_ABS(interactions, flist, chain_tracker, karray, fA, fAlist, phi_p, nref):
    grid_shape = np.shape(phi_p)
    Sinvlist = []
    for i in range(grid_shape[0]):
        loc = np.where(fAlist == fA[i])[0][0]
        phi_list = [0] * (len(fAlist) + 1)

        phi_list[loc] = phi_p[i]
        phi_list[-1] = 1-phi_p[i]
        chain_tracker.update_phi(phi_list)
        U = return_interaction_matrix(chain_tracker, interactions, karray)
        U = U[0, :, :]
        phi_list_temp = chain_tracker.return_list(phi_list)
        Ftemp = chain_tracker.downsizeFlist(flist)
        F = Assemble_F(phi_list_temp, Ftemp, chain_tracker.getNlist(), nref)
        chain_tracker.restore()
        try:
            Sinv = np.linalg.inv(F) + U
        except:
            chain_tracker.restore()
            continue
        Sinvlist.append(Sinv)
    return Sinvlist

class rpa_map_ABS():
    def __init__(self,N,fAlist,bA = 1.0,bB = 1.0,args = {},compress = False,zeta_set = 1.0):
        # theere will be cases where there are multiple type of chains
        speciesA = 'A'
        speciesB = 'B'
        speciesS = 'S'
        self.species_list = [speciesA,speciesB,speciesS]
        species_to_index = {speciesA:0,speciesB:1,speciesS:2}
        #mapping should be ok to keep
        charge_to_index = {0:0}
        Glist = []
        self.chain_id = []
        self.fAlist = fAlist
        for fA in self.fAlist:
            NA = int(N*fA)
            NB = N-NA
            Glist.append(create_block_copolymer([NA,NB],[speciesA,speciesB],[0,0]))
            self.chain_id.append('AB_'+str(fA))
        Glist.append(create_salt_solvent(0,speciesS))
        self.chain_id.append('S')
        self.blist = [bA,bB,1.0]
        phi_list = len(Glist)*[1/len(Glist)]
        self.store_x = []
        
        kpoints = 1000
        self.zeta = 1e5
        self.karray = np.linspace(1e-3,10,kpoints) # linspace is better with selection of local minimum due to spline fitting
        self.Nref =1
        self.ChainTracker = TrackChains(Glist,phi_list,species_to_index,charge_to_index)
        self.ChainTracker_list = []
        for fA in self.fAlist:
            self.ChainTracker_list.append(TrackChains(Glist,phi_list,species_to_index,charge_to_index))
        self.args_chain_track = {'Glist':Glist,'species_to_index':species_to_index,'charge_to_index':charge_to_index,'phi_list':phi_list}
        self.initalization = Initialize(Glist,species_to_index,charge_to_index,self.karray,self.blist)
        self.static_interact = []

        #will speed up large chain explorations
        if 'load_form_factor' in args:
            if args['load_form_factor']:
                print(f"Attempting to load: {args['filename']}")
                try: 
                    self.Flist = self.initalization.load_form_factor(args['filename'])
                    if self.Flist is None:
                        print('Error only AB-Polymer and Solvent systems supported defined by ')
                        sys.exit()

                except:
                    print('Error only AB-Polymer and Solvent systems supported')
                    sys.exit()
            else:
                print('Error only AB-Polymer and Solvent systems supported')
                sys.exit()
        else:
            self.Flist = self.initalization.generate_form_factor(args['export_form_factor'],args['export_filename'])
        self.interaction_list = [['A','B'],['A','S'],['B','S']]
        self.store_interactions = []
    
        self.cost = 1e5
        self.use_probablity = False
        self.set_interact_list = []
        self.compress = False
        self.species_smear_length = {}
        if compress:
            self.compress = True
            self.zeta = zeta_set
        self.smear = 0.0

    def reset_cost(self):
        self.cost = 1e5
    def set_interactions(self,set_interact_list):
        self.set_interact_list = set_interact_list

    def reset_interactions(self):
        self.set_interact_list = []

    def set_loss_function(self,loss_function):
        self.loss_function = loss_function
    
    def set_probablity(self,use_probablity = True):
        self.use_probablity = use_probablity

    def CostFunction(self,x, x_interact_list, y_map_true,classes = 3,parallel = False,processes = 2,verbose = False,regularization = L2_regularization,alpha = 1e-3,printloss = False):
        #x is the chi parameters that are optimized
        #Phi_p is the polymer volume fraction
        #Phi_s is the solvent volume fraction
        #set_interact is the interaction matrix
        #interact_list is the list of interactions that are set
        #this function will return the cost function
        

        #x 
        self.smear = 0.0
        if self.compress:
            #chiAB,chiAS,chiBS...
            
            #last entry is the smearing
            set_len = len(self.set_interact_list)
            x = x[0:(3-set_len)]
            self.smear = x[-1]

        fA = y_map_true[:,0]
        Phi_p = y_map_true[:,1]
        if not self.use_probablity:
            y_true = y_map_true[:,2] #data does not have redundent column
            if classes==2:
                loc = np.where(y_true==2)[0]
                y_true[loc] = 1
            y_true_onehot = convert_to_one_hot(y_true,classes)
        else:
            y_true_onehot = y_map_true[:,2:] #data does not have redundent column
        self.interactions = []        
        for interact,values in zip(x_interact_list,x):
            self.interactions.append({'type':'chi',0:interact[0],1:interact[1],'value':values,'smear_length':self.smear})
        
        for interact in self.set_interact_list:
            self.interactions.append({'type':'chi',0:interact[0],1:interact[1],'value':interact['value'],'smear_length':self.smear})
        self.interactions.append({'type':'zeta','value':self.zeta,'smear_length':self.smear})
        #get the map
        if parallel:
            phases = getMap_ABS_parallel(self.interactions,self.Flist,self.ChainTracker_list,self.karray,fA,self.fAlist,Phi_p,self.Nref,processes)
        else:
            phases = getMap_ABS(self.interactions,self.Flist,self.ChainTracker,self.karray,fA,self.fAlist,Phi_p,self.Nref)
        if classes==2:
            loc = np.where(phases==2)[0]
            phases[loc] = 1

        y_pred_onehot = convert_to_one_hot(phases,classes)
        loss = self.loss_function(y_true_onehot,y_pred_onehot)

        #if regularazation is not none then add the regularization term
        if regularization is not None:
            loss += regularization(x,alpha)

        if self.cost>loss:
            self.store_x = x
            self.cost = loss
            
            self.store_interactions = []
            for interact,values in zip(x_interact_list,x):
                self.store_interactions.append({'type':'chi',0:interact[0],1:interact[1],'value':values,'smear_length':self.smear})
                
            for interact in self.set_interact_list:
                self.store_interactions.append({'type':'chi',0:interact[0],1:interact[1],'value':interact['value'],'smear_length':self.smear})
        if verbose:

            return loss,y_true,phases,y_true_onehot,y_pred_onehot,self.interactions
        if printloss:
            print(loss)
        return loss
    def return_store_interactions(self):
        return self.store_interactions

    def returnMap(self,interactions,phi,parallel = False,processes = 2):
        fA = phi[:,0]
        Phi_p = phi[:,1]
        if parallel:
            phase = getMap_ABS_parallel(interactions,self.Flist,self.ChainTracker_list,self.karray,fA,self.fAlist,Phi_p,self.Nref,processes)
        else:
            phase = getMap_ABS_alt(interactions,self.Flist,self.ChainTracker_list,self.karray,fA,self.fAlist,Phi_p,self.Nref)
        return np.vstack((phi.T,phase)).T
    
    def returnSK(self,interactions,phi):
        try:
            fA = phi[:,0]
            Phi_p = phi[:,1]
        except:
            fA = phi[0]
            Phi_p = phi[1]  
        SKlist = getSK_ABS(interactions,self.Flist,self.ChainTracker,self.karray,fA,self.fAlist,Phi_p,self.Nref)

        return SKlist
    
    def return_internalMap(self,phi,parallel = False,processes = 2):
        fA = phi[:,0]
        Phi_p = phi[:,1]
        self.interactions = deepcopy(self.store_interactions)
        self.interactions.append({'type':'zeta','value':self.zeta,'smear_length':self.smear})
        if parallel:
            phase = getMap_ABS_parallel(self.interactions,self.Flist,self.ChainTracker_list,self.karray,fA,self.fAlist,Phi_p,self.Nref,processes)
        else:
            phase = getMap_ABS_alt(self.interactions,self.Flist,self.ChainTracker,self.karray,fA,self.fAlist,Phi_p,self.Nref)
        return np.vstack((phi.T,phase)).T
    def returnMatrix(self):
        U = return_interaction_matrix(self.ChainTracker,self.store_interactions,self.karray)
        U = U[0, :, :]
        return U
    def return_cost(self):
        return self.cost
    def return_x(self):
        return self.store_x
    def returnLoss(self,y_true,y_pred,class_num = 3):
        y_true_onehot = convert_to_one_hot(y_true,class_num)
        y_pred_onehot = y_pred.copy()
        if not self.use_probablity:
            y_pred_onehot = convert_to_one_hot(y_pred,class_num)
        return self.loss_function(y_true_onehot,y_pred_onehot)

class CrossEntropyLoss():
    def __init__(self):
        self.use_beta = False  
        self.beta = 0.0
        self.use_focal = False
        self.gamma = 0.0
        self.use_weight = False
    def __call__(self, y_true, y_pred):
        if self.use_beta:
            return np_multiclass_cross_entropy_loss_beta(y_true, y_pred, self.beta)
        elif self.use_weight:
            return np_multiclass_cross_entropy_loss_ratio(y_true, y_pred)
        elif self.use_focal:
            return np_multiclass_focal_loss(y_true, y_pred, self.beta, self.gamma)
        else:
            return np_multiclass_cross_entropy_loss(y_true, y_pred)
    def set_beta(self, beta):
        self.beta = beta
        self.focal = False
        self.use_beta = True
        self.use_weight = False
        
    def set_weight(self, weight = True):
        self.focal = False
        self.use_beta = False
        self.use_weight = weight
        
    def set_focal(self,beta,gamma):
        self.use_focal = True
        self.use_beta = False
        self.use_weight = False
        self.beta = beta
        self.gamma = gamma

def np_multiclass_cross_entropy(y_true, y_pred):    
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    # Compute the ratio of the largest class to each class
    # Compute cross-entropy loss without class weights
    return -(y_true * np.log(y_pred)) 


def include_weight(y_true, y_pred, class_matrix):
    loss_array = np_multiclass_cross_entropy(y_true, y_pred)
    loss = np.sum(loss_array*class_matrix,axis = 1)
    return np.sum(loss)

def np_multiclass_focal_loss(y_true, y_pred, beta, gamma):
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    num_samples = y_true.shape[0]

    # Compute cross-entropy loss
    ce_loss = np_multiclass_cross_entropy(y_true, y_pred)
    
    class_counts = np.sum(y_true, axis=0)

    class_weights = (1 -beta)  / (1 - np.power(beta, class_counts))
    if beta==0:
        class_weights = np.ones_like(class_counts)
    class_matrix = np.vstack([class_weights]*num_samples)
    if beta==0:
        beta = np.ones_like(class_counts)    

    # Compute p_t
    p_t = np.where(y_true == 1, y_pred, 1 - y_pred)
    
    # Compute focal loss
    focal_loss = class_weights * (1 - p_t) ** gamma * ce_loss
    
    return np.mean(np.sum(focal_loss, axis=1))

def np_multiclass_cross_entropy_loss(y_true, y_pred):
    """
    Computes the class-dependent weighted multiclass cross-entropy loss using NumPy.
    
    Parameters:
        y_true (numpy.ndarray): True labels, one-hot encoded.
        y_pred (numpy.ndarray): Predicted probabilities for each class.
    
    Returns:
        float: Weighted cross-entropy loss.
    """
    num_samples = y_true.shape[0]
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss_array = np_multiclass_cross_entropy(y_true, y_pred)
    loss = np.sum(loss_array, axis=1)    
    return np.sum(loss)/num_samples

def np_multiclass_cross_entropy_loss_beta(y_true, y_pred, beta):
    """
    Computes the class-dependent weighted multiclass cross-entropy loss using NumPy.
    
    Parameters:
        y_true (numpy.ndarray): True labels, one-hot encoded.
        y_pred (numpy.ndarray): Predicted probabilities for each class.
        beta (float): A parameter controlling the weight adjustment.
    
    Returns:
        float: Weighted cross-entropy loss.
    """
    num_samples = y_true.shape[0]
    
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    class_counts = np.sum(y_true, axis=0)
    
    class_weights = np.zeros_like(class_counts)
    for i in range(len(class_counts)):
        
        if class_counts[i] == 0:
            class_weights[i] = 1
        else:
            class_weights[i] = (1 - beta) / (1 - np.power(beta, class_counts[i]))
    if beta==0:
        class_weights = np.ones_like(class_counts)
    class_matrix = np.vstack([class_weights]*num_samples)
    if beta==0:
        beta = np.ones_like(class_counts)    
    # Compute cross-entropy loss without class weights
    return include_weight(y_true, y_pred, class_matrix)/num_samples

def np_multiclass_cross_entropy_loss_ratio(y_true, y_pred):
    """
    Computes the class-dependent weighted multiclass cross-entropy loss using NumPy.
    
    Parameters:
        y_true (numpy.ndarray): True labels, one-hot encoded.
        y_pred (numpy.ndarray): Predicted probabilities for each class.
    
    Returns:
        float: Weighted cross-entropy loss.
    """
    num_samples = y_true.shape[0]
    
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    
    # Compute the ratio of the largest class to each class
    class_weights = np.max(np.sum(y_true, axis=0)) / np.sum(y_true, axis=0)

    class_matrix = np.vstack([class_weights]*num_samples)
    return include_weight(y_true, y_pred, class_matrix)/num_samples





def Assemble_List(x,N):
    x = []
    x.append(0)
    for i in range(N-1):
        x.append(int(i*len(x)/N))
    x.append(len(x)-1)
    return x

def GetClosestIndex(xlist,x0):
    return np.argmin(np.abs(xlist-x0))
def SecondDerativeTest(d2S2dx,x0):
    if d2S2dx(x0) > 0:
        return True
    else:
        return False
    
def invert_dict(d):
    inverted_dict = {v: k for k, v in d.items()}
    return inverted_dict
        

class SplineHelper():
    def __init__(self,karray,Sreg):
        self.karray = karray
        Sreg = Sreg
        self.karray_mirror = np.concatenate([-karray[::-1],karray])
        Sreg_mirror = np.concatenate([Sreg[::-1],Sreg])
        CS = CubicSpline(self.karray_mirror,Sreg_mirror)
        dSrg = CS.derivative()
        self.d2Srg = dSrg.derivative()
        initial_guess = Assemble_List(self.karray_mirror,4)
        self.roots = fsolve(dSrg,initial_guess)
        
    def get_kstar(self):
        for i in range(len(self.roots)):
            index_1 = GetClosestIndex(self.karray_mirror,self.roots[i])
            index_2 = GetClosestIndex(self.karray_mirror,-self.roots[i])
            if SecondDerativeTest(self.d2Srg,self.karray_mirror[index_1]) and SecondDerativeTest(self.d2Srg,self.karray_mirror[index_2]):
                return np.abs(self.karray_mirror[index_1])
    def get_kstar_index(self):
        for i in range(len(self.roots)):
            index_1 = GetClosestIndex(self.karray_mirror,self.roots[i])
            index_2 = GetClosestIndex(self.karray_mirror,-self.roots[i])
            if SecondDerativeTest(self.d2Srg,self.karray_mirror[index_1]) and SecondDerativeTest(self.d2Srg,self.karray_mirror[index_2]):
                return GetClosestIndex(self.karray,self.karray_mirror[index_1])

    def get_kmax(self):
        for i in range(len(self.roots)):
            index_1 = GetClosestIndex(self.karray_mirror,self.roots[i])
            index_2 = GetClosestIndex(self.karray_mirror,-self.roots[i])
            if (SecondDerativeTest(self.d2Srg,self.karray_mirror[index_1])+SecondDerativeTest(self.d2Srg,self.karray_mirror[index_2]))==0:
                return np.abs(self.karray_mirror[index_1])
    
    def get_kmax_index(self):
        for i in range(len(self.roots)):
            index_1 = GetClosestIndex(self.karray_mirror,self.roots[i])
            index_2 = GetClosestIndex(self.karray_mirror,-self.roots[i])
            if (SecondDerativeTest(self.d2Srg,self.karray_mirror[index_1])+SecondDerativeTest(self.d2Srg,self.karray_mirror[index_2]))==0:
                return GetClosestIndex(self.karray,self.karray_mirror[index_1])
    def save_form_factor(self, filename):
        dataset = [{
            'Glist': self.Glist,
            'species_to_index': self.species_to_index,
            'charge_to_index': self.charge_to_index,
            'karray': self.karray,
            'Flist': self.Flist,
            'blist': self.blist
        }]
        np.save(filename, dataset)
    def return_form_factor(self):
        return self.Flist

class Initialize():
    def __init__(self,Glist,species_to_index,charge_to_index,karray,blist):
        self.Glist = Glist
        self.species_to_index = species_to_index
        self.charge_to_index = charge_to_index
        self.karray = karray
        self.blist = blist    

    def load_form_factor(self, filename):
        dataset_list = np.load(filename, allow_pickle=True)
        dataset = dataset_list[0]
        #how to check that these are the same as the filename we loaded
        #glist is a list compare each element instead

        if not compare_list_of_graphs(dataset['Glist'], self.Glist):
            print("Glist does not match")
            return
        if dataset['species_to_index'] != self.species_to_index:
            print("species_to_index does not match")
            return
        if dataset['charge_to_index'] != self.charge_to_index:
            print("charge_to_index does not match")
            return
        if np.square(dataset['karray'] - self.karray).sum() > 1e-10:
            print("karray does not match")
            return
        if np.square(np.array(dataset['blist']) - np.array(self.blist)).sum() > 1e-10:
            print(np.array(dataset['blist']) - np.array(self.blist))
            print("blist does not match")
            return
        print('Successfully loaded form factor')

        self.Flist = dataset['Flist']
        return self.Flist

# Assume rpa_map_ABS and CrossEntropyLoss are defined elsewhere
# from your_rpa_library import rpa_map_ABS, CrossEntropyLoss

class SingleSystemManager():
    """
    A simplified manager to handle RPA calculations for a single polymer system (single N).

    This class initializes and manages the data and calculation system for one
    dataset, removing the complexity of handling multiple systems simultaneously.
    """
    def __init__(self, data_info, bA, bB, swap=False):
        """
        Initializes the manager for a single dataset.

        Args:
            data_info (dict): A dictionary containing the data. 
                              Expected keys: 'n' (int) and 'data' (np.ndarray).
            bA (float): Statistical segment length of monomer A.
            bB (float): Statistical segment length of monomer B.
            swap (bool): If True, swaps the first two columns of the data array.
        """
        # Store parameters for the single system
        self.N = data_info['n']
        self.bA = bA
        self.bB = bB
        
        # Process the single data array
        raw_data = data_info['data']
        if swap:
            raw_data[:, [0, 1]] = raw_data[:, [1, 0]]

        # Sort data by the first column (composition f)
        sort_indices = np.argsort(raw_data[:, 0])
        self.data = raw_data[sort_indices, :]
        
        self.f_values = self.data[:, 0]
        self.phi_values = self.data[:, 1]

        # --- Simplified Attributes ---
        self.system = None  # Will hold a single rpa_map_ABS instance
        self.chiAB = None
        self.computed_map = None # Will hold the result from compute_map

        # --- Configuration Attributes ---
        self.x_interact_list = [['A', 'B'], ['A', 'S'], ['B', 'S']]
        self.processors = 1
        self.b_parallel = False
        self.class_number = 3
        self.compress = False
        self.zeta = 1e5

    def set_class_number(self, class_number):
        self.class_number = class_number

    def get_dataset(self):
        return self.data

    def get_N(self):
        return self.N

    def set_parallel(self, processes):
        self.b_parallel = True
        self.processors = processes

    def set_chiAB(self, chiAB):
        self.chiAB = chiAB

    def initialize_system(self, path, basename, b_weight, beta, use_probability=False, bcompress=False, v_zeta_set=1.0):
        """
        Initializes the single RPA calculation system.
        Note: The method name is now singular ('system' instead of 'systems').
        """
        self.compress = bcompress
        
        # Arguments for the rpa_map instance
        args = {
            'filename': f'{path}/{basename}_{self.N}.npy',
            'load_form_factor': True,
            'export_filename': f'{path}/{basename}_{self.N}.npy',
            'export_form_factor': True
        }
        
        # Get unique composition values for the map
        flist = np.unique(self.f_values)
        flist = np.sort(flist)
        
        rpa_map = rpa_map_ABS(self.N, flist, self.bA, self.bB, args=args, compress=bcompress, zeta_set=v_zeta_set)
        
        if bcompress:
            self.zeta = v_zeta_set
            
        loss_function = CrossEntropyLoss()
        if b_weight:
            loss_function.set_beta(beta)
            
        rpa_map.set_loss_function(loss_function)
        if use_probability:
            rpa_map.set_probablity(use_probability)
            
        rpa_map.reset_cost()
        
        # Store the single initialized system
        self.system = rpa_map

    def objective_function(self, chiAB, chiAS, chiBS, a=0.0):
        """Calculates the objective function for the single system."""
        if self.system is None:
            raise RuntimeError("System is not initialized. Call initialize_system() first.")

        # No loop needed, just call the cost function once
        if self.compress:
            loss = self.system.CostFunction([chiAB, chiAS, chiBS, a], self.x_interact_list, self.data, 
                                            self.class_number, self.b_parallel, self.processors, False, None, 1e-3)
        else:
            loss = self.system.CostFunction([chiAB, chiAS, chiBS], self.x_interact_list, self.data, 
                                            self.class_number, self.b_parallel, self.processors, False, None, 1e-3)
        return -loss # No averaging needed for a single system

    def objective_function_setAB(self, chiAS, chiBS, a=0.0):
        """Calculates the objective function with a fixed chiAB."""
        if self.system is None:
            raise RuntimeError("System is not initialized. Call initialize_system() first.")
        if self.chiAB is None:
            raise ValueError("chiAB is not set. Call set_chiAB() first.")
            
        # No loop needed, just call the cost function once
        if self.compress:
            loss = self.system.CostFunction([self.chiAB, chiAS, chiBS, a], self.x_interact_list, self.data,
                                            self.class_number, self.b_parallel, self.processors, False, None, 1e-3)
        else:
            loss = self.system.CostFunction([self.chiAB, chiAS, chiBS], self.x_interact_list, self.data,
                                            self.class_number, self.b_parallel, self.processors, False, None, 1e-3)
        return -loss # No averaging needed

    def compute_map(self, chiAB, chiAS, chiBS, a=0.0, zeta=1.0):
        """Computes and stores the phase map for the given interaction parameters."""
        if self.system is None:
            raise RuntimeError("System is not initialized. Call initialize_system() first.")

        interactions = [
            {'type': 'chi', 0: 'A', 1: 'B', 'value': chiAB, 'smear_length': a},
            {'type': 'chi', 0: 'A', 1: 'S', 'value': chiAS, 'smear_length': a},
            {'type': 'chi', 0: 'B', 1: 'S', 'value': chiBS, 'smear_length': a},
            {'type': 'zeta', 'value': zeta, 'smear_length': a}
        ]
        
        # No loop needed, directly compute and store the map
        self.computed_map = self.system.returnMap(interactions, self.data[:, [0, 1]], 
                                                  self.b_parallel, self.processors)

    def get_computed_map(self):
        """Returns the last computed map."""
        return self.computed_map