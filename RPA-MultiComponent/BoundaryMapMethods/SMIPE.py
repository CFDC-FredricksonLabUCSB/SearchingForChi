import numpy as np
import sys
from copy import deepcopy
from multiprocessing import Pool
import multiprocessing

# Custom module imports from a specific project structure
sys.path.append('../../../')
from rpa.arch import *
from rpa.form import *
from rpa.misc import *
from rpa.chain_tracker import *
from rpa.interact import *


# --- Data Processing and Helper Functions ---

def convert_to_one_hot(labels, num_classes):
    """
    Converts an array of integer class labels into a one-hot encoded matrix.

    Args:
        labels (np.ndarray or list): Array of class labels (e.g., [0, 2, 1, 1]).
        num_classes (int): The total number of classes.

    Returns:
        np.ndarray: The one-hot encoded matrix.
    """
    labels = np.asarray(labels, dtype=int)
    one_hot_labels = np.zeros((len(labels), num_classes))
    one_hot_labels[np.arange(len(labels)), labels] = 1
    return one_hot_labels


def L2_regularization(x, alpha):
    """Calculates the L2 regularization penalty."""
    return alpha * np.sum(np.square(x))


# --- Parallel and Serial RPA Map Calculation Functions ---

def worker_ABS(task):
    """
    Worker function for parallel processing of the ABS (diblock + solvent) system.
    Calculates the phase for multiple points corresponding to a single fA value.
    """
    i, fA, _fA, _fAlist, _Phi_p, _Chaintracker_list, _Interactions, _karray, _Flist, _Nref = task
    
    # Find all data points that have the current fA value
    locs = np.where(_fA == fA)[0]
    results = []
    
    for index in locs:
        # Construct the full composition vector phi_list
        phi_list = [0] * (len(_fAlist) + 1)
        phi_list[i] = _Phi_p[index] # Polymer i has volume fraction phi_p
        phi_list[-1] = 1 - _Phi_p[index] # The rest is solvent
        
        # Use the correct ChainTracker instance for this polymer type
        chain_tracker = _Chaintracker_list[i]
        chain_tracker.update_phi(phi_list)
        
        U = return_interaction_matrix(chain_tracker, _Interactions, _karray)[0, :, :]
        
        phi_list_temp = chain_tracker.return_list(phi_list)
        Ftemp = chain_tracker.downsizeFlist(_Flist)
        F = Assemble_F(phi_list_temp, Ftemp, chain_tracker.getNlist(), _Nref)
        chain_tracker.restore()
        
        try:
            Sinv = np.linalg.inv(F) + U
            phase = checkphase_learning(np.linalg.det(Sinv))
        except np.linalg.LinAlgError:
            phase = 0

        # The result is the original index and the calculated phase
        results.append([index, phase])
    return results


def getMap_ABS_parallel(_Interactions, _Flist, _Chaintracker_list, _karray, _fA, _fAlist, _Phi_p, _Nref, num_processes):
    """
    Calculates the phase map in parallel for an ABS system. It parallelizes over
    the different fA values (polymer types).
    """
    # Create a task for each unique fA value
    tasks = [(i, fA, _fA, _fAlist, _Phi_p, _Chaintracker_list, _Interactions, _karray, _Flist, _Nref) for i, fA in enumerate(_fAlist)]
    
    if num_processes == -1:
        num_processes = multiprocessing.cpu_count() - 1

    with Pool(processes=num_processes) as pool:
        results = pool.map(worker_ABS, tasks)

    # Flatten the list of lists and sort by the original index to restore order
    tempstore = np.vstack([item for sublist in results for item in sublist])
    # Sort by the original index (column 0)
    sorted_indices = np.argsort(tempstore[:, 0])
    return tempstore[sorted_indices, 1]


def getMap_ABS(interactions, flist, chain_tracker, karray, fA_coords, fAlist, phi_p_coords, nref):
    """
    Calculates the phase map serially for an ABS system.
    """
    phaselist_det = np.zeros(phi_p_coords.shape[0])
    
    for i in range(phi_p_coords.shape[0]):
        # Find which polymer type this point corresponds to
        loc = np.where(fAlist == fA_coords[i])[0][0]
        
        # Construct the full composition vector
        phi_list = [0] * (len(fAlist) + 1)
        phi_list[loc] = phi_p_coords[i]
        phi_list[-1] = 1 - phi_p_coords[i]
        
        chain_tracker.update_phi(phi_list)
        U = return_interaction_matrix(chain_tracker, interactions, karray)[0, :, :]
        
        phi_list_temp = chain_tracker.return_list(phi_list)
        Ftemp = chain_tracker.downsizeFlist(flist)
        F = Assemble_F(phi_list_temp, Ftemp, chain_tracker.getNlist(), nref)
        chain_tracker.restore()
        
        try:
            Sinv = np.linalg.inv(F) + U
            phase = checkphase_learning(np.linalg.det(Sinv))
        except np.linalg.LinAlgError:
            phase = 0
            
        phaselist_det[i] = phase
    return phaselist_det


# --- Core RPA System Class ---

class rpa_map_ABS():
    """
    Manages RPA calculations for a system of multiple A-B diblock copolymers (defined
    by a list of fA values) in a common solvent 'S'.
    """
    def __init__(self, N, fAlist, bA=1.0, bB=1.0, args={}, compress=False, zeta_set=1.0):
        """
        Initializes the RPA system.

        Args:
            N (int): Degree of polymerization.
            fAlist (list): List of unique fA (fraction of A monomers) values.
            bA, bB (float): Statistical segment lengths.
            args (dict): Arguments for loading form factors.
            compress (bool): Flag for using a compressibility model.
            zeta_set (float): Value for zeta if `compress` is True.
        """
        speciesA, speciesB, speciesS = 'A', 'B', 'S'
        species_to_index = {speciesA: 0, speciesB: 1, speciesS: 2}
        charge_to_index = {0: 0}
        
        # Create a list of polymer architectures (Glist)
        Glist = []
        for fA in fAlist:
            NA = int(N * fA)
            NB = N - NA
            Glist.append(create_block_copolymer([NA, NB], [speciesA, speciesB], [0, 0]))
        Glist.append(create_salt_solvent(0, speciesS)) # Add solvent

        self.fAlist = fAlist
        self.blist = [bA, bB, 1.0]
        self.karray = np.linspace(1e-3, 10, 1000)
        self.Nref = 1
        self.zeta = 1e5
        
        # Main ChainTracker for serial calculations
        phi_list_dummy = [1 / len(Glist)] * len(Glist)
        self.ChainTracker = TrackChains(Glist, phi_list_dummy, species_to_index, charge_to_index)

        # List of ChainTrackers for parallel calculations (one for each polymer type)
        self.ChainTracker_list = [TrackChains(Glist, phi_list_dummy, species_to_index, charge_to_index) for _ in fAlist]

        self.initalization = Initialize(Glist, species_to_index, charge_to_index, self.karray, self.blist)

        # Load pre-computed form factors
        if args.get('load_form_factor', False):
            print(f"Attempting to load form factor: {args['filename']}")
            self.Flist = self.initalization.load_form_factor(args['filename'])
            if self.Flist is None:
                print('Error: Form factor loading failed or parameters mismatch.')
                sys.exit()

        self.interaction_list = [['A', 'B'], ['A', 'S'], ['B', 'S']]
        self.store_interactions = []
        self.store_x = []
        self.cost = 1e5
        self.set_interact_list = []
        self.compress = compress
        if self.compress:
            self.zeta = zeta_set
        self.smear = 0.0

    def reset_cost(self):
        """Resets the stored minimum cost to a high value."""
        self.cost = 1e5

    def set_interactions(self, set_interact_list):
        """Sets fixed (static) interaction parameters."""
        self.set_interact_list = set_interact_list

    def reset_interactions(self):
        """Clears any fixed interaction parameters."""
        self.set_interact_list = []

    def set_loss_function(self, loss_function):
        """Sets the loss function to be used for cost calculation."""
        self.loss_function = loss_function

    def CostFunction(self, x, x_interact_list, y_map_true, classes=3, parallel=False, processes=2, regularization=L2_regularization, alpha=1e-3, printloss=False):
        """
        The main cost function to be minimized by the optimizer.

        It takes a set of chi parameters `x`, calculates the corresponding phase map,
        and computes the loss against the true map.
        """
        fA = y_map_true[:, 0]
        Phi_p = y_map_true[:, 1]
        y_true = y_map_true[:, 2]
        
        if classes == 2: # Convert 3-class to 2-class if specified
            y_true[y_true == 2] = 1
        y_true_onehot = convert_to_one_hot(y_true, classes)

        # Build the full list of interactions from variable and static parameters
        self.smear = x[-1] if self.compress else 0.0
        x_chi = x[:-1] if self.compress else x
        
        interactions = []
        for interact, value in zip(x_interact_list, x_chi):
            interactions.append({'type': 'chi', 0: interact[0], 1: interact[1], 'value': value, 'smear_length': self.smear})
        for interact in self.set_interact_list:
            interactions.append({'type': 'chi', 0: interact[0], 1: interact[1], 'value': interact['value'], 'smear_length': self.smear})
        interactions.append({'type': 'zeta', 'value': self.zeta, 'smear_length': self.smear})

        # Calculate the predicted phase map
        if parallel:
            phases = getMap_ABS_parallel(interactions, self.Flist, self.ChainTracker_list, self.karray, fA, self.fAlist, Phi_p, self.Nref, processes)
        else:
            phases = getMap_ABS(interactions, self.Flist, self.ChainTracker, self.karray, fA, self.fAlist, Phi_p, self.Nref)
        
        if classes == 2:
            phases[phases == 2] = 1
        
        y_pred_onehot = convert_to_one_hot(phases, classes)
        
        # Calculate loss
        loss = self.loss_function(y_true_onehot, y_pred_onehot)
        if regularization:
            loss += regularization(x_chi, alpha)

        # Store the parameters if this is the best result so far
        if self.cost > loss:
            self.cost = loss
            self.store_x = x
            self.store_interactions = deepcopy(interactions)

        if printloss:
            print(f"Loss: {loss:.4f}")
            
        return loss


# --- Loss Function Classes and Implementations ---

class CrossEntropyLoss():
    """
    A flexible cross-entropy loss calculator that can be configured to use
    different weighting schemes (beta-weighting, class ratio weighting, focal loss).
    """
    def __init__(self):
        self.mode = 'standard'
        self.beta = 0.0
        self.gamma = 0.0

    def __call__(self, y_true, y_pred):
        if self.mode == 'beta':
            return np_multiclass_cross_entropy_loss_beta(y_true, y_pred, self.beta)
        elif self.mode == 'ratio':
            return np_multiclass_cross_entropy_loss_ratio(y_true, y_pred)
        elif self.mode == 'focal':
            return np_multiclass_focal_loss(y_true, y_pred, self.beta, self.gamma)
        else: # 'standard'
            return np_multiclass_cross_entropy_loss(y_true, y_pred)

    def set_beta(self, beta):
        """Use class-balanced weighting based on effective number of samples."""
        self.mode = 'beta'
        self.beta = beta
        
    def set_weight(self):
        """Use class-balanced weighting based on inverse class frequency."""
        self.mode = 'ratio'
        
    def set_focal(self, beta, gamma):
        """Use focal loss to down-weight easy examples."""
        self.mode = 'focal'
        self.beta = beta
        self.gamma = gamma


def np_multiclass_cross_entropy(y_true, y_pred):
    """Calculates the element-wise cross-entropy."""
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -(y_true * np.log(y_pred))


def include_weight(y_true, y_pred, class_matrix):
    """Applies a weight matrix to the element-wise cross-entropy."""
    loss_array = np_multiclass_cross_entropy(y_true, y_pred)
    loss = np.sum(loss_array * class_matrix, axis=1)
    return np.sum(loss)


def np_multiclass_focal_loss(y_true, y_pred, beta, gamma):
    """Computes the focal loss."""
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    
    ce_loss = np_multiclass_cross_entropy(y_true, y_pred)
    
    class_counts = np.sum(y_true, axis=0)
    class_weights = (1 - beta) / (1 - np.power(beta, class_counts)) if beta != 0 else np.ones_like(class_counts)
    
    p_t = np.where(y_true == 1, y_pred, 1 - y_pred)
    modulating_factor = (1 - p_t) ** gamma
    focal_loss = class_weights * modulating_factor * ce_loss
    
    return np.mean(np.sum(focal_loss, axis=1))


def np_multiclass_cross_entropy_loss(y_true, y_pred):
    """Standard (unweighted) cross-entropy loss."""
    num_samples = y_true.shape[0]
    loss_array = np_multiclass_cross_entropy(y_true, y_pred)
    return np.sum(loss_array) / num_samples


def np_multiclass_cross_entropy_loss_beta(y_true, y_pred, beta):
    """Beta-weighted cross-entropy loss (class-balanced loss)."""
    num_samples = y_true.shape[0]
    class_counts = np.sum(y_true, axis=0)
    
    class_weights = np.ones_like(class_counts, dtype=float)
    for i, count in enumerate(class_counts):
        if count > 0:
            class_weights[i] = (1 - beta) / (1 - np.power(beta, count)) if beta != 0 else 1.0

    class_matrix = np.tile(class_weights, (num_samples, 1))
    return include_weight(y_true, y_pred, class_matrix) / num_samples


def np_multiclass_cross_entropy_loss_ratio(y_true, y_pred):
    """Ratio-weighted cross-entropy loss (inverse frequency)."""
    num_samples = y_true.shape[0]
    class_counts = np.sum(y_true, axis=0)
    
    class_weights = np.max(class_counts) / np.maximum(class_counts, 1)

    class_matrix = np.tile(class_weights, (num_samples, 1))
    return include_weight(y_true, y_pred, class_matrix) / num_samples


# --- Management and Initialization Classes ---

class Initialize():
    """
    Handles the initialization of the polymer system's parameters and
    loads pre-computed form factors from a file.
    """
    def __init__(self,Glist,species_to_index,charge_to_index,karray,blist):
        self.Glist = Glist
        self.species_to_index = species_to_index
        self.charge_to_index = charge_to_index
        self.karray = karray
        self.blist = blist    

    def load_form_factor(self, filename):
        """
        Loads pre-computed form factor data (Flist) from a .npy file.
        It performs rigorous checks to ensure the loaded data matches the
        current system's parameters.
        """
        dataset_list = np.load(filename, allow_pickle=True)
        dataset = dataset_list[0]
        
        if not compare_list_of_graphs(dataset['Glist'], self.Glist):
            print("Glist does not match")
            return None
        if dataset['species_to_index'] != self.species_to_index:
            print("species_to_index does not match")
            return None
        if dataset['charge_to_index'] != self.charge_to_index:
            print("charge_to_index does not match")
            return None
        if np.square(dataset['karray'] - self.karray).sum() > 1e-10:
            print("karray does not match")
            return None
        if np.square(np.array(dataset['blist']) - np.array(self.blist)).sum() > 1e-10:
            print(np.array(dataset['blist']) - np.array(self.blist))
            print("blist does not match")
            return None
        print('Successfully loaded form factor')

        self.Flist = dataset['Flist']
        return self.Flist


class SingleSystemManager():
    """
    A simplified manager to handle RPA calculations for a single polymer system (single N).
    This acts as a bridge between the data and the Bayesian optimization routine.
    """
    def __init__(self, data_info, bA, bB, swap=False):
        """
        Initializes the manager for a single dataset.
        """
        self.N = data_info['n']
        self.bA = bA
        self.bB = bB
        
        raw_data = data_info['data']
        if swap:
            raw_data[:, [0, 1]] = raw_data[:, [1, 0]]

        self.data = raw_data[np.argsort(raw_data[:, 0]), :]
        self.f_values = self.data[:, 0]

        self.system = None
        self.chiAB = None
        self.computed_map = None

        self.x_interact_list = [['A', 'B'], ['A', 'S'], ['B', 'S']]
        self.processors = 1
        self.b_parallel = False
        self.class_number = 3
        self.compress = False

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
        """Fixes the value of chiAB for optimizations where it is not a variable."""
        self.chiAB = chiAB

    def initialize_system(self, path, basename, b_weight, beta, use_probability=False, bcompress=False, v_zeta_set=1.0):
        """
        Initializes the underlying rpa_map_ABS calculation engine.
        """
        self.compress = bcompress
        
        args = {
            'filename': f'{path}/{basename}_{self.N}.npy',
            'load_form_factor': True,
        }
        
        flist = np.sort(np.unique(self.f_values))
        
        rpa_map = rpa_map_ABS(self.N, flist, self.bA, self.bB, args=args, compress=bcompress, zeta_set=v_zeta_set)
        
        loss_function = CrossEntropyLoss()
        if b_weight:
            loss_function.set_beta(beta)
            
        rpa_map.set_loss_function(loss_function)
        rpa_map.reset_cost()
        
        self.system = rpa_map

    def objective_function(self, chiAB, chiAS, chiBS, a=0.0):
        """
        The objective function for the optimizer when all 3 chi's are variable.
        It returns the *negative* loss because Bayesian optimizers maximize.
        """
        if self.system is None:
            raise RuntimeError("System not initialized. Call initialize_system() first.")

        x_values = [chiAB, chiAS, chiBS]
        if self.compress:
            x_values.append(a)

        loss = self.system.CostFunction(x_values, self.x_interact_list, self.data,
                                        self.class_number, self.b_parallel, self.processors)
        return -loss

    def objective_function_setAB(self, chiAS, chiBS, a=0.0):
        """
        The objective function for the optimizer when chiAB is fixed.
        """
        if self.system is None:
            raise RuntimeError("System not initialized. Call initialize_system() first.")
        if self.chiAB is None:
            raise ValueError("chiAB is not set. Call set_chiAB() first.")
            
        self.system.set_interactions([{'type': 'chi', 0: 'A', 1: 'B', 'value': self.chiAB}])

        x_values = [chiAS, chiBS]
        x_interact_list_subset = self.x_interact_list[1:]
        
        if self.compress:
            x_values.append(a)
        
        loss = self.system.CostFunction(x_values, x_interact_list_subset, self.data,
                                        self.class_number, self.b_parallel, self.processors)
        
        self.system.reset_interactions() # Clear static interactions for next run
        return -loss