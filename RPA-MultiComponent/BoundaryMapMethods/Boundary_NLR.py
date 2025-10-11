import numpy as np
import sys
from scipy.interpolate import CubicSpline
from scipy.optimize import fsolve
import os

# Appending a path to sys.path to import custom modules from a parent directory.
# This is specific to the user's project structure.
sys.path.append('../../')
from rpa.arch import *
from rpa.form import *
from rpa.plot import *
from rpa.misc import *
from rpa.chain_tracker import *
from rpa.interact import *


def Assemble_List(x, N):
    """
    Creates a list of N indices distributed across the length of list x.
    Note: The input 'x' is immediately overwritten, so its initial value is not used.
    The function's behavior depends only on the length of the list it creates internally.

    Args:
        x (list): An unused input list.
        N (int): The number of points to generate in the output list.

    Returns:
        list: A list of N indices, including 0 and the final index.
    """
    x = []
    x.append(0)
    for i in range(N - 1):
        x.append(int(i * len(x) / N))
    x.append(len(x) - 1)
    return x

def GetClosestIndex(xlist, x0):
    """
    Finds the index of the element in a list or array that is closest to a given value.

    Args:
        xlist (np.ndarray or list): The list of values to search within.
        x0 (float): The target value.

    Returns:
        int: The index of the element in xlist closest to x0.
    """
    return np.argmin(np.abs(np.array(xlist) - x0))

def SecondDerativeTest(d2S2dx, x0):
    """
    Performs a second derivative test to determine if a point is a local minimum.

    Args:
        d2S2dx (callable): A function representing the second derivative.
        x0 (float): The point at which to evaluate the test.

    Returns:
        bool: True if the second derivative is positive (local minimum), False otherwise.
    """
    if d2S2dx(x0) > 0:
        return True
    else:
        return False


class SplineHelper():
    """
    A helper class to analyze the structure factor S(k) using cubic splines.
    It identifies key features like local minima (k*) and maxima (k_max) by
    finding the roots of the first derivative and checking the sign of the second.
    """
    def __init__(self, karray, Sreg):
        """
        Initializes the SplineHelper.

        Args:
            karray (np.ndarray): Array of wavevectors (k).
            Sreg (np.ndarray): The regularized structure factor values corresponding to karray.
        """
        self.karray = karray
        # Mirror the data around k=0 to create an even function. This improves spline
        # interpolation accuracy, especially for derivatives at the boundaries.
        self.karray_mirror = np.concatenate([-karray[::-1], karray])
        Sreg_mirror = np.concatenate([Sreg[::-1], Sreg])

        # Create a cubic spline interpolation of the mirrored data
        CS = CubicSpline(self.karray_mirror, Sreg_mirror)
        dSrg = CS.derivative(1)  # First derivative
        self.d2Srg = CS.derivative(2)  # Second derivative

        # Find the roots (where dS/dk = 0) of the first derivative to locate extrema
        initial_guess = Assemble_List(self.karray_mirror, 4)
        self.roots = fsolve(dSrg, initial_guess)

    def get_kstar(self):
        """
        Finds k*, the wavevector of the primary scattering peak, which corresponds
        to a local minimum in the inverse structure factor determinant.

        Returns:
            float: The absolute value of k* if found, otherwise None.
        """
        for root in self.roots:
            index_1 = GetClosestIndex(self.karray_mirror, root)
            index_2 = GetClosestIndex(self.karray_mirror, -root)
            # A local minimum must have a positive second derivative.
            if SecondDerativeTest(self.d2Srg, self.karray_mirror[index_1]) and \
               SecondDerativeTest(self.d2Srg, self.karray_mirror[index_2]):
                return np.abs(self.karray_mirror[index_1])
        return None

    def get_kstar_index(self):
        """
        Finds the index of k* in the original karray.

        Returns:
            int: The index of k* in the original karray if found, otherwise None.
        """
        for root in self.roots:
            index_1 = GetClosestIndex(self.karray_mirror, root)
            index_2 = GetClosestIndex(self.karray_mirror, -root)
            if SecondDerativeTest(self.d2Srg, self.karray_mirror[index_1]) and \
               SecondDerativeTest(self.d2Srg, self.karray_mirror[index_2]):
                return GetClosestIndex(self.karray, np.abs(self.karray_mirror[index_1]))
        return None

    def get_kmax(self):
        """
        Finds k_max, the wavevector corresponding to a local maximum in the
        inverse structure factor determinant.

        Returns:
            float: The absolute value of k_max if found, otherwise None.
        """
        for root in self.roots:
            index_1 = GetClosestIndex(self.karray_mirror, root)
            index_2 = GetClosestIndex(self.karray_mirror, -root)
            # A local maximum has a negative second derivative. This condition checks for that.
            if not SecondDerativeTest(self.d2Srg, self.karray_mirror[index_1]) and \
               not SecondDerativeTest(self.d2Srg, self.karray_mirror[index_2]):
                return np.abs(self.karray_mirror[index_1])
        return None

    def get_kmax_index(self):
        """
        Finds the index of k_max in the original karray.

        Returns:
            int: The index of k_max in the original karray if found, otherwise None.
        """
        for root in self.roots:
            index_1 = GetClosestIndex(self.karray_mirror, root)
            index_2 = GetClosestIndex(self.karray_mirror, -root)
            if not SecondDerativeTest(self.d2Srg, self.karray_mirror[index_1]) and \
               not SecondDerativeTest(self.d2Srg, self.karray_mirror[index_2]):
                return GetClosestIndex(self.karray, np.abs(self.karray_mirror[index_1]))
        return None


class Initialize():
    """
    Handles the initialization of the polymer system's parameters and
    loads pre-computed form factors from a file.
    """
    def __init__(self, Glist, species_to_index, charge_to_index, karray, blist):
        """
        Initializes with the system's defining parameters.
        """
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

        Args:
            filename (str): The path to the .npy file containing the form factor data.

        Returns:
            np.ndarray: The loaded Flist if successful, otherwise None.
        """
        dataset_list = np.load(filename, allow_pickle=True)
        dataset = dataset_list[0]

        # --- Parameter Validation ---
        if not compare_list_of_graphs(dataset['Glist'], self.Glist):
            print("Error: Glist in file does not match system Glist.")
            return None
        if dataset['species_to_index'] != self.species_to_index:
            print("Error: species_to_index in file does not match.")
            return None
        if dataset['charge_to_index'] != self.charge_to_index:
            print("Error: charge_to_index in file does not match.")
            return None
        if np.square(dataset['karray'] - self.karray).sum() > 1e-10:
            print("Error: karray in file does not match.")
            return None
        if np.square(np.array(dataset['blist']) - np.array(self.blist)).sum() > 1e-10:
            print("Error: blist in file does not match.")
            return None

        print('Successfully loaded form factor from file.')
        self.Flist = dataset['Flist']
        return self.Flist

def generate_grid_points(num_intervals, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0, zmin=0.0, zmax=1.0):
    """
    Generates points on a triangular grid for a 3-component system,
    where the compositions (x, y, z) sum to 1.

    Args:
        num_intervals (int): The number of divisions along each axis.
        xmin, xmax, ymin, ymax, zmin, zmax (float): Optional bounds to filter points.

    Returns:
        list: A list of [x, y, z] composition points.
    """
    grid_points = []
    for i in range(num_intervals + 1):
        for j in range(num_intervals + 1 - i):
            k = num_intervals - i - j
            if k >= 0:
                point = [i / num_intervals, j / num_intervals, k / num_intervals]
                if point[0] < xmin or point[0] > xmax or point[1] < ymin or point[1] > ymax or point[2] < zmin or point[2] > zmax:
                    continue
                grid_points.append(point)
    return grid_points

def invert_dict(d):
    """
    Swaps the keys and values of a dictionary.

    Args:
        d (dict): The dictionary to invert.

    Returns:
        dict: The inverted dictionary.
    """
    return {v: k for k, v in d.items()}

class BoundarySeeker_NIPS_lite():
    """
    A class designed to find the phase boundary (spinodal) for a ternary
    polymer system by optimizing Flory-Huggins interaction parameters (chi).

    It uses an optimization routine where the cost function is the determinant
    of the inverse structure factor at k=0. The goal is to find chi values
    that make this determinant zero for a given set of composition points.
    """
    def __init__(self, cloud_points, N, args={}):
        """
        Initializes the BoundarySeeker for a specific ternary system.

        Args:
            cloud_points (np.ndarray): An array of composition points (phi_A, phi_S, phi_N)
                                       that are presumed to be on the phase boundary.
            N (int): Degree of polymerization for the polymer component.
            args (dict, optional): A dictionary for configuration options, primarily for
                                   loading pre-computed form factors.
        """
        self.cloud_points = cloud_points
        
        # --- Define the Ternary System (Polymer 'A', Solvent 'S', Nonsolvent 'N') ---
        speciesA, speciesS, speciesN = 'A', 'S', 'N'
        species_to_index = {speciesA: 0, speciesS: 1, speciesN: 2}
        charge_to_index = {0: 0}
        
        # Define the molecular architectures
        Glist = [
            create_homopolymer(N, speciesA, 0),
            create_salt_solvent(0, speciesS),
            create_salt_solvent(0, speciesN)
        ]
        
        blist = [1.0] * 3  # Segment lengths
        kpoints = 10
        self.zeta = 1e5  # Incompressibility parameter
        self.karray = np.linspace(1e-3, 10, kpoints)

        # Initialize helper classes
        phi_list_dummy = [0.5, 0.25, 0.25]
        self.Nref = 1
        self.ChainTracker = TrackChains(Glist, phi_list_dummy, species_to_index, charge_to_index)
        self.initalization = Initialize(Glist, species_to_index, charge_to_index, self.karray, blist)

        # --- Load Pre-computed Form Factors ---
        # This implementation requires loading form factors; it does not compute them.
        if args.get('load_form_factor', False):
            try:
                self.Flist = self.initalization.load_form_factor(args['filename'])
                if self.Flist is None:
                    raise ValueError("Failed to load form factor or parameters mismatched.")
            except Exception as e:
                print(f"Fatal Error: Could not load form factor file. {e}")
                sys.exit()
        else:
            print("Fatal Error: 'load_form_factor' must be True and a filename provided.")
            sys.exit()

        self.static_interact = []  # To hold fixed interaction parameters
        self.interaction_list = [['A', 'S'], ['A', 'N'], ['N', 'S']] # Default pairs to optimize

    def reload_cloud(self, cloud_points):
        """Updates the target composition points."""
        self.cloud_points = cloud_points

    def set_interactions_list(self, interactions_list):
        """Defines which chi parameters will be variables in the optimization."""
        self.interaction_list = interactions_list

    def set_interactions(self, interactions):
        """Sets fixed (static) chi parameters that are not optimized."""
        self.static_interact = []
        for interact in interactions:
            self.static_interact.append({'type': 'chi', 0: interact[0], 1: interact[1], 'value': interact['value']})

    def cost_function(self, x):
        """
        The cost function for the optimization. It calculates the mean squared
        determinant of S_inv(k=0) over all cloud points. The optimizer's goal
        is to minimize this value to zero.

        Args:
            x (list or np.ndarray): A vector of the variable chi parameters.

        Returns:
            float: The calculated cost value.
        """
        # Combine variable interaction parameters (x) with static ones
        interactions = self._build_interactions(x)
        interactions.append({'type': 'zeta', 'value': self.zeta})
        
        U = return_interaction_matrix(self.ChainTracker, interactions, self.karray)[0, :, :]
        
        cost_value = 0
        for phi_list in self.cloud_points:
            F = Assemble_F(phi_list, self.Flist, self.ChainTracker.getNlist(), self.Nref)
            S_inv = np.linalg.inv(F) + U
            det_S_inv_at_k0 = np.linalg.det(S_inv[0, :, :]) # Determinant at k=0
            
            # The error is the square of the determinant at k=0
            error = np.square(det_S_inv_at_k0)
            cost_value += error
            
        return cost_value / len(self.cloud_points)

    def Sinv(self, x):
        """
        Calculates the full inverse structure factor matrix S_inv(k) for a given
        set of interaction parameters. Useful for analysis and plotting.

        Args:
            x (list or np.ndarray): A vector of the variable chi parameters.

        Returns:
            tuple: A tuple containing (karray, list_of_Sinv_matrices).
        """
        interactions = self._build_interactions(x)
        interactions.append({'type': 'zeta', 'value': self.zeta})
        U = return_interaction_matrix(self.ChainTracker, interactions, self.karray)[0, :, :]
        
        Sinvarray = []
        for phi_list in self.cloud_points:
            F = Assemble_F(phi_list, self.Flist, self.ChainTracker.getNlist(), self.Nref)
            Sinvarray.append(np.linalg.inv(F) + U)
            
        return self.karray, Sinvarray

    def Jacobian(self, x):
        """
        Calculates the Jacobian (gradient) of the cost function with respect to
        the variable interaction parameters. This is used by gradient-based
        optimizers to find the minimum more efficiently.

        Args:
            x (list or np.ndarray): A vector of the variable chi parameters.

        Returns:
            np.ndarray: The gradient of the cost function.
        """
        interactions, mask = self._build_interactions(x, return_mask=True)
        interactions.append({'type': 'zeta', 'value': self.zeta})
        
        U = return_interaction_matrix(self.ChainTracker, interactions, self.karray)[0, :, :]
        
        dJdx = np.zeros_like(x, dtype=float)
        
        for phi_list in self.cloud_points:
            F = Assemble_F(phi_list, self.Flist, self.ChainTracker.getNlist(), self.Nref)
            Sinv = np.linalg.inv(F) + U
            
            # Using Jacobi's formula for the derivative of a determinant:
            # d(det(A))/dx = tr(adj(A) * dA/dx) = det(A) * tr(A^-1 * dA/dx)
            det_Sinv_k0 = np.linalg.det(Sinv[0,:,:])
            S_k0 = np.linalg.inv(Sinv[0,:,:])
            
            # The derivatives of U w.r.t chi parameters are simple matrices of 1s and 0s
            # dU/d(chi_AS) has 2s at (0,1) and (1,0) and zeros elsewhere.
            # So, tr(S * dU/d(chi_AS)) = 2 * S[0,1]
            # Chain rule: d(cost)/d(chi) = 2 * det(Sinv) * d(det(Sinv))/d(chi)
            dJdx[0] += 2 * det_Sinv_k0 * (2 * S_k0[0, 1])
            dJdx[1] += 2 * det_Sinv_k0 * (2 * S_k0[0, 2])
            dJdx[2] += 2 * det_Sinv_k0 * (2 * S_k0[1, 2])

        # Apply mask to zero out gradients for static parameters
        dJdx *= mask
        
        return dJdx / len(self.cloud_points)

    def _build_interactions(self, x, return_mask=False):
        """
        Internal helper method to combine the variable interaction parameters `x`
        with any predefined static interactions.
        """
        interactions = []
        x_idx = 0
        mask = np.ones_like(x, dtype=float)
        
        for i, pair in enumerate(self.interaction_list):
            speciesA, speciesB = pair[0], pair[1]
            
            # Check if this interaction is defined as static
            is_static = False
            for static_interact in self.static_interact:
                if (speciesA == static_interact[0] and speciesB == static_interact[1]) or \
                   (speciesB == static_interact[0] and speciesA == static_interact[1]):
                    interactions.append(static_interact)
                    # Find the corresponding index in x and mark it for masking
                    if i < len(mask): mask[i] = 0
                    is_static = True
                    break
            
            # If not static, it's a variable parameter from x
            if not is_static:
                if x_idx < len(x):
                    interactions.append({'type': 'chi', 0: speciesA, 1: speciesB, 'value': x[x_idx]})
                    x_idx += 1

        if return_mask:
            return interactions, mask
        return interactions