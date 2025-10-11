import numpy as np
import sys
from scipy.optimize import minimize
try:
    # Append paths to sys.path to import custom modules
    sys.path.append('../RPA-MultiComponent/BoundaryMapMethods')
    sys.path.append('../RPA-MultiComponent')
    from Boundary_NLR import BoundarySeeker_NIPS_lite 
    from Misc import *
except ImportError as e:
    print(f"Error importing custom modules: {e}")
    print("Please ensure the project structure and paths in sys.path are correct.")
    sys.exit(1)

def run_optimization():
    """
    This script performs an optimization to find the Flory-Huggins interaction
    parameters (chi) for a NIPS (Nonsolvent Induced Phase Separation) system
    that best match a given spinodal boundary.
    """
    # --- 1. System Configuration ---
    # We only support the NIPS system with N=100
    N = 100
    # Number of times to repeat the optimization (currently set to 1)
    
    # --- 2. Data Loading ---
    try:
        spinodal_points = np.loadtxt('./spinodal.dat')
        chi_reference = np.loadtxt('./ref.dat')
    except FileNotFoundError as e:
        print(f"Error loading data file: {e}")
        print("Make sure 'spinodal.dat' and 'ref.dat' are in the same directory.")
        sys.exit(1)

    # Prepare the 'cloud_points' array by adding a column of zeros for transitions
    # This format is expected by the BoundarySeeker class
    transitions = np.zeros((spinodal_points.shape[0], 1))
    cloud_points = np.hstack((spinodal_points, transitions))

    # --- 3. Model and Optimization Setup ---
    # Arguments for initializing the RPA model, including loading pre-computed form factors
    model_args = {
        'filename': f'./nips_{N}.npy',
        'load_form_factor': True,
    }
    
    # Set the initial guess for chi parameters from the reference file
    x0 = chi_reference.copy()

    # Initialize the RPA model class
    model = BoundarySeeker_NIPS_lite(cloud_points, N, model_args)
    
    # Fix the chi_NS interaction parameter, as specified in the problem
    # The optimization will only vary chi_AS and chi_BS
    fixed_chi_ns = {'type': 'chi', 0: 'N', 1: 'S', 'value': x0[2]}
    model.set_interactions([fixed_chi_ns])
    
    # Define bounds for the optimization variables (0 to 10 for each chi)
    bounds = [(0, 10)] * len(x0)
    
    # Configure options for the L-BFGS-B optimizer for high precision
    optimizer_options = {
        'disp': False,
        'ftol': 1e-10,
        'gtol': 1e-10,
        'maxcor': 1000,
        'maxiter': 1000,
        'maxls': 1000
    }

    # --- 4. Run Optimization and Store Results ---
    all_results = []
    print("Starting optimization...")
    result = minimize(
        fun=model.cost_function,
        x0=x0,
        method='L-BFGS-B',
        jac=model.Jacobian,
        bounds=bounds,
        options=optimizer_options
    )
    
    # Append the optimized chi values and the final cost function value
    all_results.append(np.hstack((result.x, result.fun)))
    if not result.success:
        print(f"Warning: Optimization iteration {i+1} may not have converged.")
        print(f"Message: {result.message}")

    # --- 5. Save and Display Final Results ---
    # Combine results from all repeats into a single array
    save_data = np.vstack(all_results)
    np.savetxt('chi_out.dat', save_data, fmt='%.8f')
    print("\nOptimization finished. Results saved to 'chi_out.dat'.")

    # Display the final optimized parameters and compare to the reference
    final_x = save_data[0, :-1] # Exclude the final cost value
    print("\n--- Comparison ---")
    print(f"Final Result:    chi_AS={final_x[0]:.4f}, chi_BS={final_x[1]:.4f}, chi_NS={final_x[2]:.4f}")
    print(f"Reference Value: chi_AS={chi_reference[0]:.4f}, chi_BS={chi_reference[1]:.4f}, chi_NS={chi_reference[2]:.4f}")

if __name__ == "__main__":
    run_optimization()