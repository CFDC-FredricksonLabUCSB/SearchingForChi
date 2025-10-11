import sys
import os
import time
import numpy as np
import argparse
from bayes_opt import BayesianOptimization, UtilityFunction
# --- Add paths to custom libraries ---
# It's assumed these libraries are in a parallel directory structure.
# Adjust these paths if your file structure is different.
sys.path.append('../RPA-MultiComponent/BoundaryMapMethods')
sys.path.append('../RPA-MultiComponent')
from SMIPE import SingleSystemManager # Assuming this is the correct import

"""
Step 2 of the SMIPE Workflow: Inverse Parameter Estimation.

This script uses the surrogate phase map generated in Step 1 as a target to find the
optimal Flory-Huggins (chi) interaction parameters for the physics-based Random
Phase Approximation (RPA) model.

It performs the following actions:
1. Loads the target surrogate phase map (e.g., 'gpc_surrogate_map.npy').
2. Initializes a polymer system manager for the RPA calculations.
3. Uses Bayesian Optimization to efficiently search the chi parameter space[cite: 431].
4. For each trial set of chi parameters, it runs the RPA model and compares its
   output to the surrogate map, calculating a 'score' or 'loss'.
5. The optimizer uses this score to intelligently choose the next parameters to
   try, converging on the set that best reproduces the surrogate map.
6. The final, optimized chi parameters are saved to a .npy file.
"""
# --- Configuration for Optimization ---
CONFIG = {
    'FIXED_CHI_AB': 0.3,
    'CHI_AS_BOUNDS': (0.0, 1.0),
    'CHI_BS_BOUNDS': (0.0, 1.0),
    'POLYMER_SEGMENT_LENGTHS': {'bA': 1.0, 'bB': 1.0},
    'BAYESIAN_OPT': {
        'INIT_POINTS': 50,  # Number of random points to explore initially
        'N_ITER': 10,       # Number of optimization steps after initialization
    },
    'REFINEMENT_LOOP': {
        'MAX_ITER': 10,     # Number of refinement rounds
        'XI_START': 1.0,    # Exploration-exploitation trade-off parameter
    },
    'PARALLEL_PROCESSES': 20,
}

def setup_arg_parser():
    """Sets up the command-line argument parser."""
    parser = argparse.ArgumentParser(description="Run inverse parameter estimation using Bayesian Optimization.")
    parser.add_argument(
        "--surrogate_map_file", 
        type=str, 
        default='gpc_surrogate_map.npy', 
        help="Path to the surrogate map .npy file. Defaults to 'gpc_surrogate_map.npy'."
    )
    return parser

def main(args):
    """Main execution function for the script."""
    base_filename = args.surrogate_map_file.split('.npy')[0]
    output_filename = f'optimized_chi_{base_filename}.npy'

    if os.path.exists(output_filename):
        print(f"Output file '{output_filename}' already exists. Skipping.")
        return

    print(f"Loading surrogate map from: {args.surrogate_map_file}")
    target_data_dict = np.load(args.surrogate_map_file, allow_pickle=True)

    # --- Initialize the RPA System Manager ---
    # This object manages the RPA calculations and the objective function for the optimizer.
    print("Initializing the RPA system manager...")
    abs_system = SingleSystemManager(
        target_data_dict[0], 
        CONFIG['POLYMER_SEGMENT_LENGTHS']['bA'],
        CONFIG['POLYMER_SEGMENT_LENGTHS']['bB']
    )
    # The objective function calculates the mismatch between the RPA prediction and the target map.
    abs_system.initialize_system(path='./', basename='ABS', b_weight=True, beta=0.99)
    abs_system.set_parallel(CONFIG['PARALLEL_PROCESSES'])
    abs_system.set_chiAB(CONFIG['FIXED_CHI_AB'])

    # Define the parameter bounds for the optimizer. We are optimizing chi_AS and chi_BS.
    param_bounds = {'chiAS': CONFIG['CHI_AS_BOUNDS'], 'chiBS': CONFIG['CHI_BS_BOUNDS']}

    # --- Set up and Run Bayesian Optimization ---
    print("\nStarting Bayesian Optimization...")
    optimizer = BayesianOptimization(
        f=abs_system.objective_function_setAB,
        pbounds=param_bounds,
        verbose=2,
    )

    # The 'maximize' function seeks to find the parameters that return the highest score
    # from the objective function (i.e., the best match).
    optimizer.maximize(
        init_points=CONFIG['BAYESIAN_OPT']['INIT_POINTS'],
        n_iter=CONFIG['BAYESIAN_OPT']['N_ITER'],
    )
    
    # --- Refine the Search ---
    # This loop gradually reduces the 'xi' parameter to shift the optimizer's focus
    # from exploration (trying new areas) to exploitation (refining the best-found area).
    print("\nStarting refinement loops...")
    xi = CONFIG['REFINEMENT_LOOP']['XI_START']
    for i in range(CONFIG['REFINEMENT_LOOP']['MAX_ITER']):
        print(f"Refinement iteration {i+1}/{CONFIG['REFINEMENT_LOOP']['MAX_ITER']} with xi = {xi:.4f}")
        acquisition_function = UtilityFunction(kind="poi", xi=xi) # Probability of Improvement
        optimizer.maximize(
            init_points=10,
            n_iter=10,
            acquisition_function=acquisition_function
        )
        xi /= 2.0 # Reduce xi for the next iteration

    # --- Save Results ---
    best_params = optimizer.max['params']
    print(f"\nOptimization complete. Best parameters found: {best_params}")

    results_to_save = [{
        'chiAS': best_params['chiAS'],
        'chiBS': best_params['chiBS'],
        'chiAB': CONFIG['FIXED_CHI_AB'],
        'replicate': int(args.replicate_number),
        'objective_score': optimizer.max['target']
    }]

    np.save(output_filename, results_to_save)
    print(f"Successfully saved optimized parameters to '{output_filename}'")

if __name__ == "__main__":
    arg_parser = setup_arg_parser()
    arguments = arg_parser.parse_args()
    main(arguments)