import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
"""
Step 1 of the SMIPE Workflow: Create a Surrogate Phase Map from Sparse Data.

This script performs the following actions:
1. Loads a 'ground truth' dataset representing a complete experimental phase map.
2. Simulates a real-world scenario by taking a small, sparse, random sample from 
   the full dataset[cite: 55].
3. Trains a Gaussian Process Classifier (GPC) on this sparse data. The GPC acts
   as a surrogate model, learning the underlying phase behavior from limited information
4. Uses the trained GPC to predict the phase for every point in the original
   parameter space, creating a complete, augmented phase map.
5. Saves this surrogate-generated map to 'gpc_surrogate_map.npy', which will be 
   used as the target for the inverse parameter estimation in the next step.
"""

# --- Configuration ---
GROUND_TRUTH_DATA_FILE = 'map_ABS_100.npy'
OUTPUT_SURROGATE_MAP_FILE = 'gpc_surrogate_map.npy'
RANDOM_SEED = 0
# Number of samples to draw from each class: [Homogeneous, Macrophase, Microphase]
SAMPLE_SIZES_PER_CLASS = [30, 5, 10] 

def load_and_sample_data(filepath, sample_sizes, seed):
    """Loads the full dataset and creates a sparse, random sample for training."""
    np.random.seed(seed)
    
    # Load the complete dataset, assuming it's the result of many experiments.
    full_data = np.load(filepath, allow_pickle=True)
    
    # The data columns are [NA/N, phi_p, class]. We swap to [phi_p, NA/N, class] 
    # for easier plotting and consistency with the model inputs.
    full_data = full_data[:, [1, 0, 2]]
    
    print("Creating a sparse dataset by sampling from the ground truth...")
    sparse_training_data = []
    for class_index, num_samples in enumerate(sample_sizes):
        # Find all data points belonging to the current class.
        locations = np.where(full_data[:, -1] == class_index)[0]
        # Randomly choose 'num_samples' from those locations without replacement.
        random_indices = np.random.choice(locations, num_samples, replace=False)
        sparse_training_data.append(full_data[random_indices])
        print(f"  - Sampled {num_samples} points from class {class_index}.")
        
    return np.vstack(sparse_training_data), full_data

def train_and_predict(training_data, full_dataset):
    """Trains the GPC surrogate model and predicts the full phase map."""
    print("\nTraining Gaussian Process Classifier (GPC) on sparse data...")
    
    # Separate features (X) from labels (y) for the training data.
    X_train = training_data[:, :-1]
    y_train = training_data[:, -1]
    
    # Define the kernel for the GPC. RBF (Radial Basis Function) is a common choice.
    kernel = 1.0 * RBF(1.0)
    gpc_model = GaussianProcessClassifier(kernel=kernel, random_state=RANDOM_SEED).fit(X_train, y_train)
    print("GPC model training complete.")

    # Use the trained model to predict the phase for the entire dataset.
    print("Generating full surrogate phase map using the trained GPC...")
    X_full = full_dataset[:, :-1]
    predicted_phases = gpc_model.predict(X_full)
    
    # Create the final surrogate map dataset.
    surrogate_map = full_dataset.copy()
    surrogate_map[:, -1] = predicted_phases # Replace ground truth labels with predicted ones.
    
    # Revert the column swap to the original format [NA/N, phi_p, class].
    surrogate_map = surrogate_map[:, [1, 0, 2]]
    
    return surrogate_map

def main():
    """Main execution function for the script."""
    sparse_data, full_data = load_and_sample_data(
        GROUND_TRUTH_DATA_FILE, 
        SAMPLE_SIZES_PER_CLASS, 
        RANDOM_SEED
    )
    
    surrogate_phase_map = train_and_predict(sparse_data, full_data)
    
    # Save the final surrogate map in the expected dictionary format.
    output_data = [{'n': 100, 'data': surrogate_phase_map}]
    np.save(OUTPUT_SURROGATE_MAP_FILE, output_data)
    print(f"\nSuccessfully created and saved surrogate map to '{OUTPUT_SURROGATE_MAP_FILE}'")

if __name__ == "__main__":
    main()