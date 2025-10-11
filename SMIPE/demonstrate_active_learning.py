import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF

"""
A demonstration of the Active Learning component of the SMIPE workflow.

This script illustrates why the SMIPE method is data-efficient. It shows how
a trained surrogate model can be used to intelligently select the most informative
new data points to query in an experiment, accelerating the refinement of the
phase diagram.

It performs the following actions:
1. Trains a GPC surrogate model on a sparse dataset, just like in Step 1.
2. Plots the GPC's classification probability map, showing areas of certainty and
   uncertainty.
3. Calculates the 'margin' for each point in the phase space. The margin is the
   difference between the two highest class probabilities[cite: 483]. A small margin
   indicates the model is uncertain, which usually occurs near phase boundaries[cite: 487].
4. Generates a 'margin plot' that highlights these areas of uncertainty.
5. Compares 'Margin Sampling' (picking points with the smallest margin) against
   'Random Sampling' to visually demonstrate that margin sampling is a more
   effective strategy for targeting critical regions of the phase diagram.
"""

# --- Configuration ---
GROUND_TRUTH_DATA_FILE = 'map_ABS_100.npy'
RANDOM_SEED = 0
SAMPLE_SIZES_PER_CLASS = [30, 5, 10]
NUM_POINTS_TO_QUERY = 5

def plot_classification_result(gpc_model, training_data, full_data, filename):
    """Plots the GPC probability map and decision boundaries."""
    print(f"Plotting GPC classification result to '{filename}'...")
    
    # Create a fine grid for plotting the background probabilities
    x0_grid = np.linspace(full_data[:, 0].min(), full_data[:, 0].max(), 200)
    x1_grid = np.linspace(full_data[:, 1].min(), full_data[:, 1].max(), 200)
    X0_mesh, X1_mesh = np.meshgrid(x0_grid, x1_grid)
    grid_points = np.vstack([X0_mesh.ravel(), X1_mesh.ravel()]).T
    
    # Get the probability of each class for every point on the grid
    class_probabilities = gpc_model.predict_proba(grid_points)
    
    # Mix RGB colors based on class probabilities for visualization
    # Red for class 0 (Homogeneous), Green for class 1 (Macrophase), Blue for class 2 (Microphase)
    rgb_colors = class_probabilities @ np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    plt.figure(figsize=(8, 7))
    plt.imshow(
        rgb_colors.reshape(X0_mesh.shape + (3,)),
        extent=(X0_mesh.min(), X0_mesh.max(), X1_mesh.min(), X1_mesh.max()),
        origin='lower',
        aspect='auto'
    )

    # Overlay the sparse training data points
    markers = ['o', '^', 's']
    labels = ['Homogeneous', 'Macrophase', 'Microphase']
    for i in range(3):
        loc = np.where(training_data[:, -1] == i)[0]
        plt.scatter(training_data[loc, 0], training_data[loc, 1], c='black', 
                    marker=markers[i], s=100, label=labels[i], edgecolors='white')

    # Draw the decision boundaries (where probabilities between classes are equal)
    plt.contour(X0_mesh, X1_mesh, class_probabilities[:, 0].reshape(X0_mesh.shape) - class_probabilities[:, 1].reshape(X0_mesh.shape), levels=[0], colors='white', linestyles='--')
    plt.contour(X0_mesh, X1_mesh, class_probabilities[:, 0].reshape(X0_mesh.shape) - class_probabilities[:, 2].reshape(X0_mesh.shape), levels=[0], colors='white', linestyles='--')
    
    plt.title('GPC Surrogate Model Classification Result')
    plt.xlabel(r'Polymer Volume Fraction ($\phi_p$)')
    plt.ylabel(r'A-Block Fraction ($f_A$)')
    plt.legend()
    plt.savefig(filename)
    plt.close()

def plot_active_learning_margin(gpc_model, full_data, training_data, filename):
    """Calculates and plots the margin to demonstrate active learning."""
    print(f"Plotting active learning margin to '{filename}'...")

    x0_grid = np.linspace(full_data[:, 0].min(), full_data[:, 0].max(), 200)
    x1_grid = np.linspace(full_data[:, 1].min(), full_data[:, 1].max(), 200)
    X0_mesh, X1_mesh = np.meshgrid(x0_grid, x1_grid)
    grid_points = np.vstack([X0_mesh.ravel(), X1_mesh.ravel()]).T
    
    class_probabilities = gpc_model.predict_proba(grid_points)
    
    # Calculate the margin: the difference between the top two probabilities[cite: 483].
    # A small margin means the model is uncertain.
    sorted_probabilities = np.sort(class_probabilities, axis=1)
    margin = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
    
    plt.figure(figsize=(8, 7))
    # A smaller margin (more uncertainty) will be brighter in this plot
    plt.imshow(
        1 - margin.reshape(X0_mesh.shape),
        extent=(X0_mesh.min(), X0_mesh.max(), X1_mesh.min(), X1_mesh.max()),
        origin='lower',
        aspect='auto',
        cmap='viridis'
    )
    cbar = plt.colorbar()
    cbar.set_label('Model Uncertainty (1 - Margin)')

    # --- Demonstrate Sampling Strategies ---
    # 1. Margin Sampling: Query the points with the HIGHEST uncertainty (smallest margin).
    most_uncertain_indices = np.argsort(margin)[:NUM_POINTS_TO_QUERY]
    margin_sampling_points = grid_points[most_uncertain_indices]
    plt.scatter(margin_sampling_points[:, 0], margin_sampling_points[:, 1], c='red', 
                marker='s', s=150, label='Margin Sampling (Most Informative)', edgecolors='black')

    # 2. Random Sampling: Query random points from the remaining dataset.
    training_set_tuples = {tuple(row) for row in training_data[:, :-1]}
    full_data_tuples = {tuple(row) for row in full_data[:, :-1]}
    unseen_data_points = np.array(list(full_data_tuples - training_set_tuples))
    random_indices = np.random.choice(len(unseen_data_points), NUM_POINTS_TO_QUERY, replace=False)
    random_sampling_points = unseen_data_points[random_indices]
    plt.scatter(random_sampling_points[:, 0], random_sampling_points[:, 1], c='cyan', 
                marker='^', s=150, label='Random Sampling', edgecolors='black')
    
    plt.title('Active Learning: Margin Sampling vs. Random Sampling')
    plt.xlabel(r'Polymer Volume Fraction ($\phi_p$)')
    plt.ylabel(r'A-Block Fraction ($f_A$)')
    plt.legend()
    plt.savefig(filename)
    plt.close()

def main():
    """Main execution function."""
    from create_surrogate_map import load_and_sample_data # Reuse the function from the first script
    
    sparse_training_data, full_data = load_and_sample_data(
        GROUND_TRUTH_DATA_FILE, 
        SAMPLE_SIZES_PER_CLASS, 
        RANDOM_SEED
    )
    
    # Train the GPC model
    X_train = sparse_training_data[:, :-1]
    y_train = sparse_training_data[:, -1]
    kernel = 1.0 * RBF(1.0)
    gpc_model = GaussianProcessClassifier(kernel=kernel, random_state=RANDOM_SEED).fit(X_train, y_train)

    # Create the visualizations
    plot_classification_result(gpc_model, sparse_training_data, full_data, 'gpc_classification_result.png')
    plot_active_learning_margin(gpc_model, full_data, sparse_training_data, 'active_learning_margin.png')
    
    print("\nDemonstration complete. Check the generated PNG files.")

if __name__ == "__main__":
    main()