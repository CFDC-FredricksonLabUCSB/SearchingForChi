# SearchingForChi

This repository contains the supplementary information and example codes for the paper **"Data Efficient Methods for Determining Flory-Huggins χ Parameters in Multi-component Polymer Formulations"**.

The project presents limited implimentations of the **SMIPE (Surrogate Model-based Inverse Parameter Estimation)** workflow, a data-efficient method for determining Flory-Huggins (χ) interaction parameters in polymer systems. It leverages a combination of machine learning and physics-based modeling to derive accurate parameters from sparse experimental data.


### Boundary_NLR

The `run.py` script provides an alternative method for parameter estimation that directly fits the RPA model to a known spinodal boundary. Instead of matching a full surrogate map, this script is designed for scenarios where the phase boundary itself is the target data. It utilizes the `BoundarySeeker_NIPS_lite` class from `Boundary_NLR.py` to perform the optimization.

The script loads a set of composition points from `spinodal.dat` and uses the L-BFGS-B optimization algorithm to find the Flory-Huggins (χ) interaction parameters that make the determinant of the inverse structure factor at k=0 equal to zero for those points.

**Usage:**

To execute this workflow, ensure that `spinodal.dat`, `ref.dat` (containing an initial guess for χ parameters), and the relevant pre-computed form factor file (e.g., `nips_100.npy`) are present in the directory.

```bash
python run.py
```

The final optimized χ parameters will be saved to `chi_out.dat`.

## Methodology: The SMIPE Workflow

The core of this project is a multi-step workflow that combines a surrogate model with a physics-based model (Random Phase Approximation - RPA) and an efficient search algorithm (Bayesian Optimization).

1.  **Step 1: Create a Surrogate Phase Map (`create_surrogate_map.py`)**

      * The workflow begins by simulating a real-world scenario where only a small, sparse set of experimental data points is available.
      * A **Gaussian Process Classifier (GPC)** is trained on this sparse data to create a surrogate model that learns the underlying phase behavior.
      * This trained GPC then predicts the phase for the entire parameter space, generating a complete, continuous "surrogate phase map" which is saved as `gpc_surrogate_map.npy`.

2.  **Step 2: Inverse Parameter Estimation (`run_inverse_estimation.py`)**

      * The surrogate map from Step 1 is used as a target for a physics-based Random Phase Approximation (RPA) model.
      * **Bayesian Optimization** is employed to efficiently search the Flory-Huggins (χ) parameter space.
      * For each set of trial parameters, the RPA model's output is compared against the surrogate map. The optimizer uses the result to intelligently select the next parameters to test, ultimately converging on the optimal set of χ values that best reproduce the target map.

3.  **Active Learning Demonstration (`demonstrate_active_learning.py`)**

      * This script demonstrates *why* the SMIPE method is data-efficient.
      * It shows how the trained GPC surrogate model can identify regions of high uncertainty, which typically correspond to phase boundaries.
      * By calculating the prediction margin (the difference between the two most likely classifications), the model can guide future experiments to the most informative points, accelerating the refinement of the phase diagram.

## Prerequisites

To run this code, you will need the following Python libraries:

  * `numpy`
  * `scipy`
  * `matplotlib`
  * `scikit-learn`
  * `bayes_opt` (`bayesian-optimization`)

You can install them using pip:

```bash
pip install numpy scipy matplotlib scikit-learn bayesian-optimization
```

**Note:** This project also relies on a custom `rpa` library, which appears to be located in a parent directory (`../RPA-MultiComponent/`). Please ensure the project structure is maintained or adjust the `sys.path.append` calls in the scripts accordingly.

## Usage

The workflow is designed to be run in sequence.

**1. Generate the Surrogate Map:**
Execute the script to create the target map from sparse data. This will produce the `gpc_surrogate_map.npy` file.

```bash
python create_surrogate_map.py
```

**2. Run Inverse Parameter Estimation:**
Run the Bayesian Optimization to find the best-fit χ parameters for the RPA model. This script uses the file generated in the previous step.

```bash
python run_inverse_estimation.py --surrogate_map_file gpc_surrogate_map.npy
```

**3. Demonstrate Active Learning (Optional):**
To generate the visualizations that demonstrate the active learning component, run:

```bash
python demonstrate_active_learning.py
```

This will produce `gpc_classification_result.png` and `active_learning_margin.png`.
