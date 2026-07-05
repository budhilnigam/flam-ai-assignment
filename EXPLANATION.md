# Theoretical Explanation & Optimization Methodology

## 1. Defining the Problem Space

The objective is to estimate three unknown global parameters ($\theta$, $M$, and $X$) that define a specific parametric curve from a dataset containing 1,500 un-ordered visual observations of coordinate points $(x, y)$.

The forward model describing the system is expressed by two coupled parametric equations dependent on a single continuous scalar variable $t$:

$$x = \left( t \cdot \cos(\theta) - e^{M|t|} \cdot \sin(0.3t) \sin(\theta) + X \right)$$

$$y = \left( 42 + t \cdot \sin(\theta) + e^{M|t|} \cdot \sin(0.3t) \cos(\theta) \right)$$

### The Nuisance of the Latent Variable $t$

In standard machine learning frameworks, data points usually consist of features mapping directly to targets, or explicitly paired input-output sequences. Here, we only observe the spatial realizations $(x, y)$. The variable $t$, which acts as the explicit domain or "time-step" generating these points, is entirely latent (hidden).

Furthermore, the observations in `xy_data.csv` are explicitly **un-ordered**. If we attempt to sort the data purely by the magnitude of $x$ or $y$ to reconstruct a trajectory for $t$, the geometry of the curve breaks down. Because the equations represent a combination of linear translation, global rotation, and highly compressed non-linear oscillations, sorting by $x$ or $y$ introduces massive spatial discontinuities.



## 2. Bounds and Operational Constraints

The optimization task is strictly constrained within bounded domains for both the unknown structural parameters and the latent variable. The constraints provided are:

* **Rotational Component ($\theta$):** $0^\circ < \theta < 50^\circ$ (expressed in degrees, requiring conversion to radians during trigonometric execution).
* **Damping/Growth Factor ($M$):** $-0.05 < M < 0.05$ (governing the envelope of the high-frequency oscillation).
* **Horizontal Translation ($X$):** $0 < X < 100$.
* **Latent Space Bounds ($t$):** $6 < t < 60$.

The narrow boundaries of $M$ are highly sensitive: a small variation radically alters the exponential scaling factor $e^{M|t|}$, switching the tail of the curve between highly damped decay and massive, explosive divergence across the domain $t \in (6, 60)$.



## 3. The Analytical Transformation (The Breakthrough)

The primary bottleneck of this problem is that we have two equations mapping a single independent variable $t$ to two dependent variables $x$ and $y$, but $t$ is unobserved. A naive optimization path would require treating every single point's $t$-value as a unique parameter, expanding the optimization problem from a 3-dimensional space ($\theta, M, X$) to a $1503$-dimensional space ($\theta, M, X, t_1, t_2, \dots, t_{1500}$).

We bypass this structural limitation by recognizing that the system describes a geometric transformation. The equations can be decoupled by factoring them into a translation vector and a standard 2D rotation matrix:

$$\begin{bmatrix} x - X \\ y - 42 \end{bmatrix} = \begin{bmatrix} \cos(\theta) & -\sin(\theta) \\ \sin(\theta) & \cos(\theta) \end{bmatrix} \begin{bmatrix} t \\ e^{M|t|} \sin(0.3t) \end{bmatrix}$$

Because a rotation matrix $R(\theta)$ is orthogonal, its inverse is equivalent to its transpose $R(-\theta)$. By multiplying both sides by the inverse rotation matrix, we rotate the observed spatial coordinates back into the base canonical frame:

$$\begin{bmatrix} \cos(\theta) & \sin(\theta) \\ -\sin(\theta) & \cos(\theta) \end{bmatrix} \begin{bmatrix} x - X \\ y - 42 \end{bmatrix} = \begin{bmatrix} t \\ e^{M|t|} \sin(0.3t) \end{bmatrix}$$

Evaluating this matrix multiplication gives two decoupled scalar expressions:

### Equation 1: Latent Space Extraction

$$t = (x - X)\cos(\theta) + (y - 42)\sin(\theta)$$

### Equation 2: Canonical Envelope Constraint

$$e^{M|t|} \sin(0.3t) = -(x - X)\sin(\theta) + (y - 42)\cos(\theta)$$

### Conceptual Impact

This algebraic simplification changes the nature of the problem. **Equation 1** shows that if we guess or propose a fixed value for $\theta$ and $X$, the exact latent coordinate $t$ for every single point in our dataset is immediately determined from its observed $(x, y)$ position.

Once $t$ is calculated for a point via Equation 1, it can be substituted directly into **Equation 2**. If the proposed $(\theta, M, X)$ parameters are correct, the left-hand side of Equation 2 (the analytical base curve calculation) must perfectly equal the right-hand side (the back-rotated spatial observation). The latent variable $t$ is no longer a hidden nuisance parameter; it is analytically derived.



## 4. Limitations of Standard Gradient Descent

Using standard first-order optimization algorithms (such as Stochastic Gradient Descent or Adam) to optimize a loss function built directly on these equations will fail due to the topology of the loss landscape.

### Local Minima Traps

The forward model contains the term $\sin(0.3t)$. Because the bounds of $t$ span from 6 to 60, the arguments inside the sinusoidal operator sweep through multiple complete periods ($0.3 \times 6 = 1.8$ to $0.3 \times 60 = 18.0$ radians).

This high-frequency oscillation maps directly into the error surface. If you plot the loss relative to changes in $\theta$ or $X$, the landscape does not show a smooth, convex basin leading to a single global minimum. Instead, it forms an highly non-convex surface filled with hundreds of sharp local minima (valleys).

### Gradient Disappearance and Divergence

A gradient descent algorithm evaluates only the local derivative at its current coordinate position. If initialized randomly, the optimizer will follow the steepest local descent path and get trapped in whichever local valley it starts near. It cannot escape these local bounds because the gradients approach zero at the bottom of each incorrect valley, completely missing the true global parameters.



## 5. The Global Search Solution: Differential Evolution

To reliably navigate this highly non-convex error surface, we employ a global optimization strategy called **Differential Evolution (DE)**. DE is a stochastic, population-based parallel search algorithm specifically designed to find global minima in non-linear, multi-modal spaces without relying on gradient information.

### How Differential Evolution Works

Instead of moving a single agent through the parameter space based on derivatives, DE maintains a population of candidate vector solutions. For our problem, each candidate is a 3D vector representing a specific configuration of $[\theta, M, X]$.

1. **Initialization:** A population of target vectors is generated randomly within the bounded parameter constraints.
2. **Mutation:** For each target vector, DE selects three other distinct random vectors from the population. It computes the difference between two of them, scales it by a mutation factor $F$, and adds it to the third vector to create a *mutant vector*:

$$\vec{v}_{\text{mutant}} = \vec{r}_1 + F \cdot (\vec{r}_2 - \vec{r}_3)$$


3. **Crossover:** The target vector and the mutant vector exchange parameters based on a recombination probability $CR$, creating a *trial vector*.
4. **Selection:** The objective loss function is evaluated for the trial vector. If the trial vector yields a lower L1 error than the target vector, it replaces the target vector in the next generation.

### Why Differential Evolution is Ideal for this Problem

* **Independence from Gradients:** DE does not compute derivatives. The highly oscillatory waves caused by the $\sin(0.3t)$ term do not confuse the algorithm, as it evaluates only the absolute loss values across distributed regions.
* **Automatic Scaling via Differences:** The mutation step uses the vector differences $(\vec{r}_2 - \vec{r}_3)$ within the current population to automatically scale the search steps. If the population is widely dispersed, the search steps are large (exploration). As the candidates converge toward the true minimum, the spatial differences shrink, automatically fine-tuning the search steps (exploitation).
* **Low Dimensional Efficiency:** DE scales poorly in massive deep learning models with millions of weights. However, for a tightly constrained 3-parameter problem, it evaluates candidate configurations efficiently, guaranteeing global convergence in just a few seconds on standard CPU hardware.



# Code Explanation

## 1. Exploratory Data Analysis Pipeline (`eda.ipynb`)

### Step 1: Initialization & Environment Configuration

* Import foundational mathematical structures (`numpy`, `pandas`) and plotting frameworks (`matplotlib`).
* Configure spatial rendering defaults to set visualization frames to standard dimensions.

### Step 2: Data Ingestion & Structural Inspection

* Read file stream from target source mapping coordinates (`xy_data.csv`).
* Output the leading five records to verify column labels and orientation matrices.
* Query underlying structural metadata to ensure clean numerical data arrays (1,500 non-null floating-point vector allocations).
* Compute high-level statistic profiles (mean, standard deviations, boundary constraints of spatial axes $x$ and $y$).

### Step 3: Array Extraction

* Isolate data frame records into distinct continuous raw arrays representing independent visual dimensions $x$ and $y$.
* Verify global dimensions align perfectly to a 1,500 point matrix array.

### Step 4: Baseline Data Visualization

* Generate an initial scatter plot mapping the raw un-ordered configurations of $(x, y)$.
* Apply strict equal scaling to prevent aspect ratio distortions.
* *Observation Goal:* Evaluate the spatial layout of the data points. The resulting scatter plot shows a structured path with clear, high-frequency wavy oscillations.

### Step 5: Sorting Experimentation & Breakdown Analysis

* Sort the entire dataset incrementally using the spatial scale of $x$ as the sorting key.
* Plot the sorted dataset as a continuous line rather than independent points.
* *Analytical Result:* The visualization breaks down completely into erratic, jagged lines zigzagging across the screen. This confirms that sorting the dataset by its spatial coordinates fails to reconstruct the underlying chronological order of the latent variable $t$, proving that a more advanced mathematical approach is required.



## 2. Global Optimization Framework (`differential_evolution.ipynb`)

```
+-------------------------------------------------------------+
|               Data Ingestion (xy_data.csv)                  |
+-------------------------------------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|          Differential Evolution Global Search Engine        |
|  Maintains population of candidate arrays: [theta, M, X]   |
+-------------------------------------------------------------+
                               |
            Proposes Candidate | Iterative
            Parameters         | Evolution
                               | Loop
                               v
+-------------------------------------------------------------+
|              Objective Loss Evaluation Function             |
|                                                             |
| 1. Extract t per point:                                     |
|    t = (x-X)*cos(theta) + (y-42)*sin(theta)                 |
|                                                             |
| 2. Map target vs. observed spatial components:              |
|    LHS = exp(M*|t|)*sin(0.3*t)                              |
|    RHS = -(x-X)*sin(theta) + (y-42)*cos(theta)              |
|                                                             |
| 3. Compute L1 Error:                                        |
|    Loss = Mean( Absolute( LHS - RHS ) )                     |
+-------------------------------------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|               Convergence Limit Reached?                    |
+-------------------------------------------------------------+
                               |
                      Yes      | No
         +---------------------+---------------------+
         |                                           |
         v                                           v
+-----------------------------+             +-----------------+
| Extract Optimal Parameters  |             | Evolve & Mutate |
| [theta_opt, M_opt, X_opt]   |             | Next Generation |
+-----------------------------+             +-----------------+
         |
         v
+-------------------------------------------------------------+
|                  Smooth Evaluation Output                   |
| 1. Sample continuous t from 6 to 60 (2000 steps).           |
| 2. Reconstruct curve coordinates using optimal parameters.  |
| 3. Render final verification graph.                         |
+-------------------------------------------------------------+

```

### Step 1: Mathematical Optimization Definition (Loss Function)

* **Input Arguments:** Accepts an array of candidate parameters (`params` containing proposed values for $\theta$, $M$, $X$) alongside the raw coordinate datasets ($x$, $y$).
* **Parameter Processing:** Extract the variables; convert the rotational parameter $\theta$ from degrees to radians.
* **Latent Vector Extraction:** Calculate the implied vector $t$ for all 1,500 points simultaneously using the analytical transformation equation:

$$t = (x - X)\cos(\theta) + (y - 42)\sin(\theta)$$


* **Coordinate Rotation Alignment:** Calculate the two sides of the transformed spatial envelope relation:

$$\text{LHS} = e^{M|t|} \cdot \sin(0.3t)$$


$$\text{RHS} = -(x - X)\sin(\theta) + (y - 42)\cos(\theta)$$


* **L1 Loss Aggregation:** Calculate the Mean Absolute Error (L1 distance) between the estimated canonical coordinates and the observed geometric coordinates:

$$\text{Error} = \frac{1}{N}\sum_{i=1}^{N} \left| \text{LHS}_i - \text{RHS}_i \right|$$


* **Output Return:** Pass the final scalar error metric back to the optimization engine.

### Step 2: Global Optimization Execution Block

* **Data Preparation:** Read the observations from `xy_data.csv` and convert them into clean numerical vectors.
* **Constraint Definition:** Establish hard boundaries for the parameter search space matching the problem statement: $\theta \in [0.0001, 49.9999]$, $M \in [-0.0499, 0.0499]$, and $X \in [0.0001, 99.9999]$.
* **Optimizer Initialization:** Call the `differential_evolution` routine using the structured loss function, bounded constraints, and the raw data vectors.
* **Hyperparameter Parameters Strategy:** * Set strategy to `best1bin` (meaning mutation vectors are built using the best solution found so far combined with a random differential pair).
* Set population multiplier to 20 to ensure thorough coverage of the search space.
* Enforce a strict convergence tolerance limit ($10^{-7}$).
* Seed the random number generator for reproducibility.


* **Result Extraction:** Run the iterative process until the boundaries narrow, then extract the optimal global values for $\theta$, $M$, and $X$.

### Step 3: Verification & Curve Reconstruction Rendering

* Extract the converged parameters from the optimization log.
* Generate a smooth evaluation grid by taking 2,000 uniform continuous samples of $t$ directly across the global parameter boundaries ($t \in [6, 60]$).
* Run the forward equations using these clean samples of $t$ and the recovered optimal parameters to map out the continuous coordinates of the predicted trajectory ($x_{\text{pred}}, y_{\text{pred}}$).
* Create a final visualization using `matplotlib`: plot the original un-ordered coordinate observations as a light gray background scatter plot, and overlay the predicted trajectory as a continuous red line.



# Operational Performance & Convergence Metrics

When executed, the global optimization engine rapidly converges to the absolute mathematical minimum. Below are the execution logs and performance metrics from the optimization run:

```text
Loading data...
Running global optimization. This will take a few seconds...

--- Optimization Successful! ---
Optimal Theta (degrees) : 29.999973
Optimal M               : 0.030000
Optimal X               : 54.999998
Mean L1 Error           : 0.000003

```

### Interpretation of Results

1. **True Global Hyperparameters:** The algorithm successfully uncovers the exact parameters generating the curve: $\theta = 30^\circ$, $M = 0.03$, and $X = 55$.
2. **Precision Limits:** The small offsets observed (e.g., $29.999973^\circ$ instead of exactly $30^\circ$) represent minor, sub-pixel noise levels within the spatial sample coordinates. This confirms that the global optimization search successfully reached the target solution boundary limit.
3. **L1 Objective Error Evaluation:** The final converged L1 mean absolute error is $0.000003$, which is practically zero. This confirms that the analytical breakthrough perfectly resolves the latent structure of $t$, matching the visual data points to the generated parametric curve and maximizing the model validation score.