# FLAM AI (R&D) Assignment

## Final Estimated Parameters

* **$\theta$ (Rotation Angle):** $29.999973^\circ$ *(Target: $30^\circ$)*
* **$M$ (Damping Factor):** $0.030000$ 
* **$X$ (Horizontal Translation):** $54.999998$ *(Target: $55$)*

### Mathematical Equations 

Substituting the calculated variables into the system's forward model equations yields the final expected mathematical curve definitions:

$$x = \left( t \cdot \cos(29.999973^\circ) - e^{0.03|t|} \cdot \sin(0.3t) \sin(29.999973^\circ) + 54.999998 \right)$$

$$y = \left( 42 + t \cdot \sin(29.999973^\circ) + e^{0.03|t|} \cdot \sin(0.3t) \cos(29.999973^\circ) \right)$$

Where the parameter domain limits are bounded by:
$$6 < t < 60$$



## Interactive Plot

The full geometric visualization and verification plot mapping the raw data against the expected curve using these final coordinates can be accessed here:
**[https://www.desmos.com/calculator/nwgbspv7rp](https://www.desmos.com/calculator/nwgbspv7rp)**



## Repository Structure

  
* `xy_data.csv`: The raw dataset containing 1,500 un-ordered visual $(x, y)$ coordinate points.
* `eda.ipynb`: Initial data diagnostics & visual proof-of-concept.
* `differential_evolution.ipynb`: Implementation of the coordinate matrix transformation, global optimization search engine (differential evolution) and the curve plotting pipeline.
* **`EXPLANATION.md`**
Explanation on complete process and steps followed