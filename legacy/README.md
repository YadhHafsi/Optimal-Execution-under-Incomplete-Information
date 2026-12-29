# Previous version of the code

Neural-network scheme used in the first version of the paper. It is kept for reference only: it is not used by the current
version, and the notebooks need trained weights (`*.pth`) which are not in the repository.

| File | Content |
|---|---|
| `parameters.py` | Model parameters and numerical settings (they differ from Table 1 of the current version) |
| `Value_fun_NI.py` | Value function without intervention |
| `Operator_I1.py` | Fixed-point operator associated with the interventions |
| `I0_no_func.py` | Neural network, samples and training |
| `Value_function_approx.ipynb` | Training of the networks along the fixed-point iterations |
| `Value_function_exercice_region.ipynb` | Exercise regions |
