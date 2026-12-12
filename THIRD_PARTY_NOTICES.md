# Third-Party Notices and License Scope

Unless noted otherwise below, original source code in this repository is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).

## Exclusions from the Apache-2.0 License

- **`docs/RutschN_Joint_Intervention_Detection_and_Causal_Discovery.pdf`**
  Copyright (c) 2023 Nadja Rutsch. All rights reserved. This MSc thesis document is provided for reading and academic reference and is not covered by the Apache-2.0 code license.

- **`src/causal_discovery/faria/`**
  Baseline implementation of DCDI-L taken from [goncalorafaria/causaldiscovery-latent-interventions](https://github.com/goncalorafaria/causaldiscovery-latent-interventions) (Faria et al., *Differentiable Causal Discovery Under Latent Interventions*, CLeaR 2022). Because the upstream repository does not include an explicit open-source license, this directory is **excluded** from this repository's Apache-2.0 license and remains subject to the rights of its original authors.

---

## Included Third-Party Components

### 1. NOTEARS (`src/causal_discovery/notears/`)
- **Upstream:** [xunzheng/notears](https://github.com/xunzheng/notears) (Zheng et al., *DAGs with NO TEARS: Continuous Optimization for Structure Learning*, NeurIPS 2018)
- **License:** Apache License, Version 2.0
- **Modifications:** Extended `src/causal_discovery/notears/linear.py` with `allin_linear`, `allin_linear_adv`, and `notears_linear_adv` to support weighted observational/interventional SCM estimation with learned biases and significance-based edge thresholding. Also includes `lbfgsb_scipy.py` based on Arthur Mensch's SciPy L-BFGS-B wrapper for PyTorch.

### 2. ENCO (`src/causal_discovery/enco/`, `src/data_generation/causal_graphs/`)
- **Upstream:** [phlippe/ENCO](https://github.com/phlippe/ENCO) (Lippe et al., *Efficient Neural Causal Discovery without Acyclicity Constraints*, ICLR 2022)
- **License:** BSD 2-Clause License

```text
Copyright (c) 2021, QUVA-Lab, University of Amsterdam
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- **Additional attribution within `enco/`:** `src/causal_discovery/enco/causal_discovery/multivariable_flow.py` is adapted from [slachapelle/dcdi](https://github.com/slachapelle/dcdi) (Brouillard et al., NeurIPS 2020), licensed under the **MIT License**.
- **Modifications:** Added `dag_to_mec`, `get_root_nodes`, `get_interventional_graph`, and `add_context_vars` in `src/data_generation/causal_graphs/graph_utils.py`, and updated deprecated `dtype=np.bool` references to `dtype=bool` for compatibility with NumPy >= 1.24.

### 3. causal-learn PC algorithm (`src/causal_discovery/pc/`)
- **Upstream:** [cmu-phil/causal-learn](https://github.com/cmu-phil/causal-learn) (CMU-CLeaR)
- **License:** MIT License
- **Modifications:** Modified `cit.py` and `SkeletonDiscovery.py` so invalid/degenerate Fisher-z conditional independence tests return `NaN` and remove the corresponding edge (matching the behavior of the R `pcalg` package).

```text
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
