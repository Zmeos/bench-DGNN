# Benchmarking Graph Neural Networks on Dynamic Link Prediction

This is the code for the paper:

> Joakim Skarding, Matthew Hellmich, Bogdan Gabrys and Katarzyna Musial (2022).
> **A Robust Comparative Analysis of Graph Neural Networks on Dynamic Link Prediction.**
> *IEEE Access*, 10, 64146–64160. [doi:10.1109/ACCESS.2022.3175981](https://doi.org/10.1109/ACCESS.2022.3175981)

The repository was first published anonymously at
[xkcd1838/bench-DGNN](https://github.com/xkcd1838/bench-DGNN) for the paper's double-blind
review. This is the authors' copy, with the same history. If you use the code, please cite the
paper (see [Citation](#citation)).

> **Correction (2024).** The paper has a published correction:
> [doi:10.1109/ACCESS.2023.3336229](https://doi.org/10.1109/ACCESS.2023.3336229)
> (*IEEE Access*, 12, 6912–6913). In short: the integrated DGNN is GCRN (Seo et al.), not
> GC-LSTM; the metric is average precision (AP), not mean AP (mAP); and a forward-leakage bug
> had inflated the heuristics' scores. With it fixed, heuristics score best on AP and DGNNs,
> particularly continuous DGNNs, score best on AUC. The results in section 6.2 are the corrected
> ones.

A framework for training graph neural networks on dynamic networks (temporal graphs). The framework enables the comparison of discrete and continuous models on the discrete network representation. Four types of methods are supported: Link predicion heuristics, static GNNs, discrete DGNNs and continuous DGNNs. This framework is a heavily modified extension of the [EvolveGCN framework](https://github.com/IBM/EvolveGCN).

## 1. Installation
### 1.1 Requirements
1. Install [Singularity 3.5.3](https://github.com/hpcng/singularity/blob/master/INSTALL.md).
2. Install [CUDA 11.0](https://developer.nvidia.com/cuda-11.0-download-archive) (Optional for CPU training)

Memory requirements differ between datasets and models. 64GB RAM and 24GB vRAM is required for the largest dataset-models combinations (e.g. EGCN on Autonomous). 

### 1.2 Build container
In the root directury, run the following script to build the singularity container. Expect the building to take a couple of hours. The script builds the container and places it in the parent directory (outside of the repository). The container takes up roughly 7.5GB disk space.
```
./build_container.sh 
```

If you do not wish to use a singularity container, you can look at the installation process in the container definition file, `container.def` and install the dependencies manually. 

## 2. Download datasets
| Datasets           | Download                                                         |
| ------------------ | ---------------------------------------------------------------- |
| Enron              | [link](http://networkrepository.com/ia-enron-employees.php)      |
| UC Irvine          | [link](http://konect.cc/networks/opsahl-ucforum/)                |
| Bitcoin-OTC        | [link](https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html) |
| Autonomous-systems | [link](http://snap.stanford.edu/data/as-733.html)                |
| Wikipedia          | [link](https://snap.stanford.edu/jodie/)                         |
| Reddit             | [link](https://snap.stanford.edu/jodie/)                         |

Place the downloaded datasets in the `experiment/data` folder. 

## 3. Implemented GNN models
| Models      | Paper                                    | Code                                                                                                                                       |
| ----------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| GCN         | [link](https://arxiv.org/abs/1609.02907) | [link](https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html#torch_geometric.nn.conv.GCNConv)                                 |
| GAT         | [link](https://arxiv.org/abs/1710.10903) | [link](https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html#torch_geometric.nn.conv.GATConv)                                 |
| EvolveGCN-H | [link](https://arxiv.org/abs/1902.10191) | [link](https://github.com/IBM/EvolveGCN)                                                                                                   |
| EvolveGCN-O | [link](https://arxiv.org/abs/1902.10191) | [link](https://github.com/IBM/EvolveGCN)                                                                                                   |
| GCRN (called GC-LSTM in the code and configs) | [link](https://arxiv.org/abs/1612.07659) | [link](https://pytorch-geometric-temporal.readthedocs.io/en/latest/modules/root.html#torch_geometric_temporal.nn.recurrent.gc_lstm.GCLSTM) |
| TGAT        | [link](https://arxiv.org/abs/2002.07962) | [link](https://github.com/StatsDLMathsRecomSys/Inductive-representation-learning-on-temporal-graphs)                                       |
| TGN         | [link](https://arxiv.org/abs/2006.10637) | [link](https://arxiv.org/abs/2006.10637)                                                                                                   |
## 4. Quick run
Code and scripts relevant to the experiment is found in the `experiment` folder. You can run a quick test run (3 min) with the `quick.yaml` found in the `config` folder. Run scripts are found in the `run_scripts` folder. How to run a quick run is shown below.

```
./run_scripts/run_cpu.sh config/quick.yaml #Change to run_gpu.sh if you want to untilize the GPU
```

If you wish to run the quick run without the helper script that can be done with the following command.
```
singularity exec ../../container.sif python run_exp.py --config_file config/quick.yaml
```

## 5. Running in the background
Helper scripts for convenient background running is also included.
```
./run_scripts/nohup_run_gpu.sh config/quick.yaml
```

## 6. Reproducing results
### 6.1 Grid search
To replicate the grid search, use the configurations in the `config/grid_searches` folder. For example to start a grid search with the Enron dataset using the GCN model.
```
./run_scripts/run_gpu.sh config/grid_searches/enron_gcn.yaml
```

For a different dataset or model, use the appropriate yaml file in the `config/grid_searches` folder.

Beware that most of the grid searches (one model on one dataset) takes days (in some cases weeks) to finish if run on a single computer with a single GPU.

It is also possible to run just one parameter setting. This is useful for running multiple parameter settings in parallel.
```
./run_scripts/run_gpu.sh config/grid_searches/enron_gcn.yaml --one_cell
```

By default the framework will check the log folders to see whether the next cell has already been run, and if it finds a log corresponding to that cell, it will skip to the next one. Thus it is simply to restart a grid search if it is interrupted.

### 6.2 Final results
The best parameters found during our grid search is in the `config/stability` folder. To replicate our results, run these configurations with 4 different seeds. Again an example with Enron and GCN.

```
./run_scripts/run_gpu.sh config/stability/enron_gcn.yaml
```

These are the corrected results, Tables 1 and 2 of the
[2024 correction](https://doi.org/10.1109/ACCESS.2023.3336229). Scores are the mean, with the standard
deviation in parentheses, over four runs with different random seeds. The heuristics (CN, AA,
Jaccard, Newton, CCPA) are deterministic. The best score per dataset is in bold. † marks runs that
were not done (see Section III-E3 of the paper). Random is completely random predictions;
R-embed is the decoder given random embeddings. The original paper's tables, and the earlier
version of this table, are superseded.

> **Note on the heuristics code.** The heuristic results (CN, AA, Jaccard, Newton, CCPA) above come
> from the corrected code described in the 2024 correction. The heuristics code in this repository
> predates that fix, which was made after the code was published here, so rerunning the heuristics
> with it may not reproduce these numbers. The correction places the leakage in the heuristics
> experiments.

##### Average precision (AP)
| Models  | Enron | UC | Bitcoin-OTC | Autonomous | Wikipedia | Reddit |
| ------- | ----- | -- | ----------- | ---------- | --------- | ------ |
| Random | 0.003 (0.000) | 2e-5 (0.000) | 2e-6 (0.000) | 2e-4 (0.000) | 3e-5 (0.000) | 2e-4 (0.000) |
| R-embed | 0.003 (0.000) | 3e-5 (0.000) | 3e-6 (0.000) | 0.002 (0.001) | 3e-5 (0.000) | 2e-4 (0.000) |
| CN | 0.229 | 0.042 | 0.002 | 0.933 | 0.086 | 0.195 |
| AA | 0.231 | 0.057 | 0.004 | **0.934** | 0.086 | 0.195 |
| Jaccard | 0.222 | 0.046 | 0.003 | 0.130 | 0.040 | 0.012 |
| Newton | 0.241 | **0.066** | **0.007** | 0.933 | **0.090** | **0.207** |
| CCPA | 0.281 | 0.065 | 0.003 | 0.933 | 0.087 | 0.196 |
| GCN | 0.337 (0.027) | 0.021 (0.005) | 1e-5 (0.000) | 0.012 (0.014) | 3e-4 (0.000) | 0.025 (0.010) |
| GAT | 0.055 (0.021) | 0.018 (0.007) | 4e-5 (0.000) | 0.025 (0.017) | 4e-4 (0.001) | 0.015 (0.004) |
| EGCN-H | 0.307 (0.043) | 0.013 (0.004) | 0.002 (0.001) | 0.190 (0.034) | 0.004 (0.001) | 0.039 (0.009) |
| EGCN-O | **0.360** (0.011) | 0.014 (0.002) | 0.002 (0.001) | 0.165 (0.033) | 0.005 (0.001) | 0.032 (0.016) |
| GCRN | 0.214 (0.123) | 0.044 (0.003) | 0.002 (0.001) | 0.386 (0.029) | 0.007 (0.001) | 0.097 (0.007) |
| TGAT | 0.025 (0.001) | 0.006 (0.001) | 6e-5 (0.000) | † | 0.006 (0.000) | 0.108 (0.007) |
| TGN | 0.004 (0.001) | 0.007 (0.001) | 0.001 (0.000) | † | 0.004 (0.000) | 0.042 (0.009) |

##### AUC
| Models  | Enron | UC | Bitcoin-OTC | Autonomous | Wikipedia | Reddit |
| ------- | ----- | -- | ----------- | ---------- | --------- | ------ |
| Random | 0.521 (0.048) | 0.497 (0.013) | 0.487 (0.008) | 0.500 (0.000) | 0.501 (0.001) | 0.499 (0.001) |
| R-embed | 0.443 (0.084) | 0.514 (0.023) | 0.497 (0.007) | 0.516 (0.009) | 0.505 (0.003) | 0.504 (0.008) |
| CN | 0.831 | 0.627 | 0.638 | 0.975 | 0.650 | 0.719 |
| AA | 0.832 | 0.627 | 0.638 | 0.975 | 0.650 | 0.719 |
| Jaccard | 0.830 | 0.627 | 0.523 | **0.977** | 0.650 | 0.906 |
| Newton | 0.833 | 0.628 | 0.694 | 0.973 | 0.686 | 0.811 |
| CCPA | 0.834 | 0.628 | 0.783 | 0.973 | 0.686 | 0.799 |
| GCN | 0.898 (0.084) | 0.646 (0.023) | 0.220 (0.054) | 0.562 (0.094) | 0.897 (0.007) | 0.759 (0.093) |
| GAT | 0.829 (0.017) | 0.618 (0.053) | 0.618 (0.029) | 0.566 (0.103) | 0.275 (0.009) | 0.947 (0.025) |
| EGCN-H | 0.913 (0.049) | 0.690 (0.046) | 0.788 (0.005) | 0.878 (0.043) | 0.675 (0.032) | 0.951 (0.009) |
| EGCN-O | **0.926** (0.027) | 0.662 (0.054) | 0.771 (0.016) | 0.904 (0.036) | 0.708 (0.006) | 0.937 (0.021) |
| GCRN | 0.819 (0.184) | 0.579 (0.026) | 0.792 (0.000) | 0.944 (0.007) | 0.706 (0.006) | 0.968 (0.001) |
| TGAT | 0.545 (0.055) | 0.875 (0.005) | 0.827 (0.046) | † | 0.948 (0.001) | **0.985** (0.000) |
| TGN | 0.681 (0.153) | **0.947** (0.001) | **0.869** (0.014) | † | **0.965** (0.002) | 0.969 (0.001) |

## Citation
```bibtex
@article{skarding2022robust,
  author  = {Skarding, Joakim and Hellmich, Matthew and Gabrys, Bogdan and Musial, Katarzyna},
  title   = {A Robust Comparative Analysis of Graph Neural Networks on Dynamic Link Prediction},
  journal = {IEEE Access},
  volume  = {10},
  pages   = {64146--64160},
  year    = {2022},
  doi     = {10.1109/ACCESS.2022.3175981}
}

@article{skarding2024corrections,
  author  = {Skarding, Joakim and Hellmich, Matthew and Gabrys, Bogdan and Musial, Katarzyna},
  title   = {Corrections to ``A Robust Comparative Analysis of Graph Neural Networks on Dynamic Link Prediction''},
  journal = {IEEE Access},
  volume  = {12},
  pages   = {6912--6913},
  year    = {2024},
  doi     = {10.1109/ACCESS.2023.3336229}
}
```
