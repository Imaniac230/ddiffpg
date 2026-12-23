# Diffusion Transformer Locomotion Controller (DiTLoCo)

## Core Algorithm Package

This repository is a fork of the original PyTorch implementation of DDiffPG. It contains the additional transformer model implementations, replay buffer extensions, and training scheme extensions to produce the new algorithm versions: Deep Transformer Diffusion Policy Gradient (DTDiffPG) and Transformer DIffusion POlicy (TDIPO), used in [DiTLoCo](https://Imaniac230.github.io/ditloco/).

---

- [Requirements](#requirements)
- [Installation](#installation)
    - [Install the core DDiffPG](#install_ddiffpg)
- [Usage](#usage)
    - [Train with DTDiffPG](#usage_dtdiffpg)
    - [Train with TDIPO](#usage_tdipo)
    - [Train with DDiffPG baseline](#usage_baselines)


## Requirements <a name="requirements"></a>

Developed on `Ubuntu 22.04`.


## Installation <a name="installation"></a>

### Install the core DDiffPG <a name="install_ddiffpg"></a>

1. Clone the package:

    ```bash
    git clone https://github.com/Imaniac230/ddiffpg.git -b diffusion_transformer
    cd ddiffpg
    ```

2. Create Conda environment and install dependencies (if not done already):

    ```bash
    conda env create -f environment.yml
    conda activate ditloco
    ```

3. Install MuJoCo 210 (required by core DDiffPG).

4. Install [D4RL](https://github.com/Farama-Foundation/D4RL) (required by core DDiffPG).

5. Install [panda-gym](https://github.com/qgallouedec/panda-gym) (required by core DDiffPG).

6. Install the core DDiffPG.

     ```bash
    pip install -e .
    ```


## Usage <a name="usage"></a>

This package is intended to be used as a core dependency for training in the [locomotion environment for DiTLoCo](https://github.com/Imaniac230/diffusion_controller). Continue with the usage steps from there.

If you want, however, you can also train the new transformer implementations in the original environments for DDiffPG using the provided training script in the `ais-publication` branch.

Plotting scripts for reproducing the corresponding plots from the DiTLoCo paper are also provided in the `ais-publication` branch.

### Train with DTDiffPG <a name="usage_dtdiffpg"></a>

```bash
git checkout ais-publication
python scripts/train_ais.py algo=dtdiffpg_algo env.name=antmaze-v2 use_obs_history="true"
```

### Train with TDIPO <a name="usage_tdipo"></a>

```bash
git checkout ais-publication
python scripts/train_ais.py algo=tdipo_algo env.name=antmaze-v2 use_obs_history="true"
```

### Train with DDiffPG baseline <a name="usage_baselines"></a>

```bash
git checkout ais-publication
python scripts/train_ais.py algo=ddiffpg_algo env.name=antmaze-v2 use_obs_history="true"
```
