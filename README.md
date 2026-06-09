# Overview

This repository is the PyTorch Lightning implementation of **Bs-EnvMotion**, an environment-aware spatio-temporal prediction project built on OpenSTL. The code focuses on moving-car radio-map sequence prediction and includes a VMLSTM model, MovingCar dataset support, and k2-map generation utilities for environment-enhanced motion modeling.

# requirements

To use this project, you can create a conda environment and install the required packages as follows.

```cmd
conda create -n bs-envmotion python=3.10
conda activate bs-envmotion
pip install -r myrequirements.txt
python setup.py develop
```

If you prefer the lightweight OpenSTL dependency list, you can also install:

```cmd
pip install -r requirements.txt
```

# Project Preparation

### A. Data Preparation

The MovingCar dataset is expected under `./data/movingcar`. The current dataloader reads car-wise radio-map sequences from:

```text
data/
└── movingcar/
    └── Frames_output_png/
        └── building{building_id}/
            └── trajectory{trajectory_id}/
                └── car{car_id}/
                    ├── frame_000.png
                    ├── frame_001.png
                    └── ...
```

Each valid sequence contains 20 frames. By default, the first 10 frames are used as input and the following 10 frames are used as prediction targets.

The k2-map generation scripts are provided in `k2generator/`. For MovingCar data, run:

```cmd
python k2generator/calculate_k2_movingcar.py
```

The script generates antenna maps, environment maps, and k2 maps from the moving-car frames, building contours, and radio maps. Please update the data paths in the script if your dataset is stored outside the default project data directory.

### B. Project Tree Arrangement

We recommend arranging the project tree as follows.

```text
├── configs
│   └── movingcar
│       ├── ConvLSTM.py
│       ├── PredRNN.py
│       ├── SimVP.py
│       ├── SwinLSTM-D.py
│       └── vmlstm.py
├── data
│   └── movingcar
│       └── Frames_output_png
├── Fig
│   └── add_building_overlay.py
├── k2generator
│   ├── calculate_k2.py
│   └── calculate_k2_movingcar.py
├── openstl
│   ├── datasets
│   │   └── dataloader_moving_car.py
│   ├── methods
│   │   └── vmlstm.py
│   └── models
│       └── vmlstm_model.py
├── specific
├── tools
│   ├── train.py
│   └── test.py
├── myrequirements.txt
├── requirements.txt
└── setup.py
```

# Train Bs-EnvMotion

An example training command is listed below.

```cmd
python tools/train.py \
  --dataname movingcar \
  --method vmlstm \
  --config_file configs/movingcar/vmlstm.py \
  --ex_name Car_VMLSTM \
  --batch_size 4 \
  --val_batch_size 4 \
  --epoch 200
```

You can also train baseline methods with the corresponding configuration files, for example:

```cmd
python tools/train.py \
  --dataname movingcar \
  --method ConvLSTM \
  --config_file configs/movingcar/ConvLSTM.py \
  --ex_name Car_ConvLSTM
```

# Test

To evaluate a trained checkpoint, use:

```cmd
python tools/test.py \
  --dataname movingcar \
  --method vmlstm \
  --config_file configs/movingcar/vmlstm.py \
  --ex_name Car_VMLSTM \
  --test \
  --ckpt_path path/to/checkpoint.ckpt
```

The default evaluation metrics for MovingCar are MSE, MAE, SSIM, and PSNR.

# Results and Reproduction

The main results will be updated after the experiments are finalized.

# Acknowledgement

This code is based on the [OpenSTL](https://github.com/chengtan9907/OpenSTL) repository. We thank the OpenSTL authors for their valuable open-source benchmark and PyTorch Lightning framework.
