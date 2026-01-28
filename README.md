# Project based on Ultralytics YOLO code implementation with multimodal input model

## I. Environment Setup

1. Existing v8 environment configuration
```
pip uninstall ultralytics
pip install -e .
```

2. New environment configuration
Create and enter environment
```
conda create -n myenv python==3.10
conda activate myenv
```

Automatically install all required packages
```
pip install -e .
```

Install PyTorch
```
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## II. Parameter Description

Based on the YOLOv12 source code, the following additional parameters have been added to this code:
Change to 3 to become the original YOLOv12 model, 6 for RGB + infrared. Only 3 or 6 are allowed, other channel numbers will cause errors. Both files must be modified consistently.

1. Training configuration file: ultralytics/cfg/default.yaml
```
ch: 6 # 6 or 3
```

2. Model configuration file: multimodal_models\v12\yolov12.yaml
```
ch: 6 # 6 or 3
```

## III. Dataset Preparation

Dataset folder must follow the naming convention strictly:
```
|-datasets
    |-LLVIP700
        |-images
        |-images_ir  # Additional image folder, contains infrared images
        |-labels
```

The code is based on the official YOLOv8 code implementation. Except for the additional parameters mentioned above, all other operations such as training and model modification are exactly the same as the official YOLOv8 code.

## IV. Training/Validation/Detection

Run main.py directly.
A pre-trained multimodal weight file (.pt) trained on the LLVIP dataset is provided.
700 LLVIP dataset images are provided for testing and validation.