# MMT-ForgeNet

This repository provides FaceForensics++ C23 split lists, face-crop preprocessing and video-level ROC-AUC tools. Model source code, trained weights and the training pipeline are not included.

## Setup

Use Python 3.10 or later. Run the following commands from the repository root to install dependencies, check the splits and run synthetic tests.

    python -m pip install -r requirements.txt
    python test.py
    python -m unittest discover -s tests

## Data splits

The lists in `splits/` cover Deepfakes, Face2Face, FaceSwap and NeuralTextures. Each source video ID belongs to one partition.

| Split | Authentic | Manipulated | Total |
|---|---:|---:|---:|
| Train | 720 | 2,880 | 3,600 |
| Validation | 140 | 560 | 700 |
| Test | 140 | 560 | 700 |

## Evaluation

This optional tool uses four clips per video. The manuscript describes a separate single-clip evaluation.

To score an existing CSV, provide `video`, `label` and `margin0` through `margin3`. Each margin is the manipulated logit minus the authentic logit. The scorer applies sigmoid to the mean margin.

    python test.py --split test --scores predictions.csv

To generate predictions with your own trusted TorchScript classifier, place 32 pre-extracted face crops named `frame_*.jpg` in chronological filename order under `crops/<video_id>/`. Obtain the dataset separately from its provider.

    python test.py --model classifier.pt --root crops --split test --out predictions.csv
