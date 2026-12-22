# Microscopy Image Analysis Platform

![anteprima](Screen_microscopy-platform.png)

This is my project on nucleus segmentation in fluorescence microscopy images, made during the ITS Prime AI Specialist course. I wanted to see how far a classic image processing pipeline can go, how much a pretrained deep learning model (Cellpose) improves on it, and whether fine-tuning that model on my dataset helps.
Short answer: Cellpose is much better than the classic method. Fine-tuning did not give a meaningful improvement.
It is a study project, not a diagnostic tool.

## What it does

* Loads a TIFF, PNG or JPG image (8 or 16 bit)
* Segments the nuclei with Otsu + watershed or with Cellpose
* Measures each object (area, perimeter, circularity, eccentricity, solidity, intensity and more)
* Shows outlines, summary table and histograms in a Streamlit page
* Exports the measurements to CSV
* Compares the predictions with ground truth masks (precision, recall, F1, IoU)

## Dataset

BBBC039 (https://bbbc.broadinstitute.org/BBBC039) from the Broad Bioimage Benchmark Collection: 200 images of U2OS cell nuclei, 520x696 px, 16 bit, with annotated masks and an official training / validation / test split.

## Results

All numbers below are on the official test split (50 images, 5720 annotated nuclei). An object counts as found when its IoU with an annotated nucleus is at least the threshold.

| Model | Training images | F1@0.5 | F1@0.75 | F1@0.9 | Mean IoU |
|---|---|---|---|---|---|
| Classic (Otsu + watershed) | - | 0.859 | 0.683 | 0.257 | 0.827 |
| Cellpose pretrained | - | 0.957 | 0.928 | 0.765 | 0.926 |
| Cellpose fine-tuned | 1 | 0.956 | 0.924 | 0.749 | 0.924 |
| Cellpose fine-tuned | 5 | 0.958 | 0.923 | 0.766 | 0.927 |
| Cellpose fine-tuned | 25 | 0.956 | 0.922 | 0.764 | 0.925 |
| Cellpose fine-tuned | 98 | 0.959 | 0.924 | 0.762 | 0.923 |

Learning curve (results/learning_curve.png)
The y axis of the plot is very zoomed in, so the gaps look bigger than they are. The last point is labelled 100 in my notebook, but 2 of the 100 training images have fewer than 5 nuclei and are skipped, so it is really 98.

## About the fine-tuning

The fine-tuning did not produce a significant improvement over the pretrained Cellpose model. At IoU 0.5 the mean difference is between -0.002 and +0.001, and at 0.75 all four fine-tuned models are slightly below the pretrained one (by about 0.005).
I decided to keep this part in the project anyway. It shows how I tried to adapt a pretrained model to a specific dataset, with a separate test set and a learning curve, and what happened when the improvement I expected did not show up.
My possible explanations (I have not tested them):

* the pretrained model is already very good on this kind of image, so there is little room left
* Colab limits forced me to train for only 30 epochs x 30 steps (900 updates per model)
* I did not tune the learning rate or the weight decay, and I ran only one seed

## Images where the classic method fails

Before the fine-tuning I looked at the hardest images (run on CPU with Cellpose 4.2.1.1):

| Image | Annotated | Classic finds | Cellpose finds | F1 classic / Cellpose |
|---|---|---|---|---|
| F22_s6 | 152 | 3 | 146 | 0.01 / 0.98 |
| E05_s2 | 180 | 84 | 172 | 0.17 / 0.97 |
| A12_s7 | 69 | 19 | 61 | 0.23 / 0.74 |
| H06_s6 | 154 | 46 | 154 | 0.31 / 0.75 |
| F13_s7, L01_s2, L10_s6 | 0 | 586 / 910 / 755 | 0 / 0 / 0 | not defined |

On the three images with no annotated nuclei the classic method segments noise, while Cellpose finds nothing. The test split has no empty images, so the false_objects_in_empty_images column in summary.csv does not tell anything.

## Installation

I used Python 3.13 on Windows. Python 3.15 did not work for me because scikit-image had no prebuilt package and pip tried to compile it.

py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

This also installs Cellpose and PyTorch, so the download is big.

## Usage

streamlit run streamlit_app.py
python -m pytest -v

In the app, Cellpose is the default engine when installed. On my PC without a GPU it takes about 3 minutes per image, so it starts only when you press the button.

Evaluation on a dataset:

python evaluate.py --images IMAGES --masks MASKS --metadata METADATA --subset test --out classic.csv
python evaluate.py --images IMAGES --masks MASKS --metadata METADATA --subset test --engine cellpose --out cellpose.csv

Other options: --model PATH, --every N, --only WORD, --limit N, --resume, --inspect

Fine-tuning:

python train_cellpose.py --images IMAGES --masks MASKS --metadata METADATA --out runs --n-train 25 --epochs 30 --steps-per-epoch 30 --name nuclei_n25

I ran the full experiment with notebooks/finetune_cellpose.ipynb on a Colab Tesla T4 (Cellpose 4.3). Each training run took about 16 minutes. The trained models are about 1.2 GB each and are not in the repository.

## Project structure

streamlit_app.py    web interface
evaluate.py         evaluation against ground truth
train_cellpose.py   fine-tuning
make_samples.py     synthetic images for manual tests
app/                loading, segmentation, metrics, dataset, report
tests/              19 tests on synthetic data
notebooks/          Colab experiment
results/            fine-tuning results on the test split
csv/                earlier evaluations on CPU

