# Zelta
Protect your unprotected valuables.

Zelta is a camera worn on a toddler's chest. It finds water in ordinary RGB pictures, estimates how far away the water is, and raises a warning or danger alert.

**Everything is in one notebook: [`Zelta.ipynb`](Zelta.ipynb).** [Open it in Google Colab](https://colab.research.google.com/github/TorteyPoka/Zelta/blob/main/Zelta.ipynb), choose a GPU, and run the cells from top to bottom.

> Zelta is an extra layer of protection. It never replaces an adult watching. The camera cannot see water behind or beside the child, and no trained model ships with this repository yet.

## Dataset
```text
MyDrive/Zelta/Dataset/
├── _image/1.jpg       the original picture
├── _mask_png/1.png    same size: water is white, everything else is black
└── _mask_json/1       the same mask from Label Studio (1.json also works)
```
Every picture needs both masks, and the two must agree. Training does not start if a mask is missing, damaged or different.

Floating plants with water all around them are labelled water. Plants joined to the bank are labelled non-water.

## What the notebook does
1. Trains on your own dataset. It learns only from pixels on which both masks agree.
2. Calibrates the camera from two pictures of a mark on the ground: one with the camera level and still, one with it held at its normal wearing height.
3. Measures the distance to the water along the ground, from the point under the camera, using that height and tilt. A motion sensor is optional and makes the tilt live.
4. Raises `DANGER` at 2 m or closer and `WARNING` for water farther away. It shows `FAULT` if the camera cannot see.

## Tests
`tests/` runs the notebook's own code on computer-drawn scenes, so it checks the code, not how well a model finds real water.

```bash
pip install -r requirements.txt
python -m pytest
```
