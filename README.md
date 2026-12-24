# Zelta
Protect your unprotected valuables.

Zelta is a camera worn on a toddler's chest. It finds water in ordinary RGB pictures, estimates how far away the water is, and raises a warning or danger alert.

**Everything is in one notebook: [`Zelta.ipynb`](Zelta.ipynb).** [Open it in Google Colab](https://colab.research.google.com/github/TorteyPoka/Zelta/blob/main/Zelta.ipynb), choose a GPU, and run the cells from top to bottom.

> Zelta is an extra layer of protection. It never replaces an adult watching. The camera cannot see water behind or beside the child, and no trained model ships with this repository yet.

## Dataset
```text
my_dataset/
├── images/1.jpg     the original picture
└── masks/1.png      same number, same size: water is white, everything else is black
```
Every image needs a mask. Training does not start if one is missing or is not black and white.

## What the notebook does
1. Trains on a public dataset, ADE20K from MIT, rewritten in the format above. Its pictures are for non-commercial research and education only.
2. Continues training on your own dataset.
3. Measures the distance to the water from the camera's height and tilt.
4. Raises `DANGER` at 2 m or closer and `WARNING` for water farther away. It shows `FAULT` if the camera cannot see.

## Tests
`tests/` runs the notebook's own code on computer-drawn scenes, so it checks the code, not how well a model finds real water.

```bash
pip install -r requirements.txt
python -m pytest
```
