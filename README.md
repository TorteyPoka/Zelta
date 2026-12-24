# Zelta
Protect your unprotected valuables.

Zelta is a camera worn on a toddler's chest. It finds water in ordinary RGB video, estimates how far away the water is, and raises a warning or danger alert.

> Zelta is an extra layer of protection. It never replaces an adult watching. The camera cannot see water behind or beside the child, and no trained model ships with this repository yet.

## How it works
1. **Find water.** A segmentation model marks every water pixel in the frame.
2. **Measure distance.** The camera's height and tilt turn the nearest water pixel into metres.
3. **Alert.** The level is based on the *closest* the water could be, given the likely tilt and height errors.

| Level | Meaning |
|---|---|
| `DANGER` | Water at or inside 2 m, or running off the bottom of the frame |
| `WARNING` | Water in view but farther away, or too far to measure |
| `CLEAR` | The camera sees no water. This is not a promise that the area is safe |
| `FAULT` | The lens is covered, too dark or sending nothing, so an adult must take over |

Change the distances in [`configs/device.yaml`](configs/device.yaml).

## Dataset
```text
my_dataset/
├── images/pool01_0001.jpg    the original picture
├── masks/pool01_0001.png     same name and size: water white (255), everything else black (0)
└── scenes.csv                optional: name,scene
```
- Name pictures `place_number`. All pictures of one place then go to the same set (training, validation or test), which keeps the test score honest.
- Include dry places with an all-black mask: shiny floors, glass, shadows, blue mats, wet-looking roads.
- Film from about 50 cm high, with the lens at the angle the device will have.

Training refuses a dataset that breaks this format and says which files are wrong.

## Use
[`Zelta.ipynb`](Zelta.ipynb) runs all of this in Google Colab. On your own machine (Python 3.10 or newer):

```bash
pip install -r requirements.txt
python -m zelta check my_dataset
python -m zelta train my_dataset --config configs/accurate.yaml --out runs/water
python -m zelta evaluate runs/water/best.pt my_dataset
python -m zelta run runs/water/best.pt walk.mp4 --tilt tilt.csv --out marked.mp4
python -m zelta run runs/water/best.pt 0            # live camera 0
python -m zelta export runs/water/best.pt water.onnx
```
`python -m zelta compare my_dataset` trains the accurate and fast setups on the same split and ranks them.

### Start from a public dataset
Convert its labels to the same white and black masks, train on it, then continue on your own pictures:

```bash
python -m zelta convert --images public/images --labels public/labels --water-ids 3 7 12 --out data/public
python -m zelta train data/public --out runs/public
python -m zelta train my_dataset --init-from runs/public/best.pt --out runs/water
```
The numbers after `--water-ids` are examples. Take the real ones from the dataset's own label list, and check its licence.

## Distance limits
- Measure the lens height, angle and field of view, and put them in `configs/device.yaml`. The values there are estimates.
- A motion sensor is needed on the real device. A 2° tilt error at 50 cm height moves a 2 m reading by roughly 30 cm, and a child leans much more than that.
- The maths assumes level ground. Slopes and stairs add error.
- Water held above the ground, such as a filled bath or bucket, is **closer** than the estimate says.

## Connecting the hardware
Call `Zelta.step(time, frame, (pitch, roll))` from `zelta/live.py` for each frame, and use the returned level to drive the buzzer or phone alert. `tilt_from_accelerometer` in `zelta/distance.py` turns a still sensor reading into pitch and roll.

## Tests
```bash
python -m pytest
```
They use computer-drawn scenes, so they check the code, not how well a model finds real water.
