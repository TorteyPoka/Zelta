# Zelta
Protect your unprotected valuables.

Zelta is a camera worn on a toddler's chest. It finds water in ordinary RGB pictures, estimates how far away the water is, and raises a warning or danger alert.

**The model, distance and alerts are in one notebook: [`Zelta.ipynb`](Zelta.ipynb).** [Open it in Google Colab](https://colab.research.google.com/github/TorteyPoka/Zelta/blob/main/Zelta.ipynb), choose a GPU, and run the cells from top to bottom.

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

## Child device and phone app
The Orange Pi on the child (`device/`) sends its camera's video over Wi-Fi. The caregiver's Android phone (`app/`) finds the water, measures the distance and sounds the alarm. The video goes straight from one to the other, encrypted, and never to the internet.

1. **Model.** In the notebook set `SETUP = "fast"`, train, and run "Save a version for the device". Copy `water_fast.onnx` to the phone. The `accurate` model is about six times slower and is likely to be too slow for a phone.
2. **Wi-Fi.** Turn on the phone's hotspot and join it from the Orange Pi: `sudo nmcli device wifi connect "HOTSPOT NAME" password "PASSWORD"`. A home Wi-Fi that both use also works.
3. **Orange Pi.** Copy the `device` folder to it and run `sh install.sh` inside. It starts by itself from then on, and prints the pairing code. Show the code again with `python3 zelta_device.py --show-code`.
4. **Measure** the lens height (`height_m`), downward tilt (`pitch_deg`) and field of view (`hfov_deg`), and write them in `device/config.json`. If the notebook has "Calibrate the camera", it works out all three. Its two pictures must come from this device: run `sudo systemctl stop zelta-device`, then `python3 zelta_device.py --picture level.jpg`. Afterwards run `sudo systemctl restart zelta-device`. Wrong values give wrong distances.
5. **Phone.** Install the app, open Settings, enter the pairing code and choose the model file, then press Start. In Android's settings for the app, set battery use to *Unrestricted* so Android does not stop it.

| On the phone | Sound |
|---|---|
| `DANGER` water at or inside the danger distance | Siren until it passes |
| `Warning` water farther away | Two beeps |
| `Not protecting` connection lost, lens covered, or phone too slow | Double beep every 3 seconds |

If the connection drops during `DANGER`, the siren goes on: the child may be in the water. The distance assumes the tilt in `config.json`, because the device does not read a motion sensor yet. To allow for leaning, `tilt_error_deg` is 5, so with the lens at 0.5 m the siren starts when water is about 3.7 m away by the best estimate, not at exactly 2 m.

Build the app with `cd app && ./gradlew assembleDebug` (needs the Android SDK).

## Tests
`tests/` runs the notebook's own code on computer-drawn scenes, so it checks the code, not how well a model finds real water.

```bash
pip install -r requirements.txt
python -m pytest
```

The phone app repeats the notebook's picture preparation, detection, distance and alert rules in Kotlin. After changing those, run `PYTHONPATH=tests python tests/make_app_fixtures.py` and then the app's tests, which fail if the two disagree. `zelta.python` also runs the real device service against the app:

```bash
cd app && ./gradlew test -Dzelta.python=$(which python3)
```
