<p align="center"><img src="assets/icon.png" width="112" alt=""></p>
<h1 align="center">ClearCam</h1>
<p align="center">Change your background and look better on any video call, on Windows.</p>

ClearCam runs quietly near the clock and adds a camera called **ClearCam** to Windows. Choose it in Zoom, Google Meet, Teams or any other app that lets you pick a camera. Everything happens on your PC: no account, no cloud, no recording.

![The six built-in backgrounds](docs/backgrounds.jpg)

## What it does

- **Replaces your background** live, with six built-in pictures or your own. You can also blur your real one.
- **Improves the picture**: less grain, better light and colour, and sharper detail. It cannot turn a basic webcam into an expensive one, but dim and noisy pictures gain a lot.
- **Stays out of the way**: your webcam is on only while a call or the preview is using it.

## Install

You need 64-bit Windows 10 or 11.

1. Download and run **[ClearCam-Setup.exe](../../releases/latest/download/ClearCam-Setup.exe)**. It is not code-signed, so Windows may warn you: choose **More info**, then **Run anyway**.
2. Allow the Windows permission prompt. Setup installs the app and adds the camera.
3. Restart Zoom or your browser, then choose **ClearCam** as the camera.
   - **Zoom:** the arrow beside Start Video
   - **Google Meet:** Settings, then Video

Keep ClearCam running during calls. If it is closed, the camera shows a test pattern that mentions Unity.

Prefer not to install? Use `ClearCam-windows.zip` from [Releases](../../releases/latest): unzip it, run `ClearCam.exe`, and say **Yes** when it offers to add the camera.

## Use

Click the tray icon for a preview. Right-click it for everything else:

| Menu | What it does |
| --- | --- |
| Background | Pick a picture, blur your room, or keep it as it is |
| Add your own background | Use any JPEG, PNG, WebP, BMP, GIF or TIFF |
| Improve picture quality | Turn the clean-up on or off |
| Start with Windows | Start ClearCam when you sign in |
| Remove camera from Windows | Undo the camera setup |

Turn off the call app's own background effect, or the two will fight.

## If something is wrong

- **You see a coloured pattern about Unity:** ClearCam is not running. Start it from the Start menu.
- **ClearCam is not in the list:** fully close and reopen the call app. The built-in Windows Camera app does not show this type of camera.
- **"Can't reach your webcam":** another app is using it. Make sure the call app is set to ClearCam, not to your real webcam.
- **The wrong webcam is used:** quit ClearCam, change `camera_index` in `%LOCALAPPDATA%\ClearCam\config.json` to 1 or 2, and start it again.
- **You also use Unity Capture:** ClearCam uses the same driver, so its camera replaces that one.

**To uninstall,** use *Apps* in Windows Settings; this removes the camera too. Your settings and added pictures stay in `%LOCALAPPDATA%\ClearCam` until you delete that folder. For the zip version, first choose *Remove camera from Windows*, turn off *Start with Windows* and quit, then delete the folder.

## Performance

Measured on a Core i3-1215U laptop with integrated graphics, at 1280x720:

| | |
| --- | --- |
| New background and picture clean-up | about 21 ms a frame (30 frames a second allows 33 ms) |
| New background only | about 8 ms a frame |
| Live in Chrome, blur and clean-up on | about 5% of the processor, 127 MB of memory, at 19 frames a second in a dark room |
| Waiting, with no call | 0% of the processor, webcam off, 55 to 120 MB of memory |

Many webcams slow down to about 15 frames a second in a dark room. If video looks choppy, turn on a light first. On a slower PC, turn off *Improve picture quality*.

## How it works

`webcam → noise reduction → light and colour → find the person → sharpen → new background → virtual camera`

| File | Job |
| --- | --- |
| `clearcam/engine.py` | Picture clean-up, person mask and background |
| `clearcam/camera.py` | Turns the webcam on and off as apps need it |
| `clearcam/vcam.py` | Hands frames to the camera driver |
| `clearcam/driver.py` | Adds and removes the camera |
| `clearcam/tray.py` | Tray icon, menu and preview |

To build it, install Python 3.15 and [Inno Setup 6](https://jrsoftware.org/isinfo.php), then run `.\build.cmd`. To run it from source, use `run.pyw` after `pip install -r requirements.txt`.

```
python -m unittest discover -s tests -t .
python tests/bench_engine.py
```

## Credits

The camera driver is [Unity Capture](https://github.com/schellingb/UnityCapture) by Bernhard Schelling (MIT). The person detection is Google's [MediaPipe selfie segmentation](https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape) (Apache 2.0), run by OpenCV. All licences are in [licenses](licenses/README.md).

ClearCam itself is under the [MIT licence](LICENSE).
