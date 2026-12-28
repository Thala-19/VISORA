# VISORA — Real-Time Object Detection with OpenCV and SSD MobileNet

## Description

An AI Speech-to-Speech model for assisting visually impaired people. This repository contains Python scripts for real-time object detection using the webcam feed as input, built with the OpenCV (Open Source Computer Vision) library and a pre-trained model (SSD MobileNet) to recognize and label objects in real time, combined with Gemini and text-to-speech modules.

### Repository Files

- `whole.py` : Main Streamlit application script
- `opencv_camera.py` : OpenCV camera handling module
- `gemini_module.py` : Gemini API integration module
- `tts_model.py` : Text-to-speech model module
- `frozen_inference_graph.pb` : Pre-trained SSD MobileNet frozen inference graph
- `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt` : Model configuration file
- `requirement.txt` : Python dependencies list
- `objects.txt`, `output.txt`, `transcript.txt` : Data and runtime text files

### Script Overview

The script operates as follows:

1. **Initialization**: Sets a threshold for object detection and another threshold for non-maximum suppression, then initializes the webcam input using `cv2.VideoCapture(0)`.
2. **Class Names Loading**: Reads the `coco.names` file, which includes the names of object classes that the pre-trained model can recognize. This list of names is used to label detected objects in the output.
3. **Model Configuration**: Configures the SSD MobileNet model by setting the input size, scale, mean, and swapping RB.
4. **Real-Time Detection**: Enters a loop that continually reads frames from the webcam, uses the model to detect objects in each frame, and draws bounding boxes and labels around detected objects.
5. **Display**: Displays the detected objects, along with their labels, in real time using `cv2.imshow()`.
6. **Exit**: Pressing the `q` key exits the loop, causing the script to clean up and close.

## Visuals

Watch the YouTube demo here: [https://www.youtube.com/watch?v=-JMkqB1g5xo](https://www.youtube.com/watch?v=-JMkqB1g5xo)

## Requirements

- Python 3.7 or later
- OpenCV 4.0 or later
- NumPy
- Streamlit (for running `whole.py`)
- A pretrained model and the corresponding class names file (in this case, the SSD MobileNet model is used with the COCO dataset class names; `frozen_inference_graph.pb` and `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt` are included in this repository)
- Additional dependencies listed in `requirement.txt`
- A working webcam connected to your machine

## Installation

1. Clone this repository (`https://github.com/Thala-19/VISORA`):

   ```bash
   git clone https://github.com/Thala-19/VISORA
   cd VISORA
   ```

2. Install the required packages:

   ```bash
   pip install -r requirement.txt
   ```

3. Ensure your pretrained model files and class names file are in the same directory as the script.

## Usage

Run the Streamlit app from your terminal:

```bash
streamlit run whole.py
```

> **Note:** Make sure your webcam is properly connected and working. If you want to use an external webcam, you may need to change the argument in `cv2.VideoCapture()`. Generally, `0` is for the built-in webcam, and `1` or higher is for external webcams.

## Support

If you encounter an issue or have a question about this repository, please open an issue in this GitHub repository.

## Contributing

Contributions are welcome! Feel free to open an issue to discuss changes or submit a pull request against the `main` branch.

## Authors and acknowledgment

- **Thala-19 (Meyathala Razditya)** — Repository creator and maintainer
- **owenputra6 (Owen Putra)** — Program Co-Creator

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Project status

Public prototype repository (active codebase as committed).
