# calib-commons

A module providing utilities for the Python packages 👉`calib-board` and 👉`calib-proj` which perform **external calibration** 📐 of multi-camera systems. In Addition, this package also contains some CLI tools:

- Internal Calibration: find the intrinsics parameters of a camera (via command `calibrate-intrinsics`).

- Evaluate Calibration (intrinsics + extrinsics of a camera system) given some evaluation dataset (via command `calib-eval`).

## 📦 Contents

- 🏗️ [Installation](#%EF%B8%8F-installation)
- 📖 [How to Use: `calibrate-intrinsics`](#-how-to-use-calibrate-intrinsics)
   - 📚 [Preparation](#-preparation)
   - ⚡ [Running Internal Calibration](#-running-internal-calibration)
   - 📊 [Output](#-output)
- 📖 [How to Use: `eval-calib`](#-how-to-use-eval-calib)
   - 📚 [Preparation](#-preparation-1)
   - ⚡ [Running Calibration Evaluation](#-running-calibration-evaluation)
   - 📊 [Output](#-output-1)
- 🎫 [License](#-license)
- 🤝 [Acknowledgments](#-acknowledgments)

## 🏗️ Installation

Note: it is recommended to install this package through the external calibration meta-repository 👉`calibrate` to automatically get all the necessary dependencies! However, if this repository is installed standalone, the following steps are necessary:

1. Clone the repository:

   ```bash
   git clone https://github.com/BAL-ORX/camera_calib_common.git
   cd camera_calib_common
   ```

2. Install the package and its requirements using `pip`:

   ```bash
   pip install -e . 
   ```
    > Note: using the `-e` flag installs this package in editable mode (recommended). This means that changes made locally to the files are immediately reflected when importing the modules in other scripts.


## 📖 How to Use: `calibrate-intrinsics`

The package provide the command-line tool `calibrate-intrinsics` for automatic internal calibration of multiple cameras using either videos recordings or images of a moving chessboard with a known pattern.


### 📚 Preparation

To run the internal calibration, footage of a calibration checkerboard is needed - either in the form of a short video or a series of images. The board should be positioned at different distances to the camera and at varying angles, all while being moved around the camera's field of view. However, the board must be entirely visible for detections to be possible. Such images or videos from multiple cameras are expected in the following format: 

when using videos:

```plaintext
input_folder/
├── <camera_name_1>.mp4
├── <camera_name_2>.mp4
└── ...
```

when using images:

```plaintext
data_directory/
├── <camera_name_1>/
│   ├── 1.jpg
│   ├── 2.jpg
│   └── ...
├── <camera_name_2>/
│   ├── 1.jpg
│   ├── 2.jpg
│   └── ...
└── ...
```

> Note: when suppyling videos, still frames are extracted from them according to a sampling step size.

> Note: aim for around 100-500 images, as they are internally sorted by blurriness and only the best ones are kept anyways. Additionally, the images with a calibration reprojection error above a certain threshold are discarded, therefore it is beneficial to have a large amount of images to start with. 

> Note: in this case temporal synchronization does not matter, as the calibrations are independent from each other. The naming of the frames can also be chosen arbitrarily.

### ⚡ Running Internal Calibration

Once the input images / videos have been prepared accordingly, the internal calibration is performed by running the `calibrate-intrinsics` command from the command line. An example of the command might look like: 

```bash
calibrate-intrinsics --data_directory <path_to_data_directory> --chessboard_width 11 --chessboard_height 8 --use_videos --sampling_step 30
```

For more fine-grained control over the process, the follwing parameters are available, with a short explanation of what the purpose of each is:

**Help**

- `-h`: Show a help message listing all the parameters and a hint.

**Required**

- `--chessboard_width`: Number of **internal corners** (not number of squares) in chessboard width.
- `--chessboard_height`: Number of **internal corners** (not number of squares) in chessboard height.

**Optional**

- `--error_threshold`: If the individual reprojection error for one frame is larger than this value, the frame is discarded. This can help remove really poor detections that can sometimes occur with cv2. However, do not set too aggressively, as this should only remove outliers and not "harder" calibration views.
- `--keepfrac_blurriness`: only keep this percentage of the least blurry images. Mainly serves to remove images with motion blur when using frames that are extracted from videos.
- `--data_directory`: Path to the data directory containing videos or image folders.
- `--output_parent_directory`: Path to the directory where the output folder will be created.
- `--use_videos`: Set this flag to use videos instead of images.
- `--sampling_step`: Frame sampling rate (e.g., every 45th frame). Used only with `--use_videos`.
- `--debug`: Show detected corners on the images during calibration.

> Note: the actual size of the individual squares is irrelevant for **internal** calibration (not for **external** calibration though!) as the intrinsic parameters are unitless. For each calibration image, the individual extrinsics (transformation from checkerboard to camera frame) are estimated alongside the global intrinsics. Setting a square size will indeed change the extrinsics; but they are ultimately only needed as an intermediate step and "eat up" any change in the square size. What we are actually interested in - the intrinsics - are thus not affected by any change in square size.

### 📊 Output

The tool will create a result directory at the specified location (see `--output_parent_directory`), with a folder containing camera intrinsics in .json files, each containing a camera intrinsics matrix and distorsion coefficients in the [OpenCV convention](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html).

```plaintext
output_parent_directory/
└── camera_intrinsics/
    ├── <camera_name_1>_intrinsics.json
    ├── <camera_name_2>_intrinsics.json
    └── ...
```
Additionally, the reprojection error for each camera calibration is printed to the command line. This can be useful for gauging the quality of the calibration. 

> Note: the achievable reprojection error depends on a lot of factors like the image resolution, precision of the setup, image quality, etc. As an example, for a 4k GoPro Camera that is calibrated from video footage of a checkerboard, reprojection errors of around 0.4-0.8 pixels are expected.


## 📖 How to Use: `eval-calib`

The package provide a script tool to evaluate a given calibration (= intrinsics + extrinsics) of a multi-camera systems obtained via any calibration method. The inputs of the tool are: 

- **1. Calibration parameters**: intrinsics + extrinsics
- **2. Evaluation dataset**: synchronized images of a moving calibration pattern (chessboard or ChArUco board)


### 📚 Preparation

**Intrinsics**

The intrinsics are specified via the path to a folder containing intriniscs in .json files:

```plaintext
camera_intrinsics/
├── <camera_name_1>_intrinsics.json
├── <camera_name_2>_intrinsics.json
└── ...
```


**Extrinsics**

The extrinsics are specified via a .json file containing the pose (translation and ZYX euler angles) of each camera.

> Note: Extrinsics can be obtained using either 👉`calib-board` or 👉`calib-proj`. In both cases, they output a camera_poses.json file matching the required format.


**Evaluation dataset**

The evaluation dataset consist of synchronized images of a moving calibration pattern (chessboard or ChArUco board); analogous to the data tha is used to find the external calibration. However, it is essential that the dataset used for evaluation is separate and independent from the calibration dataset to ensure an accurate and unbiased evaluation of the calibration method. The dataset images must fit the following structure: 

```plaintext
images_directory/
├── <camera_name_1>/
│   ├── 1.jpg
│   ├── 2.jpg
│   └── ...
├── <camera_name_2>/
│   ├── 1.jpg
│   ├── 2.jpg
│   └── ...
└── ...
```
> Note: Here, filenames must match across cameras to ensure synchronization (e.g., `1.jpg` in `<camera_name_1>` temporally corresponds exactly to `1.jpg` in `<camera_name_2>`).


### ⚡ Running Calibration Evaluation

Individual correspondences between cameras are obtained using the synchronized images of the calibration board. *Individual* correspondences means that membership to boards are not considered. The calibration board is only used to obtain accurate inter-camera correspondences. The evaluation consist of minimizing the total reprojection error:

First, initial estimates of 3D points are obtained by performing pairwise triangulation between cameras. If a 3D point is calculated multiple times from different camera pairs, the median of these computed coordinates is taken as the initial estimate for that 3D point. Subsequently, the 3D points are refined by minimizing the total reprojection error, keeping the camera poses fixed during this optimization process.

Once the inputs have been prepared, the evaluation can be run with the following steps:

1. Edit the user interface parameters in `scripts/run_calib_eval.py`:
   - Board Detection Parameters: Configure settings for detecting the calibration pattern.
   - Evaluation Parameters: reprojection error threshold

   > Note: The reprojection error threshold is used in the iterative filtering of the evaluation algorithm to discard observations that have a corresponding reprojection error higher than the specified threshold. 

2. Run the script:

   ```bash
   python calib_commons/scripts/run_calib_eval.py
   ```

### 📊 Output

The following evaluation metrics, per camera and overall, are saved in results/metrics.json: 

- mean reprojection error
- standard deviation of the reprojection error
- view score of the cameras for the evaluation dataset (score introduced and used by [COLMAP](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf))
- number of correspondences for each cameras 

> The *number of correspondences* of a camera corresponds to the number of conform observations a camera has of object (=3D) points with a track length higher or equal to 2. 

> The *track* of an object (=3D) point is the set of cameras in which the point is observed, and for which the observation is conform. 


## 🎫 License

This project is licensed under the **MIT License**. See the [LICENSE](./LICENSE) file for details.


## 🤝 Acknowledgments

TODO