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
   git clone https://github.com/BAL-ROCS-BUT-COOL/calib-commons.git
   cd calib-commons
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


## 📖 How to Use: `run_eval_calib.py`

The package provides a command-line tool for evaluating the calibration of a multi-camera system. The evaluated calibration consists of:

1. camera intrinsics,
2. camera extrinsics,
3. an independent evaluation dataset containing synchronized images of a moving calibration board.

The evaluation dataset must be separate from the dataset used to estimate the camera poses. This avoids evaluating the calibration on the same observations used during optimization.

### 📚 Preparation

#### Camera Intrinsics

The intrinsic parameters must be stored as individual JSON files in one directory:

```text
camera_intrinsics/
├── <camera_name_1>_intrinsics.json
├── <camera_name_2>_intrinsics.json
└── ...
```

The camera identifiers must match the names used in the evaluation dataset and camera-pose file.

#### Camera Extrinsics

The extrinsic parameters are provided through a JSON file containing the estimated pose of each camera.

```text
camera_poses.json
```

Compatible camera-pose files can be generated using either `calib-board` or `calib-proj`.

#### Evaluation Dataset

The evaluation dataset consists of synchronized images of a moving chessboard or ChArUco board.

The images must be extracted before running the evaluation and organized as follows:

```text
test_images/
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

Filenames must match across cameras. For example, `1.jpg` must correspond to the same acquisition time in every camera directory.

### Evaluation Procedure

Board features are detected independently in the synchronized images. Observations with the same board-point identity and image filename are used to establish inter-camera correspondences.

The evaluation proceeds as follows:

1. Initial 3D points are obtained through pairwise triangulation.
2. If a point is triangulated from multiple camera pairs, the median of the resulting 3D coordinates is used as its initial estimate.
3. The 3D points are refined by minimizing the total reprojection error.
4. The evaluated camera poses remain fixed during this optimization.
5. Observations with reprojection errors above the configured threshold are iteratively rejected.

The resulting reprojection error measures how consistently the supplied camera calibration explains observations from the independent evaluation dataset.

### ⚡ Running the Evaluation

Display the available command-line arguments with:

```bash
python .\calib_commons\scripts\run_eval_calib.py -h
```

```text
usage: run_eval_calib.py [-h]
                         --test_images_folder TEST_IMAGES_FOLDER
                         --out_path OUT_PATH
                         --intrinsics_path INTRINSICS_PATH
                         --camera_poses_file CAMERA_POSES_FILE
                         [--board_type BOARD_TYPE]
                         [--rows ROWS]
                         [--cols COLS]
                         [--square_size SQUARE_SIZE]
                         [--threshold THRESHOLD]
```

#### Required Arguments

| Argument               | Description                                                           |
| ---------------------- | --------------------------------------------------------------------- |
| `--test_images_folder` | Path to the extracted and synchronized evaluation images              |
| `--out_path`           | Output directory for the reconstructed scene and reprojection metrics |
| `--intrinsics_path`    | Path to the directory containing the camera-intrinsics JSON files     |
| `--camera_poses_file`  | Path to the camera-pose JSON file to evaluate                         |

#### Board Configuration

| Argument        | Description                                                              |
| --------------- | ------------------------------------------------------------------------ |
| `--board_type`  | Calibration-board type: `CHESSBOARD` or `CHARUCO`; default: `CHESSBOARD` |
| `--rows`        | Number of internal board rows; default: `17`                             |
| `--cols`        | Number of internal board columns; default: `24`                          |
| `--square_size` | Physical square size in metres                                           |

#### Evaluation Configuration

| Argument      | Description                                            |
| ------------- | ------------------------------------------------------ |
| `--threshold` | Reprojection-error threshold in pixels; default: `1.0` |

The threshold is used during iterative filtering. Observations with a reprojection error above this value are rejected.

### Example

```bash
python .\calib_commons\scripts\run_eval_calib.py \
    --test_images_folder <path-to-test-images> \
    --out_path <path-to-output-directory> \
    --intrinsics_path <path-to-camera-intrinsics> \
    --camera_poses_file <path-to-camera-poses.json> \
    --board_type CHESSBOARD \
    --rows 17 \
    --cols 24 \
    --square_size <square-size-in-metres> \
    --threshold 1.0
```

The output directory contains the reconstructed evaluation scene and the resulting reprojection-error metrics.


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