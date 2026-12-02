# SwarmConv (Submit to XXX)

## 1. Dataset

The adopted public datasets include 4-th Anti-UAV, DMIST-60, BU-TIV, and BAMBI.

### 1. 4-th Anti-UAV

- **Official Dataset:** The original 4-th Anti-UAV dataset (Track 3: Multi-UAV) can be downloaded from the [official release](https://drive.google.com/drive/folders/1JvGdAJjGzjOIGMG82Qiz5YJKzjy8VOd-).

- **Our Detection Version:** We use the UAV bounding-box annotations provided by the original tracking dataset and reorganize the corresponding video sequences into training and test sets. The detection annotations and dataset splits are available [here](YOUR_ANNOTATION_LINK).

### 2. DMIST-60

- **Official Dataset:** The DMIST-60 dataset can be downloaded from the [official release](https://drive.google.com/drive/folders/13CvH9muxs-9fcgeSZJWraw1StWxE3zek). We use the officially provided dataset and annotations for both training and testing.

### 3. BU-TIV

- **Official Dataset:** The original BU-TIV dataset can be downloaded from the [official release](https://csr.bu.edu/BU-TIV/BUTIV.html).

- **Our Detection Version:** We use Davis08-sparse and Davis08-sparse-dense as the training set, manually supplementing their original center-point annotations with bounding-box annotations. The Frio11 sequence is used as the test set with its officially provided bounding-box annotations. The corresponding annotations and dataset splits are available [here](YOUR_ANNOTATION_LINK).

### 4. BAMBI

- **Official Dataset:** The original BAMBI dataset can be downloaded from the [official release](https://zenodo.org/records/15773102).

- **Our Detection Version:** We select sequences 17, 138, 142, and 252, and derive the detection annotations from the original tracking annotations. The selected video segments are organized into training and test sets containing 1,301 and 978 frames, respectively. The detection annotations and dataset splits are available [here](YOUR_ANNOTATION_LINK).

## 2. Weight
