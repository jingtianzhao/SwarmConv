# SwarmCZS (Submit to TPAMI)

## 1. Datasets

The adopted public datasets include 4-th Anti-UAV, DMIST-60, BU-TIV, and BAMBI.

### 1. 4-th Anti-UAV

- **Official Dataset:** The original 4-th Anti-UAV dataset (Track 3: Multi-UAV) can be downloaded from the [official release](https://drive.google.com/drive/folders/1JvGdAJjGzjOIGMG82Qiz5YJKzjy8VOd-).

- **Our Detection Version:** We use the UAV bounding-box annotations provided by the original tracking dataset and reorganize the corresponding video sequences into training and test sets. The detection annotations and dataset splits are available on [google drive](https://drive.google.com/file/d/1IM492f13PzhXqCaLzlWjSk81uEI9Noqd/view?usp=drive_link).

### 2. DMIST-60

- **Official Dataset:** The DMIST-60 dataset can be downloaded from the [official release](https://drive.google.com/drive/folders/13CvH9muxs-9fcgeSZJWraw1StWxE3zek). We use the officially provided dataset and annotations for both training and testing.

### 3. BU-TIV

- **Official Dataset:** The original BU-TIV dataset can be downloaded from the [official release](https://csr.bu.edu/BU-TIV/BUTIV.html).

- **Our Detection Version:** We use Davis08-sparse and Davis08-dense for training and Frio11 for testing. For both the training and test sets, we employ point-guided temporal foreground extraction to generate bounding boxes from the official center-point annotations. Subsequently, we perform manual refinement to correct inaccurate bounding boxes. The corresponding annotations and dataset splits are available on [Google Drive](https://drive.google.com/file/d/1vDa8Rk0hsTcFGCPQd76T0AbBVt1y0TT6/view?usp=drive_link).

### 4. BAMBI

- **Official Dataset:** The original BAMBI dataset can be downloaded from the [official release](https://zenodo.org/records/15773102).

- **Our Detection Version:** We select sequences 17, 138, 142, and 252, and derive the detection annotations from the original tracking annotations. The selected video segments are organized into training and test sets containing 1301 and 978 frames, respectively. The detection annotations and dataset splits are available on [google drive](https://drive.google.com/file/d/1rWcf1K9lsHcw-4GUHECwhc1epbx0pi42/view?usp=drive_link).

## 2. Optimal Weight

| Dataset |  Weight |
|:---|:---|
| USD | [Download](https://drive.google.com/file/d/1UaG4fV_w0n1iF6EwuicUOoch79wsJ2Gf/view?usp=drive_link) |
| 4-th Anti-UAV | [Download](https://drive.google.com/file/d/1cpuk7oxoIiJtMGNczFVU_I1SRNlJwhX4/view?usp=drive_link)|
| DMIST-60 | [Download](https://drive.google.com/file/d/1hUZHgDED5tnWaiBlwzGm-xAsqf6KIoyn/view?usp=drive_link)|
| BU-TIV | [Single Head](https://drive.google.com/file/d/1xvzunVMzwbIn0ear1jWZsumZcuO8hfQ7/view?usp=drive_link)/[Double Head](https://drive.google.com/file/d/1AicRHrK-Lj_R4TFMbAsUyywRtXv4yjuu/view?usp=drive_link) |
| BAMBI | [Single Head](https://drive.google.com/file/d/1rWP2RBt7Gxxnjm-zdHzmrVqXdGo-8XbZ/view?usp=drive_link)/[Double Head](https://drive.google.com/file/d/1ddoXnNkXm_liWDV9lfA40dHzbkbONjFv/view?usp=drive_link) | 
