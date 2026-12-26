<div align="center">

# Language-Conditioned Affordance-Pose Detection in 3D Point Clouds

[![Conference](https://img.shields.io/badge/ICRA-2024-FF0B0B.svg)](https://2024.ieee-icra.org/)
[![Paper](https://img.shields.io/badge/Paper-arxiv.2309.10911-0009F6.svg)](https://arxiv.org/abs/2309.10911)

Official code for the ICRA 2024 paper "Language-Conditioned Affordance-Pose Detection in 3D Point Clouds".

We address the task of language-driven affordance-pose detection in 3D point clouds. Our method simultaneously detects open-vocabulary affordances and generate affordance-specific 6-DoF poses.

![image](./assets/method.png)

We present 3DAPNet, a new method for affordance-pose joint learning. Given the captured 3D point cloud of an object and a set of affordance labels conveyed through natural language texts, our objective is to jointly produce both the relevant affordance regions and the appropriate pose configurations that facilitate the affordances.

</div>

## News
* **December 2026**: we release a version with the MPNet text encoder, which works better for affordance texts that are not seen in training.

## 1. Getting Started
We strongly encourage you to create a separate conda environment.

    conda create -n affpose python=3.12
    conda activate affpose
    conda install pip
    pip install -r requirements.txt

The pinned PyTorch build targets CUDA 12.8; see the comment in ```requirements.txt``` to use another version.

## 2. Dataset
Our 3DAP dataset is available at [this drive folder](https://drive.google.com/drive/folders/1vDGHs3QZmmF2rGluGlqBIyCp8sPR4Yws?usp=sharing). Place ```full_shape_release.pkl``` in a ```data/``` folder at the root of this repository.

## 3. Training
There is one configuration file for each text encoder:

| Text encoder | Configuration file |
|---|---|
| CLIP, as in the paper | ```config/detectiondiffusion.py``` |
| MPNet, better for unseen affordance texts | ```config/detectiondiffusion_mpnet.py``` |

The text encoder is frozen, and it is downloaded automatically at the first use. The following are the steps for training. The MPNet configuration takes all the other settings from ```config/detectiondiffusion.py```.

* In the configuration, change the value of ```data_path``` if your pickle file is not at ```./data/full_shape_release.pkl```.
* Set the GPUs with ```gpu```, e.g. ```'0'``` or ```'0,1'```. ```batch_size``` is the number of objects in total over all GPUs. The environment variable ```CUDA_VISIBLE_DEVICES``` has priority over ```gpu``` if it is set.
* Change other hyperparameters if needed.
* Run the following command to start training, for any number of GPUs:

		python3 train.py --config ./config/detectiondiffusion.py

These files are saved to ```log_dir```:

* ```run.log```: the training log.
* ```current_model.t7```: the model after the latest epoch, with an exponential moving average of the weights (```ema_decay```).
* ```epoch_XXX.t7```: a checkpoint every ```save_interval``` epochs.

## 4. Testing
Our trained models ```3dapnet_clip.t7``` and ```3dapnet_mpnet.t7``` are available at [the same drive folder](https://drive.google.com/drive/folders/1vDGHs3QZmmF2rGluGlqBIyCp8sPR4Yws?usp=sharing) as the dataset. Use each of them with the configuration file of its text encoder.

Execute the following command to test your trained model:

    python3 detect.py --config <your configuration file> --checkpoint <your trained model checkpoint> --test_data <test data in the 3DAP dataset>

Note that we currently generate 2000 poses for each affordance-object pair.
The guidance scale is currently set to 0.2. Feel free to change these hyperparameters according to your preference.

The result will be saved to a ```result.pkl``` file in the ```log_dir``` of the configuration. To compute the evaluation metrics from it:

    python3 test.py --result <your result pickle file>

By default, the first 200 poses of each pair are evaluated. Use ```--num_poses``` to change this.

## 5. Visualization
To visualize the result of affordance detection and pose estimation, execute the following script:

    python3 visualize.py --result_file <your result pickle file>

Example results of the MPNet version on objects not seen in training:

<img src="./assets/visualization.png" width="700">

## 6. Interactive 3D Viewer
<div align="center">
<img src="./assets/visualization_3d.gif" width="800">

Example results of the MPNet version for new affordance texts, on objects not seen in training.
</div>

We provide interactive 3D visualizations of example results of the MPNet version, on objects seen and not seen in training. Download the files and open them in a browser:

* [```docs/viewer.html```](./docs/viewer.html): detected affordance regions and poses next to the ground truth.
* [```docs/open_vocab.html```](./docs/open_vocab.html): results for new texts that are not in the training data, e.g. "carry" instead of "contain".

Results vary across objects and texts.

## 7. Citation

If you find our work useful for your research, please cite:
```
@inproceedings{Nguyen2024language,
      title={Language-Conditioned Affordance-Pose Detection in 3D Point Clouds},
      author={Nguyen, Toan and Vu, Minh Nhat and Huang, Baoru and Van Vo, Tuan and Truong, Vy and Le, Ngan and Vo, Thieu and Le, Bac and Nguyen, Anh},
      booktitle = ICRA,
      year      = {2024}
}
```
Thank you very much.

## 8. Acknowledgement

Our source code is built based on [3D AffordanceNet](https://github.com/Gorilla-Lab-SCUT/AffordanceNet). We express a huge thank to them.
