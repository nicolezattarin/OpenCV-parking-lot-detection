<p align="center">
  <img src="assets/cover.png" alt="Cover: a miniature parking lot with free and busy bays outlined in different colours" width="100%" />
</p>

# Parking Lot Detection

This project finds the free spots in a parking lot from the images of a fixed camera. OpenCV prepares the images in C++, and a convolutional network written in TensorFlow decides whether each spot is free or busy.

<p align="center">
  <img src="figs/2015-11-12_1239.jpg" alt="Parking lot with free and busy spots marked" width="500" />
</p>

It supports two public datasets: [CNRPark+EXT](http://cnrpark.it) and [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/). The full method is described in the [detailed report](detailed_description.pdf).

## How it works

1. **Preprocessing** (C++) cuts each image into parking spots, and can rotate, equalize and blur them.
2. **Classification** (Python) labels each spot as free or busy.
3. **Postprocessing** (C++) draws the result on the original image.

## Requirements

- A C++17 compiler, such as g++
- OpenCV 4.5
- Python 3 with TensorFlow 2.5 or later, plus `opencv-python`, `numpy`, `pandas`, `matplotlib` and `seaborn`

## Usage with CNRPark+EXT

### 1. Download the code and the data

```bash
git clone https://github.com/nicolezattarin/OpenCV-parking-lot-detection.git
cd OpenCV-parking-lot-detection

wget http://cnrpark.it/dataset/CNR-EXT_FULL_IMAGE_1000x750.tar
tar -xvf CNR-EXT_FULL_IMAGE_1000x750.tar
wget http://cnrpark.it/dataset/CNR-EXT-Patches-150x150.zip
unzip CNR-EXT-Patches-150x150.zip
wget http://cnrpark.it/dataset/CNRPark-Patches-150x150.zip
unzip CNRPark-Patches-150x150.zip
```

### 2. Set the image folder

`src/utils.cpp` contains absolute paths to the images. Replace them with your own (lines 279 and 300).

### 3. Prepare the images

```bash
cd src/preprocessing
make
./main 1 sunny 0 1 0 cnr 10
```

The seven arguments are, in this order:

| Argument | Example |
| --- | --- |
| Camera number, from 1 to 9 | `1` |
| Weather | `sunny` |
| Rotation, 0 or 1 | `0` |
| Equalization, 0 or 1 | `1` |
| Blur, 0 or 1 | `0` |
| Dataset | `cnr` |
| Number of images | `10` |

### 4. Train the classifier (optional)

```bash
cd ../CNNClassifier
python trainingCNR.py --epochs 10 --batch_size 32 --load "" --save True
```

- `--load ""` trains a new model. Any other value, including `False`, loads an existing one.
- `--save True` prepares the images for the training. You only need it the first time, so leave it out afterwards.

### 5. Classify the spots

From `src/CNNClassifier`:

```bash
python classificationCNR.py --camera_number 1 --weather sunny --rot 0 --eq 1 --blur 0
```

Use the same options as in step 3. Run `python classificationCNR.py -h` to see all of them.

### 6. Draw the result

```bash
cd ../postprocessing
make
./main 1 sunny 0 1 0 cnr 10
```

The arguments are the same as in step 3.

## Usage with PKLot

Download the dataset from the main folder of the repository:

```bash
wget http://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
tar -xzf PKLot.tar.gz
```

The archive is 4.6 GB, so it is better to work on a part of it. Run this once for each camera and weather condition:

```bash
python src/reduce_xml_parser.py --ndata <ndata> --camera_number <camera_number> --weather <weather>
```

Then follow the same steps as above, with `trainingPklot.py` and `classificationPklot.py` in place of the CNR scripts.

## Results

Accuracy and loss of a model trained for 10 epochs with a batch size of 32:

<p align="center">
  <img src="figs/10_epochs_32_batch_history.png" alt="Accuracy and loss during training" width="500" />
</p>

Without any preprocessing the accuracy is **0.85**. The figure shows how confident the model is in its answers, and how many spots it finds busy or free:

<p align="center">
  <img src="figs/confidence_none.png" alt="Confidence scores and number of busy and free spots" width="750" />
</p>

## License

Released under the [MIT License](LICENSE).
