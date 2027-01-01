# Cats and dogs

[Open project1.ipynb in Colab](https://colab.research.google.com/github/Sandeshkumar0/classification_dog_cat/blob/main/project1.ipynb) or open it in Jupyter. This CNN classifies one pet photo at a time.

## Run locally

In a fresh Python 3.13 environment run

```sh
python -m pip install tensorflow==2.20.0 tensorflow-datasets numpy matplotlib scikit-learn pillow jupyterlab
python -m jupyter lab
```

1. Leave ROOT unset to download Cats vs Dogs through TensorFlow Datasets. For offline use set BACKBONES = [] and set ROOT to a directory with cat/ and dog/ subfolders containing at least ten distinct JPG, PNG or BMP images each. TensorFlow Datasets is optional in local folder mode.
2. Run in order. Images are resized to 96 × 96 RGB in memory. Allow several GB of free RAM for the full dataset and training copies. Identical resized images are deduplicated. Conflicting labels stop the run.
3. Review the approximate 70/15/15 stratified training, validation and test counts. Only training uses random transformations and class weights. Validation loss controls early stopping and learning rate. Keep the test set for final reporting.
4. Inspect class precision, recall, F1, ROC AUC, confusion matrix and sample mistakes. Photos of the same pet or near duplicates can still cross splits. For deployment evaluate on independent pets and camera conditions.
5. Set PHOTO to a local image path and rerun the final cell. In Colab upload a photo through the Files panel first. The output is the dog score and its complement. A top score below 0.70 gives “Not sure”. This provisional threshold needs validation. Scores are uncalibrated and unrelated images can still receive high scores.

## Phase 1 experiments

Run all cells to compare the CNN with frozen ImageNet MobileNetV2, EfficientNetB0, ResNet50 and DenseNet121. The first run downloads weights. A GPU is recommended. For a quicker comparison set BACKBONES = ["MobileNetV2"]. The highest validation macro F1 wins, with ties going to the first model. Only the winner gets a test report and export.

Compare validation accuracy, macro F1, fit seconds, median latency over ten warmed single-image calls, parameter count and weight memory in MiB. Weight memory excludes activations and optimizer state. Timing depends on hardware. The CNN uses augmentation while the frozen models train a new classification head.

The demo also returns “Not sure” when the cosine distance to the closest training class center exceeds the 95th percentile on validation photos. Set UNKNOWN_DIR to a separate folder of unrelated JPG or PNG photos to count false accepts. This heuristic can reject valid pets and accept unfamiliar objects. Check coverage alongside accuracy on accepted test photos.

Errors are ranked by confidence. Grad-CAM overlays the strongest mistake by default, or PHOTO when supplied. It illustrates regions influencing the top binary score even when the demo abstains. It cannot establish why a decision was correct.

## Export

Each run creates a separate pets-* folder with my_model.keras, the my_model SavedModel directory and metadata.json containing label order, preprocessing settings, validation comparison, selected model, metrics, centers and distance_limit. Input batches have shape (N, 96, 96, 3) with RGB values from 0 to 255. Scaling is built in. Both model formats return the raw dog score. To reproduce abstention use the notebook extractor and acceptance functions with the saved centers, distance_limit and threshold. The notebook checks Keras reload parity before writing metadata. Download the folder before closing a hosted runtime.

## Verification scope

A one-epoch synthetic run checks the local pipeline and export mechanics. Real dataset accuracy and the online download need separate verification. Clear private image outputs before sharing the notebook.
