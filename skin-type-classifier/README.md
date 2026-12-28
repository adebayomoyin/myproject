# Skin Type Classifier (experiment)

Tries to tell oily, dry and normal skin apart from a close-up photo, using MobileNetV2 transfer learning.

**Result: it does not beat guessing.** It is published as an honest negative result, not as a working tool.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adebayomoyin/myproject/blob/main/skin-type-classifier/skin_type_classifier.ipynb)

## Data

[Oily, Dry and Normal Skin Types](https://www.kaggle.com/datasets/shakyadissanayake/oily-dry-and-normal-skin-types-dataset) on Kaggle: 3,152 image files, but only 1,127 different photos. Most photos are stored about three times as edited copies.

If those copies land in both training and test sets, the score is inflated. This notebook keeps every copy of a photo in the same set.

## Results (170 test images)

| | Test accuracy |
|---|---|
| Baseline, always "normal" | **41.2%** |
| MobileNetV2 | 40.6% |

| Skin tone (estimated from the photo) | Images | Accuracy |
|---|---|---|
| Lighter | 96 | 43.8% |
| Medium | 32 | 28.1% |
| Darker | 42 | 42.9% |

The skin tone groups are small, so the differences may be chance.

## What this shows

- Check for duplicate images before trusting a high score.
- Always compare with a simple baseline.
- The next step is a better dataset, with consent for every photo.

## Limitations

A learning experiment, not a product. It does not detect or diagnose skin conditions. Sample photos are not shown here because they are of real people.

## How it was made

The notebook was written with help from an AI assistant (Claude). I ran it in Google Colab.
