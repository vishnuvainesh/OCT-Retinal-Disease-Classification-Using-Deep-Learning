# OCT Retinal Disease Classification Using Deep Learning

## Project Overview

This project focuses on classifying retinal Optical Coherence Tomography (OCT) images into four categories using deep learning techniques.

Five deep learning architectures are implemented and evaluated to compare their classification performance. A Streamlit dashboard is developed to provide an interactive interface for dataset analysis, model comparison, Grad-CAM explainability, and image-based prediction.

## Disease Categories

The system classifies OCT images into four categories:

- **CNV** – Choroidal Neovascularization
- **DME** – Diabetic Macular Edema
- **DRUSEN** – Drusen
- **NORMAL** – Normal retinal OCT images

## Dataset

**Dataset:** [Kermany2017 OCT Dataset](https://huggingface.co/datasets/zacharielegault/Kermany2017-OCT)

- Training images: 108,309
- Testing images: 1,000
- Number of classes: 4
- Image format: Grayscale
- Input image size: 224 × 224

The dataset is obtained from Hugging Face and loaded using the `datasets` library.

## Deep Learning Models

The following architectures are implemented:

1. Custom CNN
2. ResNet18
3. VGG16
4. MobileNetV2
5. DenseNet121

## Model Performance

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 37.2% |
| ResNet18 | 77.1% |
| VGG16 | **92.6%** |
| MobileNetV2 | 85.3% |
| DenseNet121 | 86.0% |

VGG16 achieved the highest test accuracy among the evaluated models.

## Project Features

- Exploratory Data Analysis (EDA)
- Image preprocessing and visualization
- Training and evaluation of five deep learning models
- Model accuracy and loss comparison
- Confusion matrix analysis
- Grad-CAM-based model explainability
- Interactive Streamlit dashboard
- OCT image upload and prediction
- Class probability visualization

## Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize image regions that influence model predictions.

This helps provide visual insight into the model's decision-making process.

## Project Structure

```text
Project4_GUVI/
│
├── dashboard/
│   └── app.py
│
├── data/
│
├── models/
│
├── notebook/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Custom_CNN.ipynb
│   ├── 04_ResNet18.ipynb
│   ├── 05_VGG16.ipynb
│   ├── 06_MobileNetV2.ipynb
│   ├── 07_DenseNet121.ipynb
│   └── 08_Model_Comparison.ipynb
│
├── outputs/
│   └── 09_GradCAM_Explainability.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Hugging Face Datasets
- Grad-CAM
- OpenCV

## Future Improvements

- Improve model generalization on external OCT images.
- Explore additional deep learning architectures.
- Optimize inference speed.
- Expand explainability analysis.
- Improve deployment and accessibility.


## Author

**Vishnupriyan**

GitHub: [@vishnuvainesh](https://github.com/vishnuvainesh)