"""Reconstructed XGBoost experiment (Figures 25–29)."""
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from xgboost import XGBClassifier

unusable_videos = ['6.29.20 Moises Nicolas Terraza Gallego clip 1', '21',
                   '2.19.21 Paula Maroon Norona clip 1', '30', '06.27.19 Mariana Huzdup_lie 1']

def run(dataset_path):
    # Load only the original trusted dataset, never an untrusted pickle.
    with open(dataset_path, 'rb') as file:
        dataset = pickle.load(file)
    X = np.array([x['seq'] for x in dataset if x['video'] not in unusable_videos])
    y = np.array([x['label'] for x in dataset if x['video'] not in unusable_videos])
    print(len(X), np.unique(y, return_counts=True))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    classifier = XGBClassifier(n_estimators=100)
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)
    conf_mat = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(conf_mat, display_labels=['Silence', 'Speaking']).plot()
    print(classification_report(y_test, y_pred, labels=[0, 1], target_names=['Silence', 'Speaking']))
    plt.show()
    return classifier

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, help='Original trusted dataset.pkl')
    args = parser.parse_args()
    run(args.dataset)
