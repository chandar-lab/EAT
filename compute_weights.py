import pandas as pd
import os
import re
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import cross_val_predict
from argparse import ArgumentParser


def to_categorical(y):
    # One-hot encode integer labels (replaces keras.utils.to_categorical).
    y = np.asarray(y, dtype=int)
    return np.eye(y.max() + 1)[y]


def parse_args():
    """Parses the command line arguments."""
    parser = ArgumentParser()

    parser.add_argument(
        "--num_of_seeds",
        type=int,
        default=5,
        help="The number of seeds used. We normally run every experiment for 5 seeds.",
    )

    parser.add_argument(
        "--dataset",
        choices=[
            "Jigsaw",
            "Wiki",
            "Twitter",
            "Bahar",
        ],
        default="Twitter",
        help="Type of dataset used",
    )

    return parser.parse_args()


def remove_urls(text):
    text = re.sub(r'(https|http)?:\/\/(\w|\.|\/|\?|\=|\&|\%)*\b', '', text, flags=re.MULTILINE)
    return (text)

def clean_text(text):
    text = remove_urls(text)
    text = re.sub('[^A-Za-z0-9]', ' ', text.lower())
    text = ' '.join(text.split())
    return text

def compute_weights(
    dataset,
    seed,
):
    """
    Compute the weights for the instance weighting baseline as in https://arxiv.org/pdf/2004.14088.pdf
    args:
        dataset: the dataset used
        seed: the seed used for the random forest classifier that takes the sensitive attributes and predicts the label
    returns:
        the function returns weights and saves them
    """
    data_train = pd.read_csv("./data/" + dataset + "_train_original_gender.csv", engine="python",
        on_bad_lines="skip",)

    with open("data/gender_words_" + dataset + ".txt", "r", encoding="utf-8") as fin:
        gender_words = [line.strip() for line in fin.readlines()]

    cleaned_text = data_train[data_train.columns[0]].apply(clean_text).values
    x_train_text = np.array([" " + i + " " for i in cleaned_text])

    gender_words = [re.compile(" %s " % term) for term in gender_words]
    x_train_features = np.ones([len(x_train_text), len(gender_words)]) * 0.1
    for i in range(len(x_train_text)):
        for j in range(len(gender_words)):
            x_train_features[i, j] = len(gender_words[j].findall(x_train_text[i]))
    
    x_train_features = np.concatenate([x_train_features, np.array([len(i.split()) for i in cleaned_text])[:, np.newaxis]], axis=1)
    y_train = data_train[data_train.columns[1]]

    idxs_sens = [i for i in range(len(x_train_features)) if x_train_features[i, :-1].sum() != 0]

    # obtaining the weights
    clf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=seed, n_jobs=14, criterion='entropy')
    y_pred = cross_val_predict(clf, x_train_features, y_train, cv=25, n_jobs=None, method='predict_proba')

    acc_maj = max(1 - sum(y_train) / len(y_train), sum(y_train) / len(y_train))
    print(roc_auc_score(to_categorical(y_train), y_pred))
    print(accuracy_score(y_train, np.argmax(y_pred, 1)), acc_maj)

    acc_maj = max(1 - sum(y_train[idxs_sens]) / len(y_train[idxs_sens]), sum(y_train[idxs_sens]) / len(y_train[idxs_sens]))
    print(roc_auc_score(to_categorical(y_train[idxs_sens]), y_pred[idxs_sens]))
    print(accuracy_score(y_train[idxs_sens], np.argmax(y_pred[idxs_sens], 1)), acc_maj)

    propensity = np.array([y_pred[i, y_train[i]] for i in range(len(y_train))])
    weights = 1 / propensity
    #a = np.mean(np.array([weights[i] for i in range(len(weights)) if y[i] == 0]))
    #b = np.mean(np.array([weights[i] for i in range(len(weights)) if y[i] == 1]))
    #print((1 / a) / (1 / a + 1 / b), (1 / b) / (1 / a + 1 / b))
    p1 = sum(y_train) / len(y_train)
    weights = np.array([(weights[i] * (1 - p1) if y_train[i] == 0 else weights[i] * p1 ) for i in range(len(weights))])
    weights /= weights.mean()

    np.save("./data/weights_" + dataset + "_seed_" + str(seed) + ".npy", weights)
    return weights


if __name__ == "__main__":
    args = parse_args()
    all_weights = []
    # we repeat the experiment for 5 seeds and take the average
    for seed in range(args.num_of_seeds):
        weights = compute_weights(args.dataset, seed)
        #weights = np.load("./data/weights_" + args.dataset + "_seed_" + str(seed) + ".npy")
        all_weights.append(weights)

    weights_all_seeds = np.ones([weights.shape[0], args.num_of_seeds])

    for seed in range(args.num_of_seeds):
        weights_all_seeds[:,seed] = all_weights[seed]
    weights_all_seeds = np.mean(weights_all_seeds, axis =1)
    np.save("./data/weights_" + args.dataset + "_all_seeds.npy", weights_all_seeds)
    
