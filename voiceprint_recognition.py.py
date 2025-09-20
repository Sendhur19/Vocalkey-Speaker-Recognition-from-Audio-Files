import os
import numpy as np
import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import warnings
warnings.filterwarnings("ignore")

DATASET_PATH = r"E:\Data science Intern\Data set\AUDIO FILES"
TEST_AUDIO_FOLDER = r"E:\Data science Intern\Data set\test_audio"

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

def load_dataset(audio_dir):
    features = []
    labels = []
    for speaker in os.listdir(audio_dir):
        speaker_path = os.path.join(audio_dir, speaker)
        if os.path.isdir(speaker_path):
            for file_name in os.listdir(speaker_path):
                if file_name.lower().endswith(".wav"):
                    file_path = os.path.join(speaker_path, file_name)
                    try:
                        mfcc_features = extract_features(file_path)
                        features.append(mfcc_features)
                        labels.append(speaker)
                    except Exception as e:
                        print(f"Error processing {file_path}: {e}")
    return np.array(features), np.array(labels)

def train_model(X, y):
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    return clf

def predict_speaker(model, file_path):
    feature = extract_features(file_path).reshape(1, -1)
    prediction = model.predict(feature)
    return prediction[0]

if __name__ == "__main__":
    print("Loading dataset...")
    X, y = load_dataset(DATASET_PATH)
    print(f"Loaded {len(X)} samples from {len(set(y))} speakers.")

    print("Training model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "voiceprint_model.pkl")
    print("Model saved to voiceprint_model.pkl")

    print("\n Running batch predictions on test_audio folder...\n")

    for true_speaker in os.listdir(TEST_AUDIO_FOLDER):
        speaker_folder = os.path.join(TEST_AUDIO_FOLDER, true_speaker)
        if os.path.isdir(speaker_folder):
            for test_file in os.listdir(speaker_folder):
                if test_file.lower().endswith(".wav"):
                    test_path = os.path.join(speaker_folder, test_file)
                    try:
                        predicted = predict_speaker(model, test_path)
                        print(f"File: {test_file:<20} | Actual: {true_speaker:<12} | Predicted: {predicted}")
                    except Exception as e:
                        print(f" Error processing {test_file}: {e}")
                        