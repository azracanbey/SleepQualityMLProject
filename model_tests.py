import pickle
import pandas as pd


def main():
    # Model yükle
    with open("sleep_quality_model.pkl", "rb") as f:
        saved_data = pickle.load(f)

    model = saved_data['model']
    print("✓ Model yüklendi")

    # ORİJİNAL test data yükle (encode/scale YOK)
    test_data = pd.read_csv("sleep_quality_test_original.csv")
    X_test = test_data.drop('Quality_of_Sleep_Actual', axis=1)
    y_test = test_data['Quality_of_Sleep_Actual']

    print(f"✓ Test data yüklendi: {X_test.shape}")
    print(f"Kolonlar: {X_test.columns.tolist()}")

    # Tahmin yap (model içinde preprocessing yapacak)
    predictions = model.predict(X_test)

    print("\nİlk 10 tahmin:")
    for i in range(10):
        print(
            f"Actual: {y_test.values[i]:.2f}  |  Predicted: {predictions[i]:.2f}  |  Error: {abs(y_test.values[i] - predictions[i]):.2f}")


if __name__ == "__main__":
    main()