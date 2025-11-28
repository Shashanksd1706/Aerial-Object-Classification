from utils import load_datasets, normalize_and_augment
from models.cnn_model import build_cnn  # or import your transfer learning model if you want
import tensorflow as tf

def main():
    # Specify the correct subfolders
    train_dir = './data/train'
    test_dir = './data/test'

    # Load and split the datasets
    train_ds, val_ds, test_ds = load_datasets(train_dir, test_dir)
    train_ds, val_ds = normalize_and_augment(train_ds, val_ds)

    # Build your model (custom CNN or transfer learning)
    model = build_cnn()  # or use build_transfer_learning() if defined

    # Callbacks for efficient training and saving the best model
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint('models/best_model.h5', save_best_only=True)
    ]

    # Train the model
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=callbacks
    )

    # Evaluate on the test set
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test Accuracy: {test_acc:.2f}")

if __name__ == "__main__":
    main()
