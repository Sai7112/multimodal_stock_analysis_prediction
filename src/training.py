
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


# Select training device
def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


# Prepare training and testing data
def prepare_datasets(
    X_num,
    X_text,
    y,
    train_mask,
    test_mask,
    device=None
):
    if device is None:
        device = get_device()

    train_mask = np.asarray(train_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)

    assert train_mask.sum() > 0 and test_mask.sum() > 0

    assert X_num.shape[0] == X_text.shape[0] == len(y)

    train_dataset = TensorDataset(
        torch.tensor(
            X_num[train_mask],
            dtype=torch.float32
        ),
        torch.tensor(
            X_text[train_mask],
            dtype=torch.float32
        ),
        torch.tensor(
            y[train_mask],
            dtype=torch.float32
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    X_num_test = torch.tensor(
        X_num[test_mask],
        dtype=torch.float32
    ).to(device)

    X_text_test = torch.tensor(
        X_text[test_mask],
        dtype=torch.float32
    ).to(device)

    y_test_scaled = y[test_mask]

    print("Training examples:", len(train_dataset))
    print("Test examples:", len(y_test_scaled))

    return train_loader, X_num_test, X_text_test, y_test_scaled


# Model training function
def train_model(
    model,
    train_loader,
    multimodal=True,
    epochs=30,
    device=None
):

    if device is None:
        device = get_device()

    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-5
    )

    loss_fn = nn.MSELoss()

    # Store average loss for every epoch
    history = []

    for epoch in range(epochs):

        model.train()

        epoch_losses = []

        for xb_num, xb_text, yb in train_loader:

            xb_num = xb_num.to(device)
            xb_text = xb_text.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            if multimodal:
                predictions = model(xb_num, xb_text)
            else:
                predictions = model(xb_num)

            loss = loss_fn(predictions, yb)

            loss.backward()

            optimizer.step()

            epoch_losses.append(loss.item())

        # Calculate average epoch loss
        avg_loss = np.mean(epoch_losses)

        # Save loss
        history.append(avg_loss)

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"| Loss: {avg_loss:.5f}"
            )

    return model, history
