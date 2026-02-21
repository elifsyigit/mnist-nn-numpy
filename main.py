import numpy as np  
import pandas as pd 
import time
from datetime import datetime


training_dataset = pd.read_csv("dataset/mnist_train.csv")
training_dataset = np.array(training_dataset)
m, n = training_dataset.shape

# Split
val_data = training_dataset[:1000]
train_data = training_dataset[1000:]

# Images and labels
X_val = val_data[:, 1:].T / 255.0   # shape (784, 1000)
Y_val = val_data[:, 0].astype(int)   # shape (1000,)

X_train = train_data[:, 1:].T / 255.0
Y_train = train_data[:, 0].astype(int)

LOG_PATH = "training_metrics.txt"


def append_log(line: str) -> None:
    """Persist a single log line with timestamp to LOG_PATH."""
    timestamp = datetime.utcnow().isoformat()
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {line}\n")

def init_parameters():
    W1 = np.random.rand(10,784) * np.sqrt(2./784)
    b1 = np.zeros((10,1))
    W2 = np.random.rand(10,10) * np.sqrt(2./10)
    b2 = np.zeros((10,1))
    return W1,b1,W2,b2

def custom_relu(z):
    return np.maximum(0,z)

def custom_softmax(z):
    # Subtract max for numerical stability (axis=0 for batch-wise operation)
    e_z = np.exp(z - np.max(z, axis=0, keepdims=True))
    return e_z / np.sum(e_z, axis=0, keepdims=True)
    
def forward_prop(W1,b1,W2,b2,A0):
    Z1 = np.dot(W1,A0) + b1
    A1 = custom_relu(Z1)
    Z2 = np.dot(W2,A1) + b2
    A2 = custom_softmax(Z2)
    return Z1,A1,Z2,A2

def custom_one_hot(Y):
    classes =np.max(Y)+1
    M = Y.size
    one_hot_Y=np.zeros((classes,M))
    one_hot_Y[Y, np.arange(M)] = 1
    return one_hot_Y

def custom_deriv_relu(z):
    return (z > 0).astype(int)
    
def backward_prop(A0,Z1,A1,Z2,A2,W2,Y):
    m = Y.size
    one_hot_Y= custom_one_hot(Y)
    dZ2 = A2 - one_hot_Y
    dW2 = 1 / m * np.dot(dZ2,(A1.T))
    db2 = 1 / m * np.sum(dZ2)
    dZ1 = np.dot((W2.T),dZ2) * custom_deriv_relu(Z1) 
    dW1 = 1 / m * np.dot(dZ1,(A0.T))
    db1 = 1 / m * np.sum(dZ1)
    return dW1,db1,dW2,db2

def update_parameters(W1,b1,W2,b2,dW1,db1,dW2,db2,alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1,b1,W2,b2

def get_predictions(A2):
    return np.argmax(A2,0)

def get_accuracy(predictions,Y):
    return np.sum(predictions==Y)/Y.size

def gradient_descent(X, Y, iterations, alpha, log_every=1, run_label="train"):
    W1, b1, W2, b2 = init_parameters()

    append_log(f"Run '{run_label}' started for {iterations} epochs, alpha={alpha}")
    append_log("epoch,accuracy,step_time_s,cumulative_time_s")

    start_time = time.time()
    last_log_time = start_time

    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = backward_prop(X, Z1, A1, Z2, A2, W2, Y)
        W1, b1, W2, b2 = update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)

        should_log = (i % log_every == 0) or (i == iterations - 1)
        if should_log:
            acc = get_accuracy(get_predictions(A2), Y)
            now = time.time()
            step_time = now - last_log_time
            cumulative_time = now - start_time
            log_line = (
                f"{i+1},{acc:.4f},{step_time:.4f},{cumulative_time:.4f}"
            )
            append_log(log_line)
            print(
                f"[{run_label}] epoch {i+1}/{iterations} "
                f"acc={acc:.4f} step_time={step_time:.2f}s total={cumulative_time:.2f}s"
            )
            last_log_time = now

    total_time = time.time() - start_time
    append_log(f"Run '{run_label}' completed in {total_time:.2f}s")
    print(f"[{run_label}] total training time: {total_time:.2f}s")
    return W1, b1, W2, b2


W1, b1, W2, b2 = gradient_descent(X_train, Y_train, 800, 0.08, log_every=1, run_label="train")
W1, b1, W2, b2 = gradient_descent(X_val, Y_val, 800, 0.1, log_every=1, run_label="val")
