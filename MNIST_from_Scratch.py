import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
data = pd.read_csv('/kaggle/input/digit-recognizer/train.csv')
data.head()

# we are not working with the pandas data frame here instead we will be working with the numpy array
# Then we are going to split this data into dev and training sets since there is always a risk of overfitting.
# Overfitting where the model is going to figure out to make exactly the right predictions for your training data but not generalized to
# the data that we actually want to be generalizing to so we set aside a bunch of data we don't train on which is your dev /cross validation data
# and that way we can test the hyperparameters on that data and perfomance on that data to eliminate the risk of overfitting to your actual trainning data

data = np.array(data)

# get the dimensions of the data 'm' is the amount of rows and 'n' is the amount of features + 1

m,n = data.shape
np.random.shuffle(data)

# Transpose it so that each column becomes an example

# Development Data
data_dev = data[0:1000].T
Y_dev = data_dev[0]
X_dev = data_dev[1:n]
X_dev = X_dev / 255.0 # Normalization

# Training Data
data_train = data[1000:m].T
Y_train = data_train[0] # Corrected from data_dev[0]
X_train = data_train[1:n] # Corrected from data_dev[1:n]
X_train = X_train / 255.0 # Normalization since 0->255 is the range of pixel data

# initialize our parameters like w1, b1, w2, b2

def init_params():
    # here w1 needs to be a value from -0.5 to 0.5 hence added -0.5 at the end
    W1 = np.random.rand(10,784) - 0.5
    b1 = np.random.rand(10,1) - 0.5

    W2 = np.random.rand(10,10) - 0.5
    b2 = np.random.rand(10,1) - 0.5

    return W1, b1, W2, b2

# after initializing parameters now we are ready for forward propogation
# let's define ReLU before forward propogation. 

def ReLU(Z):
    # if x<=0 return 0 else return X so here by taking max we are effectively doing the same thing
    return np.maximum(0,Z)

# also we need to define softmax since it will also be used in forward propogation
def softmax(Z):
    # Subtract the maximum value for numerical stability
    # Keepdims=True ensures the shape is maintained correctly for broadcasting
    Z_stable = Z - np.max(Z, axis=0, keepdims=True)
    A = np.exp(Z_stable) / np.sum(np.exp(Z_stable), axis=0, keepdims=True)
    return A
#def softmax(Z):
    # this function returns the probability distribution
#    return np.exp(Z) / np.sum(np.exp(Z), axis=0)

def forward_prop(W1, b1, W2, b2, X):
    
    # now let's calculate Z1
    Z1 = W1.dot(X) + b1
    A1 = ReLU(Z1)

    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1,A1,Z2,A2

# Now that forward propogation is completed we will implement backprop to fine tune the weights and biases

def gradient_descent(X, Y, iterations, alpha):
    W1, b1, W2, b2 = init_params()
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop( W1, b1, W2, b2, X)
        dW1, dB1, dW2, dB2 = back_prop(Z1, A1, Z2, A2, W2,X, Y)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, dB1, dW2, dB2, alpha)
        if i%50 == 0:
            print("Iterations : ", i)
            print("Accuracy : ", get_accuracy(get_predictions(A2),Y))
    return W1, b1, W2, b2
    
def get_predictions(A2):
    # A2 contains the probabilities from the softmax output. 
    # np.argmax finds the index (class label) with the highest probability.
    return np.argmax(A2, axis=0)

def get_accuracy(predictions, Y):
    # Y is the true labels (often one-hot encoded or integer labels).
    # This assumes Y contains the integer class labels for simplicity.
    print(predictions, Y) # Optional: check shapes if they mismatch
    return np.sum(predictions == Y) / Y.size * 100


W1, b1, W2, b2 = gradient_descent(X_train, Y_train, 500, 0.1)

def make_predictions(X, W1, b1, W2, b2):
    Z1, A1, Z2, A2 = forward_prop( W1, b1, W2, b2, X)
    predictions = get_predictions(A2)
    return predictions

def test_predictions(index, W1, b1, W2, b2):
    current_image = X_train[:, index, None]
    predictions = make_predictions(X_train[:, index, None], W1, b1, W2, b2)
    label = Y_train[index]
    print("Prediction: ",predictions)
    print("Label : ",label)

    current_image = current_image.reshape((28,28))*255
    plt.gray()
    plt.imshow(current_image, interpolation = 'nearest')
    plt.show()
    
dev_predictions = make_predictions(X_dev, W1, b1, W2, b2)
get_accuracy(dev_predictions, Y_dev)

data1 = pd.read_csv('/kaggle/input/digit-recognizer/test.csv')
data1 = np.array(data1)

# get the dimensions of the data 'm' is the amount of rows and 'n' is the amount of features + 1

m,n = data.shape
np.random.shuffle(data1)

# Transpose it so that each column becomes an example

# Development Data
data_Test = data[0:m].T
Y_Test = data_Test[0]
X_Test= data_Test[1:n]
X_Test = X_Test / 255.0 # Normalization

dev_predictions = make_predictions(X_Test, W1, b1, W2, b2)
get_accuracy(dev_predictions, Y_Test)

def one_hot(Y):
    one_hot_Y = np.zeros((Y.size, Y.max() +1))
    one_hot_Y[np.arange(Y.size),Y] = 1
    one_hot_Y = one_hot_Y.T
    return one_hot_Y
    
    # First this creates this matrix one_hot_Y  of zeros Y.size is basically 'm' and Y.max() +1 it assumes classes are 0->9 +1 = 10 classes
    # np.arrange(Y.size),Y here we are indexing one_hot_Y using array , Y -> label and =1 means set it to 1.
    # one_hot_Y = one_hot_Y.T here we wanna flip it because right now each row is an example and we need it the other way around

def deriv_ReLU(Z):
    return Z>0

def back_prop(Z1, A1, Z2, A2, W2,X, Y):
    m = Y.size
    one_hot_Y = one_hot(Y)
    dZ2  = A2 - one_hot_Y
    dW2  = 1 / m * dZ2.dot(A1.T)
    dB2  = 1/m * np.sum(dZ2, axis=1, keepdims=True)
    dZ1 = W2.T.dot(dZ2) * deriv_ReLU(Z1)
    dW1  = 1 / m * dZ1.dot(X.T)
    dB1  = 1/m * np.sum(dZ1, axis=1, keepdims=True)

    return dW1, dB1, dW2, dB2


def update_params(W1, b1, W2, b2, dW1, dB1, dW2, dB2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * dB1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * dB2

    return W1, b1, W2, b2
    
    
    
    


