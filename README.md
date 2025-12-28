Skin Disease Classifier (MobileNetV2)

This project is a comprehensive system for classifying skin diseases using Deep Learning techniques. It includes model training code, a Flask-based server, and a web interface for visualizing results.

📁 Project Structure

tarin.py:
  The script responsible for training the model using the MobileNetV2 architecture.
  It supports advanced techniques such as Fine-tuning, MixUp, and Weighted Sampling.

server.py:
  A Flask API server that receives images, processes them, and returns predictions along with an annotated image.

index.html:
  The frontend web interface that allows users to upload images, manage model settings, and view results.

models/:
  The default directory for saving trained models (.pth) and the class labels file (classes.txt).

🚀 Getting Started

1. Requirements
   Ensure you have the following libraries installed:
   pip install torch torchvision pillow flask flask-cors scikit-learn numpy

2. Training the Model (tarin.py)
   Organize your data into a folder named dataset_new containing subdirectories for train, val, and test.
   Run the training script:
   python tarin.py --epochs 50 --batch-size 32 --lr 0.001
   
   Note: The code is configured to run on the CPU by default.
   Upon completion, the final model will be saved at models/skin_multiclass_model.pth and class labels at models/classes.txt.

3. Running the Server (server.py)
   To start the API and begin processing prediction requests:
   python server.py
   
   The server will run by default at: http://0.0.0.0:5000.

4. Using the Web Interface
   Open your browser to the local address mentioned above. The interface allows you to:
   - Drag and drop skin images or browse from your device.
   - Set the number of results to display (Top-K).
   - View top predictions with confidence bars for each.
   - Reload different models or class files dynamically without restarting the server.

🛠 Technical Features

Image Processing:
  Images are resized to 224 × 224 and normalized using ImageNet mean and standard deviation values.

Imbalance Handling:
  The training script supports WeightedRandomSampler and class_weights to ensure accuracy even with uneven data distributions.

Fine-Tuning:
  The script unfreezes the last 3 feature blocks of the MobileNetV2 backbone to improve performance during the final training phase.

Interactive UI:
  The interface displays real-time server status (Online/Offline) and the count of classes currently loaded.