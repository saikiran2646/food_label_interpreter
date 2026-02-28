# train_yolo.py

from yolov5 import train  # Only works if yolov5 is properly installed as a module
import sys

if __name__ == '__main__':
    # Simulate CLI args
    sys.argv = [
        'train.py',
        '--img', '640',
        '--batch', '16',
        '--epochs', '50',
        '--data', 'C:/Minor_Git/Minor-Project/dataset.yaml',  # Update this path
        '--weights', 'yolov5s.pt',
        '--project', 'runs/detect',
        '--name', 'custom_ingredient_model'
    ]

    train.main()
