import kagglehub

try:
    # Download latest version
    path = kagglehub.dataset_download("suvroo/scanned-images-dataset-for-ocr-and-vlm-finetuning")
    print("Path to dataset files:", path)
except Exception as e:
    print(f"Error downloading dataset: {e}")
    print("Please ensure you have a Kaggle account and API token set up.")
    print("Visit https://www.kaggle.com/settings to get your API token.")
    print("Set the KAGGLE_API_TOKEN environment variable or place kaggle.json in ~/.kaggle/")