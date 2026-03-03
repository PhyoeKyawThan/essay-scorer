import kagglehub

path = kagglehub.dataset_download("lburleigh/asap-2-0", output_dir="datasets")

print("Path to dataset files:", path)