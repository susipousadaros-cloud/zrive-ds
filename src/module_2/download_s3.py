import boto3
from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

bucket = os.getenv("S3_BUCKET")
local_dir = Path(os.getenv("LOCAL_DATA_DIR", "./data"))
local_dir.mkdir(parents=True, exist_ok=True)


files = [
    "groceries/sampled-datasets/orders.parquet",
    "groceries/sampled-datasets/regulars.parquet",
    "groceries/sampled-datasets/abandoned_carts.parquet",
    "groceries/sampled-datasets/inventory.parquet",
    "groceries/sampled-datasets/users.parquet",
]

s3 = boto3.client(
    "s3",
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=os.getenv("AWS_DEFAULT_REGION"),
)

for key in files:
    dest = local_dir / Path(key).name
    print(f"Descargando s3://{bucket}/{key} -> {dest}")
    s3.download_file(bucket, key, str(dest))

print("Descarga completada")

