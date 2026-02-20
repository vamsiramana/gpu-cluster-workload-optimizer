"""Data ingestion — load Alibaba GPU traces via PySpark."""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType, StructField, StringType, FloatType


TRACE_SCHEMA = StructType([
    StructField("instance_name", StringType(), True),
    StructField("app_name", StringType(), True),
    StructField("cpu_request", FloatType(), True),
    StructField("cpu_limit", FloatType(), True),
    StructField("gpu_request", FloatType(), True),
    StructField("gpu_limit", FloatType(), True),
    StructField("rdma_request", FloatType(), True),
    StructField("rdma_limit", FloatType(), True),
])


def get_spark_session(app_name: str = "gpu-cluster-analytics") -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )


def load_traces(spark: SparkSession, path: str) -> DataFrame:
    df = spark.read.csv(path, header=True, inferSchema=True)
    print(f"Loaded {df.count()} rows, {len(df.columns)} columns")
    return df


def validate_schema(df: DataFrame, expected_cols: list[str]) -> bool:
    missing = set(expected_cols) - set(df.columns)
    if missing:
        print(f"WARNING: Missing columns: {missing}")
        return False
    return True
