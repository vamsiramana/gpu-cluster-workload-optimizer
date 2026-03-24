"""Data ingestion — load Alibaba PAI v2020 GPU traces via PySpark."""

import os
from pyspark.sql import SparkSession, DataFrame
from src.ingestion.schemas import TABLE_SCHEMAS


def get_spark_session(config: dict) -> SparkSession:
    """Create a SparkSession from config settings."""
    spark_cfg = config["spark"]
    builder = SparkSession.Builder()
    return (
        builder.appName(spark_cfg["app_name"])
        .master(spark_cfg["master"])
        .config("spark.driver.memory", spark_cfg["driver_memory"])
        .config("spark.sql.shuffle.partitions", spark_cfg["shuffle_partitions"])
        .getOrCreate()
    )


def load_table(spark: SparkSession, config: dict, table_key: str) -> DataFrame:
    """Load a single CSV table with its predefined schema.

    CSVs have no header row; column names come from the schema.
    """
    file_name = config["data"]["tables"][table_key]
    path = os.path.join(config["data"]["raw_dir"], file_name)
    schema = TABLE_SCHEMAS[table_key]

    df = spark.read.csv(path, header=False, schema=schema)
    print(f"[{table_key}] Loaded {file_name} — {len(df.columns)} columns")
    return df


def load_all_tables(spark: SparkSession, config: dict) -> dict[str, DataFrame]:
    """Load all tables defined in config and return as a dict."""
    tables = {}
    for key in config["data"]["tables"]:
        tables[key] = load_table(spark, config, key)
    return tables
