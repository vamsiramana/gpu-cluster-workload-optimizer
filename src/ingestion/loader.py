"""
Data loader for Alibaba PAI GPU Trace v2020.

Responsibilities:
  - Create a PySpark session from config
  - Load all 5 CSV tables with explicit schemas
  - Return a dict of DataFrames for downstream use

Usage:
    from src.ingestion.loader import create_spark_session, load_tables

    spark = create_spark_session(config)
    tables = load_tables(spark, config)
    tables["job"].show(5)
"""

import os
import time

from pyspark.sql import SparkSession, DataFrame
from src.ingestion.schemas import TABLE_SCHEMAS


def create_spark_session(config: dict) -> SparkSession:
    """
    Create a PySpark session from config settings.

    Args:
        config: Parsed config.yaml dict

    Returns:
        SparkSession
    """
    spark_cfg = config["spark"]
    builder = SparkSession.Builder()
    spark = (
        builder.master(spark_cfg["master"])
        .appName(spark_cfg["app_name"])
        .config("spark.driver.memory", spark_cfg["driver_memory"])
        .config("spark.sql.shuffle.partitions", spark_cfg["shuffle_partitions"])
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_table(spark: SparkSession, path: str, table_name: str) -> DataFrame:
    """
    Load a single CSV table with its corresponding schema.

    Args:
        spark: Active SparkSession
        path: Full path to the CSV file
        table_name: Key in TABLE_SCHEMAS (job, task, instance, sensor, machine)

    Returns:
        Spark DataFrame

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        KeyError: If table_name has no matching schema
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Table not found: {path}")

    if table_name not in TABLE_SCHEMAS:
        raise KeyError(
            f"No schema for '{table_name}'. " f"Available: {list(TABLE_SCHEMAS.keys())}"
        )

    schema = TABLE_SCHEMAS[table_name]
    df = spark.read.csv(path, header=True, schema=schema)
    return df


def load_tables(spark: SparkSession, config: dict) -> dict[str, DataFrame]:
    """
    Load all 5 PAI trace tables from config paths.

    Args:
        spark: Active SparkSession
        config: Parsed config.yaml dict

    Returns:
        Dict mapping table name to DataFrame:
        {"job": df, "task": df, "instance": df, "sensor": df, "machine": df}
    """
    raw_dir = config["data"]["raw_dir"]
    table_files = config["data"]["tables"]
    tables = {}

    print("Loading tables:")
    for name, filename in table_files.items():
        path = os.path.join(raw_dir, filename)
        t0 = time.time()
        df = load_table(spark, path, name)
        count = df.count()
        elapsed = time.time() - t0
        print(f"  {name:12s} -> {count:>10,} rows  ({elapsed:.1f}s)  [{filename}]")
        tables[name] = df

    print(f"  {'─' * 50}")
    print(f"  Loaded {len(tables)} tables")
    return tables
