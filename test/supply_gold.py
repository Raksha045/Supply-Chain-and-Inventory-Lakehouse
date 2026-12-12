import sys
import re

from functools import reduce

from pyspark.context import SparkContext
from pyspark.sql import functions as F
from pyspark.sql import DataFrame

from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions


# --------------------------------------------------
# 1. INITIALIZE GLUE JOB
# --------------------------------------------------

args = getResolvedOptions(sys.argv, ["JOB_NAME"])

sc = SparkContext.getOrCreate()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

job = Job(glueContext)
job.init(args["JOB_NAME"], args)

spark.conf.set("spark.sql.ansi.enabled", "false")
spark.conf.set("spark.sql.legacy.timeParserPolicy", "CORRECTED")


# --------------------------------------------------
# 2. S3 PATH CONFIGURATION
# --------------------------------------------------

BUCKET = "p12-supply-chain-lakehouse-mkg"

SILVER_PATH = f"s3://{BUCKET}/silver/"
GOLD_PATH = f"s3://{BUCKET}/gold/"

DATASETS = [
    "inventory",
    "products",
    "purchase",
    "sales",
    "suppliers",
    "warehouses"
]


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def clean_column_name(name):
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def find_column(df, candidates):
    """
    Find the first matching column from a candidate list.
    """

    existing = {
        clean_column_name(c): c
        for c in df.columns
    }

    for candidate in candidates:
        key = clean_column_name(candidate)

        if key in existing:
            return existing[key]

    return None


def read_silver(dataset):
    """
    Read Silver Parquet dataset.
    """

    path = f"{SILVER_PATH}{dataset}/"

    print(f"Reading Silver dataset: {path}")

    df = spark.read.parquet(path)

    # Normalize column names
    for old_name in df.columns:
        new_name = clean_column_name(old_name)

        if old_name != new_name:
            df = df.withColumnRenamed(old_name, new_name)

    # Keep valid records if validation column exists
    if "_is_valid" in df.columns:
        df = df.filter(
            F.col("_is_valid").cast("boolean") == True
        )

    print(f"{dataset} columns: {df.columns}")
    print(f"{dataset} records: {df.count()}")

    return df


def write_gold(df, table_name):
    """
    Write Gold dataset in Parquet format.
    """

    output_path = f"{GOLD_PATH}{table_name}/"

    print(f"Writing Gold table: {output_path}")

    (
        df.write
        .mode("overwrite")
        .format("parquet")
        .save(output_path)
    )

    print(f"Successfully written: {table_name}")


def add_measure(df, output_column, source_candidates,
                quantity_candidates=None,
                price_candidates=None):
    """
    Use an existing amount column when available.
    Otherwise calculate quantity * unit price.
    """

    amount_col = find_column(df, source_candidates)

    if amount_col:
        return df.withColumn(
            output_column,
            F.col(amount_col).cast("double")
        )

    if quantity_candidates and price_candidates:
        quantity_col = find_column(df, quantity_candidates)
        price_col = find_column(df, price_candidates)

        if quantity_col and price_col:
            return df.withColumn(
                output_column,
                F.col(quantity_col).cast("double") *
                F.col(price_col).cast("double")
            )

    return df.withColumn(
        output_column,
        F.lit(None).cast("double")
    )


# --------------------------------------------------
# 4. ROBUST DATE PARSING
# --------------------------------------------------

def parse_date(column_name):
    """
    Supports multiple date formats, including:
    dd/MM/yyyy
    yyyy-MM-dd
    MM/dd/yyyy
    yyyy/MM/dd
    dd-MM-yyyy
    yyyyMMdd

    Non-matching formats return NULL.
    """

    raw = F.trim(F.col(column_name).cast("string"))

    parsed_dates = [

        F.to_date(
            F.when(
                raw.rlike(r"^\d{1,2}/\d{1,2}/\d{4}$"),
                raw
            ),
            "dd/MM/yyyy"
        ),

        F.to_date(
            F.when(
                raw.rlike(r"^\d{4}-\d{2}-\d{2}$"),
                raw
            ),
            "yyyy-MM-dd"
        ),

        F.to_date(
            F.when(
                raw.rlike(r"^\d{1,2}/\d{1,2}/\d{4}$"),
                raw
            ),
            "MM/dd/yyyy"
        ),

        F.to_date(
            F.when(
                raw.rlike(r"^\d{4}/\d{2}/\d{2}$"),
                raw
            ),
            "yyyy/MM/dd"
        ),

        F.to_date(
            F.when(
                raw.rlike(r"^\d{1,2}-\d{1,2}-\d{4}$"),
                raw
            ),
            "dd-MM-yyyy"
        ),

        F.to_date(
            F.when(
                raw.rlike(r"^\d{8}$"),
                raw
            ),
            "yyyyMMdd"
        )
    ]

    return F.coalesce(*parsed_dates)


# --------------------------------------------------
# 5. READ ALL SIX SILVER DATASETS
# --------------------------------------------------

silver = {}

for dataset in DATASETS:
    silver[dataset] = read_silver(dataset)

inventory = silver["inventory"]
products = silver["products"]
purchase = silver["purchase"]
sales = silver["sales"]
suppliers = silver["suppliers"]
warehouses = silver["warehouses"]


# --------------------------------------------------
# 6. FACT SALES TABLE
# --------------------------------------------------

print("Creating fact_sales")

fact_sales = sales

fact_sales = add_measure(
    fact_sales,
    "sales_amount",
    [
        "sales_amount",
        "total_amount",
        "line_total",
        "revenue",
        "total_sales"
    ],
    [
        "quantity",
        "sales_quantity",
        "order_quantity"
    ],
    [
        "unit_price",
        "selling_price",
        "price"
    ]
)

quantity_col = find_column(
    fact_sales,
    ["quantity", "sales_quantity", "order_quantity"]
)

if quantity_col:
    fact_sales = fact_sales.withColumn(
        "sales_quantity",
        F.col(quantity_col).cast("double")
    )

write_gold(fact_sales, "fact_sales")


# --------------------------------------------------
# 7. FACT INVENTORY TABLE
# --------------------------------------------------

print("Creating fact_inventory")

fact_inventory = inventory

stock_col = find_column(
    fact_inventory,
    [
        "stock_quantity",
        "quantity",
        "available_quantity",
        "on_hand_quantity",
        "stock"
    ]
)

if stock_col:
    fact_inventory = fact_inventory.withColumn(
        "stock_quantity",
        F.col(stock_col).cast("double")
    )

available_col = find_column(
    fact_inventory,
    [
        "available_stock",
        "available_quantity",
        "available"
    ]
)

if available_col:
    fact_inventory = fact_inventory.withColumn(
        "available_stock",
        F.col(available_col).cast("double")
    )

write_gold(fact_inventory, "fact_inventory")


# --------------------------------------------------
# 8. FACT PURCHASE TABLE
# --------------------------------------------------

print("Creating fact_purchase_orders")

fact_purchase = purchase

fact_purchase = add_measure(
    fact_purchase,
    "purchase_amount",
    [
        "purchase_amount",
        "total_amount",
        "total_cost",
        "line_total",
        "amount"
    ],
    [
        "quantity",
        "purchase_quantity",
        "received_quantity",
        "order_quantity"
    ],
    [
        "unit_price",
        "unit_cost",
        "cost_price",
        "price"
    ]
)

purchase_quantity_col = find_column(
    fact_purchase,
    [
        "quantity",
        "purchase_quantity",
        "received_quantity",
        "order_quantity"
    ]
)

if purchase_quantity_col:
    fact_purchase = fact_purchase.withColumn(
        "purchase_quantity",
        F.col(purchase_quantity_col).cast("double")
    )

write_gold(fact_purchase, "fact_purchase_orders")


# --------------------------------------------------
# 9. DIMENSION PRODUCT
# --------------------------------------------------

print("Creating dim_product")

dim_product = products

product_key = find_column(
    dim_product,
    [
        "product_id",
        "sku_id",
        "sku",
        "item_id"
    ]
)

if product_key:
    dim_product = dim_product.dropDuplicates([product_key])
else:
    dim_product = dim_product.dropDuplicates()

write_gold(dim_product, "dim_product")


# --------------------------------------------------
# 10. DIMENSION SUPPLIER
# --------------------------------------------------

print("Creating dim_supplier")

dim_supplier = suppliers

supplier_key = find_column(
    dim_supplier,
    [
        "supplier_id",
        "vendor_id",
        "supplier_code"
    ]
)

if supplier_key:
    dim_supplier = dim_supplier.dropDuplicates([supplier_key])
else:
    dim_supplier = dim_supplier.dropDuplicates()

write_gold(dim_supplier, "dim_supplier")


# --------------------------------------------------
# 11. DIMENSION WAREHOUSE
# --------------------------------------------------

print("Creating dim_warehouse")

dim_warehouse = warehouses

warehouse_key = find_column(
    dim_warehouse,
    [
        "warehouse_id",
        "location_id",
        "warehouse_code",
        "store_id"
    ]
)

if warehouse_key:
    dim_warehouse = dim_warehouse.dropDuplicates([warehouse_key])
else:
    dim_warehouse = dim_warehouse.dropDuplicates()

write_gold(dim_warehouse, "dim_warehouse")


# --------------------------------------------------
# 12. DIMENSION DATE
# --------------------------------------------------

print("Creating dim_date")

date_candidates = [
    "order_date",
    "sales_date",
    "purchase_date",
    "receipt_date",
    "snapshot_date",
    "date",
    "created_at",
    "updated_at",
    "transaction_date"
]

date_dataframes = []

for dataset_name, df in silver.items():

    date_col = find_column(df, date_candidates)

    if date_col:

        print(
            f"Date column found in {dataset_name}: {date_col}"
        )

        date_df = (
            df.select(
                parse_date(date_col).alias("full_date")
            )
            .filter(F.col("full_date").isNotNull())
            .dropDuplicates()
        )

        date_dataframes.append(date_df)


if date_dataframes:

    all_dates = reduce(
        lambda a, b: a.unionByName(b),
        date_dataframes
    )

    dim_date = (
        all_dates
        .dropDuplicates(["full_date"])
        .withColumn(
            "date_key",
            F.date_format(
                F.col("full_date"),
                "yyyyMMdd"
            ).cast("integer")
        )
        .withColumn(
            "year",
            F.year("full_date")
        )
        .withColumn(
            "quarter",
            F.quarter("full_date")
        )
        .withColumn(
            "month",
            F.month("full_date")
        )
        .withColumn(
            "month_name",
            F.date_format("full_date", "MMMM")
        )
        .withColumn(
            "day",
            F.dayofmonth("full_date")
        )
        .withColumn(
            "day_name",
            F.date_format("full_date", "EEEE")
        )
        .withColumn(
            "week_of_year",
            F.weekofyear("full_date")
        )
    )

    write_gold(dim_date, "dim_date")

else:

    print(
        "WARNING: No recognized date columns found. "
        "dim_date was not created."
    )


# --------------------------------------------------
# 13. GOLD LAYER COMPLETED
# --------------------------------------------------

print("======================================")
print("GOLD LAYER PROCESSING COMPLETED")
print("======================================")

job.commit()