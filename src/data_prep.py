"""
data_prep.py
------------
Loads the raw car dealership delivery export (.xls), cleans it, and writes
a tidy table into a local SQLite database. This is the "structured store"
that the SQL agent will query — RAG retrieval never touches this table
directly, it only retrieves *schema knowledge about* it.

Run standalone:
    python src/data_prep.py --input /path/to/Delivery_Data.xls --db data/delivery.db
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

# Columns that are 100% (or near-100%) null in the source export and add no
# analytical value. Dropped to keep the schema clean and the LLM's context
# small. Edit this list if your export differs.
DROP_COLUMNS = [
    "Lessee Name", "ALLOCATION_VIN_NO", "COSMOS Interior Color Code",
    "Lease Type", "New Organization Name", "Lease Company Name", "DSA/DMA",
    "Party Code", "Customer Type",
]

DATE_COLUMNS = [
    "Order Date", "Invoice Date", "Delivery  Date",
    "Initial Likely  Delivery Date", "Last Committed  Delivery Date",
]

# Final column rename map: source header -> clean snake_case name used in SQL.
# Keeping this explicit (rather than auto-slugifying) means the schema docs,
# few-shot examples, and SQL guard can all reference stable, predictable names.
RENAME_MAP = {
    "Dealer Code": "dealer_code",
    "RSBU": "rsbu",
    "Dealer Group Code": "dealer_group_code",
    "Dealer Group Name": "dealer_group_name",
    "Dealer Display Name": "dealer_name",
    "Dealer State": "dealer_state",
    "Dealer City": "dealer_city",
    "Order No.": "order_no",
    "Order Date": "order_date",
    "Customer Name": "customer_name",
    "Model": "model",
    "Suffix Code": "suffix_code",
    "Suffix Description": "suffix_description",
    "VIN_NBR": "vin",
    "Invoice No.": "invoice_no",
    "Invoice Date": "invoice_date",
    "Delivery Note No.": "delivery_note_no",
    "Delivery  Date": "delivery_date",
    "Initial Likely  Delivery Date": "initial_likely_delivery_date",
    "Last Committed  Delivery Date": "last_committed_delivery_date",
    "Delivery Status": "delivery_status",
    "REASON FOR DEVIATION": "deviation_reason",
    "Insurance Company Name": "insurance_company",
    "Financier Name": "financier_name",
    "Sales Officer Name": "sales_officer_name",
    "Delivery Lead time": "delivery_lead_time_days",
    "Institutional Enquiry Type": "institutional_enquiry_type",
    "Sub category-1": "sub_category_1",
    "Organisation name": "organisation_name",
    "Sub category-2": "sub_category_2",
    "Billing Description": "billing_description",
    "Order FIFO": "order_fifo",
    "Vehicle FIFO": "vehicle_fifo",
    "Occupation": "occupation",
    "Pincode": "pincode",
    "Location": "location",
    "District": "district",
    "State": "state",
    "Classificaiton": "classification",
    "Rural/Urban": "rural_urban",
    "Interior Color Code": "interior_color_code",
    "Interior Color Name": "interior_color_name",
    "icrop_enquiry_nbr": "icrop_enquiry_nbr",
    "EXTERIOR_COLOR_DESC": "exterior_color_desc",
    "EXTERIOR_COLOR_CD": "exterior_color_cd",
    "Order Id": "order_id",
}

TABLE_NAME = "deliveries"


def load_raw(input_path: str) -> pd.DataFrame:
    """Read the legacy .xls export. xlrd is required for .xls (not openpyxl)."""
    return pd.read_excel(input_path, engine="xlrd")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop fully/near-fully empty columns
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    # Parse date columns (source format is DD/MM/YYYY, stored as text)
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")

    # Rename to clean snake_case
    df = df.rename(columns={k: v for k, v in RENAME_MAP.items() if k in df.columns})

    # Derived calendar columns — these are what "which month had the most
    # sales" style questions actually group by. Pre-computing them means the
    # LLM can write `GROUP BY delivery_month` instead of date-trunc gymnastics.
    if "delivery_date" in df.columns:
        df["delivery_year"] = df["delivery_date"].dt.year
        df["delivery_month"] = df["delivery_date"].dt.month
        df["delivery_year_month"] = df["delivery_date"].dt.strftime("%Y-%m")

    # Normalize text categoricals (trim whitespace, consistent case for joins/filters)
    text_cols = df.select_dtypes(include=["object", "str"]).columns
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["nan", "None", ""]), col] = None

    return df


def write_sqlite(df: pd.DataFrame, db_path: str, table_name: str = TABLE_NAME) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        # Indexes on the columns most queries will filter/group by
        cur = conn.cursor()
        for col in ["model", "dealer_name", "delivery_date", "delivery_year_month", "delivery_status"]:
            if col in df.columns:
                cur.execute(f'CREATE INDEX IF NOT EXISTS idx_{col} ON {table_name}("{col}")')
        conn.commit()
    finally:
        conn.close()


def build(input_path: str, db_path: str) -> pd.DataFrame:
    raw = load_raw(input_path)
    cleaned = clean(raw)
    write_sqlite(cleaned, db_path)
    return cleaned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean delivery export into SQLite")
    parser.add_argument("--input", required=True, help="Path to source .xls/.xlsx file")
    parser.add_argument("--db", required=True, help="Output SQLite db path")
    args = parser.parse_args()

    cleaned_df = build(args.input, args.db)
    print(f"Loaded {len(cleaned_df)} rows into {args.db} (table: {TABLE_NAME})")
    print(f"Columns: {list(cleaned_df.columns)}")
