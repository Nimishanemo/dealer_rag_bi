# Data

The dealership delivery export is **not included** in this repository because it
contains customer-level personal data (names, VINs, locations) belonging to the dealer group.

To reproduce:

1. Place your own export at `data/Delivery_Data_raw.xls`.
2. Build the SQLite store: `python src/data_prep.py --input data/Delivery_Data_raw.xls --db data/delivery.db`
3. Build the vector index from `src/` with `retriever.build_index(reset=True)`.

Expected columns are documented in `src/schema_docs.py`.
