"""
schema_docs.py
---------------
The "schema knowledge" half of the retrieval corpus.

Each entry describes one column (or a small cluster of related columns) in
plain English, including what it means in the dealership business context.
This is what lets the SQL-generation LLM know, for example, that "sales" in
this dataset means counting delivery rows, not invoice rows, and that
delivery_status has exactly three possible values.

Retrieval over THIS corpus answers: "what columns / values are relevant to
this question?" — it does not return data rows, only descriptions.
"""

SCHEMA_DOCS = [
    {
        "id": "schema_model",
        "text": (
            "Column 'model' (table deliveries): the vehicle model name, e.g. "
            "'URBAN CRUISER HYRYDER', 'INNOVA HYCROSS', 'INNOVA', 'FORTUNER', "
            "'TOYOTA RUMION', 'URBAN CRUISER TAISOR', 'TOYOTA GLANZA', 'HILUX', "
            "'VELLFIRE'. Use this column to answer questions about which "
            "vehicle model sells the most, model-wise demand, or model mix."
        ),
    },
    {
        "id": "schema_delivery_date",
        "text": (
            "Columns 'delivery_date' (actual delivery timestamp), "
            "'delivery_year', 'delivery_month' (integer 1-12), and "
            "'delivery_year_month' (text 'YYYY-MM') in table deliveries. "
            "Use delivery_year_month to answer 'which month had the most "
            "sales/deliveries' style questions — group by it directly rather "
            "than reformatting delivery_date."
        ),
    },
    {
        "id": "schema_order_date",
        "text": (
            "Column 'order_date' (table deliveries): when the customer placed "
            "the order, distinct from delivery_date (when the vehicle was "
            "handed over). Use order_date for order-volume questions, "
            "delivery_date for sales/delivery-volume questions. The gap "
            "between them is delivery_lead_time_days."
        ),
    },
    {
        "id": "schema_dealer",
        "text": (
            "Columns 'dealer_name' (one value per outlet, e.g. "
            "'<DEALER> CITY_A', '<DEALER> CITY_B'), 'dealer_city', 'dealer_state', 'dealer_code' "
            "in table deliveries. All rows in this dataset belong to dealer "
            "a single dealer group operating in one Indian state. Use dealer_name "
            "for per-outlet performance comparisons."
        ),
    },
    {
        "id": "schema_delivery_status",
        "text": (
            "Column 'delivery_status' (table deliveries): exactly one of "
            "'Early', 'Late', or 'OnTime', describing whether the vehicle was "
            "delivered before, after, or on the last committed delivery date. "
            "Use this for delivery-performance / punctuality questions, e.g. "
            "'what percentage of deliveries were late'."
        ),
    },
    {
        "id": "schema_lead_time",
        "text": (
            "Column 'delivery_lead_time_days' (integer, table deliveries): "
            "number of days between order and delivery. Use AVG() for "
            "'average delivery time' questions, grouped by model or dealer "
            "as needed."
        ),
    },
    {
        "id": "schema_deviation_reason",
        "text": (
            "Column 'deviation_reason' (table deliveries): free-text reason "
            "given when delivery deviated from the committed date (mostly "
            "populated for Late/Early rows). Use for root-cause questions "
            "about delays."
        ),
    },
    {
        "id": "schema_colors",
        "text": (
            "Columns 'exterior_color_desc', 'exterior_color_cd', "
            "'interior_color_name', 'interior_color_code' (table deliveries): "
            "describe the vehicle's exterior/interior color/trim as ordered. "
            "Use for color-preference / popular-variant questions."
        ),
    },
    {
        "id": "schema_financier_insurance",
        "text": (
            "Columns 'financier_name' and 'insurance_company' (table "
            "deliveries): the financing bank/NBFC and insurer used for the "
            "purchase, when applicable (may be null for cash purchases). Use "
            "for financing-mix or insurer-share questions."
        ),
    },
    {
        "id": "schema_geography",
        "text": (
            "Columns 'location', 'district', 'state', 'pincode', "
            "'rural_urban', 'classification' (table deliveries): customer "
            "geography, with rural_urban as a simple Rural/Urban flag. Use "
            "for geographic demand-distribution questions."
        ),
    },
    {
        "id": "schema_sales_officer",
        "text": (
            "Column 'sales_officer_name' (table deliveries): the salesperson "
            "who handled the order. Use for sales-officer performance / "
            "leaderboard questions, e.g. 'who delivered the most cars'."
        ),
    },
    {
        "id": "schema_grain_and_definitions",
        "text": (
            "Business definitions for table deliveries: one row = one "
            "vehicle delivery (grain is per-VIN, per-order). 'Sales' or "
            "'deliveries' in this dataset means COUNT(*) of rows (optionally "
            "filtered by date range), NOT a revenue figure — there is no "
            "price/revenue column in this export. 'Best-selling model' means "
            "the model with the highest COUNT(*) of delivery rows. 'Best "
            "month' means the delivery_year_month with the highest COUNT(*)."
        ),
    },
    {
        "id": "schema_institutional",
        "text": (
            "Columns 'institutional_enquiry_type', 'sub_category_1', "
            "'sub_category_2', 'organisation_name', 'billing_description', "
            "'occupation' (table deliveries): describe whether a sale was "
            "retail (individual customer) vs institutional/fleet, and the "
            "customer's organisation/occupation when known. Many of these "
            "are sparsely populated (mostly null for retail sales)."
        ),
    },
]
