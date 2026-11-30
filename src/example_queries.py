"""
example_queries.py
--------------------
The "few-shot examples" half of the retrieval corpus: real natural-language
questions paired with the correct SQL against the `deliveries` table.

At inference time, the question is embedded and the most similar example(s)
here are retrieved and shown to the LLM alongside the schema docs, so it
generalizes the *pattern* (which columns to group by, which date field to
use) to a new, unseen question rather than guessing from the schema alone.

Add more pairs over time as you find questions the model gets wrong — this
file IS the model's "training signal" in a retrieval-augmented system, no
fine-tuning required.
"""

EXAMPLE_QUERIES = [
    {
        "id": "ex_top_model",
        "question": "Which model is being sold the most?",
        "sql": (
            "SELECT model, COUNT(*) AS units_delivered "
            "FROM deliveries "
            "GROUP BY model "
            "ORDER BY units_delivered DESC "
            "LIMIT 5;"
        ),
    },
    {
        "id": "ex_best_month",
        "question": "Which month had the most sales?",
        "sql": (
            "SELECT delivery_year_month, COUNT(*) AS units_delivered "
            "FROM deliveries "
            "WHERE delivery_year_month IS NOT NULL "
            "GROUP BY delivery_year_month "
            "ORDER BY units_delivered DESC "
            "LIMIT 5;"
        ),
    },
    {
        "id": "ex_dealer_ranking",
        "question": "Rank dealers by number of deliveries.",
        "sql": (
            "SELECT dealer_name, COUNT(*) AS units_delivered "
            "FROM deliveries "
            "GROUP BY dealer_name "
            "ORDER BY units_delivered DESC;"
        ),
    },
    {
        "id": "ex_late_rate",
        "question": "What percentage of deliveries were late?",
        "sql": (
            "SELECT "
            "  ROUND(100.0 * SUM(CASE WHEN delivery_status = 'Late' THEN 1 ELSE 0 END) "
            "    / COUNT(*), 2) AS pct_late "
            "FROM deliveries;"
        ),
    },
    {
        "id": "ex_avg_lead_time_by_model",
        "question": "What is the average delivery lead time per model?",
        "sql": (
            "SELECT model, ROUND(AVG(delivery_lead_time_days), 1) AS avg_lead_time_days "
            "FROM deliveries "
            "GROUP BY model "
            "ORDER BY avg_lead_time_days DESC;"
        ),
    },
    {
        "id": "ex_model_trend_by_month",
        "question": "How did sales of the INNOVA HYCROSS trend over the months?",
        "sql": (
            "SELECT delivery_year_month, COUNT(*) AS units_delivered "
            "FROM deliveries "
            "WHERE model = 'INNOVA HYCROSS' AND delivery_year_month IS NOT NULL "
            "GROUP BY delivery_year_month "
            "ORDER BY delivery_year_month;"
        ),
    },
    {
        "id": "ex_top_sales_officer",
        "question": "Who is the top performing sales officer?",
        "sql": (
            "SELECT sales_officer_name, COUNT(*) AS units_delivered "
            "FROM deliveries "
            "WHERE sales_officer_name IS NOT NULL "
            "GROUP BY sales_officer_name "
            "ORDER BY units_delivered DESC "
            "LIMIT 10;"
        ),
    },
    {
        "id": "ex_city_breakdown",
        "question": "Which city has the highest demand for FORTUNER?",
        "sql": (
            "SELECT dealer_city, COUNT(*) AS units_delivered "
            "FROM deliveries "
            "WHERE model = 'FORTUNER' "
            "GROUP BY dealer_city "
            "ORDER BY units_delivered DESC;"
        ),
    },
    {
        "id": "ex_color_popularity",
        "question": "What is the most popular exterior color?",
        "sql": (
            "SELECT exterior_color_desc, COUNT(*) AS units_delivered "
            "FROM deliveries "
            "WHERE exterior_color_desc IS NOT NULL "
            "GROUP BY exterior_color_desc "
            "ORDER BY units_delivered DESC "
            "LIMIT 10;"
        ),
    },
    {
        "id": "ex_dealer_model_matrix",
        "question": "Break down deliveries by dealer and model for FORTUNER and INNOVA HYCROSS.",
        "sql": (
            "SELECT dealer_name, model, COUNT(*) AS units_delivered "
            "FROM deliveries "
            "WHERE model IN ('FORTUNER', 'INNOVA HYCROSS') "
            "GROUP BY dealer_name, model "
            "ORDER BY dealer_name, units_delivered DESC;"
        ),
    },
]
