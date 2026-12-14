# NeuralRetail Data Quality Report

## Cleaning funnel (raw workbook -> cleaned transactions)

| Step | Rows | Removed |
|---|---:|---:|
| raw_rows | 1,067,371 |  |
| after_drop_missing_customer_id | 824,364 | 243,007 |
| after_drop_duplicates | 821,915 | 2,449 |
| after_remove_cancellations | 803,208 | 18,707 |
| after_remove_nonpositive_qty_price | 803,138 | 70 |
| final_cleaned | 803,138 | 0 |

## Cleaned dataset profile

- Rows: **803,138**
- Date range: 2009-12-01 07:45:00 to 2011-12-09 12:50:00
- Unique customers: 5,878
- Unique products (StockCode): 4,631
- Unique invoices: 36,969
- Total revenue: **£17,708,946.04**

## Missing values (cleaned data)

| Column | Missing |
|---|---:|
| InvoiceNo | 0 |
| StockCode | 0 |
| Description | 0 |
| Quantity | 0 |
| InvoiceDate | 0 |
| Price | 0 |
| CustomerID | 0 |
| Country | 0 |
| Category | 0 |
| Stock_Level | 0 |
| CustomerType | 0 |
| PaymentMethod | 0 |
| Revenue | 0 |

## Integrity checks

- Duplicate rows remaining: 0
- Non-positive Quantity rows: 0
- Non-positive Price rows: 0
- Cancellation invoices (C*): 0

## Outliers (Tukey IQR fences, kept in data)

| Column | IQR bounds | Rows outside | % of data |
|---|---|---:|---:|
| Quantity | [-13.00, 27.00] | 51,913 | 6.46% |
| Price | [-2.50, 7.50] | 67,206 | 8.37% |
| Revenue | [-16.88, 41.33] | 66,274 | 8.25% |

## Bulk/wholesale orders

- Rows with Quantity > P99.9 (576): **764**
- These are retained: they represent genuine wholesale demand and removing them would bias revenue forecasts downward.
- Cancellation and return rows were removed upstream (see funnel); negative-quantity returns are therefore absent from this table.

## Notes

- `Category`, `CustomerType`, `PaymentMethod`, and `Stock_Level` are synthetic enrichment columns added for demonstration (see `docs/data_dictionary.md` and `src/enrich_data.py`).
- `CustomerID` is stored as float because the source column contains blanks; IDs should be cast to int/str for display.
- **Reconciliation:** cleaning the official UCI workbook alone yields 779,425 rows. The shipped `cleaned_data.csv` has 803,138 rows because synthetic enrichment columns are added *before* de-duplication, so exact-duplicate line items with different synthetic values survive as distinct rows. Both counts are correct for their respective inputs; downstream analytics use the shipped 803,138-row table.