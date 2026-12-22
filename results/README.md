# Results

comparison_table.csv contains the baseline and six transformer test metrics currently supplied for this project. The five result JSON files for ALBERT, MiniLM, ELECTRA-small, RoBERTa-base, and BERT-base were created from the values provided in the Colab output. Training times were omitted because they were not supplied.

RoBERTa-base currently has the highest measured transformer F1-score (0.9311). Run the comparison notebook to rebuild the table and charts from the JSON files in Google Drive.

Quantization outputs are not available yet. Running Quantization_Comparison.ipynb will write quantization_comparison.json and quantization_comparison.csv with actual measurements.
