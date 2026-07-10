"""
eda_script.py

Complete Exploratory Data Analytics (EDA) pipeline for
all data files in a folder.

Usage:
    python eda_script.py --input_folder /path/to/folder

Outputs:
    - eda_output/              : folder containing reports/plots
        - summary_<filename>.txt : textual summary for each file
        - plots/               : subfolder with visualizations per file
"""

import os
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ----------------------------
# Configuration
# ----------------------------
OUTPUT_SUBDIR = "eda_output"
PLOTS_SUBDIR = "plots"
SUMMARY_SUFFIX = "_summary.txt"

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# ----------------------------
# Helper functions
# ----------------------------


def ensure_dir(path):
    """Create directory if it does not exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def detect_file_type(file_path):
    """Return the file extension in lower case."""
    return Path(file_path).suffix.lower()


def read_data_file(file_path):
    """Read CSV or Excel file into a pandas DataFrame."""
    ext = detect_file_type(file_path)
    try:
        if ext == ".csv":
            return pd.read_csv(file_path)
        elif ext in [".xlsx", ".xls"]:
            return pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None


def generate_eda_report(df, filename, output_dir):
    """
    Perform EDA on a DataFrame and save text summary + plots.
    """
    # Create plot subfolder for this file
    plot_dir = os.path.join(output_dir, PLOTS_SUBDIR, Path(filename).stem)
    ensure_dir(plot_dir)

    # ----- 1. Text summary -----
    summary_lines = []
    summary_lines.append(f"EDA Report for: {filename}")
    summary_lines.append("=" * 80)

    # Basic info
    summary_lines.append(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    summary_lines.append("\nColumn names and data types:")
    summary_lines.append(df.dtypes.to_string())
    summary_lines.append("\nFirst 5 rows:")
    summary_lines.append(df.head().to_string())

    # Missing values
    missing = df.isnull().sum()
    missing_pct = 100 * missing / len(df)
    miss_df = pd.DataFrame(
        {'Missing Count': missing, 'Missing %': missing_pct})
    miss_df = miss_df[miss_df['Missing Count'] > 0]
    if not miss_df.empty:
        summary_lines.append("\nMissing values:")
        summary_lines.append(miss_df.to_string())
    else:
        summary_lines.append("\nNo missing values found.")

    # Numerical statistics
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    if len(num_cols) > 0:
        summary_lines.append("\nNumerical columns summary:")
        summary_lines.append(df[num_cols].describe().to_string())
    else:
        summary_lines.append("\nNo numerical columns.")

    # Categorical statistics
    cat_cols = df.select_dtypes(
        include=[
            'object',
            'category',
            'bool',
            'str']).columns
    if len(cat_cols) > 0:
        summary_lines.append(
            "\nCategorical columns (top 5 values per column):")
        for col in cat_cols:
            summary_lines.append(f"\n{col}:")
            summary_lines.append(df[col].value_counts().head(5).to_string())
    else:
        summary_lines.append("\nNo categorical columns.")

    # Save summary
    summary_file = os.path.join(
        output_dir,
        Path(filename).stem +
        SUMMARY_SUFFIX)
    with open(summary_file, 'w') as f:
        f.write("\n".join(summary_lines))
    print(f"Summary saved to {summary_file}")

    # ----- 2. Plots -----

    # 2a. Histograms for numerical columns
    if len(num_cols) > 0:
        for col in num_cols:
            plt.figure()
            df[col].hist(bins=30, edgecolor='black', alpha=0.7)
            plt.title(f'Histogram of {col}')
            plt.xlabel(col)
            plt.ylabel('Frequency')
            plot_path = os.path.join(plot_dir, f'{col}_hist.png')
            plt.savefig(plot_path, dpi=100, bbox_inches='tight')
            plt.close()

        # 2b. Boxplots for numerical columns (if more than 1)
        if len(num_cols) > 1:
            # Boxplot of all numerical columns together (scaled for visibility)
            plt.figure(figsize=(12, 6))
            df_melt = df[num_cols].melt(
                var_name='Variable', value_name='Value')
            sns.boxplot(x='Variable', y='Value', data=df_melt)
            plt.title('Boxplots of Numerical Columns')
            plt.xticks(rotation=45, ha='right')
            plot_path = os.path.join(plot_dir, 'boxplots_all.png')
            plt.savefig(plot_path, dpi=100, bbox_inches='tight')
            plt.close()

        # 2c. Correlation heatmap
        if len(num_cols) > 1:
            plt.figure(figsize=(10, 8))
            corr = df[num_cols].corr()
            sns.heatmap(
                corr,
                annot=True,
                fmt='.2f',
                cmap='coolwarm',
                square=True)
            plt.title('Correlation Heatmap (Numerical Columns)')
            plot_path = os.path.join(plot_dir, 'correlation_heatmap.png')
            plt.savefig(plot_path, dpi=100, bbox_inches='tight')
            plt.close()

    # 2d. Bar plots for categorical columns (if not too many unique values)
    if len(cat_cols) > 0:
        for col in cat_cols:
            top_counts = df[col].value_counts().head(10)  # limit to top 10
            if len(top_counts) > 1:
                plt.figure()
                top_counts.plot(kind='bar', color='skyblue', edgecolor='black')
                plt.title(f'Top 10 Categories in {col}')
                plt.xlabel(col)
                plt.ylabel('Count')
                plt.xticks(rotation=45, ha='right')
                plot_path = os.path.join(plot_dir, f'{col}_bar.png')
                plt.savefig(plot_path, dpi=100, bbox_inches='tight')
                plt.close()

    print(f"Plots saved to {plot_dir}")

# ----------------------------
# Main function
# ----------------------------


def main():
    parser = argparse.ArgumentParser(
        description='Perform EDA on all data files in a folder.')
    parser.add_argument(
        '--input_folder',
        required=False,
        default=None,
        help='Path to the folder containing data files (CSV/Excel)')
    args = parser.parse_args()

    input_folder = args.input_folder
    if not input_folder:
        input_folder = "."

    input_folder = os.path.abspath(input_folder)
    if not os.path.isdir(input_folder):
        print(f"Error: {input_folder} is not a valid directory.")
        sys.exit(1)

    # Create output directory
    output_dir = os.path.join(input_folder, OUTPUT_SUBDIR)
    ensure_dir(output_dir)
    ensure_dir(os.path.join(output_dir, PLOTS_SUBDIR))

    # Collect all supported files
    supported_exts = ['.csv', '.xlsx', '.xls']
    files = []
    for f in os.listdir(input_folder):
        file_path = os.path.join(input_folder, f)
        if os.path.isfile(file_path):
            ext = detect_file_type(file_path)
            if ext in supported_exts:
                files.append(file_path)

    if not files:
        # Define candidate directories to look for data files
        candidates = [
            os.path.join(input_folder, "test_data"),
            os.path.abspath(os.path.join(input_folder, "..", "test_data")),
            os.path.abspath(os.path.join(input_folder, ".."))
        ]

        for candidate in candidates:
            if os.path.isdir(candidate):
                candidate_files = []
                for f in os.listdir(candidate):
                    file_path = os.path.join(candidate, f)
                    if os.path.isfile(file_path):
                        ext = detect_file_type(file_path)
                        if ext in supported_exts:
                            candidate_files.append(file_path)
                if candidate_files:
                    print(
                        f"No CSV or Excel files found in '{input_folder}'. "
                        f"Falling back to '{candidate}'..."
                    )
                    input_folder = candidate
                    files = candidate_files

                    # Update output directory to be relative to the new
                    # input_folder
                    output_dir = os.path.join(input_folder, OUTPUT_SUBDIR)
                    ensure_dir(output_dir)
                    ensure_dir(os.path.join(output_dir, PLOTS_SUBDIR))
                    break

    if not files:
        print(f"No CSV or Excel files found in '{input_folder}'.")
        sys.exit(0)

    print(f"Found {len(files)} data file(s). Processing...")

    for file_path in files:
        print(f"\nProcessing: {file_path}")
        df = read_data_file(file_path)
        if df is None:
            continue
        if df.empty:
            print(f"Warning: {file_path} is empty. Skipping.")
            continue
        generate_eda_report(df, os.path.basename(file_path), output_dir)

    print(f"\nEDA complete. All results saved in {output_dir}")


if __name__ == "__main__":
    main()
