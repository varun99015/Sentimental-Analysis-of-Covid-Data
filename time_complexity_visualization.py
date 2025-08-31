import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_time_complexity_comparison(time_df, output_file="time_complexity_comparison.png"):
    """
    Generates a side-by-side comparison of training and prediction time complexity.
    
    Args:
        time_df (pd.DataFrame): DataFrame containing time complexity data
        output_file (str): Path to save the visualization
    """
    plt.figure(figsize=(14, 6))
    sns.set_style("whitegrid")
    palette = {"KNN": "#FF7F0E", "Logistic Regression": "#1F77B4"}  # Orange/blue color scheme
    
    # Training Time Plot
    plt.subplot(1, 2, 1)
    sns.lineplot(
        data=time_df,
        x="dataset_size",
        y="train_time",
        hue="model",
        style="model",
        markers=True,
        dashes=False,
        palette=palette,
        linewidth=2.5,
        markersize=10
    )
    plt.title("Training Time Complexity", fontsize=14, pad=20)
    plt.xlabel("Dataset Size", fontsize=12)
    plt.ylabel("Time (seconds)", fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.legend(title="Algorithm", fontsize=10)
    
    # Prediction Time Plot
    plt.subplot(1, 2, 2)
    sns.lineplot(
        data=time_df,
        x="dataset_size",
        y="predict_time",
        hue="model",
        style="model",
        markers=True,
        dashes=False,
        palette=palette,
        linewidth=2.5,
        markersize=10
    )
    plt.title("Prediction Time Complexity", fontsize=14, pad=20)
    plt.xlabel("Dataset Size", fontsize=12)
    plt.ylabel("Time (seconds)", fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.legend(title="Algorithm", fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Visualization saved to {output_file}")

# Example usage (assuming you've already run time_complexity_analysis)
if __name__ == "__main__":
    # Load your existing time complexity data
    time_df = pd.read_csv("time_complexity_results.csv")  
    
    # Generate and save visualization
    plot_time_complexity_comparison(time_df)