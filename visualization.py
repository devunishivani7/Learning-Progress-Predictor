import matplotlib.pyplot as plt
def actual_vs_predicted (y_test,predictions):
    
    plt.figure(figsize=(8,5))

    plt.scatter(y_test, predictions)
    plt.plot(
    [0, 100],
    [0, 100],
   
)


    plt.xlabel("Actual Score")
    plt.ylabel("Predicted Score")
    plt.title("Actual vs Predicted Scores")

    plt.show()
def correlation_heatmap(df):

    corr = df.corr(numeric_only=True)

    plt.figure(figsize=(8,6))

    plt.imshow(corr)

    plt.colorbar()

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    for i in range(len(corr)):
        for j in range(len(corr)):
            plt.text(
                j,
                i,
                f"{corr.iloc[i,j]:.2f}",
                ha="center",
                va="center"
            )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.show()