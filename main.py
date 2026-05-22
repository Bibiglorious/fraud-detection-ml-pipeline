from scripts.load_data import load_data
from scripts.preprocess import preprocess_data
from scripts.feature_engineering import create_target_variable
from scripts.preprocess import (
    preprocess_data,
    visualize_outliers,
    remove_outliers
)
from scripts.train_model import train_model
from scripts.evaluate_model import evaluate_model
from scripts.visualize_results import (
    plot_confusion_matrix
)


vec = load_data()


vec = preprocess_data(vec)


vec = create_target_variable(vec)


visualize_outliers(vec)


vec = remove_outliers(vec)


model, X_test, y_test = train_model(vec)


matrix = evaluate_model(
    model,
    X_test,
    y_test
)


plot_confusion_matrix(matrix)