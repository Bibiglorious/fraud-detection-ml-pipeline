import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def preprocess_data(vec):

    missing_values = vec.isnull().sum()

    print("Missing Values:")
    print(missing_values)


    most_frequent_value_saving = (
        vec['Saving accounts']
        .mode()
        .values[0]
    )


    most_frequent_value_checking = (
        vec['Checking account']
        .mode()
        .values[0]
    )


    vec['Saving accounts'] = (
        vec['Saving accounts']
        .fillna(most_frequent_value_saving)
    )


    vec['Checking account'] = (
        vec['Checking account']
        .fillna(most_frequent_value_checking)
    )


    vec = pd.get_dummies(
        vec,
        columns=[
            'Sex',
            'Housing',
            'Saving accounts',
            'Checking account',
            'Purpose'
        ],
        drop_first=True
    )


    return vec


#outlier detection using boxplot
def visualize_outliers(vec):

    plt.figure(figsize=(10, 5))

    sns.boxplot(
        x=vec['Credit amount']
    )

    plt.title('Credit Amount Boxplot')

    plt.savefig(
        'outputs/boxplot.png'
    )

    plt.show()



def remove_outliers(vec):

    Q1 = vec['Credit amount'].quantile(0.25)

    Q3 = vec['Credit amount'].quantile(0.75)

    IQR = Q3 - Q1


    lower_bound = Q1 - 1.5 * IQR

    upper_bound = Q3 + 1.5 * IQR


    vec = vec[
        (vec['Credit amount'] >= lower_bound)
        &
        (vec['Credit amount'] <= upper_bound)
    ]


    return vec