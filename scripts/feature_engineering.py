def create_target_variable(vec):

    fraud_threshold = 2800

    vec['is_fraud'] = (
        vec['Credit amount'] > fraud_threshold
    ).astype(int)


    return vec