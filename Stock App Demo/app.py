from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from models import train_lstm_model, train_linear_regression_model
app = Flask("Stock Price App")


@app.route('/')
def home():
   return render_template('home.html')

@app.route('/contact_us')
def contact_us():
   return render_template('contact_us.html')

@app.route('/team')
def team():
   return render_template('team.html')

@app.route('/train', methods=['GET', 'POST'])
def train():
    if (request.method == "POST"):
        file = request.files['file']
        df = pd.read_csv(file, na_values=['null'], index_col='Date', parse_dates=True, infer_datetime_format=True)
        output_var = pd.DataFrame(df['Close'])
        features = ['Open', 'High', 'Low', 'Volume']
        scaler = MinMaxScaler()
        feature_transform = scaler.fit_transform(df[features])
        feature_transform= pd.DataFrame(columns=features, data=feature_transform, index=df.index)
        timesplit= TimeSeriesSplit(n_splits=10)
        for train_index, test_index in timesplit.split(feature_transform):
            X_train, X_test = feature_transform[:len(train_index)], feature_transform[len(train_index): (len(train_index)+len(test_index))]
            y_train, y_test = output_var[:len(train_index)].values.ravel(), output_var[len(train_index): (len(train_index)+len(test_index))].values.ravel()
        trainX =np.array(X_train)
        testX =np.array(X_test)
        X_train = trainX.reshape(X_train.shape[0], 1, X_train.shape[1])
        X_test = testX.reshape(X_test.shape[0], 1, X_test.shape[1])
        train_lstm_model(X_train, X_test, y_train, y_test,df,train_index,test_index)
        train_linear_regression_model(X_train, X_test, y_train, y_test,df,train_index,test_index)
        return "File uploaded and processed"
    else:
        return render_template('train.html')

@app.route('/predict')
def predict():
  if request.method == 'POST':
      # Assuming you have these predictions stored somewhere
      lstm_predictions = [...]
      lr_predictions = [...]
      return render_template('predict.html', lstm_predictions=lstm_predictions, lr_predictions=lr_predictions)
  else:
     return render_template('predict.html')
if __name__ == '__main__':
    debug = False
    # debug = True
    port = 1200
    #app.run(debug=True)
    app.run(
        debug=debug,
        port=port
    )