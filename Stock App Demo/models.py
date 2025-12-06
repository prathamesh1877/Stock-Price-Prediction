# models.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

import plotly.graph_objects as go
import plotly.io as pio


import plotly.tools as tls
from plotly.offline import download_plotlyjs, init_notebook_mode, iplot

def train_lstm_model(X_train, X_test, y_train, y_test,df,train_index,test_index):
    # Build the LSTM model
    model = Sequential()
    model.add(LSTM(50, input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dense(1))

    # Compile the model
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

    # Train the model
    model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test), verbose=1)

    # Make predictions on the test set
    predictions = model.predict(X_test)

    """ # Generate the plot
    plt.figure()    #create a new figure
    plt.plot(df.index[len(train_index): (len(train_index)+len(test_index))], y_test, label='Actual', linestyle='-')
    plt.plot(df.index[len(train_index): (len(train_index)+len(test_index))], predictions, label='Predicted', linestyle='-')
    plt.title('Stock Market Prediction - LSTM')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.legend()
    plt.savefig('static/images/lstm.png')"""

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(df.index[len(train_index): (len(train_index)+len(test_index))], y_test, label='Actual', linestyle='-')
    ax.plot(df.index[len(train_index): (len(train_index)+len(test_index))], predictions, label='Predicted', linestyle='-')
    ax.set_title('Stock Market Prediction - LSTM')
    ax.set_xlabel('Date')
    ax.set_ylabel('Close Price')
    ax.legend()

    # Convert matplotlib figure to plotly
    plotly_fig = tls.mpl_to_plotly(fig)
    # Display plotly figure
    #iplot(plotly_fig)
    # Save plotly figure as an HTML file
    #pio.write_html(plotly_fig, file='output.html', auto_open=True)
    pio.write_html(plotly_fig, file="static/plots/lstm_plot.html")

    
    
def train_linear_regression_model(X_train, X_test, y_train, y_test,df,train_index,test_index):
    # Build the linear regression model
    model1 = Sequential()
    model1.add(Dense(1, input_dim=X_train.shape[2]))

    # Compile the model
    model1.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

    # Reshape input data
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[2])
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[2])

    # Train the model
    model1.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test), verbose=1)

    # Make predictions on the test set
    predictions1 = model1.predict(X_test)

    """ # Generate the plot
    plt.figure()    #create a new figure
    plt.plot(newdf.index[len(train_index): (len(train_index)+len(test_index))], y_test, label='Actual', linestyle='-')
    plt.plot(newdf.index[len(train_index): (len(train_index)+len(test_index))], predictions1, label='Predicted', linestyle='-')
    plt.title('Stock Market Prediction - Linear Regression')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.legend()
    plt.savefig('static/images/linearg.png')"""

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(df.index[len(train_index): (len(train_index)+len(test_index))], y_test, label='Actual', linestyle='-')
    ax.plot(df.index[len(train_index): (len(train_index)+len(test_index))], predictions1, label='Predicted', linestyle='-')
    ax.set_title('Stock Market Prediction - Linear Regression')
    ax.set_xlabel('Date')
    ax.set_ylabel('Close Price')
    ax.legend()

    # Convert matplotlib figure to plotly
    plotly_fig = tls.mpl_to_plotly(fig)
    # Display plotly figure
    #iplot(plotly_fig)
    # Save plotly figure as an HTML file
    #pio.write_html(plotly_fig, file='output.html', auto_open=True)
    pio.write_html(plotly_fig, file="static/plots/linear_plot.html")