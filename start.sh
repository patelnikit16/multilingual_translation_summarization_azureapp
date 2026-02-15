#!/bin/bash

# Start the ping script in the background
python3 keep_alive_ping.py &

# Start the Streamlit app
streamlit run app.py --server.port=8503
