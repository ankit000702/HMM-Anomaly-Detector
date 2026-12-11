# HMM Machine Sensor Anomaly Detector — Public Web App

An interactive Streamlit dashboard for a Gaussian Hidden Markov Model anomaly
detection assignment. It trains on simulated normal sensor readings and detects
unusual patterns in a simulated test stream.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy publicly with Render

1. Create a GitHub repository and upload all files in this folder.
2. Sign in to Render and choose **New → Web Service**.
3. Connect the GitHub repository.
4. Render can use the included `render.yaml`; otherwise set:
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. Deploy. Render will provide a public `onrender.com` URL after the build succeeds.

The free hosting plan may spin down when idle; the first visit after inactivity
can take a little time to start.

## Project contents

- `app.py`: interactive Streamlit application.
- `dataset/normal_training_data.csv`: normal training observations.
- `dataset/machine_sensor_test_data.csv`: test observations and simulated labels.
- `requirements.txt`: Python dependencies.
- `render.yaml`: Render deployment configuration.

## Important
The sensor data is simulated for an academic demonstration. Do not present it as
real industrial sensor data or use this model as a production safety system.
