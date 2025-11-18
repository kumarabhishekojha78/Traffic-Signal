# Traffic Signal Planner (Image-based input)
This enhanced project adds an image-based arm detection module (OpenCV) and updates the Streamlit UI
to prompt the user for traffic parameters for each detected arm.

## Requirements
- Python 3.8+
- pip install -r requirements.txt
- To enable detection, install OpenCV: pip install opencv-python

## Run
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install opencv-python
streamlit run app.py

## Notes
- Detection is heuristic: it uses Hough transform to find dominant road lines and clusters them.
- If OpenCV is not installed, the app will still run and you can add arms manually.
"# Traffic-Signal" 
