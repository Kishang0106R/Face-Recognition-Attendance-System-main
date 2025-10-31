# Face Recognition Attendance System

A Streamlit-based application that uses face recognition technology to automate attendance marking for educational institutions. The system captures student faces, trains a model, and recognizes students during class periods to mark attendance automatically.

## Features

- **Student Registration**: Register new students with details like name, roll number, class, and mobile.
- **Face Data Capture**: Capture and store face images for training the recognition model.
- **Model Training**: Train the face recognition model using captured images.
- **Automatic Attendance Marking**: Recognize faces during scheduled class periods and mark attendance.
- **Manual Attendance Marking**: Option to mark attendance manually for any subject.
- **Attendance Viewing**: View daily attendance records with download options.
- **Monthly Reports**: Generate and download monthly attendance summaries.
- **Timetable Integration**: Integrates with a CSV-based timetable to determine current subjects and periods.
- **Student Management**: View and manage registered students.

## Requirements

- Python 3.7+
- OpenCV (opencv-python)
- Streamlit
- NumPy
- Pandas

## Installation

1. Clone or download the repository.
2. Install the required dependencies:
   ```
   pip install opencv-python streamlit numpy pandas
   ```
3. Ensure you have a webcam connected for face capture and recognition.

## Usage

1. Run the application:
   ```
   streamlit run app.py
   ```
2. Open the provided URL in your browser (usually http://localhost:8501).

### Menus

- **Register Student**: Enter student details to register them in the system.
- **Capture Data**: Select a student ID to capture face images and train the model.
- **Mark Attendance**: Automatically detects the current period and subject from the timetable and starts face recognition to mark attendance. Alternatively, enter a subject manually.
- **View Attendance**: Select a date to view attendance records and download as CSV.
- **Monthly Report**: Select year and month to generate a monthly attendance summary and download.
- **View Students**: View all registered students and download the list as CSV.

### File Structure

- `app.py`: Main application file.
- `dataset/`: Directory for storing captured face images.
- `Attendance/`: Directory for storing daily attendance CSV files.
- `trainer.yml`: Trained face recognition model file.
- `students.csv`: CSV file containing student details.
- `timetable.csv`: CSV file containing class timetable.

### Timetable Setup

The system uses a `timetable.csv` file to determine subjects for each period. If the file doesn't exist, it will be created with default structure. Edit the CSV to set subjects for each day and class.

### Notes

- Face recognition accuracy depends on lighting, angle, and image quality.
- The system uses LBPH (Local Binary Patterns Histograms) for face recognition.
- Attendance is marked as 'P' (Present) or 'A' (Absent).
- Ensure the webcam is accessible and not blocked by other applications.

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve the system.

## License

This project is open-source. Please check the license file for details.
