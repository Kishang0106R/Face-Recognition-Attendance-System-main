import cv2, os, numpy as np, pandas as pd
from datetime import datetime, time as dt_time
import streamlit as st, time as t

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "dataset")
trainer_path = os.path.join(BASE_DIR, "trainer.yml")
attendance_dir = os.path.join(BASE_DIR, "Attendance")
students_file = os.path.join(BASE_DIR, "students.csv")
timetable_file = os.path.join(BASE_DIR, "timetable.csv")

os.makedirs(dataset_path, exist_ok=True)
os.makedirs(attendance_dir, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

if os.path.exists(students_file):
    try:
        df = pd.read_csv(students_file)
        df.drop(columns=[c for c in ["AdmissionYear","PassingYear","Admission Year","Passing Year"] if c in df.columns], inplace=True)
        df.to_csv(students_file, index=False)
    except: pass

def reg_student(name, roll, cls, mobile):
    cols = ["ID", "Name", "Roll", "Class", "Mobile"]
    df = pd.read_csv(students_file) if os.path.exists(students_file) else pd.DataFrame(columns=cols)
    next_id = int(df["ID"].max()) + 1 if not df.empty else 1
    df = pd.concat([df, pd.DataFrame([{"ID": next_id, "Name": name, "Roll": roll, "Class": cls, "Mobile": mobile}])], ignore_index=True)[cols]
    df.to_csv(students_file, index=False)
    return next_id

def cap_faces(sid, name, num=2):
    cap = cv2.VideoCapture(0)
    count = 0
    st.info(f"Capturing... Press 'q'. Up to {num} images.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        for (x,y,w,h) in faces:
            count += 1
            cv2.imwrite(f"{dataset_path}/{name}_{sid}_{count}.jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
            cv2.putText(frame, f"{count}/{num}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            t.sleep(0.2)
        cv2.imshow('Cap', frame)
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= num: break
    cap.release()
    cv2.destroyAllWindows()
    st.success(f"Captured {count} for {name}")

def train():
    faces, ids = [], []
    for f in os.listdir(dataset_path):
        path = os.path.join(dataset_path, f)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        try: id = int(f.split("_")[1])
        except: continue
        faces.append(img)
        ids.append(id)
    if not faces: st.warning("No data."); return
    recognizer.train(faces, np.array(ids))
    recognizer.save(trainer_path)
    st.success("Trained!")

def mark_att(sid, subj):
    date = datetime.now().strftime("%Y-%m-%d")
    file = os.path.join(attendance_dir, f"attendance_{date}.csv")
    students_df = pd.read_csv(students_file)
    info = students_df[students_df["ID"] == sid].iloc[0]
    att_df = pd.read_csv(file) if os.path.exists(file) else students_df[["ID", "Name"]].copy()
    if subj not in att_df.columns: att_df[subj] = 'A'
    if sid not in att_df["ID"].values:
        att_df = pd.concat([att_df, pd.DataFrame([{"ID": sid, "Name": info["Name"]}])], ignore_index=True).fillna('A')
    if att_df.loc[att_df["ID"] == sid, subj].values[0] == 'P': st.info(f"Already marked for {info['Name']}"); return
    att_df.loc[att_df["ID"] == sid, subj] = 'P'
    att_df.to_csv(file, index=False)
    st.success(f"Marked {info['Name']} in {subj}")

def rec_faces(subj):
    if not os.path.exists(trainer_path): st.warning("Model not trained."); return
    recognizer.read(trainer_path)
    cap = cv2.VideoCapture(0)
    st.info("Recognition... 10s.")
    marked = False
    start = t.time()
    while True:
        elapsed = t.time() - start
        if elapsed > 10: st.error("Time out."); break
        ret, frame = cap.read()
        if not ret: break
        if marked: t.sleep(2); break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        cv2.putText(frame, f"Left: {int(10 - elapsed)}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        for (x,y,w,h) in faces:
            id_pred, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 80:
                mark_att(id_pred, subj)
                name_df = pd.read_csv(students_file)
                display = name_df[name_df["ID"] == id_pred].iloc[0]["Name"] if not name_df[name_df["ID"] == id_pred].empty else "Unknown"
                cv2.putText(frame, display, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                marked = True
            else:
                cv2.putText(frame, "DENIED", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                cv2.putText(frame, "Proxy?", (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,0,255), 2)
        cv2.imshow('Rec', frame)
        if cv2.waitKey(1) == ord('q'): break
    cap.release()
    cv2.destroyAllWindows()

PERIODS = {1: {"name": "Period1 (09:00-10:00)", "start": dt_time(9, 0), "end": dt_time(10, 0)}, 2: {"name": "Period2 (10:00-11:00)", "start": dt_time(10, 0), "end": dt_time(11, 0)}, 3: {"name": "Period3 (11:00-12:00)", "start": dt_time(11, 0), "end": dt_time(12, 0)}, 4: {"name": "Period4 (13:00-14:00)", "start": dt_time(13, 0), "end": dt_time(14, 0)}, 5: {"name": "Period5 (14:00-15:00)", "start": dt_time(14, 0), "end": dt_time(15, 0)}, 6: {"name": "Period6 (15:00-16:00)", "start": dt_time(15, 0), "end": dt_time(16, 0)}, 7: {"name": "Period7 (16:00-17:00)", "start": dt_time(16, 0), "end": dt_time(17, 0)}}

def ensure_tt():
    if os.path.exists(timetable_file): return
    days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    classes = ["ClassA"]
    if os.path.exists(students_file):
        try: df = pd.read_csv(students_file); classes = sorted(df["Class"].dropna().unique().tolist()) or classes
        except: pass
    periods = [f"Period{i}" for i in range(1,8)]
    rows = [{"Day": d, "Class": cls, **{p: "" for p in periods}} for cls in classes for d in days]
    pd.DataFrame(rows).to_csv(timetable_file, index=False)

def get_subj(cls, day, p):
    if not os.path.exists(timetable_file): return None
    try:
        tt = pd.read_csv(timetable_file)
        row = tt[(tt["Class"] == cls) & (tt["Day"] == day)]
        if row.empty: return None
        subj = row.iloc[0].get(f"Period{p}", "")
        return str(subj).strip() if pd.notna(subj) and str(subj).strip() else None
    except: return None

def get_curr_info():
    try:
        now = datetime.now()
        ct = now.time()
        cd = now.strftime("%A")
        if not os.path.exists(timetable_file): st.error("No timetable!"); return None, None
        df = pd.read_csv(timetable_file)
        for p, info in PERIODS.items():
            if info["start"] <= ct <= info["end"]:
                ds = df[df["Day"] == cd]
                if ds.empty: st.warning(f"No schedule for {cd}"); return None, None
                try:
                    subj = ds.iloc[0][info["name"]]
                    if pd.notna(subj) and subj.strip(): return p, subj.strip()
                except: st.error(f"Column '{info['name']}' missing"); return None, None
        return None, None
    except Exception as e: st.error(f"Error: {str(e)}"); return None, None

st.title("🎓 Face Recognition Attendance System")
menu = st.sidebar.selectbox("Menu", ["Register Student", "Capture Data", "Mark Attendance", "View Attendance", "Monthly Report", "View Students"])

if menu == "Register Student":
    with st.form("reg"):
        name = st.text_input("Name")
        roll = st.text_input("Roll")
        cls = st.text_input("Class")
        mobile = st.text_input("Mobile")
        if st.form_submit_button("Register"):
            if not name.strip() or not roll.strip(): st.warning("Required fields.")
            else: st.success(f"ID: {reg_student(name.strip(), roll.strip(), cls.strip(), mobile.strip())}")

elif menu == "Capture Data":
    if os.path.exists(students_file):
        df = pd.read_csv(students_file)
        st.dataframe(df)
        sid = st.number_input("ID", min_value=1, step=1)
        name = df[df["ID"] == sid]["Name"].values
        if len(name) > 0:
            if st.button("Capture & Train"):
                cap_faces(int(sid), name[0], 2)
                train()
        else: st.warning("Invalid ID.")
    else: st.warning("No students.")

elif menu == "Mark Attendance":
    p_num, subj = get_curr_info()
    if p_num and subj:
        st.success(f"Current: {subj}")
        st.info(f"Period {p_num}: {PERIODS[p_num]['start'].strftime('%I:%M %p')} - {PERIODS[p_num]['end'].strftime('%I:%M %p')}")
        if st.button("Start"): rec_faces(subj)
    else:
        st.warning("No class.")
        subj = st.text_input("Subject:")
        if st.button("Manual") and subj: rec_faces(subj)

elif menu == "View Attendance":
    files = [f for f in os.listdir(attendance_dir) if f.endswith('.csv')]
    if files:
        sorted_files = sorted(files, key=lambda x: x.split('_')[1], reverse=True)
        sel = st.selectbox("Date", sorted_files)
        df = pd.read_csv(os.path.join(attendance_dir, sel))
        st.dataframe(df)
        st.download_button("Download", df.to_csv(index=False).encode('utf-8'), file_name=sel, mime="text/csv")
    else: st.warning("No attendance.")

elif menu == "Monthly Report":
    years = list(range(datetime.now().year - 5, datetime.now().year + 1))
    months = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    col1, col2 = st.columns(2)
    with col1: y = st.selectbox("Year", years, index=len(years)-1)
    with col2: m = st.selectbox("Month", list(months.keys()), format_func=lambda x: months[x], index=datetime.now().month-1)
    if st.button("Generate"):
        ms = f"{y}-{m:02d}"
        if not os.path.exists(students_file): st.error("No students.")
        else:
            s_df = pd.read_csv(students_file)[["ID", "Name"]]
            mr = s_df.copy()
            rel_files = [f for f in os.listdir(attendance_dir) if f.startswith(f"attendance_{ms}")]
            if not rel_files: st.warning(f"No records for {months[m]} {y}.")
            else:
                for f in sorted(rel_files):
                    d = f.split('_')[1].split('.')[0]
                    d_df = pd.read_csv(os.path.join(attendance_dir, f))
                    d_df['Status'] = d_df.iloc[:, 2:].apply(lambda row: 'P' if 'P' in row.values else 'A', axis=1)
                    rc = d_df[['ID', 'Status']].rename(columns={'Status': d})
                    mr = pd.merge(mr, rc, on='ID', how='left').fillna('A')
                st.dataframe(mr)
                st.download_button("Download", mr.to_csv(index=False).encode('utf-8'), file_name=f"monthly_{ms}.csv", mime="text/csv")

elif menu == "View Students":
    if os.path.exists(students_file):
        df = pd.read_csv(students_file)
        st.dataframe(df)
        st.download_button("Download", df.to_csv(index=False).encode('utf-8'), file_name="students.csv", mime="text/csv")
    else: st.warning("No students.")
