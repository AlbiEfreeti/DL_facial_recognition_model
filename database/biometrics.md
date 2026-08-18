#Face Recognition Project - BIOMETRICS

last edit 8/18/2026 19:13

##Database Summary

Biometric Data is saved using the R key when activating the camera and detection algorithm. The data is being stored in a classic sqlite database and translated into embeddings, numerical data only. The binary file (not visual) biometrics.db contains the data stored with each execution for later comparison etc. 

exit appliaction pressing q key.
save biometric data pressing r key.

activate venv in cmd: venv\Scripts\activate.bat   
create venv after cloning project: py -m venv venv  

execute all packages using: pyhton -m recognition.main

##Technologies used

Python
sqlite3, lightweight local database
numpy
ArcFace/InsightFace recognition model

##Structure

ArcFace converts detected face into 512-dimensional embedding vector, stored as binary data in biometrics.db with BLOB in sqlite. The table contains person id, name, embedding, timestamp. 


NEW: using python packages with __init__.py to facilitate file recognition
Run inidivual main.py with: py -m recognition.main