import sqlite3
import numpy as np
from datetime import datetime

class FaceDatabase:

    def __init__(self, database_path="data/faces.db"):
        self.database_path = database_path
        self.connection = sqlite3.connect(self.database_path)
        self.create_table()

    def create_table(self):
        query = """
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            embedding BLOB NOT NULL,
            created_at TEXT NOT NULL
        )
        """    
        self.connection.execute(query)
        self.connection.commit()

    def add_face(self, name, embedding):

        embedding = np.asarray(embedding, dtype=np.float32)
        embedding_blob = embedding.tobytes()
        created_at = datetime.now().isoformat()

        query = """
        INSERT INTO faces (name, embedding, created_at)
        VALUES (?,?,?)
        """

        self.connection.execute(
            query,
            (name, embedding_blob, created_at)
        )

        self.connection.commit()

    def get_all_faces(self):

        query = """
        SELECT id, name, embedding
        FROM faces
        """

        cursor = self.connection.execute(query)

        faces = []

        for face_id, name, embedding_blob in cursor.fetchall():

            embedding = np.frombuffer(
                embedding_blob,
                dtype=np.float32
            )   

            faces.append({
                "id": face_id,
                "name": name,
                "embedding": embedding
            })

            return faces

        def close(self):

            self.connection.close()
