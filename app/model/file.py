from sqlalchemy import Column, String
from app.db.database import Base

class File(Base):
    __tablename__ = "files"

    file_id = Column(String, primary_key = True , index = True)
    file_path = Column(String)