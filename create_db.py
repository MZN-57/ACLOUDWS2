from app.db.database import Base, engine
from app.model.file import File

Base.metadata.create_all(bind = engine)

print("Database Created!")