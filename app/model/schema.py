from pydantic import BaseModel
from typing import List

class ResumeResponse(BaseModel):
    name : str
    skills : List[str]
    experience : str

