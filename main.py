from openai import OpenAI
from dotenv import load_dotenv
import os
from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import json
from datetime import datetime

# SQLAlchemy imports
from sqlalchemy import create_engine, Column, Integer, String, DateTime, ForeignKey, Text, Boolean, func, inspect
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, Session

# Load environment variables
load_dotenv(".env")

# Database setup
DB_FILE = "./chatapp.db"
SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_FILE}"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database models
class ConversationDB(Base):
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, default="New Conversation")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    messages = relationship("MessageDB", back_populates="conversation", cascade="all, delete-orphan")

class MessageDB(Base):
    __tablename__ = "messages"
    
    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"))
    role = Column(String, index=True)
    content = Column(Text)
    reasoning_content = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    conversation = relationship("ConversationDB", back_populates="messages")

# Create tables only if they don't exist
def create_tables_if_not_exist():
    # Check if database exists
    db_exists = os.path.isfile(DB_FILE)
    
    # If database exists, check if tables exist
    if db_exists:
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        if "conversations" in tables and "messages" in tables:
            print("Database and tables already exist - using existing database")
            return
    
    print("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    print("Tables created successfully")

# Initialize database
create_tables_if_not_exist()

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Initialize FastAPI app
app = FastAPI(title="DeepSeek Reasoner API", description="API for interacting with DeepSeek Reasoner")

# Initialize OpenAI client with DeepSeek configuration
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

# Define request and response models
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    model: str = "deepseek-reasoner"
    stream: bool = True
    conversation_id: Optional[int] = None

class ChatResponse(BaseModel):
    reasoning_content: str
    content: str
    conversation_id: int
    message_id: int

class ConversationResponse(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime

class MessageResponse(BaseModel):
    id: int
    conversation_id: int
    role: str
    content: str
    reasoning_content: Optional[str]
    created_at: datetime

@app.get("/")
def read_root():
    return {"status": "ok", "message": "DeepSeek Reasoner API is running"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    try:
        # Get or create conversation
        conversation = None
        if request.conversation_id:
            conversation = db.query(ConversationDB).filter(ConversationDB.id == request.conversation_id).first()
            if not conversation:
                raise HTTPException(status_code=404, detail="Conversation not found")
        else:
            conversation = ConversationDB(
                title = " ".join(request.messages[0].content.split(" ")[:10])
            )
            db.add(conversation)
            db.commit()
            db.refresh(conversation)
        
        # Store the conversation ID to use in the stream
        conversation_id = conversation.id
        
        # Convert Pydantic models to dict for the OpenAI client
        messages_dict = [message.model_dump() for message in request.messages]
        
        # Save user message to database
        for message in request.messages:
            if message.role == "user":
                db_message = MessageDB(
                    conversation_id=conversation_id,
                    role=message.role,
                    content=message.content
                )
                db.add(db_message)
                db.commit()
        
        # Create response from DeepSeek API
        response = client.chat.completions.create(
            model=request.model,
            messages=messages_dict,
            stream=request.stream
        )
        
        if not request.stream:
            # For non-streaming responses
            reasoning_content = response.choices[0].reasoning_content if hasattr(response.choices[0], 'reasoning_content') else ""
            content = response.choices[0].message.content
            
            # Save assistant response to database
            db_message = MessageDB(
                conversation_id=conversation_id,
                role="assistant",
                content=content,
                reasoning_content=reasoning_content
            )
            db.add(db_message)
            db.commit()
            db.refresh(db_message)
            
            return ChatResponse(
                reasoning_content=reasoning_content, 
                content=content,
                conversation_id=conversation_id,
                message_id=db_message.id
            )
        
        # For streaming responses
        def generate_stream():
            reasoning_content = ""
            content = ""
            
            for chunk in response:
                if chunk.choices[0].delta.reasoning_content:
                    reasoning_content += chunk.choices[0].delta.reasoning_content
                    # Stream chunk with type indicator
                    yield f"data: {json.dumps({'type': 'reasoning', 'content': chunk.choices[0].delta.reasoning_content})}\n\n"
                elif chunk.choices[0].delta.content:
                    content += chunk.choices[0].delta.content
                    # Stream chunk with type indicator
                    yield f"data: {json.dumps({'type': 'content', 'content': chunk.choices[0].delta.content})}\n\n"
            
            # Create a new database session for the generator
            with SessionLocal() as db_session:
                # Save complete response to database
                db_message = MessageDB(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=content,
                    reasoning_content=reasoning_content
                )
                db_session.add(db_message)
                db_session.commit()
                db_session.refresh(db_message)
                
                # Send final complete response
                yield f"data: {json.dumps({
                    'type': 'complete', 
                    'reasoning_content': reasoning_content, 
                    'content': content,
                    'conversation_id': conversation_id,
                    'message_id': db_message.id
                })}\n\n"
        
        return StreamingResponse(generate_stream(), media_type="text/event-stream")
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversations", response_model=List[ConversationResponse])
def get_conversations(db: Session = Depends(get_db)):
    conversations = db.query(ConversationDB).order_by(ConversationDB.updated_at.desc()).all()
    return conversations

@app.get("/conversations/{conversation_id}", response_model=List[MessageResponse])
def get_conversation_messages(conversation_id: int, db: Session = Depends(get_db)):
    messages = db.query(MessageDB).filter(MessageDB.conversation_id == conversation_id).order_by(MessageDB.created_at).all()
    if not messages:
        raise HTTPException(status_code=404, detail="Conversation not found or has no messages")
    return messages

@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: int, db: Session = Depends(get_db)):
    conversation = db.query(ConversationDB).filter(ConversationDB.id == conversation_id).first()
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.delete(conversation)
    db.commit()
    return {"status": "success", "message": f"Conversation {conversation_id} deleted"}

# Run with: uvicorn main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


