import os
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging


from docling.document_converter import DocumentConverter
import google.generativeai as genai
from nats.aio.client import Client as NATS
from nats.js.api import StreamConfig, RetentionPolicy
import fastavro
from pydantic import BaseModel, Field
import redis.asyncio as redis
from redis.asyncio import Redis
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


# MODELS - Common Information Model (CIM)

class Transaction(BaseModel):
    transaction_id: str
    date: str = ""  # Allow empty string as default
    description: str = "N/A"  # Default for missing descriptions
    amount: float = 0.0  # Default for missing amounts
    type: str = "debit"  # Default type
    balance_after: Optional[float] = None

class Account(BaseModel):
    account_number: str
    account_holder: str
    bank_name: str

class StatementPeriod(BaseModel):
    start_date: str
    end_date: str

class Balances(BaseModel):
    opening_balance: float
    closing_balance: float
    currency: str = "NGN"

class ProcessingMetadata(BaseModel):
    extractor: str = "docling"
    refiner: str = "gemini-2.0-flash"
    processing_chunks: int
    ingestion_timestamp: str

class BankStatementCIM(BaseModel):
    document_id: str
    document_type: str = "bank_statement"
    source_system: str = "docetl"
    ingestion_timestamp: str
    account: Account
    statement_period: StatementPeriod
    balances: Balances
    transactions: List[Transaction]
    metadata: ProcessingMetadata

# =========================================================================
# STAGE 1: DOCLING EXTRACTION

class DoclingExtractor:
    """Extract unstructured data from PDFs and other documents using Docling"""
    
    def __init__(self):
        # Configure Docling with more robust settings
        try:
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import PdfFormatOption
            
            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = True  # Enable OCR for scanned PDFs
            pipeline_options.do_table_structure = True  # Better table handling
            
            self.converter = DocumentConverter(
                format_options={
                    "pdf": PdfFormatOption(pipeline_options=pipeline_options)
                }
            )
            logger.info("DoclingExtractor initialized with OCR and table structure")
        except Exception as e:
            # Fallback to basic converter if advanced options fail
            logger.warning(f"Could not initialize advanced Docling options: {e}")
            self.converter = DocumentConverter()
            logger.info("DoclingExtractor initialized with basic settings")
    
    def extract_from_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Extract text and structure from PDF"""
        try:
            logger.info(f"Extracting from PDF: {pdf_path}")
            
            # Convert PDF using Docling
            result = self.converter.convert(pdf_path)
            
            # Get the converted document
            doc = result.document
            
            # Try different export methods based on Docling version
            try:
                # Newer version - prefer markdown for better structure
                raw_text = doc.export_to_markdown()
                logger.info("Using markdown export")
            except AttributeError:
                try:
                    # Alternative method
                    raw_text = doc.export_to_text()
                    logger.info("Using text export")
                except AttributeError:
                    # Fallback: convert to string
                    raw_text = str(doc)
                    logger.info("Using string conversion")
            
            try:
                document_data = doc.export_to_dict()
            except AttributeError:
                # Fallback: use basic dict
                document_data = {"text": raw_text}
            
            extracted_data = {
                "raw_text": raw_text,
                "document_data": document_data,
                "metadata": {
                    "extractor": "docling",
                    "timestamp": datetime.now().isoformat(),
                    "file_path": pdf_path
                },
                "source_type": "pdf"  # Added to help downstream processing
            }
            
            logger.info(f"Successfully extracted {len(raw_text)} characters from PDF")
            logger.debug(f"First 500 chars: {raw_text[:500]}")
            
            return extracted_data
            
        except Exception as e:
            logger.error(f"Docling extraction failed: {e}")
            # Fallback: try to read as text
            try:
                import PyPDF2
                logger.warning("Falling back to PyPDF2 extraction")
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text = ""
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                    
                    return {
                        "raw_text": text,
                        "document_data": {"text": text},
                        "metadata": {
                            "extractor": "pypdf2_fallback",
                            "timestamp": datetime.now().isoformat(),
                            "file_path": pdf_path
                        },
                        "source_type": "pdf"
                    }
            except Exception as fallback_error:
                logger.error(f"Fallback extraction also failed: {fallback_error}")
                raise Exception(f"All extraction methods failed. Original error: {e}, Fallback error: {fallback_error}")
    
    def extract_from_json(self, json_path: str) -> Dict[str, Any]:
        """Extract data from JSON files"""
        try:
            logger.info(f"Extracting from JSON: {json_path}")
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            return {
                "raw_text": json.dumps(data, indent=2),
                "document_data": data,
                "metadata": {
                    "extractor": "json_parser",
                    "timestamp": datetime.now().isoformat(),
                    "file_path": json_path
                },
                "source_type": "json"
            }
        except Exception as e:
            logger.error(f"JSON extraction failed: {e}")
            raise

# ============================================================================
# STAGE 2:  CHUNKING


class SmartChunker:
    """Intelligently chunk data based on content type and size"""
    
    def __init__(self, chunk_size: int = 4000):
        """
        Initialize chunker
        Args:
            chunk_size: Character limit per chunk (not transaction count)
        """
        self.chunk_size = chunk_size
        logger.info(f"SmartChunker initialized with chunk_size={chunk_size} characters")
    
    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chunk raw text into manageable pieces for Gemini processing
        This is for PDF/unstructured text that needs to be parsed
        """
        # Remove excessive whitespace but preserve structure
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for line in lines:
            line_length = len(line)
            
            # If adding this line exceeds chunk size, create new chunk
            if current_length + line_length > self.chunk_size and current_chunk:
                chunks.append({
                    "chunk_id": len(chunks) + 1,
                    "content": '\n'.join(current_chunk),
                    "metadata": metadata,
                    "type": "unstructured_text"
                })
                current_chunk = []
                current_length = 0
            
            current_chunk.append(line)
            current_length += line_length + 1  # +1 for newline
        
        # Add remaining content
        if current_chunk:
            chunks.append({
                "chunk_id": len(chunks) + 1,
                "content": '\n'.join(current_chunk),
                "metadata": metadata,
                "type": "unstructured_text"
            })
        
        logger.info(f"Created {len(chunks)} text chunks from {len(text)} characters")
        return chunks
    
    def chunk_structured_data(self, data: Dict[str, Any], metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chunk already structured JSON data (for JSON input files)
        """
        transactions = data.get('transactions', [])
        
        if not transactions:
            logger.warning("No transactions found in structured data")
            return [{
                "chunk_id": 1,
                "content": data,
                "metadata": metadata,
                "type": "structured_data"
            }]
        
        # For structured data, chunk by transaction count (50 transactions per chunk)
        transaction_chunk_size = 50
        chunks = []
        
        for i in range(0, len(transactions), transaction_chunk_size):
            chunk = {
                "chunk_id": (i // transaction_chunk_size) + 1,
                "transactions": transactions[i:i + transaction_chunk_size],
                "metadata": {
                    "account_number": data.get('account_number'),
                    "account_holder": data.get('account_holder'),
                    "bank_name": data.get('bank_name'),
                    "statement_period_start": data.get('statement_period_start'),
                    "statement_period_end": data.get('statement_period_end'),
                    "opening_balance": data.get('opening_balance'),
                    "closing_balance": data.get('closing_balance'),
                    "currency": data.get('currency', 'NGN')
                },
                "type": "structured_data"
            }
            chunks.append(chunk)
        
        logger.info(f"Created {len(chunks)} structured chunks from {len(transactions)} transactions")
        return chunks
    
    def chunk_data(self, extracted_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Main chunking method - routes to appropriate chunking strategy
        """
        try:
            source_type = extracted_data.get('source_type', 'unknown')
            metadata = extracted_data.get('metadata', {})
            
            # If it's JSON with structured data, chunk by transactions
            if source_type == 'json':
                data = extracted_data.get('document_data', {})
                return self.chunk_structured_data(data, metadata)
            
            # If it's PDF/unstructured, chunk by text size
            elif source_type == 'pdf':
                raw_text = extracted_data.get('raw_text', '')
                
                if not raw_text or len(raw_text.strip()) < 100:
                    raise ValueError(f"Extracted text is too short ({len(raw_text)} chars). Extraction may have failed.")
                
                return self.chunk_text(raw_text, metadata)
            
            else:
                # Fallback: try to handle as text
                logger.warning(f"Unknown source type: {source_type}, treating as text")
                raw_text = extracted_data.get('raw_text', '')
                return self.chunk_text(raw_text, metadata)
                
        except Exception as e:
            logger.error(f"Chunking failed: {e}")
            raise

# ============================================================================
# STAGE 3: GEMINI REFINEMENT


class GeminiRefiner:
    """Refine unstructured data into structured format using Gemini"""
    
    def __init__(self, api_key: Optional[str] = None):
        api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        logger.info("GeminiRefiner initialized with gemini-2.0-flash-exp")
    
    async def refine_unstructured_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Refine unstructured text chunk (from PDF) into structured format
        """
        
        prompt = f"""You are a bank statement data extraction AI. Extract ALL transaction data from the following bank statement text.

CRITICAL INSTRUCTIONS:
1. Extract EVERY transaction you find
2. Return ONLY valid JSON, no markdown, no explanations, no preamble
3. NEVER use null values - use empty string "" for missing text fields, 0.0 for missing numbers
4. If you see account info (account number, holder name, bank name), extract it
5. Parse dates into YYYY-MM-DD format (if date is unclear, use "")
6. Amounts: negative for debits/withdrawals, positive for credits/deposits
7. Extract opening/closing balances if present
8. Every transaction MUST have: date, description, amount, type

Expected JSON structure (NO NULL VALUES ALLOWED):
{{
  "account_number": "string or empty string",
  "account_holder": "string or empty string", 
  "bank_name": "string or empty string",
  "statement_period_start": "YYYY-MM-DD or empty string",
  "statement_period_end": "YYYY-MM-DD or empty string",
  "opening_balance": 0.0,
  "closing_balance": 0.0,
  "currency": "NGN",
  "transactions": [
    {{
      "date": "YYYY-MM-DD",
      "description": "transaction description (never empty)",
      "amount": -100.50,
      "type": "credit or debit",
      "balance_after": 5000.00
    }}
  ]
}}

Bank statement text:
{chunk['content']}

Extract and return JSON (NO NULL VALUES):
"""
        
        try:
            response = await asyncio.to_thread(
                self.model.generate_content,
                prompt
            )
            
            # Clean response
            text = response.text.strip()
            
            # Remove markdown code blocks
            if '```json' in text:
                text = text.split('```json')[1].split('```')[0].strip()
            elif '```' in text:
                text = text.split('```')[1].split('```')[0].strip()
            
            refined_data = json.loads(text)
            
            # Post-process: ensure no None values in transactions
            transactions = refined_data.get('transactions', [])
            for txn in transactions:
                if txn.get('description') is None:
                    txn['description'] = 'N/A'
                if txn.get('date') is None:
                    txn['date'] = ''
                if txn.get('amount') is None:
                    txn['amount'] = 0.0
                if txn.get('type') is None:
                    txn['type'] = 'debit'
            
            # Add chunk metadata
            refined_data['chunk_id'] = chunk.get('chunk_id')
            
            transaction_count = len(transactions)
            logger.info(f"Refined unstructured chunk {chunk.get('chunk_id', 'unknown')}: found {transaction_count} transactions")
            
            return refined_data
            
        except json.JSONDecodeError as e:
            logger.error(f"Gemini returned invalid JSON for chunk {chunk.get('chunk_id')}: {e}")
            logger.debug(f"Raw response: {response.text[:500]}")
            # Return empty structure rather than failing
            return {
                "chunk_id": chunk.get('chunk_id'),
                "transactions": [],
                "error": f"JSON parsing failed: {str(e)}"
            }
        except Exception as e:
            logger.error(f"Gemini refinement failed for chunk: {e}")
            return {
                "chunk_id": chunk.get('chunk_id'),
                "transactions": [],
                "error": str(e)
            }
    
    async def refine_structured_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Refine already structured chunk (from JSON) - mainly validation
        """
        logger.info(f"Processing structured chunk {chunk.get('chunk_id', 'unknown')}")
        
        # Structured data is already in good format, just validate/normalize
        return {
            "chunk_id": chunk.get('chunk_id'),
            "transactions": chunk.get('transactions', []),
            "metadata": chunk.get('metadata', {})
        }
    
    async def refine_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """Route to appropriate refinement method based on chunk type"""
        
        chunk_type = chunk.get('type', 'unstructured_text')
        
        if chunk_type == 'structured_data':
            return await self.refine_structured_chunk(chunk)
        else:
            return await self.refine_unstructured_chunk(chunk)
    
    async def refine_all_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Refine all chunks and merge results"""
        
        logger.info(f"Refining {len(chunks)} chunks with Gemini")
        
        # Process chunks concurrently (but limit concurrency to avoid rate limits)
        semaphore = asyncio.Semaphore(3)  # Max 3 concurrent requests
        
        async def refine_with_semaphore(chunk):
            async with semaphore:
                return await self.refine_chunk(chunk)
        
        tasks = [refine_with_semaphore(chunk) for chunk in chunks]
        refined_chunks = await asyncio.gather(*tasks)
        
        # Merge all transactions and extract metadata
        all_transactions = []
        merged_metadata = {}
        
        for chunk in refined_chunks:
            # Collect transactions
            all_transactions.extend(chunk.get('transactions', []))
            
            # Merge metadata (prefer first non-null value)
            chunk_meta = chunk.get('metadata', {})
            for key in ['account_number', 'account_holder', 'bank_name', 
                       'statement_period_start', 'statement_period_end',
                       'opening_balance', 'closing_balance', 'currency']:
                if key in chunk and chunk[key] is not None and key not in merged_metadata:
                    merged_metadata[key] = chunk[key]
                elif key in chunk_meta and chunk_meta[key] is not None and key not in merged_metadata:
                    merged_metadata[key] = chunk_meta[key]
        
        result = {
            **merged_metadata,
            "transactions": all_transactions,
            "processing_info": {
                "total_chunks": len(chunks),
                "refiner": "gemini-2.0-flash-exp",
                "timestamp": datetime.now().isoformat()
            }
        }
        
        logger.info(f"Refinement complete: {len(all_transactions)} total transactions extracted")
        return result

# ============================================================================
# STAGE 4: CIM CONVERSION

class CIMConverter:
    """Convert refined data to Common Information Model"""
    
    def _sanitize_transaction(self, txn: Dict[str, Any], idx: int, document_id: str) -> Transaction:
        """Sanitize transaction data to handle None/missing values"""
        return Transaction(
            transaction_id=f"txn_{document_id}_{idx}",
            date=txn.get('date') or '',
            description=txn.get('description') or 'N/A',
            amount=txn.get('amount') if txn.get('amount') is not None else 0.0,
            type=txn.get('type') or 'debit',
            balance_after=txn.get('balance_after')
        )
    
    def convert_to_cim(self, refined_data: Dict[str, Any]) -> BankStatementCIM:
        """Convert refined data to CIM format"""
        
        try:
            document_id = f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # Sanitize transactions
            transactions = [
                self._sanitize_transaction(txn, idx, document_id)
                for idx, txn in enumerate(refined_data.get('transactions', []))
            ]
            
            cim = BankStatementCIM(
                document_id=document_id,
                ingestion_timestamp=datetime.now().isoformat(),
                account=Account(
                    account_number=refined_data.get('account_number') or 'UNKNOWN',
                    account_holder=refined_data.get('account_holder') or 'UNKNOWN',
                    bank_name=refined_data.get('bank_name') or 'UNKNOWN'
                ),
                statement_period=StatementPeriod(
                    start_date=refined_data.get('statement_period_start') or '',
                    end_date=refined_data.get('statement_period_end') or ''
                ),
                balances=Balances(
                    opening_balance=refined_data.get('opening_balance') or 0.0,
                    closing_balance=refined_data.get('closing_balance') or 0.0,
                    currency=refined_data.get('currency') or 'NGN'
                ),
                transactions=transactions,
                metadata=ProcessingMetadata(
                    processing_chunks=refined_data.get('processing_info', {}).get('total_chunks', 1),
                    ingestion_timestamp=datetime.now().isoformat()
                )
            )
            
            logger.info(f"Converted to CIM: {cim.document_id} with {len(cim.transactions)} transactions")
            return cim
            
        except Exception as e:
            logger.error(f"CIM conversion failed: {e}")
            raise

# ============================================================================
# STAGE 5: AVRO SERIALIZATION

class AvroSerializer:
    """Serialize CIM data to Avro format"""
    
    AVRO_SCHEMA = {
        "type": "record",
        "name": "BankStatement",
        "namespace": "com.docetl.banking",
        "fields": [
            {"name": "document_id", "type": "string"},
            {"name": "document_type", "type": "string"},
            {"name": "ingestion_timestamp", "type": "string"},
            {"name": "data", "type": "string"}  # JSON string of full CIM
        ]
    }
    
    def serialize(self, cim_data: BankStatementCIM) -> bytes:
        """Serialize CIM to Avro"""
        
        try:
            record = {
                "document_id": cim_data.document_id,
                "document_type": cim_data.document_type,
                "ingestion_timestamp": cim_data.ingestion_timestamp,
                "data": cim_data.model_dump_json()
            }
            
            from io import BytesIO
            output = BytesIO()
            fastavro.writer(output, self.AVRO_SCHEMA, [record])
            
            avro_bytes = output.getvalue()
            logger.info(f"Serialized to Avro: {len(avro_bytes)} bytes")
            
            return avro_bytes
            
        except Exception as e:
            logger.error(f"Avro serialization failed: {e}")
            raise

# ============================================================================
# STAGE 6: NATS PUBLISHING

class NATSPublisher:
    """Publish events to NATS JetStream"""
    
    def __init__(self, nats_url: Optional[str] = None, nats_token: Optional[str] = None):
        self.nats_url = nats_url or os.getenv('NATS_URL', 'nats://localhost:4222')
        self.nats_token = nats_token or os.getenv('NATS_TOKEN')
        self.nc = None
        self.js = None
        logger.info(f"NATSPublisher configured for {self.nats_url}")
    
    async def connect(self):
        """Connect to NATS"""
        try:
            self.nc = NATS()
            if self.nats_token:
                await self.nc.connect(
                    servers=[self.nats_url],
                    token=self.nats_token
                )
            else:
                await self.nc.connect(servers=[self.nats_url])
            self.js = self.nc.jetstream()
            
            # Create stream if it doesn't exist
            try:
                await self.js.add_stream(
                    name="BANK_STATEMENTS",
                    subjects=["bank.statements.>"],
                    retention=RetentionPolicy.LIMITS
                )
            except:
                pass  # Stream already exists
            
            logger.info("Connected to NATS JetStream")
            
        except Exception as e:
            logger.error(f"NATS connection failed: {e}")
            raise
    
    async def publish(self, subject: str, data: bytes) -> Dict[str, Any]:
        """Publish message to NATS"""
        
        try:
            ack = await self.js.publish(subject, data)
            
            result = {
                "subject": subject,
                "stream": ack.stream,
                "sequence": ack.seq,
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"Published to NATS: {subject} (seq: {ack.seq})")
            return result
            
        except Exception as e:
            logger.error(f"NATS publish failed: {e}")
            raise
    
    async def close(self):
        """Close NATS connection"""
        if self.nc:
            await self.nc.close()



# ============================================================================
#  REDIS STORAGE & NOTIFICATION
# ============================================================================

class RedisStorage:
    """Store transformed data in Redis and publish notifications"""
    
    def __init__(
        self, 
        redis_url: Optional[str] = None,
        db: int = 0,
        ttl_seconds: int = 86400 * 30
    ):
        """
        Initialize Redis storage
        Args:
            redis_url: Redis connection URL
            db: Redis database number
            ttl_seconds: Time-to-live for stored documents (default 30 days)
        """
        self.redis_url = redis_url or os.getenv('REDIS_URL', 'redis://localhost:6379')
        self.db = db
        self.ttl_seconds = ttl_seconds
        self.redis_client: Optional[Redis] = None
        logger.info(f"RedisStorage configured for {redis_url}")
    
    async def connect(self):
        """Connect to Redis"""
        try:
            self.redis_client = await redis.from_url(
                self.redis_url,
                db=self.db,
                decode_responses=False,  # We'll handle encoding ourselves
                encoding="utf-8"
            )
            
            # Test connection
            await self.redis_client.ping()
            logger.info("Connected to Redis successfully")
            
        except Exception as e:
            logger.error(f"Redis connection failed: {e}")
            raise
    
    async def close(self):
        """Close Redis connection"""
        if self.redis_client:
            await self.redis_client.close()
            logger.info("Redis connection closed")
    
    async def store_transformed_data(
        self, 
        cim_data: BankStatementCIM,
        store_full_json: bool = True,
        store_avro: bool = True
    ) -> Dict[str, Any]:
        """
        Store transformed CIM data in Redis with multiple formats
        
        Args:
            cim_data: The CIM data to store
            store_full_json: Store complete JSON representation
            store_avro: Store Avro serialized format
            
        Returns:
            Dict with storage metadata
        """
        try:
            document_id = cim_data.document_id
            
            # Create Redis keys
            json_key = f"bank:statement:{document_id}:json"
            avro_key = f"bank:statement:{document_id}:avro"
            metadata_key = f"bank:statement:{document_id}:metadata"
            index_key = f"bank:statements:index"
            
            # Prepare metadata for quick queries
            metadata = {
                "document_id": document_id,
                "account_number": cim_data.account.account_number,
                "account_holder": cim_data.account.account_holder,
                "bank_name": cim_data.account.bank_name,
                "transaction_count": len(cim_data.transactions),
                "statement_start": cim_data.statement_period.start_date,
                "statement_end": cim_data.statement_period.end_date,
                "opening_balance": cim_data.balances.opening_balance,
                "closing_balance": cim_data.balances.closing_balance,
                "currency": cim_data.balances.currency,
                "ingestion_timestamp": cim_data.ingestion_timestamp,
                "stored_at": datetime.now().isoformat()
            }
            
            pipeline = self.redis_client.pipeline()
            
            # Store full JSON if requested
            if store_full_json:
                json_data = cim_data.model_dump_json()
                pipeline.set(json_key, json_data)
                pipeline.expire(json_key, self.ttl_seconds)
                logger.debug(f"Queued JSON storage: {json_key}")
            
            # Store Avro format if requested
            if store_avro:
                avro_serializer = AvroSerializer()
                avro_data = avro_serializer.serialize(cim_data)
                pipeline.set(avro_key, avro_data)
                pipeline.expire(avro_key, self.ttl_seconds)
                logger.debug(f"Queued Avro storage: {avro_key}")
            
            # Store metadata as hash for efficient querying
            pipeline.hset(metadata_key, mapping=metadata)
            pipeline.expire(metadata_key, self.ttl_seconds)
            
            # Add to index (sorted set by ingestion timestamp)
            timestamp_score = datetime.now().timestamp()
            pipeline.zadd(index_key, {document_id: timestamp_score})
            
            # Execute all operations atomically
            await pipeline.execute()
            
            storage_info = {
                "document_id": document_id,
                "redis_keys": {
                    "json": json_key if store_full_json else None,
                    "avro": avro_key if store_avro else None,
                    "metadata": metadata_key
                },
                "ttl_seconds": self.ttl_seconds,
                "stored_at": metadata["stored_at"]
            }
            
            logger.info(f"Stored transformed data in Redis: {document_id}")
            return storage_info
            
        except Exception as e:
            logger.error(f"Redis storage failed: {e}")
            raise
    
    async def publish_notification(
        self, 
        cim_data: BankStatementCIM,
        redis_storage_info: Dict[str, Any],
        nats_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Publish notification message about new data availability
        This creates a lightweight notification that consumers can subscribe to
        
        Args:
            cim_data: The CIM data that was stored
            redis_storage_info: Info about where data is stored in Redis
            nats_info: Info about NATS publication
            
        Returns:
            Dict with publication metadata
        """
        try:
            notification_channel = "bank:statements:notifications"
            
            # Create lightweight notification message
            notification = {
                "event_type": "statement_processed",
                "document_id": cim_data.document_id,
                "timestamp": datetime.now().isoformat(),
                "account_info": {
                    "account_number": cim_data.account.account_number,
                    "bank_name": cim_data.account.bank_name,
                },
                "summary": {
                    "transaction_count": len(cim_data.transactions),
                    "statement_period": {
                        "start": cim_data.statement_period.start_date,
                        "end": cim_data.statement_period.end_date
                    },
                    "balances": {
                        "opening": cim_data.balances.opening_balance,
                        "closing": cim_data.balances.closing_balance,
                        "currency": cim_data.balances.currency
                    }
                },
                "storage": {
                    "redis": redis_storage_info,
                    "nats": {
                        "subject": nats_info["subject"],
                        "sequence": nats_info["sequence"]
                    }
                },
                "retrieval_info": {
                    "json_key": redis_storage_info["redis_keys"]["json"],
                    "avro_key": redis_storage_info["redis_keys"]["avro"],
                    "metadata_key": redis_storage_info["redis_keys"]["metadata"]
                }
            }
            
            # Publish to Redis Pub/Sub channel
            notification_json = json.dumps(notification)
            subscribers_count = await self.redis_client.publish(
                notification_channel, 
                notification_json
            )
            
            result = {
                "channel": notification_channel,
                "document_id": cim_data.document_id,
                "subscribers_notified": subscribers_count,
                "notification_size_bytes": len(notification_json),
                "published_at": notification["timestamp"]
            }
            
            logger.info(
                f"Published notification to Redis channel '{notification_channel}': "
                f"{cim_data.document_id} ({subscribers_count} subscribers)"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Redis notification publish failed: {e}")
            raise
    
    async def get_document(self, document_id: str, format: str = "json") -> Optional[Dict[str, Any]]:
        """
        Retrieve a document from Redis
        
        Args:
            document_id: The document ID to retrieve
            format: 'json' or 'avro' or 'metadata'
            
        Returns:
            Document data or None if not found
        """
        try:
            if format == "json":
                key = f"bank:statement:{document_id}:json"
                data = await self.redis_client.get(key)
                if data:
                    return json.loads(data)
                    
            elif format == "avro":
                key = f"bank:statement:{document_id}:avro"
                data = await self.redis_client.get(key)
                return data  # Returns bytes
                
            elif format == "metadata":
                key = f"bank:statement:{document_id}:metadata"
                data = await self.redis_client.hgetall(key)
                # Convert bytes keys/values to strings
                return {k.decode(): v.decode() for k, v in data.items()} if data else None
            
            return None
            
        except Exception as e:
            logger.error(f"Redis retrieval failed for {document_id}: {e}")
            raise
    
    async def list_documents(self, limit: int = 100, offset: int = 0) -> List[str]:
        """
        List recent document IDs from the index
        
        Args:
            limit: Maximum number of document IDs to return
            offset: Number of documents to skip
            
        Returns:
            List of document IDs, newest first
        """
        try:
            index_key = "bank:statements:index"
            
            # Get document IDs from sorted set (newest first)
            document_ids = await self.redis_client.zrevrange(
                index_key,
                offset,
                offset + limit - 1
            )
            
            return [doc_id.decode() for doc_id in document_ids]
            
        except Exception as e:
            logger.error(f"Redis list documents failed: {e}")
            raise

# ============================================================================
# STAGE 7: DATALAKE STORAGE


class DatalakeStorage:
    """Store raw and transformed data in datalake"""
    
    def __init__(self, base_path: str = "./datalake"):
        self.base_path = Path(base_path)
        self.raw_path = self.base_path / "raw"
        self.transformed_path = self.base_path / "transformed"
        
        # Create directories
        self.raw_path.mkdir(parents=True, exist_ok=True)
        self.transformed_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"DatalakeStorage initialized at {base_path}")
    
    def store_raw(self, file_path: str, document_id: str) -> str:
        """Store raw file"""
        
        try:
            source = Path(file_path)
            destination = self.raw_path / f"{document_id}_{source.name}"
            
            import shutil
            shutil.copy2(source, destination)
            
            logger.info(f"Stored raw file: {destination}")
            return str(destination)
            
        except Exception as e:
            logger.error(f"Raw storage failed: {e}")
            raise
    
    def store_transformed(self, cim_data: BankStatementCIM) -> str:
        """Store transformed CIM data"""
        
        try:
            file_path = self.transformed_path / f"{cim_data.document_id}.json"
            
            with open(file_path, 'w') as f:
                json.dump(cim_data.model_dump(), f, indent=2)
            
            logger.info(f"Stored transformed data: {file_path}")
            return str(file_path)
            
        except Exception as e:
            logger.error(f"Transformed storage failed: {e}")
            raise

# ============================================================================
# MAIN ETL PIPELINE
# ============================================================================

class DocETLPipeline:
    """Main Document ETL Pipeline"""
    
    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        nats_url: Optional[str] = None,
        nats_token: Optional[str] = None,
        redis_url: Optional[str] = None,
        datalake_path: str = "./datalake",
        chunk_size: int = 4000,
        redis_ttl_seconds: int = 86400 * 30
    ):
        self.extractor = DoclingExtractor()
        self.chunker = SmartChunker(chunk_size=chunk_size)
        self.refiner = GeminiRefiner(api_key=gemini_api_key)
        self.cim_converter = CIMConverter()
        self.avro_serializer = AvroSerializer()
        self.nats_publisher = NATSPublisher(
            nats_url=nats_url or os.getenv('NATS_URL', 'nats://localhost:4222'),
            nats_token=os.getenv('NATS_TOKEN')
        )
        self.datalake = DatalakeStorage(base_path=datalake_path)
        self.redis_storage = RedisStorage(
        redis_url=redis_url or os.getenv('REDIS_URL', 'redis://localhost:6379'),
        ttl_seconds=redis_ttl_seconds
        )
        
        logger.info("DocETL Pipeline initialized")
    
    async def process_document(self, file_path: str) -> Dict[str, Any]:
        """Process a single document through the entire pipeline"""
        
        logger.info(f"Starting ETL pipeline for: {file_path}")
        start_time = datetime.now()
        
        try:
            # Stage 1: Extract with Docling
            logger.info("Stage 1: Extracting document...")
            if file_path.endswith('.pdf'):
                extracted_data = self.extractor.extract_from_pdf(file_path)
            elif file_path.endswith('.json'):
                extracted_data = self.extractor.extract_from_json(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_path}")
            
            # Stage 2: Chunk data
            logger.info("Stage 2: Chunking data...")
            chunks = self.chunker.chunk_data(extracted_data)
            
            # Stage 3: Refine with Gemini
            logger.info("Stage 3: Refining with Gemini...")
            refined_data = await self.refiner.refine_all_chunks(chunks)
            
            # Validate we got transactions
            transaction_count = len(refined_data.get('transactions', []))
            if transaction_count == 0:
                logger.warning("WARNING: No transactions extracted! Check the bank statement format.")
            else:
                logger.info(f"✓ Successfully extracted {transaction_count} transactions")
            
            # Data quality checks
            self._validate_extracted_data(refined_data, transaction_count)
            
            # Stage 4: Convert to CIM
            logger.info("Stage 4: Converting to CIM...")
            cim_data = self.cim_converter.convert_to_cim(refined_data)
            
            # Stage 5: Serialize to Avro
            logger.info("Stage 5: Serializing to Avro...")
            avro_data = self.avro_serializer.serialize(cim_data)
            
            # Stage 6: Publish to NATS
            logger.info("Stage 6: Publishing to NATS...")
            await self.nats_publisher.connect()
            nats_result = await self.nats_publisher.publish(
                "bank.statements.processed",
                avro_data
            )
            await self.nats_publisher.close()
            
            # Stage 7: Store in Datalake
            logger.info("Stage 7: Storing in Datalake...")
            raw_path = self.datalake.store_raw(file_path, cim_data.document_id)
            transformed_path = self.datalake.store_transformed(cim_data)

            # Stage 8: Store in Redis and publish notification
            logger.info("Stage 8: Storing in Redis...")
            await self.redis_storage.connect()
            
            redis_storage_info = await self.redis_storage.store_transformed_data(
                cim_data,
                store_full_json=True,
                store_avro=True
            )
            
            logger.info("Stage 9: Publishing Redis notification...")
            redis_notification_info = await self.redis_storage.publish_notification(
                cim_data,
                redis_storage_info,
                nats_result
            )
            
            await self.redis_storage.close()
            
            elapsed_time = (datetime.now() - start_time).total_seconds()
            
            result = {
                "document_id": cim_data.document_id,
                "status": "success",
                "transactions_count": len(cim_data.transactions),
                "chunks_processed": len(chunks),
                "nats_sequence": nats_result["sequence"],
                "storage": {
                    "raw": raw_path,
                    "transformed": transformed_path
                },
                "processing_time_seconds": elapsed_time,
                "account_info": {
                    "account_number": cim_data.account.account_number,
                    "account_holder": cim_data.account.account_holder,
                    "bank_name": cim_data.account.bank_name
                },
                "data_quality": {
                    "has_account_info": cim_data.account.account_number != "UNKNOWN",
                    "has_balances": cim_data.balances.opening_balance != 0 or cim_data.balances.closing_balance != 0,
                    "has_dates": bool(cim_data.statement_period.start_date)
                }
            }
            
            logger.info(f"Pipeline complete: {cim_data.document_id} - {transaction_count} transactions in {elapsed_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            raise
    
    def _validate_extracted_data(self, refined_data: Dict[str, Any], transaction_count: int):
        """Validate the quality of extracted data"""
        warnings = []
        
        # Check for account info
        if not refined_data.get('account_number') or refined_data.get('account_number') == 'UNKNOWN':
            warnings.append("⚠ Account number not found")
        
        if not refined_data.get('account_holder') or refined_data.get('account_holder') == 'UNKNOWN':
            warnings.append("⚠ Account holder name not found")
        
        if not refined_data.get('bank_name') or refined_data.get('bank_name') == 'UNKNOWN':
            warnings.append("⚠ Bank name not found")
        
        # Check for balances
        if not refined_data.get('opening_balance') and not refined_data.get('closing_balance'):
            warnings.append("⚠ Opening/closing balances not found")
        
        # Check for statement period
        if not refined_data.get('statement_period_start') or not refined_data.get('statement_period_end'):
            warnings.append("⚠ Statement period dates not found")
        
        # Check transaction data quality
        if transaction_count > 0:
            transactions = refined_data.get('transactions', [])
            missing_dates = sum(1 for t in transactions if not t.get('date'))
            missing_descriptions = sum(1 for t in transactions if not t.get('description') or t.get('description') == 'N/A')
            zero_amounts = sum(1 for t in transactions if t.get('amount') == 0)
            
            if missing_dates > 0:
                warnings.append(f"⚠ {missing_dates}/{transaction_count} transactions missing dates")
            
            if missing_descriptions > transaction_count * 0.1:  # More than 10%
                warnings.append(f"⚠ {missing_descriptions}/{transaction_count} transactions missing descriptions")
            
            if zero_amounts > transaction_count * 0.1:  # More than 10%
                warnings.append(f"⚠ {zero_amounts}/{transaction_count} transactions have zero amounts")
            
            # Sample a few transactions for logging
            if transaction_count > 0:
                logger.debug(f"Sample transaction: {transactions[0]}")
        
        if warnings:
            logger.warning("Data Quality Issues Detected:")
            for warning in warnings:
                logger.warning(f"  {warning}")
        else:
            logger.info("✓ All data quality checks passed")


# ============================================================================
# CLI INTERFACE


async def main():
    """Main entry point"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="DocETL - Document ETL Pipeline")
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Process command
    process_parser = subparsers.add_parser("process", help="Process a bank statement")
    process_parser.add_argument("file", help="Path to bank statement file (PDF or JSON)")
    process_parser.add_argument("--chunk-size", type=int, default=4000, help="Characters per chunk (for PDF text)")
    process_parser.add_argument("--nats-url", default=os.getenv('NATS_URL', 'nats://localhost:4222'), help="NATS server URL")
    process_parser.add_argument("--nats-token", default=os.getenv('NATS_TOKEN'), help="NATS authentication token")
    process_parser.add_argument("--redis-url", default=os.getenv('REDIS_URL', 'redis://localhost:6379'), help="Redis server URL")
    process_parser.add_argument("--datalake", default="./datalake", help="Datalake base path")
    process_parser.add_argument("--redis-ttl", type=int, default=86400 * 30, help="Redis TTL in seconds (default: 30 days)")
    process_parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    
    args = parser.parse_args()
    
    # Set debug logging if requested
    if hasattr(args, 'debug') and args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if args.command == "process":
        # Initialize pipeline
        pipeline = DocETLPipeline(
            chunk_size=args.chunk_size,
            nats_url=args.nats_url,
            nats_token=args.nats_token,
            redis_url=args.redis_url,
            datalake_path=args.datalake,
            redis_ttl_seconds=args.redis_ttl
        )
        
        # Process document
        result = await pipeline.process_document(args.file)
        
        print("\n" + "="*80)
        print("ETL PIPELINE COMPLETED")
        print("="*80)
        print(json.dumps(result, indent=2))
        print("="*80 + "\n")
        
    else:
        parser.print_help()


if __name__ == "__main__":
    asyncio.run(main())