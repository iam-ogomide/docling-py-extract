"""
Usage:
    python consumer.py subscribe --consumer-name "john_doe"
    python consumer.py get <document_id>
    python consumer.py list --limit 10

Requirements:
    pip install redis asyncio python-dotenv
"""

import os
import json
import asyncio
from datetime import datetime
from typing import Optional, Callable, Dict, Any, List
import logging
from pathlib import Path

import redis.asyncio as redis
from redis.asyncio import Redis
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()


class BankStatementConsumer:
    """Consumer for bank statement processing notifications and data"""
    
    def __init__(
        self,
        redis_url: Optional[str] = None,
        consumer_name: str = "default_consumer"
    ):
        """
        Initialize the consumer
        
        Args:
            redis_url: Redis connection URL (default: from env REDIS_URL)
            consumer_name: Unique name for this consumer instance
        """
        self.redis_url = redis_url or os.getenv('REDIS_URL', 'redis://localhost:6379')
        self.consumer_name = consumer_name
        self.redis_client: Optional[Redis] = None
        self.pubsub = None
        
        logger.info(f"BankStatementConsumer '{consumer_name}' initialized")
        logger.info(f"Redis URL: {self.redis_url}")
    
    async def connect(self):
        """Connect to Redis"""
        try:
            self.redis_client = await redis.from_url(
                self.redis_url,
                decode_responses=False,
                encoding="utf-8"
            )
            
            # Test connection
            await self.redis_client.ping()
            logger.info("✓ Connected to Redis successfully")
            
        except Exception as e:
            logger.error(f"❌ Redis connection failed: {e}")
            raise
    
    async def close(self):
        """Close Redis connection"""
        if self.pubsub:
            await self.pubsub.unsubscribe()
            await self.pubsub.close()
        
        if self.redis_client:
            await self.redis_client.close()
            logger.info("Redis connection closed")
    
    async def subscribe_and_consume(
        self, 
        handler: Callable[[Dict[str, Any]], None],
        channel: str = "bank:statements:notifications"
    ):
        """
        Subscribe to notifications and consume messages
        
        Args:
            handler: Async function to handle each notification
            channel: Redis pub/sub channel to subscribe to
        """
        try:
            self.pubsub = self.redis_client.pubsub()
            await self.pubsub.subscribe(channel)
            
            logger.info(f" Subscribed to channel: {channel}")
            logger.info(f" Waiting for notifications... (Press Ctrl+C to stop)")
            
            async for message in self.pubsub.listen():
                if message['type'] == 'message':
                    try:
                        # Parse notification
                        notification = json.loads(message['data'])
                        
                        logger.info(f"\n{'='*60}")
                        logger.info(f" NEW NOTIFICATION RECEIVED")
                        logger.info(f"{'='*60}")
                        
                        # Call handler
                        await handler(notification, self)
                        
                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse notification: {e}")
                    except Exception as e:
                        logger.error(f"Handler error: {e}", exc_info=True)
        
        except Exception as e:
            logger.error(f"Subscription error: {e}")
            raise
    
    async def get_document(
        self, 
        document_id: str, 
        format: str = "json"
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve a document from Redis
        
        Args:
            document_id: The document ID to retrieve
            format: 'json', 'avro', or 'metadata'
            
        Returns:
            Document data or None if not found
        """
        try:
            if format == "json":
                key = f"bank:statement:{document_id}:json"
                data = await self.redis_client.get(key)
                if data:
                    return json.loads(data)
                else:
                    logger.warning(f"Document not found: {document_id}")
                    return None
                    
            elif format == "avro":
                key = f"bank:statement:{document_id}:avro"
                data = await self.redis_client.get(key)
                if not data:
                    logger.warning(f"Document not found: {document_id}")
                return data  # Returns bytes
                
            elif format == "metadata":
                key = f"bank:statement:{document_id}:metadata"
                data = await self.redis_client.hgetall(key)
                if data:
                    # Convert bytes keys/values to strings
                    return {k.decode(): v.decode() for k, v in data.items()}
                else:
                    logger.warning(f"Document metadata not found: {document_id}")
                    return None
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to retrieve document {document_id}: {e}")
            raise
    
    async def list_documents(
        self, 
        limit: int = 100, 
        offset: int = 0
    ) -> List[str]:
        """
        List recent document IDs from the index
        
        Args:
            limit: Maximum number of document IDs to return
            offset: Number of documents to skip (for pagination)
            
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
            logger.error(f"Failed to list documents: {e}")
            raise
    
    async def get_document_count(self) -> int:
        """Get total number of documents in the index"""
        try:
            index_key = "bank:statements:index"
            count = await self.redis_client.zcard(index_key)
            return count
        except Exception as e:
            logger.error(f"Failed to get document count: {e}")
            raise
    
    def save_to_file(
        self, 
        data: Dict[str, Any], 
        document_id: str,
        output_dir: str = "./downloaded_statements"
    ) -> str:
        """
        Save document data to a JSON file
        
        Args:
            data: Document data to save
            document_id: Document ID
            output_dir: Directory to save files
            
        Returns:
            Path to saved file
        """
        try:
            # Create output directory
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            # Create filename
            filename = f"{document_id}.json"
            filepath = Path(output_dir) / filename
            
            # Save to file
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)
            
            logger.info(f" Saved to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to save file: {e}")
            raise


# ============================================================================
# EXAMPLE NOTIFICATION HANDLERS
# ============================================================================

async def example_notification_handler(
    notification: Dict[str, Any], 
    consumer: BankStatementConsumer
):
    """
    Example handler that processes notifications
    Customize this function for your specific use case
    """
    
    # Extract notification details
    document_id = notification.get('document_id')
    event_type = notification.get('event_type')
    timestamp = notification.get('timestamp')
    
    account_info = notification.get('account_info', {})
    summary = notification.get('summary', {})
    
    # Display notification info
    print(f" Document ID: {document_id}")
    print(f" Timestamp: {timestamp}")
    print(f" Bank: {account_info.get('bank_name')}")
    print(f" Account: {account_info.get('account_number')}")
    print(f" Transactions: {summary.get('transaction_count')}")
    print(f" Opening Balance: {summary.get('balances', {}).get('opening')} {summary.get('balances', {}).get('currency')}")
    print(f" Closing Balance: {summary.get('balances', {}).get('closing')} {summary.get('balances', {}).get('currency')}")
    
    # Retrieve full document data
    print(f"\n Retrieving full document data from Redis...")
    document_data = await consumer.get_document(document_id, format="json")
    
    if document_data:
        print(f"✓ Retrieved {len(document_data.get('transactions', []))} transactions")
        
        # Save to file
        filepath = consumer.save_to_file(document_data, document_id)
        print(f"✓ Saved to: {filepath}")
        
        # You can add your custom processing here
        # For example:
        # - Send to your database
        # - Trigger analytics
        # - Send email notifications
        # - Update dashboards
        
    else:
        print(f"❌ Could not retrieve document data")
    
    print(f"{'='*60}\n")


async def simple_notification_handler(
    notification: Dict[str, Any], 
    consumer: BankStatementConsumer
):
    """
    Simple handler that just displays notification info without downloading
    """
    document_id = notification.get('document_id')
    summary = notification.get('summary', {})
    account_info = notification.get('account_info', {})
    
    print(f"{document_id} | 🏦 {account_info.get('bank_name')} | "
          f" {account_info.get('account_number')} | "
          f" {summary.get('transaction_count')} transactions")


# ============================================================================
# CLI INTERFACE
# ============================================================================

async def subscribe_command(args):
    """Handle subscribe command"""
    consumer = BankStatementConsumer(
        redis_url=args.redis_url,
        consumer_name=args.consumer_name
    )
    
    await consumer.connect()
    
    # Choose handler based on mode
    if args.simple:
        handler = simple_notification_handler
    else:
        handler = example_notification_handler
    
    try:
        await consumer.subscribe_and_consume(handler)
    except KeyboardInterrupt:
        logger.info("\n🛑 Consumer stopped by user")
    finally:
        await consumer.close()


async def get_command(args):
    """Handle get command - retrieve a specific document"""
    consumer = BankStatementConsumer(redis_url=args.redis_url)
    await consumer.connect()
    
    try:
        print(f"⬇️  Retrieving document: {args.document_id}")
        
        if args.format == "metadata":
            data = await consumer.get_document(args.document_id, format="metadata")
            if data:
                print("\n📋 Document Metadata:")
                print(json.dumps(data, indent=2))
        else:
            data = await consumer.get_document(args.document_id, format=args.format)
            
            if data:
                if args.save:
                    filepath = consumer.save_to_file(data, args.document_id)
                    print(f"✓ Saved to: {filepath}")
                else:
                    print("\n Document Data:")
                    print(json.dumps(data, indent=2))
            else:
                print(f"❌ Document not found: {args.document_id}")
    
    finally:
        await consumer.close()


async def list_command(args):
    """Handle list command - list available documents"""
    consumer = BankStatementConsumer(redis_url=args.redis_url)
    await consumer.connect()
    
    try:
        # Get total count
        total = await consumer.get_document_count()
        print(f"📚 Total documents in Redis: {total}")
        
        # List documents
        print(f"\n📋 Listing {args.limit} most recent documents (offset: {args.offset}):")
        print("-" * 60)
        
        document_ids = await consumer.list_documents(
            limit=args.limit,
            offset=args.offset
        )
        
        if not document_ids:
            print("No documents found")
            return
        
        # Get metadata for each document
        for i, doc_id in enumerate(document_ids, 1):
            metadata = await consumer.get_document(doc_id, format="metadata")
            
            if metadata:
                print(f"\n{i}. {doc_id}")
                print(f"   🏦 Bank: {metadata.get('bank_name')}")
                print(f"   💳 Account: {metadata.get('account_number')}")
                print(f"   📊 Transactions: {metadata.get('transaction_count')}")
                print(f"   📅 Period: {metadata.get('statement_start')} to {metadata.get('statement_end')}")
                print(f"   ⏰ Stored: {metadata.get('stored_at')}")
            else:
                print(f"\n{i}. {doc_id} (metadata not available)")
    
    finally:
        await consumer.close()


async def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Bank Statement Consumer - Subscribe to and retrieve processed bank statements"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Subscribe command
    subscribe_parser = subparsers.add_parser(
        "subscribe", 
        help="Subscribe to real-time notifications"
    )
    subscribe_parser.add_argument(
        "--consumer-name", 
        default="default_consumer",
        help="Unique name for this consumer instance"
    )
    subscribe_parser.add_argument(
        "--redis-url", 
        default=os.getenv('REDIS_URL', 'redis://localhost:6379'),
        help="Redis server URL"
    )
    subscribe_parser.add_argument(
        "--simple",
        action="store_true",
        help="Use simple handler (just display notifications, don't download)"
    )
    
    # Get command
    get_parser = subparsers.add_parser(
        "get",
        help="Retrieve a specific document by ID"
    )
    get_parser.add_argument(
        "document_id",
        help="Document ID to retrieve"
    )
    get_parser.add_argument(
        "--format",
        choices=["json", "metadata", "avro"],
        default="json",
        help="Format to retrieve (default: json)"
    )
    get_parser.add_argument(
        "--redis-url",
        default=os.getenv('REDIS_URL', 'redis://localhost:6379'),
        help="Redis server URL"
    )
    get_parser.add_argument(
        "--save",
        action="store_true",
        help="Save to file instead of printing to console"
    )
    
    # List command
    list_parser = subparsers.add_parser(
        "list",
        help="List available documents"
    )
    list_parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of documents to list (default: 10)"
    )
    list_parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Number of documents to skip (default: 0)"
    )
    list_parser.add_argument(
        "--redis-url",
        default=os.getenv('REDIS_URL', 'redis://localhost:6379'),
        help="Redis server URL"
    )
    
    args = parser.parse_args()
    
    if args.command == "subscribe":
        await subscribe_command(args)
    elif args.command == "get":
        await get_command(args)
    elif args.command == "list":
        await list_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    asyncio.run(main())